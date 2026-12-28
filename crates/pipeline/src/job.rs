//! Pipeline job queue: jobs run one at a time (a single GPU slot), report progress, can be
//! cancelled and are persisted as `job.json` next to their artifacts.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::neuro::WorkerConfig;
use crate::{PipelineError, Result, photo};

/// Maximum number of jobs kept in memory (oldest finished jobs are dropped).
const MAX_JOBS: usize = 24;
/// Maximum number of stage events and log lines kept per job.
const MAX_EVENTS: usize = 60;
const MAX_LOG: usize = 80;

/// Wall-clock milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Lifecycle state of a job.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn is_finished(&self) -> bool {
        matches!(
            self,
            JobStatus::Done | JobStatus::Failed | JobStatus::Cancelled
        )
    }
}

/// One progress event of a job (worker stage progress mapped to overall progress).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StageEvent {
    pub stage: String,
    pub frac: f32,
    pub overall: f32,
    pub message: String,
    pub at_ms: u64,
}

/// One output artifact of a job.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobArtifact {
    pub kind: String,
    pub name: String,
    pub path: String,
    pub bytes: u64,
}

/// Snapshot of a pipeline job.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    /// Job kind: `photo_to_3d`.
    pub kind: String,
    pub name: String,
    pub status: JobStatus,
    pub created_ms: u64,
    pub started_ms: Option<u64>,
    pub finished_ms: Option<u64>,
    /// Overall progress 0..=1.
    pub progress: f32,
    pub stage: String,
    pub message: String,
    /// Recent stage events (oldest first, capped).
    pub events: Vec<StageEvent>,
    /// Request parameters (views and pipeline params).
    pub params: Value,
    pub inputs: Vec<String>,
    pub artifacts: Vec<JobArtifact>,
    pub metrics: Value,
    pub error: Option<String>,
    /// Short log (worker errors, post-processing notes), capped.
    pub log: Vec<String>,
    pub out_dir: String,
}

impl Job {
    fn push_log(&mut self, line: impl Into<String>) {
        self.log.push(line.into());
        if self.log.len() > MAX_LOG {
            let cut = self.log.len() - MAX_LOG;
            self.log.drain(..cut);
        }
    }
}

struct Inner {
    jobs: Vec<Job>,
    active: Option<String>,
    cancel: HashMap<String, Arc<AtomicBool>>,
    seq: u64,
    worker: WorkerConfig,
}

/// Owns the job list and the single GPU worker slot. Cheap to share via `Arc`.
pub struct PipelineManager {
    out_root: PathBuf,
    inner: Mutex<Inner>,
    cv: Condvar,
}

impl PipelineManager {
    pub fn new(out_root: impl Into<PathBuf>) -> Arc<Self> {
        let out_root = out_root.into();
        let worker = WorkerConfig::detect(&out_root);
        Arc::new(Self {
            out_root,
            inner: Mutex::new(Inner {
                jobs: Vec::new(),
                active: None,
                cancel: HashMap::new(),
                seq: 0,
                worker,
            }),
            cv: Condvar::new(),
        })
    }

    pub fn out_root(&self) -> &Path {
        &self.out_root
    }

    pub fn worker_config(&self) -> WorkerConfig {
        self.lock().worker.clone()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn cancel_flag(&self, id: &str) -> Arc<AtomicBool> {
        let mut st = self.lock();
        Arc::clone(
            st.cancel
                .entry(id.to_string())
                .or_insert_with(|| Arc::new(AtomicBool::new(false))),
        )
    }

    /// Directory of a job: `<out>/pipeline/<id>`.
    pub fn job_dir(&self, id: &str) -> PathBuf {
        self.out_root.join("pipeline").join(id)
    }

    /// Submits a new job (queued, runs when the GPU slot is free) and returns its snapshot.
    pub fn submit(
        self: &Arc<Self>,
        kind: &str,
        name: Option<String>,
        params: Value,
        inputs: Vec<String>,
    ) -> Job {
        let job = {
            let mut st = self.lock();
            st.seq += 1;
            let ms = now_ms();
            let id = format!("{ms}{:02}", st.seq % 100);
            let name = name
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| format!("pipeline-{id}"));
            let out_dir = self.out_root.join("pipeline").join(&id);
            let job = Job {
                id: id.clone(),
                kind: kind.to_string(),
                name,
                status: JobStatus::Queued,
                created_ms: ms,
                started_ms: None,
                finished_ms: None,
                progress: 0.0,
                stage: "queued".into(),
                message: "в очереди".into(),
                events: Vec::new(),
                params,
                inputs,
                artifacts: Vec::new(),
                metrics: json!({}),
                error: None,
                log: Vec::new(),
                out_dir: out_dir.to_string_lossy().replace('\\', "/"),
            };
            st.jobs.push(job.clone());
            st.cancel
                .insert(id.clone(), Arc::new(AtomicBool::new(false)));
            Self::trim(&mut st.jobs);
            job
        };
        let mgr = Arc::clone(self);
        let jid = job.id.clone();
        thread::spawn(move || mgr.run_job(&jid));
        job
    }

    fn trim(jobs: &mut Vec<Job>) {
        while jobs.len() > MAX_JOBS {
            if let Some(pos) = jobs.iter().position(|j| j.status.is_finished()) {
                jobs.remove(pos);
            } else {
                break;
            }
        }
    }

    /// Newest-first snapshots of all jobs in memory.
    pub fn jobs(&self) -> Vec<Job> {
        let st = self.lock();
        st.jobs.iter().rev().cloned().collect()
    }

    /// Snapshot of one job.
    pub fn job(&self, id: &str) -> Option<Job> {
        self.lock().jobs.iter().find(|j| j.id == id).cloned()
    }

    /// Id of the job holding the GPU slot, if any.
    pub fn active_job(&self) -> Option<String> {
        self.lock().active.clone()
    }

    /// Requests cancellation: a queued job becomes `Cancelled` immediately, a running job is
    /// signalled (the worker process is killed by the runner).
    pub fn cancel(&self, id: &str) -> bool {
        let mut st = self.lock();
        let Some(idx) = st.jobs.iter().position(|j| j.id == id) else {
            return false;
        };
        if st.jobs[idx].status.is_finished() {
            return false;
        }
        if let Some(flag) = st.cancel.get(id) {
            flag.store(true, Ordering::Relaxed);
        }
        let queued = st.jobs[idx].status == JobStatus::Queued;
        if queued {
            let now = now_ms();
            let job = &mut st.jobs[idx];
            job.status = JobStatus::Cancelled;
            job.finished_ms = Some(now);
            job.message = "отменено до запуска".into();
            job.stage = "cancelled".into();
            let snap = job.clone();
            drop(st);
            self.persist(&snap);
            self.cv.notify_all();
        }
        true
    }

    /// Applies `f` to the job and returns the updated snapshot.
    pub fn update<F: FnOnce(&mut Job)>(&self, id: &str, f: F) -> Option<Job> {
        let mut st = self.lock();
        let job = st.jobs.iter_mut().find(|j| j.id == id)?;
        f(job);
        Some(job.clone())
    }

    /// Appends a line to the job log.
    pub fn log_line(&self, id: &str, line: impl Into<String>) {
        let line = line.into();
        self.update(id, |j| j.push_log(line));
    }

    /// Records a worker progress event and recomputes the overall progress.
    pub fn progress(&self, id: &str, stage: &str, frac: f32, overall: f32, message: &str) {
        let ev = StageEvent {
            stage: stage.to_string(),
            frac,
            overall,
            message: message.to_string(),
            at_ms: now_ms(),
        };
        let snap = self.update(id, |j| {
            j.stage = ev.stage.clone();
            j.message = ev.message.clone();
            j.progress = j.progress.max(overall).clamp(0.0, 1.0);
            j.events.push(ev);
            if j.events.len() > MAX_EVENTS {
                let cut = j.events.len() - MAX_EVENTS;
                j.events.drain(..cut);
            }
        });
        if let Some(snap) = snap {
            self.persist_throttled(&snap);
        }
    }

    /// Writes the job snapshot to `<job_dir>/job.json` (silently ignores IO errors).
    pub fn persist(&self, job: &Job) {
        let dir = self.job_dir(&job.id);
        let _ = fs::create_dir_all(&dir);
        if let Ok(s) = serde_json::to_string_pretty(job) {
            let _ = fs::write(dir.join("job.json"), s);
        }
    }

    /// Persist at most every ~1.5 s per job (progress events can be frequent).
    fn persist_throttled(&self, job: &Job) {
        let path = self.job_dir(&job.id).join("job.json");
        let recent = fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .is_some_and(|m| now_ms().saturating_sub(m) < 1500);
        if !recent {
            self.persist(job);
        }
    }

    fn run_job(self: &Arc<Self>, id: &str) {
        // wait for the single GPU slot (or cancellation while queued)
        {
            let mut st = self.lock();
            loop {
                let Some(job) = st.jobs.iter().find(|j| j.id == id) else {
                    return;
                };
                if job.status == JobStatus::Cancelled {
                    return;
                }
                if st.active.is_none() {
                    st.active = Some(id.to_string());
                    break;
                }
                st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }
        let cancel = self.cancel_flag(id);
        let cfg = self.worker_config();
        let Some(meta) = self.update(id, |j| {
            j.status = JobStatus::Running;
            j.started_ms = Some(now_ms());
            j.stage = "start".into();
            j.message = "запуск воркера".into();
        }) else {
            self.release(id);
            return;
        };
        let result: Result<()> = match meta.kind.as_str() {
            "photo_to_3d" => photo::run(self, id, &meta, &cfg, &cancel),
            other => Err(PipelineError::Config(format!("unknown job kind: {other}"))),
        };
        let cancelled = cancel.load(Ordering::Relaxed);
        let (status, error) = match result {
            Ok(()) if cancelled => (JobStatus::Cancelled, None),
            Ok(()) => (JobStatus::Done, None),
            Err(PipelineError::Cancelled) => (JobStatus::Cancelled, None),
            Err(e) => (JobStatus::Failed, Some(e.to_string())),
        };
        // Mark the job finished and free the GPU slot in the same critical section so a poller
        // that sees a finished status never observes the slot still occupied by this job.
        {
            let mut st = self.lock();
            let snap = st.jobs.iter_mut().find(|j| j.id == id).map(|j| {
                j.status = status;
                j.finished_ms = Some(now_ms());
                if j.error.is_none() || j.status == JobStatus::Failed {
                    j.error = error;
                }
                if j.status == JobStatus::Done {
                    j.progress = 1.0;
                    j.stage = "done".into();
                } else if j.status == JobStatus::Cancelled {
                    j.stage = "cancelled".into();
                    j.message = "отменено".into();
                } else {
                    j.stage = "failed".into();
                }
                j.clone()
            });
            if st.active.as_deref() == Some(id) {
                st.active = None;
            }
            st.cancel.remove(id);
            if let Some(job) = &snap {
                // write job.json before the slot becomes visible as free, so a poller that sees a
                // finished job always finds its final snapshot on disk
                self.persist(job);
            }
            self.cv.notify_all();
        }
    }

    fn release(&self, id: &str) {
        let mut st = self.lock();
        if st.active.as_deref() == Some(id) {
            st.active = None;
        }
        st.cancel.remove(id);
        self.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("sculpt_pipeline_jobs_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unknown_job_kind_fails_and_releases_the_slot() {
        let root = temp_root("unknown");
        let mgr = PipelineManager::new(&root);
        let job = mgr.submit("nope", None, json!({}), vec![]);
        assert_eq!(job.status, JobStatus::Queued);
        // wait for the worker thread to finish the job
        for _ in 0..200 {
            let j = mgr.job(&job.id).unwrap();
            if j.status.is_finished() {
                assert_eq!(j.status, JobStatus::Failed);
                assert!(j.error.unwrap_or_default().contains("unknown job kind"));
                assert!(mgr.active_job().is_none());
                assert!(
                    root.join("pipeline")
                        .join(&job.id)
                        .join("job.json")
                        .is_file()
                );
                let _ = fs::remove_dir_all(&root);
                return;
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("job did not finish");
    }

    #[test]
    fn queued_job_can_be_cancelled_before_it_starts() {
        let root = temp_root("cancel");
        let mgr = PipelineManager::new(&root);
        // hold the slot with a slow fake job by occupying `active` through a first job that blocks
        // in the worker stage is not possible without a worker — instead cancel a queued job while
        // the slot is busy with a photo job that fails immediately on the missing worker, so just
        // test cancelling a job that is still queued behind an artificial active marker.
        {
            let mut st = mgr.lock();
            st.active = Some("blocker".into());
        }
        let job = mgr.submit("nope", Some("cancelled-one".into()), json!({}), vec![]);
        assert!(mgr.cancel(&job.id));
        let j = mgr.job(&job.id).unwrap();
        assert_eq!(j.status, JobStatus::Cancelled);
        assert!(j.finished_ms.is_some());
        assert_eq!(j.name, "cancelled-one");
        // cancelling a finished job is a no-op
        assert!(!mgr.cancel(&job.id));
        {
            let mut st = mgr.lock();
            st.active = None;
        }
        mgr.cv.notify_all();
        thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(mgr.job(&job.id).unwrap().status, JobStatus::Cancelled);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn progress_updates_keep_the_job_monotonic_and_capped() {
        let root = temp_root("progress");
        let mgr = PipelineManager::new(&root);
        {
            let mut st = mgr.lock();
            st.active = Some("blocker".into());
        }
        let job = mgr.submit("nope", None, json!({}), vec![]);
        mgr.progress(&job.id, "generate", 0.5, 0.25, "sampling 25/50");
        mgr.progress(&job.id, "generate", 0.2, 0.10, "late lower reading");
        for i in 0..80 {
            mgr.progress(&job.id, "refine", 0.5, 0.5, &format!("tick {i}"));
        }
        let j = mgr.job(&job.id).unwrap();
        assert!((j.progress - 0.5).abs() < 1e-6);
        assert_eq!(j.stage, "refine");
        assert_eq!(j.events.len(), MAX_EVENTS);
        assert_eq!(j.events.last().unwrap().message, "tick 79");
        {
            let mut st = mgr.lock();
            st.active = None;
        }
        mgr.cv.notify_all();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn jobs_are_listed_newest_first() {
        let root = temp_root("list");
        let mgr = PipelineManager::new(&root);
        {
            let mut st = mgr.lock();
            st.active = Some("blocker".into());
        }
        let a = mgr.submit("nope", None, json!({}), vec![]);
        let b = mgr.submit("nope", None, json!({}), vec![]);
        let list = mgr.jobs();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, b.id);
        assert_eq!(list[1].id, a.id);
        {
            let mut st = mgr.lock();
            st.active = None;
        }
        mgr.cv.notify_all();
        let _ = fs::remove_dir_all(&root);
    }
}
