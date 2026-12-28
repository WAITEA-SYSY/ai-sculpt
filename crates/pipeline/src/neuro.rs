//! Client of the Python worker process that runs the neural stages.
//!
//! One job = one worker process: the request is written to stdin as a single JSON document, and
//! the worker answers with JSON lines on stdout (`progress`, `result`, `error`); its stderr
//! (library logs, tqdm bars) is drained into a bounded tail for error diagnostics.
//! Cancellation kills the process, so the GPU memory is released immediately.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models;
use crate::{PipelineError, Result};

const STDERR_TAIL_BYTES: usize = 16 * 1024;

/// Where the worker runtime, its script and the models live.
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub python: PathBuf,
    pub script: PathBuf,
    pub hy3d_root: PathBuf,
    pub models_dir: PathBuf,
    pub out_root: PathBuf,
}

impl WorkerConfig {
    /// Resolves the worker paths from the environment with defaults for the reference machine.
    ///
    /// * `SCULPT_HY3D_ROOT` — portable root with `python_standalone/` and `Hunyuan3D-2/`
    ///   (default `D:\3D\HY3D2\Hunyuan3D2_WinPortable`);
    /// * `SCULPT_WORKER_PYTHON` — python executable (default `<root>/python_standalone/python.exe`);
    /// * `SCULPT_WORKER_SCRIPT` — worker entry (default `<out_root>/../tools/worker/sculpt_worker.py`);
    /// * `SCULPT_MODELS_DIR` — HuggingFace cache (default `<root>/HuggingFaceHub`).
    pub fn detect(out_root: &Path) -> Self {
        let hy3d_root = std::env::var_os("SCULPT_HY3D_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(models::DEFAULT_PORT_ROOT));
        let models_dir = models::models_dir(&hy3d_root);
        let python = std::env::var_os("SCULPT_WORKER_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| hy3d_root.join("python_standalone").join("python.exe"));
        let script = std::env::var_os("SCULPT_WORKER_SCRIPT")
            .map(PathBuf::from)
            .unwrap_or_else(|| default_script(out_root));
        Self {
            python,
            script,
            hy3d_root,
            models_dir,
            out_root: out_root.to_path_buf(),
        }
    }

    pub fn python_exists(&self) -> bool {
        self.python.is_file()
    }

    pub fn script_exists(&self) -> bool {
        self.script.is_file()
    }

    /// True when both the interpreter and the worker script are on disk.
    pub fn ready(&self) -> bool {
        self.python_exists() && self.script_exists()
    }

    /// Human-readable reason why the worker cannot run, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if !self.python_exists() {
            return Some(format!("python not found: {}", self.python.display()));
        }
        if !self.script_exists() {
            return Some(format!(
                "worker script not found: {}",
                self.script.display()
            ));
        }
        None
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(&self.python);
        cmd.arg("-s").arg(&self.script).args(args);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUTF8", "1");
        cmd.env("SCULPT_HY3D_ROOT", &self.hy3d_root);
        cmd.env("SCULPT_MODELS_DIR", &self.models_dir);
        cmd
    }
}

/// `tools/worker/sculpt_worker.py` next to the `out` directory (repo layout), else under the CWD.
fn default_script(out_root: &Path) -> PathBuf {
    if let Some(parent) = out_root.parent() {
        let p = parent.join("tools").join("worker").join("sculpt_worker.py");
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("tools")
        .join("worker")
        .join("sculpt_worker.py")
}

/// `hello` reply of the worker: runtime and GPU capabilities.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkerHello {
    #[serde(default)]
    pub worker: Option<String>,
    #[serde(default)]
    pub protocol: Option<u32>,
    #[serde(default)]
    pub python: Option<String>,
    #[serde(default)]
    pub torch: Option<String>,
    #[serde(default)]
    pub cuda: bool,
    #[serde(default)]
    pub gpu: Option<String>,
    #[serde(default)]
    pub vram_total_mb: Option<u32>,
    #[serde(default)]
    pub vram_free_mb: Option<u32>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
}

/// One parsed stdout line of the worker.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerLine {
    Hello(Value),
    Progress {
        stage: String,
        frac: f32,
        message: String,
    },
    Result(Value),
    Error {
        message: String,
        trace: Option<String>,
    },
    Other,
}

/// Parses one JSON line of the worker protocol. Malformed or unknown lines become [`WorkerLine::Other`].
pub fn parse_line(line: &str) -> WorkerLine {
    let Ok(v) = serde_json::from_str::<Value>(line) else {
        return WorkerLine::Other;
    };
    match v.get("type").and_then(Value::as_str) {
        Some("hello") => WorkerLine::Hello(v),
        Some("progress") => WorkerLine::Progress {
            stage: v
                .get("stage")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            frac: v.get("frac").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            message: v
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        },
        Some("result") => WorkerLine::Result(v),
        Some("error") => WorkerLine::Error {
            message: v
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("worker error")
                .to_string(),
            trace: v.get("trace").and_then(Value::as_str).map(str::to_string),
        },
        _ => WorkerLine::Other,
    }
}

/// Keeps the last `cap` bytes of a byte stream (worker stderr) for error messages.
fn push_tail(buf: &mut Vec<u8>, chunk: &[u8], cap: usize) {
    buf.extend_from_slice(chunk);
    if buf.len() > cap {
        let cut = buf.len() - cap;
        buf.drain(..cut);
    }
}

/// Asks the worker for `--hello` (runtime and GPU capabilities).
pub fn hello(cfg: &WorkerConfig) -> Result<WorkerHello> {
    if let Some(reason) = cfg.unavailable_reason() {
        return Err(PipelineError::Unavailable(reason));
    }
    let out = cfg
        .command(&["--hello"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        if let WorkerLine::Hello(v) = parse_line(line) {
            return Ok(serde_json::from_value(v)?);
        }
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    Err(PipelineError::Worker(format!(
        "hello failed (exit {:?}): {}",
        out.status.code(),
        stderr
            .chars()
            .rev()
            .take(600)
            .collect::<String>()
            .chars()
            .rev()
            .collect::<String>()
    )))
}

/// Kills the worker and all of its children (multiprocessing pools) and reaps it.
fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Runs one worker job to completion: writes `request` to stdin and relays stdout lines to `on_line`.
/// Returns the `result` payload. If `cancel` is set the child process is killed and `Cancelled` returned.
///
/// Stdout is drained by a reader thread while this thread polls a channel with a short timeout, so
/// cancellation is honoured within ~100 ms even when the worker is silent (importing torch, loading
/// weights, solving), not only when it prints the next progress line.
pub fn run_blocking(
    cfg: &WorkerConfig,
    request: &Value,
    cancel: Option<&AtomicBool>,
    on_line: &mut dyn FnMut(&WorkerLine),
) -> Result<Value> {
    if let Some(reason) = cfg.unavailable_reason() {
        return Err(PipelineError::Unavailable(reason));
    }
    let body = serde_json::to_vec(request)?;
    let mut child = cfg
        .command(&[])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // stderr drain
    let stderr_tail = Arc::new(Mutex::new(Vec::<u8>::new()));
    if let Some(mut err) = child.stderr.take() {
        let tail = Arc::clone(&stderr_tail);
        thread::spawn(move || {
            let mut buf = [0u8; 8192];
            loop {
                match err.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut t = tail.lock().unwrap_or_else(|p| p.into_inner());
                        push_tail(&mut t, &buf[..n], STDERR_TAIL_BYTES);
                    }
                }
            }
        });
    }
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&body);
        let _ = stdin.flush();
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| PipelineError::Worker("no stdout".into()))?;
    let (tx, rx) = mpsc::channel::<String>();
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let mut result: Option<Value> = None;
    let mut error: Option<(String, Option<String>)> = None;
    loop {
        let line = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => line,
            Err(RecvTimeoutError::Timeout) => {
                if cancelled() {
                    kill_tree(&mut child);
                    return Err(PipelineError::Cancelled);
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if cancelled() {
            kill_tree(&mut child);
            return Err(PipelineError::Cancelled);
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parsed = parse_line(line);
        match &parsed {
            WorkerLine::Result(v) => result = Some(v.clone()),
            WorkerLine::Error { message, trace } => error = Some((message.clone(), trace.clone())),
            _ => {}
        }
        on_line(&parsed);
    }
    let status = child.wait()?;
    if cancelled() {
        return Err(PipelineError::Cancelled);
    }
    if let Some(res) = result {
        return Ok(res);
    }
    if let Some((message, trace)) = error {
        let tail = String::from_utf8_lossy(&stderr_tail.lock().unwrap_or_else(|p| p.into_inner()))
            .into_owned();
        let mut msg = message;
        if let Some(tr) = trace {
            msg.push('\n');
            msg.push_str(&tr);
        } else if !tail.is_empty() {
            msg.push_str("\n--- stderr ---\n");
            msg.push_str(&tail);
        }
        return Err(PipelineError::Worker(msg));
    }
    let tail = String::from_utf8_lossy(&stderr_tail.lock().unwrap_or_else(|p| p.into_inner()))
        .into_owned();
    Err(PipelineError::Worker(format!(
        "worker exited with {:?} without a result\n--- stderr tail ---\n{tail}",
        status.code()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_line_recognises_the_protocol_messages() {
        match parse_line(r#"{"type":"progress","stage":"refine","frac":0.5,"message":"round 2/4"}"#)
        {
            WorkerLine::Progress {
                stage,
                frac,
                message,
            } => {
                assert_eq!(stage, "refine");
                assert!((frac - 0.5).abs() < 1e-6);
                assert_eq!(message, "round 2/4");
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(
            parse_line(r#"{"type":"result","ok":true,"field":"x.field"}"#),
            WorkerLine::Result(_)
        ));
        match parse_line(r#"{"type":"error","message":"boom","trace":"tb"}"#) {
            WorkerLine::Error { message, trace } => {
                assert_eq!(message, "boom");
                assert_eq!(trace.as_deref(), Some("tb"));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(parse_line("not json"), WorkerLine::Other);
        assert_eq!(parse_line(r#"{"type":"unknown"}"#), WorkerLine::Other);
    }

    #[test]
    fn default_script_is_the_repo_tools_worker_when_present() {
        let p = default_script(Path::new(r"F:\APPS\ai-sculpt\out"));
        assert!(p.ends_with("sculpt_worker.py"));
        assert!(p.to_string_lossy().contains("tools"), "{}", p.display());
    }

    #[test]
    fn tail_keeps_only_the_last_bytes() {
        let mut buf = Vec::new();
        push_tail(&mut buf, b"abcdefgh", 4);
        assert_eq!(buf, b"efgh");
        push_tail(&mut buf, b"ij", 4);
        assert_eq!(buf, b"ghij");
    }

    #[test]
    fn cancel_kills_a_silent_worker_promptly() {
        let mut cfg = WorkerConfig::detect(Path::new("out"));
        if !cfg.python_exists() {
            eprintln!("worker python not available — skipping");
            return;
        }
        let script =
            std::env::temp_dir().join(format!("sculpt_silent_worker_{}.py", std::process::id()));
        std::fs::write(
            &script,
            "import sys, time\nsys.stdin.read()\ntime.sleep(30)\n",
        )
        .unwrap();
        cfg.script = script.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = Arc::clone(&cancel);
        let handle = thread::spawn(move || {
            let mut seen = 0usize;
            let res = run_blocking(
                &cfg,
                &serde_json::json!({"stage": "sleep"}),
                Some(c2.as_ref()),
                &mut |_| seen += 1,
            );
            (res, seen)
        });
        thread::sleep(Duration::from_millis(300));
        let t0 = std::time::Instant::now();
        cancel.store(true, Ordering::Relaxed);
        let (res, _) = handle.join().expect("join");
        let elapsed = t0.elapsed();
        let _ = std::fs::remove_file(&script);
        assert!(
            matches!(res, Err(PipelineError::Cancelled)),
            "expected Cancelled, got {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "cancel took {elapsed:?} on a silent worker"
        );
    }

    #[test]
    fn hello_reports_the_worker_runtime_when_available() {
        let cfg = WorkerConfig::detect(Path::new("out"));
        if !cfg.ready() {
            eprintln!(
                "worker not available at {} / {} — skipping",
                cfg.python.display(),
                cfg.script.display()
            );
            return;
        }
        let h = hello(&cfg).expect("hello");
        assert_eq!(h.worker.as_deref(), Some("sculpt-worker"));
        assert!(h.capabilities.iter().any(|c| c == "photo_to_3d"));
    }
}
