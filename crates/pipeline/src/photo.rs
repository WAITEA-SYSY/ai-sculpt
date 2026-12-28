//! The `photo_to_3d` job: run the worker (prep -> generation -> alignment -> raw field ->
//! labels), refine the field smoothly in Rust (two cage passes, see [`crate::refine`]), then
//! publish the result: `.field` into the library, GLB export, clay previews and metrics.
//!
//! Rust owns everything after the raw field: smooth silhouette refinement, field validation,
//! mesh export (Dual Contouring, watertight check), previews (the same renderer as the studio)
//! and library placement.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use crate::job::{Job, JobArtifact, PipelineManager, now_ms};
use crate::neuro::{self, WorkerConfig, WorkerLine};
use crate::refine;
use crate::{PipelineError, Result};

/// Stage weights of the overall progress bar (sum = 1.0). Worker stages come first, then the
/// Rust smooth refinement and publishing.
pub const STAGES: &[(&str, f32)] = &[
    ("prep", 0.02),
    ("generate", 0.44),
    ("align", 0.04),
    ("field", 0.12),
    ("exact", 0.10),
    ("label", 0.06),
    ("write", 0.02),
    ("refine", 0.16),
    ("publish", 0.04),
];

/// Maps a worker stage fraction to the overall job progress.
pub fn overall_progress(stage: &str, frac: f32) -> f32 {
    let mut acc = 0.0f32;
    for (s, w) in STAGES {
        if *s == stage {
            return (acc + w * frac.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        }
        acc += w;
    }
    acc.min(0.99)
}

/// Human-readable stage title for logs.
pub fn stage_title(stage: &str) -> &'static str {
    match stage {
        "prep" => "анализ фото и подготовка видов",
        "generate" => "генерация формы (Hunyuan3D-2mv)",
        "align" => "выравнивание и выбор seed",
        "field" => "SDF-поле (EDT)",
        "exact" => "точное расстояние в band",
        "refine" => "гладкая доводка силуэта (Rust)",
        "label" => "раскраска регионов",
        "write" => "запись .field",
        "publish" => "публикация модели",
        _ => "выполнение",
    }
}

/// Makes a library-safe model name out of a free-form string.
pub fn sanitize_name(name: &str) -> String {
    let trimmed = name.trim().trim_end_matches(".field");
    let mut out = String::new();
    for ch in trimmed.chars() {
        if ch.is_alphanumeric() || matches!(ch, ' ' | '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
        if out.chars().count() >= 64 {
            break;
        }
    }
    let out = out.trim().trim_start_matches('.').to_string();
    if out.is_empty() { "model".into() } else { out }
}

fn file_bytes(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn artifact(kind: &str, path: &Path) -> Option<JobArtifact> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    Some(JobArtifact {
        kind: kind.to_string(),
        name,
        path: path.to_string_lossy().replace('\\', "/"),
        bytes: file_bytes(path),
    })
}

/// Builds the worker request from the job parameters:
/// `{"stage", "out_dir", "photos" | "views", "primary"?, "params": {name, steps, ..., refine}}`.
///
/// Since M3 the silhouette refinement is done smoothly in Rust, so the worker is asked to skip
/// its hull/median refinement (`"refine": "none"`) unless the job explicitly requests otherwise.
/// The worker still exports the agreed target silhouettes (`refs/<view>_target.png`) for Rust.
pub fn worker_request(job: &Job) -> Result<Value> {
    let mut req = serde_json::Map::new();
    req.insert("stage".into(), json!("photo_to_3d"));
    req.insert("out_dir".into(), json!(job.out_dir));
    let views = job.params.get("views").filter(|v| !v.is_null());
    let photos = job.params.get("photos").filter(|v| !v.is_null());
    if views.is_none() && photos.is_none() {
        return Err(PipelineError::Config(
            "job params have no `photos` or `views`".into(),
        ));
    }
    if let Some(v) = views {
        req.insert("views".into(), v.clone());
    }
    if let Some(p) = photos {
        req.insert("photos".into(), p.clone());
    }
    if let Some(p) = job.params.get("primary").filter(|v| !v.is_null()) {
        req.insert("primary".into(), p.clone());
    }
    let mut params = match job
        .params
        .get("params")
        .cloned()
        .unwrap_or_else(|| json!({}))
    {
        Value::Object(m) => Value::Object(m),
        _ => json!({}),
    };
    // the worker builds `<name>.field` inside its out_dir: never pass a raw (path-like) name through
    if let Some(m) = params.as_object_mut() {
        m.insert("name".into(), json!(sanitize_name(&job.name)));
        m.entry("refine").or_insert_with(|| json!("none"));
    }
    req.insert("params".into(), params);
    Ok(Value::Object(req))
}

/// Runs a `photo_to_3d` job end to end.
pub fn run(
    manager: &PipelineManager,
    job_id: &str,
    job: &Job,
    cfg: &WorkerConfig,
    cancel: &AtomicBool,
) -> Result<()> {
    let out_dir = manager.job_dir(job_id);
    fs::create_dir_all(&out_dir)?;
    let request = worker_request(job)?;
    fs::write(
        out_dir.join("request.json"),
        serde_json::to_string_pretty(&request)?,
    )?;

    // 1. worker (prep ... raw field + targets + labels)
    let mut result: Option<Value> = None;
    let mut last_stage = String::new();
    {
        let mut on_line = |line: &WorkerLine| match line {
            WorkerLine::Progress {
                stage,
                frac,
                message,
            } => {
                if *stage != last_stage {
                    last_stage = stage.clone();
                    manager.log_line(job_id, format!("[{}] {}", stage_title(stage), message));
                }
                let ov = overall_progress(stage, *frac);
                manager.progress(job_id, stage, *frac, ov, message);
            }
            WorkerLine::Result(v) => result = Some(v.clone()),
            WorkerLine::Error { message, .. } => {
                manager.log_line(job_id, format!("[worker error] {message}"));
            }
            WorkerLine::Hello(_) | WorkerLine::Other => {}
        };
        let res = neuro::run_blocking(cfg, &request, Some(cancel), &mut on_line);
        if cancel.load(Ordering::Relaxed) || matches!(res, Err(PipelineError::Cancelled)) {
            return Err(PipelineError::Cancelled);
        }
        let res = res?;
        if result.is_none() {
            result = Some(res);
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(PipelineError::Cancelled);
    }
    let result = result.ok_or_else(|| PipelineError::Worker("worker returned no result".into()))?;
    let mut report = result.get("report").cloned().unwrap_or(Value::Null);
    let field_src = PathBuf::from(
        result
            .get("field")
            .and_then(Value::as_str)
            .ok_or_else(|| PipelineError::Worker("worker result has no field path".into()))?,
    );
    if !field_src.is_file() {
        return Err(PipelineError::Worker(format!(
            "worker field not found: {}",
            field_src.display()
        )));
    }
    let raw_grid = sculpt_sdf::field_io::read_field(&field_src).map_err(|e| {
        PipelineError::Worker(format!("field {} is unreadable: {e}", field_src.display()))
    })?;
    let name = sanitize_name(&job.name);

    // 1b. smooth silhouette refinement in Rust (coarse + fine cage passes)
    let mut refined_grid: Option<sculpt_sdf::Grid> = None;
    let mut smooth_json: Option<Value> = None;
    let mut raw_field_path: Option<PathBuf> = None;
    let rounds = refine::rounds_override(&job.params);
    if rounds == Some(0) {
        manager.log_line(job_id, "гладкая доводка Rust отключена (refine_rounds = 0)");
    } else {
        manager.update(job_id, |j| {
            j.stage = "refine".into();
            j.message = "гладкая доводка силуэта (Rust)".into();
        });
        let mut last_log = String::new();
        let mut cb = |frac: f32, msg: &str| {
            let ov = overall_progress("refine", frac);
            manager.progress(
                job_id,
                "refine",
                frac,
                ov,
                &format!("гладкая доводка: {msg}"),
            );
            if msg != last_log {
                if msg.contains("round") || msg.ends_with("done") {
                    manager.log_line(job_id, format!("[гладкая доводка] {msg}"));
                }
                last_log = msg.to_string();
            }
            let _ = cancel;
        };
        let (cr, fr) = match rounds {
            Some(n) => (Some(n), Some(n)),
            None => (None, None),
        };
        let outcome = refine::refine_job_field(&raw_grid, &out_dir, &report, cr, fr, &mut cb);
        if cancel.load(Ordering::Relaxed) {
            return Err(PipelineError::Cancelled);
        }
        let sr = refine::outcome_json(&outcome);
        match &outcome.skipped {
            Some(why) => manager.log_line(job_id, format!("гладкая доводка: пропуск ({why})")),
            None => {
                manager.log_line(
                    job_id,
                    format!(
                        "гладкая доводка (Rust, {}): IoU по целям {:.4} → {:.4}, по сырым маскам {:.4} → {:.4} за {:.1} с",
                        outcome.chosen,
                        outcome.coarse.before_mean_target,
                        outcome.report.after_mean_target,
                        outcome.coarse.before_mean_raw,
                        outcome.report.after_mean_raw,
                        outcome.total_s
                    ),
                );
                if outcome.chosen != "none" && outcome.report.after_mean_target > 0.0 {
                    // keep the raw worker field next to the refined one, then overwrite the job field
                    let rp = out_dir.join(format!("{name}_raw.field"));
                    fs::copy(&field_src, &rp)?;
                    let written = sculpt_sdf::field_io::write_field(&field_src, &outcome.grid)
                        .map_err(|e| {
                            PipelineError::Worker(format!("cannot write refined field: {e}"))
                        })?;
                    manager.log_line(
                        job_id,
                        format!(
                            "поле после доводки: {} ({:.1} МБ); сырое поле: {}",
                            field_src.display(),
                            written as f64 / 1e6,
                            rp.display()
                        ),
                    );
                    refined_grid = Some(outcome.grid);
                    raw_field_path = Some(rp);
                }
            }
        }
        if let Some(obj) = report.as_object_mut() {
            obj.insert("smooth_refine".into(), sr.clone());
            if refined_grid.is_some() {
                obj.insert("field_bytes".into(), json!(file_bytes(&field_src)));
            }
        }
        let report_path = out_dir.join("report.json");
        fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
        smooth_json = Some(sr);
        manager.progress(
            job_id,
            "refine",
            1.0,
            overall_progress("refine", 1.0),
            "гладкая доводка завершена",
        );
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(PipelineError::Cancelled);
    }
    let grid = refined_grid.unwrap_or(raw_grid);

    // 2. publish: validate field, export GLB, render previews, copy into the library
    manager.update(job_id, |j| {
        j.stage = "publish".into();
        j.message = "публикация модели".into();
    });
    manager.progress(
        job_id,
        "publish",
        0.02,
        overall_progress("publish", 0.02),
        "поле готово",
    );
    let stats = grid.stats();
    let bounds = grid.bounds_mm();
    let library_dir = manager.out_root().join("models");
    fs::create_dir_all(&library_dir)?;
    let library_path = library_dir.join(format!("{name}.field"));
    if library_path != field_src {
        fs::copy(&field_src, &library_path)?;
    }
    let mut artifacts: Vec<JobArtifact> = Vec::new();
    if let Some(a) = artifact("field", &library_path) {
        artifacts.push(a);
    }
    if let Some(a) = raw_field_path
        .as_deref()
        .and_then(|p| artifact("field_raw", p))
    {
        artifacts.push(a);
    }
    manager.progress(
        job_id,
        "publish",
        0.15,
        overall_progress("publish", 0.15),
        "поле в библиотеке",
    );

    // GLB export from the field (Dual Contouring, the same mesh the studio exports)
    manager.progress(
        job_id,
        "publish",
        0.25,
        overall_progress("publish", 0.25),
        "экспорт GLB",
    );
    let mut glb_info = json!({});
    let glb_path = out_dir.join(format!("{name}.glb"));
    match export_glb(&grid, &glb_path) {
        Ok((tris, watertight, bytes)) => {
            glb_info = json!({"triangles": tris, "watertight": watertight, "bytes": bytes});
            manager.log_line(
                job_id,
                format!(
                    "GLB: {tris} треугольников, watertight={watertight}, {} МБ",
                    bytes / 1_000_000
                ),
            );
            if let Some(a) = artifact("glb", &glb_path) {
                artifacts.push(a);
            }
        }
        Err(e) => manager.log_line(job_id, format!("GLB не экспортирован: {e}")),
    }
    manager.progress(
        job_id,
        "publish",
        0.75,
        overall_progress("publish", 0.75),
        "превью",
    );

    // clay previews with the studio renderer
    for (view, file) in [("front", "preview_front.png"), ("iso", "preview_iso.png")] {
        match render_preview(&grid, view) {
            Ok(png) => {
                let p = out_dir.join(file);
                fs::write(&p, png)?;
                if let Some(a) = artifact("preview", &p) {
                    artifacts.push(a);
                }
            }
            Err(e) => manager.log_line(job_id, format!("превью {view} не отрендерено: {e}")),
        }
    }
    let report_path = out_dir.join("report.json");
    if report_path.is_file()
        && let Some(a) = artifact("report", &report_path)
    {
        artifacts.push(a);
    }

    // 3. metrics snapshot for the job list (final = refined field; before = raw field)
    let pick = |k: &str| report.get(k).cloned().unwrap_or(Value::Null);
    let sr = smooth_json.clone().unwrap_or(Value::Null);
    let after_t = sr
        .get("after_iou_target")
        .cloned()
        .unwrap_or_else(|| pick("iou_targets"));
    let after_r = sr
        .get("after_iou_raw")
        .cloned()
        .unwrap_or_else(|| pick("iou_raw"));
    let after_tm = sr
        .get("after_mean_target")
        .cloned()
        .unwrap_or_else(|| pick("iou_targets_mean"));
    let after_rm = sr
        .get("after_mean_raw")
        .cloned()
        .unwrap_or_else(|| pick("iou_raw_mean"));
    let sr_summary = if sr.is_object() {
        json!({
            "chosen": sr.get("chosen").cloned().unwrap_or(Value::Null),
            "skipped": sr.get("skipped").cloned().unwrap_or(Value::Null),
            "total_s": sr.get("total_s").cloned().unwrap_or(Value::Null),
            "coarse_s": sr.get("coarse_s").cloned().unwrap_or(Value::Null),
            "fine_s": sr.get("fine_s").cloned().unwrap_or(Value::Null),
            "symmetry": sr.get("symmetry").cloned().unwrap_or(Value::Null),
            "target_asymmetry": sr.get("target_asymmetry").cloned().unwrap_or(Value::Null),
            "before_mean_target": sr.get("before_mean_target").cloned().unwrap_or(Value::Null),
            "after_mean_target": sr.get("after_mean_target").cloned().unwrap_or(Value::Null),
            "before_mean_raw": sr.get("before_mean_raw").cloned().unwrap_or(Value::Null),
            "after_mean_raw": sr.get("after_mean_raw").cloned().unwrap_or(Value::Null),
            "max_disp_mm": sr.get("max_disp_mm").cloned().unwrap_or(Value::Null),
            "mean_disp_mm": sr.get("mean_disp_mm").cloned().unwrap_or(Value::Null),
            "coarse_cage_mm": sr.pointer("/coarse/cage_mm").cloned().unwrap_or(Value::Null),
            "fine_cage_mm": sr.pointer("/fine/cage_mm").cloned().unwrap_or(Value::Null),
            "coarse_rounds": sr.pointer("/coarse/history").and_then(Value::as_array).map(|a| a.len()),
            "fine_rounds": sr.pointer("/fine/history").and_then(Value::as_array).map(|a| a.len()),
        })
    } else {
        Value::Null
    };
    let metrics = json!({
        "mode": pick("mode"),
        "refine_mode": pick("refine_mode"),
        "primary": pick("primary"),
        "symmetric": pick("symmetric"),
        "views_observed": pick("views_present"),
        "views_mirrored": pick("views_mirrored"),
        "evidence": pick("evidence"),
        "seed_selection": pick("seed_selection"),
        "iou_raw": after_r,
        "iou_raw_mean": after_rm,
        "iou_targets": after_t,
        "iou_targets_mean": after_tm,
        "iou_raw_before_refine": sr
            .get("before_iou_raw")
            .cloned()
            .unwrap_or_else(|| pick("iou_raw_before_refine")),
        "iou_targets_before": sr.get("before_iou_target").cloned().unwrap_or(Value::Null),
        "worker_iou_raw": pick("iou_raw"),
        "worker_iou_targets_mean": pick("iou_targets_mean"),
        "smooth_refine": sr_summary,
        "timings_s": pick("timings_s"),
        "total_s": pick("total_s"),
        "rust_refine_s": sr.get("total_s").cloned().unwrap_or(Value::Null),
        "generate": report.get("generate").map(|g| json!({
            "verts": g.get("verts").cloned().unwrap_or(Value::Null),
            "faces": g.get("faces").cloned().unwrap_or(Value::Null),
            "octree": g.get("octree").cloned().unwrap_or(Value::Null),
            "steps": g.get("steps").cloned().unwrap_or(Value::Null),
            "seed": g.get("seed").cloned().unwrap_or(Value::Null),
            "seconds": g.get("seconds_total").cloned().unwrap_or(Value::Null),
        })).unwrap_or(Value::Null),
        "field": {
            "regions": grid.regions.len(),
            "h_mm": grid.h,
            "band_blocks": stats.band_blocks,
            "solid_blocks": stats.solid_blocks,
            "bytes": file_bytes(&library_path),
            "bounds_mm": bounds.map(|b| json!({"min": b.min.to_array(), "max": b.max.to_array()})),
        },
        "glb": glb_info,
        "library_path": library_path.to_string_lossy().replace('\\', "/"),
        "library_model": format!("models/{name}.field"),
        "worker_seconds": result.get("seconds").cloned().unwrap_or(Value::Null),
    });

    let tgt_mean = metrics
        .get("iou_targets_mean")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let raw_mean = metrics
        .get("iou_raw_mean")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    manager.progress(
        job_id,
        "publish",
        1.0,
        overall_progress("publish", 1.0),
        "модель опубликована",
    );
    manager.log_line(
        job_id,
        format!(
            "модель опубликована: models/{name}.field (IoU по целям {tgt_mean:.4}, по сырым маскам {raw_mean:.4})"
        ),
    );
    manager.update(job_id, |j| {
        j.artifacts = artifacts;
        j.metrics = metrics;
        j.finished_ms = Some(now_ms());
    });
    Ok(())
}

fn export_glb(
    grid: &sculpt_sdf::Grid,
    path: &Path,
) -> std::result::Result<(usize, bool, u64), String> {
    let mesh = grid.extract_mesh();
    if mesh.triangles.is_empty() {
        return Err("empty mesh".into());
    }
    sculpt_sdf::export::write_glb(path, &mesh).map_err(|e| e.to_string())?;
    Ok((mesh.triangles.len(), mesh.is_watertight(), file_bytes(path)))
}

fn render_preview(grid: &sculpt_sdf::Grid, view: &str) -> std::result::Result<Vec<u8>, String> {
    let dir = sculpt_render::parse_view(view).ok_or_else(|| format!("unknown view {view}"))?;
    let opts = sculpt_render::RenderOptions {
        mode: sculpt_render::RenderMode::Clay,
        size_px: 384,
        extent_mm: None,
    };
    Ok(sculpt_render::render_view(grid, dir, &opts).png)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_weights_sum_to_one_and_progress_is_monotonic() {
        let sum: f32 = STAGES.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-5, "weights sum to {sum}");
        let mut prev = 0.0;
        for (stage, w) in STAGES {
            for k in 0..=10 {
                let p = overall_progress(stage, k as f32 / 10.0);
                assert!(p + 1e-6 >= prev, "{stage} {k}: {p} < {prev}");
                assert!(p <= 1.0 + 1e-6);
                prev = p;
            }
            let _ = w;
        }
        assert!((overall_progress("publish", 1.0) - 1.0).abs() < 1e-6);
        assert!(overall_progress("unknown", 1.0) <= 0.99);
        // worker stages come before the Rust refinement and publishing
        let pos = |name: &str| STAGES.iter().position(|(s, _)| *s == name).unwrap();
        assert!(pos("write") < pos("refine"));
        assert!(pos("refine") < pos("publish"));
        assert!(pos("label") < pos("write"));
    }

    #[test]
    fn sanitize_name_keeps_safe_characters() {
        assert_eq!(sanitize_name("  Drifter V22  "), "Drifter V22");
        assert_eq!(sanitize_name("a/b:c*"), "a_b_c_");
        assert_eq!(sanitize_name("model.field"), "model");
        assert_eq!(sanitize_name("..."), "model");
        assert_eq!(sanitize_name(""), "model");
    }

    fn test_job() -> Job {
        Job {
            id: "x".into(),
            kind: "photo_to_3d".into(),
            name: "x".into(),
            status: crate::JobStatus::Queued,
            created_ms: 0,
            started_ms: None,
            finished_ms: None,
            progress: 0.0,
            stage: String::new(),
            message: String::new(),
            events: vec![],
            params: json!({"params": {"name": "x"}}),
            inputs: vec![],
            artifacts: vec![],
            metrics: json!({}),
            error: None,
            log: vec![],
            out_dir: "x".into(),
        }
    }

    #[test]
    fn worker_request_requires_views() {
        let job = test_job();
        assert!(worker_request(&job).is_err());
        let mut job2 = job.clone();
        job2.params = json!({"views": {"front": {"image": "a.png"}}, "params": {"steps": 8}});
        let req = worker_request(&job2).unwrap();
        assert_eq!(req["stage"], "photo_to_3d");
        assert_eq!(req["params"]["steps"], 8);
        // the hull refinement is skipped in favour of the Rust smooth refinement
        assert_eq!(req["params"]["refine"], "none");
        assert!(req["views"]["front"]["image"].is_string());
    }

    #[test]
    fn worker_request_respects_explicit_refine_mode() {
        let mut job = test_job();
        job.params = json!({
            "views": {"front": {"image": "a.png"}},
            "params": {"steps": 8, "refine": "hull"}
        });
        let req = worker_request(&job).unwrap();
        assert_eq!(req["params"]["refine"], "hull");
        job.params = json!({
            "photos": ["a.png"],
            "params": {"refine_rounds": 4}
        });
        let req = worker_request(&job).unwrap();
        assert_eq!(req["params"]["refine"], "none");
        assert_eq!(req["params"]["refine_rounds"], 4);
    }

    #[test]
    fn worker_request_auto_photos_with_primary() {
        let mut job = test_job();
        job.name = "drifter m2".into();
        job.params = json!({"photos": ["a.png", {"path": "b.png", "view": "left"}], "primary": "left", "params": {"seed_count": 2}});
        let req = worker_request(&job).unwrap();
        assert!(req.get("views").is_none());
        assert_eq!(req["photos"].as_array().map(|a| a.len()), Some(2));
        assert_eq!(req["photos"][1]["view"], "left");
        assert_eq!(req["primary"], "left");
        assert_eq!(req["params"]["seed_count"], 2);
        assert_eq!(req["params"]["name"], "drifter m2");
        assert_eq!(req["params"]["refine"], "none");
        job.params = json!({"photos": [], "primary": 1, "params": {}});
        let req = worker_request(&job).unwrap();
        assert_eq!(req["primary"], 1);
        assert!(req.get("views").is_none());
    }

    #[test]
    fn worker_request_sanitizes_the_model_name() {
        let mut job = test_job();
        job.name = "../evil name".into();
        job.params = json!({"views": {"front": {"image": "a.png"}}, "params": {"name": "../evil name", "steps": 8}});
        let req = worker_request(&job).unwrap();
        assert_eq!(req["params"]["name"], "_evil name");
    }

    #[test]
    fn refine_rounds_override_parses_params() {
        assert_eq!(
            refine::rounds_override(&json!({"params": {"steps": 8}})),
            None
        );
        assert_eq!(
            refine::rounds_override(&json!({"params": {"refine_rounds": 0}})),
            Some(0)
        );
        assert_eq!(
            refine::rounds_override(&json!({"params": {"refine_rounds": 4}})),
            Some(4)
        );
        assert_eq!(refine::rounds_override(&json!({})), None);
    }

    #[test]
    fn target_views_are_ordered_and_include_mirrors() {
        let rep = json!({"views_geom": ["front", "left", "right", "back"]});
        assert_eq!(
            refine::target_views(&rep),
            vec!["front", "left", "right", "back"]
        );
        let rep = json!({"views_present": ["back", "front"], "views_mirrored": {"left": "right", "right": "left"}});
        assert_eq!(
            refine::target_views(&rep),
            vec!["front", "left", "right", "back"]
        );
        let rep = json!({});
        assert!(refine::target_views(&rep).is_empty());
    }
}
