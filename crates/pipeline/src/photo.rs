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
use crate::paint;
use crate::refine;
use crate::{PipelineError, Result};

/// Stage weights of the overall progress bar (sum = 1.0). Worker stages come first, then the
/// Rust smooth refinement and publishing.
pub const STAGES: &[(&str, f32)] = &[
    ("prep", 0.02),
    ("generate", 0.42),
    ("align", 0.04),
    ("field", 0.10),
    ("exact", 0.08),
    ("detail", 0.03),
    ("label", 0.06),
    ("texture", 0.00),
    ("write", 0.02),
    ("refine", 0.15),
    ("paint", 0.04),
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
        "detail" => "крупный план: головной патч h=1",
        "texture" => "paintpbr-текстура (Hunyuan3D-2.1)",
        "refine" => "гладкая доводка силуэта (Rust)",
        "paint" => "проекция цветов фото и палитра (Rust)",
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
    let mut grid = refined_grid.unwrap_or(raw_grid);

    // 1c. photo colour projection in Rust: albedo, region styles, palette fallback (M4) and the
    // evidence map (M5). Always runs: `params.paint` is the optional worker paintpbr flag only.
    let mut paint_outcome: Option<paint::PaintOutcome> = None;
    let mut albedo_path: Option<PathBuf> = None;
    let mut evidence_path: Option<PathBuf> = None;
    {
        manager.update(job_id, |j| {
            j.stage = "paint".into();
            j.message = "проекция цветов фото на поверхность (Rust)".into();
        });
        let mut cb = |frac: f32, msg: &str| {
            manager.progress(job_id, "paint", frac, overall_progress("paint", frac), msg);
        };
        match paint::paint_job_field(&mut grid, &out_dir, &report, &mut cb) {
            Ok(out) => {
                let acc = out
                    .report
                    .pointer("/accuracy/overall")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let macro_r = out
                    .report
                    .pointer("/accuracy/macro_recall")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let styles_n = out
                    .report
                    .get("styles_updated")
                    .and_then(Value::as_array)
                    .map(|a| a.len())
                    .unwrap_or(0);
                let pal_n = out
                    .report
                    .pointer("/palette/k")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                manager.log_line(
                    job_id,
                    format!(
                        "раскраска (Rust): точность по классам {:.1} % (macro recall {:.3}), стилей обновлено {styles_n}, палитра {pal_n}, албедо {} ячеек, {:.1} с",
                        acc * 100.0,
                        macro_r,
                        out.albedo_cells,
                        out.seconds
                    ),
                );
                if let Some(obj) = report.as_object_mut() {
                    obj.insert("paint".into(), out.report.clone());
                }
                // persist the updated field (styles, palette regions and labels) in the job dir
                match sculpt_sdf::field_io::write_field(&field_src, &grid) {
                    Ok(written) => {
                        if let Some(obj) = report.as_object_mut() {
                            obj.insert("field_bytes".into(), json!(written));
                        }
                    }
                    Err(e) => {
                        manager.log_line(job_id, format!("поле после раскраски не записано: {e}"))
                    }
                }
                let report_path = out_dir.join("report.json");
                if let Err(e) = fs::write(&report_path, serde_json::to_string_pretty(&report)?) {
                    manager.log_line(job_id, format!("report.json не обновлён: {e}"));
                }
                let ap = out_dir.join(format!("{name}_albedo.bin"));
                match paint::write_albedo_bin(&ap, &out.albedo) {
                    Ok(_) => albedo_path = Some(ap),
                    Err(e) => manager.log_line(job_id, format!("albedo.bin не записан: {e}")),
                }
                let ep = out_dir.join(format!("{name}_evidence.bin"));
                match paint::write_evidence_bin(&ep, &out.evidence, &out.evidence_summary) {
                    Ok(_) => {
                        let em = out.evidence_summary.json(&[]);
                        manager.log_line(
                            job_id,
                            format!(
                                "карта доказательств: подтверждено {:.1} % (видно {:.1} %), спорно {:.1} %, синтетика {:.1} %, скрыто {:.1} %, поддержано силуэтами {:.1} %; не хватает видов: {}",
                                em["fracs"]["confirmed"].as_f64().unwrap_or(0.0) * 100.0,
                                em["visible_frac"].as_f64().unwrap_or(0.0) * 100.0,
                                em["fracs"]["disputed"].as_f64().unwrap_or(0.0) * 100.0,
                                em["fracs"]["synthetic"].as_f64().unwrap_or(0.0) * 100.0,
                                em["fracs"]["hidden"].as_f64().unwrap_or(0.0) * 100.0,
                                em["supported_frac"].as_f64().unwrap_or(0.0) * 100.0,
                                em["views_missing"].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default(),
                            ),
                        );
                        evidence_path = Some(ep);
                    }
                    Err(e) => manager.log_line(job_id, format!("evidence.bin не записан: {e}")),
                }
                paint_outcome = Some(out);
            }
            Err(e) => {
                manager.log_line(job_id, format!("раскраска не выполнена: {e}"));
                manager.progress(
                    job_id,
                    "paint",
                    1.0,
                    overall_progress("paint", 1.0),
                    "раскраска пропущена",
                );
            }
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(PipelineError::Cancelled);
    }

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
    if let Some(a) = albedo_path.as_deref().and_then(|p| artifact("albedo", p)) {
        artifacts.push(a);
    }
    let mut evidence_lib: Option<PathBuf> = None;
    if let Some(ep) = &evidence_path
        && ep.is_file()
    {
        let dst = library_dir.join(format!("{name}_evidence.bin"));
        if fs::copy(ep, &dst).is_ok() {
            evidence_lib = Some(dst);
        }
    }
    // the albedo sidecar lives next to the library model too, so the studio can colour the
    // «Цвета» mode with the photo-projected albedo instead of the flat region styles
    let mut _albedo_lib: Option<PathBuf> = None;
    if let Some(ap) = &albedo_path
        && ap.is_file()
    {
        let dst = library_dir.join(format!("{name}_albedo.bin"));
        if fs::copy(ap, &dst).is_ok() {
            _albedo_lib = Some(dst);
        }
    }
    manager.progress(
        job_id,
        "publish",
        0.15,
        overall_progress("publish", 0.15),
        "поле в библиотеке",
    );

    if let Some(a) = evidence_lib
        .as_deref()
        .and_then(|p| artifact("evidence", p))
    {
        artifacts.push(a);
    }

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
    match export_glb(&grid, &glb_path, paint_outcome.as_ref()) {
        Ok((tris, watertight, bytes, colored)) => {
            glb_info = json!({"triangles": tris, "watertight": watertight, "bytes": bytes, "vertex_colors": colored});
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
    // styled previews (region styles from the photo projection) with the studio renderer
    for (view, file) in [
        ("front", "preview_front_styled.png"),
        ("iso", "preview_iso_styled.png"),
    ] {
        match render_styled_preview(&grid, view) {
            Ok(png) => {
                let p = out_dir.join(file);
                fs::write(&p, png)?;
                if let Some(a) = artifact("preview", &p) {
                    artifacts.push(a);
                }
            }
            Err(e) => manager.log_line(job_id, format!("styled-превью {view} не отрендерено: {e}")),
        }
    }
    // albedo previews: the per-cell photo-projected colours (confirmed cells = photo colour,
    // disputed = palette, hidden = region style) — this is what `COLOR_0` of the GLB carries and
    // what a photo-painted model really looks like, independent of the flat region-style preview.
    if let Some(po) = paint_outcome.as_ref() {
        for (view, file) in [
            ("front", "preview_front_albedo.png"),
            ("iso", "preview_iso_albedo.png"),
        ] {
            match render_albedo_preview(&grid, po, view) {
                Ok(png) => {
                    let p = out_dir.join(file);
                    fs::write(&p, png)?;
                    if let Some(a) = artifact("preview", &p) {
                        artifacts.push(a);
                    }
                }
                Err(e) => {
                    manager.log_line(job_id, format!("albedo-превью {view} не отрендерено: {e}"))
                }
            }
        }
    }
    // 2b. optional paintpbr textured GLB produced by the worker
    let mut textured_info = json!({});
    if report.pointer("/paintpbr/mode").and_then(Value::as_str) == Some("paintpbr")
        && let Some(glb) = report.pointer("/paintpbr/glb").and_then(Value::as_str)
        && Path::new(glb).is_file()
    {
        let dst = out_dir.join(format!("{name}_textured.glb"));
        match fs::copy(glb, &dst) {
            Ok(_) => {
                textured_info = json!({"bytes": file_bytes(&dst), "source": glb});
                if let Some(a) = artifact("textured_glb", &dst) {
                    artifacts.push(a);
                }
            }
            Err(e) => manager.log_line(job_id, format!("текстурированный GLB не скопирован: {e}")),
        }
    }

    // 2c. close-up detail patch (local h=1 mm field from the worker) published next to the model
    let mut detail_metrics = Value::Null;
    let detail_field_path = out_dir.join(format!("{name}_head.field"));
    if detail_field_path.is_file() {
        match sculpt_sdf::field_io::read_field(&detail_field_path) {
            Ok(mut pg) => {
                // carry the main model's photo-estimated region styles over to the patch
                let style_ids: Vec<(u16, String)> =
                    pg.regions.iter().map(|r| (r.id, r.name.clone())).collect();
                for (id, rname) in style_ids {
                    if let Some(mr) = grid.region_by_name(&rname) {
                        let st = grid.style(mr.id);
                        pg.set_style(id, Some(st));
                    }
                }
                let pstats = pg.stats();
                let pbounds = pg.bounds_mm();
                let pbytes =
                    sculpt_sdf::field_io::write_field(&detail_field_path, &pg).unwrap_or(0);
                let lib_patch = library_dir.join(format!("{name}_head.field"));
                let _ = fs::copy(&detail_field_path, &lib_patch);
                let mut dglb_info = json!({});
                let dglb = out_dir.join(format!("{name}_head.glb"));
                match export_glb(&pg, &dglb, paint_outcome.as_ref()) {
                    Ok((tris, wt, bytes, colored)) => {
                        dglb_info = json!({"triangles": tris, "watertight": wt, "bytes": bytes, "vertex_colors": colored});
                        if let Some(a) = artifact("detail_glb", &dglb) {
                            artifacts.push(a);
                        }
                    }
                    Err(e) => manager
                        .log_line(job_id, format!("GLB головного патча не экспортирован: {e}")),
                }
                for (view, file) in [
                    ("front", "preview_head_front.png"),
                    ("iso", "preview_head_iso.png"),
                    ("front", "preview_head_styled.png"),
                ] {
                    let styled = file.ends_with("_styled.png");
                    match render_preview_sized(&pg, view, 512, styled) {
                        Ok(png) => {
                            let p = out_dir.join(file);
                            fs::write(&p, png)?;
                            if let Some(a) = artifact("detail_preview", &p) {
                                artifacts.push(a);
                            }
                        }
                        Err(e) => {
                            manager.log_line(job_id, format!("превью головного патча {view}: {e}"))
                        }
                    }
                }
                if let Some(a) = artifact("detail_field", &lib_patch) {
                    artifacts.push(a);
                }
                manager.log_line(
                    job_id,
                    format!(
                        "локальный h={} патч головы: models/{name}_head.field ({} блоков, GLB {} треуг.)",
                        pg.h, pstats.band_blocks, dglb_info["triangles"]
                    ),
                );
                detail_metrics = json!({
                    "h_mm": pg.h,
                    "regions": pg.regions.len(),
                    "band_blocks": pstats.band_blocks,
                    "solid_blocks": pstats.solid_blocks,
                    "bytes": pbytes,
                    "bounds_mm": pbounds.map(|b| json!({"min": b.min.to_array(), "max": b.max.to_array()})),
                    "library_model": format!("models/{name}_head.field"),
                    "glb": dglb_info,
                });
            }
            Err(e) => manager.log_line(job_id, format!("головной патч не прочитан: {e}")),
        }
    }
    if let Some(obj) = report.as_object_mut() {
        obj.insert("publish_detail".into(), detail_metrics.clone());
        obj.insert("publish_textured".into(), textured_info.clone());
    }
    let report_path = out_dir.join("report.json");
    let _ = fs::write(&report_path, serde_json::to_string_pretty(&report)?);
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
        "paint": paint_summary(paint_outcome.as_ref().map(|p| &p.report)),
        "evidence_map": report.pointer("/paint/evidence_map").cloned().unwrap_or(Value::Null),
        "detail": detail_metrics,
        "detail_worker": detail_summary(report.get("detail")),
        "paintpbr": paintpbr_summary(&report, &textured_info),
        "timings_s": pick("timings_s"),
        "total_s": pick("total_s"),
        "rust_refine_s": sr.get("total_s").cloned().unwrap_or(Value::Null),
        "rust_paint_s": paint_outcome.as_ref().map(|p| json!((p.seconds * 10.0).round() / 10.0)).unwrap_or(Value::Null),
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
    paint_outcome: Option<&paint::PaintOutcome>,
) -> std::result::Result<(usize, bool, u64, bool), String> {
    let mesh = grid.extract_mesh();
    if mesh.triangles.is_empty() {
        return Err("empty mesh".into());
    }
    let colored = paint_outcome.is_some();
    match paint_outcome {
        Some(p) => {
            let cols = paint::vertex_colours(grid, p, &mesh);
            sculpt_sdf::export::write_glb_vertex_colors(path, &mesh, &cols)
                .map_err(|e| e.to_string())?;
        }
        None => {
            sculpt_sdf::export::write_glb(path, &mesh).map_err(|e| e.to_string())?;
        }
    }
    Ok((
        mesh.triangles.len(),
        mesh.is_watertight(),
        file_bytes(path),
        colored,
    ))
}

/// Compact `paint` summary for the job list (the full report lives in `report.json`).
fn paint_summary(report: Option<&Value>) -> Value {
    let Some(r) = report else {
        return Value::Null;
    };
    json!({
        "overall_accuracy": r.pointer("/accuracy/overall").cloned().unwrap_or(Value::Null),
        "macro_recall": r.pointer("/accuracy/macro_recall").cloned().unwrap_or(Value::Null),
        "majority_overall": r.pointer("/accuracy/majority_overall").cloned().unwrap_or(Value::Null),
        "style_accuracy": r.pointer("/style_accuracy/overall").cloned().unwrap_or(Value::Null),
        "per_class": r.pointer("/accuracy/per_class").cloned().unwrap_or(Value::Null),
        "per_view": r.pointer("/accuracy/per_view").cloned().unwrap_or(Value::Null),
        "confirmed_frac": r.get("confirmed_frac").cloned().unwrap_or(Value::Null),
        "disputed_frac": r.get("disputed_frac").cloned().unwrap_or(Value::Null),
        "inferred_frac": r.get("inferred_frac").cloned().unwrap_or(Value::Null),
        "styles_updated": r.get("styles_updated").and_then(Value::as_array).map(|a| a.len()),
        "palette": r.pointer("/palette/k").cloned().unwrap_or(Value::Null),
        "seconds": r.get("seconds").cloned().unwrap_or(Value::Null),
    })
}

fn render_preview(grid: &sculpt_sdf::Grid, view: &str) -> std::result::Result<Vec<u8>, String> {
    render_preview_sized(grid, view, 384, false)
}

fn render_preview_sized(
    grid: &sculpt_sdf::Grid,
    view: &str,
    size_px: u32,
    styled: bool,
) -> std::result::Result<Vec<u8>, String> {
    let dir = sculpt_render::parse_view(view).ok_or_else(|| format!("unknown view {view}"))?;
    let opts = sculpt_render::RenderOptions {
        mode: sculpt_render::RenderMode::Clay,
        size_px,
        extent_mm: None,
    };
    let img = if styled {
        sculpt_render::render_view_styled(grid, dir, &opts)
    } else {
        sculpt_render::render_view(grid, dir, &opts)
    };
    Ok(img.png)
}

/// Compact worker `detail` summary (close-up alignment, patch and graft metrics).
fn detail_summary(detail: Option<&Value>) -> Value {
    let Some(d) = detail else {
        return Value::Null;
    };
    if d.get("available").and_then(Value::as_bool) != Some(true) {
        return json!({
            "available": false,
            "reason": d.get("reason").cloned().or_else(|| d.get("error").cloned()).unwrap_or(Value::Null),
        });
    }
    json!({
        "available": true,
        "photo": d.pointer("/photo/image").cloned().unwrap_or(Value::Null),
        "front_iou": d.pointer("/align/front_iou").cloned().unwrap_or(Value::Null),
        "side_iou": d.pointer("/align/side_iou").cloned().unwrap_or(Value::Null),
        "scale": d.pointer("/align/scale").cloned().unwrap_or(Value::Null),
        "scale_y": d.pointer("/align/scale_y").cloned().unwrap_or(Value::Null),
        "patch_shape": d.pointer("/patch/shape").cloned().unwrap_or(Value::Null),
        "h_mm": d.pointer("/patch/h_mm").cloned().unwrap_or(Value::Null),
        "graft_applied": d.pointer("/graft/applied").cloned().unwrap_or(Value::Null),
        "graft_target_before": d.pointer("/graft/target_iou_before").cloned().unwrap_or(Value::Null),
        "graft_target_after": d.pointer("/graft/target_iou_after").cloned().unwrap_or(Value::Null),
        "graft_z_cut_mm": d.pointer("/graft/z_cut_mm").cloned().unwrap_or(Value::Null),
        "seconds": d.pointer("/patch/seconds").cloned().unwrap_or(Value::Null),
    })
}

/// Compact `paintpbr` summary (mode, reason, seconds, textured GLB).
fn paintpbr_summary(report: &Value, textured: &Value) -> Value {
    let Some(p) = report.get("paintpbr") else {
        return Value::Null;
    };
    if p.get("requested").and_then(Value::as_bool) != Some(true) {
        return json!({"requested": false, "mode": "off"});
    }
    json!({
        "requested": true,
        "mode": p.get("mode").cloned().unwrap_or(Value::Null),
        "reason": p.get("reason").cloned().unwrap_or(Value::Null),
        "seconds": p.get("seconds").cloned().unwrap_or(Value::Null),
        "glb_info": p.get("glb_info").cloned().unwrap_or(Value::Null),
        "textured_glb": textured,
    })
}

fn render_styled_preview(
    grid: &sculpt_sdf::Grid,
    view: &str,
) -> std::result::Result<Vec<u8>, String> {
    let dir = sculpt_render::parse_view(view).ok_or_else(|| format!("unknown view {view}"))?;
    let opts = sculpt_render::RenderOptions {
        mode: sculpt_render::RenderMode::Clay,
        size_px: 384,
        extent_mm: None,
    };
    Ok(sculpt_render::render_view_styled(grid, dir, &opts).png)
}

/// Orthographic preview coloured by the per-cell albedo map (`paint::PaintOutcome::albedo`):
/// photo colours on confirmed cells, palette colours on disputed ones and the region style
/// colour on hidden cells. Neutral grey is used only where no albedo cell is near the hit.
fn render_albedo_preview(
    grid: &sculpt_sdf::Grid,
    outcome: &paint::PaintOutcome,
    view: &str,
) -> std::result::Result<Vec<u8>, String> {
    let dir = sculpt_render::parse_view(view).ok_or_else(|| format!("unknown view {view}"))?;
    let opts = sculpt_render::RenderOptions {
        mode: sculpt_render::RenderMode::Clay,
        size_px: 384,
        extent_mm: None,
    };
    Ok(
        sculpt_render::render_view_textured(grid, dir, &opts, |p, _n| {
            Some(outcome.colour_at(p, [128, 128, 128]))
        })
        .png,
    )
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
