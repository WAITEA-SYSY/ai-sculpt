//! Smooth silhouette refinement of the worker's raw field (M3).
//!
//! The worker generates the shape and writes the raw `.field` plus the canonical agreed target
//! silhouettes (`refs/<view>_target.png`) and raw evidence masks (`refs/<view>_mask.png`). This
//! module refines the field in two [`sculpt_refs::smooth_refine`] passes:
//!
//! 1. **coarse** — 22 mm B-spline control cage, strong bending/ARAP regularization, sample-based
//!    contour and interior-retraction constraints (large smooth deformation);
//! 2. **fine** — 16 mm cage, weaker regularization and dense per-pixel contour constraints
//!    (small local corrections; best round by mean target IoU is kept).
//!
//! Both passes warp the *base* field through the accumulated cage displacement
//! (`phi'(p) = phi(p - d(p))`), so the surface stays smooth (no hulls, patches or median filters)
//! and keeps its topology. Every pass reports honest before/after silhouette metrics against the
//! agreed targets and the raw evidence masks.

use std::path::Path;
use std::time::Instant;

use sculpt_refs::deform::{
    RefineOptions, RefineReport, RefineView, Symmetry, canonical_view, smooth_refine,
};
use sculpt_refs::{RefImage, load_mask};
use sculpt_sdf::Grid;
use serde_json::{Value, json};

/// Canonical view order of the agreed targets.
pub const VIEW_ORDER: [&str; 4] = ["front", "left", "right", "back"];

/// Outcome of the smooth refinement of one job.
pub struct RefineOutcome {
    /// The refined field (the better of the two stages / rounds).
    pub grid: Grid,
    /// Report of the chosen stage (its `before`/`after` are the overall metrics).
    pub report: RefineReport,
    pub coarse: RefineReport,
    pub fine: Option<RefineReport>,
    pub coarse_s: f32,
    pub fine_s: f32,
    pub total_s: f32,
    pub chosen: &'static str,
    pub skipped: Option<String>,
}

/// Reads the optional `refine_rounds` override from the job params (`params.refine_rounds`).
pub fn rounds_override(job_params: &Value) -> Option<usize> {
    job_params
        .get("params")
        .and_then(|p| p.get("refine_rounds"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

/// Views of the agreed targets: `views_geom`, else observed + mirrored views.
pub fn target_views(report: &Value) -> Vec<String> {
    let mut present: Vec<String> = Vec::new();
    if let Some(arr) = report.get("views_geom").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                present.push(s.to_string());
            }
        }
    } else if let Some(arr) = report.get("views_present").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                present.push(s.to_string());
            }
        }
        if let Some(map) = report.get("views_mirrored").and_then(Value::as_object) {
            for k in map.keys() {
                present.push(k.clone());
            }
        }
    }
    VIEW_ORDER
        .iter()
        .filter(|v| present.iter().any(|p| p == *v))
        .map(|v| v.to_string())
        .collect()
}

fn make_views<'a>(
    names: &'a [String],
    refs: &'a [RefImage],
    raws: &'a [sculpt_refs::Mask],
) -> Vec<RefineView<'a>> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| RefineView {
            view: n.as_str(),
            image: &refs[i],
            raw: Some(&raws[i]),
            weight: 1.0,
        })
        .collect()
}

/// Runs the coarse + fine smooth refinement of `raw`.
///
/// * `coarse_rounds`, `fine_rounds`: round counts of the stages (`None` = stage defaults:
///   3 coarse rounds, 2 fine rounds).
/// * `symmetry`: whether the model is mirror-symmetric (`report["symmetric"]`); when false the
///   symmetry prior is disabled, when true it is chosen automatically from the targets.
/// * `progress(frac, message)`: 0..1 over both stages.
pub fn refine_job_field(
    raw: &Grid,
    out_dir: &Path,
    report: &Value,
    coarse_rounds: Option<usize>,
    fine_rounds: Option<usize>,
    progress: &mut dyn FnMut(f32, &str),
) -> RefineOutcome {
    let t0 = Instant::now();
    let views = target_views(report);
    let mut refs: Vec<RefImage> = Vec::new();
    let mut raws: Vec<sculpt_refs::Mask> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut skipped_views: Vec<String> = Vec::new();
    for (idx, v) in views.iter().enumerate() {
        let Some(cv) = canonical_view(v) else {
            skipped_views.push(format!("{v}: unknown view"));
            continue;
        };
        let raw_path = out_dir.join("refs").join(format!("{v}_mask.png"));
        let target_path = out_dir.join("refs").join(format!("{v}_target.png"));
        let raw_mask = match load_mask(&raw_path) {
            Ok(m) => m,
            Err(e) => {
                skipped_views.push(format!("{v}: raw mask: {e}"));
                continue;
            }
        };
        let target_mask = if target_path.is_file() {
            match load_mask(&target_path) {
                Ok(m) => m,
                Err(e) => {
                    skipped_views.push(format!("{v}: target mask: {e}"));
                    continue;
                }
            }
        } else {
            raw_mask.clone()
        };
        if raw_mask.width != cv.width
            || raw_mask.height != cv.height
            || target_mask.width != cv.width
            || target_mask.height != cv.height
        {
            skipped_views.push(format!("{v}: mask size mismatch"));
            continue;
        }
        refs.push(RefImage {
            id: idx as u32,
            view: v.clone(),
            rect: cv.rect,
            width: cv.width,
            height: cv.height,
            mask: target_mask,
            source_path: target_path.to_string_lossy().replace('\\', "/"),
            landmarks: vec![],
            feature_masks: vec![],
            rgb: None,
        });
        raws.push(raw_mask);
        names.push(v.clone());
    }
    if refs.is_empty() {
        return skipped_outcome(raw, "no usable target views");
    }
    let symmetric = report
        .get("symmetric")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let symmetry = if symmetric {
        Symmetry::Auto
    } else {
        Symmetry::Off
    };
    // stage 1: coarse
    let mut c_opts = RefineOptions::coarse();
    if let Some(n) = coarse_rounds {
        c_opts.rounds = n.clamp(1, 8);
    }
    c_opts.symmetry = symmetry;
    let coarse = {
        let vs = make_views(&names, &refs, &raws);
        let mut cb = |f: f32, m: &str| progress(0.45 * f, &format!("coarse {m}"));
        smooth_refine(raw, &vs, &c_opts, &mut cb)
    };
    let coarse_s = t0.elapsed().as_secs_f32();
    // stage 2: fine
    let t1 = Instant::now();
    let mut f_opts = RefineOptions::fine();
    if let Some(n) = fine_rounds {
        f_opts.rounds = n.clamp(1, 8);
    }
    f_opts.symmetry = symmetry;
    let fine = {
        let vs = make_views(&names, &refs, &raws);
        let mut cb = |f: f32, m: &str| progress(0.45 + 0.55 * f, &format!("fine {m}"));
        smooth_refine(&coarse.grid, &vs, &f_opts, &mut cb)
    };
    let fine_s = t1.elapsed().as_secs_f32();
    let total_s = t0.elapsed().as_secs_f32();
    let (c_grid, c_rep) = (coarse.grid, coarse.report);
    let (f_grid, f_rep) = (fine.grid, fine.report);
    let coarse_better = c_rep.after_mean_target > f_rep.after_mean_target + 1e-4;
    let (grid, report, chosen) = if coarse_better {
        (c_grid, c_rep.clone(), "coarse")
    } else {
        (f_grid, f_rep.clone(), "fine")
    };
    let skipped = if skipped_views.is_empty() {
        None
    } else {
        Some(skipped_views.join("; "))
    };
    RefineOutcome {
        grid,
        report,
        coarse: c_rep,
        fine: Some(f_rep),
        coarse_s,
        fine_s,
        total_s,
        chosen,
        skipped,
    }
}

fn skipped_outcome(raw: &Grid, reason: &str) -> RefineOutcome {
    let rep = RefineReport {
        skipped: Some(reason.to_string()),
        ..Default::default()
    };
    RefineOutcome {
        grid: raw.clone(),
        report: rep.clone(),
        coarse: rep,
        fine: None,
        coarse_s: 0.0,
        fine_s: 0.0,
        total_s: 0.0,
        chosen: "none",
        skipped: Some(reason.to_string()),
    }
}

fn round2(x: f32) -> f32 {
    (x as f64 * 100.0).round() as f32 / 100.0
}

fn stage_json(rep: &RefineReport) -> Value {
    json!({
        "rounds": rep.rounds,
        "cage": rep.cage,
        "cage_mm": rep.cage_mm,
        "symmetry": rep.symmetry,
        "target_asymmetry": rep.target_asymmetry,
        "samples": rep.samples,
        "crossings": rep.crossings,
        "constraints_first": rep.constraints_first,
        "before": rep.before,
        "after": rep.after,
        "before_mean_target": rep.before_mean_target,
        "after_mean_target": rep.after_mean_target,
        "before_mean_raw": rep.before_mean_raw,
        "after_mean_raw": rep.after_mean_raw,
        "max_disp_mm": rep.max_disp_mm,
        "mean_disp_mm": rep.mean_disp_mm,
        "history": rep.history,
        "timing": rep.timing,
        "skipped": rep.skipped,
    })
}

/// JSON report of the refinement for `report.json` and the job metrics. `before` is the raw
/// worker field (the input of the coarse stage) and `after` is the chosen stage's best round.
pub fn outcome_json(o: &RefineOutcome) -> Value {
    let iou_map = |m: &std::collections::BTreeMap<String, sculpt_refs::ViewMetrics>,
                   target: bool|
     -> serde_json::Map<String, Value> {
        m.iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    json!(if target { v.iou_target } else { v.iou_raw }),
                )
            })
            .collect()
    };
    json!({
        "chosen": o.chosen,
        "skipped": o.skipped,
        "total_s": round2(o.total_s),
        "coarse_s": round2(o.coarse_s),
        "fine_s": round2(o.fine_s),
        "symmetry": o.report.symmetry,
        "target_asymmetry": o.report.target_asymmetry,
        "before": o.coarse.before,
        "after": o.report.after,
        "before_iou_target": iou_map(&o.coarse.before, true),
        "before_iou_raw": iou_map(&o.coarse.before, false),
        "after_iou_target": iou_map(&o.report.after, true),
        "after_iou_raw": iou_map(&o.report.after, false),
        "before_mean_target": o.coarse.before_mean_target,
        "before_mean_raw": o.coarse.before_mean_raw,
        "after_mean_target": o.report.after_mean_target,
        "after_mean_raw": o.report.after_mean_raw,
        "max_disp_mm": o.report.max_disp_mm,
        "mean_disp_mm": o.report.mean_disp_mm,
        "coarse": stage_json(&o.coarse),
        "fine": o.fine.as_ref().map(stage_json),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sculpt_refs::Mask;

    fn ellipse_mask(w: usize, h: usize, cx: f32, cy: f32, rx: f32, ry: f32) -> Mask {
        let mut data = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 + 0.5 - cx) / rx;
                let dy = (y as f32 + 0.5 - cy) / ry;
                if dx * dx + dy * dy <= 1.0 {
                    data[x + y * w] = true;
                }
            }
        }
        Mask::new(w, h, data)
    }

    #[test]
    fn refine_job_field_runs_two_stages_and_reports_overall_before_after() {
        use sculpt_sdf::Primitive;
        // a small sphere (r = 60 mm at z = 900 mm) inside the canonical 3.7 mm/px sheets
        let mut grid = Grid::new(4.0, 3.0);
        grid.add_primitive(&Primitive::Sphere {
            center: [0.0, 0.0, 900.0],
            radius: 60.0,
        });
        let dir =
            std::env::temp_dir().join(format!("ai-sculpt-refine-test-{}", std::process::id()));
        let refs = dir.join("refs");
        std::fs::create_dir_all(&refs).unwrap();
        let s = 3.7f32;
        let row = (1850.0 - 900.0) / s;
        // raw masks: the sphere's own silhouette; targets: an ellipsoid (bigger in x, smaller in y)
        // front 254×500: col = x/s + 127 ; left/right 136×500: col = y/s + 68
        let front_raw = ellipse_mask(254, 500, 127.0, row, 60.0 / s, 60.0 / s);
        let front_target = ellipse_mask(254, 500, 127.0, row, 78.0 / s, 62.0 / s);
        let side_raw = ellipse_mask(136, 500, 68.0, row, 60.0 / s, 60.0 / s);
        let side_target = ellipse_mask(136, 500, 68.0, row, 48.0 / s, 62.0 / s);
        for (name, mask) in [
            ("front_mask.png", &front_raw),
            ("front_target.png", &front_target),
            ("left_mask.png", &side_raw),
            ("left_target.png", &side_target),
            ("right_mask.png", &side_raw),
            ("right_target.png", &side_target),
        ] {
            sculpt_refs::write_png(&refs.join(name), &sculpt_refs::mask_to_png(mask)).unwrap();
        }
        let report = json!({"views_geom": ["front", "left", "right"], "symmetric": true});
        let mut steps = 0usize;
        let out = refine_job_field(&grid, &dir, &report, Some(2), Some(1), &mut |f, _m| {
            if (0.0..=1.0).contains(&f) {
                steps += 1;
            }
        });
        assert!(steps > 0, "progress callback must fire");
        assert!(matches!(out.chosen, "fine" | "coarse"));
        assert!(out.fine.is_some());
        assert!(out.skipped.is_none(), "skipped: {:?}", out.skipped);
        // overall before = raw field (coarse.before), overall after = the chosen stage's after
        assert!(
            out.coarse.before_mean_target < 0.92,
            "raw sphere vs ellipsoid targets: {}",
            out.coarse.before_mean_target
        );
        assert!(
            out.report.after_mean_target > out.coarse.before_mean_target + 0.02,
            "after {} before {}",
            out.report.after_mean_target,
            out.coarse.before_mean_target
        );
        let js = outcome_json(&out);
        assert_eq!(js["chosen"], out.chosen);
        assert!(
            js["before_mean_target"].as_f64().unwrap() < js["after_mean_target"].as_f64().unwrap()
        );
        assert_eq!(
            js["before_mean_target"],
            json!(out.coarse.before_mean_target)
        );
        assert_eq!(js["after_mean_target"], json!(out.report.after_mean_target));
        assert!(
            js["coarse"]["history"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
        assert!(
            js["fine"]["history"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
        assert_eq!(
            js["after_iou_target"]["front"],
            js["after"]["front"]["iou_target"]
        );
        assert!(
            out.report.after["front"].iou_target > out.coarse.before["front"].iou_target + 0.02
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
