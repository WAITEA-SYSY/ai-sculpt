//! Criteria engine: named metric targets checked against the current revision.
//!
//! Criteria are set before edits; mutating tools never report PASS вЂ” only
//! [`criteria_check`] evaluates them. Each criterion names a metric, optional
//! arguments, a comparison operator and a target value.

use schemars::JsonSchema;
use sculpt_refs::{
    RefImage, landmark_errors_indexed, max_error as landmark_max_error, p95 as landmark_p95,
    region_mask_metrics, silhouette_metrics,
};
use sculpt_sdf::block::BS;
use sculpt_sdf::{Grid, region_in_subtree};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Document, RevId};

/// Comparison operator of a criterion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum CmpOp {
    #[serde(rename = ">=")]
    Ge,
    #[serde(rename = "<=")]
    Le,
    #[serde(rename = "==")]
    Eq,
    /// `|value - args.target| <= value` (the criterion value is the tolerance).
    #[serde(rename = "within")]
    Within,
}

/// One acceptance criterion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Criterion {
    pub name: String,
    /// Metric name, e.g. `"volume.mm3"`, `"symmetry.iou"`, `"lock.violation_mm"`.
    pub metric: String,
    /// Metric arguments: `{"axis": 0}`, `{"region": "eyes"}`, `{"target": 0.0}`,
    /// `{"a": 1, "b": 2}`, `{"samples": 1000}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Value>,
    pub op: CmpOp,
    /// Target value (tolerance for [`CmpOp::Within`]).
    pub value: f64,
}

/// Result of checking one criterion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckResult {
    pub name: String,
    pub metric: String,
    /// Measured value (0.0 when `error` is set).
    pub value: f64,
    /// Target value the metric was compared against.
    pub target: f64,
    pub pass: bool,
    /// Positive when the criterion passes; `>= 0` defines `pass`.
    pub margin: f64,
    /// Why the metric could not be evaluated (unavailable metric, bad args).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Replaces the document's criteria list. Returns the number of criteria.
pub fn criteria_set(doc: &mut Document, items: Vec<Criterion>) -> usize {
    doc.criteria = items;
    doc.criteria.len()
}

/// Evaluates every criterion of the document against its current revision.
/// Metrics are memoised within one check, so criteria sharing a metric and
/// arguments (e.g. several thresholds on `volume.mm3`) are computed once.
pub fn criteria_check(doc: &Document) -> Vec<CheckResult> {
    let mut memo: std::collections::HashMap<String, Result<f64, String>> =
        std::collections::HashMap::new();
    doc.criteria
        .iter()
        .map(|c| {
            let args = c.args.clone().unwrap_or(Value::Null);
            let key = format!("{}|{}", c.metric, args);
            let measured = memo
                .entry(key)
                .or_insert_with(|| eval_metric(doc, &c.metric, &args))
                .clone();
            check_one(c, &args, measured)
        })
        .collect()
}

fn check_one(c: &Criterion, args: &Value, measured: Result<f64, String>) -> CheckResult {
    match measured {
        Ok(v) => {
            let (target, margin) = match c.op {
                CmpOp::Ge => (c.value, v - c.value),
                CmpOp::Le => (c.value, c.value - v),
                CmpOp::Eq => (c.value, -(v - c.value).abs()),
                CmpOp::Within => match args.get("target").and_then(Value::as_f64) {
                    Some(t) => (t, c.value - (v - t).abs()),
                    None => {
                        return CheckResult {
                            name: c.name.clone(),
                            metric: c.metric.clone(),
                            value: 0.0,
                            target: c.value,
                            pass: false,
                            margin: 0.0,
                            error: Some("`within` needs args.target".into()),
                        };
                    }
                },
            };
            CheckResult {
                name: c.name.clone(),
                metric: c.metric.clone(),
                value: v,
                target,
                pass: margin >= 0.0,
                margin,
                error: None,
            }
        }
        Err(msg) => CheckResult {
            name: c.name.clone(),
            metric: c.metric.clone(),
            value: 0.0,
            target: c.value,
            pass: false,
            margin: 0.0,
            error: Some(msg),
        },
    }
}

fn axis_arg(args: &Value) -> Result<usize, String> {
    let axis = args
        .get("axis")
        .and_then(Value::as_u64)
        .ok_or_else(|| "args.axis (0, 1 or 2) is required".to_string())?;
    if axis > 2 {
        return Err(format!("args.axis must be 0, 1 or 2, got {axis}"));
    }
    Ok(axis as usize)
}

fn samples_arg(args: &Value) -> Option<usize> {
    args.get("samples")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
}

fn rev_arg(args: &Value, key: &str, doc: &Document) -> Result<Option<RevId>, String> {
    match args.get(key) {
        None => Ok(None),
        Some(v) => {
            let rev = v
                .as_u64()
                .ok_or_else(|| format!("args.{key} must be a revision id"))?
                as RevId;
            doc.revision(rev)
                .map_err(|_| format!("unknown revision {rev}"))?;
            Ok(Some(rev))
        }
    }
}

/// Resolves the revision pair for `revision.*` metrics: explicit `args.a` /
/// `args.b`, or `(parent, current)`. Returns `None` when there is no pair
/// (the initial revision has no parent).
fn rev_pair(doc: &Document, args: &Value) -> Result<Option<(RevId, RevId)>, String> {
    let a = rev_arg(args, "a", doc)?;
    let b = rev_arg(args, "b", doc)?;
    match (a, b) {
        (Some(a), Some(b)) => Ok(Some((a, b))),
        (Some(a), None) => Ok(Some((a, doc.current_id()))),
        (None, Some(b)) => match doc.revision(doc.current_id()).ok().and_then(|r| r.parent) {
            Some(p) => Ok(Some((p, b))),
            None => Ok(None),
        },
        (None, None) => Ok(doc.current().parent.map(|p| (p, doc.current_id()))),
    }
}

fn region_subtree(grid: &Grid, name: &str) -> Result<Vec<u16>, String> {
    let id = grid
        .region_by_name(name)
        .ok_or_else(|| format!("region '{name}' not found"))?
        .id;
    let ids = (0..grid.regions.len() as u16)
        .filter(|&r| region_in_subtree(&grid.regions, r, id))
        .collect();
    Ok(ids)
}

/// Max `|phi_new - phi_old|` over the cells labelled with the region in the
/// parent revision (0 when there is no parent).
fn lock_violation(doc: &Document, args: &Value) -> Result<f64, String> {
    let name = args
        .get("region")
        .and_then(Value::as_str)
        .ok_or_else(|| "args.region (name) is required".to_string())?;
    let current = doc.grid();
    let Some(parent_id) = doc.current().parent else {
        return Ok(0.0);
    };
    let parent = doc.grid_of(parent_id).map_err(|e| e.to_string())?;
    // The region may exist in either revision (e.g. a lock-only commit).
    let ids = region_subtree(current, name).or_else(|_| region_subtree(parent, name))?;
    let mut worst = 0.0f32;
    for key in parent.occupied_keys() {
        let origin = key.origin_cell();
        let solid = parent.blocks.get(&key).is_none() && parent.solid.get(key);
        // Solid blocks carry one label for the whole block; band blocks label
        // per cell.
        let block_label_ok =
            solid && ids.contains(&parent.solid_region.get(&key).copied().unwrap_or(0));
        if !solid || block_label_ok {
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin + glam::IVec3::new(lx as i32, ly as i32, lz as i32);
                        if solid || ids.contains(&parent.label_at(c)) {
                            let d = (parent.sample_cell(c) - current.sample_cell(c)).abs();
                            worst = worst.max(d);
                        }
                    }
                }
            }
        }
    }
    Ok(worst as f64)
}

fn eval_metric(doc: &Document, metric: &str, args: &Value) -> Result<f64, String> {
    let grid = doc.grid();
    match metric {
        "volume.mm3" => Ok(doc.mass_props().volume_mm3 as f64),
        "surface_area.mm2" => Ok(doc.mass_props().surface_area_mm2 as f64),
        "components.count" => Ok(doc.components().len() as f64),
        "symmetry.iou" => Ok(doc.symmetry(axis_arg(args)?).iou as f64),
        "symmetry.mean_mm" => Ok(doc.symmetry(axis_arg(args)?).mean_mm as f64),
        "thickness.min_mm" => {
            let r = doc.thickness_report(0.0, samples_arg(args));
            Ok(r.min_mm as f64)
        }
        "thickness.median_mm" => {
            let r = doc.thickness_report(0.0, samples_arg(args));
            Ok(r.median_mm as f64)
        }
        "thickness.p05_mm" => {
            let r = doc.thickness_report(0.0, samples_arg(args));
            Ok(r.p05_mm as f64)
        }
        "revision.iou" => match rev_pair(doc, args)? {
            Some((a, b)) => Ok(doc.diff_revs(a, b).map_err(|e| e.to_string())?.iou as f64),
            None => Ok(1.0),
        },
        "revision.surface_p95_mm" => match rev_pair(doc, args)? {
            Some((a, b)) => Ok(doc
                .diff_revs(a, b)
                .map_err(|e| e.to_string())?
                .p95_surface_mm as f64),
            None => Ok(0.0),
        },
        "lock.violation_mm" => lock_violation(doc, args),
        "silhouette.iou" => {
            let r = resolve_ref(doc, args)?;
            Ok(silhouette_metrics(grid, r).iou as f64)
        }
        "region.iou" | "region.chamfer_mm" => {
            let r = resolve_ref(doc, args)?;
            let region = args
                .get("region")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("metric '{metric}' requires args.region (region name)"))?;
            if grid.region_by_name(region).is_none() {
                return Err(format!("регион '{region}' не найден"));
            }
            let m = region_mask_metrics(grid, r, region, 1).ok_or_else(|| {
                format!(
                    "у референса #{} нет маски фичи '{region}': сначала ref_add_mask",
                    r.id
                )
            })?;
            if metric == "region.iou" {
                Ok(m.iou as f64)
            } else {
                Ok(m.chamfer_mm as f64)
            }
        }
        "landmark.error_p95_mm" | "landmark.error_mm" => {
            let names: Option<Vec<String>> = args.get("names").and_then(Value::as_array).map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            });
            let index = doc
                .surface_index_of(doc.current_id())
                .map_err(|e| e.to_string())?;
            let errs = landmark_errors_indexed(&doc.refs, grid, &index, names.as_deref());
            if errs.is_empty() {
                return Err("лендмарки не заданы (ref_landmarks) или референсов нет".into());
            }
            Ok(landmark_p95(&errs) as f64)
        }
        "landmark.error_max_mm" => {
            let names: Option<Vec<String>> = args.get("names").and_then(Value::as_array).map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            });
            let index = doc
                .surface_index_of(doc.current_id())
                .map_err(|e| e.to_string())?;
            let errs = landmark_errors_indexed(&doc.refs, grid, &index, names.as_deref());
            if errs.is_empty() {
                return Err("лендмарки не заданы (ref_landmarks) или референсов нет".into());
            }
            Ok(landmark_max_error(&errs) as f64)
        }
        other => Err(format!("metric '{other}' is not available yet")),
    }
}

/// Resolves a reference view from `args.ref` (numeric id or view name) or
/// `args.view` (view name).
pub(crate) fn resolve_ref<'a>(doc: &'a Document, args: &Value) -> Result<&'a RefImage, String> {
    let store = &doc.refs;
    if let Some(r) = args.get("ref") {
        if let Some(id) = r.as_u64() {
            return store
                .get(id as u32)
                .ok_or_else(|| format!("референс {id} не найден"));
        }
        if let Some(name) = r.as_str() {
            if let Ok(id) = name.parse::<u32>()
                && let Some(img) = store.get(id)
            {
                return Ok(img);
            }
            return store
                .by_view(name)
                .ok_or_else(|| format!("референс «{name}» не найден"));
        }
    }
    if let Some(view) = args.get("view").and_then(Value::as_str) {
        return store
            .by_view(view)
            .ok_or_else(|| format!("референс «{view}» не найден"));
    }
    Err("нужен args.ref (id или имя вида) или args.view".into())
}
