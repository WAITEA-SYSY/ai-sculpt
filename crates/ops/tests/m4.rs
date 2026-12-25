//! M4 tests: references, landmarks, silhouette fit (synthetic end-to-end).

use std::path::PathBuf;

use glam::Vec3;
use sculpt_ops::{Session, dispatch};
use sculpt_refs::{Mask, RefImage, WorldRect, mask_to_reference_png, model_mask, write_png};
use sculpt_sdf::{Grid, Primitive};
use serde_json::{Value, json};

fn tmp_out(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ai_sculpt_m4_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn call(s: &mut Session, tool: &str, args: Value) -> Value {
    serde_json::to_value(dispatch(s, tool, args)).unwrap()
}

/// Front view along the Y axis: image u = +X, v = -Z, 36x36 mm, 90x90 px.
fn front_rect() -> WorldRect {
    WorldRect {
        origin: Vec3::new(-18.0, 0.0, 18.0),
        u_mm: Vec3::new(36.0, 0.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -36.0),
    }
}

/// Side view along the X axis: image u = +Y, v = -Z, 36x36 mm, 90x90 px.
fn side_rect() -> WorldRect {
    WorldRect {
        origin: Vec3::new(0.0, -18.0, 18.0),
        u_mm: Vec3::new(0.0, 36.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -36.0),
    }
}

/// Reference PNGs of a "true" model: ellipsoid 13 x 7.5 x 10 with a round bump
/// on the +X tip. Returns (front_png, side_png).
fn synthetic_references(out: &std::path::Path) -> (PathBuf, PathBuf) {
    let mut truth = Grid::new(0.25, 4.0);
    truth.add_primitive(&Primitive::ellipsoid(
        Vec3::ZERO,
        Vec3::new(13.0, 7.5, 10.0),
    ));
    truth.add_primitive(&Primitive::sphere(Vec3::new(13.5, 0.0, 0.0), 2.5));
    let placeholder = Mask::filled(90, 90, false);
    let mk = |rect: WorldRect| RefImage {
        id: 0,
        view: "truth".to_string(),
        rect,
        width: 90,
        height: 90,
        mask: placeholder.clone(),
        source_path: String::new(),
        landmarks: Vec::new(),
    };
    let front = model_mask(&truth, &mk(front_rect()), 1);
    let side = model_mask(&truth, &mk(side_rect()), 1);
    // Sanity: the truth silhouette is a large closed shape in both views.
    assert!(
        front.count() > 2000 && side.count() > 1200,
        "counts {} {}",
        front.count(),
        side.count()
    );
    let fp = out.join("ref_front.png");
    let sp = out.join("ref_side.png");
    write_png(&fp, &mask_to_reference_png(&front)).unwrap();
    write_png(&sp, &mask_to_reference_png(&side)).unwrap();
    (fp, sp)
}

fn add_refs(
    s: &mut Session,
    front_png: &std::path::Path,
    side_png: &std::path::Path,
) -> (u64, u64) {
    let r = call(
        s,
        "ref_add",
        json!({
            "view": "front", "image_path": front_png.to_string_lossy(),
            "world_rect_mm": {"origin": [-18, 0, 18], "u_mm": [36, 0, 0], "v_mm": [0, 0, -36]}
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let fg = r["data"]["foreground_frac"].as_f64().unwrap();
    assert!(fg > 0.15 && fg < 0.4, "front foreground {fg}");
    assert_eq!(r["data"]["width"], 90);
    assert!(PathBuf::from(r["data"]["silhouette_png"].as_str().unwrap()).exists());
    let front_id = r["data"]["ref_id"].as_u64().unwrap();
    let r = call(
        s,
        "ref_add",
        json!({
            "view": "side", "image_path": side_png.to_string_lossy(),
            "world_rect_mm": {"origin": [0, -18, 18], "u_mm": [0, 36, 0], "v_mm": [0, 0, -36]}
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let side_id = r["data"]["ref_id"].as_u64().unwrap();
    assert_eq!((front_id, side_id), (1, 2));
    (front_id, side_id)
}

#[test]
fn fit_to_reference_synthetic_e2e() {
    let out = tmp_out("fit");
    let (front_png, side_png) = synthetic_references(&out);
    let mut s = Session::new(0.25, 4.0, &out);

    // Start model: a plain sphere r=10 at the origin.
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 1);

    let (front_id, side_id) = add_refs(&mut s, &front_png, &side_png);

    // Landmark "tip" at P = (15.4, 0, 0) given in both views:
    // front pixel = ((15.4 + 18) / 36 * 90, 45) = (83.5, 45), side = (45, 45).
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": front_id, "landmarks": [{"name": "tip", "pixel": [83.5, 45.0]}]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": side_id, "landmarks": [{"name": "tip", "pixel": [45.0, 45.0]}]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    // Out-of-image pixel is rejected.
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": side_id, "landmarks": [{"name": "bad", "pixel": [200.0, 10.0]}]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS");

    // Acceptance criteria: both silhouettes and the landmark.
    let r = call(
        &mut s,
        "criteria_set",
        json!({"items": [
            {"name": "front_iou", "metric": "silhouette.iou", "args": {"ref": 1}, "op": ">=", "value": 0.92},
            {"name": "side_iou", "metric": "silhouette.iou", "args": {"view": "side"}, "op": ">=", "value": 0.92},
            {"name": "tip_near", "metric": "landmark.error_p95_mm", "args": {"names": ["tip"]}, "op": "<=", "value": 1.0}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");

    // Before the fit: IoU ~0.75, the landmark is 5.4 mm away.
    let r = call(&mut s, "landmark_error", json!({}));
    assert_eq!(r["ok"], true, "{r}");
    let before_err = r["data"]["p95_mm"].as_f64().unwrap();
    assert!(
        (before_err - 5.4).abs() < 0.35,
        "landmark error before fit: {before_err}"
    );
    let target = r["data"]["items"][0]["target"].as_array().unwrap();
    assert!((target[0].as_f64().unwrap() - 15.4).abs() < 0.05);
    let r = call(&mut s, "silhouette", json!({"ref_id": front_id}));
    assert_eq!(r["ok"], true, "{r}");
    let iou_before_front = r["data"]["iou"].as_f64().unwrap();
    assert!(
        (0.70..0.82).contains(&iou_before_front),
        "front IoU before fit: {iou_before_front}"
    );
    assert!(r["data"]["chamfer_mm"].as_f64().unwrap() > 0.3);
    assert!(PathBuf::from(r["data"]["mask_png"].as_str().unwrap()).exists());

    // Render: clay views, curvature and the deviation overlay vs the reference.
    let r = call(
        &mut s,
        "render",
        json!({"views": ["front", "iso"], "mode": "clay", "size_px": 128}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let imgs = r["data"]["images"].as_array().unwrap();
    assert_eq!(imgs.len(), 2);
    for im in imgs {
        let p = im["path"].as_str().unwrap();
        assert!(
            PathBuf::from(p).exists() && p.ends_with(".png"),
            "render path {p}"
        );
        assert_eq!(im["width"], 128);
        assert!(im["coverage"].as_f64().unwrap() > 0.1);
    }
    assert!(r["summary"].as_str().unwrap().contains("рендер"));
    let r = call(
        &mut s,
        "render",
        json!({"views": ["front"], "mode": "curvature", "size_px": 96}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(PathBuf::from(r["data"]["images"][0]["path"].as_str().unwrap()).exists());
    let r = call(
        &mut s,
        "render",
        json!({"mode": "deviation", "ref_id": front_id}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let ov_iou = r["data"]["iou"].as_f64().unwrap();
    assert!(
        (ov_iou - iou_before_front).abs() < 1e-3,
        "deviation iou {ov_iou} vs {iou_before_front}"
    );
    // The starting circle lies inside the reference ellipse: material is only
    // missing, there is no excess.
    assert!(r["data"]["missing_frac"].as_f64().unwrap() > 0.01);
    assert_eq!(r["data"]["excess_frac"].as_f64().unwrap(), 0.0);
    assert!(r["data"]["overlap_frac"].as_f64().unwrap() > 0.05);
    assert!(PathBuf::from(r["data"]["path"].as_str().unwrap()).exists());
    let r = call(&mut s, "render", json!({"mode": "nope"}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS");
    let r = call(&mut s, "render", json!({"views": ["nope"]}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS");

    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["ok"], true, "{cc}");
    assert_eq!(cc["data"]["pass"], false);
    assert_eq!(cc["data"]["passed"], 0, "{cc}");
    let front_before = cc["data"]["items"][0]["value"].as_f64().unwrap();
    assert!((front_before - iou_before_front).abs() < 1e-3);

    // Fit: global morphs + silhouette refinement in one revision.
    let r = call(
        &mut s,
        "fit_to_reference",
        json!({"ref_id": front_id, "mode": "both"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 2);
    let fit = &r["data"]["fit"];
    let iou_before = fit["iou_before"].as_f64().unwrap();
    let iou_after = fit["iou_after"].as_f64().unwrap();
    assert!(
        (iou_before - 0.76).abs() < 0.05,
        "mean IoU before: {iou_before}"
    );
    assert!(iou_after >= 0.94, "mean IoU after: {iou_after} ({fit})");
    let per_view = fit["per_view"].as_array().unwrap();
    assert_eq!(per_view.len(), 2);
    let front_after = per_view[0]["iou_after"].as_f64().unwrap();
    let side_after = per_view[1]["iou_after"].as_f64().unwrap();
    assert!(front_after >= 0.92, "front IoU after: {front_after}");
    assert!(side_after >= 0.93, "side IoU after: {side_after}");
    // Morph parameters recovered the ellipsoid scale (sx ~1.3, sy ~0.75, sz ~1).
    let scale = fit["morph"]["scale"].as_array().unwrap();
    let sx = scale[0].as_f64().unwrap();
    let sy = scale[1].as_f64().unwrap();
    let sz = scale[2].as_f64().unwrap();
    assert!((sx - 1.3).abs() < 0.06, "sx {sx}");
    assert!((sy - 0.75).abs() < 0.05, "sy {sy}");
    assert!((sz - 1.0).abs() < 0.03, "sz {sz}");
    // Surface displacement is reported.
    let disp = &fit["displacement"];
    assert!(disp["mean_mm"].as_f64().unwrap() > 0.2);
    assert!(disp["p95_mm"].as_f64().unwrap() > 0.5);
    assert!(disp["p95_mm"].as_f64().unwrap() < 6.0);
    assert!(fit["silhouette_iterations"].as_u64().unwrap() >= 1);
    assert!(fit["evals"].as_u64().unwrap() >= 10);
    assert!(r["summary"].as_str().unwrap().contains("подгонка"));
    let fit_volume = r["data"]["delta"]["volume_mm3"].clone();
    assert!(
        fit_volume.as_f64().unwrap() > 4000.0,
        "volume after fit {fit_volume}"
    );

    // Landmark error dropped well below the criterion.
    let r = call(&mut s, "landmark_error", json!({"ref_id": front_id}));
    assert_eq!(r["ok"], true, "{r}");
    let after_err = r["data"]["p95_mm"].as_f64().unwrap();
    assert!(
        after_err <= 1.0,
        "landmark error after fit: {after_err} (before {before_err})"
    );
    assert!(after_err < before_err * 0.25);

    // Criteria now pass (the only source of PASS).
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], true, "{cc}");
    assert_eq!(cc["data"]["passed"], 3);

    // Determinism: rollback to rev 1, repeat the same fit -> identical result.
    let rb = call(&mut s, "rollback", json!({"rev": 1}));
    assert_eq!(rb["ok"], true, "{rb}");
    let r2 = call(
        &mut s,
        "fit_to_reference",
        json!({"ref_id": front_id, "mode": "both"}),
    );
    assert_eq!(r2["ok"], true, "{r2}");
    assert_eq!(r2["data"]["fit"]["iou_after"], fit["iou_after"]);
    assert_eq!(r2["data"]["fit"]["per_view"], fit["per_view"]);
    assert_eq!(r2["data"]["fit"]["morph"], fit["morph"]);
    assert_eq!(r2["data"]["fit"]["evals"], fit["evals"]);
    assert_eq!(r2["data"]["delta"]["volume_mm3"], fit_volume);
    let cc2 = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc2["data"]["pass"], true, "{cc2}");

    // Mode "morphs" alone: the ellipsoid is recovered but the bump is missing,
    // so the landmark criterion keeps failing until the silhouette stage runs.
    let rb = call(&mut s, "rollback", json!({"rev": 1}));
    assert_eq!(rb["ok"], true);
    let r = call(
        &mut s,
        "fit_to_reference",
        json!({"ref_id": front_id, "mode": "morphs"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let fit = &r["data"]["fit"];
    assert_eq!(fit["silhouette_iterations"], 0);
    let per_view = fit["per_view"].as_array().unwrap();
    assert!(per_view[0]["iou_after"].as_f64().unwrap() >= 0.94);
    assert!(per_view[1]["iou_after"].as_f64().unwrap() >= 0.93);
    let le = call(&mut s, "landmark_error", json!({}));
    let err_morphs_only = le["data"]["p95_mm"].as_f64().unwrap();
    assert!(
        err_morphs_only > 1.5,
        "the bump is not matched by global morphs: {err_morphs_only}"
    );
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], false, "tip_near must still fail: {cc}");

    // Error paths: missing reference, bad mode, empty reference store.
    let r = call(&mut s, "fit_to_reference", json!({"ref_id": 99}));
    assert_eq!(r["error"]["code"], "NOT_FOUND");
    let r = call(&mut s, "fit_to_reference", json!({"mode": "magic"}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS");
    let mut empty = Session::new(0.25, 4.0, &out);
    let r = call(&mut empty, "fit_to_reference", json!({}));
    assert_eq!(r["error"]["code"], "INVALID_STATE");
    let r = call(&mut empty, "silhouette", json!({"view": "front"}));
    assert_eq!(r["error"]["code"], "NOT_FOUND");

    let _ = std::fs::remove_dir_all(&out);
}
