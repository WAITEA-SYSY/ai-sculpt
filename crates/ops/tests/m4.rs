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
        feature_masks: Vec::new(),
        rgb: None,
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

/// Front pixel (36 mm, 90 px frame: x = +u, z = -v) of a world point.
fn front_px(x: f32, z: f32) -> [f32; 2] {
    [(x + 18.0) / 36.0 * 90.0, (18.0 - z) / 36.0 * 90.0]
}

#[test]
fn region_landmarks_and_max_error_criterion() {
    let out = tmp_out("region_lm");
    let mut s = Session::new(0.25, 4.0, &out);
    // Body sphere r=8 at the origin plus a separate ear sphere r=3.5 at (11.5, 0, 0).
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 8.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [11.5, 0, 0], "radius_mm": 3.5}),
    );
    assert_eq!(r["ok"], true, "{r}");
    // Ear region: cells of the ear sphere (selector excludes the body side).
    let r = call(
        &mut s,
        "assign_region",
        json!({"selector": {"sphere": {"center": [11.5, 0, 0], "radius_mm": 3.2}}, "name": "ear"}),
    );
    assert_eq!(r["ok"], true, "{r}");

    // Reference image (the mask itself is not used by region landmarks).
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
        feature_masks: Vec::new(),
        rgb: None,
    };
    let front_mask = model_mask(s.doc.grid(), &mk(front_rect()), 1);
    let png = out.join("front.png");
    write_png(&png, &mask_to_reference_png(&front_mask)).unwrap();
    let r = call(
        &mut s,
        "ref_add",
        json!({
            "view": "front", "image_path": png.to_string_lossy(),
            "world_rect_mm": {"origin": [-18, 0, 18], "u_mm": [36, 0, 0], "v_mm": [0, 0, -36]}
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let ref_id = r["data"]["ref_id"].as_u64().unwrap();

    // Region landmarks: centroid of the ear and its tip along +X.
    let tip_px = front_px(14.45, 0.0);
    let center_px = front_px(11.5, 0.0);
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": ref_id, "landmarks": [
            {"name": "ear_tip", "pixel": tip_px, "region": "ear", "anchor": "extreme", "dir": [1, 0, 0]},
            {"name": "ear_center", "pixel": center_px, "region": "ear"}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let items = r["data"]["items"].as_array().unwrap();
    assert_eq!(items[0]["region"], "ear");
    assert_eq!(items[0]["anchor"], "extreme");
    assert_eq!(items[1]["anchor"], "centroid");
    assert!(r["summary"].as_str().unwrap().contains("региональных 2"));

    // Exact pixels: the region anchor sits on its viewing line -> error ~ 0.
    let r = call(&mut s, "landmark_error", json!({}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["count"], 2);
    assert!(
        r["data"]["max_mm"].as_f64().unwrap() < 0.6,
        "anchors on their lines: {r}"
    );
    let it = r["data"]["items"].as_array().unwrap();
    assert_eq!(it[0]["region"], "ear");
    assert!(it[0]["anchor"].is_array());
    let anchor = it[1]["anchor"].as_array().unwrap();
    assert!(
        (anchor[0].as_f64().unwrap() - 11.5).abs() < 0.3,
        "{anchor:?}"
    );

    // Criteria: max error of the two region landmarks passes.
    let r = call(
        &mut s,
        "criteria_set",
        json!({"items": [
            {"name": "ear_ok", "metric": "landmark.error_max_mm", "args": {"names": ["ear_tip", "ear_center"]}, "op": "<=", "value": 0.6}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], true, "{cc}");

    // Move the ear_center pixel 6 px right (6 * 0.4 = 2.4 mm): the error is the
    // in-plane offset and the criterion fails.
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": ref_id, "landmarks": [
            {"name": "ear_center", "pixel": [center_px[0] + 6.0, center_px[1]], "region": "ear"}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut s, "landmark_error", json!({"names": ["ear_center"]}));
    let err = r["data"]["max_mm"].as_f64().unwrap();
    assert!((err - 2.4).abs() < 0.3, "shifted ear landmark error {err}");
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], false, "{cc}");
    assert_eq!(cc["data"]["items"][0]["name"], "ear_ok");
    assert_eq!(cc["data"]["items"][0]["pass"], false);

    // Error paths.
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": ref_id, "landmarks": [{"name": "x", "pixel": [10, 10], "region": "nope"}]}),
    );
    assert_eq!(r["error"]["code"], "NOT_FOUND", "{r}");
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": ref_id, "landmarks": [{"name": "x", "pixel": [10, 10], "region": "ear", "anchor": "magic"}]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": ref_id, "landmarks": [{"name": "x", "pixel": [10, 10], "region": "ear", "anchor": "extreme"}]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": ref_id, "landmarks": [{"name": "x", "pixel": [10, 10], "anchor": "centroid"}]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    let _ = std::fs::remove_dir_all(&out);
}

fn disc_mask(w: usize, h: usize, cx: f32, cz: f32, radius: f32) -> Mask {
    // Front frame: 36 mm across `w` px, centred at (0, 0), u = +X, v = -Z.
    let mut m = Mask::filled(w, h, false);
    let scale = 36.0 / w as f32;
    for py in 0..h {
        for px in 0..w {
            let wx = -18.0 + (px as f32 + 0.5) * scale;
            let wz = 18.0 - (py as f32 + 0.5) * scale;
            if ((wx - cx).powi(2) + (wz - cz).powi(2)).sqrt() <= radius {
                m.set(px, py, true);
            }
        }
    }
    m
}

#[test]
fn region_mask_tool_and_criterion() {
    let out = tmp_out("region_mask");
    let mut s = Session::new(0.25, 4.0, &out);
    // Body sphere r=8 at the origin plus a separate ear sphere r=3.5 at (11.5, 0, 0).
    for (c, r) in [([0.0, 0.0, 0.0], 8.0), ([11.5, 0.0, 0.0], 3.5)] {
        let r = call(
            &mut s,
            "add_primitive",
            json!({"kind": "sphere", "center": c, "radius_mm": r}),
        );
        assert_eq!(r["ok"], true, "{r}");
    }
    let r = call(
        &mut s,
        "assign_region",
        json!({"selector": {"sphere": {"center": [11.5, 0, 0], "radius_mm": 3.45}}, "name": "ear"}),
    );
    assert_eq!(r["ok"], true, "{r}");

    // Reference image (90x90 px over 36 mm) + region masks.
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
        feature_masks: Vec::new(),
        rgb: None,
    };
    let front_mask = model_mask(s.doc.grid(), &mk(front_rect()), 1);
    let ref_png = out.join("front.png");
    write_png(&ref_png, &mask_to_reference_png(&front_mask)).unwrap();
    let r = call(
        &mut s,
        "ref_add",
        json!({
            "view": "front", "image_path": ref_png.to_string_lossy(),
            "world_rect_mm": {"origin": [-18, 0, 18], "u_mm": [36, 0, 0], "v_mm": [0, 0, -36]}
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let ref_id = r["data"]["ref_id"].as_u64().unwrap();

    // Region mask before the feature mask is attached: clear error.
    let r = call(&mut s, "region_mask", json!({"region": "ear"}));
    assert_eq!(r["error"]["code"], "NOT_FOUND", "{r}");
    let r = call(&mut s, "region_mask", json!({"region": "nope"}));
    assert_eq!(r["error"]["code"], "NOT_FOUND", "{r}");

    // Feature mask image: disc radius 3.45 mm centred on the ear (11.5, 0).
    let ear_mask = disc_mask(90, 90, 11.5, 0.0, 3.45);
    let ear_png = out.join("ear_mask.png");
    write_png(&ear_png, &mask_to_reference_png(&ear_mask)).unwrap();

    // Wrong size is rejected.
    let small = out.join("small.png");
    write_png(
        &small,
        &mask_to_reference_png(&disc_mask(30, 30, 11.5 / 3.0, 0.0, 3.45 / 3.0)),
    )
    .unwrap();
    let r = call(
        &mut s,
        "ref_add_mask",
        json!({"ref_id": ref_id, "region": "ear", "image_path": small.to_string_lossy()}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    // Attach the feature mask.
    let r = call(
        &mut s,
        "ref_add_mask",
        json!({"ref_id": ref_id, "region": "ear", "image_path": ear_png.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["masks"], 1);
    assert_eq!(r["data"]["width"], 90);
    assert!(PathBuf::from(r["data"]["mask_png"].as_str().unwrap()).exists());

    // Measurement: IoU and chamfer of the ear region against the disc.
    let r = call(&mut s, "region_mask", json!({"region": "ear"}));
    assert_eq!(r["ok"], true, "{r}");
    let iou = r["data"]["iou"].as_f64().unwrap();
    let chamfer = r["data"]["chamfer_mm"].as_f64().unwrap();
    assert!(iou > 0.88 && iou <= 1.0, "ear region IoU {iou}");
    assert!(chamfer < 0.6, "ear region chamfer {chamfer}");
    assert_eq!(r["data"]["size_px"], json!([90, 90]));
    assert!(PathBuf::from(r["data"]["mask_png"].as_str().unwrap()).exists());
    assert!(PathBuf::from(r["data"]["overlay_png"].as_str().unwrap()).exists());

    // Criteria: region.iou and region.chamfer_mm pass.
    let r = call(
        &mut s,
        "criteria_set",
        json!({"items": [
            {"name": "ear_iou", "metric": "region.iou", "args": {"region": "ear", "ref": ref_id}, "op": ">=", "value": 0.88},
            {"name": "ear_chamfer", "metric": "region.chamfer_mm", "args": {"region": "ear", "view": "front"}, "op": "<=", "value": 0.6},
            {"name": "silhouette", "metric": "silhouette.iou", "args": {"view": "front"}, "op": ">=", "value": 0.99}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], true, "{cc}");
    assert_eq!(cc["data"]["passed"], 3);
    let iou_item = &cc["data"]["items"][0];
    assert!(
        (iou_item["value"].as_f64().unwrap() - iou).abs() < 0.002,
        "{iou_item}"
    );

    // Replace the feature mask with a shifted disc (2.4 mm to the left): the
    // region no longer matches, the criterion fails. Replaced, not added.
    let shifted = out.join("ear_shifted.png");
    write_png(
        &shifted,
        &mask_to_reference_png(&disc_mask(90, 90, 9.1, 0.0, 3.45)),
    )
    .unwrap();
    let r = call(
        &mut s,
        "ref_add_mask",
        json!({"ref_id": ref_id, "region": "ear", "image_path": shifted.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["masks"], 1);
    let r = call(&mut s, "region_mask", json!({"region": "ear"}));
    let iou_shifted = r["data"]["iou"].as_f64().unwrap();
    assert!(iou_shifted < 0.7, "shifted feature mask IoU {iou_shifted}");
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], false, "{cc}");
    assert_eq!(cc["data"]["items"][0]["pass"], false);
    assert_eq!(cc["data"]["items"][1]["pass"], false);

    // Missing region / missing args.region are reported as criterion errors.
    let r = call(
        &mut s,
        "criteria_set",
        json!({"items": [
            {"name": "bad_region", "metric": "region.iou", "args": {"region": "nope", "ref": ref_id}, "op": ">=", "value": 0.5},
            {"name": "no_region_arg", "metric": "region.iou", "args": {"ref": ref_id}, "op": ">=", "value": 0.5}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let cc = call(&mut s, "criteria_check", json!({}));
    assert_eq!(cc["data"]["pass"], false);
    for item in cc["data"]["items"].as_array().unwrap() {
        assert_eq!(item["pass"], false, "{item}");
        assert!(item["error"].is_string(), "{item}");
    }

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn render_textured_uses_reference_colours() {
    let out = tmp_out("textured");
    let mut s = Session::new(0.25, 4.0, &out);
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0}),
    );
    assert_eq!(r["ok"], true, "{r}");

    // No references yet: clear error.
    let r = call(&mut s, "render", json!({"mode": "textured"}));
    assert_eq!(r["error"]["code"], "INVALID_STATE", "{r}");

    // Reference image: a flat clay-coloured disc on the dark background
    // (mask_to_png palette), 90x90 px over 36 mm.
    let disc = disc_mask(90, 90, 0.0, 0.0, 10.0);
    let png = out.join("disc.png");
    write_png(&png, &sculpt_refs::mask_to_png(&disc)).unwrap();
    let r = call(
        &mut s,
        "ref_add",
        json!({
            "view": "front", "image_path": png.to_string_lossy(),
            "world_rect_mm": {"origin": [-18, 0, 18], "u_mm": [36, 0, 0], "v_mm": [0, 0, -36]}
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let ref_id = r["data"]["ref_id"].as_u64().unwrap();

    // Render from the reference camera with the same frame: the centre pixel
    // takes the flat clay fill colour from the reference image.
    let r = call(
        &mut s,
        "render",
        json!({"mode": "textured", "ref_id": ref_id, "size_px": 90, "extent_mm": 36.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["mode"], "textured");
    assert_eq!(r["data"]["ref_id"], ref_id);
    let img = &r["data"]["images"][0];
    assert_eq!(img["width"], 90);
    assert!(img["coverage"].as_f64().unwrap() > 0.15);
    let bytes = std::fs::read(img["path"].as_str().unwrap()).unwrap();
    let rgba = sculpt_refs::decode_png(&bytes).unwrap();
    let c = rgba.get_pixel(45, 45);
    assert_eq!(
        (c[0], c[1], c[2]),
        (206, 196, 180),
        "centre pixel must take the projected reference colour"
    );
    let corner = rgba.get_pixel(2, 2);
    assert_eq!((corner[0], corner[1], corner[2]), (26, 28, 32));

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn ref_shading_tool_reports_gradient_grid() {
    let out = tmp_out("shading");
    let mut s = Session::new(0.25, 4.0, &out);
    // 90x90 RGB image: white background, a disc of radius 9 mm whose gray
    // value ramps from 30 (left) to 200 (right).
    let (w, h) = (90usize, 90usize);
    let mut rgb = vec![255u8; w * h * 3];
    let mut disc = Mask::filled(w, h, false);
    for y in 0..h {
        for x in 0..w {
            let px = -18.0 + (x as f32 + 0.5) * 0.4;
            let pz = 18.0 - (y as f32 + 0.5) * 0.4;
            if (px * px + pz * pz).sqrt() <= 9.0 {
                let v = (30.0 + 170.0 * x as f32 / (w - 1) as f32).round() as u8;
                let i = (y * w + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v;
                rgb[i + 2] = v;
                disc.set(x, y, true);
            }
        }
    }
    let png = out.join("ramp_disc.png");
    write_png(&png, &sculpt_refs::encode_rgb_png(&rgb, w, h)).unwrap();
    let r = call(
        &mut s,
        "ref_add",
        json!({
            "view": "front", "image_path": png.to_string_lossy(),
            "world_rect_mm": {"origin": [-18, 0, 18], "u_mm": [36, 0, 0], "v_mm": [0, 0, -36]}
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let ref_id = r["data"]["ref_id"].as_u64().unwrap();

    // Whole silhouette, 9 columns.
    let r = call(&mut s, "ref_shading", json!({"ref_id": ref_id, "cols": 9}));
    assert_eq!(r["ok"], true, "{r}");
    let d = &r["data"];
    let grid = d["grid"].as_array().unwrap();
    assert!(grid.len() >= 3, "rows: {grid:?}");
    let mid = grid[grid.len() / 2].as_str().unwrap();
    let digits: Vec<char> = mid.chars().filter(|c| c.is_ascii_digit()).collect();
    assert!(digits.len() >= 6, "middle row: {mid}");
    assert!(
        digits.last().unwrap() > digits.first().unwrap(),
        "row must brighten: {mid}"
    );
    let dir = d["bright_dir_deg"].as_f64().unwrap();
    assert!(
        dir < 15.0 || dir > 345.0,
        "brightness grows to the right, got {dir}"
    );
    assert!(d["contrast"].as_f64().unwrap() > 0.2, "{d}");
    assert!(d["grad_mean"].as_f64().unwrap() > 1.0, "{d}");
    let pixels = d["pixels"].as_u64().unwrap() as f64;
    assert!(
        (pixels - std::f64::consts::PI * 22.5 * 22.5).abs() < 120.0,
        "pixels {pixels}"
    );
    let mean_all = d["luma_mean"].as_f64().unwrap();

    // Restrict to the right half with pixel_bbox: brighter on average.
    let r = call(
        &mut s,
        "ref_shading",
        json!({"ref_id": ref_id, "cols": 8, "pixel_bbox": [45, 0, 90, 90]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let roi = r["data"]["roi_px"].as_array().unwrap();
    assert_eq!(roi[0].as_u64().unwrap(), 45);
    let mean_right = r["data"]["luma_mean"].as_f64().unwrap();
    assert!(
        mean_right > mean_all + 10.0,
        "right {mean_right} vs all {mean_all}"
    );

    // Feature mask for the left half of the disc: darker, and only via `region`.
    let mut left = Mask::filled(w, h, false);
    for y in 0..h {
        for x in 0..45 {
            if disc.get(x, y) {
                left.set(x, y, true);
            }
        }
    }
    let lp = out.join("left.png");
    write_png(
        &lp,
        &sculpt_refs::encode_rgb_png(
            &{
                let mut b = vec![255u8; w * h * 3];
                for y in 0..h {
                    for x in 0..w {
                        if left.get(x, y) {
                            let i = (y * w + x) * 3;
                            b[i] = rgb[i];
                            b[i + 1] = rgb[i];
                            b[i + 2] = rgb[i];
                        }
                    }
                }
                b
            },
            w,
            h,
        ),
    )
    .unwrap();
    let r = call(
        &mut s,
        "ref_add_mask",
        json!({"ref_id": ref_id, "region": "left", "image_path": lp.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "ref_shading",
        json!({"view": "front", "region": "left", "cols": 8}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let mean_left = r["data"]["luma_mean"].as_f64().unwrap();
    assert!(
        mean_left < mean_all - 10.0,
        "left {mean_left} vs all {mean_all}"
    );
    assert_eq!(r["data"]["region"], "left");

    // Error paths.
    let r = call(
        &mut s,
        "ref_shading",
        json!({"ref_id": ref_id, "region": "nope"}),
    );
    assert_eq!(r["error"]["code"], "NOT_FOUND", "{r}");
    let r = call(
        &mut s,
        "ref_shading",
        json!({"ref_id": ref_id, "pixel_bbox": [10, 10, 5, 20]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        "ref_shading",
        json!({"ref_id": ref_id, "pixel_bbox": [0, 0, 3, 3]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn ui_bridge_tools_roundtrip() {
    let out = tmp_out("ui_bridge");
    let mut s = Session::new(0.25, 4.0, &out);
    sculpt_ops::ui::reset(&out);
    let r = call(&mut s, "ui_messages", json!({}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["pending_count"], 0);
    assert_eq!(r["data"]["last_id"], 0);

    // A user comment from the visual UI with a selection attached.
    let sel = json!({"kind": "region", "region": "mouth", "region_id": 2, "point_mm": [1.0, -30.0, -5.0]});
    let m1 = sculpt_ops::ui::post_user(&out, "сделай здесь зубы", Some(sel.clone()), 3);
    assert_eq!(m1.id, 1);
    assert_eq!(m1.role, "user");
    let r = call(&mut s, "ui_messages", json!({}));
    assert_eq!(r["data"]["pending_count"], 1, "{r}");
    let p0 = &r["data"]["pending"][0];
    assert_eq!(p0["text"], "сделай здесь зубы");
    assert_eq!(p0["selection"]["region"], "mouth");
    assert_eq!(p0["selection"]["region_id"], 2);
    assert_eq!(p0["rev"], 3);
    assert!(r["summary"].as_str().unwrap().contains("UI:"), "{r}");

    // The agent answers: pending becomes empty, the message list has both roles.
    let r = call(
        &mut s,
        "ui_reply",
        json!({"text": "Добавил зубы, проверяю рендер."}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["answered"], 1);
    assert_eq!(r["data"]["id"], 2);
    let r = call(&mut s, "ui_messages", json!({"after": 0}));
    assert_eq!(r["data"]["pending_count"], 0);
    let msgs = r["data"]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 2, "{r}");
    assert_eq!(msgs[0]["role"], "user");
    assert_eq!(msgs[1]["role"], "assistant");
    assert_eq!(msgs[0]["answered"], true);
    assert_eq!(msgs[1]["text"], "Добавил зубы, проверяю рендер.");

    // Empty reply is rejected.
    let r = call(&mut s, "ui_reply", json!({"text": "   "}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    // The bridge is visible in the tool list.
    assert!(
        sculpt_ops::list_tools()
            .iter()
            .any(|t| t.name == "ui_messages")
    );
    assert!(
        sculpt_ops::list_tools()
            .iter()
            .any(|t| t.name == "ui_reply")
    );
    sculpt_ops::ui::reset(&out);
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn region_style_tool_sets_resets_and_reports() {
    let out = tmp_out("style");
    let mut s = Session::new(0.5, 4.0, &out);
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0, "region": "ball"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    // Default style is visible in get_state (explicit = false) ...
    let r = call(&mut s, "get_state", json!({}));
    let ball = r["data"]["regions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == "ball")
        .unwrap()
        .clone();
    assert_eq!(ball["style"]["explicit"], false, "{ball}");
    let default_color = ball["style"]["color"].as_str().unwrap().to_string();
    assert!(default_color.starts_with('#') && default_color.len() == 7);
    let rev_before = r["rev"].as_u64().unwrap();

    // ... and region_style stores an explicit colour, roughness and metalness.
    let r = call(
        &mut s,
        "region_style",
        json!({"region": "ball", "color": "#3366cc", "roughness": 0.2, "metalness": 0.8}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["style"]["color"], "#3366cc");
    assert_eq!(r["data"]["style"]["roughness"], 0.2);
    assert_eq!(r["data"]["style"]["metalness"], 0.8);
    assert_eq!(r["data"]["style"]["explicit"], true);
    assert_eq!(r["rev"].as_u64().unwrap(), rev_before + 1);
    // RGB array form, then a partial update keeps the other fields.
    let r = call(
        &mut s,
        "region_style",
        json!({"region": "ball", "color": [10, 20, 30]}),
    );
    assert_eq!(r["data"]["style"]["color"], "#0a141e", "{r}");
    assert_eq!(r["data"]["style"]["roughness"], 0.2);
    let r = call(
        &mut s,
        "region_style",
        json!({"region": "ball", "metalness": 0.1}),
    );
    assert_eq!(r["data"]["style"]["color"], "#0a141e");
    assert_eq!(r["data"]["style"]["metalness"], 0.1);

    // get_state reflects the stored style.
    let r = call(&mut s, "get_state", json!({}));
    let ball = r["data"]["regions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == "ball")
        .unwrap()
        .clone();
    assert_eq!(ball["style"]["color"], "#0a141e");
    assert_eq!(ball["style"]["explicit"], true);

    // Reset returns to the default by name.
    let r = call(
        &mut s,
        "region_style",
        json!({"region": "ball", "reset": true}),
    );
    assert_eq!(r["data"]["style"]["explicit"], false, "{r}");
    assert_eq!(r["data"]["style"]["color"], default_color);

    // Errors: unknown region, bad colour.
    let r = call(
        &mut s,
        "region_style",
        json!({"region": "nope", "color": "#000000"}),
    );
    assert_eq!(r["error"]["code"], "NOT_FOUND", "{r}");
    let r = call(
        &mut s,
        "region_style",
        json!({"region": "ball", "color": "blue"}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    // Registered as a mutating tool.
    let tools = sculpt_ops::list_tools();
    let st = tools.iter().find(|t| t.name == "region_style").unwrap();
    assert_eq!(serde_json::to_value(st.kind).unwrap(), "mutating");
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn model_library_tools_save_list_load() {
    let out = tmp_out("library");
    let mut s = Session::new(0.5, 4.0, &out);
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0, "region": "ball"}),
    );
    assert_eq!(r["ok"], true);

    // Empty library lists nothing.
    let r = call(&mut s, "list_models", json!({}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["count"], 0, "{r}");

    // Bad names are rejected.
    let r = call(&mut s, "save_model", json!({"name": "../evil"}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(&mut s, "save_model", json!({"name": ".hidden"}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(&mut s, "save_model", json!({"name": "a/b"}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    // Save into the library.
    let r = call(&mut s, "save_model", json!({"name": "ball one"}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["id"], "models/ball one.field");
    let file = out.join("models").join("ball one.field");
    assert!(file.is_file());
    let vol_saved = call(&mut s, "get_state", json!({}))["data"]["volume_mm3"]
        .as_f64()
        .unwrap();

    // list_models shows it.
    let r = call(&mut s, "list_models", json!({}));
    assert_eq!(r["data"]["count"], 1, "{r}");
    let m = &r["data"]["models"][0];
    assert_eq!(m["id"], "models/ball one.field");
    assert_eq!(m["name"], "ball one");
    assert_eq!(m["dir"], "models");
    assert_eq!(m["removable"], true);

    // Change the model: add a box, let the colour differ from the saved one.
    call(
        &mut s,
        "add_primitive",
        json!({"kind": "box", "center": [20, 0, 0], "half_extents_mm": [4, 4, 4], "region": "box"}),
    );
    let vol_big = call(&mut s, "get_state", json!({}))["data"]["volume_mm3"]
        .as_f64()
        .unwrap();
    assert!(vol_big > vol_saved + 100.0);

    // Loading the saved model restores the geometry as a new revision.
    let rev_before = call(&mut s, "get_state", json!({}))["rev"]
        .as_u64()
        .unwrap();
    let r = call(&mut s, "load_model", json!({"model": "ball one"}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"].as_u64().unwrap(), rev_before + 1);
    assert_eq!(r["data"]["regions"], 2, "{r}"); // body + ball
    let vol_loaded = call(&mut s, "get_state", json!({}))["data"]["volume_mm3"]
        .as_f64()
        .unwrap();
    assert!(
        (vol_loaded - vol_saved).abs() < 1.0,
        "{vol_loaded} vs {vol_saved}"
    );

    // Unknown model is NOT_FOUND.
    let r = call(&mut s, "load_model", json!({"model": "nope"}));
    assert_eq!(r["error"]["code"], "NOT_FOUND", "{r}");

    // A .field file in <out> itself is listed too and loadable by id.
    let top = out.join("top.field");
    std::fs::copy(&file, &top).unwrap();
    let r = call(&mut s, "list_models", json!({}));
    assert_eq!(r["data"]["count"], 2, "{r}");
    let r = call(&mut s, "load_model", json!({"model": "top.field"}));
    assert_eq!(r["ok"], true, "{r}");

    // Tools are registered.
    let names: Vec<String> = sculpt_ops::list_tools()
        .into_iter()
        .map(|t| t.name)
        .collect();
    for n in ["region_style", "list_models", "load_model", "save_model"] {
        assert!(names.iter().any(|x| x == n), "missing tool {n}");
    }
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn brush_selector_edits_only_painted_area() {
    let out = tmp_out("brush");
    let mut s = Session::new(0.5, 4.0, &out);
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let inside = |s: &mut Session, p: [f32; 3]| -> bool {
        call(s, "probe", json!({"point": p}))["data"]["inside"]
            .as_bool()
            .unwrap()
    };
    assert!(!inside(&mut s, [10.8, 0.0, 0.0]));
    assert!(!inside(&mut s, [0.0, 10.8, 0.0]));
    assert!(!inside(&mut s, [0.0, 0.0, 10.8]));

    // Inflate through the brush selector: two painted spots grow.
    let r = call(
        &mut s,
        "inflate",
        json!({
            "selector": {"brush": {"points": [[10, 0, 0], [0, 10, 0]], "radius_mm": 3.0}},
            "amount_mm": 1.0
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["cells_changed"].as_u64().unwrap() > 0, "{r}");
    assert!(inside(&mut s, [10.8, 0.0, 0.0]), "painted spot on +X grew");
    assert!(inside(&mut s, [0.0, 10.8, 0.0]), "painted spot on +Y grew");
    assert!(
        !inside(&mut s, [0.0, 0.0, 10.8]),
        "unpainted +Z side untouched"
    );
    assert!(
        !inside(&mut s, [-10.8, 0.0, 0.0]),
        "opposite side untouched"
    );

    // The selector schema advertises the brush variant.
    let tools = sculpt_ops::list_tools();
    let inflate = tools.iter().find(|t| t.name == "inflate").unwrap();
    let schema_text = serde_json::to_string(&inflate.input_schema).unwrap();
    assert!(
        schema_text.contains("brush"),
        "selector schema must mention brush"
    );
    assert!(
        schema_text.contains("points"),
        "brush schema must have points"
    );

    // assign_region with a brush stroke creates a named region on the painted area.
    let r = call(
        &mut s,
        "assign_region",
        json!({
            "selector": {"brush": {"points": [[10.0, 0.0, 0.0]], "radius_mm": 3.0}},
            "name": "painted"
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    let p = call(&mut s, "probe", json!({"point": [10.0, 0.0, 0.0]}));
    assert_eq!(p["data"]["region"], "painted", "{p}");
    let p = call(&mut s, "probe", json!({"point": [0.0, 0.0, -10.0]}));
    assert_eq!(p["data"]["region"], "body", "{p}");

    // smooth accepts the brush selector as well.
    let r = call(
        &mut s,
        "smooth",
        json!({"selector": {"brush": {"points": [[10, 0, 0]], "radius_mm": 2.5}}, "iterations": 1}),
    );
    assert_eq!(r["ok"], true, "{r}");

    // Validation: empty points, zero radius, mixed selectors, non-finite values.
    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"brush": {"points": [], "radius_mm": 3.0}}, "amount_mm": 0.5}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"brush": {"points": [[0, 0, 0]], "radius_mm": 0.0}}, "amount_mm": 0.5}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        "inflate",
        json!({
            "selector": {
                "brush": {"points": [[0, 0, 0]], "radius_mm": 3.0},
                "sphere": {"center": [0, 0, 0], "radius_mm": 2.0}
            },
            "amount_mm": 0.5
        }),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let many: Vec<[f32; 3]> = (0..300).map(|i| [i as f32 * 0.01, 0.0, 0.0]).collect();
    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"brush": {"points": many, "radius_mm": 3.0}}, "amount_mm": 0.5}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let _ = std::fs::remove_dir_all(&out);
}
