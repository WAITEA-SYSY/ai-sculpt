//! M3 tests: typed command registry, dispatch responses and the full cycle
//! add_primitive -> inflate(region) -> slice -> criteria_check -> export.

use std::path::PathBuf;

use sculpt_ops::{Session, ToolKind, dispatch, list_tools};
use serde_json::{Value, json};

fn tmp_out(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ai_sculpt_m3_{name}_{}", std::process::id()))
}

fn call(s: &mut Session, tool: &str, args: Value) -> Value {
    serde_json::to_value(dispatch(s, tool, args)).unwrap()
}

#[test]
fn tool_table_has_schemas_and_kinds() {
    let tools = list_tools();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    for req in [
        "get_state",
        "history",
        "diff_revs",
        "probe",
        "raycast",
        "project",
        "slice",
        "mass_props",
        "thickness_at",
        "thickness_report",
        "components",
        "symmetry_error",
        "criteria_set",
        "criteria_check",
        "add_primitive",
        "inflate",
        "smooth",
        "stroke",
        "grab",
        "warp",
        "deform",
        "symmetrize",
        "assign_region",
        "lock_region",
        "rollback",
        "export_mesh",
        "export_field",
    ] {
        assert!(names.contains(&req), "missing tool {req}");
    }
    for t in &tools {
        assert!(
            t.input_schema.get("properties").is_some() || t.input_schema.get("type").is_some(),
            "schema for {} has no properties/type: {}",
            t.name,
            t.input_schema
        );
    }
    let add = tools.iter().find(|t| t.name == "add_primitive").unwrap();
    assert_eq!(add.kind, ToolKind::Mutating);
    assert!(add.undoable);
    let props = add.input_schema["properties"].as_object().unwrap();
    assert!(props.contains_key("kind") && props.contains_key("combine"));
    let probe = tools.iter().find(|t| t.name == "probe").unwrap();
    assert_eq!(probe.kind, ToolKind::ReadOnly);
    let set = tools.iter().find(|t| t.name == "criteria_set").unwrap();
    assert_eq!(set.kind, ToolKind::StateMutating);
    // The whole table serializes to compact JSON (no NaN, no cyclic data).
    let s = serde_json::to_string(&tools).unwrap();
    assert!(s.len() > 5000);
}

#[test]
fn scenario_add_inflate_slice_criteria_export() {
    let out = tmp_out("scenario");
    let _ = std::fs::remove_dir_all(&out);
    let mut s = Session::new(0.25, 4.0, &out);

    // Empty document state.
    let r = call(&mut s, "get_state", json!({}));
    assert_eq!(r["ok"], true);
    assert_eq!(r["rev"], 0);
    assert_eq!(r["data"]["blocks"]["band"], 0);
    assert_eq!(r["data"]["cell_mm"], 0.25);
    assert!(r["summary"].as_str().unwrap().contains("ревизия 0"));

    // 1. add_primitive: sphere r=10.
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 1);
    assert!(r["summary"].as_str().unwrap().contains("сфера r=10"));
    let d = &r["data"]["delta"];
    assert!(d["volume_mm3"].as_f64().unwrap() > 4100.0);
    assert!(d["volume_delta_mm3"].as_f64().unwrap() > 4100.0);
    assert_eq!(d["iou_prev"], 0.0);
    assert!(d["bounds_mm"]["min"].is_array());

    // 2. label the +X cap as a region, then inflate that region.
    let r = call(
        &mut s,
        "assign_region",
        json!({"selector": {"sphere": {"center": [10, 0, 0], "radius_mm": 3.0}}, "name": "nose"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 2);
    assert!(r["data"]["cells_labelled"].as_u64().unwrap() > 1000);

    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"region": "nose"}, "amount_mm": 0.6, "falloff_mm": 1.5}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 3);
    assert!(r["data"]["cells_changed"].as_u64().unwrap() > 0);
    assert!(r["data"]["delta"]["volume_delta_mm3"].as_f64().unwrap() > 0.0);
    let iou = r["data"]["delta"]["iou_prev"].as_f64().unwrap();
    assert!(iou < 1.0 && iou > 0.9, "iou_prev {iou}");
    assert!(r["summary"].as_str().unwrap().contains("IoU"));

    // Probe confirms the nose grew on +X; the far side stayed put.
    let r = call(&mut s, "probe", json!({"point": [10.3, 0, 0]}));
    assert_eq!(r["data"]["inside"], true);
    assert_eq!(r["data"]["region"], "nose");
    let r = call(&mut s, "probe", json!({"point": [10.8, 0, 0]}));
    assert_eq!(r["data"]["inside"], false);
    let r = call(&mut s, "probe", json!({"point": [-10.3, 0, 0]}));
    assert_eq!(r["data"]["inside"], false, "far side untouched");

    // 3. slice through the equator with PNG + SVG artifacts.
    let r = call(
        &mut s,
        "slice",
        json!({"plane_origin": [0, 0, 0], "plane_normal": [0, 0, 1], "extent_mm": 30.0, "px_per_mm": 4.0, "want": "both"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let png = r["data"]["png_path"].as_str().unwrap().to_string();
    let svg = r["data"]["svg_path"].as_str().unwrap().to_string();
    assert!(
        PathBuf::from(&png).exists() && png.ends_with(".png"),
        "png {png}"
    );
    assert!(
        PathBuf::from(&svg).exists() && svg.ends_with(".svg"),
        "svg {svg}"
    );
    // Equator circle ~ pi * 10^2 = 314.16 mm², plus a little from the nose.
    let area = r["data"]["area_mm2"].as_f64().unwrap();
    assert!(area > 310.0 && area < 330.0, "slice area {area}");
    assert_eq!(r["data"]["loops"].as_array().unwrap().len(), 1);
    assert_eq!(r["data"]["image_px"], json!([120, 120]));
    let svg_text = std::fs::read_to_string(&svg).unwrap();
    assert!(svg_text.contains("<path"));

    // 4. criteria: set and check. The asymmetric nose breaks the strict
    // symmetry criterion, silhouette.iou is not available yet.
    let r = call(
        &mut s,
        "criteria_set",
        json!({"items": [
            {"name": "vol_min", "metric": "volume.mm3", "op": ">=", "value": 4000.0},
            {"name": "one_piece", "metric": "components.count", "op": "==", "value": 1},
            {"name": "sym_x", "metric": "symmetry.iou", "args": {"axis": 0}, "op": ">=", "value": 0.999},
            {"name": "front_iou", "metric": "silhouette.iou", "args": {"view": "front", "ref": "front"}, "op": ">=", "value": 0.9}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["count"], 4);
    assert_eq!(r["rev"], 3, "criteria_set does not create a revision");

    let r = call(&mut s, "criteria_check", json!({}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["pass"], false);
    assert_eq!(r["data"]["passed"], 2, "{r}");
    assert_eq!(r["data"]["total"], 4);
    assert!(r["summary"].as_str().unwrap().contains("sym_x"));
    let items = r["data"]["items"].as_array().unwrap();
    let sym = items.iter().find(|i| i["name"] == "sym_x").unwrap();
    assert_eq!(sym["pass"], false);
    assert!(sym["value"].as_f64().unwrap() < 0.999);
    let front = items.iter().find(|i| i["name"] == "front_iou").unwrap();
    assert_eq!(front["pass"], false);
    // No references were added in this scenario: the metric reports a clear error.
    assert!(
        front["error"].as_str().unwrap().contains("референс"),
        "unexpected error: {}",
        front["error"]
    );
    let vol = items.iter().find(|i| i["name"] == "vol_min").unwrap();
    assert_eq!(vol["pass"], true);
    assert!(vol["margin"].as_f64().unwrap() > 0.0);

    // 5. FAIL -> rollback to rev 1 (plain sphere): symmetry passes again.
    let r = call(&mut s, "rollback", json!({"rev": 1}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 4);
    assert!(r["data"]["delta"]["volume_delta_mm3"].as_f64().unwrap() < 0.0);
    assert!(r["summary"].as_str().unwrap().contains("откат"));
    let r = call(&mut s, "criteria_check", json!({}));
    assert_eq!(r["data"]["passed"], 3, "{r}");
    assert_eq!(r["data"]["pass"], false, "front_iou is still unavailable");

    // History: newest first along the lineage.
    let r = call(&mut s, "history", json!({"limit": 10}));
    let revs: Vec<u64> = r["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["rev"].as_u64().unwrap())
        .collect();
    assert_eq!(revs, vec![4, 3, 2, 1, 0]);
    assert_eq!(r["data"]["items"][0]["tool"], "rollback");
    let r = call(&mut s, "history", json!({"limit": 2}));
    assert_eq!(r["data"]["items"].as_array().unwrap().len(), 2);

    // Diff between the failed branch and the rollback.
    let r = call(&mut s, "diff_revs", json!({"a": 3, "b": 4}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["iou"].as_f64().unwrap() > 0.9);
    assert!(r["data"]["volume_delta_mm3"].as_f64().unwrap() < 0.0);
    assert!(r["data"]["changed_bounds_mm"]["min"].is_array());

    // Rollback to a missing revision is NOT_FOUND and does not move the head.
    let r = call(&mut s, "rollback", json!({"rev": 42}));
    assert_eq!(r["ok"], false);
    assert_eq!(r["error"]["code"], "NOT_FOUND");
    assert_eq!(r["rev"], 4);

    // 6. export: STL, OBJ, and a field snapshot round-trip.
    let stl = out.join("model.stl");
    let r = call(
        &mut s,
        "export_mesh",
        json!({"path": stl.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["watertight"], true);
    assert!(r["data"]["triangles"].as_u64().unwrap() > 1000);
    assert!(stl.exists());
    let obj = out.join("model.obj");
    let r = call(
        &mut s,
        "export_mesh",
        json!({"path": obj.to_string_lossy(), "format": "obj"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(obj.exists());
    // GLB: binary glTF 2.0 with one mesh; positions are in metres.
    let glb = out.join("model.glb");
    let r = call(
        &mut s,
        "export_mesh",
        json!({"path": glb.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["watertight"], true);
    assert_eq!(r["data"]["units"], "m");
    let bytes = std::fs::read(&glb).unwrap();
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
    let total = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(total, bytes.len(), "GLB header length must match the file");
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(jlen % 4, 0);
    let json: Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    assert_eq!(json["asset"]["version"], "2.0");
    assert_eq!(json["meshes"][0]["primitives"][0]["mode"], 4);
    let n_tris = r["data"]["triangles"].as_u64().unwrap() as usize;
    let n_verts = json["accessors"][0]["count"].as_u64().unwrap() as usize;
    assert!(n_verts > 1000);
    assert_eq!(
        json["accessors"][2]["count"].as_u64().unwrap() as usize,
        n_tris * 3
    );
    // BIN chunk: positions + normals (f32x3 per vertex) + u32 indices.
    let bin_off = 20 + jlen;
    let blen = u32::from_le_bytes(bytes[bin_off..bin_off + 4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[bin_off + 4..bin_off + 8], b"BIN\0");
    assert_eq!(blen, n_verts * 24 + n_tris * 3 * 4);
    let p0 = f32::from_le_bytes(bytes[bin_off + 8..bin_off + 12].try_into().unwrap());
    assert!(p0.abs() < 0.02, "positions are in metres, got {p0}");
    let mmax = json["accessors"][0]["max"][0].as_f64().unwrap();
    assert!((mmax - 0.011).abs() < 0.004, "bound max in metres: {mmax}");

    // Unsupported format.
    let r = call(&mut s, "export_mesh", json!({"path": "x.3mf"}));
    assert_eq!(r["ok"], false);
    assert_eq!(r["error"]["code"], "INVALID_ARGS");

    let fld = out.join("model.field");
    let r = call(
        &mut s,
        "export_field",
        json!({"path": fld.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["bytes"].as_u64().unwrap() > 1000);
    let g2 = sculpt_sdf::field_io::read_field(&fld).unwrap();
    let g1 = s.doc.grid();
    assert_eq!(g1.blocks.len(), g2.blocks.len());
    assert_eq!(g1.solid.count_ones(), g2.solid.count_ones());
    for (k, b) in g1.blocks.iter() {
        let b2 = g2.blocks.get(k).unwrap();
        assert_eq!(b.phi, b2.phi);
        assert_eq!(b.labels, b2.labels);
    }
    assert_eq!(g1.regions.len(), g2.regions.len());
    for (a, b) in g1.regions.iter().zip(g2.regions.iter()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.name, b.name);
        assert_eq!(a.parent, b.parent);
        assert_eq!(a.locked, b.locked);
    }

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn registry_errors_and_more_tools() {
    let out = tmp_out("errors");
    let mut s = Session::new(0.25, 4.0, &out);

    // Unknown tool.
    let r = call(&mut s, "nope", json!({}));
    assert_eq!(r["ok"], false);
    assert_eq!(r["error"]["code"], "UNKNOWN_TOOL");

    // Invalid args: bad type, missing field, bad enum strings.
    let r = call(&mut s, "probe", json!({"point": "hello"}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS");
    let r = call(&mut s, "inflate", json!({"selector": {"all": true}}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS");
    let r = call(&mut s, "symmetrize", json!({"axis": 7}));
    assert_eq!(r["error"]["code"], "INVALID_ARGS");

    // Empty model: measurements fail cleanly or return zeros.
    let r = call(&mut s, "project", json!({"point": [0, 0, 0]}));
    assert_eq!(r["ok"], false);
    assert_eq!(r["error"]["code"], "INVALID_STATE");
    let r = call(&mut s, "thickness_at", json!({"point": [0, 0, 0]}));
    assert_eq!(r["error"]["code"], "INVALID_STATE");
    let r = call(&mut s, "mass_props", json!({}));
    assert_eq!(r["ok"], true);
    assert_eq!(r["data"]["volume_mm3"], 0.0);
    assert_eq!(r["data"]["bounds"], Value::Null);
    let r = call(&mut s, "components", json!({}));
    assert_eq!(r["data"]["count"], 0);
    let r = call(&mut s, "criteria_check", json!({}));
    assert_eq!(r["ok"], true);
    assert_eq!(r["data"]["total"], 0);
    assert_eq!(r["data"]["pass"], true);

    // Two disjoint spheres -> two components.
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 8.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "sphere", "center": [20, 0, 0], "radius_mm": 4.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut s, "components", json!({}));
    assert_eq!(r["data"]["count"], 2);
    assert_eq!(r["data"]["items"].as_array().unwrap().len(), 2);

    // Subtract cuts the top; smooth union capsule bridges the pieces.
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "box", "center": [0, 0, 20], "half_extents_mm": [30, 30, 20], "combine": "subtract"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["delta"]["volume_delta_mm3"].as_f64().unwrap() < 0.0);
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "capsule", "a": [-8, 0, 0], "b": [20, 0, 0], "radius_mm": 2.0, "combine": "smooth_union", "blend_mm": 1.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut s, "components", json!({}));
    assert_eq!(
        r["data"]["count"], 1,
        "bridge must merge the components: {r}"
    );

    // Read-only measurements.
    let r = call(
        &mut s,
        "raycast",
        json!({"origin": [0, 0, 30], "dir": [0, 0, -1], "max_mm": 100.0, "mode": "all"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["count"].as_u64().unwrap() >= 2);
    let r = call(&mut s, "project", json!({"point": [0, 0, 20]}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["distance_mm"].as_f64().unwrap() > 0.0);
    let r = call(&mut s, "mass_props", json!({}));
    assert!(r["data"]["volume_mm3"].as_f64().unwrap() > 100.0);
    let r = call(&mut s, "thickness_at", json!({"point": [0, 0, 0]}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["thickness_mm"].as_f64().unwrap() > 0.0);
    let r = call(
        &mut s,
        "thickness_report",
        json!({"samples": 60, "min_mm": 2.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["samples"].as_u64().unwrap() > 0);
    let r = call(&mut s, "symmetry_error", json!({"axis": 0}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["iou"].as_f64().unwrap() > 0.5);

    // Lock: hard edit is rejected with LOCKED and does not create a revision.
    let rev_before = s.doc.current_id();
    let r = call(
        &mut s,
        "assign_region",
        json!({"selector": {"sphere": {"center": [20, 0, 0], "radius_mm": 5.0}}, "name": "tip"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "lock_region",
        json!({"name": "tip", "locked": true}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let rev_locked = s.doc.current_id();
    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"region": "tip"}, "amount_mm": 0.5}),
    );
    assert_eq!(r["ok"], false);
    assert_eq!(r["error"]["code"], "LOCKED");
    assert_eq!(r["rev"], rev_locked);
    assert_eq!(s.doc.current_id(), rev_locked);
    // Soft lock: smooth skips the locked cells and reports them.
    let r = call(
        &mut s,
        "smooth",
        json!({"selector": {"all": true}, "strength": 0.3, "iterations": 1}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["locked_skipped"].as_u64().unwrap() > 0);
    assert!(rev_locked > rev_before);

    // Selector validation.
    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"all": true, "sphere": {"center": [0, 0, 0], "radius_mm": 1.0}}, "amount_mm": 0.1}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS");
    let r = call(
        &mut s,
        "inflate",
        json!({"selector": {"region": "nope"}, "amount_mm": 0.1}),
    );
    assert_eq!(r["error"]["code"], "NOT_FOUND");

    // Other edit tools smoke: stroke, grab, warp, deform, symmetrize.
    let r = call(
        &mut s,
        "stroke",
        json!({"kind": "crease", "path": [[0, 0, -1.5], [1, 0, -1.5]], "radius_mm": 1.5, "amount_mm": 0.2}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "grab",
        json!({"from": [-8, 0, 0], "to": [-9.0, 0, 0], "falloff_mm": 2.5}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "warp",
        json!({"selector": {"all": true}, "translate_mm": [1.0, 0, 0], "rotate_deg": [0, 0, 5.0], "scale": 0.98}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut s,
        "deform",
        json!({"kind": "twist", "selector": {"all": true}, "axis": [0, 0, 1], "amount": 0.004}),
    );
    assert_eq!(r["ok"], true, "{r}");
    // Mirroring across Z would rewrite locked cells of the cut tip -> LOCKED.
    let r = call(&mut s, "symmetrize", json!({"axis": 2, "keep": 1}));
    assert_eq!(r["ok"], false);
    assert_eq!(r["error"]["code"], "LOCKED");
    let r = call(
        &mut s,
        "lock_region",
        json!({"name": "tip", "locked": false}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut s, "symmetrize", json!({"axis": 2, "keep": 1}));
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut s, "get_state", json!({}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["data"]["regions"].as_array().unwrap().len() >= 2);
    assert_eq!(r["data"]["criteria_count"], 0);

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn torus_and_rotated_primitives() {
    // Torus around Z: R=8, tube r=2.5 -> volume 2 pi^2 R r^2.
    let out = tmp_out("torus");
    let mut s = Session::new(0.25, 4.0, &out);
    let r = call(
        &mut s,
        "add_primitive",
        json!({"kind": "torus", "center": [0, 0, 0], "major_radius_mm": 8.0, "minor_radius_mm": 2.5}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["summary"].as_str().unwrap().contains("тор R=8"));
    let exact = 2.0 * std::f64::consts::PI * std::f64::consts::PI * 8.0 * 6.25;
    let vol = r["data"]["delta"]["volume_mm3"].as_f64().unwrap();
    assert!(
        (vol - exact).abs() / exact < 0.015,
        "torus volume {vol} vs {exact}"
    );
    // The hole is empty, the tube is solid, above the tube is empty.
    let r = call(&mut s, "probe", json!({"point": [0.0, 0.0, 0.0]}));
    assert_eq!(r["data"]["inside"], false, "torus hole must be empty");
    let r = call(&mut s, "probe", json!({"point": [8.0, 0.0, 0.0]}));
    assert_eq!(r["data"]["inside"], true, "tube at R=8 must be solid");
    let r = call(&mut s, "probe", json!({"point": [8.0, 0.0, 2.8]}));
    assert_eq!(r["data"]["inside"], false, "above the tube must be empty");
    let r = call(&mut s, "mass_props", json!({}));
    let bb = &r["data"]["bounds"];
    let dz = bb["max"][2].as_f64().unwrap() - bb["min"][2].as_f64().unwrap();
    assert!((dz - 5.0).abs() < 0.4, "torus z extent {dz}");
    let dx = bb["max"][0].as_f64().unwrap() - bb["min"][0].as_f64().unwrap();
    assert!((dx - 21.0).abs() < 0.4, "torus x extent {dx}");
    // Watertight mesh; the torus is a single component.
    let obj = out.join("torus.obj").to_string_lossy().to_string();
    let e = call(&mut s, "export_mesh", json!({"path": obj}));
    assert_eq!(e["ok"], true, "{e}");
    assert_eq!(e["data"]["watertight"], true);
    let r = call(&mut s, "components", json!({}));
    assert_eq!(r["data"]["count"], 1);

    // Torus around X (axis rotated): x extent = 2*r, y/z extent = 2*(R+r).
    let mut sx = Session::new(0.25, 4.0, tmp_out("torusx"));
    let r = call(
        &mut sx,
        "add_primitive",
        json!({"kind": "torus", "center": [0, 0, 0], "major_radius_mm": 8.0, "minor_radius_mm": 2.5, "axis": [1.0, 0.0, 0.0]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut sx, "probe", json!({"point": [0.0, 8.0, 0.0]}));
    assert_eq!(r["data"]["inside"], true, "tube along Y for axis X");
    let r = call(&mut sx, "probe", json!({"point": [0.0, 0.0, 8.0]}));
    assert_eq!(r["data"]["inside"], true, "tube along Z for axis X");
    // Invalid radii are rejected.
    let r = call(
        &mut sx,
        "add_primitive",
        json!({"kind": "torus", "major_radius_mm": 2.0, "minor_radius_mm": 3.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS");

    // Rotated box: 12 x 4 x 16 (half 6, 2, 8) rotated 90 deg around Z -> 4 x 12 x 16.
    let out2 = tmp_out("rotbox");
    let mut s2 = Session::new(0.25, 4.0, &out2);
    let r = call(
        &mut s2,
        "add_primitive",
        json!({"kind": "box", "center": [0, 0, 0], "half_extents_mm": [6.0, 2.0, 8.0], "rot_deg": [0.0, 0.0, 90.0]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["summary"].as_str().unwrap().contains("поворот"));
    let r = call(&mut s2, "mass_props", json!({}));
    let vol = r["data"]["volume_mm3"].as_f64().unwrap();
    assert!(
        (vol - 768.0).abs() / 768.0 < 0.02,
        "rotated box volume {vol}"
    );
    let bb = &r["data"]["bounds"];
    let dx = bb["max"][0].as_f64().unwrap() - bb["min"][0].as_f64().unwrap();
    let dy = bb["max"][1].as_f64().unwrap() - bb["min"][1].as_f64().unwrap();
    let dz = bb["max"][2].as_f64().unwrap() - bb["min"][2].as_f64().unwrap();
    assert!((dx - 4.0).abs() < 0.3, "x extent after Z rotation: {dx}");
    assert!((dy - 12.0).abs() < 0.3, "y extent after Z rotation: {dy}");
    assert!((dz - 16.0).abs() < 0.3, "z extent: {dz}");
    let r = call(&mut s2, "probe", json!({"point": [0.5, 5.5, 0.0]}));
    assert_eq!(r["data"]["inside"], true, "rotated box is long along Y");
    let r = call(&mut s2, "probe", json!({"point": [5.5, 0.5, 0.0]}));
    assert_eq!(r["data"]["inside"], false, "rotated box is thin along X");

    // Rotated ellipsoid: radii (10, 4, 6) rotated 90 deg around Z -> long axis Y.
    let out3 = tmp_out("rotell");
    let mut s3 = Session::new(0.25, 4.0, &out3);
    let r = call(
        &mut s3,
        "add_primitive",
        json!({"kind": "ellipsoid", "center": [0, 0, 0], "radii_mm": [10.0, 4.0, 6.0], "rot_deg": [0.0, 0.0, 90.0]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(&mut s3, "probe", json!({"point": [0.0, 9.0, 0.0]}));
    assert_eq!(r["data"]["inside"], true, "long axis is now Y");
    let r = call(&mut s3, "probe", json!({"point": [9.0, 0.0, 0.0]}));
    assert_eq!(r["data"]["inside"], false, "X extent is only 4 mm");
    let r = call(&mut s3, "mass_props", json!({}));
    let exact = 4.0 / 3.0 * std::f64::consts::PI * 10.0 * 4.0 * 6.0;
    let vol = r["data"]["volume_mm3"].as_f64().unwrap();
    assert!(
        (vol - exact).abs() / exact < 0.02,
        "rotated ellipsoid volume {vol} vs {exact}"
    );

    let _ = std::fs::remove_dir_all(&out);
    let _ = std::fs::remove_dir_all(&out2);
    let _ = std::fs::remove_dir_all(&out3);
}
