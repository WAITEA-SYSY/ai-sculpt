//! Head-scale benchmark (cell size h = 0.5 mm, ~90 mm head with ears and nose).
//!
//! Run with:
//!   cargo test --release -p sculpt-ops --test bench_head -- --ignored --nocapture

use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::Vec3;
use sculpt_ops::{Session, dispatch};
use sculpt_refs::{Mask, RefImage, WorldRect, mask_to_reference_png, model_mask, write_png};
use sculpt_sdf::{Grid, Primitive};
use serde_json::{Value, json};

fn call(s: &mut Session, tool: &str, args: Value) -> Value {
    serde_json::to_value(dispatch(s, tool, args)).unwrap()
}

fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    println!(
        "  {:<46} {:>9.1} ms",
        label,
        t.elapsed().as_secs_f64() * 1000.0
    );
    out
}

fn tmp_out() -> PathBuf {
    let d = std::env::temp_dir().join(format!("ai_sculpt_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn front_rect() -> WorldRect {
    WorldRect {
        origin: Vec3::new(-80.0, 0.0, 80.0),
        u_mm: Vec3::new(160.0, 0.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -160.0),
    }
}

fn side_rect() -> WorldRect {
    WorldRect {
        origin: Vec3::new(0.0, -80.0, 80.0),
        u_mm: Vec3::new(0.0, 160.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -160.0),
    }
}

/// Front and side silhouettes of a "truth" head (slightly bigger than the
/// starting model), 320x320 px = 0.5 mm/px.
fn truth_refs(out: &Path) -> (PathBuf, PathBuf) {
    let mut truth = Grid::new(1.0, 4.0);
    truth.add_primitive(&Primitive::ellipsoid(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(48.0, 50.0, 52.0),
    ));
    truth.add_primitive(&Primitive::ellipsoid(
        Vec3::new(0.0, 54.0, 0.0),
        Vec3::new(9.0, 14.0, 12.0),
    ));
    for sx in [-1.0f32, 1.0] {
        truth.add_primitive(&Primitive::capsule(
            Vec3::new(sx * 46.0, 0.0, 0.0),
            Vec3::new(sx * 58.0, 0.0, 8.0),
            11.0,
        ));
    }
    let n = 320usize;
    let placeholder = Mask::filled(n, n, false);
    let mk = |rect: WorldRect| RefImage {
        id: 0,
        view: "truth".to_string(),
        rect,
        width: n,
        height: n,
        mask: placeholder.clone(),
        source_path: String::new(),
        landmarks: Vec::new(),
        feature_masks: Vec::new(),
        rgb: None,
    };
    let front = model_mask(&truth, &mk(front_rect()), 1);
    let side = model_mask(&truth, &mk(side_rect()), 1);
    let fp = out.join("truth_front.png");
    let sp = out.join("truth_side.png");
    write_png(&fp, &mask_to_reference_png(&front)).unwrap();
    write_png(&sp, &mask_to_reference_png(&side)).unwrap();
    (fp, sp)
}

#[test]
#[ignore = "benchmark; run explicitly with --ignored --nocapture"]
fn bench_micro_head() {
    use sculpt_measure as m;
    let out = tmp_out();
    let (fp, _sp) = truth_refs(&out);
    let mut g = Grid::new(0.5, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(0.0, 0.0, 2.0), 45.0));
    g.add_primitive(&Primitive::ellipsoid(
        Vec3::new(0.0, 46.0, 0.0),
        Vec3::new(8.0, 14.0, 11.0),
    ));
    for sx in [-1.0f32, 1.0] {
        g.add_primitive(&Primitive::capsule(
            Vec3::new(sx * 44.0, 0.0, 0.0),
            Vec3::new(sx * 55.0, 0.0, 8.0),
            10.0,
        ));
    }
    println!(
        "\n== micro timings (h = 0.5, band {} solid {}) ==",
        g.blocks.len(),
        g.solid.count_ones()
    );
    let mesh = timed("grid.extract_mesh", || g.extract_mesh());
    println!(
        "  mesh: {} verts, {} tris",
        mesh.positions.len(),
        mesh.triangles.len()
    );
    timed("grid.extract_mesh (again)", || g.extract_mesh());
    timed("mesh.is_watertight", || mesh.is_watertight());
    let index = timed("SurfaceIndex::new", || {
        m::SurfaceIndex::new(&mesh, 4.0 * g.h)
    });
    timed("closest_hit x1000", || {
        let mut acc = 0.0f32;
        for i in 0..1000 {
            let a = i as f32 * 0.37;
            let p = Vec3::new(40.0 * a.cos(), 40.0 * a.sin(), 30.0 + (i % 17) as f32);
            acc += index.closest_hit(p).map(|h| h.distance).unwrap_or(0.0);
        }
        acc
    });
    timed("mass_props", || m::mass_props(&g));
    timed("components", || m::components(&g));
    timed("symmetry_error axis 0", || m::symmetry_error(&g, 0));
    timed("thickness_report (400 samples)", || {
        m::thickness_report(&g, None, 0.0, Some(400))
    });
    timed("diff_grids(g, g)", || m::diff_grids(&g, &g));
    let img = sculpt_refs::load_mask(Path::new(&fp)).unwrap();
    let r = RefImage {
        id: 1,
        view: "front".to_string(),
        rect: front_rect(),
        width: img.width,
        height: img.height,
        mask: img,
        source_path: String::new(),
        landmarks: Vec::new(),
        feature_masks: Vec::new(),
        rgb: None,
    };
    timed("model_mask (full res)", || {
        sculpt_refs::model_mask(&g, &r, 1)
    });
    timed("inside_points", || sculpt_refs::fit::inside_points(&g));
}

#[test]
#[ignore = "benchmark; run explicitly with --ignored --nocapture"]
fn bench_head_h05() {
    let out = tmp_out();
    let (fp, sp) = truth_refs(&out);
    let mut s = Session::new(0.5, 4.0, &out);
    println!("\n== build head (h = 0.5 mm) ==");
    let t0 = Instant::now();
    let build = |s: &mut Session, tool: &str, args: Value| {
        let r = call(s, tool, args);
        assert_eq!(r["ok"], true, "{tool}: {r}");
        r
    };
    timed("add sphere r=45 (commit delta)", || {
        build(
            &mut s,
            "add_primitive",
            json!({"kind": "sphere", "center": [0, 0, 2], "radius_mm": 45.0}),
        )
    });
    timed("add nose ellipsoid (smooth)", || {
        build(
            &mut s,
            "add_primitive",
            json!({"kind": "ellipsoid", "center": [0, 46, 0], "radii_mm": [8, 14, 11], "combine": "smooth_union", "blend_mm": 5.0}),
        )
    });
    for sx in [-1.0f32, 1.0] {
        timed("add ear capsule (smooth)", || {
            build(
                &mut s,
                "add_primitive",
                json!({"kind": "capsule", "a": [sx * 44.0, 0, 0], "b": [sx * 55.0, 0, 8], "radius_mm": 10.0, "combine": "smooth_union", "blend_mm": 5.0}),
            )
        });
    }
    for sx in [-1.0f32, 1.0] {
        timed("subtract eye socket", || {
            build(
                &mut s,
                "add_primitive",
                json!({"kind": "sphere", "center": [sx * 17.0, 38.0, 9.0], "radius_mm": 8.5, "combine": "subtract"}),
            )
        });
    }
    timed("assign_region head", || {
        build(
            &mut s,
            "assign_region",
            json!({"selector": {"aabb": {"min": [-80, -80, -80], "max": [80, 80, 80]}}, "name": "head"}),
        )
    });
    timed("inflate head 0.5 mm", || {
        build(
            &mut s,
            "inflate",
            json!({"selector": {"region": "head"}, "amount_mm": 0.5, "falloff_mm": 3.0}),
        )
    });
    println!(
        "  build total: {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let st = call(&mut s, "get_state", json!({}));
    println!(
        "  state: rev {} blocks {} mem {} MB",
        st["rev"], st["data"]["blocks"], st["data"]["memory_mb"]
    );

    println!("== single tool calls ==");
    let r = timed("mass_props (1st)", || call(&mut s, "mass_props", json!({})));
    assert_eq!(r["ok"], true, "{r}");
    timed("mass_props (2nd)", || call(&mut s, "mass_props", json!({})));
    let r = timed("components (1st)", || call(&mut s, "components", json!({})));
    assert_eq!(r["ok"], true, "{r}");
    timed("symmetry_error axis 0", || {
        call(&mut s, "symmetry_error", json!({"axis": 0}))
    });
    let r = timed("thickness_report", || {
        call(&mut s, "thickness_report", json!({"samples": 400}))
    });
    assert_eq!(r["ok"], true, "{r}");
    let r = timed("project x10", || {
        let mut last = Value::Null;
        for i in 0..10 {
            let a = i as f32 * 0.6;
            last = call(
                &mut s,
                "project",
                json!({"point": [60.0 * a.cos(), 60.0 * a.sin(), 50.0]}),
            );
        }
        last
    });
    assert_eq!(r["ok"], true, "{r}");
    timed("slice PNG+SVG 40 mm @ 6 px/mm", || {
        call(
            &mut s,
            "slice",
            json!({"plane_origin": [0, 0, 0], "plane_normal": [0, 0, 1], "extent_mm": 130.0, "px_per_mm": 6.0, "want": "both"}),
        )
    });
    let r = timed("render clay front+iso 512", || {
        call(
            &mut s,
            "render",
            json!({"views": ["front", "iso"], "mode": "clay", "size_px": 512}),
        )
    });
    assert_eq!(r["ok"], true, "{r}");
    let r = timed("render curvature front 512", || {
        call(
            &mut s,
            "render",
            json!({"views": ["front"], "mode": "curvature", "size_px": 512}),
        )
    });
    assert_eq!(r["ok"], true, "{r}");
    let r = timed("export_mesh stl", || {
        call(
            &mut s,
            "export_mesh",
            json!({"path": out.join("head.stl").to_string_lossy()}),
        )
    });
    assert_eq!(r["ok"], true, "{r}");
    println!(
        "  mesh: {} triangles, watertight {}",
        r["data"]["triangles"], r["data"]["watertight"]
    );
    let r = timed("export_mesh glb", || {
        call(
            &mut s,
            "export_mesh",
            json!({"path": out.join("head.glb").to_string_lossy()}),
        )
    });
    assert_eq!(r["ok"], true, "{r}");

    println!("== references, criteria, fit ==");
    let front = build(
        &mut s,
        "ref_add",
        json!({"view": "front", "image_path": fp.to_string_lossy(),
               "world_rect_mm": {"origin": [-80, 0, 80], "u_mm": [160, 0, 0], "v_mm": [0, 0, -160]}}),
    );
    let side = build(
        &mut s,
        "ref_add",
        json!({"view": "side", "image_path": sp.to_string_lossy(),
               "world_rect_mm": {"origin": [0, -80, 80], "u_mm": [0, 160, 0], "v_mm": [0, 0, -160]}}),
    );
    let (fid, sid) = (
        front["data"]["ref_id"].as_u64().unwrap(),
        side["data"]["ref_id"].as_u64().unwrap(),
    );
    build(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": fid, "landmarks": [{"name": "nose", "pixel": [160.0, 160.0]}]}),
    );
    build(
        &mut s,
        "ref_landmarks",
        json!({"ref_id": sid, "landmarks": [{"name": "nose", "pixel": [284.0, 160.0]}]}),
    );
    let r = timed("silhouette front (1st)", || {
        call(&mut s, "silhouette", json!({"view": "front"}))
    });
    assert_eq!(r["ok"], true, "{r}");
    println!(
        "  silhouette front IoU {} chamfer {}",
        r["data"]["iou"], r["data"]["chamfer_mm"]
    );
    timed("silhouette front (2nd)", || {
        call(&mut s, "silhouette", json!({"view": "front"}))
    });
    let r = timed("landmark_error", || {
        call(&mut s, "landmark_error", json!({}))
    });
    assert_eq!(r["ok"], true, "{r}");
    build(
        &mut s,
        "criteria_set",
        json!({"items": [
            {"name": "volume", "metric": "volume.mm3", "op": ">=", "value": 1000.0},
            {"name": "area", "metric": "surface_area.mm2", "op": ">=", "value": 1000.0},
            {"name": "single", "metric": "components.count", "op": "<=", "value": 1.0},
            {"name": "sym", "metric": "symmetry.iou", "args": {"axis": 0}, "op": ">=", "value": 0.9},
            {"name": "thick", "metric": "thickness.min_mm", "args": {"samples": 300}, "op": ">=", "value": 0.5},
            {"name": "front_iou", "metric": "silhouette.iou", "args": {"view": "front"}, "op": ">=", "value": 0.8},
            {"name": "landmark", "metric": "landmark.error_p95_mm", "op": "<=", "value": 5.0},
            {"name": "surf_prev", "metric": "revision.surface_p95_mm", "op": "<=", "value": 3.0}
        ]}),
    );
    let r = timed("criteria_check (8 criteria, cold)", || {
        call(&mut s, "criteria_check", json!({}))
    });
    assert_eq!(r["ok"], true, "{r}");
    println!(
        "  criteria: {} of {} passed",
        r["data"]["passed"], r["data"]["total"]
    );
    timed("criteria_check (warm)", || {
        call(&mut s, "criteria_check", json!({}))
    });
    let r = timed("diff_revs (parent..head)", || {
        let rev = s.doc.current_id();
        call(&mut s, "diff_revs", json!({"a": rev - 1, "b": rev}))
    });
    assert_eq!(r["ok"], true, "{r}");

    {
        let head = s.doc.grid().clone();
        let rl: Vec<sculpt_refs::RefImage> = s.doc.refs.all().to_vec();
        let rsl: Vec<&sculpt_refs::RefImage> = rl.iter().collect();
        let pts = timed("inside_points", || sculpt_refs::fit::inside_points(&head));
        println!("  inside points: {}", pts.len());
        timed("iou_model_ref step 2 (1 eval)", || {
            sculpt_refs::iou_model_ref(&head, rsl[0], 2)
        });
        timed("fit_morphs budget 10", || {
            sculpt_refs::fit_morphs(&head, &rsl, 2, 10)
        });
        timed("apply_morph identity", || {
            sculpt_refs::apply_morph(
                &head,
                &sculpt_refs::MorphParams::identity(sculpt_refs::default_pivot(&head)),
            )
            .unwrap()
        });
        let mut p2 = sculpt_refs::MorphParams::identity(sculpt_refs::default_pivot(&head));
        p2.scale = Vec3::new(1.02, 1.0, 1.0);
        let g2 = timed("apply_morph scale 1.02", || {
            sculpt_refs::apply_morph(&head, &p2).unwrap()
        });
        timed("fit_silhouette max_iter 1", || {
            let mut g = g2.clone();
            sculpt_refs::fit_silhouette(&mut g, &rsl, 1)
        });
    }
    let t = Instant::now();
    let r = call(
        &mut s,
        "fit_to_reference",
        json!({"mode": "both", "max_iter": 3}),
    );
    println!(
        "  {:<46} {:>9.1} ms",
        "fit_to_reference both (morphs + silhouette)",
        t.elapsed().as_secs_f64() * 1000.0
    );
    assert_eq!(r["ok"], true, "{r}");
    println!(
        "  fit: IoU {} -> {}, evals {}, sil iters {}, displacement p95 {} mm",
        r["data"]["fit"]["iou_before"],
        r["data"]["fit"]["iou_after"],
        r["data"]["fit"]["evals"],
        r["data"]["fit"]["silhouette_iterations"],
        r["data"]["fit"]["displacement"]["p95_mm"]
    );
    let cs = s.doc.cache_stats();
    println!(
        "  cache: hits {}, misses {}, revisions {}, mesh {:.1} MB",
        cs.hits,
        cs.misses,
        cs.revisions,
        cs.mesh_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("  artifacts: {}", out.display());
}
