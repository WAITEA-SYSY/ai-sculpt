//! M1 tests for the document layer: COW revisions, rollback, branches and
//! revision diffs.

use std::f32::consts::PI;
use std::sync::Arc;

use glam::Vec3;
use sculpt_ops::{Document, SurfaceIndex, diff_grids, diff_revs};
use sculpt_sdf::{Combine, Grid, Mesh, Primitive, Selector};

fn signed_sphere(doc: &mut Document) -> sculpt_ops::RevId {
    let mut g = doc.grid().clone();
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    doc.commit("add_primitive", "сфера r=10 мм", g)
}

fn inflate_plus_x(doc: &Document) -> Grid {
    let mut g = doc.grid().clone();
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
    };
    let st = g.inflate(&sel, 0.6, 1.5).unwrap();
    assert!(st.cells_changed > 0);
    g
}

#[test]
fn revisions_share_untouched_blocks() {
    let mut doc = Document::new(0.25, 4.0);
    assert_eq!(doc.current_id(), 0);
    assert_eq!(doc.len(), 1);
    assert_eq!(doc.revision(0).unwrap().parent, None);

    let r1 = signed_sphere(&mut doc);
    assert_eq!(r1, 1);
    let g2 = inflate_plus_x(&doc);
    let r2 = doc.commit("inflate", "локальный свеллинг на +X", g2);
    assert_eq!(r2, 2);
    assert_eq!(doc.current_id(), r2);

    let g1 = doc.grid_of(r1).unwrap();
    let g2 = doc.grid_of(r2).unwrap();
    let mut shared = 0usize;
    let mut unshared = 0usize;
    for (key, b1) in g1.blocks.iter() {
        let b2 = g2
            .blocks
            .get(key)
            .expect("inflate must not drop band blocks");
        if Arc::ptr_eq(b1, b2) {
            shared += 1;
            if key.x < 0 {
                // Blocks on the far (-X) side are nowhere near the selector.
                assert!(
                    Arc::ptr_eq(b1, b2),
                    "far block {key:?} must be shared between revisions"
                );
            }
        } else {
            unshared += 1;
            assert!(
                key.x >= 0,
                "block {key:?} is on the far side and must not be rewritten"
            );
        }
    }
    assert!(shared > 0, "untouched blocks must stay shared");
    assert!(
        unshared > 0,
        "inflate must rewrite blocks near the selector"
    );

    // The grid clone inside the document is COW: its map Arc is distinct from
    // the committed one, yet the entries are shared.
    assert!(!Arc::ptr_eq(&g1.blocks, &g2.blocks));

    // Delta stored on commit matches a fresh diff against the parent.
    let d = diff_revs(&doc, r1, r2).unwrap();
    let delta = doc.revision(r2).unwrap().op.delta.unwrap();
    assert_eq!(delta.iou_prev, d.iou);
    assert_eq!(delta.volume_delta_mm3, d.volume_delta_mm3);
    assert_eq!(delta.volume_mm3, d.volume_b_mm3);

    // The diff describes what the inflate did.
    assert!(d.iou > 0.8 && d.iou < 1.0, "iou = {}", d.iou);
    assert!(
        d.volume_delta_mm3 > 1.0,
        "volume must grow: {}",
        d.volume_delta_mm3
    );
    // Only a small share of the sphere moved, so mean and p95 are bounded by
    // the max distance, but p95 can be zero when under 5% of the samples moved.
    assert!(d.mean_surface_mm > 0.0 && d.mean_surface_mm < 2.0);
    assert!(d.p95_surface_mm <= d.max_surface_mm);
    assert!(d.mean_surface_mm <= d.max_surface_mm);
    assert!(d.max_surface_mm > 0.5);
    assert!(d.surface_samples > 1000);
    assert!(d.changed_blocks > 0);
    // The edit plus the one-block redistance halo touches blocks from x = 0
    // (block 0) up to the inflated side, but nothing on the -X half.
    let bb = d.changed_bounds_mm.unwrap();
    assert!(
        bb.max.x > 9.0,
        "changed bounds must reach the inflated side: {bb:?}"
    );
    assert!(
        bb.min.x >= 0.0,
        "changed bounds must not reach the -X half: {bb:?}"
    );

    // Cell-integral volume of the sphere is close to the analytic one.
    let exact = 4.0 / 3.0 * PI * 10.0f32.powi(3);
    assert!(
        (d.volume_a_mm3 - exact).abs() / exact < 0.01,
        "cell volume {} vs analytic {exact}",
        d.volume_a_mm3
    );
}

#[test]
fn rollback_creates_child_and_preserves_history() {
    let mut doc = Document::new(0.25, 4.0);
    let r1 = signed_sphere(&mut doc);
    let g2 = inflate_plus_x(&doc);
    let r2 = doc.commit("inflate", "локальный свеллинг на +X", g2);

    let r3 = doc.rollback(r1).unwrap();
    assert_eq!(r3, 3);
    assert_eq!(doc.revision(r3).unwrap().parent, Some(r2));
    assert_eq!(doc.current_id(), r3);
    assert_eq!(doc.revision(r3).unwrap().op.tool, "rollback");
    assert!(doc.revision(r3).unwrap().op.summary.contains("ревизии 1"));

    // The rollback grid shares every block with the target revision.
    let g1 = doc.grid_of(r1).unwrap();
    let g3 = doc.grid_of(r3).unwrap();
    assert_eq!(g1.blocks.len(), g3.blocks.len());
    for (key, b1) in g1.blocks.iter() {
        let b3 = g3.blocks.get(key).expect("rollback must keep every block");
        assert!(
            Arc::ptr_eq(b1, b3),
            "block {key:?} is not shared with the target revision"
        );
    }
    assert_eq!(g1.solid.count_ones(), g3.solid.count_ones());

    // Comparing the target with the rollback is trivial.
    let d = diff_revs(&doc, r1, r3).unwrap();
    assert_eq!(d.iou, 1.0);
    assert_eq!(d.volume_delta_mm3, 0.0);
    assert_eq!(d.mean_surface_mm, 0.0);
    assert_eq!(d.p95_surface_mm, 0.0);
    assert_eq!(d.max_surface_mm, 0.0);
    assert_eq!(d.changed_blocks, 0);
    assert!(d.changed_bounds_mm.is_none());

    // Comparing the pre-rollback state with the rollback measures the revert.
    let fwd = diff_revs(&doc, r1, r2).unwrap();
    let back = diff_revs(&doc, r2, r3).unwrap();
    assert!(back.volume_delta_mm3 < 0.0);
    assert!((back.volume_delta_mm3 + fwd.volume_delta_mm3).abs() < 1e-3);
    assert!((back.iou - fwd.iou).abs() < 1e-4);
    assert_eq!(back.changed_blocks, fwd.changed_blocks);

    // History walks the lineage from the head: rollback, inflate, add, init.
    let hist = doc.history(None);
    let ids: Vec<u32> = hist.iter().map(|e| e.rev).collect();
    assert_eq!(ids, vec![3, 2, 1, 0]);
    assert_eq!(hist[0].tool, "rollback");
    assert_eq!(hist[0].parent, Some(2));
    assert!(hist[0].delta.unwrap().volume_delta_mm3 < 0.0);
    assert_eq!(hist[1].tool, "inflate");
    assert_eq!(hist[1].parent, Some(1));
    assert!(hist[1].delta.unwrap().volume_delta_mm3 > 0.0);
    assert_eq!(hist[3].parent, None);
    assert!(hist[3].delta.is_none());

    let lim = doc.history(Some(2));
    assert_eq!(lim.len(), 2);
    assert_eq!(lim[0].rev, 3);
    assert_eq!(lim[1].rev, 2);

    // A commit after a rollback continues from the rollback head.
    let g4 = inflate_plus_x(&doc);
    let r4 = doc.commit("inflate", "свеллинг после отката", g4);
    assert_eq!(r4, 4);
    assert_eq!(doc.revision(r4).unwrap().parent, Some(3));
    assert_eq!(doc.history(None)[0].rev, 4);

    // Unknown revisions are rejected.
    assert!(doc.rollback(99).is_err());
    assert!(doc.checkout(99).is_err());
    assert!(doc.revision(99).is_err());
    assert!(doc.lineage(99).is_err());
}

#[test]
fn checkout_creates_branches() {
    let mut doc = Document::new(0.25, 4.0);
    let base = signed_sphere(&mut doc);

    // Branch A: inflate the +X side.
    let ga = inflate_plus_x(&doc);
    let a = doc.commit("inflate", "ветка A: свеллинг +X", ga);
    assert_eq!(a, 2);

    // Branch B: go back to the base revision and cut the top off.
    doc.checkout(base).unwrap();
    assert_eq!(doc.current_id(), base);
    let mut gb = doc.grid().clone();
    let cutter = Primitive::boxy(Vec3::new(0.0, 0.0, 20.0), Vec3::new(40.0, 40.0, 20.0));
    gb.combine_primitive(&cutter, Combine::Subtract, 0.0, 0);
    let b = doc.commit("subtract", "ветка B: срез сверху", gb);
    assert_eq!(b, 3);
    assert_eq!(doc.revision(b).unwrap().parent, Some(base));

    assert_eq!(doc.children(base), vec![a, b]);
    assert_eq!(doc.children(a), Vec::<u32>::new());
    assert_eq!(doc.children(b), Vec::<u32>::new());
    assert_eq!(doc.lineage(b).unwrap(), vec![b, base, 0]);
    assert_eq!(doc.lineage(a).unwrap(), vec![a, base, 0]);
    assert!(doc.is_ancestor(base, a));
    assert!(doc.is_ancestor(base, b));
    assert!(doc.is_ancestor(b, b));
    assert!(!doc.is_ancestor(a, b));
    assert!(!doc.is_ancestor(b, a));

    // The two branches differ from each other: A grew, B lost the top half.
    let d = diff_revs(&doc, a, b).unwrap();
    assert!(
        d.iou < 0.8,
        "branches should differ strongly, iou = {}",
        d.iou
    );
    assert!(d.changed_blocks > 0);

    // Each branch shares its untouched blocks with the common base.
    let g0 = doc.grid_of(base).unwrap();
    let gb_grid = doc.grid_of(b).unwrap();
    let mut shared = 0usize;
    for (k, blk) in g0.blocks.iter() {
        if let Some(other) = gb_grid.blocks.get(k)
            && Arc::ptr_eq(blk, other)
        {
            shared += 1;
        }
    }
    assert!(
        shared > 0,
        "branch B must share untouched blocks with its base"
    );
    // The top of the sphere was cut away entirely in branch B.
    assert!(gb_grid.blocks.len() < g0.blocks.len());
}

#[test]
fn diff_identical_and_empty_are_trivial() {
    let mut doc = Document::new(0.25, 4.0);
    // Empty vs empty.
    let d = diff_grids(doc.grid(), doc.grid());
    assert_eq!(d.iou, 1.0);
    assert_eq!(d.volume_a_mm3, 0.0);
    assert_eq!(d.volume_b_mm3, 0.0);
    assert_eq!(d.volume_delta_mm3, 0.0);
    assert_eq!(d.surface_samples, 0);
    assert_eq!(d.changed_blocks, 0);
    assert!(d.changed_bounds_mm.is_none());

    let r1 = signed_sphere(&mut doc);
    let d = diff_revs(&doc, r1, r1).unwrap();
    assert_eq!(d.iou, 1.0);
    assert_eq!(d.volume_delta_mm3, 0.0);
    assert!(d.mean_surface_mm < 1e-6);
    assert!(d.p95_surface_mm < 1e-6);
    assert!(d.max_surface_mm < 1e-6);
    assert!(d.surface_samples > 1000);
    assert_eq!(d.changed_blocks, 0);
    assert!(d.changed_bounds_mm.is_none());

    // Empty vs sphere: IoU 0, volume delta equal to the sphere volume,
    // and the surface distance B -> A has no samples (A is empty).
    let d = diff_revs(&doc, 0, r1).unwrap();
    assert_eq!(d.iou, 0.0);
    assert!((d.volume_delta_mm3 - d.volume_b_mm3).abs() < 1e-3);
    assert_eq!(d.surface_samples, 0);
    assert!(d.changed_blocks > 0);
    let bb = d.changed_bounds_mm.unwrap();
    assert!(bb.min.x <= -10.0 && bb.max.x >= 10.0);
}

#[test]
fn diff_of_translation_matches_analytic_sphere() {
    // Sphere r=10 translated by +2 mm on X.
    let h = 0.25f32;
    let r = 10.0f32;
    let shift = 2.0f32;
    let mut a = Grid::new(h, 4.0);
    a.add_primitive(&Primitive::sphere(Vec3::ZERO, r));
    let mut b = a.clone();
    b.warp(
        &Selector::All,
        Vec3::ZERO,
        Vec3::new(shift, 0.0, 0.0),
        Vec3::ZERO,
        1.0,
        0.0,
    )
    .unwrap();

    let d = diff_grids(&a, &b);
    // Analytic IoU of two equal spheres at distance d.
    let lens = PI * (4.0 * r + shift) * (2.0 * r - shift).powi(2) / 12.0;
    let sphere = 4.0 / 3.0 * PI * r.powi(3);
    let iou_exact = lens / (2.0 * sphere - lens);
    assert!(
        (d.iou - iou_exact).abs() < 0.02,
        "iou {} vs analytic {iou_exact}",
        d.iou
    );
    let vol_exact = sphere;
    assert!(
        (d.volume_delta_mm3.abs()) < 0.01 * vol_exact,
        "translation must keep the volume: delta {}",
        d.volume_delta_mm3
    );

    // Analytic surface distances: sample points on sphere A and measure the
    // distance to sphere B (centre (shift, 0, 0), radius r).
    let n = 4000usize;
    let mut dists: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n {
        let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let rad = (1.0 - z * z).max(0.0).sqrt();
        let phi = i as f32 * 2.399_963_1;
        let p = Vec3::new(rad * phi.cos() * r, rad * phi.sin() * r, z * r);
        dists.push(((p - Vec3::new(shift, 0.0, 0.0)).length() - r).abs());
    }
    dists.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mean_exact = dists.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    let p95_exact = dists[((n - 1) as f32 * 0.95) as usize];
    let max_exact = dists[n - 1];
    assert!(
        (d.mean_surface_mm - mean_exact as f32).abs() < 0.03,
        "mean surface {} vs analytic {mean_exact}",
        d.mean_surface_mm
    );
    assert!(
        (d.p95_surface_mm - p95_exact).abs() < 0.08,
        "p95 surface {} vs analytic {p95_exact}",
        d.p95_surface_mm
    );
    assert!(
        (d.max_surface_mm - max_exact).abs() < 0.1,
        "max surface {} vs analytic {max_exact}",
        d.max_surface_mm
    );
    // The surface distances are NOT capped by the band (1 mm here).
    assert!(
        d.max_surface_mm > 1.5,
        "max {} must exceed the band",
        d.max_surface_mm
    );

    let bb = d.changed_bounds_mm.unwrap();
    assert!(bb.min.x <= -12.0 && bb.max.x >= 12.0, "bounds {bb:?}");
}

#[test]
fn surface_index_finds_closest_points() {
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    let mesh: Mesh = g.extract_mesh();
    let idx = SurfaceIndex::new(&mesh, 1.0);
    assert_eq!(idx.triangle_count(), mesh.triangles.len());

    // Outside: distance to the sphere surface is |p| - r.
    let (dist, q) = idx.closest(Vec3::new(0.0, 0.0, 15.0)).unwrap();
    assert!((dist - 5.0).abs() < 0.15, "outside distance {dist}");
    assert!(
        (q.length() - 10.0).abs() < 0.15,
        "closest point on the surface: {q:?}"
    );

    // Inside: the centre is r from the surface.
    let (dist, q) = idx.closest(Vec3::ZERO).unwrap();
    assert!((dist - 10.0).abs() < 0.15, "centre distance {dist}");
    assert!(q.length() > 9.8);

    // On the surface: distance ~ 0.
    let on = Vec3::new(10.0, 0.0, 0.0);
    let (dist, _) = idx.closest(on).unwrap();
    assert!(dist < 0.1, "on-surface distance {dist}");

    // An off-centre query far below.
    let p = Vec3::new(3.0, -4.0, -25.0);
    let exact = p.length() - 10.0;
    let (dist, _) = idx.closest(p).unwrap();
    assert!((dist - exact).abs() < 0.2, "far distance {dist} vs {exact}");

    // Empty mesh: no closest point.
    let idx = SurfaceIndex::new(&Mesh::default(), 1.0);
    assert!(idx.is_empty());
    assert!(idx.closest(Vec3::ZERO).is_none());
}

#[test]
fn add_primitive_prism_tool_and_validation() {
    use sculpt_ops::{Session, dispatch};
    use serde_json::{Value, json};

    let out = std::env::temp_dir().join(format!("ai_sculpt_prism_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    let mut s = Session::new(0.5, 4.0, &out);
    let call = |s: &mut Session, args: Value| -> Value {
        serde_json::to_value(dispatch(s, "add_primitive", args)).unwrap()
    };

    // A triangle prism spike: base 20, height 10 (area 100), half depth 3.
    let r = call(
        &mut s,
        json!({
            "kind": "prism", "center": [0, 0, 0],
            "vertices_mm": [[-10, -5], [10, -5], [0, 5]], "half_depth_mm": 3.0
        }),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["summary"].as_str().unwrap().contains("призма"), "{r}");
    let vol = r["data"]["delta"]["volume_mm3"].as_f64().unwrap();
    assert!((vol - 600.0).abs() < 25.0, "prism volume {vol}");

    // Bad arguments: too few vertices, non-convex outline, zero depth, missing vertices.
    let r = call(
        &mut s,
        json!({"kind": "prism", "center": [0, 0, 0], "vertices_mm": [[0, 0], [1, 0]], "half_depth_mm": 1.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({
            "kind": "prism", "center": [0, 0, 0],
            "vertices_mm": [[-5, -5], [5, -5], [5, 0], [0, 0], [0, 5], [-5, 5]], "half_depth_mm": 1.0
        }),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({"kind": "prism", "center": [0, 0, 0], "vertices_mm": [[-10, -5], [10, -5], [0, 5]], "half_depth_mm": 0.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({"kind": "prism", "center": [0, 0, 0], "half_depth_mm": 1.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn add_primitive_cone_tool_and_validation() {
    use sculpt_ops::{Session, dispatch};
    use serde_json::{Value, json};

    let out = std::env::temp_dir().join(format!("ai_sculpt_cone_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    let mut s = Session::new(0.5, 4.0, &out);
    let call = |s: &mut Session, args: Value| -> Value {
        serde_json::to_value(dispatch(s, "add_primitive", args)).unwrap()
    };

    // Cone r=5, height 12: volume = pi*25*12/3 = 314.16 mm3.
    let r = call(
        &mut s,
        json!({"kind": "cone", "base": [0, 0, 0], "apex": [0, 0, 12], "radius_mm": 5.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert!(r["summary"].as_str().unwrap().contains("конус"), "{r}");
    let vol = r["data"]["delta"]["volume_mm3"].as_f64().unwrap();
    assert!((vol - 314.16).abs() < 25.0, "cone volume {vol}");

    // Bad arguments.
    let r = call(
        &mut s,
        json!({"kind": "cone", "base": [0, 0, 0], "apex": [0, 0, 12]}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({"kind": "cone", "base": [0, 0, 0], "apex": [0, 0, 12], "radius_mm": 0.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({"kind": "cone", "apex": [0, 0, 12], "radius_mm": 5.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({"kind": "cone", "base": [0, 0, 0], "radius_mm": 5.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");
    let r = call(
        &mut s,
        json!({"kind": "cone", "base": [0, 0, 3], "apex": [0, 0, 3], "radius_mm": 5.0}),
    );
    assert_eq!(r["error"]["code"], "INVALID_ARGS", "{r}");

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn diff_supports_revisions_with_different_cell_sizes() {
    // A saved model of another resolution loaded as a revision (load_model)
    // must not panic the diff: report both volumes and IoU 0 instead.
    let mut doc = Document::new(0.5, 4.0);
    let r1 = signed_sphere(&mut doc);
    let mut g2 = Grid::new(1.0, 4.0);
    g2.add_primitive(&Primitive::sphere(Vec3::ZERO, 20.0));
    let r2 = doc.commit("load_model", "модель другого шага", g2);
    let d = doc.revision(r2).unwrap().op.delta.unwrap();
    assert!(
        d.volume_mm3 > 30_000.0 && d.volume_mm3 < 37_000.0,
        "sphere r=20 at h=1: {d:?}"
    );
    assert!(d.volume_delta_mm3 > 25_000.0, "{d:?}");
    assert_eq!(
        d.iou_prev, 0.0,
        "different cell sizes have no cell-wise IoU"
    );
    let df = diff_revs(&doc, r1, r2).unwrap();
    assert!(df.iou.is_finite(), "{df:?}");
    assert!(
        df.volume_a_mm3 > 3_000.0 && df.volume_b_mm3 > 30_000.0,
        "{df:?}"
    );
    assert!(
        df.mean_surface_mm.is_finite()
            && df.p95_surface_mm.is_finite()
            && df.max_surface_mm.is_finite(),
        "{df:?}"
    );
    // Rolling back to the other-resolution revision is fine too.
    let r3 = doc.rollback(r1).unwrap();
    let d3 = doc.revision(r3).unwrap().op.delta.unwrap();
    assert!(d3.volume_mm3 > 3_000.0 && d3.volume_mm3 < 5_000.0, "{d3:?}");
    // Same-size revisions still get a real IoU.
    let mut g4 = doc.grid().clone();
    g4.add_primitive(&Primitive::sphere(Vec3::new(30.0, 0.0, 0.0), 10.0));
    let r4 = doc.commit("add_primitive", "вторая сфера", g4);
    let d4 = doc.revision(r4).unwrap().op.delta.unwrap();
    assert!(d4.iou_prev > 0.3 && d4.iou_prev < 0.9, "{d4:?}");
}
