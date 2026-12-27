//! M1 tests: CSG, redistance, edits, regions and locks.

use std::f32::consts::PI;

use glam::{IVec3, Vec3};
use sculpt_sdf::{Combine, DeformKind, Grid, Primitive, SdfError, Selector, StrokeKind};

fn rel_err(got: f32, exact: f32) -> f32 {
    (got - exact).abs() / exact.abs()
}

fn sphere_grid(h: f32, r: f32) -> Grid {
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, r));
    g
}

/// Worst `||grad phi| - 1|` over lattice points well inside the band.
fn worst_gradient(grid: &Grid) -> f32 {
    let bm = grid.band_mm();
    let lim = 0.75 * bm;
    let mut worst = 0.0f32;
    for (&key, _) in grid.blocks.iter() {
        let o = key.origin_cell();
        for lz in 0..16 {
            for ly in 0..16 {
                for lx in 0..16 {
                    let c = o + IVec3::new(lx, ly, lz);
                    let phi = grid.sample_cell(c);
                    if phi.abs() <= lim {
                        let g = grid.gradient(c.as_vec3() * grid.h).length();
                        worst = worst.max((g - 1.0).abs());
                    }
                }
            }
        }
    }
    worst
}

/// `q`-quantile (0..=1) of `||grad phi| - 1|` over lattice points well inside the band.
fn gradient_quantile(grid: &Grid, q: f32) -> f32 {
    let bm = grid.band_mm();
    let lim = 0.75 * bm;
    let mut errs = Vec::new();
    for (&key, _) in grid.blocks.iter() {
        let o = key.origin_cell();
        for lz in 0..16 {
            for ly in 0..16 {
                for lx in 0..16 {
                    let c = o + IVec3::new(lx, ly, lz);
                    let phi = grid.sample_cell(c);
                    if phi.abs() <= lim {
                        let g = grid.gradient(c.as_vec3() * grid.h).length();
                        errs.push((g - 1.0).abs());
                    }
                }
            }
        }
    }
    assert!(!errs.is_empty(), "no band points to check gradient");
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    errs[((errs.len() - 1) as f32 * q.clamp(0.0, 1.0)) as usize]
}

#[test]
fn csg_subtract_box_cuts_sphere_in_half() {
    let h = 0.25f32;
    let r = 10.0f32;
    let mut g = sphere_grid(h, r);
    // Remove everything above z = 0.
    let cutter = Primitive::boxy(Vec3::new(0.0, 0.0, 20.0), Vec3::new(40.0, 40.0, 20.0));
    g.combine_primitive(&cutter, Combine::Subtract, 0.0, 0);
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "subtract result is not watertight");
    let exact = 2.0 / 3.0 * PI * r * r * r;
    assert!(
        rel_err(mesh.volume(), exact) < 0.01,
        "hemisphere volume {} vs {exact} (rel {})",
        mesh.volume(),
        rel_err(mesh.volume(), exact)
    );
    // Above the cut must be empty, below must be solid.
    assert!(
        g.sample(Vec3::new(0.0, 0.0, -3.0)) < -0.9,
        "below the cut must be inside"
    );
    assert!(
        g.sample(Vec3::new(0.0, 0.0, 3.0)) > 0.9,
        "above the cut must be outside"
    );
    assert!(g.sample_cell(IVec3::new(0, 0, 8)) > 0.0);
    // Near the circular rim the distance field has a sharp crease, so the
    // central-difference gradient is only checked in quantile terms here.
    assert!(
        gradient_quantile(&g, 0.5) < 0.02,
        "median gradient error {}",
        gradient_quantile(&g, 0.5)
    );
    assert!(
        gradient_quantile(&g, 0.95) < 0.05,
        "p95 gradient error {}",
        gradient_quantile(&g, 0.95)
    );
}

#[test]
fn csg_intersect_keeps_spherical_cap() {
    let h = 0.25f32;
    let r = 10.0f32;
    let mut g = sphere_grid(h, r);
    // Keep only z <= 6: box spans z from -194 to 6.
    let keep = Primitive::boxy(Vec3::new(0.0, 0.0, -94.0), Vec3::new(100.0, 100.0, 100.0));
    g.combine_primitive(&keep, Combine::Intersect, 0.0, 0);
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "intersect result is not watertight");
    // Spherical cap below z = 6 has height 16.
    let cap_h = 16.0f32;
    let exact = PI * cap_h * cap_h * (r - cap_h / 3.0);
    assert!(
        rel_err(mesh.volume(), exact) < 0.02,
        "cap volume {} vs {exact} (rel {})",
        mesh.volume(),
        rel_err(mesh.volume(), exact)
    );
    assert!(g.sample(Vec3::new(0.0, 0.0, 5.0)) < 0.0);
    assert!(g.sample(Vec3::new(0.0, 0.0, 7.0)) > 0.0);
    // Nothing may remain above the cap.
    assert!(g.stats().band_blocks > 0);
    let mb = mesh.bounds().unwrap();
    assert!(
        mb.max.z <= 6.0 + 0.5,
        "geometry above cap: max z = {}",
        mb.max.z
    );
    assert!(g.sample(Vec3::new(0.0, 0.0, 7.0)) > 0.9);
}

#[test]
fn csg_smooth_union_adds_material() {
    let h = 0.25f32;
    let build = |combine: Combine, blend: f32| {
        let mut g = Grid::new(h, 4.0);
        g.combine_primitive(
            &Primitive::sphere(Vec3::new(-5.0, 0.0, 0.0), 6.0),
            Combine::Union,
            0.0,
            0,
        );
        g.combine_primitive(
            &Primitive::sphere(Vec3::new(5.0, 0.0, 0.0), 6.0),
            combine,
            blend,
            0,
        );
        g
    };
    let gu = build(Combine::Union, 0.0);
    let gs = build(Combine::SmoothUnion, 1.0);
    let mu = gu.extract_mesh();
    let ms = gs.extract_mesh();
    assert!(mu.is_watertight());
    assert!(ms.is_watertight(), "smooth union mesh is not watertight");
    assert!(
        ms.volume() > mu.volume() + 0.5,
        "smooth union should add material: smooth {} vs union {}",
        ms.volume(),
        mu.volume()
    );
    // Union of two overlapping r=6 spheres 10 apart is smaller than two full spheres.
    let two = 2.0 * 4.0 / 3.0 * PI * 216.0;
    assert!(mu.volume() < two);
    assert!(
        gradient_quantile(&gs, 0.5) < 0.03,
        "smooth union median gradient error {}",
        gradient_quantile(&gs, 0.5)
    );
    assert!(
        gradient_quantile(&gs, 0.95) < 0.05,
        "smooth union p95 gradient error {}",
        gradient_quantile(&gs, 0.95)
    );
}

#[test]
fn capsule_volume_accuracy() {
    // Acceptance M1: capsule volume within 0.3% of the analytic value.
    let h = 0.25f32;
    let r = 5.0f32;
    let len = 20.0f32;
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::capsule(
        Vec3::new(0.0, 0.0, -len * 0.5),
        Vec3::new(0.0, 0.0, len * 0.5),
        r,
    ));
    let m = g.extract_mesh();
    assert!(m.is_watertight());
    let exact_v = PI * r * r * len + 4.0 / 3.0 * PI * r * r * r;
    let exact_a = 2.0 * PI * r * len + 4.0 * PI * r * r;
    assert!(
        rel_err(m.volume(), exact_v) < 0.003,
        "capsule volume {} vs {exact_v} (rel {})",
        m.volume(),
        rel_err(m.volume(), exact_v)
    );
    assert!(
        rel_err(m.surface_area(), exact_a) < 0.003,
        "capsule area {} vs {exact_a} (rel {})",
        m.surface_area(),
        rel_err(m.surface_area(), exact_a)
    );
}

#[test]
fn redistance_is_deterministic_and_fixes_gradient() {
    let h = 0.25f32;
    let r = 10.0f32;
    let make_corrupted = || {
        let mut g = sphere_grid(h, r);
        // Corrupt band values: scale stored distances by 1.4 (breaks |grad|=1).
        let keys: Vec<_> = g.blocks.keys().copied().collect();
        for k in keys {
            let b = g.blocks.get(&k).unwrap().clone();
            let mut phi = b.phi.clone();
            for v in phi.iter_mut() {
                *v = (*v as f32 * 1.4).round().clamp(-32767.0, 32767.0) as i16;
            }
            g.set_band(
                k,
                sculpt_sdf::BandBlock {
                    phi,
                    labels: b.labels.clone(),
                },
            );
        }
        g
    };
    let g0 = make_corrupted();
    assert!(
        worst_gradient(&g0) > 0.2,
        "corruption should break the gradient"
    );
    let mut g1 = make_corrupted();
    let mut g2 = make_corrupted();
    let c1 = g1.redistance_blocks(&g1.blocks.keys().copied().collect::<Vec<_>>());
    let c2 = g2.redistance_blocks(&g2.blocks.keys().copied().collect::<Vec<_>>());
    assert_eq!(c1, c2);
    assert!(c1 > 0);
    let w1 = worst_gradient(&g1);
    let w2 = worst_gradient(&g2);
    assert_eq!(w1, w2, "redistance is not deterministic");
    assert!(w1 < 0.08, "gradient after redistance: {w1}");
    // The zero set is preserved: a sphere built from analytic values still has
    // radius close to 10 (no drift beyond 0.5 cell after redistancing).
    let probe = g1.sample_cell(IVec3::new(40, 0, 0)); // x = 10.0
    assert!(
        probe.abs() < 0.6 * h,
        "zero crossing drifted: phi at r=10 is {probe}"
    );
    let m = g1.extract_mesh();
    assert!(m.is_watertight());
    assert!(rel_err(m.volume(), 4.0 / 3.0 * PI * r * r * r) < 0.005);
}

#[test]
fn inflate_and_deflate_sphere() {
    let h = 0.25f32;
    let r = 10.0f32;
    let mut g = sphere_grid(h, r);
    let st = g.inflate(&Selector::All, 0.5, 0.0).unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight());
    let r1 = 10.5f32;
    assert!(
        rel_err(m.volume(), 4.0 / 3.0 * PI * r1 * r1 * r1) < 0.005,
        "inflated volume {} vs sphere r=10.5",
        m.volume()
    );
    assert!(
        worst_gradient(&g) < 0.08,
        "gradient after inflate: {}",
        worst_gradient(&g)
    );

    let st2 = g.inflate(&Selector::All, -0.25, 0.0).unwrap();
    assert!(st2.cells_changed > 0);
    let m2 = g.extract_mesh();
    assert!(m2.is_watertight());
    let r2 = 10.25f32;
    assert!(
        rel_err(m2.volume(), 4.0 / 3.0 * PI * r2 * r2 * r2) < 0.005,
        "deflated volume {} vs sphere r=10.25",
        m2.volume()
    );
}

#[test]
fn inflate_local_selector_only_affects_selected_area() {
    let h = 0.25f32;
    let r = 10.0f32;
    let mut g = sphere_grid(h, r);
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
    };
    let st = g.inflate(&sel, 0.6, 1.5).unwrap();
    assert!(st.cells_changed > 0);
    // Near +X the surface moved out; near -X it did not.
    assert!(
        g.sample(Vec3::new(10.3, 0.0, 0.0)) < 0.0,
        "+X should bulge out"
    );
    assert!(
        g.sample(Vec3::new(-10.3, 0.0, 0.0)) > 0.0,
        "-X must stay put"
    );
    let m = g.extract_mesh();
    assert!(m.is_watertight());
    let full = 4.0 / 3.0 * PI * 10.6f32.powi(3);
    assert!(m.volume() > 4.0 / 3.0 * PI * r.powi(3) + 10.0);
    assert!(
        m.volume() < full,
        "local inflate should add less than a full shell"
    );
    assert!(
        worst_gradient(&g) < 0.1,
        "gradient after local inflate: {}",
        worst_gradient(&g)
    );
}

#[test]
fn smooth_keeps_watertight_and_gradient() {
    let h = 0.25f32;
    let mut g = sphere_grid(h, 10.0);
    // Add a small bump to have something to smooth.
    g.combine_primitive(
        &Primitive::sphere(Vec3::new(0.0, 0.0, 10.0), 1.5),
        Combine::Union,
        0.0,
        0,
    );
    let before = g.extract_mesh().volume();
    let st = g.smooth(&Selector::All, 0.0, 0.5, 4).unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "smoothed mesh is not watertight");
    assert!(
        m.volume() < before,
        "smoothing should remove some bump volume"
    );
    // The bump leaves a smooth but tight crease/medial-axis neighbourhood;
    // check the gradient over the bulk of the band.
    assert!(
        gradient_quantile(&g, 0.95) < 0.05,
        "p95 gradient after smooth: {}",
        gradient_quantile(&g, 0.95)
    );
    assert!(
        gradient_quantile(&g, 0.99) < 0.08,
        "p99 gradient after smooth: {}",
        gradient_quantile(&g, 0.99)
    );
}

#[test]
fn stroke_kinds_smoke() {
    let h = 0.25f32;
    let path = [Vec3::new(-3.0, 0.0, 9.7), Vec3::new(3.0, 0.0, 9.7)];

    // Inflate ridge adds volume.
    let mut g = sphere_grid(h, 10.0);
    let v0 = g.extract_mesh().volume();
    let st = g.stroke(StrokeKind::Inflate, &path, 3.0, 0.8).unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight());
    let v1 = m.volume();
    assert!(
        v1 > v0 + 5.0,
        "inflate stroke should add material: {v0} -> {v1}"
    );
    assert!(
        g.sample(Vec3::new(0.0, 0.0, 10.2)) < 0.0,
        "ridge should be raised"
    );
    assert!(
        worst_gradient(&g) < 0.1,
        "gradient after stroke inflate: {}",
        worst_gradient(&g)
    );

    // Crease digs in.
    let st = g.stroke(StrokeKind::Crease, &path, 2.0, 0.6).unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight());
    assert!(m.volume() < v1, "crease stroke should remove material");

    // Pinch and flatten run, stay watertight, deterministic.
    for kind in [StrokeKind::Pinch, StrokeKind::Flatten] {
        let mut g = sphere_grid(h, 10.0);
        let st = g.stroke(kind, &path, 3.0, 0.5).unwrap();
        assert!(st.cells_changed > 0, "{kind:?} changed nothing");
        let m1 = g.extract_mesh();
        assert!(m1.is_watertight(), "{kind:?} broke watertightness");
        assert!(
            worst_gradient(&g) < 0.12,
            "{kind:?} gradient: {}",
            worst_gradient(&g)
        );
        // Determinism.
        let mut g2 = sphere_grid(h, 10.0);
        g2.stroke(kind, &path, 3.0, 0.5).unwrap();
        let m2 = g2.extract_mesh();
        assert_eq!(m1.positions, m2.positions);
        assert_eq!(m1.triangles, m2.triangles);
    }
}

#[test]
fn grab_pulls_surface_and_warp_moves_it() {
    let h = 0.25f32;
    let mut g = sphere_grid(h, 10.0);
    let v0 = g.extract_mesh().volume();
    let st = g
        .grab(
            &Selector::All,
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, 12.0),
            5.0,
        )
        .unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "grab mesh is not watertight");
    assert!(m.volume() > v0, "grab outwards should add volume");
    assert!(
        g.sample(Vec3::new(0.0, 0.0, 11.2)) < 0.0,
        "top should be pulled up"
    );
    assert!(
        g.sample(Vec3::new(0.0, 0.0, -10.3)) > 0.0,
        "bottom stays put"
    );
    let bb = m.bounds().unwrap();
    assert!(bb.max.z > 11.0, "bounds should extend up: {}", bb.max.z);
    assert!(
        worst_gradient(&g) < 0.12,
        "gradient after grab: {}",
        worst_gradient(&g)
    );

    // Warp: translate a sphere by +2 mm on X, volume unchanged, location shifted.
    let mut g = sphere_grid(h, 10.0);
    let v0 = g.extract_mesh().volume();
    let st = g
        .warp(
            &Selector::All,
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::ZERO,
            1.0,
            0.0,
        )
        .unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "warp mesh is not watertight");
    assert!(
        rel_err(m.volume(), v0) < 0.01,
        "translate warp changed volume: {} vs {v0}",
        m.volume()
    );
    assert!(
        g.sample(Vec3::new(11.5, 0.0, 0.0)) < 0.0,
        "+X side moved out"
    );
    assert!(
        g.sample(Vec3::new(-11.5, 0.0, 0.0)) > 0.0,
        "-X side moved in"
    );
    assert!(
        worst_gradient(&g) < 0.12,
        "gradient after warp: {}",
        worst_gradient(&g)
    );

    // Warp rotation by 90 degrees around Z. A sphere is rotationally symmetric,
    // so the rotation must be a no-op (the changed-cell tolerance filters float
    // noise), while a uniform scale still changes it.
    let mut g = sphere_grid(h, 10.0);
    let st = g
        .warp(
            &Selector::All,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 90.0),
            1.0,
            0.0,
        )
        .unwrap();
    assert_eq!(
        st.cells_changed, 0,
        "rotating a sphere by 90 degrees is a no-op"
    );
    assert!(g.extract_mesh().is_watertight());
    let st = g
        .warp(&Selector::All, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.8, 0.0)
        .unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight());
    assert!(
        rel_err(m.volume(), 4.0 / 3.0 * PI * 8.0f32.powi(3)) < 0.01,
        "scaled volume {}",
        m.volume()
    );

    // Rotation moves an asymmetric shape: a capsule along X ends up along Y.
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::capsule(
        Vec3::new(-8.0, 0.0, 0.0),
        Vec3::new(8.0, 0.0, 0.0),
        2.5,
    ));
    let v0 = g.extract_mesh().volume();
    let st = g
        .warp(
            &Selector::All,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 90.0),
            1.0,
            0.0,
        )
        .unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "rotated capsule mesh is not watertight");
    assert!(
        rel_err(m.volume(), v0) < 0.01,
        "rotation changed volume: {} vs {v0}",
        m.volume()
    );
    let bb = m.bounds().unwrap();
    assert!(
        bb.max.y > 9.5 && bb.max.x < 3.5,
        "capsule should lie along Y now: {:?} .. {:?}",
        bb.min,
        bb.max
    );
    assert!(
        g.sample(Vec3::new(0.0, 10.0, 0.0)) < 0.0,
        "+Y end should be solid"
    );
    assert!(
        g.sample(Vec3::new(10.0, 0.0, 0.0)) > 0.0,
        "+X end should be empty"
    );
    assert!(
        worst_gradient(&g) < 0.12,
        "gradient after rotation: {}",
        worst_gradient(&g)
    );
}

#[test]
fn deform_twist_taper_bend_smoke() {
    let h = 0.25f32;
    // Twisted box keeps volume roughly and stays watertight.
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::boxy(Vec3::ZERO, Vec3::new(6.0, 6.0, 12.0)));
    let v0 = g.extract_mesh().volume();
    let st = g
        .deform(DeformKind::Twist, &Selector::All, Vec3::Z, 0.02, 0.0)
        .unwrap();
    assert!(st.cells_changed > 0);
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "twist broke watertightness");
    assert!(
        rel_err(m.volume(), v0) < 0.05,
        "twist changed volume too much: {} vs {v0}",
        m.volume()
    );
    // A twisted box keeps sharp edges, so gradient checks are quantile-based.
    assert!(
        gradient_quantile(&g, 0.5) < 0.03,
        "twist median gradient error {}",
        gradient_quantile(&g, 0.5)
    );
    // The creases along the 12 twisted box edges are a noticeable share of the
    // band, so the top 5% tail keeps some genuine medial-axis error.
    assert!(
        gradient_quantile(&g, 0.95) < 0.10,
        "twist p95 gradient error {}",
        gradient_quantile(&g, 0.95)
    );

    // Taper along Z: amount > 0 scales perpendicular axes up with height.
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::boxy(
        Vec3::new(0.0, 0.0, 10.0),
        Vec3::new(5.0, 5.0, 10.0),
    ));
    let v0 = g.extract_mesh().volume();
    g.deform(DeformKind::Taper, &Selector::All, Vec3::Z, 0.03, 0.0)
        .unwrap();
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "taper broke watertightness");
    assert!(
        m.volume() > v0 * 1.2,
        "taper should widen the top: {} vs {v0}",
        m.volume()
    );
    assert!(
        g.sample(Vec3::new(6.5, 0.0, 19.0)) < 0.0,
        "tapered top should be wider"
    );

    // Bend smoke.
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::boxy(
        Vec3::new(0.0, 0.0, 10.0),
        Vec3::new(3.0, 3.0, 10.0),
    ));
    g.deform(DeformKind::Bend, &Selector::All, Vec3::Z, 0.02, 0.0)
        .unwrap();
    let m = g.extract_mesh();
    assert!(m.is_watertight(), "bend broke watertightness");
    assert!(m.volume() > 0.0);
}

#[test]
fn symmetrize_mirrors_geometry() {
    let h = 0.25f32;
    // Asymmetric scene: a big sphere on +X and a small one on -X, disjoint.
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(6.0, 0.0, 0.0), 4.0));
    g.add_primitive(&Primitive::sphere(Vec3::new(-14.0, 0.0, 0.0), 2.0));
    let va = 4.0 / 3.0 * PI * 64.0;
    let vb = 4.0 / 3.0 * PI * 8.0;

    // keep = +1: positive half (the big sphere) is mirrored to -X.
    let mut gp = g.clone();
    gp.symmetrize(0, 1).unwrap();
    let mp = gp.extract_mesh();
    assert!(mp.is_watertight(), "keep=+1 mesh is not watertight");
    assert!(
        rel_err(mp.volume(), 2.0 * va) < 0.01,
        "keep=+1 volume {} vs {}",
        mp.volume(),
        2.0 * va
    );
    assert!(gp.sample(Vec3::new(9.5, 0.0, 0.0)) < 0.0);
    assert!(
        gp.sample(Vec3::new(-9.5, 0.0, 0.0)) < 0.0,
        "mirror of the big sphere is missing"
    );
    assert!(
        gp.sample(Vec3::new(-14.0, 0.0, 0.0)) > 0.0,
        "negative half must be overwritten"
    );

    // keep = -1: negative half (the small sphere) is mirrored to +X.
    let mut gn = g.clone();
    gn.symmetrize(0, -1).unwrap();
    let mn = gn.extract_mesh();
    assert!(mn.is_watertight(), "keep=-1 mesh is not watertight");
    assert!(
        rel_err(mn.volume(), 2.0 * vb) < 0.02,
        "keep=-1 volume {} vs {}",
        mn.volume(),
        2.0 * vb
    );
    assert!(
        gn.sample(Vec3::new(14.0, 0.0, 0.0)) < 0.0,
        "mirror of the small sphere is missing"
    );
    assert!(
        gn.sample(Vec3::new(6.0, 0.0, 0.0)) > 0.0,
        "positive half must be overwritten"
    );

    // keep = 0: union of both halves and their mirrors.
    let mut gu = g.clone();
    gu.symmetrize(0, 0).unwrap();
    let mu = gu.extract_mesh();
    assert!(mu.is_watertight(), "keep=0 mesh is not watertight");
    assert!(
        rel_err(mu.volume(), 2.0 * (va + vb)) < 0.01,
        "keep=0 volume {} vs {}",
        mu.volume(),
        2.0 * (va + vb)
    );
    for x in [6.0f32, -6.0, 14.0, -14.0] {
        assert!(
            gu.sample(Vec3::new(x, 0.0, 0.0)) < 0.0,
            "union should contain x={x}"
        );
    }

    // Every variant yields a symmetric field: phi(p) == phi(mirror p).
    for (name, grid) in [("+1", &gp), ("-1", &gn), ("0", &gu)] {
        for p in [
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(3.0, 2.0, 1.0),
            Vec3::new(7.5, 1.5, -0.5),
            Vec3::new(15.0, -1.0, 0.5),
        ] {
            let q = Vec3::new(-p.x, p.y, p.z);
            assert!(
                (grid.sample(p) - grid.sample(q)).abs() < 0.02,
                "keep={name}: asymmetric field at {p:?}/{q:?}: {} vs {}",
                grid.sample(p),
                grid.sample(q)
            );
        }
    }
}

#[test]
fn regions_locks_and_locked_skipped() {
    let h = 0.25f32;
    let mut g = sphere_grid(h, 10.0);
    let nose_sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 3.0,
    };
    let labelled = g.assign_region(&nose_sel, "nose", None).unwrap();
    assert!(labelled > 100, "expected labelled cells, got {labelled}");
    let nose = g.region_by_name("nose").unwrap().id;
    assert!(nose != 0);

    // Hard edit of a locked region -> LOCKED.
    g.lock_region("nose", true).unwrap();
    let sel = Selector::Region { id: nose };
    let e = g.inflate(&sel, 0.4, 0.0).unwrap_err();
    match e {
        SdfError::Locked { op, region } => {
            assert_eq!(op, "inflate");
            assert_eq!(region, "nose");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    // Field is untouched after a rejected edit.
    let m = g.extract_mesh();
    assert!(rel_err(m.volume(), 4.0 / 3.0 * PI * 1000.0) < 0.005);

    // Stroke over the locked area -> LOCKED.
    let path = [Vec3::new(10.0, -1.0, 0.0), Vec3::new(10.0, 1.0, 0.0)];
    let e = g.stroke(StrokeKind::Inflate, &path, 2.0, 0.5).unwrap_err();
    assert!(matches!(e, SdfError::Locked { op: "stroke", .. }));

    // Symmetrize that would touch the locked region -> LOCKED (mirror of nose).
    let e = g.symmetrize(0, 1).unwrap_err();
    assert!(matches!(
        e,
        SdfError::Locked {
            op: "symmetrize",
            ..
        }
    ));

    // Soft edit: smooth on the locked region skips locked cells.
    let snapshot: Vec<(IVec3, f32, u16)> = {
        let mut v = Vec::new();
        for (&key, block) in g.blocks.iter() {
            let o = key.origin_cell();
            for lz in 0..16 {
                for ly in 0..16 {
                    for lx in 0..16 {
                        let c = o + IVec3::new(lx, ly, lz);
                        if g.label_at(c) == nose {
                            v.push((
                                c,
                                block.phi[(lx + ly * 16 + lz * 256) as usize] as f32,
                                nose,
                            ));
                        }
                    }
                }
            }
        }
        v
    };
    assert!(!snapshot.is_empty());
    // Make the smooth actually change something near the nose: inflate first outside the lock is blocked
    // (nose locked), so smooth the whole body while nose is protected.
    let st = g.smooth(&Selector::All, 0.0, 0.5, 3).unwrap();
    assert!(
        st.locked_skipped > 0,
        "locked cells should be skipped and counted"
    );
    for (c, code, _) in &snapshot {
        let now = g.sample_cell(*c);
        let was = *code / 32767.0 * g.band_cells * g.h;
        assert!(
            (now - was).abs() < 1e-4,
            "locked cell {c:?} changed: {was} -> {now}"
        );
    }

    // Soft warp on the whole body also reports locked_skipped.
    let st = g
        .warp(
            &Selector::All,
            Vec3::ZERO,
            Vec3::new(0.3, 0.0, 0.0),
            Vec3::ZERO,
            1.0,
            0.0,
        )
        .unwrap();
    assert!(st.locked_skipped > 0);

    // Unlocked edits elsewhere still work.
    let other = Selector::Sphere {
        center: Vec3::new(-10.0, 0.0, 0.0),
        radius: 1.5,
    };
    let st = g.inflate(&other, 0.3, 0.0).unwrap();
    assert!(st.cells_changed > 0);

    // Unlock and edit the nose region.
    g.lock_region("nose", false).unwrap();
    let st = g.inflate(&sel, 0.4, 0.0).unwrap();
    assert!(st.cells_changed > 0);
    assert!(g.extract_mesh().is_watertight());

    // Sub-region of a locked parent is locked too.
    let chin_cells = g
        .assign_region(
            &Selector::Sphere {
                center: Vec3::new(8.0, -3.0, 0.0),
                radius: 2.0,
            },
            "chin",
            Some(nose),
        )
        .unwrap();
    assert!(chin_cells > 0);
    let chin = g.region_by_name("chin").unwrap().id;
    g.lock_region("nose", true).unwrap();
    let e = g
        .inflate(&Selector::Region { id: chin }, 0.2, 0.0)
        .unwrap_err();
    assert!(matches!(e, SdfError::Locked { .. }));
    // Unknown region name.
    assert!(matches!(
        g.lock_region("nope", true),
        Err(SdfError::RegionNotFound(_))
    ));
}

#[test]
fn arc_pointer_sharing_between_clones() {
    let h = 0.25f32;
    let mut g = sphere_grid(h, 10.0);
    let g0 = g.clone();
    // Inflate touches only part of the sphere.
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
    };
    g.inflate(&sel, 0.4, 1.0).unwrap();
    let mut shared = 0usize;
    let mut fresh = 0usize;
    for (key, block) in g.blocks.iter() {
        match g0.blocks.get(key) {
            Some(old) if std::sync::Arc::ptr_eq(old, block) => shared += 1,
            _ => fresh += 1,
        }
    }
    assert!(
        shared > 0,
        "untouched blocks must be shared with the previous grid"
    );
    assert!(fresh > 0, "touched blocks must be new");
    assert!(
        shared > fresh,
        "most blocks must stay shared: shared={shared} fresh={fresh}"
    );
}

/// `q`-quantile of `||grad phi| - 1|` in the band, sampling every second cell
/// (fast enough to run after every step of an edit sequence).
fn gradient_quantile_coarse(grid: &Grid, q: f32) -> f32 {
    let bm = grid.band_mm();
    let lim = 0.75 * bm;
    let mut errs = Vec::new();
    for (&key, _) in grid.blocks.iter() {
        let o = key.origin_cell();
        for lz in (0..16).step_by(2) {
            for ly in (0..16).step_by(2) {
                for lx in (0..16).step_by(2) {
                    let c = o + IVec3::new(lx, ly, lz);
                    let phi = grid.sample_cell(c);
                    if phi.abs() <= lim {
                        let g = grid.gradient(c.as_vec3() * grid.h).length();
                        errs.push((g - 1.0).abs());
                    }
                }
            }
        }
    }
    assert!(!errs.is_empty(), "no band points to check gradient");
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    errs[((errs.len() - 1) as f32 * q.clamp(0.0, 1.0)) as usize]
}

/// A fixed pseudo-random sequence of different edits on one grid: after every
/// step the mesh must stay watertight and redistance must keep |∇φ| bounded.
#[test]
fn edit_sequence_keeps_gradient_and_watertight() {
    let h = 0.25f32;
    // LCG in [0, 1): deterministic "random" parameters, no external crates.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as u32) as f32 / (u32::MAX >> 1) as f32
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next().clamp(0.0, 1.0)
        }
    }
    let on_sphere = |rng: &mut Rng, r: f32| -> Vec3 {
        let z = rng.range(-1.0, 1.0);
        let a = rng.range(0.0, 2.0 * PI);
        let s = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(s * a.cos(), s * a.sin(), z) * r
    };

    let mut rng = Rng(0x5EED_1234_ABCD_0001);
    let mut g = sphere_grid(h, 10.0);
    let v0 = g.extract_mesh().volume();

    for step in 0..6 {
        let p = on_sphere(&mut rng, 10.0);
        match step % 3 {
            0 => {
                // Local inflate (even steps) or deflate (odd ones).
                let amount = rng.range(0.2, 0.5) * if step % 2 == 0 { 1.0 } else { -1.0 };
                let radius = rng.range(1.5, 2.5);
                let sel = Selector::Sphere { center: p, radius };
                g.inflate(&sel, amount, radius * 0.6).unwrap();
            }
            1 => {
                // Grab from the surface point outwards.
                let to = p + p.normalize() * rng.range(0.5, 1.2);
                g.grab(&Selector::All, p, to, rng.range(2.0, 3.0)).unwrap();
            }
            _ => {
                // Crease stroke across the surface, then a slight twist.
                let t = p.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
                let dir = p.normalize();
                let a = (p - t * 1.5 + dir * 0.25).normalize() * 10.15;
                let b = (p + t * 1.5 + dir * 0.25).normalize() * 10.15;
                g.stroke(StrokeKind::Crease, &[a, p, b], 1.8, 0.35).unwrap();
                g.deform(
                    DeformKind::Twist,
                    &Selector::All,
                    dir,
                    rng.range(-0.006, 0.006),
                    0.0,
                )
                .unwrap();
            }
        }
        let m = g.extract_mesh();
        assert!(m.is_watertight(), "mesh not watertight after step {step}");
        let p95 = gradient_quantile_coarse(&g, 0.95);
        assert!(p95 < 0.15, "p95 gradient error after step {step}: {p95}");
        let p50 = gradient_quantile_coarse(&g, 0.5);
        assert!(p50 < 0.03, "median gradient error after step {step}: {p50}");
    }

    let v1 = g.extract_mesh().volume();
    assert!(
        v1 > 0.5 * v0 && v1 < 1.8 * v0,
        "volume drifted: {v0} -> {v1}"
    );
}

#[test]
fn subtract_with_region_labels_the_cavity_wall() {
    let h = 0.5f32;
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 20.0));
    let mouth = g.ensure_region("mouth", None);
    assert_ne!(mouth, 0);
    // Carve a spherical cavity r=8 centred at z=16: it opens at the top and
    // its deepest point is z=8. Cells on the cut surface become region "mouth".
    let cutter = Primitive::sphere(Vec3::new(0.0, 0.0, 16.0), 8.0);
    g.combine_primitive(&cutter, Combine::Subtract, 0.0, mouth);
    assert!(g.sample(Vec3::new(0.0, 0.0, 16.0)) > 0.0);
    // Lattice point (0,0,7.5): inside the solid, 0.5 mm below the cavity bottom.
    let wall = IVec3::new(0, 0, 15);
    let phi = g.sample_cell(wall);
    assert!(phi < 0.0 && phi > -1.5, "cavity wall cell phi {phi}");
    assert_eq!(
        g.label_at(wall),
        mouth,
        "cavity wall cell must carry the region label"
    );
    // An outer surface cell far from the cavity keeps the default region 0.
    let outer = IVec3::new(0, 0, -39);
    assert!(g.sample_cell(outer) < 0.0);
    assert_eq!(g.label_at(outer), 0, "untouched outer surface stays body");
    // Subtracting without a region name leaves existing labels alone.
    let plain = Primitive::sphere(Vec3::new(18.0, 0.0, 0.0), 5.0);
    g.combine_primitive(&plain, Combine::Subtract, 0.0, 0);
    assert_eq!(g.label_at(wall), mouth);

    // Union with a region name labels the added primitive, not its neighbours:
    // a bump r=5 at z=30 (separate from the body r=20).
    let ear = g.ensure_region("ear", None);
    let bump = Primitive::sphere(Vec3::new(0.0, 0.0, 30.0), 5.0);
    g.combine_primitive(&bump, Combine::Union, 0.0, ear);
    assert!(g.sample_cell(IVec3::new(0, 0, 51)) < 0.0);
    assert_eq!(g.label_at(IVec3::new(0, 0, 51)), ear, "bump surface is ear");
    assert_eq!(g.label_at(IVec3::new(0, 0, 60)), ear, "bump centre is ear");
    // A body surface cell next to the bump keeps its old label.
    assert_eq!(g.label_at(outer), 0);
    // A union without a region leaves the bump unlabelled.
    let other = Primitive::sphere(Vec3::new(0.0, 0.0, -30.0), 5.0);
    g.combine_primitive(&other, Combine::Union, 0.0, 0);
    assert_eq!(g.label_at(IVec3::new(0, 0, -51)), 0);
}

#[test]
fn csg_smooth_subtract_rounds_the_cut_rim() {
    let h = 0.25f32;
    let make = |blend: f32| -> Grid {
        let mut g = Grid::new(h, 4.0);
        g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
        // A spherical bite r=4 centred at z=9: its bottom is at z=5, so it
        // cuts a dent into the top of the r=10 sphere with a sharp rim.
        let cutter = Primitive::sphere(Vec3::new(0.0, 0.0, 9.0), 4.0);
        let mouth = g.ensure_region("mouth", None);
        g.combine_primitive(&cutter, Combine::Subtract, blend, mouth);
        g
    };
    let sharp = make(0.0);
    let smooth = make(2.0);
    let (ms, mm) = (sharp.extract_mesh(), smooth.extract_mesh());
    assert!(ms.is_watertight() && mm.is_watertight());
    let (vs, vm) = (ms.volume(), mm.volume());
    let full = 4.0 / 3.0 * PI * 1000.0;
    assert!(
        vs < full && vm < full,
        "cut must remove material: {vs} {vm} < {full}"
    );
    // Smooth subtraction (smax) rounds the rim: the blended field is slightly
    // more outside near the crease, so a little more material is removed, but
    // the difference stays local to the rim.
    assert!(vs > vm + 0.3, "smooth {vm} vs sharp {vs}");
    assert!(
        vs - vm < 25.0,
        "blend changed too much volume: {vs} vs {vm}"
    );
    // The redistanced smooth field keeps |grad| ~ 1 in the band.
    let q95 = gradient_quantile(&smooth, 0.95);
    assert!(q95 < 0.05, "p95 gradient error {q95}");
    // The cavity wall carries the region label; the untouched bottom stays body.
    let wall = IVec3::new(0, 0, 19); // lattice point (0, 0, 4.75), below the cavity bottom
    let phi = smooth.sample_cell(wall);
    assert!(phi < 0.0, "wall cell must be inside: {phi}");
    let mouth = smooth.region_by_name("mouth").unwrap().id;
    assert_eq!(smooth.label_at(wall), mouth);
    assert_eq!(smooth.label_at(IVec3::new(0, 0, -39)), 0);
}

#[test]
fn brush_selector_edits_painted_patches() {
    let mut g = sphere_grid(0.5, 10.0);
    let brush = Selector::Brush {
        points: vec![Vec3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 10.0, 0.0)],
        radius: 3.0,
    };
    let st = g.inflate(&brush, 1.0, 0.0).unwrap();
    assert!(st.cells_changed > 0);
    // Both painted patches grew: just above the old surface they are now inside.
    assert!(
        g.sample(Vec3::new(10.6, 0.0, 0.0)) < 0.0,
        "first patch grew"
    );
    assert!(
        g.sample(Vec3::new(0.0, 10.6, 0.0)) < 0.0,
        "second patch grew"
    );
    // Surfaces between and opposite the painted spots were not touched.
    assert!(
        g.sample(Vec3::new(-10.6, 0.0, 0.0)) > 0.0,
        "far side untouched"
    );
    assert!(
        g.sample(Vec3::new(0.0, 0.0, 10.6)) > 0.0,
        "unpainted side untouched"
    );

    // Falloff blends smoothly outside the brush core (still valid, changes cells).
    let mut g2 = sphere_grid(0.5, 10.0);
    let st2 = g2.inflate(&brush, 1.0, 2.0).unwrap();
    assert!(st2.cells_changed > 0);
    assert!(g2.sample(Vec3::new(10.6, 0.0, 0.0)) < 0.0);

    // assign_region labels only the painted area.
    let mut g3 = sphere_grid(0.5, 10.0);
    let labelled = g3.assign_region(&brush, "painted", None).unwrap();
    assert!(labelled > 0);
    let id = g3.region_by_name("painted").unwrap().id;
    assert_eq!(g3.label_at(IVec3::new(20, 0, 0)), id); // cell (10, 0, 0) mm
    assert_ne!(g3.label_at(IVec3::new(-20, 0, 0)), id);
    assert_ne!(g3.label_at(IVec3::new(0, 0, 20)), id);

    // smooth / stroke / grab / deform accept the brush selector too.
    assert!(g3.smooth(&brush, 0.0, 0.5, 1).unwrap().cells_changed > 0);
    let path = [Vec3::new(10.0, 0.0, 0.0), Vec3::new(6.0, 8.0, 0.0)];
    assert!(g3.stroke(StrokeKind::Inflate, &path, 3.0, 0.4).is_ok());
    assert!(
        g3.deform(DeformKind::Twist, &brush, Vec3::Y, 0.02, 0.0)
            .unwrap()
            .cells_changed
            > 0
    );

    // An empty brush selects nothing: no cells change.
    let empty = Selector::Brush {
        points: vec![],
        radius: 3.0,
    };
    let mut g4 = sphere_grid(0.5, 10.0);
    let st4 = g4.inflate(&empty, 1.0, 0.0).unwrap();
    assert_eq!(st4.cells_changed, 0);
}

#[test]
fn overlapping_labeled_primitives_keep_their_regions() {
    let mut g = Grid::new(1.0, 4.0);
    let coat = g.ensure_region("coat", None);
    let pants = g.ensure_region("pants", None);
    let glove = g.ensure_region("glove", None);
    g.combine_primitive(
        &Primitive::sphere(Vec3::new(0.0, 0.0, 0.0), 40.0),
        Combine::Union,
        0.0,
        coat,
    );
    // A leg capsule overlapping the bottom of the coat: the overlap sits in
    // blocks that were solid coat before.
    let leg = Primitive::capsule(Vec3::new(0.0, 0.0, -20.0), Vec3::new(0.0, 0.0, -45.0), 15.0);
    g.combine_primitive(&leg, Combine::Union, 0.0, pants);
    assert_eq!(
        g.label_at(IVec3::new(0, 0, 0)),
        coat,
        "coat cells outside the leg keep the coat region"
    );
    assert_eq!(
        g.label_at(IVec3::new(0, 0, -45)),
        pants,
        "leg centre is pants"
    );
    assert_eq!(
        g.label_at(IVec3::new(0, 0, -35)),
        pants,
        "leg overlap is pants"
    );

    // A small bump inside a solid pants block must not flip the block to body.
    let bump = Primitive::boxy(Vec3::new(0.0, 0.0, -45.0), Vec3::new(4.0, 4.0, 4.0));
    g.combine_primitive(&bump, Combine::SmoothUnion, 3.0, glove);
    assert_eq!(
        g.label_at(IVec3::new(0, 0, -45)),
        glove,
        "bump centre is glove"
    );
    let around = IVec3::new(8, 0, -45);
    assert!(g.sample_cell(around) < 0.0);
    assert_eq!(
        g.label_at(around),
        pants,
        "pants around the bump keep their region"
    );

    // Smooth union of a labeled sleeve into coat also preserves both labels.
    for key in g.occupied_keys() {
        let o = key.origin_cell();
        for lz in 0..16 {
            for ly in 0..16 {
                for lx in 0..16 {
                    let c = o + IVec3::new(lx, ly, lz);
                    if g.sample_cell(c) < 0.0 {
                        assert_ne!(
                            g.label_at(c),
                            0,
                            "no cell inside the labeled body falls back to body: {c:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn subtract_from_a_labeled_region_keeps_labels_outside_the_cut() {
    let mut g = Grid::new(0.5, 4.0);
    let coat = g.ensure_region("coat", None);
    let mouth = g.ensure_region("mouth", None);
    g.combine_primitive(
        &Primitive::sphere(Vec3::ZERO, 20.0),
        Combine::Union,
        0.0,
        coat,
    );
    // Plain subtract across the middle: the cut exposes cells that were deep
    // inside solid coat blocks.
    let cutter = Primitive::boxy(Vec3::new(0.0, 0.0, 18.0), Vec3::new(6.0, 30.0, 6.0));
    g.combine_primitive(&cutter, Combine::Subtract, 0.0, 0);
    let below = IVec3::new(0, 0, 20); // z = 10 mm, just below the cut
    assert!(g.sample_cell(below) < 0.0);
    assert_eq!(
        g.label_at(below),
        coat,
        "cells under a plain cut keep the region they had as solid"
    );
    // The same cut with a region labels only the cavity wall as mouth.
    let cutter2 = Primitive::boxy(Vec3::new(0.0, 0.0, -18.0), Vec3::new(6.0, 30.0, 6.0));
    g.combine_primitive(&cutter2, Combine::Subtract, 0.0, mouth);
    let above = IVec3::new(0, 0, -21); // z = -10.5 mm, just above the cut
    assert!(g.sample_cell(above) < 0.0);
    assert_eq!(
        g.label_at(above),
        mouth,
        "cavity wall carries the new region"
    );
    assert_eq!(g.label_at(IVec3::new(0, 0, 0)), coat, "the core stays coat");
    for key in g.occupied_keys() {
        let o = key.origin_cell();
        for lz in 0..16 {
            for ly in 0..16 {
                for lx in 0..16 {
                    let c = o + IVec3::new(lx, ly, lz);
                    if g.sample_cell(c) < 0.0 {
                        assert_ne!(
                            g.label_at(c),
                            0,
                            "cutting must not leave unlabelled solid cells: {c:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn grab_keeps_region_labels_when_solid_blocks_turn_into_band() {
    let mut g = Grid::new(0.5, 4.0);
    let coat = g.ensure_region("coat", None);
    g.combine_primitive(
        &Primitive::sphere(Vec3::ZERO, 20.0),
        Combine::Union,
        0.0,
        coat,
    );
    // Push the top surface down by 6 mm (more than the 2 mm band): blocks that
    // were completely solid under the dent now straddle the new surface.
    g.grab(
        &Selector::All,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, 14.0),
        10.0,
    )
    .unwrap();
    let mut inside = 0;
    for key in g.occupied_keys() {
        let o = key.origin_cell();
        for lz in 0..16 {
            for ly in 0..16 {
                for lx in 0..16 {
                    let c = o + IVec3::new(lx, ly, lz);
                    if g.sample_cell(c) < 0.0 {
                        inside += 1;
                        assert_eq!(
                            g.label_at(c),
                            coat,
                            "cell {c:?} lost its region when a solid block became band"
                        );
                    }
                }
            }
        }
    }
    assert!(
        inside > 10_000,
        "expected the solid sphere, got {inside} cells"
    );
}

#[test]
fn smooth_union_fillets_take_the_added_region() {
    let mut g = Grid::new(0.5, 4.0);
    let a = g.ensure_region("a", None);
    let b = g.ensure_region("b", None);
    g.combine_primitive(&Primitive::sphere(Vec3::ZERO, 12.0), Combine::Union, 0.0, a);
    // Two r=12 spheres 22 mm apart overlap at the waist; a 2 mm smooth union
    // fills the crease with material that lies outside both spheres.
    g.combine_primitive(
        &Primitive::sphere(Vec3::new(22.0, 0.0, 0.0), 12.0),
        Combine::SmoothUnion,
        2.0,
        b,
    );
    let waist = IVec3::new(22, 0, 11); // (11, 0, 5.5) mm: 0.3 mm outside both spheres
    let old_twin = {
        let mut plain = Grid::new(0.5, 4.0);
        let pa = plain.ensure_region("a", None);
        let pb = plain.ensure_region("b", None);
        plain.combine_primitive(
            &Primitive::sphere(Vec3::ZERO, 12.0),
            Combine::Union,
            0.0,
            pa,
        );
        plain.combine_primitive(
            &Primitive::sphere(Vec3::new(22.0, 0.0, 0.0), 12.0),
            Combine::Union,
            0.0,
            pb,
        );
        plain.sample_cell(waist)
    };
    assert!(
        old_twin > 0.0,
        "the waist cell must be outside a plain union, got {old_twin}"
    );
    assert!(
        g.sample_cell(waist) < 0.0,
        "smooth union must fill the waist with fillet material, got {}",
        g.sample_cell(waist)
    );
    assert_eq!(
        g.label_at(waist),
        b,
        "fillet material takes the added region, not body"
    );
    assert_eq!(g.label_at(IVec3::new(0, 0, 0)), a, "first core keeps a");
    assert_eq!(g.label_at(IVec3::new(44, 0, 0)), b, "second core is b");
    for key in g.occupied_keys() {
        let o = key.origin_cell();
        for lz in 0..16 {
            for ly in 0..16 {
                for lx in 0..16 {
                    let c = o + IVec3::new(lx, ly, lz);
                    if g.sample_cell(c) < 0.0 {
                        assert_ne!(
                            g.label_at(c),
                            0,
                            "inside cell {c:?} fell back to body after a smooth union"
                        );
                    }
                }
            }
        }
    }
}
