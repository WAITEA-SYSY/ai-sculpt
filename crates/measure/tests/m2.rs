//! M2 tests: probe, raycast, project.

use std::f32::consts::PI;

use glam::Vec3;
use sculpt_measure::{
    MeasureError, RayMode, SliceSpec, SurfaceIndex, components, mass_props, probe, project,
    project_indexed, raycast, slice, symmetry_error, thickness_at, thickness_report,
};
use sculpt_sdf::{Combine, Grid, Primitive, Selector};

fn sphere(r: f32) -> Grid {
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, r));
    g
}

fn capsule() -> Grid {
    // Along Z from (0,0,-10) to (0,0,10), radius 5.
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::capsule(
        Vec3::new(0.0, 0.0, -10.0),
        Vec3::new(0.0, 0.0, 10.0),
        5.0,
    ));
    g
}

fn assert_close(got: f32, want: f32, tol: f32, what: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want} ± {tol}"
    );
}

#[test]
fn probe_reports_sign_far_region_and_lock() {
    let mut g = sphere(10.0);
    let band = g.band_mm();
    assert_eq!(band, 1.0);

    // Deep inside: clamped to -band, far = true.
    let p = probe(&g, Vec3::ZERO);
    assert!(p.inside);
    assert!(p.far);
    assert_close(p.phi_mm, -band, 1e-5, "center phi");
    assert_eq!(p.region, 0);
    assert!(!p.locked);

    // Just outside the surface: exact distance, not far.
    let p = probe(&g, Vec3::new(10.5, 0.0, 0.0));
    assert!(!p.inside);
    assert!(!p.far);
    assert_close(p.phi_mm, 0.5, 0.03, "outside phi");
    assert_eq!(p.region, 0);

    // Just inside near +X.
    let p = probe(&g, Vec3::new(9.5, 0.0, 0.0));
    assert!(p.inside);
    assert!(!p.far);
    assert_close(p.phi_mm, -0.5, 0.03, "inside phi");

    // Far outside: clamped to +band.
    let p = probe(&g, Vec3::new(30.0, 0.0, 0.0));
    assert!(!p.inside);
    assert!(p.far);
    assert_close(p.phi_mm, band, 1e-5, "far outside phi");
    assert_eq!(p.region, 0);

    // A locked region near +X.
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
    };
    let labelled = g.assign_region(&sel, "nose", None).unwrap();
    assert!(labelled > 0);
    let nose = g.region_by_name("nose").unwrap().id;
    g.lock_region("nose", true).unwrap();

    let p = probe(&g, Vec3::new(9.6, 0.0, 0.0));
    assert!(p.inside);
    assert_eq!(p.region, nose);
    assert!(p.locked);
    // Far side of the sphere is still body and unlocked.
    let p = probe(&g, Vec3::new(-9.6, 0.0, 0.0));
    assert!(p.inside);
    assert_eq!(p.region, 0);
    assert!(!p.locked);
    // Outside the surface in the locked area is not locked material.
    let p = probe(&g, Vec3::new(12.0, 0.0, 0.0));
    assert!(!p.inside);
    assert!(!p.locked);
}

#[test]
fn raycast_sphere_head_on_and_oblique() {
    let h = 0.25f32;
    let g = sphere(10.0);
    let tol = h / 10.0;

    // Head-on through the centre: enter at z=10, exit at z=-10.
    let hits = raycast(
        &g,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
        RayMode::All,
    );
    assert_eq!(hits.len(), 2, "hits: {hits:?}");
    let h0 = hits[0];
    assert!(h0.entering);
    assert_close(h0.t_mm, 10.0, tol, "first t");
    assert_close(h0.point.z, 10.0, tol, "first point z");
    assert!(
        h0.normal.dot(Vec3::Z) > 0.999,
        "first normal {:?}",
        h0.normal
    );
    assert_eq!(h0.region, 0);
    let h1 = hits[1];
    assert!(!h1.entering);
    assert_close(h1.t_mm, 30.0, tol, "second t");
    assert_close(h1.point.z, -10.0, tol, "second point z");
    assert!(
        h1.normal.dot(Vec3::NEG_Z) > 0.999,
        "second normal {:?}",
        h1.normal
    );

    // Modes.
    let first = raycast(
        &g,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
        RayMode::First,
    );
    assert_eq!(first.len(), 1);
    assert_close(first[0].t_mm, 10.0, tol, "first mode t");
    let last = raycast(
        &g,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
        RayMode::Last,
    );
    assert_eq!(last.len(), 1);
    assert_close(last[0].t_mm, 30.0, tol, "last mode t");
    // max_mm cuts the ray before the exit.
    let cut = raycast(
        &g,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        15.0,
        RayMode::All,
    );
    assert_eq!(cut.len(), 1);
    assert!(cut[0].entering);

    // The direction need not be normalized.
    let long = raycast(
        &g,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -7.0),
        100.0,
        RayMode::First,
    );
    assert_eq!(long.len(), 1);
    assert_close(long[0].t_mm, 10.0, tol, "unnormalized direction t");

    // Oblique ray: y = 6 plane cuts the sphere in a circle of radius 8.
    // Entry point z = sqrt(100 - 36) = 8, so t = 12; exit at t = 28.
    let hits = raycast(
        &g,
        Vec3::new(0.0, 6.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
        RayMode::All,
    );
    assert_eq!(hits.len(), 2, "oblique hits: {hits:?}");
    assert_close(hits[0].t_mm, 12.0, 0.05, "oblique entry t");
    assert_close(hits[0].point.z, 8.0, 0.05, "oblique entry z");
    // The normal at the entry points along (0, 6, 8) / 10.
    let want_n = Vec3::new(0.0, 0.6, 0.8);
    assert!(
        hits[0].normal.dot(want_n) > 0.99,
        "oblique normal {:?}",
        hits[0].normal
    );
    assert_close(hits[1].t_mm, 28.0, 0.05, "oblique exit t");

    // Diagonal ray launched from outside the bounds toward the sphere.
    let dir = Vec3::new(-1.0, -1.0, -1.0);
    let o = Vec3::new(20.0, 20.0, 20.0);
    let hits = raycast(&g, o, dir, 0.0, RayMode::All);
    assert_eq!(hits.len(), 2, "diagonal hits: {hits:?}");
    assert!(hits[0].entering && !hits[1].entering);
    for h in &hits {
        assert_close(h.point.length(), 10.0, 0.05, "diagonal hit on the sphere");
    }

    // A ray that misses the sphere completely.
    let miss = raycast(
        &g,
        Vec3::new(0.0, 15.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
        RayMode::All,
    );
    assert!(miss.is_empty(), "miss should be empty: {miss:?}");

    // A ray starting inside: the first crossing is an exit.
    let inside = raycast(
        &g,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        100.0,
        RayMode::All,
    );
    assert_eq!(inside.len(), 1);
    assert!(!inside[0].entering);
    assert_close(inside[0].t_mm, 10.0, tol, "inside ray exit t");

    // Zero direction is rejected.
    assert!(raycast(&g, Vec3::ZERO, Vec3::ZERO, 100.0, RayMode::All).is_empty());
}

#[test]
fn raycast_capsule_reports_region() {
    let mut g = capsule();
    // Tag the +X side of the cylinder as a region and lock it.
    let sel = Selector::Sphere {
        center: Vec3::new(5.0, 0.0, 0.0),
        radius: 2.0,
    };
    g.assign_region(&sel, "side", None).unwrap();
    let side = g.region_by_name("side").unwrap().id;
    g.lock_region("side", true).unwrap();

    let hits = raycast(
        &g,
        Vec3::new(20.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        100.0,
        RayMode::All,
    );
    assert_eq!(hits.len(), 2, "capsule hits: {hits:?}");
    assert_close(hits[0].t_mm, 15.0, 0.05, "capsule entry t");
    assert_close(hits[0].point.x, 5.0, 0.05, "capsule entry x");
    assert!(
        hits[0].normal.dot(Vec3::X) > 0.99,
        "capsule entry normal {:?}",
        hits[0].normal
    );
    assert!(hits[0].entering);
    assert_eq!(hits[0].region, side, "entry on the locked +X side");
    assert_close(hits[1].t_mm, 25.0, 0.05, "capsule exit t");
    assert!(hits[1].normal.dot(Vec3::NEG_X) > 0.99);
    assert!(!hits[1].entering);
    assert_eq!(hits[1].region, 0, "exit on the -X side is body");

    // Along the axis: the hemispherical caps reach z = ±(10 + 5) = ±15.
    let hits = raycast(
        &g,
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
        RayMode::All,
    );
    assert_eq!(hits.len(), 2);
    assert_close(hits[0].t_mm, 5.0, 0.03, "cap entry t");
    assert_close(hits[0].point.z, 15.0, 0.03, "cap entry z");
    assert!(hits[0].normal.dot(Vec3::Z) > 0.999);
    assert_close(hits[1].t_mm, 35.0, 0.03, "cap exit t");
    assert_close(hits[1].point.z, -15.0, 0.03, "cap exit z");
}

#[test]
fn raycast_keeps_region_on_oblique_labeled_surfaces() {
    // A labeled ellipsoid hit from many directions: every entry lands on the
    // ellipsoid, so every hit must report its region even where the surface
    // crosses the grid diagonally and the rounded cell lies outside.
    let mut g = Grid::new(0.5, 4.0);
    let cap = g.ensure_region("cap", None);
    g.combine_primitive(
        &Primitive::ellipsoid_rotated(
            Vec3::ZERO,
            Vec3::new(30.0, 36.0, 28.0),
            Vec3::new(15.0, 0.0, 0.0),
        ),
        Combine::Union,
        0.0,
        cap,
    );
    let mut checked = 0;
    for iz in -8..=8 {
        for iy in -8..=8 {
            for ix in -8..=8 {
                if ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                let dir = Vec3::new(ix as f32, iy as f32, iz as f32).normalize();
                let hits = raycast(&g, dir * 80.0, -dir, 0.0, RayMode::First);
                let Some(h) = hits.first() else {
                    panic!("ray from {dir:?} missed the ellipsoid");
                };
                assert_eq!(
                    h.region, cap,
                    "entry from direction {dir:?} reported region {}, not cap",
                    h.region
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 4000, "expected many hits, got {checked}");
}

#[test]
fn project_lands_on_surface_with_normal_and_region() {
    // Sphere r=10.
    let g = sphere(10.0);
    let tol = 0.15;
    // From outside on +X.
    let r = project(&g, Vec3::new(15.0, 0.0, 0.0)).unwrap();
    assert_close(r.distance_mm, 5.0, tol, "outside distance");
    assert_close(r.closest.x, 10.0, tol, "closest x");
    assert!(
        r.normal.dot(Vec3::X) > 0.99,
        "outside normal {:?}",
        r.normal
    );
    assert_eq!(r.region, 0);
    // From the centre.
    let r = project(&g, Vec3::ZERO).unwrap();
    assert_close(r.distance_mm, 10.0, tol, "centre distance");
    assert_close(r.closest.length(), 10.0, tol, "centre closest radius");
    assert!(r.normal.dot(r.closest.normalize()) > 0.99);
    // From inside near +X.
    let r = project(&g, Vec3::new(7.0, 0.0, 0.0)).unwrap();
    assert_close(r.distance_mm, 3.0, tol, "inside distance");
    assert_close(r.closest.x, 10.0, tol, "inside closest x");
    assert!(r.normal.dot(Vec3::X) > 0.99);
    // Far away, off-axis.
    let p = Vec3::new(3.0, 4.0, 25.0);
    let r = project(&g, p).unwrap();
    let want_d = p.length() - 10.0;
    assert_close(r.distance_mm, want_d, 0.2, "far distance");
    assert_close(r.closest.length(), 10.0, 0.15, "far closest on the sphere");
    assert!(r.normal.dot(r.closest.normalize()) > 0.98);

    // Locked region: the +X cap is "nose".
    let mut g = g;
    let sel = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.5,
    };
    g.assign_region(&sel, "nose", None).unwrap();
    let nose = g.region_by_name("nose").unwrap().id;
    g.lock_region("nose", true).unwrap();
    let r = project(&g, Vec3::new(15.0, 0.0, 0.0)).unwrap();
    assert_eq!(r.region, nose);
    assert!(g.region_is_locked(r.region));
    let r = project(&g, Vec3::new(-15.0, 0.0, 0.0)).unwrap();
    assert_eq!(r.region, 0);

    // Capsule: point on the +X side and an off-axis point near the cylinder.
    let g = capsule();
    let r = project(&g, Vec3::new(5.0, 0.0, 0.0)).unwrap();
    assert!(r.distance_mm < 0.1, "on-surface distance {}", r.distance_mm);
    assert!(
        r.normal.dot(Vec3::X) > 0.98,
        "on-surface normal {:?}",
        r.normal
    );
    let r = project(&g, Vec3::new(10.0, 10.0, 0.0)).unwrap();
    let want = (200.0f32).sqrt() - 5.0;
    assert_close(r.distance_mm, want, 0.15, "off-axis capsule distance");
    assert_close(r.closest.x, 3.5355, 0.15, "off-axis closest x");
    assert_close(r.closest.y, 3.5355, 0.15, "off-axis closest y");
    assert_close(r.closest.z, 0.0, 1e-3, "off-axis closest z");
    // Above the cap: the closest point is on the hemisphere around (0,0,10).
    let r = project(&g, Vec3::new(0.0, 0.0, 22.0)).unwrap();
    assert_close(r.distance_mm, 7.0, 0.15, "cap distance");
    assert_close(r.closest.z, 15.0, 0.2, "cap closest z");
    assert!(r.normal.dot(Vec3::Z) > 0.99);

    // project_indexed with a shared index matches project.
    let mesh = g.extract_mesh();
    let idx = SurfaceIndex::new(&mesh, 4.0 * g.h);
    let p = Vec3::new(9.0, 9.0, 4.0);
    let a = project(&g, p).unwrap();
    let b = project_indexed(&g, &idx, p).unwrap();
    assert_eq!(a, b);

    // Empty grid: nothing to project onto.
    let empty = Grid::new(0.25, 4.0);
    assert!(project(&empty, Vec3::ZERO).is_none());
}

#[test]
fn slice_sphere_equator_matches_analytic() {
    let g = sphere(10.0);
    let mut spec = SliceSpec::new(Vec3::ZERO, Vec3::Z);
    spec.extent_mm = Some(30.0);
    let s = slice(&g, &spec).unwrap();
    let exact_area = PI * 100.0;
    let exact_per = 2.0 * PI * 10.0;
    assert!(
        (s.area_mm2 - exact_area).abs() / exact_area < 0.01,
        "slice area {} vs {exact_area}",
        s.area_mm2
    );
    assert!(
        (s.perimeter_mm - exact_per).abs() / exact_per < 0.01,
        "slice perimeter {} vs {exact_per}",
        s.perimeter_mm
    );
    assert_eq!(s.loops.len(), 1);
    assert_eq!(s.hole_count, 0);
    let lp = &s.loops[0];
    assert_eq!(lp.holes, 0);
    assert_eq!(lp.depth, 0);
    assert!((lp.area_mm2 - exact_area).abs() / exact_area < 0.01);
    assert_eq!(lp.perimeter_mm, s.perimeter_mm);
    assert!(lp.points.len() > 100);
    // All contour points lie on the plane z = 0 and on the sphere.
    for p in &lp.points {
        assert!(p.z.abs() < 1e-4, "point off the plane: {p:?}");
        assert!(
            (p.length() - 10.0).abs() < 0.15,
            "point off the sphere: {p:?}"
        );
    }
    let bb = s.bounds_mm.unwrap();
    assert!(bb.min.x < -9.8 && bb.max.x > 9.8 && bb.min.y < -9.8 && bb.max.y > 9.8);
    assert!(bb.max.z.abs() < 1e-4 && bb.min.z.abs() < 1e-4);
    assert!(s.png.is_none() && s.svg.is_none());

    // Auto extent covers the whole model.
    let spec = SliceSpec::new(Vec3::ZERO, Vec3::Z);
    let auto = slice(&g, &spec).unwrap();
    assert!(auto.view.side_mm >= 22.0, "auto side {}", auto.view.side_mm);
    assert!((auto.area_mm2 - s.area_mm2).abs() < exact_area * 0.01);

    // Slice normal along X: the frame is (u=Y, v=Z), same area.
    let spec = SliceSpec::new(Vec3::ZERO, Vec3::X);
    let sx = slice(&g, &spec).unwrap();
    assert!((sx.area_mm2 - exact_area).abs() / exact_area < 0.01);
    let bb = sx.bounds_mm.unwrap();
    assert!(bb.max.x.abs() < 1e-4, "plane x = 0 expected, got {bb:?}");

    // Zero normal is rejected.
    let bad = slice(&g, &SliceSpec::new(Vec3::ZERO, Vec3::ZERO));
    assert_eq!(bad.unwrap_err(), MeasureError::ZeroNormal);
}

#[test]
fn slice_caps_and_hollow_shell() {
    // Sphere r=10 cut at z=6: circle of radius 8.
    let g = sphere(10.0);
    let s = slice(&g, &SliceSpec::new(Vec3::new(0.0, 0.0, 6.0), Vec3::Z)).unwrap();
    let exact = PI * 64.0;
    assert!(
        (s.area_mm2 - exact).abs() / exact < 0.01,
        "cap slice area {} vs {exact}",
        s.area_mm2
    );
    assert_eq!(s.loops.len(), 1);

    // Above the sphere: empty slice.
    let s = slice(&g, &SliceSpec::new(Vec3::new(0.0, 0.0, 12.0), Vec3::Z)).unwrap();
    assert_eq!(s.area_mm2, 0.0);
    assert_eq!(s.perimeter_mm, 0.0);
    assert!(s.loops.is_empty());
    assert!(s.bounds_mm.is_none());

    // Hollow shell: sphere r=10 minus sphere r=5 -> annulus with one hole.
    let mut shell = g.clone();
    let inner = Primitive::sphere(Vec3::ZERO, 5.0);
    shell.combine_primitive(&inner, Combine::Subtract, 0.0, 0);
    let s = slice(&shell, &SliceSpec::new(Vec3::ZERO, Vec3::Z)).unwrap();
    let exact_area = PI * (100.0 - 25.0);
    let exact_per = 2.0 * PI * 15.0;
    assert!(
        (s.area_mm2 - exact_area).abs() / exact_area < 0.015,
        "annulus area {} vs {exact_area}",
        s.area_mm2
    );
    assert!(
        (s.perimeter_mm - exact_per).abs() / exact_per < 0.015,
        "annulus perimeter {} vs {exact_per}",
        s.perimeter_mm
    );
    assert_eq!(s.loops.len(), 1, "one outer loop: {:?}", s.loops);
    assert_eq!(s.hole_count, 1);
    assert_eq!(s.loops[0].holes, 1);
    assert!((s.loops[0].area_mm2 - exact_area).abs() / exact_area < 0.015);
}

#[test]
fn slice_png_and_svg_outputs() {
    let g = sphere(10.0);
    let mut spec = SliceSpec::new(Vec3::ZERO, Vec3::Z);
    spec.extent_mm = Some(30.0);
    spec.px_per_mm = 4.0;
    spec.want_png = true;
    spec.want_svg = true;
    let s = slice(&g, &spec).unwrap();
    assert_eq!(s.image_px, Some((120, 120)));

    // PNG: valid signature, 120x120 RGB, background corners, clay inside.
    let png_bytes = s.png.as_ref().unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    let mut dec = png::Decoder::new(std::io::Cursor::new(png_bytes));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!((info.width, info.height), (120, 120));
    assert_eq!(info.color_type, png::ColorType::Rgb);
    let px = |x: u32, y: u32| -> [u8; 3] {
        let i = ((y * 120 + x) * 3) as usize;
        [buf[i], buf[i + 1], buf[i + 2]]
    };
    // Top-left corner: background (u = 15, v = 15 -> outside).
    assert_eq!(px(2, 2), [26, 28, 32], "corner must be background");
    // 3 mm right and 3 mm up from the centre: clay (the centre row and column
    // are the v=0 / u=0 axes, so sample off both).
    let center_px = 60u32;
    let off = (3.0f32 * 4.0) as u32;
    assert_eq!(
        px(center_px + off, center_px - off),
        [206, 196, 180],
        "inside must be clay"
    );
    // Just outside the surface (r > 10) is background.
    let out = (11.5f32 * 4.0) as u32;
    assert_eq!(px(center_px + out, center_px - off), [26, 28, 32]);
    // The axes through the origin are drawn: the centre pixel sits on them.
    assert_eq!(px(center_px, center_px), [124, 146, 176]);
    // Just off the vertical axis is plain clay again.
    assert_eq!(px(center_px - 2, center_px - off), [206, 196, 180]);

    // SVG: has a path with even-odd fill and the expected viewBox.
    let svg = s.svg.as_ref().unwrap();
    assert!(svg.starts_with("<svg"), "svg header");
    assert!(svg.contains("viewBox=\"0 0 30.00 30.00\""));
    assert!(svg.contains("<path"));
    assert!(svg.contains("fill-rule=\"evenodd\""));
    assert!(svg.trim_end().ends_with("</svg>"));
}

#[test]
fn slice_empty_grid_is_empty() {
    let g = Grid::new(0.25, 4.0);
    let mut spec = SliceSpec::new(Vec3::ZERO, Vec3::Z);
    spec.want_png = true;
    let s = slice(&g, &spec).unwrap();
    assert_eq!(s.area_mm2, 0.0);
    assert_eq!(s.perimeter_mm, 0.0);
    assert!(s.loops.is_empty());
    assert!(s.bounds_mm.is_none());
    assert_eq!(s.view.side_mm, 10.0);
    assert!(s.png.is_some());
}

fn rel_close(got: f32, want: f32, rel: f32, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs().max(1e-6),
        "{what}: got {got}, want {want} (rel tol {rel})"
    );
}

#[test]
fn mass_props_sphere_capsule_box() {
    // Sphere r=10, density 1.
    let g = sphere(10.0);
    let m = mass_props(&g);
    let v_exact = 4.0 / 3.0 * PI * 1000.0;
    let a_exact = 4.0 * PI * 100.0;
    let i_exact = 0.4 * v_exact * 100.0; // (2/5) M r^2
    rel_close(m.volume_mm3, v_exact, 0.01, "sphere volume");
    rel_close(m.surface_area_mm2, a_exact, 0.01, "sphere area");
    assert!(
        m.centroid.length() < 0.05,
        "sphere centroid {:?}",
        m.centroid
    );
    let [ixx, iyy, izz, ixy, ixz, iyz] = m.inertia;
    rel_close(ixx, i_exact, 0.02, "sphere Ixx");
    rel_close(iyy, i_exact, 0.02, "sphere Iyy");
    rel_close(izz, i_exact, 0.02, "sphere Izz");
    for (v, name) in [(ixy, "Ixy"), (ixz, "Ixz"), (iyz, "Iyz")] {
        assert!(v.abs() < i_exact * 0.01, "sphere {name} = {v}");
    }
    let bb = m.bounds.unwrap();
    assert!((bb.min.x + 10.0).abs() < 0.15 && (bb.max.x - 10.0).abs() < 0.15);
    assert!(m.triangles > 1000);

    // Capsule along Z: volume = pi r^2 L + 4/3 pi r^3, centroid at origin.
    let g = capsule();
    let m = mass_props(&g);
    let v_exact = PI * 25.0 * 20.0 + 4.0 / 3.0 * PI * 125.0;
    rel_close(m.volume_mm3, v_exact, 0.01, "capsule volume");
    assert!(
        m.centroid.length() < 0.05,
        "capsule centroid {:?}",
        m.centroid
    );
    let [ixx, iyy, izz, ..] = m.inertia;
    rel_close(ixx, iyy, 0.005, "capsule axial symmetry Ixx vs Iyy");
    assert!(
        izz < ixx,
        "capsule: Izz {izz} must be smaller than Ixx {ixx}"
    );

    // Box: 10 mm cube (half extents 5), centroid at (1, 2, 3).
    let mut g = Grid::new(0.25, 4.0);
    let c = Vec3::new(1.0, 2.0, 3.0);
    g.add_primitive(&Primitive::boxy(c, Vec3::new(5.0, 5.0, 5.0)));
    let m = mass_props(&g);
    rel_close(m.volume_mm3, 1000.0, 0.005, "box volume");
    rel_close(m.surface_area_mm2, 600.0, 0.01, "box area");
    assert!(
        (m.centroid - c).length() < 0.05,
        "box centroid {:?}",
        m.centroid
    );
    let i_exact = 1000.0 * 100.0 / 6.0; // (1/6) M a^2
    let [ixx, iyy, izz, ixy, ixz, iyz] = m.inertia;
    rel_close(ixx, i_exact, 0.02, "box Ixx");
    rel_close(iyy, i_exact, 0.02, "box Iyy");
    rel_close(izz, i_exact, 0.02, "box Izz");
    for (v, name) in [(ixy, "Ixy"), (ixz, "Ixz"), (iyz, "Iyz")] {
        assert!(v.abs() < i_exact * 0.01, "box {name} = {v}");
    }
    let bb = m.bounds.unwrap();
    assert!(
        (bb.min - (c - Vec3::splat(5.0))).length() < 0.15,
        "box bounds {bb:?}"
    );

    // Empty grid: everything zero, no bounds.
    let empty = Grid::new(0.25, 4.0);
    let m = mass_props(&empty);
    assert_eq!(m.volume_mm3, 0.0);
    assert_eq!(m.centroid, Vec3::ZERO);
    assert!(m.bounds.is_none());
    assert_eq!(m.inertia, [0.0; 6]);
}

#[test]
fn components_split_and_merge() {
    // Two disjoint spheres: r=8 at (-14, 0, 0) and r=4 at (14, 0, 0).
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(-14.0, 0.0, 0.0), 8.0));
    g.add_primitive(&Primitive::sphere(Vec3::new(14.0, 0.0, 0.0), 4.0));
    let comps = components(&g);
    assert_eq!(comps.len(), 2, "two disjoint spheres: {comps:?}");
    let v_big = 4.0 / 3.0 * PI * 512.0;
    let v_small = 4.0 / 3.0 * PI * 64.0;
    // Sorted by volume, largest first.
    assert_eq!(comps[0].id, 0);
    rel_close(comps[0].volume_mm3, v_big, 0.01, "big component volume");
    rel_close(comps[1].volume_mm3, v_small, 0.01, "small component volume");
    assert!((comps[0].centroid - Vec3::new(-14.0, 0.0, 0.0)).length() < 0.1);
    assert!((comps[1].centroid - Vec3::new(14.0, 0.0, 0.0)).length() < 0.1);
    assert!(comps[0].bounds.min.x < -21.5 && comps[0].bounds.max.x > -6.5);
    assert!(comps[1].bounds.max.x > 17.5 && comps[1].bounds.min.x < 10.5);
    assert_eq!(comps[0].region, 0);

    // Total volume of the components equals mass_props volume.
    let total: f32 = comps.iter().map(|c| c.volume_mm3).sum();
    let all = mass_props(&g);
    rel_close(
        total,
        all.volume_mm3,
        1e-4,
        "sum of components vs total volume",
    );

    // Region labels: tag the small sphere as "ear" and lock it.
    let sel = Selector::Sphere {
        center: Vec3::new(14.0, 0.0, 0.0),
        radius: 6.0,
    };
    g.assign_region(&sel, "ear", None).unwrap();
    let ear = g.region_by_name("ear").unwrap().id;
    let comps = components(&g);
    assert_eq!(comps[0].region, 0, "big sphere stays body");
    assert_eq!(comps[1].region, ear, "small sphere is the ear region");

    // A bridge merges the two spheres into one component.
    let bridge = Primitive::capsule(Vec3::new(-6.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0), 2.0);
    g.combine_primitive(&bridge, Combine::Union, 0.0, 0);
    let comps = components(&g);
    assert_eq!(comps.len(), 1, "bridge must merge the spheres");
    // The single component carries the whole volume of the bridged model.
    let merged = mass_props(&g);
    rel_close(
        comps[0].volume_mm3,
        merged.volume_mm3,
        1e-3,
        "merged component vs total volume",
    );
    // The bridge (capsule r=2, 16 mm long) adds 150..240 mm³ (part of it is
    // swallowed by the spheres).
    assert!(
        comps[0].volume_mm3 > all.volume_mm3 + 150.0,
        "bridge must add material: {} vs {}",
        comps[0].volume_mm3,
        all.volume_mm3
    );
    assert!(
        comps[0].volume_mm3 < all.volume_mm3 + 240.0,
        "bridge volume is bounded by the capsule: {} vs {}",
        comps[0].volume_mm3,
        all.volume_mm3
    );

    // A hollow shell is still one component.
    let mut shell = sphere(10.0);
    let inner = Primitive::sphere(Vec3::ZERO, 5.0);
    shell.combine_primitive(&inner, Combine::Subtract, 0.0, 0);
    let comps = components(&shell);
    assert_eq!(comps.len(), 1);

    // Empty grid: no components.
    assert!(components(&Grid::new(0.25, 4.0)).is_empty());
}

#[test]
fn subtract_prunes_rim_specks() {
    // Real-image regression (out/user_ref): carving a large mouth cavity out
    // of a 48 mm ball at h = 0.5 left three one-cell inside islands on the
    // rim where the cut grazes the old surface; subtraction must prune them
    // so the result stays one component.
    let mut g = Grid::new(0.5, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(0.87, 0.0, -3.478), 48.043));
    let mouth = Primitive::ellipsoid(Vec3::new(-1.85, -40.0, -6.24), Vec3::new(33.0, 20.0, 19.0));
    let st = g.combine_primitive(&mouth, Combine::Subtract, 0.0, 0);
    assert!(
        st.cells_pruned >= 3,
        "fixture should trigger speck pruning, pruned {}",
        st.cells_pruned
    );
    let comps = components(&g);
    assert_eq!(comps.len(), 1, "specks left after subtract: {comps:?}");
    // The cavity itself is still there: the mouth centre is outside the solid.
    assert!(g.sample(Vec3::new(-1.85, -44.0, -6.24)) > 1.5);
    // And the untouched back of the ball is still solid.
    assert!(g.sample(Vec3::new(0.87, 20.0, -3.478)) < -1.5);
}

#[test]
fn thickness_sphere_slab_and_report() {
    // Sphere r=10: inward rays through the centre hit the far side at 20 mm.
    let g = sphere(10.0);
    let t = thickness_at(&g, Vec3::new(10.0, 0.0, 0.0), None).unwrap();
    assert_close(t.thickness_mm, 20.0, 0.3, "sphere thickness");
    assert_eq!(t.samples, 1);
    assert_eq!(t.confidence, 1.0);
    // An off-surface point is projected first.
    let t2 = thickness_at(&g, Vec3::new(15.0, 0.0, 0.0), None).unwrap();
    assert_close(t2.thickness_mm, 20.0, 0.3, "projected sphere thickness");
    // Several explicit directions: all hit the opposite side.
    let dirs = [
        Vec3::NEG_X,
        Vec3::new(-1.0, 0.1, 0.0),
        Vec3::new(-1.0, -0.1, 0.2),
    ];
    let t3 = thickness_at(&g, Vec3::new(10.0, 0.0, 0.0), Some(&dirs)).unwrap();
    assert_eq!(t3.samples, 3);
    assert_eq!(t3.confidence, 1.0);
    assert!(
        t3.thickness_mm > 18.5 && t3.thickness_mm < 20.2,
        "dirs thickness {}",
        t3.thickness_mm
    );
    // An outward direction is flipped inward automatically.
    let t4 = thickness_at(&g, Vec3::new(10.0, 0.0, 0.0), Some(&[Vec3::X])).unwrap();
    assert_close(t4.thickness_mm, 20.0, 0.3, "flipped direction thickness");

    // Thin slab: box half extents (10, 10, 2), 4 mm thick along Z.
    let mut slab = Grid::new(0.25, 4.0);
    slab.add_primitive(&Primitive::boxy(Vec3::ZERO, Vec3::new(10.0, 10.0, 2.0)));
    let t = thickness_at(&slab, Vec3::new(0.0, 0.0, 2.0), None).unwrap();
    assert_close(t.thickness_mm, 4.0, 0.2, "slab thickness");
    let report = thickness_report(&slab, None, 5.0, Some(2000));
    assert!(report.samples > 100, "samples {}", report.samples);
    assert_close(report.min_mm, 4.0, 0.3, "slab report min");
    assert_close(report.median_mm, 4.0, 0.3, "slab report median");
    assert!(
        report.max_mm > 18.0,
        "slab report max (long rim directions) {}",
        report.max_mm
    );
    assert!(report.p05_mm <= report.median_mm && report.median_mm <= report.max_mm);
    assert!(
        report.below_min_cells > 0,
        "cells under 5 mm must be counted"
    );
    assert!(report.below_min_cells < report.samples as u64);

    // Sphere report: every normal chord is a diameter, ~20 mm.
    let report = thickness_report(&g, None, 15.0, Some(300));
    assert!(report.samples > 50, "samples {}", report.samples);
    assert_close(report.min_mm, 20.0, 1.0, "sphere report min");
    assert_close(report.max_mm, 20.0, 1.0, "sphere report max");
    assert_eq!(report.below_min_cells, 0);
    // Selector filter: only the +X cap is probed.
    let cap = Selector::Sphere {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 3.0,
    };
    let report_cap = thickness_report(&g, Some(&cap), 15.0, Some(300));
    assert!(report_cap.samples > 10 && report_cap.samples < report.samples);
    assert_close(report_cap.median_mm, 20.0, 1.5, "cap thickness");

    // Empty grid: nothing to measure.
    let empty = Grid::new(0.25, 4.0);
    assert!(thickness_at(&empty, Vec3::ZERO, None).is_none());
    let report = thickness_report(&empty, None, 1.0, None);
    assert_eq!(report.samples, 0);
}

#[test]
fn symmetry_error_detects_shift_and_restores_after_symmetrize() {
    // Symmetric sphere: perfect symmetry on every axis.
    let g = sphere(10.0);
    let s = symmetry_error(&g, 0);
    assert!((s.iou - 1.0).abs() < 1e-3, "symmetric iou {}", s.iou);
    assert!(s.mean_mm < 0.01, "symmetric mean {}", s.mean_mm);
    assert!(s.p95_mm < 0.02, "symmetric p95 {}", s.p95_mm);
    assert!(
        s.volume_asym_mm3 < 1.0,
        "symmetric asym volume {}",
        s.volume_asym_mm3
    );
    assert!(s.band_points > 1000);

    // Sphere shifted +2 mm on X: its mirror image sits at -2 mm.
    let mut shifted = Grid::new(0.25, 4.0);
    shifted.add_primitive(&Primitive::sphere(Vec3::new(2.0, 0.0, 0.0), 10.0));
    let s = symmetry_error(&shifted, 0);
    // Two equal spheres 4 mm apart: lens = pi (4r + d)(2r - d)^2 / 12.
    let lens = PI * (4.0 * 10.0 + 4.0) * (2.0 * 10.0 - 4.0f32).powi(2) / 12.0;
    let vol = 4.0 / 3.0 * PI * 1000.0;
    let iou_exact = lens / (2.0 * vol - lens);
    assert!(
        (s.iou - iou_exact).abs() < 0.03,
        "shifted iou {} vs {iou_exact}",
        s.iou
    );
    let asym_exact = vol - lens; // material without a mirror partner
    assert!(
        (s.volume_asym_mm3 - asym_exact).abs() / asym_exact < 0.1,
        "asym volume {} vs {asym_exact}",
        s.volume_asym_mm3
    );
    assert!(s.mean_mm > 0.2, "shifted mean {}", s.mean_mm);
    assert!(s.p95_mm > 1.0, "shifted p95 {}", s.p95_mm);
    // Still symmetric across Y and Z.
    let sy = symmetry_error(&shifted, 1);
    assert!((sy.iou - 1.0).abs() < 1e-3 && sy.mean_mm < 0.01);
    let sz = symmetry_error(&shifted, 2);
    assert!((sz.iou - 1.0).abs() < 1e-3 && sz.mean_mm < 0.01);

    // Symmetrizing across X restores the symmetry.
    let mut fixed = shifted.clone();
    fixed.symmetrize(0, 1).unwrap();
    let sf = symmetry_error(&fixed, 0);
    assert!(sf.iou > 0.995, "symmetrized iou {}", sf.iou);
    assert!(sf.mean_mm < 0.02, "symmetrized mean {}", sf.mean_mm);
    assert!(
        sf.volume_asym_mm3 < 10.0,
        "symmetrized asym volume {}",
        sf.volume_asym_mm3
    );
}
