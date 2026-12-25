//! M2 tests: probe, raycast, project.

use glam::Vec3;
use sculpt_measure::{RayMode, SurfaceIndex, probe, project, project_indexed, raycast};
use sculpt_sdf::{Grid, Primitive, Selector};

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
