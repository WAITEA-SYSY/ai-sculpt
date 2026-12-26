//! M0 acceptance tests: field accuracy, gradient, DC meshing, analytic volumes, determinism.

use std::f32::consts::PI;

use glam::{IVec3, Vec3};
use sculpt_sdf::{Grid, Primitive};

fn sphere_grid(h: f32, radius: f32) -> Grid {
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, radius));
    g
}

fn rel_err(got: f32, exact: f32) -> f32 {
    (got - exact).abs() / exact.abs()
}

#[test]
fn sphere_field_accuracy_and_signs() {
    let h = 0.25f32;
    let r = 10.0f32;
    let g = sphere_grid(h, r);
    let stats = g.stats();
    assert!(stats.band_blocks > 0, "expected band blocks");
    assert!(stats.solid_blocks > 0, "expected solid interior blocks");

    // Deep inside is clamped negative; far outside is positive.
    let center = g.sample_cell(IVec3::ZERO);
    assert!(center < 0.0);
    assert!(
        (center + 4.0 * h).abs() < 1e-5,
        "center should be clamped to -band*h, got {center}"
    );
    let outside = g.sample_cell(IVec3::new(400, 0, 0));
    assert!(outside > 0.0);
    assert!((outside - 4.0 * h).abs() < 1e-5);

    // Lattice points inside the band must match the analytic sphere within encoding error.
    let mut checked = 0usize;
    let mut max_err = 0.0f32;
    let lim = (r / h).ceil() as i32 + 3;
    for z in -lim..=lim {
        for y in -lim..=lim {
            for x in -lim..=lim {
                let p = Vec3::new(x as f32, y as f32, z as f32) * h;
                let exact = p.length() - r;
                if exact.abs() <= 0.75 * 4.0 * h {
                    let got = g.sample_cell(IVec3::new(x, y, z));
                    max_err = max_err.max((got - exact).abs());
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000, "too few band samples checked: {checked}");
    // Encoding resolution is band/32767 cells; allow a small trilinear-free margin.
    let tolerance = 4.0 / 32767.0 * h * 1.5;
    assert!(
        max_err <= tolerance,
        "max band error {max_err} > {tolerance}"
    );
}

#[test]
fn sphere_gradient_is_unit_length_in_band() {
    let h = 0.25f32;
    let r = 10.0f32;
    let g = sphere_grid(h, r);
    let mut worst = 0.0f32;
    let mut count = 0usize;

    // Fibonacci directions, offsets along the normal well inside the stored band.
    let n = 64;
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let y = 1.0 - 2.0 * t;
        let rad = (1.0 - y * y).sqrt();
        let theta = i as f32 * 2.399_963;
        let dir = Vec3::new(theta.cos() * rad, y, theta.sin() * rad).normalize();
        for off in [-0.5f32, -0.25, 0.0, 0.25, 0.5] {
            let p = dir * (r + off);
            let len = g.gradient(p).length();
            worst = worst.max((len - 1.0).abs());
            count += 1;
        }
    }
    assert!(count == 320);
    assert!(worst < 0.05, "worst | |grad|-1 | = {worst}");
}

#[test]
fn sphere_mesh_is_watertight_and_accurate() {
    let h = 0.25f32;
    let r = 10.0f32;
    let g = sphere_grid(h, r);
    let mesh = g.extract_mesh();
    assert!(!mesh.triangles.is_empty());
    assert!(mesh.is_watertight(), "sphere mesh is not watertight");

    let exact_v = 4.0 / 3.0 * PI * r * r * r;
    let exact_a = 4.0 * PI * r * r;
    let v = mesh.volume();
    let a = mesh.surface_area();
    assert!(
        v > 0.0,
        "mesh orientation is inverted (negative volume {v})"
    );
    assert!(
        rel_err(v, exact_v) < 0.003,
        "volume {v} vs exact {exact_v} (rel {})",
        rel_err(v, exact_v)
    );
    assert!(
        rel_err(a, exact_a) < 0.003,
        "area {a} vs exact {exact_a} (rel {})",
        rel_err(a, exact_a)
    );

    let b = mesh.bounds().unwrap();
    for axis in [b.min.x, b.min.y, b.min.z] {
        assert!((axis + r).abs() < 0.1, "min bound {axis} too far from -{r}");
    }
    for axis in [b.max.x, b.max.y, b.max.z] {
        assert!((axis - r).abs() < 0.1, "max bound {axis} too far from {r}");
    }
}

#[test]
fn capsule_mesh_metrics() {
    let h = 0.25f32;
    let r = 5.0f32;
    let len = 20.0f32;
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::capsule(
        Vec3::new(0.0, 0.0, -len * 0.5),
        Vec3::new(0.0, 0.0, len * 0.5),
        r,
    ));
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "capsule mesh is not watertight");

    let exact_v = PI * r * r * len + 4.0 / 3.0 * PI * r * r * r;
    let exact_a = 2.0 * PI * r * len + 4.0 * PI * r * r;
    let v = mesh.volume();
    let a = mesh.surface_area();
    assert!(v > 0.0);
    assert!(
        rel_err(v, exact_v) < 0.005,
        "capsule volume {v} vs {exact_v} (rel {})",
        rel_err(v, exact_v)
    );
    assert!(
        rel_err(a, exact_a) < 0.005,
        "capsule area {a} vs {exact_a} (rel {})",
        rel_err(a, exact_a)
    );

    // Probe along the axis: inside until z = len/2 + r.
    let inside = g.sample(Vec3::new(0.0, 0.0, len * 0.5 + r - 1.0));
    let outside = g.sample(Vec3::new(0.0, 0.0, len * 0.5 + r + 1.0));
    assert!(inside < 0.0, "probe inside capsule: {inside}");
    assert!(outside > 0.0, "probe outside capsule: {outside}");
}

#[test]
fn box_mesh_metrics() {
    let h = 0.25f32;
    let he = Vec3::new(8.0, 5.0, 3.0);
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::boxy(Vec3::ZERO, he));
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "box mesh is not watertight");

    let exact_v = 8.0 * he.x * he.y * he.z;
    let exact_a = 8.0 * (he.x * he.y + he.x * he.z + he.y * he.z);
    let v = mesh.volume();
    let a = mesh.surface_area();
    assert!(v > 0.0);
    assert!(
        rel_err(v, exact_v) < 0.02,
        "box volume {v} vs {exact_v} (rel {})",
        rel_err(v, exact_v)
    );
    assert!(
        rel_err(a, exact_a) < 0.02,
        "box area {a} vs {exact_a} (rel {})",
        rel_err(a, exact_a)
    );
}

#[test]
fn ellipsoid_zero_set_and_volume() {
    let h = 0.25f32;
    let radii = Vec3::new(10.0, 6.0, 4.0);
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::ellipsoid(Vec3::ZERO, radii));
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "ellipsoid mesh is not watertight");

    // All vertices should sit near the analytic ellipsoid surface.
    let mut worst = 0.0f32;
    for p in &mesh.positions {
        let q = *p / radii;
        let value = q.length() - 1.0;
        worst = worst.max(value.abs());
    }
    assert!(worst < 0.03, "ellipsoid surface mismatch {worst}");

    let exact_v = 4.0 / 3.0 * PI * radii.x * radii.y * radii.z;
    let v = mesh.volume();
    assert!(v > 0.0);
    assert!(
        rel_err(v, exact_v) < 0.01,
        "ellipsoid volume {v} vs {exact_v} (rel {})",
        rel_err(v, exact_v)
    );
}

#[test]
fn deterministic_rebuild_and_mesh() {
    let h = 0.25f32;
    let build = || {
        let mut g = Grid::new(h, 4.0);
        g.add_primitive(&Primitive::sphere(Vec3::new(1.0, -2.0, 0.5), 7.0));
        g.add_primitive(&Primitive::capsule(
            Vec3::new(-5.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            2.5,
        ));
        g
    };
    let g1 = build();
    let g2 = build();
    assert_eq!(g1.stats(), g2.stats());
    let m1 = g1.extract_mesh();
    let m2 = g2.extract_mesh();
    assert_eq!(
        m1.positions, m2.positions,
        "vertex positions differ between runs"
    );
    assert_eq!(m1.triangles, m2.triangles, "triangles differ between runs");
    assert!(m1.is_watertight());
    assert!(m1.volume() > 0.0);
}

#[test]
fn union_of_two_spheres_has_expected_volume_bounds() {
    // Two disjoint spheres: volume is the sum of the parts.
    let h = 0.25f32;
    let r = 4.0f32;
    let mut g = Grid::new(h, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(-8.0, 0.0, 0.0), r));
    g.add_primitive(&Primitive::sphere(Vec3::new(8.0, 0.0, 0.0), r));
    let mesh = g.extract_mesh();
    // Disjoint closed surfaces in one mesh: every edge appears twice, so it is still edge-watertight.
    assert!(mesh.is_watertight());
    let exact_v = 2.0 * 4.0 / 3.0 * PI * r * r * r;
    assert!(
        rel_err(mesh.volume(), exact_v) < 0.005,
        "volume {} vs {}",
        mesh.volume(),
        exact_v
    );
}

#[test]
fn prism_triangle_sdf_aabb_and_mesh_volume() {
    // Triangle in XZ: base 20, height 10 (area 100), half depth 3 along Y.
    let tri = vec![[-10.0f32, -5.0], [10.0, -5.0], [0.0, 5.0]];
    let prim = Primitive::prism(Vec3::ZERO, tri.clone(), 3.0);
    let bb = prim.aabb();
    assert_eq!(bb.min, Vec3::new(-10.0, -3.0, -5.0));
    assert_eq!(bb.max, Vec3::new(10.0, 3.0, 5.0));

    // Exact signs and distances: inside the triangle and within the slab.
    // At (0, y, 0) the nearest side edge is at distance 100/sqrt(200) = 7.071;
    // depth to the cap is 3 - y.
    assert!((prim.sdf(Vec3::new(0.0, 0.0, 0.0)) + 3.0).abs() < 1e-4);
    assert!((prim.sdf(Vec3::new(0.0, 2.0, 0.0)) + 1.0).abs() < 1e-4);
    // At z=2 the nearest triangle edge is 3/sqrt(2) = 2.1213 from the axis -> edge limited.
    assert!((prim.sdf(Vec3::new(0.0, 0.0, 2.0)) + 2.12132).abs() < 1e-3);
    // At z=4.5 the triangle edge is 0.5/sqrt(2) = 0.3536 from the axis -> edge limited.
    assert!((prim.sdf(Vec3::new(0.0, 0.0, 4.5)) + 0.35355).abs() < 1e-3);
    assert!((prim.sdf(Vec3::new(0.0, 4.0, 0.0)) - 1.0).abs() < 1e-4);
    assert!((prim.sdf(Vec3::new(0.0, 0.0, 8.0)) - 3.0).abs() < 1e-3);
    assert!(prim.sdf(Vec3::new(12.0, 0.0, 0.0)) > 0.0);
    assert!(prim.sdf(Vec3::new(0.0, 0.0, 6.0)) > 0.0);

    // Winding does not matter: the reversed triangle gives the same field.
    let rev = Primitive::prism(
        Vec3::ZERO,
        vec![[0.0, 5.0], [10.0, -5.0], [-10.0, -5.0]],
        3.0,
    );
    for p in [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(3.0, 2.5, 1.0),
        Vec3::new(0.0, 0.0, 8.0),
        Vec3::new(-14.0, 0.0, 0.0),
    ] {
        assert!(
            (prim.sdf(p) - rev.sdf(p)).abs() < 1e-5,
            "winding mismatch at {p:?}"
        );
    }

    // Mesh: watertight and volume = area * depth = 100 * 6 = 600.
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&prim);
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "prism mesh is not watertight");
    let vol = mesh.volume();
    assert!(
        (vol - 600.0).abs() / 600.0 < 0.02,
        "prism volume {vol} vs 600"
    );
}

#[test]
fn cone_sdf_aabb_and_mesh_volume() {
    // Right circular cone: base disk radius 5 at z=0, apex at z=12.
    // Height 12, half-angle sine = 5/13.
    let prim = Primitive::cone(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 12.0), 5.0);
    let mid_d = 6.0 * 5.0 / 13.0; // lateral distance from the axis at mid-height
    assert!((prim.sdf(Vec3::new(0.0, 0.0, 6.0)) + mid_d).abs() < 1e-3);
    assert!(
        prim.sdf(Vec3::new(0.0, 0.0, 0.0)).abs() < 1e-4,
        "base centre is on the surface"
    );
    assert!(
        (prim.sdf(Vec3::new(0.0, 0.0, 1.0)) + 1.0).abs() < 1e-3,
        "inside: 1 mm above the base"
    );
    assert!(
        (prim.sdf(Vec3::new(0.0, 0.0, -1.0)) - 1.0).abs() < 1e-3,
        "below the base"
    );
    assert!(
        (prim.sdf(Vec3::new(6.0, 0.0, 0.0)) - 1.0).abs() < 1e-3,
        "1 mm outside the base rim"
    );
    assert!(
        (prim.sdf(Vec3::new(0.0, 0.0, 13.0)) - 1.0).abs() < 1e-3,
        "above the apex"
    );
    assert!(
        (prim.sdf(Vec3::new(0.0, 6.0, 0.0)) - 1.0).abs() < 1e-3,
        "1 mm outside the base disk in +Y"
    );
    assert!(
        prim.sdf(Vec3::new(0.0, 4.0, 0.0)).abs() < 1e-4,
        "inside the base disk lies on the flat base"
    );
    // aabb is conservative and covers the base disk and the apex.
    let bb = prim.aabb();
    assert!(bb.min.x <= -5.0 && bb.max.x >= 5.0 && bb.min.z <= 0.0 && bb.max.z >= 12.0);

    // Mirroring: the cone pointing down gives the mirrored field.
    let down = Primitive::cone(Vec3::new(0.0, 0.0, 12.0), Vec3::new(0.0, 0.0, 0.0), 5.0);
    for p in [
        Vec3::new(0.0, 0.0, 6.0),
        Vec3::new(1.0, 0.5, 3.0),
        Vec3::new(7.0, 0.0, 2.0),
    ] {
        let m = Vec3::new(p.x, p.y, 12.0 - p.z);
        assert!(
            (prim.sdf(m) - down.sdf(p)).abs() < 1e-4,
            "mirror mismatch at {p:?}"
        );
    }

    // Oblique axis (45° in XZ): distance depends only on the distance from the axis.
    let obl = Primitive::cone(Vec3::new(0.0, 0.0, 0.0), Vec3::new(8.0, 0.0, 8.0), 3.0);
    let full_h = (8.0f32 * 8.0 * 2.0).sqrt(); // 11.314
    // Distance from the axis midpoint to the lateral surface: (H/2) * sin(half-angle).
    let mid_lat = 0.5 * full_h * 3.0 / (9.0f32 + full_h * full_h).sqrt();
    assert!((obl.sdf(Vec3::new(4.0, 0.0, 4.0)) + mid_lat).abs() < 1e-3);
    assert!((obl.sdf(Vec3::new(4.0, 1.0, 4.0)) - obl.sdf(Vec3::new(4.0, -1.0, 4.0))).abs() < 1e-4);
    // At mid-height the cone radius is r/2 = 1.5: |y| = 1 is inside, |y| = 2 is outside.
    assert!(obl.sdf(Vec3::new(4.0, 1.0, 4.0)) < 0.0);
    assert!(obl.sdf(Vec3::new(4.0, 2.0, 4.0)) > 0.0);

    // Mesh: watertight and volume = pi r^2 h / 3 = 100 pi ~ 314.16.
    let mut g = Grid::new(0.2, 4.0);
    g.add_primitive(&prim);
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight(), "cone mesh is not watertight");
    let vol = mesh.volume();
    let exact = PI * 25.0 * 12.0 / 3.0;
    assert!(
        (vol - exact).abs() / exact < 0.03,
        "cone volume {vol} vs {exact}"
    );
}

#[test]
fn rounded_box_sdf_and_volume() {
    // Box half extents (10, 6, 4), rounding 2: inner half (8, 4, 2) + radius 2.
    let prim = Primitive::box_rounded(Vec3::ZERO, Vec3::new(10.0, 6.0, 4.0), 2.0, Vec3::ZERO);
    // Face centres stay on the surface.
    assert!(prim.sdf(Vec3::new(10.0, 0.0, 0.0)).abs() < 1e-4);
    assert!(prim.sdf(Vec3::new(0.0, 6.0, 0.0)).abs() < 1e-4);
    assert!(prim.sdf(Vec3::new(0.0, 0.0, 4.0)).abs() < 1e-4);
    // The sharp corner (10, 6, 4) is cut: the nearest rounded corner centre is
    // (8, 4, 2), distance sqrt(12) = 3.464, minus 2 = +1.464.
    let corner = Vec3::new(10.0, 6.0, 4.0);
    assert!((prim.sdf(corner) - (12.0f32.sqrt() - 2.0)).abs() < 1e-3);
    // Inside along the diagonal.
    assert!(prim.sdf(Vec3::new(8.5, 4.5, 2.5)) < 0.0);
    // Rounding is clamped to the smallest half extent: a 2 mm thin plate with
    // round = 5 becomes a capsule-like slab of half thickness 2.
    let plate = Primitive::box_rounded(Vec3::ZERO, Vec3::new(8.0, 8.0, 2.0), 5.0, Vec3::ZERO);
    assert!(plate.sdf(Vec3::new(0.0, 0.0, 2.0)).abs() < 1e-4);
    // Volume of the rounded box: box - corner/edge cuts, between the inner box
    // (16*8*4 = 512) and the full box (20*12*8 = 1920).
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&prim);
    let mesh = g.extract_mesh();
    assert!(mesh.is_watertight());
    let vol = mesh.volume();
    assert!(vol > 512.0 && vol < 1920.0, "rounded box volume {vol}");
    // Sharp box vs rounded: rounding removes material.
    let mut gs = Grid::new(0.25, 4.0);
    gs.add_primitive(&Primitive::boxy(Vec3::ZERO, Vec3::new(10.0, 6.0, 4.0)));
    let vs = gs.extract_mesh().volume();
    assert!(
        vs - vol > 20.0 && vs - vol < 300.0,
        "sharp {vs} vs rounded {vol}"
    );
    // The clamped corner (8, 8, 2) is cut: nearest inner corner (6, 6, 0),
    // distance sqrt(12) = 3.464, minus radius 2 = +1.464.
    assert!((plate.sdf(Vec3::new(8.0, 8.0, 2.0)) - (12.0f32.sqrt() - 2.0)).abs() < 1e-3);
}
