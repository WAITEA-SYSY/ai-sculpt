//! Correctness of the per-revision derived-data cache: results must equal the
//! uncached computations, across branches, checkouts and rollbacks, and the
//! LRU window must stay bounded.

use std::sync::Arc;

use glam::Vec3;
use sculpt_ops::{Document, MAX_CACHED_REVS};
use sculpt_sdf::{Grid, Primitive};

fn add_sphere(doc: &mut Document, center: Vec3, radius: f32) -> u32 {
    let mut g: Grid = doc.grid().clone();
    g.add_primitive(&Primitive::sphere(center, radius));
    doc.commit("add_primitive", format!("sphere r={radius}"), g)
}

#[test]
fn cached_metrics_match_direct_computations() {
    let mut doc = Document::new(2.0, 4.0);
    add_sphere(&mut doc, Vec3::new(0.0, 0.0, 0.0), 20.0);
    add_sphere(&mut doc, Vec3::new(30.0, 0.0, 0.0), 10.0);

    for rev in [0u32, 1, 2] {
        doc.checkout(rev).unwrap();
        let grid = doc.grid();

        // First call fills the cache, second call must return the same data.
        for _ in 0..2 {
            assert_eq!(doc.mass_props(), sculpt_measure::mass_props(grid));
            assert_eq!(*doc.components(), sculpt_measure::components(grid));
            assert_eq!(doc.symmetry(0), sculpt_measure::symmetry_error(grid, 0));
            assert_eq!(doc.symmetry(1), sculpt_measure::symmetry_error(grid, 1));
            // Different sample counts are memoised separately.
            let thick = sculpt_measure::thickness_report(grid, None, 1.0, Some(64));
            assert_eq!(doc.thickness_report(1.0, Some(64)), thick);
            assert_eq!(
                doc.thickness_report(2.0, Some(32)),
                sculpt_measure::thickness_report(grid, None, 2.0, Some(32))
            );
        }
    }

    // Revision diff via cached meshes equals the direct diff.
    for (a, b) in [(0u32, 1u32), (1, 2), (2, 0)] {
        let expected = sculpt_measure::diff_grids(doc.grid_of(a).unwrap(), doc.grid_of(b).unwrap());
        assert_eq!(doc.diff_revs(a, b).unwrap(), expected);
    }
}

#[test]
fn cache_is_reused_across_checkout_rollback_and_branch() {
    let mut doc = Document::new(2.0, 4.0);
    let r1 = add_sphere(&mut doc, Vec3::ZERO, 20.0);
    let mesh_r1 = doc.mesh();
    let mass_r1 = doc.mass_props();
    let comps_r1 = doc.components();

    let r2 = add_sphere(&mut doc, Vec3::new(30.0, 0.0, 0.0), 10.0);
    let mass_r2 = doc.mass_props();
    assert!(mass_r2.volume_mm3 > mass_r1.volume_mm3);

    // Checkout an old revision: its cached mesh is returned as the same
    // allocation, and its metrics stay those of that revision.
    doc.checkout(r1).unwrap();
    assert!(Arc::ptr_eq(&mesh_r1, &doc.mesh()));
    assert_eq!(doc.mass_props(), mass_r1);
    assert_eq!(doc.components(), comps_r1);

    // Rollback appends a new revision sharing r1's grid: it gets its own
    // cache slot but equal metrics, and r1's slot is untouched.
    let r3 = doc.rollback(r1).unwrap();
    assert_ne!(r3, r1);
    assert_eq!(doc.mass_props(), mass_r1);
    assert_eq!(*doc.components(), *comps_r1);
    assert!(Arc::ptr_eq(&mesh_r1, &doc.mesh_of(r1).unwrap()));

    // Branch from r1 with a different edit than r2.
    doc.checkout(r1).unwrap();
    let r4 = add_sphere(&mut doc, Vec3::new(0.0, 30.0, 0.0), 10.0);
    let mass_r4 = doc.mass_props();
    assert!(mass_r4.volume_mm3 > mass_r1.volume_mm3);
    assert!((mass_r4.volume_mm3 - mass_r2.volume_mm3).abs() < 1e-3);

    // Old revisions still report their own values.
    assert_eq!(doc.mass_props_of(r1).unwrap(), mass_r1);
    assert_eq!(doc.mass_props_of(r2).unwrap(), mass_r2);
    assert_eq!(doc.mass_props_of(r4).unwrap(), mass_r4);
    assert_eq!(doc.revision(r3).unwrap().grid.h, 2.0);
}

#[test]
fn cache_window_is_bounded_lru() {
    let mut doc = Document::new(4.0, 4.0);
    let mut revs = vec![doc.current_id()];
    for i in 0..(MAX_CACHED_REVS + 4) {
        let a = i as f32 * 1.1;
        let rev = add_sphere(
            &mut doc,
            Vec3::new(20.0 * a.cos(), 20.0 * a.sin(), 0.0),
            6.0,
        );
        revs.push(rev);
    }
    // Touch every revision: only the most recent MAX_CACHED_REVS stay cached.
    for &rev in &revs {
        let mesh = doc.mesh_of(rev).unwrap();
        assert_eq!(mesh.positions.is_empty(), rev == 0);
    }
    let st = doc.cache_stats();
    assert_eq!(st.revisions, MAX_CACHED_REVS);
    assert!(st.mesh_bytes > 0);
    assert!(st.misses >= revs.len() as u64);

    // The most recent revision is still a hit and its mesh is reused.
    let last = *revs.last().unwrap();
    let hits_before = doc.cache_stats().hits;
    let m1 = doc.mesh_of(last).unwrap();
    let m2 = doc.mesh_of(last).unwrap();
    assert!(Arc::ptr_eq(&m1, &m2));
    assert_eq!(doc.cache_stats().hits, hits_before + 2);
    assert!(doc.cache_stats().revisions <= MAX_CACHED_REVS);
}
