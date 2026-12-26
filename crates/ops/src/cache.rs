//! Per-revision cache of derived geometry and metrics.
//!
//! Revisions are append-only: a [`RevId`](crate::RevId) always names the same
//! immutable [`Grid`], so everything derived from a grid (the Dual Contouring
//! mesh, its [`SurfaceIndex`], mass properties, connected components, symmetry
//! and thickness reports) can be memoised by revision id with no invalidation
//! logic at all: rollback, checkout and branching only move the head or append
//! new ids.
//!
//! The cache keeps a small LRU window of revisions ([`MAX_CACHED_REVS`]) so
//! memory stays bounded while the working set (current revision, its parent,
//! recently checked-out revisions) stays hot.

use std::cell::RefCell;
use std::sync::Arc;

use sculpt_measure::{
    Component, MassProps, SurfaceIndex, SymmetryReport, ThicknessReport, components,
    diff_grids_with, mass_props_with_mesh, symmetry_error, thickness_report_with_mesh,
};
use sculpt_sdf::{Grid, Mesh};

use crate::{Document, OpsError, RevId};

/// Revisions kept in the cache window; the least recently used one is evicted
/// when a seventh revision is touched.
pub const MAX_CACHED_REVS: usize = 6;

/// Thickness reports memoised per revision (keyed by `samples` and `min_mm`).
const MAX_THICKNESS_ENTRIES: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
struct ThicknessKey {
    samples: Option<usize>,
    min_bits: u32,
}

impl ThicknessKey {
    fn new(min_mm: f32, samples: Option<usize>) -> Self {
        Self {
            samples,
            min_bits: min_mm.to_bits(),
        }
    }
}

/// Derived data of one revision. Every field is filled lazily on first use.
#[derive(Default)]
struct RevSlot {
    mesh: Option<Arc<Mesh>>,
    index: Option<Arc<SurfaceIndex>>,
    mass: Option<MassProps>,
    components: Option<Arc<Vec<Component>>>,
    symmetry: [Option<SymmetryReport>; 3],
    thickness: Vec<(ThicknessKey, ThicknessReport)>,
    last_used: u64,
}

/// Counters describing cache activity (for diagnostics and benchmarks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Requests that found an existing slot for the revision.
    pub hits: u64,
    /// Requests that had to open a new slot.
    pub misses: u64,
    /// Number of revisions currently held.
    pub revisions: usize,
    /// Approximate size of the cached meshes (positions + triangles).
    pub mesh_bytes: usize,
}

#[derive(Default)]
pub(crate) struct RevCache {
    slots: Vec<(RevId, RevSlot)>,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl RevCache {
    /// Returns the slot of `rev`, opening it (and evicting the least recently
    /// used slot when the window is full) if it does not exist yet.
    fn slot(&mut self, rev: RevId) -> &mut RevSlot {
        self.tick += 1;
        let tick = self.tick;
        if let Some(pos) = self.slots.iter().position(|(r, _)| *r == rev) {
            self.hits += 1;
            let slot = &mut self.slots[pos].1;
            slot.last_used = tick;
            return slot;
        }
        self.misses += 1;
        if self.slots.len() >= MAX_CACHED_REVS
            && let Some(i) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, s))| s.last_used)
                .map(|(i, _)| i)
        {
            self.slots.swap_remove(i);
        }
        self.slots.push((
            rev,
            RevSlot {
                last_used: tick,
                ..Default::default()
            },
        ));
        &mut self.slots.last_mut().expect("slot was just pushed").1
    }

    fn stats(&self) -> CacheStats {
        let mesh_bytes = self
            .slots
            .iter()
            .filter_map(|(_, s)| s.mesh.as_ref())
            .map(|m| {
                m.positions.len() * std::mem::size_of::<glam::Vec3>()
                    + m.triangles.len() * 3 * std::mem::size_of::<u32>()
            })
            .sum();
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            revisions: self.slots.len(),
            mesh_bytes,
        }
    }
}

/// Fetches (or computes and stores) the mesh of `grid` inside `slot`.
fn slot_mesh(slot: &mut RevSlot, grid: &Grid) -> Arc<Mesh> {
    if let Some(m) = &slot.mesh {
        return m.clone();
    }
    let mesh = Arc::new(grid.extract_mesh());
    slot.mesh = Some(mesh.clone());
    mesh
}

impl Document {
    fn grid_by_id(&self, rev: RevId) -> Result<&Grid, OpsError> {
        Ok(&self.revision(rev)?.grid)
    }

    /// Dual Contouring mesh of revision `rev`.
    pub fn mesh_of(&self, rev: RevId) -> Result<Arc<Mesh>, OpsError> {
        let grid = self.grid_by_id(rev)?;
        let mut cache = self.cache.borrow_mut();
        let slot = cache.slot(rev);
        Ok(slot_mesh(slot, grid))
    }

    /// Dual Contouring mesh of the current revision.
    pub fn mesh(&self) -> Arc<Mesh> {
        self.mesh_of(self.current_id())
            .expect("current revision always exists")
    }

    /// Spatial index over the mesh of revision `rev` (rebuilt only once per
    /// cached revision).
    pub fn surface_index_of(&self, rev: RevId) -> Result<Arc<SurfaceIndex>, OpsError> {
        let grid = self.grid_by_id(rev)?;
        let cell = 4.0 * grid.h;
        let mut cache = self.cache.borrow_mut();
        let slot = cache.slot(rev);
        if let Some(idx) = &slot.index {
            return Ok(idx.clone());
        }
        let mesh = slot_mesh(slot, grid);
        let index = Arc::new(SurfaceIndex::new(&mesh, cell));
        slot.index = Some(index.clone());
        Ok(index)
    }

    /// Spatial index over the current revision's mesh.
    pub fn surface_index(&self) -> Arc<SurfaceIndex> {
        self.surface_index_of(self.current_id())
            .expect("current revision always exists")
    }

    /// Mass properties of revision `rev` (cell integrals plus mesh area and
    /// bounds).
    pub fn mass_props_of(&self, rev: RevId) -> Result<MassProps, OpsError> {
        let grid = self.grid_by_id(rev)?;
        let mut cache = self.cache.borrow_mut();
        let slot = cache.slot(rev);
        if let Some(mp) = slot.mass {
            return Ok(mp);
        }
        let mesh = slot_mesh(slot, grid);
        let mp = mass_props_with_mesh(grid, &mesh);
        slot.mass = Some(mp);
        Ok(mp)
    }

    /// Mass properties of the current revision.
    pub fn mass_props(&self) -> MassProps {
        self.mass_props_of(self.current_id())
            .expect("current revision always exists")
    }

    /// Connected solid components of revision `rev` (largest first).
    pub fn components_of(&self, rev: RevId) -> Result<Arc<Vec<Component>>, OpsError> {
        let grid = self.grid_by_id(rev)?;
        let mut cache = self.cache.borrow_mut();
        let slot = cache.slot(rev);
        if let Some(c) = &slot.components {
            return Ok(c.clone());
        }
        let comps = Arc::new(components(grid));
        slot.components = Some(comps.clone());
        Ok(comps)
    }

    /// Connected solid components of the current revision.
    pub fn components(&self) -> Arc<Vec<Component>> {
        self.components_of(self.current_id())
            .expect("current revision always exists")
    }

    /// Mirror-symmetry report of revision `rev` across `coord[axis] = 0`.
    pub fn symmetry_of(&self, rev: RevId, axis: usize) -> Result<SymmetryReport, OpsError> {
        assert!(axis < 3, "axis must be 0, 1 or 2");
        let grid = self.grid_by_id(rev)?;
        let mut cache = self.cache.borrow_mut();
        let slot = cache.slot(rev);
        if let Some(r) = slot.symmetry[axis] {
            return Ok(r);
        }
        let r = symmetry_error(grid, axis);
        slot.symmetry[axis] = Some(r);
        Ok(r)
    }

    /// Mirror-symmetry report of the current revision across `coord[axis] = 0`.
    pub fn symmetry(&self, axis: usize) -> SymmetryReport {
        self.symmetry_of(self.current_id(), axis)
            .expect("current revision always exists")
    }

    /// Thickness report of revision `rev` over the whole model, memoised by
    /// `(min_mm, samples)`. Reports with a selector are not cached (the report
    /// handler calls `sculpt_measure::thickness_report_with_mesh` directly).
    pub fn thickness_report_of(
        &self,
        rev: RevId,
        min_mm: f32,
        samples: Option<usize>,
    ) -> Result<ThicknessReport, OpsError> {
        let grid = self.grid_by_id(rev)?;
        let key = ThicknessKey::new(min_mm, samples);
        let mut cache = self.cache.borrow_mut();
        let slot = cache.slot(rev);
        if let Some((_, r)) = slot.thickness.iter().find(|(k, _)| *k == key) {
            return Ok(*r);
        }
        let mesh = slot_mesh(slot, grid);
        let index = match &slot.index {
            Some(idx) => idx.clone(),
            None => {
                let idx = Arc::new(SurfaceIndex::new(&mesh, 4.0 * grid.h));
                slot.index = Some(idx.clone());
                idx
            }
        };
        let r = thickness_report_with_mesh(grid, &mesh, &index, None, min_mm, samples);
        if slot.thickness.len() >= MAX_THICKNESS_ENTRIES {
            slot.thickness.remove(0);
        }
        slot.thickness.push((key, r));
        Ok(r)
    }

    /// Thickness report of the current revision over the whole model.
    pub fn thickness_report(&self, min_mm: f32, samples: Option<usize>) -> ThicknessReport {
        self.thickness_report_of(self.current_id(), min_mm, samples)
            .expect("current revision always exists")
    }

    /// Compares revisions `a` and `b`, reusing their cached meshes and the
    /// cached surface index of `b`.
    pub fn diff_revs(&self, a: RevId, b: RevId) -> Result<sculpt_measure::DiffSummary, OpsError> {
        let ga = self.grid_by_id(a)?;
        let gb = self.grid_by_id(b)?;
        let mesh_a = self.mesh_of(a)?;
        let index_b = self.surface_index_of(b)?;
        Ok(diff_grids_with(ga, gb, &mesh_a, &index_b))
    }

    /// Snapshot of cache activity so far.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.borrow().stats()
    }
}

/// Interior-mutability handle stored in [`Document`].
pub(crate) type SharedCache = RefCell<RevCache>;
