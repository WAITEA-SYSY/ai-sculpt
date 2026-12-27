//! Grid and revision diffing: IoU, volume changes, surface distances and the
//! bounds of the blocks that actually changed.

use std::collections::BTreeSet;
use std::sync::Arc;

use glam::{IVec3, Vec3};
use sculpt_sdf::{Aabb, BS, BS3, BlockKey, Grid, GridView, Mesh};

use crate::surface::SurfaceIndex;

/// Metrics change of a revision relative to its parent (stored in history).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaSummary {
    pub volume_mm3: f32,
    pub volume_delta_mm3: f32,
    /// IoU of the solid occupancy against the parent revision (1 = identical).
    pub iou_prev: f32,
}

/// Result of comparing two grids or revisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffSummary {
    /// IoU of the solid occupancy (cell-integral volume).
    pub iou: f32,
    pub volume_a_mm3: f32,
    pub volume_b_mm3: f32,
    pub volume_delta_mm3: f32,
    /// Distance from the surface of A to the surface of B, mm, sampled at
    /// A's mesh vertices (exact closest-point queries on B's mesh).
    pub mean_surface_mm: f32,
    pub p95_surface_mm: f32,
    pub max_surface_mm: f32,
    pub surface_samples: usize,
    /// Blocks whose content differs between A and B.
    pub changed_blocks: usize,
    /// Union of the AABBs of the changed blocks, `None` if the grids match.
    pub changed_bounds_mm: Option<Aabb>,
}

struct VolumeParts {
    va: f64,
    vb: f64,
    vi: f64,
    vu: f64,
}

impl VolumeParts {
    fn iou(&self) -> f32 {
        if self.vu > 0.0 {
            (self.vi / self.vu) as f32
        } else {
            1.0
        }
    }
}

/// Cell-integral volumes (mmВі) of A, B, their intersection and their union.
///
/// A cell contributes `clamp(0.5 - phi(center)/h, 0, 1)`: 1 for solid blocks,
/// 0 for empty ones, and the fractional occupancy in band blocks (same
/// integral as `sculpt_measure::mass_props`).
fn volume_parts(a: &Grid, b: &Grid) -> VolumeParts {
    if (a.h - b.h).abs() >= 1e-6 {
        // Different cell sizes (e.g. a saved model of another resolution was
        // loaded as a revision): occupancies are not comparable cell by cell,
        // so report both volumes and an undefined IoU (0) instead of panicking.
        let va = grid_volume_mm3(a);
        let vb = grid_volume_mm3(b);
        return VolumeParts {
            va,
            vb,
            vi: 0.0,
            vu: va + vb,
        };
    }
    let h3 = (a.h as f64).powi(3);
    let mut keys: BTreeSet<BlockKey> = BTreeSet::new();
    for k in a.occupied_keys() {
        keys.insert(k);
    }
    for k in b.occupied_keys() {
        keys.insert(k);
    }
    let gva = GridView::new(a);
    let gvb = GridView::new(b);
    let mut acc = [0.0f64; 4]; // A, B, intersection, union in cell units
    for key in keys {
        let ab = a.blocks.get(&key);
        let bb = b.blocks.get(&key);
        let a_solid = ab.is_none() && a.solid.get(key);
        let b_solid = bb.is_none() && b.solid.get(key);
        if ab.is_none() && bb.is_none() {
            // Both blocks are uniform: solid or empty.
            let ca = if a_solid { 1.0 } else { 0.0 };
            let cb = if b_solid { 1.0 } else { 0.0 };
            let n = BS3 as f64;
            acc[0] += n * ca;
            acc[1] += n * cb;
            acc[2] += n * ca.min(cb);
            acc[3] += n * ca.max(cb);
            continue;
        }
        let o = key.origin_cell();
        let ka = ab.map(|_| gva.chunk(key));
        // Fast path: both revisions share the same band block object, so the
        // four sums are all equal to the block's cell-integral volume.
        if let (Some(ba), Some(bbk)) = (ab, bb)
            && Arc::ptr_eq(ba, bbk)
        {
            let ka = ka.as_ref().expect("band block chunk");
            let mut s = 0.0f64;
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = o + IVec3::new(lx as i32, ly as i32, lz as i32);
                        s += ka.cell_occupancy(c) as f64;
                    }
                }
            }
            acc[0] += s;
            acc[1] += s;
            acc[2] += s;
            acc[3] += s;
            continue;
        }
        let kb = bb.map(|_| gvb.chunk(key));
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = o + IVec3::new(lx as i32, ly as i32, lz as i32);
                    let ca = match &ka {
                        Some(k) => k.cell_occupancy(c),
                        None if a_solid => 1.0,
                        None => 0.0,
                    };
                    let cb = match &kb {
                        Some(k) => k.cell_occupancy(c),
                        None if b_solid => 1.0,
                        None => 0.0,
                    };
                    acc[0] += ca as f64;
                    acc[1] += cb as f64;
                    acc[2] += ca.min(cb) as f64;
                    acc[3] += ca.max(cb) as f64;
                }
            }
        }
    }
    VolumeParts {
        va: acc[0] * h3,
        vb: acc[1] * h3,
        vi: acc[2] * h3,
        vu: acc[3] * h3,
    }
}

/// Cell-integral volume (mm³) of one grid: a cell contributes
/// `clamp(0.5 - phi(center)/h, 0, 1)`.
fn grid_volume_mm3(g: &Grid) -> f64 {
    let h3 = (g.h as f64).powi(3);
    let gv = GridView::new(g);
    let mut sum = 0.0f64;
    for key in g.occupied_keys() {
        if g.blocks.contains_key(&key) {
            let k = gv.chunk(key);
            let o = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = o + IVec3::new(lx as i32, ly as i32, lz as i32);
                        sum += k.cell_occupancy(c) as f64;
                    }
                }
            }
        } else if g.solid.get(key) {
            sum += BS3 as f64;
        }
    }
    sum * h3
}

/// Lightweight delta (volume, volume change, IoU vs `a`), used on every commit.
/// Grids of different cell sizes are supported: both volumes are reported and
/// `iou_prev` is 0 (cells are not comparable across resolutions).
pub fn delta_summary(a: &Grid, b: &Grid) -> DeltaSummary {
    let parts = volume_parts(a, b);
    DeltaSummary {
        volume_mm3: parts.vb as f32,
        volume_delta_mm3: (parts.vb - parts.va) as f32,
        iou_prev: parts.iou(),
    }
}

fn block_unchanged(a: &Grid, b: &Grid, key: BlockKey) -> bool {
    match (a.blocks.get(&key), b.blocks.get(&key)) {
        (Some(ba), Some(bb)) => Arc::ptr_eq(ba, bb) || ba.as_ref() == bb.as_ref(),
        (None, None) => {
            a.solid.get(key) == b.solid.get(key)
                && a.solid_region.get(&key).copied().unwrap_or(0)
                    == b.solid_region.get(&key).copied().unwrap_or(0)
        }
        _ => false,
    }
}

/// Number of blocks that differ between `a` and `b` and the union of their
/// AABBs. Identical grids (even as distinct allocations) report `(0, None)`.
pub fn changed_region(a: &Grid, b: &Grid) -> (usize, Option<Aabb>) {
    let mut keys: BTreeSet<BlockKey> = BTreeSet::new();
    for k in a.occupied_keys() {
        keys.insert(k);
    }
    for k in b.occupied_keys() {
        keys.insert(k);
    }
    let bs = BS as f32 * a.h;
    let mut count = 0usize;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for key in keys {
        if block_unchanged(a, b, key) {
            continue;
        }
        count += 1;
        let o = key.origin_cell().as_vec3() * a.h;
        lo = lo.min(o);
        hi = hi.max(o + Vec3::splat(bs));
    }
    if count == 0 {
        (0, None)
    } else {
        (count, Some(Aabb::new(lo, hi)))
    }
}

fn surface_stats(mut d: Vec<f32>) -> (f32, f32, f32) {
    if d.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = d.len();
    let mean = d.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    let p95 = d[((n - 1) as f32 * 0.95) as usize];
    (mean as f32, p95, d[n - 1])
}

/// Compares two grids: IoU, volumes, surface distances A → B, changed blocks.
pub fn diff_grids(a: &Grid, b: &Grid) -> DiffSummary {
    let mesh_a = a.extract_mesh();
    let mesh_b = b.extract_mesh();
    let index_b = SurfaceIndex::new(&mesh_b, 4.0 * b.h);
    diff_grids_with(a, b, &mesh_a, &index_b)
}

/// Same as [`diff_grids`], reusing a precomputed mesh of `a` and a
/// [`SurfaceIndex`] of `b`'s mesh.
pub fn diff_grids_with(a: &Grid, b: &Grid, mesh_a: &Mesh, index_b: &SurfaceIndex) -> DiffSummary {
    let parts = volume_parts(a, b);
    let (changed_blocks, changed_bounds_mm) = changed_region(a, b);
    let mut dists: Vec<f32> = Vec::new();
    if !mesh_a.positions.is_empty() && !index_b.is_empty() {
        dists = mesh_a
            .positions
            .iter()
            .map(|&p| index_b.nearest_distance(p))
            .collect();
    }
    let surface_samples = dists.len();
    let (mean_surface_mm, p95_surface_mm, max_surface_mm) = surface_stats(dists);
    DiffSummary {
        iou: parts.iou(),
        volume_a_mm3: parts.va as f32,
        volume_b_mm3: parts.vb as f32,
        volume_delta_mm3: (parts.vb - parts.va) as f32,
        mean_surface_mm,
        p95_surface_mm,
        max_surface_mm,
        surface_samples,
        changed_blocks,
        changed_bounds_mm,
    }
}
