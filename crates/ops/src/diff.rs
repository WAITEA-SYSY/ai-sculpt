//! Grid and revision diffing: IoU, volume changes, surface distances and the
//! bounds of the blocks that actually changed.

use std::collections::BTreeSet;
use std::sync::Arc;

use glam::{IVec3, Vec3};
use sculpt_measure::{SurfaceIndex, cell_occupancy};
use sculpt_sdf::{Aabb, BS, BS3, BlockKey, Grid};

use crate::{Document, OpsError, RevId};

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

/// Cell-integral volumes (mm³) of A, B, their intersection and their union.
///
/// A cell contributes `clamp(0.5 - phi(center)/h, 0, 1)`: 1 for solid blocks,
/// 0 for empty ones, and the fractional occupancy in band blocks (same
/// integral as `sculpt_measure::mass_props`).
fn volume_parts(a: &Grid, b: &Grid) -> VolumeParts {
    assert!(
        (a.h - b.h).abs() < 1e-6,
        "diff requires both grids to use the same cell size ({} vs {})",
        a.h,
        b.h
    );
    let h3 = (a.h as f64).powi(3);
    let mut keys: BTreeSet<BlockKey> = BTreeSet::new();
    for k in a.occupied_keys() {
        keys.insert(k);
    }
    for k in b.occupied_keys() {
        keys.insert(k);
    }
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
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = o + IVec3::new(lx as i32, ly as i32, lz as i32);
                    let ca = match ab {
                        Some(_) => cell_occupancy(a, c),
                        None if a_solid => 1.0,
                        None => 0.0,
                    };
                    let cb = match bb {
                        Some(_) => cell_occupancy(b, c),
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

/// Lightweight delta (volume, volume change, IoU vs `a`), used on every commit.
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
    let parts = volume_parts(a, b);
    let (changed_blocks, changed_bounds_mm) = changed_region(a, b);
    let mesh_a = a.extract_mesh();
    let mesh_b = b.extract_mesh();
    let mut dists: Vec<f32> = Vec::new();
    if !mesh_a.positions.is_empty() && !mesh_b.triangles.is_empty() {
        let index = SurfaceIndex::new(&mesh_b, 4.0 * b.h);
        dists = mesh_a
            .positions
            .iter()
            .map(|&p| index.nearest_distance(p))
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

/// Compares revision `a` with revision `b` of the same document.
pub fn diff_revs(doc: &Document, a: RevId, b: RevId) -> Result<DiffSummary, OpsError> {
    let ga = doc.grid_of(a)?;
    let gb = doc.grid_of(b)?;
    Ok(diff_grids(ga, gb))
}
