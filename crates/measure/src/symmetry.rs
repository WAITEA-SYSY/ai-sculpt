//! Mirror-symmetry error across a coordinate plane through the origin.

use std::collections::BTreeSet;

use glam::IVec3;
use sculpt_sdf::block::BS;
use sculpt_sdf::{BlockKey, Grid, GridView};

/// Mirror-symmetry report across the plane `coord[axis] = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetryReport {
    pub axis: usize,
    /// IoU of the solid occupancy with its mirror image.
    pub iou: f32,
    /// Mean and p95 of `|phi(p) - phi(mirror p)|` over band points, mm.
    pub mean_mm: f32,
    pub p95_mm: f32,
    /// Half the symmetric difference volume: material whose mirror is absent.
    pub volume_asym_mm3: f32,
    /// Number of band points used for the field statistics.
    pub band_points: usize,
}

/// Mirror of the *cell centre* across the plane `coord[axis] = 0`: the centre
/// of cell `c` is at `(c + 0.5) h`, its mirror is the centre of `(-c - 1)`.
#[inline]
fn mirror_cell(c: IVec3, axis: usize) -> IVec3 {
    let mut m = c;
    m[axis] = -c[axis] - 1;
    m
}

/// Mirror of a *lattice point* (used for field values sampled at lattice sites).
#[inline]
fn mirror_lattice(c: IVec3, axis: usize) -> IVec3 {
    let mut m = c;
    m[axis] = -c[axis];
    m
}

#[inline]
fn mirror_block_key(k: BlockKey, axis: usize) -> BlockKey {
    match axis {
        0 => BlockKey::new(-k.x - 1, k.y, k.z),
        1 => BlockKey::new(k.x, -k.y - 1, k.z),
        _ => BlockKey::new(k.x, k.y, -k.z - 1),
    }
}

/// Measures how symmetric the model is across the plane `coord[axis] = 0`.
pub fn symmetry_error(grid: &Grid, axis: usize) -> SymmetryReport {
    assert!(axis < 3, "axis must be 0, 1 or 2");
    let h = grid.h;
    let h3 = (h as f64).powi(3);
    let band_mm = grid.band_mm();
    let gv = GridView::new(grid);

    // Occupancy comparison over occupied blocks and their mirror blocks.
    let mut keys: BTreeSet<BlockKey> = BTreeSet::new();
    for k in grid.occupied_keys() {
        keys.insert(k);
        keys.insert(mirror_block_key(k, axis));
    }
    let mut sum_min = 0.0f64;
    let mut sum_max = 0.0f64;
    let mut sum_abs = 0.0f64;
    for key in &keys {
        let origin = key.origin_cell();
        let ka = gv.chunk(*key);
        let kb = gv.chunk(mirror_block_key(*key, axis));
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    let ca = ka.cell_occupancy(c) as f64;
                    let cb = kb.cell_occupancy(mirror_cell(c, axis)) as f64;
                    sum_min += ca.min(cb);
                    sum_max += ca.max(cb);
                    sum_abs += (ca - cb).abs();
                }
            }
        }
    }
    let iou = if sum_max > 0.0 {
        (sum_min / sum_max) as f32
    } else {
        1.0
    };
    let volume_asym_mm3 = (0.5 * sum_abs * h3) as f32;

    // Field difference over band lattice points.
    let lim = 0.75 * band_mm;
    let mut diffs: Vec<f32> = Vec::new();
    let mut block_keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
    block_keys.sort_unstable();
    for key in block_keys {
        let origin = key.origin_cell();
        let chunk = gv.chunk(key);
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    let phi_c = chunk.sample_cell(c);
                    let m = mirror_lattice(c, axis);
                    let phi_m = gv.sample_cell(m);
                    if phi_c.abs() <= lim || phi_m.abs() <= lim {
                        diffs.push((phi_c - phi_m).abs());
                    }
                }
            }
        }
    }
    let band_points = diffs.len();
    let (mean_mm, p95_mm) = if diffs.is_empty() {
        (0.0, 0.0)
    } else {
        diffs.sort_by(f32::total_cmp);
        let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
        let p95 = diffs[((diffs.len() - 1) as f32 * 0.95) as usize];
        (mean as f32, p95)
    };
    SymmetryReport {
        axis,
        iou,
        mean_mm,
        p95_mm,
        volume_asym_mm3,
        band_points,
    }
}
