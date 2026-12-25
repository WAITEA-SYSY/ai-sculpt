//! The sparse narrow-band SDF grid.

use std::sync::Arc;

use glam::{IVec3, Vec3};
use rayon::prelude::*;

use crate::block::{
    BS, BS3, BandBlock, BitGrid, BlockKey, CODE_MAX, cell_to_block, decode_code, encode_phi,
    local_coords, local_index,
};
use crate::primitive::{Aabb, Primitive};

/// Result of adding a primitive to the grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasterStats {
    pub band_blocks: usize,
    pub solid_blocks: usize,
    pub changed_blocks: usize,
    pub cells_evaluated: u64,
}

/// Memory / occupancy summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GridStats {
    pub band_blocks: usize,
    pub solid_blocks: usize,
    /// Bytes for band blocks (4096 × i16 each, without labels).
    pub band_bytes: usize,
    /// Bytes for the solid bitset.
    pub solid_bytes: usize,
}

/// Sparse narrow-band signed distance field.
///
/// * `phi(p) < 0` inside, `phi(p) > 0` outside, zero on the surface.
/// * Only blocks intersecting the band `|phi| <= band_cells * h` store data.
/// * Everything beyond the band is represented by the `solid` bitset (inside)
///   or by absence (outside); sampling there returns `±band_mm`.
#[derive(Clone)]
pub struct Grid {
    /// Cell size in millimetres.
    pub h: f32,
    /// Band half-width in cells: values are stored for `|phi| <= band_cells * h`.
    pub band_cells: f32,
    /// Band blocks, keyed by block coordinates.
    pub blocks: im::HashMap<BlockKey, Arc<BandBlock>>,
    /// Blocks completely inside and farther than the band from the surface.
    pub solid: BitGrid,
}

impl Grid {
    pub fn new(h: f32, band_cells: f32) -> Self {
        assert!(h > 0.0, "h must be positive");
        assert!(band_cells >= 1.0, "band must be at least one cell");
        Self {
            h,
            band_cells,
            blocks: im::HashMap::new(),
            solid: BitGrid::empty(),
        }
    }

    /// Band half-width in millimetres.
    pub fn band_mm(&self) -> f32 {
        self.band_cells * self.h
    }

    pub fn stats(&self) -> GridStats {
        let band_bytes = self.blocks.len() * BS3 * size_of::<i16>();
        let total = if self.solid.is_empty() {
            0
        } else {
            self.solid.dims()[0] as usize
                * self.solid.dims()[1] as usize
                * self.solid.dims()[2] as usize
        };
        GridStats {
            band_blocks: self.blocks.len(),
            solid_blocks: self.solid.count_ones(),
            band_bytes,
            solid_bytes: total.div_ceil(8),
        }
    }

    /// Signed distance at a lattice point (in cells), in millimetres.
    /// Outside the band it returns a conservative `±band_mm` with the correct sign.
    #[inline]
    pub fn sample_cell(&self, c: IVec3) -> f32 {
        let key = cell_to_block(c);
        if let Some(block) = self.blocks.get(&key) {
            let [lx, ly, lz] = local_coords(c);
            let code = block.phi[local_index(lx, ly, lz)];
            return decode_code(code, self.band_cells) * self.h;
        }
        if self.solid.get(key) {
            -self.band_mm()
        } else {
            self.band_mm()
        }
    }

    /// Trilinearly interpolated signed distance at a world point (mm).
    pub fn sample(&self, p: Vec3) -> f32 {
        let q = p / self.h;
        let i = q.floor();
        let f = q - i;
        let x0 = i.x as i32;
        let y0 = i.y as i32;
        let z0 = i.z as i32;
        let c = |dx: i32, dy: i32, dz: i32| {
            self.sample_cell(IVec3::new(x0 + dx, y0 + dy, z0 + dz))
        };
        let c00 = c(0, 0, 0) * (1.0 - f.x) + c(1, 0, 0) * f.x;
        let c10 = c(0, 1, 0) * (1.0 - f.x) + c(1, 1, 0) * f.x;
        let c01 = c(0, 0, 1) * (1.0 - f.x) + c(1, 0, 1) * f.x;
        let c11 = c(0, 1, 1) * (1.0 - f.x) + c(1, 1, 1) * f.x;
        let c0 = c00 * (1.0 - f.y) + c10 * f.y;
        let c1 = c01 * (1.0 - f.y) + c11 * f.y;
        c0 * (1.0 - f.z) + c1 * f.z
    }

    /// Central-difference gradient of the sampled field (dimensionless: mm/mm).
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let e = self.h;
        let inv = 0.5 / e;
        let gx = self.sample(p + Vec3::X * e) - self.sample(p - Vec3::X * e);
        let gy = self.sample(p + Vec3::Y * e) - self.sample(p - Vec3::Y * e);
        let gz = self.sample(p + Vec3::Z * e) - self.sample(p - Vec3::Z * e);
        Vec3::new(gx, gy, gz) * inv
    }

    /// Unit outward normal at `p`, if the gradient is non-degenerate.
    pub fn normal_at(&self, p: Vec3) -> Option<Vec3> {
        let g = self.gradient(p);
        let len = g.length();
        if len > 1e-8 { Some(g / len) } else { None }
    }

    /// Union with an analytic primitive. Returns statistics about touched blocks.
    pub fn add_primitive(&mut self, prim: &Primitive) -> RasterStats {
        let h = self.h;
        let band = self.band_cells;
        let bm = self.band_mm();
        let margin = bm + h;
        let aabb = prim.aabb().expand(margin);
        let (kmin, kmax) = block_range_for_aabb(aabb, h);
        self.ensure_block_bounds(kmin, kmax);

        // Deterministic list of candidate block keys.
        let mut keys: Vec<BlockKey> = Vec::new();
        for z in kmin.z..=kmax.z {
            for y in kmin.y..=kmax.y {
                for x in kmin.x..=kmax.x {
                    keys.push(BlockKey::new(x, y, z));
                }
            }
        }
        keys.sort_unstable();

        let lipschitz = prim.lipschitz();
        let half_diag = (BS as f32) * h * 0.5 * 3.0_f32.sqrt();

        enum Update {
            Band(BlockKey, Arc<BandBlock>),
            Solid(BlockKey),
            Empty(BlockKey),
        }
        struct Outcome {
            update: Option<Update>,
            evaluated: bool,
            changed: bool,
        }

        let this: &Grid = self;
        let results: Vec<Outcome> = keys
            .par_iter()
            .map(|&key| {
                let old_band = this.blocks.get(&key);
                let old_solid = this.solid.get(key);
                if old_solid {
                    // Union with a completely-inside block changes nothing.
                    return Outcome {
                        update: None,
                        evaluated: false,
                        changed: false,
                    };
                }

                let origin = key.origin_cell();
                let center =
                    (origin.as_vec3() + Vec3::splat(BS as f32 * 0.5 - 0.5)) * h;
                let dc = prim.sdf(center);
                let reach = half_diag * lipschitz;

                if dc - reach > bm {
                    // Entire block is beyond the band on the outside; union changes nothing.
                    return Outcome {
                        update: None,
                        evaluated: false,
                        changed: false,
                    };
                }
                if dc + reach < -bm {
                    // Entire block is beyond the band on the inside: becomes Solid.
                    let changed = !old_solid || old_band.is_some();
                    return Outcome {
                        update: Some(Update::Solid(key)),
                        evaluated: false,
                        changed,
                    };
                }

                // Dense evaluation of the primitive in this block.
                let mut out: Box<[i16; BS3]> = Box::new([0; BS3]);
                let mut all_pos = true;
                let mut all_neg = true;
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let idx = local_index(lx, ly, lz);
                            let w = (origin.as_vec3()
                                + Vec3::new(lx as f32, ly as f32, lz as f32))
                                * h;
                            let pcode = encode_phi(prim.sdf(w) / h, band);
                            let old_code = match old_band {
                                Some(b) => b.phi[idx],
                                None => CODE_MAX,
                            };
                            let new_code = old_code.min(pcode);
                            out[idx] = new_code;
                            if new_code != CODE_MAX {
                                all_pos = false;
                            }
                            if new_code != -CODE_MAX {
                                all_neg = false;
                            }
                        }
                    }
                }

                if all_pos {
                    let changed = old_band.is_some();
                    Outcome {
                        update: Some(Update::Empty(key)),
                        evaluated: true,
                        changed,
                    }
                } else if all_neg {
                    let changed = old_band.is_some() || !old_solid;
                    Outcome {
                        update: Some(Update::Solid(key)),
                        evaluated: true,
                        changed,
                    }
                } else {
                    let changed = match old_band {
                        Some(b) => b.phi[..] != out[..],
                        None => true,
                    };
                    if changed {
                        Outcome {
                            update: Some(Update::Band(
                                key,
                                Arc::new(BandBlock {
                                    phi: out,
                                    labels: None,
                                }),
                            )),
                            evaluated: true,
                            changed: true,
                        }
                    } else {
                        Outcome {
                            update: None,
                            evaluated: true,
                            changed: false,
                        }
                    }
                }
            })
            .collect();

        let mut stats = RasterStats::default();
        for outcome in results {
            if outcome.evaluated {
                stats.cells_evaluated += BS3 as u64;
            }
            if outcome.changed {
                stats.changed_blocks += 1;
            }
            match outcome.update {
                Some(Update::Band(key, block)) => {
                    self.solid.clear(key);
                    self.blocks.insert(key, block);
                }
                Some(Update::Solid(key)) => {
                    self.blocks.remove(&key);
                    self.solid.set(key);
                }
                Some(Update::Empty(key)) => {
                    self.blocks.remove(&key);
                    self.solid.clear(key);
                }
                None => {}
            }
        }
        stats.band_blocks = self.blocks.len();
        stats.solid_blocks = self.solid.count_ones();
        stats
    }

    fn ensure_block_bounds(&mut self, kmin: BlockKey, kmax: BlockKey) {
        self.solid.ensure_block_range(
            [kmin.x, kmin.y, kmin.z],
            [kmax.x, kmax.y, kmax.z],
        );
    }

    /// Conservative bounding box of all occupied blocks (mm, block-aligned).
    pub fn bounds_mm(&self) -> Option<Aabb> {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let mut any = false;
        let mut include = |k: BlockKey| {
            any = true;
            min[0] = min[0].min(k.x);
            min[1] = min[1].min(k.y);
            min[2] = min[2].min(k.z);
            max[0] = max[0].max(k.x);
            max[1] = max[1].max(k.y);
            max[2] = max[2].max(k.z);
        };
        for &k in self.blocks.keys() {
            include(k);
        }
        for k in self.solid.iter_set() {
            include(k);
        }
        if !any {
            return None;
        }
        let bs = BS as f32 * self.h;
        let lo = Vec3::new(
            min[0] as f32 * bs,
            min[1] as f32 * bs,
            min[2] as f32 * bs,
        );
        let hi = Vec3::new(
            (max[0] + 1) as f32 * bs,
            (max[1] + 1) as f32 * bs,
            (max[2] + 1) as f32 * bs,
        );
        Some(Aabb::new(lo, hi))
    }
}

/// Inclusive block range covering a world-space AABB.
fn block_range_for_aabb(aabb: Aabb, h: f32) -> (BlockKey, BlockKey) {
    let lo = (aabb.min / h).floor().as_ivec3();
    let hi = (aabb.max / h).ceil().as_ivec3();
    let a = cell_to_block(lo);
    let b = cell_to_block(hi);
    (a, b)
}
