//! CSG combinations with analytic primitives: union, smooth union, subtract, intersect.

use std::sync::Arc;

use glam::IVec3;
use rayon::prelude::*;

use crate::block::{BS, BS3, BlockKey, local_index};
use crate::edit::BlockOut;
use crate::grid::{Grid, RasterStats, block_range_for_aabb, expand_keys, keys_in_range};
use crate::primitive::Primitive;

/// How a primitive is combined with the existing field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Combine {
    Union,
    SmoothUnion,
    Subtract,
    Intersect,
}

/// Polynomial smooth minimum (iq). `k >= 0` is the blend width in mm.
#[inline]
pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

/// Polynomial smooth maximum: `smax(a, b, k) = -smin(-a, -b, k)`.
#[inline]
pub fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

impl Grid {
    /// Combines the grid with an analytic primitive in the affected ROI.
    ///
    /// * `blend_mm` is the smooth-union blend width (only for `SmoothUnion`),
    ///   clamped to the band width.
    /// * `region` is the region id assigned to newly created geometry (0 = body).
    ///
    /// ROI rules (only blocks that can actually change are touched):
    /// * union / smooth union: occupied blocks plus blocks on or inside the
    ///   primitive (`d <= reach`, where `reach` covers the block half-diagonal,
    ///   the band and the blend);
    /// * subtract: occupied blocks within the primitive AABB plus band;
    /// * intersect: the primitive range plus all occupied blocks.
    ///
    /// Plain union / subtract / intersect are built from `min` / `max` of exact
    /// signed distance fields, which stays a valid distance field (unit gradient
    /// away from the creases), so those are not redistanced: the analytic values
    /// keep their full precision. A smooth union (`blend_mm > 0`) breaks the
    /// eikonal property, so the changed blocks (plus one layer of neighbours)
    /// are redistanced afterwards. Untouched blocks keep their `Arc`.
    pub fn combine_primitive(
        &mut self,
        prim: &Primitive,
        combine: Combine,
        blend_mm: f32,
        region: u16,
    ) -> RasterStats {
        let h = self.h;
        let bm = self.band_mm();
        let k = if combine == Combine::SmoothUnion {
            blend_mm.clamp(0.0, bm)
        } else {
            0.0
        };

        let aabb = prim.aabb().expand(bm + k + h + h);
        let (kmin, kmax) = block_range_for_aabb(aabb, h);
        self.ensure_bounds(kmin, kmax);

        let half_diag = (BS as f32) * h * 0.5 * 3.0_f32.sqrt();
        let reach = half_diag * prim.lipschitz() + bm + k + 2.0 * h;

        let is_occupied = |key: &BlockKey| self.blocks.contains_key(key) || self.solid.get(*key);
        let mut keys: Vec<BlockKey> = Vec::new();
        match combine {
            Combine::Union | Combine::SmoothUnion => {
                for key in keys_in_range(kmin, kmax) {
                    if is_occupied(&key) {
                        keys.push(key);
                    } else {
                        let center = (key.origin_cell().as_vec3() + 7.5) * h;
                        if prim.sdf(center) <= reach {
                            keys.push(key);
                        }
                    }
                }
            }
            Combine::Subtract => {
                for key in keys_in_range(kmin, kmax) {
                    if is_occupied(&key) {
                        keys.push(key);
                    }
                }
            }
            Combine::Intersect => {
                keys = keys_in_range(kmin, kmax);
                for key in self.occupied_keys() {
                    if !keys.contains(&key) {
                        keys.push(key);
                    }
                }
                keys.sort_unstable();
                keys.dedup();
            }
        }

        let this: &Grid = self;
        // Compute new lattice values for every ROI block in parallel.
        let computed: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_band = this.blocks.get(&key);
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let old = this.sample_cell(c);
                            let d = prim.sdf(c.as_vec3() * h);
                            out.vals[idx] = match combine {
                                Combine::Union => old.min(d),
                                Combine::SmoothUnion => smin(old, d, k),
                                Combine::Subtract => old.max(-d),
                                Combine::Intersect => old.max(d),
                            };
                        }
                    }
                }
                out.labels = match old_band.and_then(|b| b.labels.as_ref()) {
                    Some(l) => Some(l.clone()),
                    None if region != 0 => Some(Box::new([region; BS3])),
                    None => None,
                };
                out
            })
            .collect();

        // Commit in deterministic key order and track which blocks actually changed.
        let mut changed_keys: Vec<BlockKey> = Vec::new();
        let mut changed_blocks = 0usize;
        for r in computed {
            let key = r.key;
            let before_arc = self.blocks.get(&key).cloned();
            let before_solid = self.solid.get(key);
            let before_region = self.solid_region.get(&key).copied().unwrap_or(0);
            let region_hint = if before_solid {
                before_region
            } else {
                r.region
            };
            self.classify_block(key, &r.vals, r.labels.as_deref(), region_hint);
            let after_band = self.blocks.get(&key).cloned();
            let after_solid = self.solid.get(key);
            let after_region = self.solid_region.get(&key).copied().unwrap_or(0);
            let changed = match (&before_arc, &after_band) {
                (Some(a), Some(b)) => !Arc::ptr_eq(a, b) && a.as_ref() != b.as_ref(),
                (None, None) => before_solid != after_solid || before_region != after_region,
                _ => true,
            };
            if changed {
                changed_blocks += 1;
                changed_keys.push(key);
            } else if let Some(arc) = before_arc {
                // Restore the original Arc so untouched data stays shared.
                self.blocks_mut().insert(key, arc);
            }
        }

        // A smooth union loses the unit-gradient property inside the blend zone;
        // repair the distance field in the changed blocks and their neighbours.
        if combine == Combine::SmoothUnion && k > 0.0 && !changed_keys.is_empty() {
            let roi = expand_keys(&changed_keys, 1);
            self.redistance_blocks(&roi);
        }

        RasterStats {
            band_blocks: self.blocks.len(),
            solid_blocks: self.solid.count_ones(),
            changed_blocks,
            cells_evaluated: (keys.len() * BS3) as u64,
        }
    }
}
