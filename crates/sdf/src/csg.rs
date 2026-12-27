//! CSG combinations with analytic primitives: union, smooth union, subtract, intersect.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use glam::IVec3;
use rayon::prelude::*;

use crate::block::{BS, BS3, BlockKey, CODE_MAX, cell_to_block, local_coords, local_index};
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

/// Isolated inside islands up to this many cells are pruned after subtract
/// and intersect: they are sub-voxel slivers of the old surface cut by the
/// primitive rim, never intended geometry.
const SPECK_MAX_CELLS: usize = 3;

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
    /// * `blend_mm` is the smooth blend width for `SmoothUnion` and `Subtract`
    ///   (smooth subtraction rounds the cut rim), clamped to the band width.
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
    /// keep their full precision. A smooth union or smooth subtraction
    /// (`blend_mm > 0`) breaks the eikonal property, so the changed blocks
    /// (plus one layer of neighbours) are redistanced afterwards. Untouched
    /// blocks keep their `Arc`.
    pub fn combine_primitive(
        &mut self,
        prim: &Primitive,
        combine: Combine,
        blend_mm: f32,
        region: u16,
    ) -> RasterStats {
        let h = self.h;
        let bm = self.band_mm();
        let k = if matches!(combine, Combine::SmoothUnion | Combine::Subtract) {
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
                // Region labels: for union every cell inside the added
                // primitive carries the region id, for smooth union also the
                // fillet material the blend creates between the operands, for
                // subtract the cells cut by the primitive (the new cavity
                // surface), for intersect the cells kept by it. Other inside
                // cells keep their old labels, outside cells are cleared.
                // Solid blocks have no per-cell map: all their cells belong to
                // `old_region`, so that region is seeded for cells that stay
                // inside (otherwise a union into a solid block would relabel it
                // as body 0 by majority vote).
                let solid_before = old_band.is_none();
                let mut labels: Option<Box<[u16; BS3]>> =
                    old_band.and_then(|b| b.labels.as_ref()).cloned();
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let old = this.sample_cell(c);
                            let d = prim.sdf(c.as_vec3() * h);
                            let new_val = match combine {
                                Combine::Union => old.min(d),
                                Combine::SmoothUnion => smin(old, d, k),
                                Combine::Subtract => {
                                    if k > 0.0 {
                                        smax(old, -d, k)
                                    } else {
                                        old.max(-d)
                                    }
                                }
                                Combine::Intersect => old.max(d),
                            };
                            out.vals[idx] = new_val;
                            if new_val < 0.0 {
                                let mut label = labels.as_ref().map(|l| l[idx]).unwrap_or(0);
                                if label == 0 && solid_before && old < 0.0 {
                                    label = old_region;
                                }
                                let active = region != 0
                                    && match combine {
                                        // Union: the whole added primitive belongs to the region.
                                        Combine::Union => d < 0.0,
                                        // SmoothUnion: the added primitive and the fillet
                                        // material the blend creates outside both operands
                                        // (and cells where the new primitive dominates).
                                        Combine::SmoothUnion => {
                                            d < 0.0
                                                || (k > 0.0
                                                    && d - old < k
                                                    && (old >= 0.0 || d <= old))
                                        }
                                        Combine::Subtract => -d > old - k,
                                        Combine::Intersect => d > old,
                                    };
                                if active {
                                    label = region;
                                }
                                if label != 0 {
                                    labels.get_or_insert_with(|| Box::new([0u16; BS3]))[idx] =
                                        label;
                                } else if let Some(l) = labels.as_mut() {
                                    // A cell that used to be inside keeps a stale
                                    // label in the cloned map: clear it.
                                    l[idx] = 0;
                                }
                            } else if let Some(l) = labels.as_mut() {
                                // Outside cells have no region.
                                l[idx] = 0;
                            }
                        }
                    }
                }
                // Drop an all-zero label map to keep unlabelled blocks thin.
                out.labels = labels.filter(|l| l.iter().any(|&v| v != 0));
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
        if matches!(combine, Combine::SmoothUnion | Combine::Subtract)
            && k > 0.0
            && !changed_keys.is_empty()
        {
            let roi = expand_keys(&changed_keys, 1);
            self.redistance_blocks(&roi);
        }

        // Subtraction and intersection can leave sub-voxel slivers of the old
        // surface along the cut rim: a lattice cell whose centre still falls in
        // the remaining solid while all of its neighbours are outside becomes a
        // detached one-cell island. Prune such specks (union adds intended
        // geometry, so it is left alone).
        let mut cells_pruned = 0u64;
        if matches!(combine, Combine::Subtract | Combine::Intersect) && !changed_keys.is_empty() {
            let roi = expand_keys(&changed_keys, 1);
            cells_pruned = self.prune_specks(&roi);
        }

        RasterStats {
            band_blocks: self.blocks.len(),
            solid_blocks: self.solid.count_ones(),
            changed_blocks,
            cells_evaluated: (keys.len() * BS3) as u64,
            cells_pruned,
        }
    }

    /// Removes tiny isolated inside islands confined to the band blocks of
    /// `roi`. A component counts as a speck when it has at most
    /// `SPECK_MAX_CELLS` inside cells and touches neither a solid block nor a
    /// band block outside `roi` (which would connect it to the main body).
    /// Returns the number of cleared cells.
    fn prune_specks(&mut self, roi: &[BlockKey]) -> u64 {
        const DIRS: [IVec3; 6] = [
            IVec3::new(1, 0, 0),
            IVec3::new(-1, 0, 0),
            IVec3::new(0, 1, 0),
            IVec3::new(0, -1, 0),
            IVec3::new(0, 0, 1),
            IVec3::new(0, 0, -1),
        ];
        let roi_set: HashSet<BlockKey> = roi.iter().copied().collect();
        let mut visited: HashSet<IVec3> = HashSet::new();
        let mut clear: Vec<IVec3> = Vec::new();
        let mut queue: VecDeque<IVec3> = VecDeque::new();
        let mut comp: Vec<IVec3> = Vec::new();
        for &key in roi {
            let Some(block) = self.blocks.get(&key) else {
                continue;
            };
            let origin = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        if block.phi[local_index(lx, ly, lz)] >= 0 {
                            continue;
                        }
                        let start = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        if !visited.insert(start) {
                            continue;
                        }
                        comp.clear();
                        queue.clear();
                        queue.push_back(start);
                        let mut touches_main = false;
                        while let Some(c) = queue.pop_front() {
                            comp.push(c);
                            for d in DIRS {
                                let n = c + d;
                                let nkey = cell_to_block(n);
                                if let Some(nb) = self.blocks.get(&nkey) {
                                    let [nx, ny, nz] = local_coords(n);
                                    if nb.phi[local_index(nx, ny, nz)] >= 0 {
                                        continue;
                                    }
                                    if !roi_set.contains(&nkey) {
                                        touches_main = true;
                                    } else if visited.insert(n) {
                                        queue.push_back(n);
                                    }
                                } else if self.solid.get(nkey) {
                                    touches_main = true;
                                }
                            }
                        }
                        if !touches_main && comp.len() <= SPECK_MAX_CELLS {
                            clear.extend_from_slice(&comp);
                        }
                    }
                }
            }
        }
        if clear.is_empty() {
            return 0;
        }
        let removed = clear.len() as u64;
        let mut by_block: HashMap<BlockKey, Vec<usize>> = HashMap::new();
        for c in clear {
            let [lx, ly, lz] = local_coords(c);
            by_block
                .entry(cell_to_block(c))
                .or_default()
                .push(local_index(lx, ly, lz));
        }
        for (key, idxs) in by_block {
            let Some(block) = self.blocks.get(&key) else {
                continue;
            };
            let mut nb = (**block).clone();
            for idx in idxs {
                nb.phi[idx] = CODE_MAX;
            }
            if nb.phi.iter().all(|&v| v == CODE_MAX) {
                self.set_empty(key);
            } else {
                self.set_band(key, nb);
            }
        }
        removed
    }
}
