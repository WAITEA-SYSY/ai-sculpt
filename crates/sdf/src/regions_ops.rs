//! Region assignment, locks and symmetrization.

use std::sync::Arc;

use glam::IVec3;
use rayon::prelude::*;

use crate::SdfError;
use crate::block::{BS, BS3, BandBlock, BlockKey, local_index};
use crate::edit::{BlockOut, EditStats, SelCtx, Selector};
use crate::grid::{Grid, keys_in_range};
use crate::region::region_locked;

impl Grid {
    /// Assigns the region `name` (created under `parent` if needed) to every
    /// lattice cell inside the selector. Returns the number of labelled cells.
    ///
    /// Band blocks are labelled per cell; solid blocks are labelled as a whole
    /// block. Empty blocks are not labelled.
    pub fn assign_region(
        &mut self,
        sel: &Selector,
        name: &str,
        parent: Option<u16>,
    ) -> Result<u64, SdfError> {
        if let Some(parent) = parent
            && parent as usize >= self.regions.len()
        {
            return Err(SdfError::RegionNotFound(format!("#{parent}")));
        }
        let id = self.ensure_region(name, parent);
        let keys = self.selector_blocks(sel, 0.0);
        let ctx = SelCtx {
            sel: sel.clone(),
            falloff_mm: 0.0,
            region_dist: None,
        };
        let occupied: Vec<BlockKey> = keys
            .into_iter()
            .filter(|k| self.blocks.contains_key(k) || self.solid.get(*k))
            .collect();
        let mut labelled = 0u64;

        for key in occupied {
            if let Some(block) = self.blocks.get(&key).cloned() {
                let origin = key.origin_cell();
                let mut labels: Box<[u16; BS3]> = match &block.labels {
                    Some(l) => l.clone(),
                    None => Box::new([0u16; BS3]),
                };
                let mut block_changed = false;
                let mut block_new = 0u64;
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            if ctx.contains(self, c) {
                                let idx = local_index(lx, ly, lz);
                                if labels[idx] != id {
                                    labels[idx] = id;
                                    block_changed = true;
                                }
                                block_new += 1;
                            }
                        }
                    }
                }
                labelled += block_new;
                if block_changed {
                    let new_labels = if labels.iter().any(|&x| x != 0) {
                        Some(labels)
                    } else {
                        None
                    };
                    let new_block = BandBlock {
                        phi: block.phi.clone(),
                        labels: new_labels,
                    };
                    self.blocks_mut().insert(key, Arc::new(new_block));
                }
            } else if self.solid.get(key) {
                // Solid block: label the whole block if any of its cells is selected.
                let origin = key.origin_cell();
                let mut any = false;
                let mut cnt = 0u64;
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            if ctx.contains(self, c) {
                                any = true;
                                cnt += 1;
                            }
                        }
                    }
                }
                if any {
                    let cur = self.solid_region.get(&key).copied().unwrap_or(0);
                    if cur != id {
                        self.solid_region_mut().insert(key, id);
                    }
                    labelled += cnt;
                }
            }
        }
        Ok(labelled)
    }

    /// Locks or unlocks a region by name. Locked regions reject hard edits.
    pub fn lock_region(&mut self, name: &str, locked: bool) -> Result<(), SdfError> {
        let regions = Arc::make_mut(&mut self.regions);
        let r = regions
            .iter_mut()
            .find(|r| r.name == name)
            .ok_or_else(|| SdfError::RegionNotFound(name.to_string()))?;
        r.locked = locked;
        Ok(())
    }

    /// Symmetrizes the geometry across the plane `coord[axis] = 0`.
    ///
    /// * `keep = +1`: keeps the positive half and mirrors it to the negative half;
    /// * `keep = -1`: keeps the negative half and mirrors it to the positive half;
    /// * `keep = 0`: unions both halves (`min(phi(p), phi(mirror p))`).
    ///
    /// The result is always symmetric across the plane. Hard lock: if a cell
    /// whose value or label would change (or the mirrored source cell) belongs
    /// to a locked region, returns `LOCKED`.
    pub fn symmetrize(&mut self, axis: usize, keep: i8) -> Result<EditStats, SdfError> {
        assert!(axis < 3, "axis must be 0, 1 or 2");
        let occupied = self.occupied_keys();
        if occupied.is_empty() {
            return Ok(EditStats::default());
        }
        let mut kmin = [i32::MAX; 3];
        let mut kmax = [i32::MIN; 3];
        for k in &occupied {
            let o = k.origin_cell();
            for a in 0..3 {
                kmin[a] = kmin[a].min(o[a]);
                kmax[a] = kmax[a].max(o[a] + BS as i32 - 1);
            }
        }
        // Union of the cell range and its mirror.
        let mut lo = kmin;
        let mut hi = kmax;
        lo[axis] = kmin[axis].min(-kmax[axis]);
        hi[axis] = kmax[axis].max(-kmin[axis]);
        let kblo = BlockKey::new(
            lo[0].div_euclid(BS as i32),
            lo[1].div_euclid(BS as i32),
            lo[2].div_euclid(BS as i32),
        );
        let kbhi = BlockKey::new(
            hi[0].div_euclid(BS as i32),
            hi[1].div_euclid(BS as i32),
            hi[2].div_euclid(BS as i32),
        );
        let keys = keys_in_range(kblo, kbhi);

        // Mirror direction and value/label selection for a cell at `c`.
        let plan = |this: &Grid, c: IVec3| -> (f32, u16, bool) {
            let a = c[axis];
            let m = mirror_cell(c, axis);
            let vc = this.sample_cell(c);
            let vm = this.sample_cell(m);
            let lc = this.label_at(c);
            let lm = this.label_at(m);
            match keep {
                k if k > 0 => {
                    if a < 0 {
                        (vm, lm, true)
                    } else {
                        (vc, lc, false)
                    }
                }
                k if k < 0 => {
                    if a > 0 {
                        (vm, lm, true)
                    } else {
                        (vc, lc, false)
                    }
                }
                _ => {
                    if vm < vc {
                        (vm, lm, true)
                    } else {
                        (vc, lc, false)
                    }
                }
            }
        };

        // Lock check on cells that would actually change (value or label).
        let this: &Grid = self;
        let tol = 2e-4;
        for &key in &keys {
            let origin = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let (nv, nl, from_mirror) = plan(this, c);
                        let vc = this.sample_cell(c);
                        let lc = this.label_at(c);
                        let value_changed = (nv - vc).abs() > tol;
                        let label_changed = nl != lc;
                        if !value_changed && !label_changed {
                            continue;
                        }
                        if region_locked(&this.regions, lc) {
                            return Err(this.locked_err("symmetrize", lc));
                        }
                        if from_mirror && region_locked(&this.regions, nl) {
                            return Err(this.locked_err("symmetrize", nl));
                        }
                    }
                }
            }
        }

        let results: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                let mut labels = Box::new([0u16; BS3]);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let (nv, nl, _) = plan(this, c);
                            out.vals[idx] = nv;
                            labels[idx] = nl;
                        }
                    }
                }
                if labels.iter().any(|&x| x != 0) {
                    out.labels = Some(labels);
                }
                out
            })
            .collect();

        let mut cells_changed = 0u64;
        let mut blocks_changed = 0usize;
        for r in results {
            let origin = r.key.origin_cell();
            let mut changed = 0u64;
            for i in 0..BS3 {
                let c =
                    origin + IVec3::new((i % 16) as i32, ((i / 16) % 16) as i32, (i / 256) as i32);
                let vc = self.sample_cell(c);
                let lc = self.label_at(c);
                let nl = r.labels.as_ref().map(|l| l[i]).unwrap_or(0);
                if (vc - r.vals[i]).abs() > tol || lc != nl {
                    changed += 1;
                }
            }
            if changed == 0 {
                continue;
            }
            let region_hint = self.solid_region.get(&r.key).copied().unwrap_or(0);
            self.classify_block(r.key, &r.vals, r.labels.as_deref(), region_hint);
            cells_changed += changed;
            blocks_changed += 1;
        }
        if blocks_changed > 0 {
            self.redistance_blocks(&keys);
        }
        Ok(EditStats {
            cells_changed,
            locked_skipped: 0,
            roi_blocks: keys.len(),
            changed_blocks: blocks_changed,
        })
    }
}

#[inline]
fn mirror_cell(c: IVec3, axis: usize) -> IVec3 {
    let mut m = c;
    m[axis] = -c[axis];
    m
}
