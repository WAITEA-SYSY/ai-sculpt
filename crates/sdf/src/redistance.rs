//! Redistancing of the signed distance field in a region of interest
//! using the fast sweeping method for the eikonal equation.
//!
//! Only band blocks store cells whose distance can be below the band: cells
//! in solid / empty blocks are saturated at `∓band` and the sweep clamps every
//! value to `band` anyway. The sweep therefore runs on the band blocks inside
//! the padded bounding box of the ROI, keeping a one-cell halo per block for
//! the cross-block neighbour reads.

use std::sync::Arc;

use glam::IVec3;

use crate::block::{BS, BS3, BandBlock, BlockKey, decode_code, local_index};
use crate::grid::Grid;

/// One-dimensional eikonal update from up to three non-negative upwind distances.
/// Returns the new distance in cells.
#[inline]
fn eikonal(a: f32, b: f32, c: f32) -> f32 {
    let mut m = [a, b, c];
    m.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let (a, b, c) = (m[0], m[1], m[2]);
    if a >= f32::INFINITY {
        return f32::INFINITY;
    }
    let mut u = a + 1.0;
    if u > b && b < f32::INFINITY {
        let d = a - b;
        let disc = 2.0 - d * d;
        if disc > 0.0 {
            u = 0.5 * (a + b + disc.sqrt());
        }
        if u > c && c < f32::INFINITY {
            let sum = a + b + c;
            let disc3 = sum * sum - 3.0 * (a * a + b * b + c * c - 1.0);
            if disc3 > 0.0 {
                u = (sum + disc3.sqrt()) / 3.0;
            }
        }
    }
    u
}

/// Side of the padded local block including the one-cell halo.
const P: usize = BS + 2;
const PL: usize = P * P;
const PV: usize = P * PL;

/// A band block in the padded ROI bounding box with its eikonal distances.
struct Entry {
    key: BlockKey,
    /// Block coordinates relative to the (padded) bbox origin.
    b: [usize; 3],
    arc: Arc<BandBlock>,
    /// Distance in cells per cell, `INFINITY` until seeded or reached.
    u: Box<[f32; BS3]>,
    /// Sign per cell: 1 inside, 0 outside.
    neg: Box<[u8; BS3]>,
}

impl Grid {
    /// Recomputes signed distances in the given ROI blocks with fast sweeping.
    ///
    /// The ROI is padded with one block layer on each side so that distances
    /// near the ROI boundary and the band edges stay accurate. The sign of the
    /// field is preserved: redistance never moves the zero level set, it only
    /// repairs the `|∇φ| = 1` property. Locked cells are never modified.
    ///
    /// Returns the number of ROI blocks whose stored values changed.
    pub fn redistance_blocks(&mut self, roi: &[BlockKey]) -> usize {
        if roi.is_empty() {
            return 0;
        }
        let h = self.h;
        let band = self.band_cells;

        // Bounding box of ROI blocks in block coordinates, padded by one block.
        let mut bmin = [i32::MAX; 3];
        let mut bmax = [i32::MIN; 3];
        for k in roi {
            bmin[0] = bmin[0].min(k.x);
            bmin[1] = bmin[1].min(k.y);
            bmin[2] = bmin[2].min(k.z);
            bmax[0] = bmax[0].max(k.x);
            bmax[1] = bmax[1].max(k.y);
            bmax[2] = bmax[2].max(k.z);
        }
        for a in 0..3 {
            bmin[a] -= 1;
            bmax[a] += 1;
        }
        let bdims = [
            (bmax[0] - bmin[0] + 1) as usize,
            (bmax[1] - bmin[1] + 1) as usize,
            (bmax[2] - bmin[2] + 1) as usize,
        ];

        // Collect the band blocks inside the padded bbox, sorted by block
        // coordinates so that the sweep orders below are cheap permutations.
        let mut entries: Vec<Entry> = Vec::new();
        let mut slot = vec![-1i32; bdims[0] * bdims[1] * bdims[2]];
        for bz in 0..bdims[2] {
            for by in 0..bdims[1] {
                for bx in 0..bdims[0] {
                    let key = BlockKey::new(
                        bmin[0] + bx as i32,
                        bmin[1] + by as i32,
                        bmin[2] + bz as i32,
                    );
                    let Some(block) = self.blocks.get(&key) else {
                        continue;
                    };
                    let mut neg: Box<[u8; BS3]> = Box::new([0; BS3]);
                    for i in 0..BS3 {
                        neg[i] = (block.phi[i] < 0) as u8;
                    }
                    let idx = entries.len();
                    slot[bx + bdims[0] * (by + bdims[1] * bz)] = idx as i32;
                    entries.push(Entry {
                        key,
                        b: [bx, by, bz],
                        arc: Arc::clone(block),
                        u: Box::new([f32::INFINITY; BS3]),
                        neg,
                    });
                }
            }
        }
        if entries.is_empty() {
            return 0;
        }

        // Seeding: lattice points adjacent (6-neighbourhood) to a sign change
        // get the first-order distance to the zero level set,
        // `|phi| / |grad phi|` (central differences), clamped to one cell.
        // Adjacency is checked on the stored field that was written to disk. The
        // dense box is padded by one block layer on each side already.
        let n = entries.len();
        for e in 0..n {
            let key = entries[e].key;
            let b = entries[e].b;
            let origin_k = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let li = local_index(lx, ly, lz);
                        let s = entries[e].neg[li];
                        let mut adj = false;
                        // 6 neighbours: in-block or across a block face.
                        for (axis, step) in
                            [(0usize, 1i32), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
                        {
                            let (mut nx, mut ny, mut nz) = (lx as i32, ly as i32, lz as i32);
                            let mut db = [0i32; 3];
                            match axis {
                                0 => {
                                    nx += step;
                                    if nx < 0 {
                                        nx = BS as i32 - 1;
                                        db[0] = -1;
                                    } else if nx >= BS as i32 {
                                        nx = 0;
                                        db[0] = 1;
                                    }
                                }
                                1 => {
                                    ny += step;
                                    if ny < 0 {
                                        ny = BS as i32 - 1;
                                        db[1] = -1;
                                    } else if ny >= BS as i32 {
                                        ny = 0;
                                        db[1] = 1;
                                    }
                                }
                                _ => {
                                    nz += step;
                                    if nz < 0 {
                                        nz = BS as i32 - 1;
                                        db[2] = -1;
                                    } else if nz >= BS as i32 {
                                        nz = 0;
                                        db[2] = 1;
                                    }
                                }
                            }
                            let ns = if db[0] == 0 && db[1] == 0 && db[2] == 0 {
                                Some(
                                    entries[e].neg
                                        [local_index(nx as usize, ny as usize, nz as usize)],
                                )
                            } else {
                                let bx = b[0] as i32 + db[0];
                                let by = b[1] as i32 + db[1];
                                let bz = b[2] as i32 + db[2];
                                if bx < 0
                                    || by < 0
                                    || bz < 0
                                    || bx as usize >= bdims[0]
                                    || by as usize >= bdims[1]
                                    || bz as usize >= bdims[2]
                                {
                                    None
                                } else {
                                    let js = slot[bx as usize
                                        + bdims[0] * (by as usize + bdims[1] * bz as usize)];
                                    if js >= 0 {
                                        Some(
                                            entries[js as usize].neg[local_index(
                                                nx as usize,
                                                ny as usize,
                                                nz as usize,
                                            )],
                                        )
                                    } else {
                                        let nb =
                                            BlockKey::new(bmin[0] + bx, bmin[1] + by, bmin[2] + bz);
                                        Some(if self.solid.get(nb) { 1 } else { 0 })
                                    }
                                }
                            };
                            if let Some(ns) = ns
                                && ns != s
                            {
                                adj = true;
                                break;
                            }
                        }
                        if !adj {
                            continue;
                        }
                        let c = origin_k + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let code = entries[e].arc.phi[li];
                        let dist_mm = decode_code(code, band).abs() * h;
                        let gx = (self.sample_cell(c + IVec3::X) - self.sample_cell(c - IVec3::X))
                            / (2.0 * h);
                        let gy = (self.sample_cell(c + IVec3::Y) - self.sample_cell(c - IVec3::Y))
                            / (2.0 * h);
                        let gz = (self.sample_cell(c + IVec3::Z) - self.sample_cell(c - IVec3::Z))
                            / (2.0 * h);
                        let gl = (gx * gx + gy * gy + gz * gz).sqrt();
                        entries[e].u[li] = if gl > 0.15 {
                            (dist_mm / (h * gl)).clamp(0.0, 1.0)
                        } else {
                            // Degenerate gradient: fall back to the nearest axis
                            // crossing fraction along the incident edges.
                            let mut best = 1.0f32;
                            for axis in 0..3 {
                                let mut e_off = IVec3::ZERO;
                                e_off[axis] = 1;
                                for sgn in [-1i32, 1i32] {
                                    let phi_n = self.sample_cell(c + e_off * sgn);
                                    let sum = dist_mm + phi_n.abs();
                                    if sum > 1e-9 && (phi_n < 0.0) != (s == 1) {
                                        best = best.min(dist_mm / sum);
                                    }
                                }
                            }
                            best
                        };
                    }
                }
            }
        }

        // Eight directional sweeps over the band blocks. For each block the
        // local padded copy holds its own cells plus one-cell faces from the
        // six neighbouring blocks, so the inner loop has no cross-block
        // branches. Blocks are visited in global sweep order.
        let mut order: Vec<usize> = (0..n).collect();
        let mut u_loc = [f32::INFINITY; PV];
        let mut neg_loc = [2u8; PV];
        for sz in [false, true] {
            for sy in [false, true] {
                for sx in [false, true] {
                    order.sort_unstable_by_key(|&i| {
                        let b = entries[i].b;
                        let kx = if sx { bdims[0] - 1 - b[0] } else { b[0] };
                        let ky = if sy { bdims[1] - 1 - b[1] } else { b[1] };
                        let kz = if sz { bdims[2] - 1 - b[2] } else { b[2] };
                        (kz, ky, kx)
                    });
                    for &ei in &order {
                        let e = &entries[ei];
                        let b = e.b;
                        // Own cells into the centre of the padded local box.
                        for lz in 0..BS {
                            for ly in 0..BS {
                                let src = local_index(0, ly, lz);
                                let row_dst = (1 + ly) * P + (1 + lz) * PL;
                                for lx in 0..BS {
                                    let dst = row_dst + 1 + lx;
                                    u_loc[dst] = e.u[src + lx];
                                    neg_loc[dst] = e.neg[src + lx];
                                }
                            }
                        }
                        // Halo faces from the six neighbour blocks (their `u`
                        // already holds the values seen by this sweep so far).
                        let face = |dx: i32, dy: i32, dz: i32| -> Option<usize> {
                            let bx = b[0] as i32 + dx;
                            let by = b[1] as i32 + dy;
                            let bz = b[2] as i32 + dz;
                            if bx < 0
                                || by < 0
                                || bz < 0
                                || bx as usize >= bdims[0]
                                || by as usize >= bdims[1]
                                || bz as usize >= bdims[2]
                            {
                                return None;
                            }
                            let s = slot
                                [bx as usize + bdims[0] * (by as usize + bdims[1] * bz as usize)];
                            if s >= 0 { Some(s as usize) } else { None }
                        };
                        // -x / +x faces: neighbour cell x = BS-1 / 0.
                        for (dx, px, nlx) in [(-1i32, 0usize, BS - 1), (1i32, BS + 1, 0)] {
                            match face(dx, 0, 0) {
                                Some(j) => {
                                    let nb = &entries[j];
                                    for lz in 0..BS {
                                        for ly in 0..BS {
                                            let s = local_index(nlx, ly, lz);
                                            let d = (1 + ly) * P + (1 + lz) * PL + px;
                                            u_loc[d] = nb.u[s];
                                            neg_loc[d] = nb.neg[s];
                                        }
                                    }
                                }
                                None => {
                                    let sgn = face_sign(&self.solid, bmin, bdims, b, dx, 0, 0);
                                    for lz in 0..BS {
                                        for ly in 0..BS {
                                            let d = (1 + ly) * P + (1 + lz) * PL + px;
                                            u_loc[d] = f32::INFINITY;
                                            neg_loc[d] = sgn;
                                        }
                                    }
                                }
                            }
                        }
                        // -y / +y faces.
                        for (dy, py, nly) in [(-1i32, 0usize, BS - 1), (1i32, BS + 1, 0)] {
                            match face(0, dy, 0) {
                                Some(j) => {
                                    let nb = &entries[j];
                                    for lz in 0..BS {
                                        for lx in 0..BS {
                                            let s = local_index(lx, nly, lz);
                                            let d = (1 + lx) + py * P + (1 + lz) * PL;
                                            u_loc[d] = nb.u[s];
                                            neg_loc[d] = nb.neg[s];
                                        }
                                    }
                                }
                                None => {
                                    let sgn = face_sign(&self.solid, bmin, bdims, b, 0, dy, 0);
                                    for lz in 0..BS {
                                        for lx in 0..BS {
                                            let d = (1 + lx) + py * P + (1 + lz) * PL;
                                            u_loc[d] = f32::INFINITY;
                                            neg_loc[d] = sgn;
                                        }
                                    }
                                }
                            }
                        }
                        // -z / +z faces.
                        for (dz, pz, nlz) in [(-1i32, 0usize, BS - 1), (1i32, BS + 1, 0)] {
                            match face(0, 0, dz) {
                                Some(j) => {
                                    let nb = &entries[j];
                                    for ly in 0..BS {
                                        for lx in 0..BS {
                                            let s = local_index(lx, ly, nlz);
                                            let d = (1 + lx) + (1 + ly) * P + pz * PL;
                                            u_loc[d] = nb.u[s];
                                            neg_loc[d] = nb.neg[s];
                                        }
                                    }
                                }
                                None => {
                                    let sgn = face_sign(&self.solid, bmin, bdims, b, 0, 0, dz);
                                    for ly in 0..BS {
                                        for lx in 0..BS {
                                            let d = (1 + lx) + (1 + ly) * P + pz * PL;
                                            u_loc[d] = f32::INFINITY;
                                            neg_loc[d] = sgn;
                                        }
                                    }
                                }
                            }
                        }
                        // Sweep the own cells in this direction's order.
                        const ASC: [usize; BS] =
                            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                        const DESC: [usize; BS] =
                            [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
                        let (xr, yr, zr): (&[usize; BS], &[usize; BS], &[usize; BS]) = (
                            if sx { &DESC } else { &ASC },
                            if sy { &DESC } else { &ASC },
                            if sz { &DESC } else { &ASC },
                        );
                        for &lz in zr.iter() {
                            let pz = (1 + lz) * PL;
                            for &ly in yr.iter() {
                                let row = (1 + ly) * P + pz;
                                for &lx in xr.iter() {
                                    let idx = row + 1 + lx;
                                    let u_idx = u_loc[idx];
                                    if u_idx <= 1.0e-6 {
                                        continue;
                                    }
                                    let sign = neg_loc[idx];
                                    let mut m = [f32::INFINITY; 3];
                                    let q = idx - 1;
                                    if neg_loc[q] == sign {
                                        m[0] = m[0].min(u_loc[q]);
                                    }
                                    let q = idx + 1;
                                    if neg_loc[q] == sign {
                                        m[0] = m[0].min(u_loc[q]);
                                    }
                                    let q = idx - P;
                                    if neg_loc[q] == sign {
                                        m[1] = m[1].min(u_loc[q]);
                                    }
                                    let q = idx + P;
                                    if neg_loc[q] == sign {
                                        m[1] = m[1].min(u_loc[q]);
                                    }
                                    let q = idx - PL;
                                    if neg_loc[q] == sign {
                                        m[2] = m[2].min(u_loc[q]);
                                    }
                                    let q = idx + PL;
                                    if neg_loc[q] == sign {
                                        m[2] = m[2].min(u_loc[q]);
                                    }
                                    let mn = m[0].min(m[1]).min(m[2]);
                                    if mn >= band {
                                        continue;
                                    }
                                    let cand = eikonal(m[0], m[1], m[2]);
                                    if cand < u_idx && cand <= band + 1.0 {
                                        u_loc[idx] = cand;
                                    }
                                }
                            }
                        }
                        // Write the own cells back.
                        let e = &mut entries[ei];
                        for lz in 0..BS {
                            for ly in 0..BS {
                                let src_row = (1 + ly) * P + (1 + lz) * PL + 1;
                                let dst = local_index(0, ly, lz);
                                e.u[dst..dst + BS].copy_from_slice(&u_loc[src_row..src_row + BS]);
                            }
                        }
                    }
                }
            }
        }

        // Write back only ROI blocks that are band blocks in the padded bbox;
        // all other ROI blocks stay saturated at ±band with unchanged sign.
        let mut roi_keys: Vec<BlockKey> = roi.to_vec();
        roi_keys.sort_unstable();
        roi_keys.dedup();
        let any_locked = self.regions.iter().any(|r| r.locked);
        let mut changed_blocks = 0usize;
        for key in roi_keys {
            let bx = key.x - bmin[0];
            let by = key.y - bmin[1];
            let bz = key.z - bmin[2];
            let s = slot[bx as usize + bdims[0] * (by as usize + bdims[1] * bz as usize)];
            if s < 0 {
                continue;
            }
            let e = &entries[s as usize];
            let origin_k = key.origin_cell();
            let mut vals = [0.0f32; BS3];
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let li = local_index(lx, ly, lz);
                        let code = e.arc.phi[li];
                        let locked = any_locked
                            && self.is_locked_at(
                                origin_k + IVec3::new(lx as i32, ly as i32, lz as i32),
                            );
                        vals[li] = if locked {
                            decode_code(code, band) * h
                        } else {
                            let uu = if e.u[li].is_finite() {
                                e.u[li].min(band)
                            } else {
                                band
                            };
                            if e.neg[li] != 0 { -uu * h } else { uu * h }
                        };
                    }
                }
            }
            let old_band = Some(Arc::clone(&e.arc));
            let old_solid = self.solid.get(key);
            let old_region = self.solid_region.get(&key).copied().unwrap_or(0);
            let labels: Option<[u16; BS3]> = old_band
                .as_ref()
                .and_then(|b| b.labels.as_ref().map(|l| **l));
            self.classify_block(key, &vals, labels.as_ref(), old_region);
            let after_band = self.blocks.get(&key).cloned();
            let after_solid = self.solid.get(key);
            let changed = match (&old_band, &after_band) {
                (Some(a), Some(b)) => a.phi != b.phi || a.labels != b.labels,
                (None, None) => old_solid != after_solid,
                _ => true,
            };
            if changed {
                changed_blocks += 1;
            } else if let Some(arc) = old_band {
                // Keep structural sharing when nothing changed.
                self.blocks_mut().insert(key, arc);
            }
        }
        changed_blocks
    }

    /// Redistances every occupied block plus its neighbours.
    pub fn redistance_all(&mut self) -> usize {
        let keys = self.occupied_keys();
        let roi = crate::grid::expand_keys(&keys, 0);
        self.redistance_blocks(&roi)
    }
}

/// Sign of a face neighbour block: 1 for solid, 0 for empty / non-band,
/// 2 when the block lies outside the padded bbox (ignored).
fn face_sign(
    solid: &crate::block::BitGrid,
    bmin: [i32; 3],
    bdims: [usize; 3],
    b: [usize; 3],
    dx: i32,
    dy: i32,
    dz: i32,
) -> u8 {
    let bx = b[0] as i32 + dx;
    let by = b[1] as i32 + dy;
    let bz = b[2] as i32 + dz;
    if bx < 0
        || by < 0
        || bz < 0
        || bx as usize >= bdims[0]
        || by as usize >= bdims[1]
        || bz as usize >= bdims[2]
    {
        return 2;
    }
    let key = BlockKey::new(bmin[0] + bx, bmin[1] + by, bmin[2] + bz);
    if solid.get(key) { 1 } else { 0 }
}
