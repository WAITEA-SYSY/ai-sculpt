//! Redistancing of the signed distance field in a region of interest
//! using the fast sweeping method for the eikonal equation.

use std::collections::BTreeSet;

use glam::IVec3;

use crate::block::{BS, BS3, BlockKey, local_index};
use crate::grid::Grid;

struct Dense {
    origin: IVec3,
    dims: [usize; 3],
    u: Vec<f32>,
    neg: Vec<bool>,
}

impl Dense {
    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.dims[0] * (j + self.dims[1] * k)
    }
    #[inline]
    fn inside(&self, c: IVec3) -> bool {
        let d = c - self.origin;
        d.x >= 0
            && d.y >= 0
            && d.z >= 0
            && (d.x as usize) < self.dims[0]
            && (d.y as usize) < self.dims[1]
            && (d.z as usize) < self.dims[2]
    }
}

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
        let bs = BS as i32;
        let origin = IVec3::new(bmin[0] * bs, bmin[1] * bs, bmin[2] * bs);
        let dims = [
            ((bmax[0] - bmin[0] + 1) * bs) as usize,
            ((bmax[1] - bmin[1] + 1) * bs) as usize,
            ((bmax[2] - bmin[2] + 1) * bs) as usize,
        ];
        let [nx, ny, nz] = dims;
        let total = nx * ny * nz;
        let mut d = Dense {
            origin,
            dims,
            u: vec![f32::INFINITY; total],
            neg: vec![false; total],
        };
        let mut absphi = vec![0.0f32; total];
        let mut adj = vec![false; total];

        // Initialise: infinite distance everywhere, sign from the edited values.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = origin + IVec3::new(i as i32, j as i32, k as i32);
                    let phi = self.sample_cell(c);
                    let idx = i + nx * (j + ny * k);
                    d.neg[idx] = phi < 0.0;
                    absphi[idx] = phi.abs();
                }
            }
        }

        // Mark lattice points adjacent (6-neighbourhood) to a sign change.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = i + nx * (j + ny * k);
                    if i + 1 < nx {
                        let q = idx + 1;
                        if d.neg[idx] != d.neg[q] {
                            adj[idx] = true;
                            adj[q] = true;
                        }
                    }
                    if j + 1 < ny {
                        let q = idx + nx;
                        if d.neg[idx] != d.neg[q] {
                            adj[idx] = true;
                            adj[q] = true;
                        }
                    }
                    if k + 1 < nz {
                        let q = idx + nx * ny;
                        if d.neg[idx] != d.neg[q] {
                            adj[idx] = true;
                            adj[q] = true;
                        }
                    }
                }
            }
        }

        // Seed interface-adjacent points with the first-order distance to the
        // zero level set: `|phi| / |grad phi|` (central differences). Axis
        // crossings alone overestimate the distance on diagonal surfaces, so
        // the gradient magnitude is used instead.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = i + nx * (j + ny * k);
                    if !adj[idx] {
                        continue;
                    }
                    let c = origin + IVec3::new(i as i32, j as i32, k as i32);
                    let h = self.h;
                    let gx = (self.sample_cell(c + IVec3::X) - self.sample_cell(c - IVec3::X))
                        / (2.0 * h);
                    let gy = (self.sample_cell(c + IVec3::Y) - self.sample_cell(c - IVec3::Y))
                        / (2.0 * h);
                    let gz = (self.sample_cell(c + IVec3::Z) - self.sample_cell(c - IVec3::Z))
                        / (2.0 * h);
                    let gl = (gx * gx + gy * gy + gz * gz).sqrt();
                    let dist_mm = absphi[idx];
                    if gl > 0.15 {
                        d.u[idx] = (dist_mm / (h * gl)).clamp(0.0, 1.0);
                    } else {
                        // Degenerate gradient: fall back to the nearest axis
                        // crossing fraction along the incident edges.
                        let mut best = 1.0f32;
                        for axis in 0..3 {
                            let mut e = IVec3::ZERO;
                            e[axis] = 1;
                            for s in [-1i32, 1i32] {
                                let nb = c + e * s;
                                let phi_n = self.sample_cell(nb);
                                let sum = absphi[idx] + phi_n.abs();
                                if sum > 1e-9 && (phi_n < 0.0) != d.neg[idx] {
                                    best = best.min(absphi[idx] / sum);
                                }
                            }
                        }
                        d.u[idx] = best;
                    }
                }
            }
        }

        // Eight directional sweeps.
        let xs0: Vec<usize> = (0..nx).collect();
        let ys0: Vec<usize> = (0..ny).collect();
        let zs0: Vec<usize> = (0..nz).collect();
        let rev = |v: &Vec<usize>| -> Vec<usize> { v.iter().rev().copied().collect() };
        let stride_x = 1usize;
        let stride_y = nx;
        let stride_z = nx * ny;
        for sx in [false, true] {
            let xs = if sx { rev(&xs0) } else { xs0.clone() };
            for sy in [false, true] {
                let ys = if sy { rev(&ys0) } else { ys0.clone() };
                for sz in [false, true] {
                    let zs = if sz { rev(&zs0) } else { zs0.clone() };
                    for &k in &zs {
                        for &j in &ys {
                            let row = j * stride_y + k * stride_z;
                            for &i in &xs {
                                let idx = row + i * stride_x;
                                let u_idx = d.u[idx];
                                if u_idx <= 1.0e-6 {
                                    continue;
                                }
                                let sign = d.neg[idx];
                                let mut m = [f32::INFINITY; 3];
                                if i > 0 {
                                    let q = idx - stride_x;
                                    if d.neg[q] == sign {
                                        m[0] = m[0].min(d.u[q]);
                                    }
                                }
                                if i + 1 < nx {
                                    let q = idx + stride_x;
                                    if d.neg[q] == sign {
                                        m[0] = m[0].min(d.u[q]);
                                    }
                                }
                                if j > 0 {
                                    let q = idx - stride_y;
                                    if d.neg[q] == sign {
                                        m[1] = m[1].min(d.u[q]);
                                    }
                                }
                                if j + 1 < ny {
                                    let q = idx + stride_y;
                                    if d.neg[q] == sign {
                                        m[1] = m[1].min(d.u[q]);
                                    }
                                }
                                if k > 0 {
                                    let q = idx - stride_z;
                                    if d.neg[q] == sign {
                                        m[2] = m[2].min(d.u[q]);
                                    }
                                }
                                if k + 1 < nz {
                                    let q = idx + stride_z;
                                    if d.neg[q] == sign {
                                        m[2] = m[2].min(d.u[q]);
                                    }
                                }
                                let mn = m[0].min(m[1]).min(m[2]);
                                // Values beyond the band are clamped anyway.
                                if mn >= band {
                                    continue;
                                }
                                let cand = eikonal(m[0], m[1], m[2]);
                                if cand < u_idx && cand <= band + 1.0 {
                                    d.u[idx] = cand;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Write back only ROI blocks.
        let roi_set: BTreeSet<BlockKey> = roi.iter().copied().collect();
        let mut changed_blocks = 0usize;
        for key in roi_set {
            let origin_k = key.origin_cell();
            let mut vals = [0.0f32; BS3];
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin_k + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let idx = local_index(lx, ly, lz);
                        let old_phi = self.sample_cell(c);
                        // Locked cells are never moved by redistance.
                        let phi = if self.is_locked_at(c) {
                            old_phi
                        } else if d.inside(c) {
                            let dd = c - d.origin;
                            let di = d.idx(dd.x as usize, dd.y as usize, dd.z as usize);
                            let u = if d.u[di].is_finite() {
                                d.u[di].min(band)
                            } else {
                                band
                            };
                            if d.neg[di] { -u * h } else { u * h }
                        } else {
                            old_phi
                        };
                        vals[idx] = phi;
                    }
                }
            }
            let old_band = self.blocks.get(&key).cloned();
            let old_solid = self.solid.get(key);
            let old_region = self.solid_region.get(&key).copied().unwrap_or(0);
            let labels: Option<[u16; BS3]> = old_band
                .as_ref()
                .and_then(|b| b.labels.as_ref().map(|l| **l));
            let before_phi = old_band.as_ref().map(|b| b.phi.clone());
            let before_labels = old_band.as_ref().and_then(|b| b.labels.clone());
            self.classify_block(key, &vals, labels.as_ref(), old_region);
            let after_phi = self.blocks.get(&key).map(|b| b.phi.clone());
            let after_labels = self.blocks.get(&key).and_then(|b| b.labels.clone());
            let after_solid = self.solid.get(key);
            let changed = before_phi != after_phi
                || before_labels != after_labels
                || old_solid != after_solid;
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
