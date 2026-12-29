//! Smooth silhouette-driven refinement of the SDF field (M3).
//!
//! Instead of hulls, patches or median filters the field is deformed by a smooth control cage:
//!
//! 1. every evidence view gives a smooth 2D signed-distance target ([`MaskSdf`], pixel-square EDT
//!    plus a small Gaussian blur so the contour has no staircase);
//! 2. surface samples tracked on the zero level set carry two kinds of constraints per view:
//!    * **contour** samples (normal perpendicular to the view, projection on the current
//!      silhouette boundary) are moved onto the target contour;
//!    * **interior retraction**: samples whose projection falls into a background pixel of the
//!      target (a gap/slit the model does not have, or a protrusion the target does not have) are
//!      pulled towards the nearest target silhouette; this reaches thin fins and creases whose
//!      side normals are parallel to the ray.
//!
//!    Fine passes optionally add one **dense** constraint per boundary pixel of the model mask,
//!    anchored at the tangency point (minimum of the field) of its viewing ray;
//! 3. the round increment of the cage (uniform cubic B-spline lattice) solves a regularized
//!    least-squares problem — bending (second-difference Laplacian) and linearized ARAP (elastic)
//!    regularization on the increment, soft or hard mirror symmetry — by a matrix-free conjugate
//!    gradient; every control point's step is capped locally;
//! 4. the base field is resampled through the cumulative cage displacement
//!    `phi'(p) = phi(p - d(p))` (dense cache of the base field), labels follow the nearest source
//!    cell: no hulls or patches, the surface stays smooth and keeps its topology (watertightness).
//!
//! Rounds repeat until a round no longer improves the mean target IoU (the best round is kept).
//! Because the regularization acts on the increment, at the fixed point the contour residual is not
//! biased by it. An optional fast-sweeping redistance of the returned field restores `|grad phi| = 1`
//! without moving the zero level set (removes cell-scale shading ripples of the resampled field).

use std::collections::BTreeMap;
use std::time::Instant;

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use sculpt_sdf::Grid;
use sculpt_sdf::block::{
    BS, BS3, BandBlock, BlockKey, CODE_MAX, cell_to_block, decode_code, encode_phi, local_index,
};
use serde::Serialize;

use crate::fit::{inside_points, projected_mask_with};
use crate::mask::{Mask, chamfer_mm, iou_masks};
use crate::store::{RefImage, WorldRect};

/// Millimetres per pixel of the canonical reference sheets.
pub const CANON_S: f32 = 3.7;
/// Figure height of the canonical reference sheets in mm.
pub const CANON_H: f32 = 1850.0;

/// Geometry of one canonical view sheet (`refs/<view>.png`).
#[derive(Clone, Copy, Debug)]
pub struct CanonicalView {
    pub rect: WorldRect,
    pub width: usize,
    pub height: usize,
}

/// Canonical world rectangle of a view (`front`, `back`, `left`, `right`).
pub fn canonical_view(view: &str) -> Option<CanonicalView> {
    let s = CANON_S;
    let h = CANON_H;
    let z = Vec3::new(0.0, 0.0, -h);
    Some(match view {
        "front" => CanonicalView {
            rect: WorldRect {
                origin: Vec3::new(-127.0 * s, 0.0, h),
                u_mm: Vec3::new(254.0 * s, 0.0, 0.0),
                v_mm: z,
            },
            width: 254,
            height: 500,
        },
        "back" => CanonicalView {
            rect: WorldRect {
                origin: Vec3::new(125.5 * s, 0.0, h),
                u_mm: Vec3::new(-251.0 * s, 0.0, 0.0),
                v_mm: z,
            },
            width: 251,
            height: 500,
        },
        "left" => CanonicalView {
            rect: WorldRect {
                origin: Vec3::new(0.0, -68.0 * s, h),
                u_mm: Vec3::new(0.0, 136.0 * s, 0.0),
                v_mm: z,
            },
            width: 136,
            height: 500,
        },
        "right" => CanonicalView {
            rect: WorldRect {
                origin: Vec3::new(0.0, 68.0 * s, h),
                u_mm: Vec3::new(0.0, -136.0 * s, 0.0),
                v_mm: z,
            },
            width: 136,
            height: 500,
        },
        _ => return None,
    })
}

// ===========================================================================
// 2D signed-distance targets
// ===========================================================================

const INF: f64 = 1e12;

fn dt1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        loop {
            let p = v[k];
            let s =
                ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for (q, out_q) in d.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        let dq = q as f64 - p as f64;
        *out_q = dq * dq + f[p];
    }
}

/// Squared Euclidean distance (pixels) from every pixel to the nearest `true` pixel.
fn edt_squared(feat: &[bool], w: usize, h: usize) -> Vec<f64> {
    let mut g = vec![INF; w * h];
    for y in 0..h {
        let base = y * w;
        let mut dist = vec![INF; w];
        let mut prev = f64::NEG_INFINITY;
        for x in 0..w {
            if feat[base + x] {
                prev = x as f64;
            }
            if prev > f64::NEG_INFINITY {
                dist[x] = x as f64 - prev;
            }
        }
        let mut next = f64::INFINITY;
        for x in (0..w).rev() {
            if feat[base + x] {
                next = x as f64;
            }
            let dd = (next - x as f64).min(dist[x]);
            g[base + x] = if dd >= INF * 0.5 { INF } else { dd * dd };
        }
    }
    let mut col = vec![0f64; h];
    let mut out = vec![0f64; h];
    let mut v = vec![0usize; h];
    let mut z = vec![0f64; h + 1];
    for x in 0..w {
        for y in 0..h {
            col[y] = g[y * w + x];
        }
        dt1d(&col, &mut out, &mut v, &mut z);
        for y in 0..h {
            g[y * w + x] = out[y];
        }
    }
    g
}

fn gaussian_blur(data: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.01 {
        return;
    }
    let r = (sigma * 3.0).ceil() as i32;
    let klen = (2 * r + 1) as usize;
    let mut k = vec![0f32; klen];
    let mut sum = 0.0f32;
    for i in -r..=r {
        let v = (-(i * i) as f32 / (2.0 * sigma * sigma)).exp();
        k[(i + r) as usize] = v;
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0f32;
            for i in -r..=r {
                let xx = (x as i32 + i).clamp(0, w as i32 - 1) as usize;
                s += k[(i + r) as usize] * data[y * w + xx];
            }
            tmp[y * w + x] = s;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0f32;
            for i in -r..=r {
                let yy = (y as i32 + i).clamp(0, h as i32 - 1) as usize;
                s += k[(i + r) as usize] * tmp[yy * w + x];
            }
            data[y * w + x] = s;
        }
    }
}

/// Smooth 2D signed distance of a target silhouette in millimetres (`< 0` inside).
#[derive(Clone, Debug)]
pub struct MaskSdf {
    w: usize,
    h: usize,
    px_mm: f32,
    data: Vec<f32>,
}

impl MaskSdf {
    /// Builds the signed distance of `mask` (pixel centres at `(x + 0.5, y + 0.5)`).
    /// The distance is Gaussian-smoothed by `blur_px` pixels to remove the pixel staircase.
    pub fn from_mask(mask: &Mask, px_mm: f32, blur_px: f32) -> Self {
        let (w, h) = (mask.width, mask.height);
        let n = w * h;
        let outside: Vec<bool> = mask.data.iter().map(|&b| !b).collect();
        let e_out = edt_squared(&outside, w, h); // for inside pixels: distance to outside
        let e_in = edt_squared(&mask.data, w, h); // for outside pixels: distance to inside
        let cap = (w.max(h) as f32) * px_mm;
        let mut data = vec![0f32; n];
        for i in 0..n {
            let px = if mask.data[i] {
                -((e_out[i].max(0.0).sqrt() as f32 - 0.5).min(cap as f64 as f32))
            } else {
                (e_in[i].max(0.0).sqrt() as f32 - 0.5).min(cap)
            };
            data[i] = px * px_mm;
        }
        gaussian_blur(&mut data, w, h, blur_px);
        Self { w, h, px_mm, data }
    }

    #[inline]
    fn at(&self, ix: i32, iy: i32) -> f32 {
        let x = ix.clamp(0, self.w as i32 - 1) as usize;
        let y = iy.clamp(0, self.h as i32 - 1) as usize;
        self.data[y * self.w + x]
    }

    /// Value (mm) and gradient (mm per pixel) at pixel coordinates `(px, py)` with
    /// `(0, 0)` the top-left corner of the image.
    pub fn sample(&self, px: f32, py: f32) -> (f32, [f32; 2]) {
        let u = px - 0.5;
        let v = py - 0.5;
        let x0 = u.floor();
        let y0 = v.floor();
        let tx = u - x0;
        let ty = v - y0;
        let ix = x0 as i32;
        let iy = y0 as i32;
        let v00 = self.at(ix, iy);
        let v10 = self.at(ix + 1, iy);
        let v01 = self.at(ix, iy + 1);
        let v11 = self.at(ix + 1, iy + 1);
        let top = v00 * (1.0 - tx) + v10 * tx;
        let bot = v01 * (1.0 - tx) + v11 * tx;
        let mut val = top * (1.0 - ty) + bot * ty;
        let ox = if px < 0.0 {
            -px
        } else if px > self.w as f32 {
            px - self.w as f32
        } else {
            0.0
        };
        let oy = if py < 0.0 {
            -py
        } else if py > self.h as f32 {
            py - self.h as f32
        } else {
            0.0
        };
        if ox > 0.0 || oy > 0.0 {
            val += (ox * ox + oy * oy).sqrt() * self.px_mm;
        }
        let gx = (v10 - v00) * (1.0 - ty) + (v11 - v01) * ty;
        let gy = (v01 - v00) * (1.0 - tx) + (v11 - v10) * tx;
        (val, [gx, gy])
    }
}

// ===========================================================================
// Surface samples
// ===========================================================================

#[derive(Clone, Debug, Default)]
pub struct SurfaceSamples {
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    pub crossings: usize,
}

/// Sign-change crossings of the zero level set on the lattice edges of the band blocks,
/// uniformly strided down to `max_n` samples, with gradient normals.
pub fn surface_samples(grid: &Grid, max_n: usize) -> SurfaceSamples {
    let h = grid.h;
    let band = grid.band_mm();
    let keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
    let parts: Vec<Vec<Vec3>> = keys
        .par_iter()
        .map(|&key| {
            let origin = key.origin_cell();
            let mut nbs: [[[Option<&BandBlock>; 3]; 3]; 3] = [[[None; 3]; 3]; 3];
            let mut sol = [[[false; 3]; 3]; 3];
            for dz in -1..=1i32 {
                for dy in -1..=1i32 {
                    for dx in -1..=1i32 {
                        let k = BlockKey::new(key.x + dx, key.y + dy, key.z + dz);
                        let (iz, iy, ix) =
                            ((dz + 1) as usize, (dy + 1) as usize, (dx + 1) as usize);
                        if let Some(b) = grid.blocks.get(&k) {
                            nbs[iz][iy][ix] = Some(b.as_ref());
                        } else {
                            sol[iz][iy][ix] = grid.solid.get(k);
                        }
                    }
                }
            }
            let mut halo = vec![0f32; 18 * 18 * 18];
            for lz in 0..18 {
                let cz = lz as i32 - 1;
                for ly in 0..18 {
                    let cy = ly as i32 - 1;
                    for lx in 0..18 {
                        let cx = lx as i32 - 1;
                        let bx = cx.div_euclid(BS as i32) + 1;
                        let by = cy.div_euclid(BS as i32) + 1;
                        let bz = cz.div_euclid(BS as i32) + 1;
                        let (ux, uy, uz) = (
                            cx.rem_euclid(BS as i32) as usize,
                            cy.rem_euclid(BS as i32) as usize,
                            cz.rem_euclid(BS as i32) as usize,
                        );
                        let val = match nbs[bz as usize][by as usize][bx as usize] {
                            Some(b) => {
                                decode_code(b.phi[local_index(ux, uy, uz)], grid.band_cells) * h
                            }
                            None => {
                                if sol[bz as usize][by as usize][bx as usize] {
                                    -band
                                } else {
                                    band
                                }
                            }
                        };
                        halo[(lz * 18 + ly) * 18 + lx] = val;
                    }
                }
            }
            let mut out = Vec::new();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let i000 = (lz * 18 + ly) * 18 + lx;
                        let p0 = halo[i000];
                        let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let cf = c.as_vec3();
                        let e1 = halo[i000 + 1];
                        if (p0 < 0.0) != (e1 < 0.0) {
                            let t = p0 / (p0 - e1);
                            out.push((cf + Vec3::new(t, 0.0, 0.0)) * h);
                        }
                        let e2 = halo[i000 + 18];
                        if (p0 < 0.0) != (e2 < 0.0) {
                            let t = p0 / (p0 - e2);
                            out.push((cf + Vec3::new(0.0, t, 0.0)) * h);
                        }
                        let e3 = halo[i000 + 18 * 18];
                        if (p0 < 0.0) != (e3 < 0.0) {
                            let t = p0 / (p0 - e3);
                            out.push((cf + Vec3::new(0.0, 0.0, t)) * h);
                        }
                    }
                }
            }
            out
        })
        .collect();
    let mut all: Vec<Vec3> = Vec::new();
    let mut total = 0usize;
    for p in &parts {
        total += p.len();
    }
    let stride = if max_n == 0 {
        1
    } else {
        total.div_ceil(max_n).max(1)
    };
    for p in parts {
        let mut i = 0usize;
        while i < p.len() {
            all.push(p[i]);
            i += stride;
        }
    }
    let normals: Vec<Option<Vec3>> = all
        .par_iter()
        .map(|&p| grid.gradient(p).try_normalize())
        .collect();
    let mut pos = Vec::with_capacity(all.len());
    let mut nrm = Vec::with_capacity(all.len());
    for (p, n) in all.into_iter().zip(normals) {
        if let Some(n) = n {
            pos.push(p);
            nrm.push(n);
        }
    }
    SurfaceSamples {
        pos,
        nrm,
        crossings: total,
    }
}

// ===========================================================================
// Control cage (uniform cubic B-spline lattice)
// ===========================================================================

/// One sample's B-spline footprint: `base` node index plus 64 weights for the node offsets.
#[derive(Clone)]
struct Sw {
    base: u32,
    w: [f32; 64],
}

struct Cage {
    q: f32,
    origin: Vec3,
    dims: [usize; 3],
    off: [usize; 64],
}

#[inline]
fn bspline_axis(u: f32, n: usize) -> (usize, [f32; 4]) {
    let u = u.clamp(1.0, n as f32 - 2.0);
    let i0 = (u.floor() as usize).clamp(1, n - 3);
    let s = u - i0 as f32;
    let s2 = s * s;
    let s3 = s2 * s;
    let t = 1.0 - s;
    (
        i0 - 1,
        [
            t * t * t / 6.0,
            (3.0 * s3 - 6.0 * s2 + 4.0) / 6.0,
            (-3.0 * s3 + 3.0 * s2 + 3.0 * s + 1.0) / 6.0,
            s3 / 6.0,
        ],
    )
}

impl Cage {
    fn new(min: Vec3, max: Vec3, q: f32, sym_axis: bool) -> Self {
        let margin = 2.0 * q;
        let (nx, ox) = if sym_axis {
            let m = ((min.x.abs().max(max.x.abs()) + margin) / q).ceil() as i32 + 1;
            ((2 * m + 1) as usize, -m as f32 * q)
        } else {
            let n = ((max.x - min.x + 2.0 * margin) / q).ceil() as usize + 3;
            (n, min.x - margin - q)
        };
        let ny = ((max.y - min.y + 2.0 * margin) / q).ceil() as usize + 3;
        let nz = ((max.z - min.z + 2.0 * margin) / q).ceil() as usize + 3;
        let oy = min.y - margin - q;
        let oz = min.z - margin - q;
        let strides = [ny * nz, nz, 1];
        let mut off = [0usize; 64];
        for dz in 0..4 {
            for dy in 0..4 {
                for dx in 0..4 {
                    off[dx + 4 * dy + 16 * dz] = dx * strides[0] + dy * strides[1] + dz;
                }
            }
        }
        Self {
            q,
            origin: Vec3::new(ox, oy, oz),
            dims: [nx, ny, nz],
            off,
        }
    }

    fn nodes(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    fn weights(&self, p: Vec3) -> Sw {
        let [nx, ny, nz] = self.dims;
        let ux = (p.x - self.origin.x) / self.q;
        let uy = (p.y - self.origin.y) / self.q;
        let uz = (p.z - self.origin.z) / self.q;
        let (bx, wx) = bspline_axis(ux, nx);
        let (by, wy) = bspline_axis(uy, ny);
        let (bz, wz) = bspline_axis(uz, nz);
        let mut w = [0f32; 64];
        for dz in 0..4 {
            for dy in 0..4 {
                let wxy = wy[dy] * wz[dz];
                for dx in 0..4 {
                    w[dx + 4 * dy + 16 * dz] = wx[dx] * wxy;
                }
            }
        }
        let base = (bx * ny + by) * nz + bz;
        Sw {
            base: base as u32,
            w,
        }
    }

    #[inline]
    fn eval_sw(&self, c: &[f32], sw: &Sw) -> Vec3 {
        let base = sw.base as usize;
        let mut d = Vec3::ZERO;
        for k in 0..64 {
            let n = (base + self.off[k]) * 3;
            let w = sw.w[k];
            d.x += w * c[n];
            d.y += w * c[n + 1];
            d.z += w * c[n + 2];
        }
        d
    }

    #[inline]
    fn eval(&self, c: &[f32], p: Vec3) -> Vec3 {
        if c.iter().all(|&v| v == 0.0) {
            return Vec3::ZERO;
        }
        self.eval_sw(c, &self.weights(p))
    }

    /// Hard mirror projection across the plane `x = 0` (the cage x-axis is symmetric).
    fn project_sym(&self, c: &mut [f32]) {
        let [nx, ny, nz] = self.dims;
        for ix in 0..nx {
            let mx = nx - 1 - ix;
            if mx < ix {
                continue;
            }
            for iy in 0..ny {
                for iz in 0..nz {
                    let a = ((ix * ny + iy) * nz + iz) * 3;
                    let b = ((mx * ny + iy) * nz + iz) * 3;
                    if a == b {
                        c[a] = 0.0;
                        continue;
                    }
                    let ax = 0.5 * (c[a] - c[b]);
                    let ay = 0.5 * (c[a + 1] + c[b + 1]);
                    let az = 0.5 * (c[a + 2] + c[b + 2]);
                    c[a] = ax;
                    c[a + 1] = ay;
                    c[a + 2] = az;
                    c[b] = -ax;
                    c[b + 1] = ay;
                    c[b + 2] = az;
                }
            }
        }
    }

    /// Hessian application of the bending energy `(lam/2) sum (second difference)^2`
    /// along all three cage axes (free ends: linear fields cost nothing).
    fn apply_smooth(&self, c: &[f32], out: &mut [f32], lam: f32) {
        let [nx, ny, nz] = self.dims;
        let sx = ny * nz;
        let sy = nz;
        out.fill(0.0);
        if lam <= 0.0 {
            return;
        }
        // x lines
        for iy in 0..ny {
            for iz in 0..nz {
                let base = iy * sy + iz;
                for ix in 1..nx - 1 {
                    let a = (base + (ix - 1) * sx) * 3;
                    let b = (base + ix * sx) * 3;
                    let d = (base + (ix + 1) * sx) * 3;
                    for k in 0..3 {
                        let d2 = c[a + k] - 2.0 * c[b + k] + c[d + k];
                        out[a + k] += lam * d2;
                        out[b + k] -= 2.0 * lam * d2;
                        out[d + k] += lam * d2;
                    }
                }
            }
        }
        // y lines
        for ix in 0..nx {
            for iz in 0..nz {
                let base = ix * sx + iz;
                for iy in 1..ny - 1 {
                    let a = (base + (iy - 1) * sy) * 3;
                    let b = (base + iy * sy) * 3;
                    let d = (base + (iy + 1) * sy) * 3;
                    for k in 0..3 {
                        let d2 = c[a + k] - 2.0 * c[b + k] + c[d + k];
                        out[a + k] += lam * d2;
                        out[b + k] -= 2.0 * lam * d2;
                        out[d + k] += lam * d2;
                    }
                }
            }
        }
        // z lines
        for ix in 0..nx {
            for iy in 0..ny {
                let base = ix * sx + iy * sy;
                for iz in 1..nz - 1 {
                    let a = (base + iz - 1) * 3;
                    let b = (base + iz) * 3;
                    let d = (base + iz + 1) * 3;
                    for k in 0..3 {
                        let d2 = c[a + k] - 2.0 * c[b + k] + c[d + k];
                        out[a + k] += lam * d2;
                        out[b + k] -= 2.0 * lam * d2;
                        out[d + k] += lam * d2;
                    }
                }
            }
        }
    }

    /// Cell deformation gradient `F = I + J` (columns F_x, F_y, F_z).
    fn cell_f(&self, c: &[f32], ix: usize, iy: usize, iz: usize, out: &mut [f32; 12]) {
        let [_, ny, nz] = self.dims;
        let sx = ny * nz;
        let sy = nz;
        let base = |i: usize, j: usize, k: usize| (i * sx + j * sy + k) * 3;
        let k = 1.0 / (4.0 * self.q);
        // x column: edges (i -> i+1) for j, j+1 and k, k+1
        let mut fx = [0.0f32; 3];
        for &(dj, dk) in &[(0, 0), (1, 0), (0, 1), (1, 1)] {
            let a = base(ix, iy + dj, iz + dk);
            let b = base(ix + 1, iy + dj, iz + dk);
            for m in 0..3 {
                fx[m] += c[b + m] - c[a + m];
            }
        }
        let mut fy = [0.0f32; 3];
        for &(di, dk) in &[(0, 0), (1, 0), (0, 1), (1, 1)] {
            let a = base(ix + di, iy, iz + dk);
            let b = base(ix + di, iy + 1, iz + dk);
            for m in 0..3 {
                fy[m] += c[b + m] - c[a + m];
            }
        }
        let mut fz = [0.0f32; 3];
        for &(di, dj) in &[(0, 0), (1, 0), (0, 1), (1, 1)] {
            let a = base(ix + di, iy + dj, iz);
            let b = base(ix + di, iy + dj, iz + 1);
            for m in 0..3 {
                fz[m] += c[b + m] - c[a + m];
            }
        }
        for m in 0..3 {
            out[m] = fx[m] * k + if m == 0 { 1.0 } else { 0.0 };
            out[4 + m] = fy[m] * k + if m == 1 { 1.0 } else { 0.0 };
            out[8 + m] = fz[m] * k + if m == 2 { 1.0 } else { 0.0 };
        }
    }

    /// Linearized ARAP / elastic gradient: `lam * sum_cells ||F - I||_F^2` where `F` is the cell
    /// deformation gradient. Applied to a displacement field it is the elastic Hessian; applied to
    /// the current displacement it would be the gradient (the solver only needs the quadratic form
    /// because the regularization acts on the round increment).
    fn arap_apply(&self, c: &[f32], out: &mut [f32], lam: f32) {
        let [nx, ny, nz] = self.dims;
        out.fill(0.0);
        if lam <= 0.0 {
            return;
        }
        let sx = ny * nz;
        let sy = nz;
        let base = |i: usize, j: usize, k: usize| (i * sx + j * sy + k) * 3;
        let k_scale = lam / (2.0 * self.q);
        for ix in 0..nx - 1 {
            for iy in 0..ny - 1 {
                for iz in 0..nz - 1 {
                    let mut f = [0f32; 12];
                    self.cell_f(c, ix, iy, iz, &mut f);
                    // columns of J = F - I
                    let mut cols = [[0f32; 3]; 3];
                    for (col_idx, col) in cols.iter_mut().enumerate() {
                        let fo = col_idx * 4;
                        for m in 0..3 {
                            let ident = if m == col_idx { 1.0 } else { 0.0 };
                            col[m] = (f[fo + m] - ident) * k_scale;
                        }
                    }
                    // x edges: + at i+1, - at i
                    for &(dj, dk) in &[(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                        let a = base(ix, iy + dj, iz + dk);
                        let b = base(ix + 1, iy + dj, iz + dk);
                        for m in 0..3 {
                            out[b + m] += cols[0][m];
                            out[a + m] -= cols[0][m];
                        }
                    }
                    for &(di, dk) in &[(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                        let a = base(ix + di, iy, iz + dk);
                        let b = base(ix + di, iy + 1, iz + dk);
                        for m in 0..3 {
                            out[b + m] += cols[1][m];
                            out[a + m] -= cols[1][m];
                        }
                    }
                    for &(di, dj) in &[(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                        let a = base(ix + di, iy + dj, iz);
                        let b = base(ix + di, iy + dj, iz + 1);
                        for m in 0..3 {
                            out[b + m] += cols[2][m];
                            out[a + m] -= cols[2][m];
                        }
                    }
                }
            }
        }
    }
}

// ===========================================================================
// Constrained least squares
// ===========================================================================

#[derive(Clone, Copy, Debug)]
struct Row {
    u: Vec3,
    q: f32,
    r: f32,
}

struct Problem<'a> {
    cage: &'a Cage,
    sws: &'a [Sw],
    rows: &'a [Row],
    row_off: &'a [u32],
    lam_smooth: f32,
    lam_arap: f32,
    sym_hard: bool,
    lam_sym: f32,
}

impl Problem<'_> {
    fn project(&self, v: &mut [f32]) {
        if self.sym_hard {
            self.cage.project_sym(v);
        }
    }

    fn accumulate_groups(&self, g0: usize, g1: usize, x: &[f32], out: &mut [f32], with_r: bool) {
        let cage = self.cage;
        for g in g0..g1 {
            let sw = &self.sws[g];
            let r0 = self.row_off[g] as usize;
            let r1 = self.row_off[g + 1] as usize;
            if r0 == r1 {
                continue;
            }
            let d = cage.eval_sw(x, sw);
            let base = sw.base as usize;
            for row in &self.rows[r0..r1] {
                let proj = row.u.dot(d) + if with_r { row.r } else { 0.0 };
                let a = row.q * proj;
                let v = row.u * a;
                for k in 0..64 {
                    let n = (base + cage.off[k]) * 3;
                    let w = sw.w[k];
                    out[n] += w * v.x;
                    out[n + 1] += w * v.y;
                    out[n + 2] += w * v.z;
                }
            }
        }
    }

    /// `out += sum_rows q (u·d_i + r) u ⊗ B_i` (`d_i` is the cage displacement of the sample,
    /// `with_r = false` drops `r` and gives the data Hessian application). Grouped by sample and
    /// evaluated in parallel chunks with thread-local accumulators.
    fn data_op(&self, x: &[f32], out: &mut [f32], with_r: bool) {
        let n = out.len();
        let ng = self.sws.len();
        if ng == 0 {
            return;
        }
        let threads = rayon::current_num_threads().clamp(1, 16);
        let chunks = threads.min(ng);
        let per = ng.div_ceil(chunks);
        let partials: Vec<Vec<f32>> = (0..chunks)
            .into_par_iter()
            .map(|c| {
                let mut local = vec![0f32; n];
                let g0 = c * per;
                let g1 = ((c + 1) * per).min(ng);
                self.accumulate_groups(g0, g1, x, &mut local, with_r);
                local
            })
            .collect();
        for p in partials {
            for i in 0..n {
                out[i] += p[i];
            }
        }
    }

    /// Data gradient at a zero displacement: `sum_rows q r u ⊗ B_i` (the residual is linear in
    /// the round increment, while the regularization acts on the cumulative displacement).
    fn data_grad_zero(&self, out: &mut [f32]) {
        let cage = self.cage;
        for (g, sw) in self.sws.iter().enumerate() {
            let r0 = self.row_off[g] as usize;
            let r1 = self.row_off[g + 1] as usize;
            if r0 == r1 {
                continue;
            }
            let base = sw.base as usize;
            for row in &self.rows[r0..r1] {
                let v = row.u * (row.q * row.r);
                for k in 0..64 {
                    let n = (base + cage.off[k]) * 3;
                    let w = sw.w[k];
                    out[n] += w * v.x;
                    out[n + 1] += w * v.y;
                    out[n + 2] += w * v.z;
                }
            }
        }
    }

    fn sym_op(&self, v: &[f32], out: &mut [f32]) {
        if self.lam_sym > 0.0 {
            for i in 0..v.len() {
                out[i] += self.lam_sym * v[i];
            }
            let mut p = v.to_vec();
            self.cage.project_sym(&mut p);
            for i in 0..v.len() {
                out[i] -= self.lam_sym * p[i];
            }
        }
    }

    /// Gradient of the round objective at zero increment: only the data residual (the
    /// regularization acts on the increment `dx`, so it contributes no gradient at `dx = 0`).
    fn grad_at(&self, _c: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        self.data_grad_zero(out);
    }

    fn apply_hess(&self, x: &[f32], out: &mut [f32]) {
        let n = out.len();
        out.fill(0.0);
        self.data_op(x, out, false);
        let mut tmp = vec![0f32; n];
        self.cage.apply_smooth(x, &mut tmp, self.lam_smooth);
        for i in 0..n {
            out[i] += tmp[i];
        }
        self.cage.arap_apply(x, &mut tmp, self.lam_arap);
        for i in 0..n {
            out[i] += tmp[i];
        }
        self.sym_op(x, out);
    }

    /// Solves `A dx = -g(c)` (with `g(c)` the gradient of the objective at `c`) in the
    /// (optionally symmetry-projected) displacement space. Returns `(dx, iterations, rel_res)`.
    fn solve(&self, c: &[f32], max_iters: usize, tol: f32) -> (Vec<f32>, usize, f32) {
        let n = c.len();
        let mut g = vec![0f32; n];
        self.grad_at(c, &mut g);
        let mut b = vec![0f32; n];
        for i in 0..n {
            b[i] = -g[i];
        }
        self.project(&mut b);
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            let mut s = 0.0f64;
            for i in 0..a.len() {
                s += a[i] as f64 * b[i] as f64;
            }
            s
        };
        let bnorm = dot(&b, &b).sqrt();
        if bnorm < 1e-9 {
            return (vec![0f32; n], 0, 0.0);
        }
        let mut x = vec![0f32; n];
        let mut r = b.clone();
        let mut p = r.clone();
        let mut rs = dot(&r, &r);
        let mut ap = vec![0f32; n];
        let mut iters = 0usize;
        for it in 1..=max_iters {
            self.apply_hess(&p, &mut ap);
            self.project(&mut ap);
            let pap = dot(&p, &ap);
            if pap <= 1e-20 {
                break;
            }
            let alpha = rs / pap;
            for i in 0..n {
                x[i] += alpha as f32 * p[i];
                r[i] -= alpha as f32 * ap[i];
            }
            let rs_new = dot(&r, &r);
            iters = it;
            if (rs_new.sqrt() / bnorm) < tol as f64 {
                rs = rs_new;
                break;
            }
            let beta = (rs_new / rs) as f32;
            for i in 0..n {
                p[i] = r[i] + beta * p[i];
            }
            rs = rs_new;
        }
        (x, iters, (rs.sqrt() / bnorm) as f32)
    }
}

// ===========================================================================
// Resampling the field through the cage
// ===========================================================================

/// Dense copy of the source field used to resample it without per-sample hash lookups.
/// Only built when the occupied cell volume is moderate; otherwise the sparse accessor is used.
struct DenseField {
    lo: [i32; 3],
    dims: [usize; 3],
    h: f32,
    band_mm: f32,
    phi: Vec<f32>,
    labels: Vec<u16>,
}

impl DenseField {
    fn from_grid(grid: &Grid) -> Option<Self> {
        let mut keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
        keys.extend(grid.solid.iter_set());
        if keys.is_empty() {
            return None;
        }
        let mut kmin = [i32::MAX; 3];
        let mut kmax = [i32::MIN; 3];
        for k in &keys {
            for (a, v) in [k.x, k.y, k.z].into_iter().enumerate() {
                kmin[a] = kmin[a].min(v);
                kmax[a] = kmax[a].max(v);
            }
        }
        let bs = BS as i32;
        // one cell of padding on every side, filled with the outside value
        let lo = [kmin[0] * bs - 1, kmin[1] * bs - 1, kmin[2] * bs - 1];
        let hi = [kmax[0] * bs + bs, kmax[1] * bs + bs, kmax[2] * bs + bs];
        let dims = [
            (hi[0] - lo[0] + 1) as usize,
            (hi[1] - lo[1] + 1) as usize,
            (hi[2] - lo[2] + 1) as usize,
        ];
        let n = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))?;
        // 6 bytes per cell (phi f32 + label u16): 420 M cells ~ 2.5 GB, well inside the
        // 32 GB workstation budget; a wider field (e.g. a character with a long tail reaching
        // y +-530 mm) needs ~295 M cells and would otherwise fall back to the slow sparse
        // per-sample hash lookups.
        if n > 420_000_000 {
            return None;
        }
        let band_mm = grid.band_mm();
        let h = grid.h;
        let mut phi = vec![band_mm; n];
        let mut labels = vec![0u16; n];
        let sx = dims[1] * dims[2];
        let sy = dims[2];
        for key in grid.solid.iter_set() {
            let region = grid.solid_region.get(&key).copied().unwrap_or(0);
            let o = key.origin_cell();
            let bx = (o.x - lo[0]) as usize;
            let by = (o.y - lo[1]) as usize;
            let bz = (o.z - lo[2]) as usize;
            for lz in 0..BS {
                for ly in 0..BS {
                    let row = (bx) * sx + (by + ly) * sy + bz + lz;
                    for lx in 0..BS {
                        let idx = row + lx * sx;
                        phi[idx] = -band_mm;
                        labels[idx] = region;
                    }
                }
            }
        }
        for (key, block) in grid.blocks.iter() {
            let o = key.origin_cell();
            let bx = (o.x - lo[0]) as usize;
            let by = (o.y - lo[1]) as usize;
            let bz = (o.z - lo[2]) as usize;
            let lbl = block.labels.as_deref();
            for lz in 0..BS {
                for ly in 0..BS {
                    let row = bx * sx + (by + ly) * sy + bz + lz;
                    for lx in 0..BS {
                        let li = local_index(lx, ly, lz);
                        let idx = row + lx * sx;
                        phi[idx] = decode_code(block.phi[li], grid.band_cells) * h;
                        if let Some(l) = lbl {
                            labels[idx] = l[li];
                        }
                    }
                }
            }
        }
        Some(Self {
            lo,
            dims,
            h,
            band_mm,
            phi,
            labels,
        })
    }

    #[inline]
    fn sample(&self, q: Vec3) -> f32 {
        let fx = q.x / self.h - self.lo[0] as f32;
        let fy = q.y / self.h - self.lo[1] as f32;
        let fz = q.z / self.h - self.lo[2] as f32;
        let (dx, dy, dz) = (
            self.dims[0] as f32 - 1.0,
            self.dims[1] as f32 - 1.0,
            self.dims[2] as f32 - 1.0,
        );
        if fx < 0.0 || fy < 0.0 || fz < 0.0 || fx > dx || fy > dy || fz > dz {
            return self.band_mm;
        }
        let x0 = (fx.floor() as usize).min(self.dims[0] - 2);
        let y0 = (fy.floor() as usize).min(self.dims[1] - 2);
        let z0 = (fz.floor() as usize).min(self.dims[2] - 2);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;
        let sy = self.dims[2];
        let sx = self.dims[1] * sy;
        let i = x0 * sx + y0 * sy + z0;
        let p = &self.phi;
        let c00 = p[i] * (1.0 - tx) + p[i + sx] * tx;
        let c10 = p[i + sy] * (1.0 - tx) + p[i + sx + sy] * tx;
        let c01 = p[i + 1] * (1.0 - tx) + p[i + sx + 1] * tx;
        let c11 = p[i + sy + 1] * (1.0 - tx) + p[i + sx + sy + 1] * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }

    #[inline]
    fn label_at(&self, q: Vec3) -> u16 {
        let cx = (q.x / self.h).round() as i32 - self.lo[0];
        let cy = (q.y / self.h).round() as i32 - self.lo[1];
        let cz = (q.z / self.h).round() as i32 - self.lo[2];
        if cx < 0
            || cy < 0
            || cz < 0
            || cx as usize >= self.dims[0]
            || cy as usize >= self.dims[1]
            || cz as usize >= self.dims[2]
        {
            return 0;
        }
        let idx =
            cx as usize * self.dims[1] * self.dims[2] + cy as usize * self.dims[2] + cz as usize;
        self.labels[idx]
    }
}

enum BlockOut {
    Empty,
    Solid(u16),
    Band {
        code: Box<[i16; BS3]>,
        labels: Option<Box<[u16; BS3]>>,
    },
}

#[inline]
fn field_sample(grid: &Grid, dense: Option<&DenseField>, q: Vec3) -> f32 {
    match dense {
        Some(d) => d.sample(q),
        None => grid.sample(q),
    }
}

#[inline]
fn field_label(grid: &Grid, dense: Option<&DenseField>, q: Vec3, h: f32) -> u16 {
    match dense {
        Some(d) => d.label_at(q),
        None => grid.label_at((q / h).round().as_ivec3()),
    }
}

fn warp_block(
    base: &Grid,
    dense: Option<&DenseField>,
    key: BlockKey,
    disp: &(impl Fn(Vec3) -> Vec3 + Sync),
) -> BlockOut {
    let h = base.h;
    let band = base.band_cells;
    let origin = key.origin_cell();
    let mut vals = [0f32; BS3];
    let mut labels = Box::new([0u16; BS3]);
    let mut any_label = false;
    for lz in 0..BS {
        for ly in 0..BS {
            for lx in 0..BS {
                let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                let p = c.as_vec3() * h;
                // inverse of the forward map `q -> q + d(q)`: one fixed-point correction
                let q = p - disp(p - disp(p));
                let phi = field_sample(base, dense, q);
                let idx = local_index(lx, ly, lz);
                vals[idx] = phi;
                if phi < 0.0 {
                    let lab = field_label(base, dense, q, h);
                    labels[idx] = lab;
                    any_label |= lab != 0;
                }
            }
        }
    }
    let mut code = Box::new([0i16; BS3]);
    let mut all_pos = true;
    let mut all_neg = true;
    for i in 0..BS3 {
        let cd = encode_phi(vals[i] / h, band);
        code[i] = cd;
        if cd != CODE_MAX {
            all_pos = false;
        }
        if cd != -CODE_MAX {
            all_neg = false;
        }
    }
    if all_pos {
        return BlockOut::Empty;
    }
    if all_neg {
        let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
        for &l in labels.iter() {
            *counts.entry(l).or_insert(0) += 1;
        }
        let region = counts
            .into_iter()
            .max_by_key(|&(id, c)| (c, std::cmp::Reverse(id)))
            .map(|(id, _)| id)
            .unwrap_or(0);
        return BlockOut::Solid(region);
    }
    BlockOut::Band {
        code,
        labels: if any_label { Some(labels) } else { None },
    }
}

/// Resamples `base` through a smooth displacement field: `phi'(p) = phi(p - d(p))`.
///
/// Only blocks whose image may touch the old narrow band are evaluated cell by cell; the rest
/// are classified as solid/empty from their mapped corners. Old solid blocks stay solid. Region
/// labels of inside cells are taken from the nearest source cell.
fn warp_grid(
    base: &Grid,
    dense: Option<&DenseField>,
    disp: &(impl Fn(Vec3) -> Vec3 + Sync),
    max_disp_mm: f32,
) -> Grid {
    let h = base.h;
    let bs = BS as f32 * h;
    let band_mm = base.band_mm();
    let mut out = Grid::new(h, base.band_cells);
    out.regions = base.regions.clone();
    out.styles = base.styles.clone();

    let band_keys: Vec<BlockKey> = base.blocks.keys().copied().collect();
    let band_set: std::collections::HashSet<BlockKey> = band_keys.iter().copied().collect();
    if band_keys.is_empty() {
        return out;
    }
    let mut kmin = [i32::MAX; 3];
    let mut kmax = [i32::MIN; 3];
    for k in &band_keys {
        for (a, v) in [k.x, k.y, k.z].into_iter().enumerate() {
            kmin[a] = kmin[a].min(v);
            kmax[a] = kmax[a].max(v);
        }
    }
    let pad_blocks = ((max_disp_mm + band_mm + 3.0 * h) / bs).ceil() as i32 + 1;
    let lo = BlockKey::new(
        kmin[0] - pad_blocks,
        kmin[1] - pad_blocks,
        kmin[2] - pad_blocks,
    );
    let hi = BlockKey::new(
        kmax[0] + pad_blocks,
        kmax[1] + pad_blocks,
        kmax[2] + pad_blocks,
    );
    out.ensure_bounds(lo, hi);

    // Old solid blocks stay solid; candidates inside the shell overwrite this below when they
    // are no longer solid.
    for key in base.solid.iter_set() {
        out.set_solid(key, base.solid_region.get(&key).copied().unwrap_or(0));
    }

    // A block needs per-cell evaluation when its mapped image (the AABB of the mapped corners,
    // plus the trilinear reach and a small nonlinearity margin) intersects any old band block.
    let reach = 2.0 * h + 4.0;
    let touches_band = |lo_q: Vec3, hi_q: Vec3| -> bool {
        let m = Vec3::splat(reach);
        let a = cell_to_block(((lo_q - m) / h).floor().as_ivec3());
        let b = cell_to_block(((hi_q + m) / h).floor().as_ivec3());
        for bz in a.z..=b.z {
            for by in a.y..=b.y {
                for bx in a.x..=b.x {
                    if band_set.contains(&BlockKey::new(bx, by, bz)) {
                        return true;
                    }
                }
            }
        }
        false
    };

    let mut keys: Vec<BlockKey> = Vec::new();
    for kz in lo.z..=hi.z {
        for ky in lo.y..=hi.y {
            for kx in lo.x..=hi.x {
                keys.push(BlockKey::new(kx, ky, kz));
            }
        }
    }
    enum Pre {
        Empty,
        Solid(u16),
        Full(BlockKey),
    }
    let pre: Vec<(BlockKey, Pre)> = keys
        .par_iter()
        .map(|&key| {
            if band_set.contains(&key) {
                return (key, Pre::Full(key));
            }
            let o = key.origin_cell().as_vec3() * h;
            let mut lo_q = Vec3::splat(f32::INFINITY);
            let mut hi_q = Vec3::splat(f32::NEG_INFINITY);
            let mut qc = Vec3::ZERO;
            for i in 0..9 {
                let p = if i == 8 {
                    o + Vec3::splat(0.5 * bs)
                } else {
                    o + Vec3::new(
                        ((i & 1) as f32) * bs,
                        (((i >> 1) & 1) as f32) * bs,
                        (((i >> 2) & 1) as f32) * bs,
                    )
                };
                let q = p - disp(p);
                if i == 8 {
                    qc = q;
                } else {
                    lo_q = lo_q.min(q);
                    hi_q = hi_q.max(q);
                }
            }
            if touches_band(lo_q, hi_q) {
                (key, Pre::Full(key))
            } else if field_sample(base, dense, qc) < 0.0 {
                let lab = field_label(base, dense, qc, h);
                (key, Pre::Solid(lab))
            } else {
                (key, Pre::Empty)
            }
        })
        .collect();
    let mut full: Vec<BlockKey> = Vec::new();
    for (key, kind) in &pre {
        match kind {
            Pre::Empty => out.set_empty(*key),
            Pre::Solid(r) => out.set_solid(*key, *r),
            Pre::Full(k) => full.push(*k),
        }
    }
    if full.is_empty() {
        return out;
    }
    let blocks: Vec<(BlockKey, BlockOut)> = full
        .par_iter()
        .map(|&key| (key, warp_block(base, dense, key, disp)))
        .collect();
    if std::env::var_os("AI_SCULPT_DEBUG").is_some() {
        eprintln!(
            "warp_grid: band {} solid {} candidates {} full {}",
            band_keys.len(),
            base.solid.count_ones(),
            keys.len(),
            full.len()
        );
    }
    for (key, bo) in blocks {
        match bo {
            BlockOut::Empty => out.set_empty(key),
            BlockOut::Solid(r) => out.set_solid(key, r),
            BlockOut::Band { code, labels } => out.set_band(key, BandBlock { phi: code, labels }),
        }
    }
    out
}

// ===========================================================================
// Metrics
// ===========================================================================

fn r4(x: f32) -> f32 {
    (x as f64 * 1e4).round() as f32 / 1e4
}

fn r2(x: f32) -> f32 {
    (x as f64 * 1e2).round() as f32 / 1e2
}

/// Silhouette landmark errors (mm) between the model and target masks: the four extreme
/// points (top, bottom, left, right) of each silhouette.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LandmarkErrors {
    pub top_mm: f32,
    pub bottom_mm: f32,
    pub left_mm: f32,
    pub right_mm: f32,
    pub mean_mm: f32,
}

/// Silhouette metrics of one view.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ViewMetrics {
    pub iou_target: f32,
    pub iou_raw: f32,
    pub chamfer_target_mm: f32,
    pub chamfer_raw_mm: f32,
    pub miss_target_px: usize,
    pub extra_target_px: usize,
    pub landmarks: LandmarkErrors,
}

/// Flips a mask horizontally (3D mirror across the plane `x = 0` for the front/back views).
pub fn mirror_mask(m: &Mask) -> Mask {
    let (w, h) = (m.width, m.height);
    let mut data = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            data[x + y * w] = m.data[(w - 1 - x) + y * w];
        }
    }
    Mask::new(w, h, data)
}

fn mask_landmarks(m: &Mask) -> Option<[(f32, f32); 4]> {
    // Extreme landmarks over 3-pixel bands: a 1-pixel spike cannot move them, while a real
    // protrusion or a missing foot still shows up.
    let [x0, y0, x1, y1] = m.bbox()?;
    let (w, h) = (m.width, m.height);
    let band = 3usize;
    let band_mean = |rows: &[usize], cols: &[usize], along_x: bool| -> f32 {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for &y in rows {
            if y >= h {
                continue;
            }
            for &x in cols {
                if x < w && m.get(x, y) {
                    sum += if along_x { x as f64 } else { y as f64 };
                    n += 1;
                }
            }
        }
        if n > 0 {
            (sum / n as f64) as f32 + 0.5
        } else {
            0.0
        }
    };
    let top_rows: Vec<usize> = (y0..(y0 + band).min(h)).collect();
    let bot_rows: Vec<usize> =
        (y1.saturating_sub(band - 1)..=y1.min(h.saturating_sub(1))).collect();
    let left_cols: Vec<usize> = (x0..(x0 + band).min(w)).collect();
    let right_cols: Vec<usize> =
        (x1.saturating_sub(band - 1)..=x1.min(w.saturating_sub(1))).collect();
    let all_x: Vec<usize> = (0..w).collect();
    let all_y: Vec<usize> = (0..h).collect();
    let top_x = band_mean(&top_rows, &all_x, true);
    let bot_x = band_mean(&bot_rows, &all_x, true);
    let left_y = band_mean(&all_y, &left_cols, false);
    let right_y = band_mean(&all_y, &right_cols, false);
    Some([
        (top_x, y0 as f32 + 0.5),
        (bot_x, y1 as f32 + 0.5),
        (x0 as f32 + 0.5, left_y),
        (x1 as f32 + 0.5, right_y),
    ])
}

fn landmark_errors(model: &Mask, target: &Mask, sx: f32, sy: f32) -> LandmarkErrors {
    let (Some(a), Some(b)) = (mask_landmarks(model), mask_landmarks(target)) else {
        return LandmarkErrors::default();
    };
    let dist = |i: usize| -> f32 {
        let dx = (a[i].0 - b[i].0) * sx;
        let dy = (a[i].1 - b[i].1) * sy;
        (dx * dx + dy * dy).sqrt()
    };
    let (t, bo, l, r) = (dist(0), dist(1), dist(2), dist(3));
    LandmarkErrors {
        top_mm: r2(t),
        bottom_mm: r2(bo),
        left_mm: r2(l),
        right_mm: r2(r),
        mean_mm: r2((t + bo + l + r) * 0.25),
    }
}

/// One evidence view of the smooth refinement: geometry plus the agreed target silhouette.
pub struct RefineView<'a> {
    /// View name (`front`, `left`, `right`, `back`).
    pub view: &'a str,
    /// Reference geometry and **target** silhouette (`image.mask` is the agreed target).
    pub image: &'a RefImage,
    /// Raw evidence silhouette (for the `iou_raw` metric); `None` falls back to the target.
    pub raw: Option<&'a Mask>,
    pub weight: f32,
}

/// Symmetry handling across the plane `x = 0` (left/right mirror).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Symmetry {
    /// No symmetry constraint.
    Off,
    /// Hard mirror symmetry of the cage displacement (`left`/`right` and `front`/`back` agree).
    Strict,
    /// Soft prior: antisymmetric displacement is penalized (`sym_weight`), evidence wins.
    Soft,
    /// `Strict` when the front/back targets are mirror-symmetric (IoU ≥ 0.992), else `Soft`.
    Auto,
}

/// Options of the smooth cage refinement.
#[derive(Clone, Debug)]
pub struct RefineOptions {
    /// Outer rounds (each re-measures the warped silhouette; 0 disables the refinement).
    pub rounds: usize,
    /// Control lattice spacing in mm.
    pub cage_mm: f32,
    /// Maximum CG iterations per round.
    pub cg_iters: usize,
    /// Maximum number of surface samples.
    pub max_samples: usize,
    /// Bending (second-difference) weight relative to the mean data diagonal.
    pub smooth: f32,
    /// ARAP weight relative to the mean data diagonal (scaled by `cage_mm²`).
    pub arap: f32,
    /// Symmetry mode.
    pub symmetry: Symmetry,
    /// Soft symmetry weight (relative to the mean data diagonal), used by `Soft`.
    pub sym_weight: f32,
    /// Half-width of the contour band (pixels) of the current model silhouette.
    pub contour_px: f32,
    /// Width of the normal-alignment weight `exp(-(n·dir / sigma)^2)`.
    pub normal_sigma: f32,
    /// Weight of the weak depth pin on contour rows (relative to the row weight).
    pub depth: f32,
    /// Per-round decay of the regularization weights (`1, decay, decay², …`). The default `1.0`
    /// keeps the weights constant; decaying so far that the weights vanish makes conflicting
    /// constraints oscillate, so it is kept as an option only.
    pub reg_decay: f32,
    /// Maximum displacement of a control point per round, mm (bounds every point's move because
    /// the B-spline weights are non-negative and sum to one).
    pub max_step_mm: f32,
    /// Maximum residual (contour distance) used by a single round, mm.
    pub max_residual_mm: f32,
    /// Gaussian blur of the target signed distance, pixels.
    pub blur_px: f32,
    /// Add dense per-pixel silhouette-contour constraints (one per boundary pixel of the model
    /// mask, anchored at the tangency point of its viewing ray). Meant for fine polish rounds.
    pub dense_contour: bool,
    /// Maximum residual of the dense contour constraints, mm.
    pub dense_max_mm: f32,
    /// Redistance the returned field by fast sweeping (`|grad phi| = 1`, the zero level set is
    /// preserved): removes the cell-scale shading ripples left by resampling the warped field.
    pub redistance: bool,
}

impl RefineOptions {
    /// Coarse stage: large control cage (22 mm), strong regularization, sample-based contour
    /// and interior-retraction constraints (residuals up to 20 mm, 45 mm control steps).
    pub fn coarse() -> Self {
        Self {
            rounds: 3,
            cage_mm: 22.0,
            cg_iters: 80,
            max_samples: 170_000,
            smooth: 0.3,
            arap: 0.4,
            symmetry: Symmetry::Auto,
            sym_weight: 0.25,
            contour_px: 1.5,
            normal_sigma: 0.22,
            depth: 0.05,
            reg_decay: 1.0,
            max_step_mm: 45.0,
            max_residual_mm: 20.0,
            blur_px: 0.8,
            dense_contour: false,
            dense_max_mm: 6.0,
            redistance: false,
        }
    }

    /// Fine stage: smaller cage (16 mm), weaker regularization, dense per-pixel contour
    /// constraints and smaller steps (residuals up to 12 mm, 18 mm control steps).
    pub fn fine() -> Self {
        Self {
            rounds: 2,
            cage_mm: 16.0,
            cg_iters: 60,
            max_samples: 220_000,
            smooth: 0.12,
            arap: 0.18,
            symmetry: Symmetry::Auto,
            sym_weight: 0.25,
            contour_px: 1.5,
            normal_sigma: 0.22,
            depth: 0.05,
            reg_decay: 1.0,
            max_step_mm: 18.0,
            max_residual_mm: 12.0,
            blur_px: 0.8,
            dense_contour: true,
            dense_max_mm: 6.0,
            redistance: true,
        }
    }
}

impl Default for RefineOptions {
    fn default() -> Self {
        Self::coarse()
    }
}

/// Log of one refinement round.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RoundLog {
    pub round: usize,
    pub constraints: usize,
    pub samples: usize,
    pub cg_iters: usize,
    pub cg_rel_residual: f32,
    pub max_step_mm: f32,
    pub max_disp_mm: f32,
    pub mean_disp_mm: f32,
    pub iou_target: BTreeMap<String, f32>,
    pub iou_target_mean: f32,
    pub seconds: f32,
}

/// Timing of the refinement stages.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RefineTiming {
    pub samples_s: f32,
    pub solve_s: f32,
    pub warp_s: f32,
    pub update_s: f32,
    pub redistance_s: f32,
    pub metrics_s: f32,
    pub total_s: f32,
}

/// Report of the smooth refinement.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RefineReport {
    pub enabled: bool,
    pub skipped: Option<String>,
    pub rounds: usize,
    pub cage_mm: f32,
    pub cage: [usize; 3],
    pub symmetry: String,
    pub target_asymmetry: Option<f32>,
    pub samples: usize,
    pub crossings: usize,
    pub constraints_first: usize,
    pub before: BTreeMap<String, ViewMetrics>,
    pub after: BTreeMap<String, ViewMetrics>,
    pub before_mean_target: f32,
    pub after_mean_target: f32,
    pub before_mean_raw: f32,
    pub after_mean_raw: f32,
    pub max_disp_mm: f32,
    pub mean_disp_mm: f32,
    pub history: Vec<RoundLog>,
    pub timing: RefineTiming,
}

/// Result of [`smooth_refine`].
pub struct RefineOutput {
    pub grid: Grid,
    pub report: RefineReport,
}

struct ViewState<'a> {
    name: &'a str,
    image: &'a RefImage,
    raw: &'a Mask,
    weight: f32,
    dir: Vec3,
    u_hat: Vec3,
    v_hat: Vec3,
    sx: f32,
    sy: f32,
    px_mm: f32,
    target_sdf: MaskSdf,
}

fn view_metrics(model: &Mask, st: &ViewState) -> ViewMetrics {
    let target = &st.image.mask;
    let mut miss = 0usize;
    let mut extra = 0usize;
    for i in 0..model.data.len().min(target.data.len()) {
        let t = target.data[i];
        let m = model.data[i];
        if t && !m {
            miss += 1;
        } else if m && !t {
            extra += 1;
        }
    }
    ViewMetrics {
        iou_target: r4(iou_masks(model, target)),
        iou_raw: r4(iou_masks(model, st.raw)),
        chamfer_target_mm: r2(chamfer_mm(model, target, st.sx, st.sy)),
        chamfer_raw_mm: r2(chamfer_mm(model, st.raw, st.sx, st.sy)),
        miss_target_px: miss,
        extra_target_px: extra,
        landmarks: landmark_errors(model, target, st.sx, st.sy),
    }
}

fn iou_mean_of(map: &BTreeMap<String, f32>) -> f32 {
    if map.is_empty() {
        return 0.0;
    }
    map.values().sum::<f32>() / map.len() as f32
}

fn mean_of(map: &BTreeMap<String, ViewMetrics>, f: impl Fn(&ViewMetrics) -> f32) -> f32 {
    if map.is_empty() {
        return 0.0;
    }
    let s: f32 = map.values().map(f).sum();
    r4(s / map.len() as f32)
}

/// Smooth silhouette refinement of `base` (see the module docs). `progress(frac, message)` is
/// called at the start of every round.
pub fn smooth_refine(
    base: &Grid,
    views: &[RefineView],
    opts: &RefineOptions,
    progress: &mut dyn FnMut(f32, &str),
) -> RefineOutput {
    let t_all = Instant::now();
    let mut timing = RefineTiming::default();
    let mut report = RefineReport {
        enabled: true,
        rounds: opts.rounds,
        cage_mm: opts.cage_mm,
        ..Default::default()
    };
    let vs: Vec<ViewState> = views
        .iter()
        .map(|v| {
            let img = v.image;
            let (sx, sy) = img.pixel_mm();
            let px_mm = 0.5 * (sx + sy);
            ViewState {
                name: v.view,
                image: img,
                raw: v.raw.unwrap_or(&img.mask),
                weight: v.weight.max(0.0),
                dir: img.normal(),
                u_hat: img.rect.u_mm.normalize_or_zero(),
                v_hat: img.rect.v_mm.normalize_or_zero(),
                sx,
                sy,
                px_mm,
                target_sdf: MaskSdf::from_mask(&img.mask, px_mm, opts.blur_px),
            }
        })
        .collect();

    // Target asymmetry across the mirror plane x = 0: the front/back masks flip horizontally.
    let mut asym: Option<f32> = None;
    for v in views {
        if v.view == "front" || v.view == "back" {
            let m = &v.image.mask;
            let flipped = mirror_mask(m);
            let iou = iou_masks(m, &flipped);
            asym = Some(asym.map_or(iou, |a: f32| a.min(iou)));
        }
    }
    report.target_asymmetry = asym.map(r4);
    let (sym_hard, lam_sym_rel, sym_name) = match opts.symmetry {
        Symmetry::Off => (false, 0.0, "off"),
        Symmetry::Strict => (true, 0.0, "strict"),
        Symmetry::Soft => (false, opts.sym_weight, "soft"),
        Symmetry::Auto => {
            if asym.is_none_or(|a| a >= 0.992) {
                (true, 0.0, "strict")
            } else {
                (false, opts.sym_weight, "soft")
            }
        }
    };
    report.symmetry = sym_name.to_string();

    if vs.is_empty() || opts.rounds == 0 {
        report.skipped = Some(if vs.is_empty() {
            "no views".into()
        } else {
            "rounds = 0".into()
        });
        report.timing.total_s = r2(t_all.elapsed().as_secs_f32());
        return RefineOutput {
            grid: base.clone(),
            report,
        };
    }

    // ---- before metrics (the silhouettes are reused as the round-1 input) ----
    let mut masks_cur: Vec<Mask> = Vec::with_capacity(vs.len());
    {
        let t = Instant::now();
        let pts = inside_points(base);
        let solids: Vec<BlockKey> = base.solid.iter_set().collect();
        for st in &vs {
            let m = projected_mask_with(base, &pts, &solids, st.image, None);
            report
                .before
                .insert(st.name.to_string(), view_metrics(&m, st));
            masks_cur.push(m);
        }
        timing.metrics_s += t.elapsed().as_secs_f32();
    }
    report.before_mean_target = mean_of(&report.before, |m| m.iou_target);
    report.before_mean_raw = mean_of(&report.before, |m| m.iou_raw);

    // ---- surface samples and cage ----
    let t = Instant::now();
    let samples = surface_samples(base, opts.max_samples);
    timing.samples_s = t.elapsed().as_secs_f32();
    report.samples = samples.pos.len();
    report.crossings = samples.crossings;
    if samples.pos.is_empty() {
        report.skipped = Some("no surface samples".into());
        report.after = report.before.clone();
        report.after_mean_target = report.before_mean_target;
        report.after_mean_raw = report.before_mean_raw;
        report.timing = finish_timing(timing, t_all);
        return RefineOutput {
            grid: base.clone(),
            report,
        };
    }
    let dense = DenseField::from_grid(base);
    let bb = base.bounds_mm().unwrap_or(sculpt_sdf::Aabb::new(
        Vec3::splat(-100.0),
        Vec3::splat(100.0),
    ));
    let cage = Cage::new(bb.min, bb.max, opts.cage_mm, sym_hard);
    report.cage = cage.dims;
    let n_nodes = cage.nodes();
    let mut c_total = vec![0f32; n_nodes * 3];
    let mut grid_cur = base.clone();
    // Surface samples are material points tracked through the rounds: they move with the cage
    // and are projected back onto the zero level set of every warped field.
    let mut pos_cur = samples.pos.clone();
    let mut nrm_cur = samples.nrm.clone();
    // best round by mean target IoU: kept (cheap Arc clone) so late rounds cannot degrade it
    let mut best_iou = f32::NEG_INFINITY;
    let mut best_grid = base.clone();
    let mut best_masks: Option<Vec<Mask>> = None;
    let mut c_total_best = vec![0f32; n_nodes * 3];
    let mut stale_rounds = 0usize;

    for round in 1..=opts.rounds {
        let t_round = Instant::now();
        progress(
            (round - 1) as f32 / opts.rounds as f32,
            &format!("round {round}/{}", opts.rounds),
        );
        // ---- current silhouette SDFs (from the masks measured on grid_cur) ----
        let t_m = Instant::now();
        let model_sdfs: Vec<MaskSdf> = masks_cur
            .iter()
            .zip(&vs)
            .map(|(m, st)| MaskSdf::from_mask(m, st.px_mm, 0.0))
            .collect();
        timing.metrics_s += t_m.elapsed().as_secs_f32();

        let mut sws: Vec<Sw> = Vec::new();
        let mut rows: Vec<Row> = Vec::new();
        let mut row_off: Vec<u32> = vec![0];

        // ---- (A) contour + interior-retraction constraints from fresh surface samples ----
        // Surface samples on the current zero level set: rim samples (normal perpendicular to the
        // view, projection on the current silhouette boundary) move to the target contour;
        // interior samples whose projection falls into a background pixel of the target (gaps or
        // protrusions) are retracted towards the nearest target silhouette.
        let band_px = opts.contour_px;
        for i in 0..pos_cur.len() {
            let p = pos_cur[i];
            let n = nrm_cur[i];
            let start = rows.len();
            for (vi, st) in vs.iter().enumerate() {
                if st.weight <= 0.0 {
                    continue;
                }
                let Some([px, py]) = st.image.world_to_pixel(p) else {
                    continue;
                };
                if px < -2.0
                    || py < -2.0
                    || px > st.image.width as f32 + 2.0
                    || py > st.image.height as f32 + 2.0
                {
                    continue;
                }
                let (psi_m, _) = model_sdfs[vi].sample(px, py);
                let inside_px = -psi_m / st.px_mm;
                let gate_c = (-(psi_m / (band_px * st.px_mm)).powi(2)).exp();
                let gate_n = (-(n.dot(st.dir) / opts.normal_sigma).powi(2)).exp();
                let w_rim = st.weight * gate_c * gate_n;
                let mut w_extra = 0.0f32;
                let mut psi_t = f32::INFINITY;
                let mut gr = [0f32; 2];
                if w_rim >= 0.03 || inside_px > 0.9 {
                    let (pt, g) = st.target_sdf.sample(px, py);
                    psi_t = pt;
                    gr = g;
                    if inside_px > 0.9 && psi_t > 0.35 * st.px_mm {
                        w_extra = st.weight * ((inside_px - 0.9) / 0.9).clamp(0.0, 1.0);
                    }
                }
                let w = w_rim.max(w_extra);
                if w < 0.03 || !psi_t.is_finite() {
                    continue;
                }
                let a = st.u_hat * (gr[0] / st.sx) + st.v_hat * (gr[1] / st.sy);
                let al = a.length();
                if al < 1e-5 {
                    continue;
                }
                let r = (psi_t / al.max(0.6)).clamp(-opts.max_residual_mm, opts.max_residual_mm);
                rows.push(Row {
                    u: a / al,
                    q: w * w,
                    r,
                });
                if opts.depth > 0.0 {
                    rows.push(Row {
                        u: st.dir,
                        q: w * w * opts.depth,
                        r: 0.0,
                    });
                }
            }
            if rows.len() > start {
                sws.push(cage.weights(p));
                row_off.push(rows.len() as u32);
            }
        }
        // ---- (A2) dense silhouette-contour constraints (optional polish) ----
        // For every boundary pixel of the current model mask the viewing ray is scanned for its
        // minimum of the field (the tangency point, where the silhouette is formed). Pixels whose
        // ray only grazes the surface (|min phi| small) give one constraint that moves that 3D
        // point so its projection lands on the nearest target contour.
        if opts.dense_contour {
            let dir_axis = |d: Vec3| -> (usize, f32) {
                if d.x.abs() > 0.5 {
                    (0, d.x.signum())
                } else if d.y.abs() > 0.5 {
                    (1, d.y.signum())
                } else {
                    (2, d.z.signum())
                }
            };
            let bb_cur = grid_cur.bounds_mm().unwrap_or(bb);
            let step = 0.5 * grid_cur.h;
            for (vi, st) in vs.iter().enumerate() {
                if st.weight <= 0.0 {
                    continue;
                }
                let boundary = crate::mask::boundary_pixels(&masks_cur[vi]);
                let (axis, sign) = dir_axis(st.dir);
                let ext_lo = bb_cur.min[axis] - 2.0 * grid_cur.h;
                let ext_hi = bb_cur.max[axis] + 2.0 * grid_cur.h;
                let (t_lo, t_hi) = if sign > 0.0 {
                    (ext_lo, ext_hi)
                } else {
                    (-ext_hi, -ext_lo)
                };
                let g = &grid_cur;
                let tgt = &st.target_sdf;
                let max_res = opts.dense_max_mm;
                let pts: Vec<(Vec3, Vec3, f32, f32)> = boundary
                    .par_iter()
                    .filter_map(|&(cx, cy)| {
                        let q0 = st.image.pixel_to_world(cx as f32 + 0.5, cy as f32 + 0.5);
                        let mut best_t = t_lo;
                        let mut best_v = f32::INFINITY;
                        let mut tt = t_lo;
                        while tt <= t_hi {
                            let v = g.sample(q0 + st.dir * tt);
                            if v < best_v {
                                best_v = v;
                                best_t = tt;
                            }
                            tt += step;
                        }
                        // only tangency rays define the silhouette; deep chords are skipped
                        if !(best_v > -1.5 && best_v < 1.5) {
                            return None;
                        }
                        let va = g.sample(q0 + st.dir * (best_t - step));
                        let vb = g.sample(q0 + st.dir * (best_t + step));
                        let denom = va - 2.0 * best_v + vb;
                        let mut t_star = best_t;
                        if denom > 1e-6 {
                            t_star = best_t + 0.5 * step * (va - vb) / denom;
                        }
                        let p = q0 + st.dir * t_star;
                        let (psi_t, gr) = tgt.sample(cx as f32 + 0.5, cy as f32 + 0.5);
                        let a = st.u_hat * (gr[0] / st.sx) + st.v_hat * (gr[1] / st.sy);
                        let al = a.length();
                        if al < 0.2 {
                            return None;
                        }
                        let u = a / al;
                        let r = psi_t.clamp(-max_res, max_res);
                        // fade tangency rays that only barely graze the surface
                        let w = st.weight * (1.0 - (best_v.abs() / 1.5).powi(2)).max(0.1);
                        Some((p, u, r, w))
                    })
                    .collect();
                for (p, u, r, w) in pts {
                    sws.push(cage.weights(p));
                    rows.push(Row { u, q: w * w, r });
                    if opts.depth > 0.0 {
                        rows.push(Row {
                            u: st.dir,
                            q: w * w * opts.depth,
                            r: 0.0,
                        });
                    }
                    row_off.push(rows.len() as u32);
                }
            }
        }
        let n_constraints = rows.len();
        if round == 1 {
            report.constraints_first = n_constraints;
        }
        if n_constraints == 0 {
            report.history.push(RoundLog {
                round,
                constraints: 0,
                samples: 0,
                ..Default::default()
            });
            break;
        }
        // ---- regularization weights from the mean data diagonal ----
        let mut diag_sum = 0f64;
        for (g, sw) in sws.iter().enumerate() {
            let w2: f64 = sw.w.iter().map(|&w| (w * w) as f64).sum();
            for row in &rows[row_off[g] as usize..row_off[g + 1] as usize] {
                diag_sum += (row.q * row.u.length_squared()) as f64 * w2;
            }
        }
        let d0 = (diag_sum / (3.0 * n_nodes as f64)).max(1e-6) as f32;
        let decay_w = if round <= 1 {
            1.0
        } else {
            opts.reg_decay.powi((round - 1) as i32)
        };
        let lam_smooth = decay_w * opts.smooth * d0;
        let lam_arap = decay_w * opts.arap * d0 * cage.q * cage.q / 3.0;
        let lam_sym = decay_w * lam_sym_rel * d0;
        // The regularization acts on the round increment `dx` (linearized ARAP, R = I): every
        // increment is smooth, so the cumulative displacement is smooth too, and at the fixed
        // point (dx -> 0) the contour residual is not biased by the regularizer.
        let t_s = Instant::now();
        let prob = Problem {
            cage: &cage,
            sws: &sws,
            rows: &rows,
            row_off: &row_off,
            lam_smooth,
            lam_arap,
            sym_hard,
            lam_sym,
        };
        let (mut dx, iters, rel) = prob.solve(&c_total, opts.cg_iters, 1e-3);
        timing.solve_s += t_s.elapsed().as_secs_f32();

        // ---- cap the step per control point, update the cage, warp the base field through it ----
        // The B-spline weights are non-negative and sum to one, so bounding every control point's
        // increment bounds the displacement of every point without throttling unrelated regions.
        let mut max_step = 0f32;
        for k in 0..n_nodes {
            let v = Vec3::new(dx[3 * k], dx[3 * k + 1], dx[3 * k + 2]);
            let l = v.length();
            if l > opts.max_step_mm && opts.max_step_mm > 0.0 {
                let s = opts.max_step_mm / l;
                dx[3 * k] *= s;
                dx[3 * k + 1] *= s;
                dx[3 * k + 2] *= s;
                max_step = max_step.max(opts.max_step_mm);
            } else {
                max_step = max_step.max(l);
            }
        }
        for i in 0..c_total.len() {
            c_total[i] += dx[i];
        }
        if sym_hard {
            cage.project_sym(&mut c_total);
        }
        // material displacement statistics and per-sample steps
        let weights_all: Vec<Sw> = pos_cur.iter().map(|&p| cage.weights(p)).collect();
        let mut max_disp = 0f32;
        let mut sum_disp = 0f64;
        let mut step_all = vec![Vec3::ZERO; pos_cur.len()];
        for (i, sw) in weights_all.iter().enumerate() {
            let dtot = cage.eval_sw(&c_total, sw);
            let l = dtot.length();
            max_disp = max_disp.max(l);
            sum_disp += l as f64;
            step_all[i] = cage.eval_sw(&dx, sw);
        }
        let tw = Instant::now();
        let grid_new = warp_grid(
            base,
            dense.as_ref(),
            &|p: Vec3| cage.eval(&c_total, p),
            max_disp * 1.1 + 2.0,
        );
        timing.warp_s += tw.elapsed().as_secs_f32();
        // move the tracked samples to the new zero level set
        let tc = Instant::now();
        let upd: Vec<(Vec3, Vec3)> = (0..pos_cur.len())
            .into_par_iter()
            .map(|i| {
                let mut p = pos_cur[i] + step_all[i];
                for _ in 0..2 {
                    let phi = grid_new.sample(p);
                    let g = grid_new.gradient(p);
                    let g2 = g.length_squared();
                    if g2 < 1e-6 {
                        break;
                    }
                    let mut d = g * (-phi / g2);
                    if d.length() > 4.0 {
                        d = d.normalize() * 4.0;
                    }
                    p += d;
                    if d.length_squared() < 1e-4 {
                        break;
                    }
                }
                let n = grid_new.gradient(p).try_normalize().unwrap_or(nrm_cur[i]);
                (p, n)
            })
            .collect();
        for (i, (p, n)) in upd.into_iter().enumerate() {
            pos_cur[i] = p;
            nrm_cur[i] = n;
        }
        timing.update_s += tc.elapsed().as_secs_f32();
        grid_cur = grid_new;

        // ---- round metrics; the fresh masks become the input silhouettes of the next round ----
        let tm = Instant::now();
        let pts = inside_points(&grid_cur);
        let solids: Vec<BlockKey> = grid_cur.solid.iter_set().collect();
        let mut masks_new: Vec<Mask> = Vec::with_capacity(vs.len());
        let mut iou_map: BTreeMap<String, f32> = BTreeMap::new();
        for st in &vs {
            let m = projected_mask_with(&grid_cur, &pts, &solids, st.image, None);
            iou_map.insert(st.name.to_string(), r4(iou_masks(&m, &st.image.mask)));
            masks_new.push(m);
        }
        let iou_mean = r4(iou_mean_of(&iou_map));
        if iou_mean > best_iou + 1e-4 {
            best_iou = iou_mean;
            best_grid = grid_cur.clone();
            best_masks = Some(masks_new.clone());
            c_total_best.copy_from_slice(&c_total);
            stale_rounds = 0;
        } else {
            stale_rounds += 1;
        }
        masks_cur = masks_new;
        timing.metrics_s += tm.elapsed().as_secs_f32();
        report.history.push(RoundLog {
            round,
            constraints: n_constraints,
            samples: sws.len(),
            cg_iters: iters,
            cg_rel_residual: (rel * 1e4).round() / 1e4,
            max_step_mm: r2(max_step),
            max_disp_mm: r2(max_disp),
            mean_disp_mm: r2((sum_disp / pos_cur.len().max(1) as f64) as f32),
            iou_target: iou_map,
            iou_target_mean: iou_mean,
            seconds: r2(t_round.elapsed().as_secs_f32()),
        });
        // stop once a round no longer improves the best mean target IoU (the best grid is kept)
        if stale_rounds >= 1 && round >= 2 {
            break;
        }
    }
    // final polish: restore the signed-distance property of the returned field (fast sweeping);
    // the zero level set is preserved, so the silhouettes stay the same while the normals become
    // smooth (no cell-scale shading bands after resampling)
    if opts.redistance && best_masks.is_some() {
        let t = Instant::now();
        best_grid.redistance_all();
        timing.redistance_s += t.elapsed().as_secs_f32();
        // measure the final silhouettes on exactly the field that is returned
        let tm = Instant::now();
        let pts = inside_points(&best_grid);
        let solids: Vec<BlockKey> = best_grid.solid.iter_set().collect();
        let masks_final: Vec<Mask> = vs
            .iter()
            .map(|st| projected_mask_with(&best_grid, &pts, &solids, st.image, None))
            .collect();
        best_masks = Some(masks_final);
        timing.metrics_s += tm.elapsed().as_secs_f32();
    }
    if let Some(masks) = &best_masks {
        for (st, m) in vs.iter().zip(masks) {
            report
                .after
                .insert(st.name.to_string(), view_metrics(m, st));
        }
    }
    if report.after.is_empty() {
        report.after = report.before.clone();
    }
    report.after_mean_target = mean_of(&report.after, |m| m.iou_target);
    report.after_mean_raw = mean_of(&report.after, |m| m.iou_raw);
    // final displacement statistics at the base sample positions
    let mut max_d = 0f32;
    let mut sum_d = 0f64;
    for p0 in &samples.pos {
        let l = cage.eval(&c_total_best, *p0).length();
        max_d = max_d.max(l);
        sum_d += l as f64;
    }
    report.max_disp_mm = r2(max_d);
    report.mean_disp_mm = r2((sum_d / samples.pos.len().max(1) as f64) as f32);
    report.timing = finish_timing(timing, t_all);
    progress(1.0, "done");
    RefineOutput {
        grid: best_grid,
        report,
    }
}

fn finish_timing(mut timing: RefineTiming, t_all: Instant) -> RefineTiming {
    timing.samples_s = r2(timing.samples_s);
    timing.solve_s = r2(timing.solve_s);
    timing.warp_s = r2(timing.warp_s);
    timing.update_s = r2(timing.update_s);
    timing.redistance_s = r2(timing.redistance_s);
    timing.metrics_s = r2(timing.metrics_s);
    timing.total_s = r2(t_all.elapsed().as_secs_f32());
    timing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::silhouette_metrics;
    use crate::store::RefImage;

    fn ellipse_mask(w: usize, h: usize, cx: f32, cy: f32, rx: f32, ry: f32) -> Mask {
        let mut data = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 + 0.5 - cx) / rx;
                let dy = (y as f32 + 0.5 - cy) / ry;
                if dx * dx + dy * dy <= 1.0 {
                    data[x + y * w] = true;
                }
            }
        }
        Mask::new(w, h, data)
    }

    #[test]
    fn mask_sdf_is_signed_and_smooth() {
        let m = ellipse_mask(64, 64, 32.0, 32.0, 20.0, 20.0);
        let sdf = MaskSdf::from_mask(&m, 1.0, 0.8);
        let (center, _) = sdf.sample(32.0, 32.0);
        // discrete boundary error of the pixel-square distance transform is ~±1.5 px
        assert!(center < -17.5 && center > -21.0, "center {center}");
        let (outside, _) = sdf.sample(58.0, 32.0);
        assert!((outside - 6.0).abs() < 1.5, "outside {outside}");
        let (left_out, g_left) = sdf.sample(2.0, 32.0);
        assert!((left_out - 10.0).abs() < 2.0, "left outside {left_out}");
        assert!(g_left[0] < -0.6, "left gradient {g_left:?}");
        // at the right edge (x = 52) the distance is ~0 and the gradient points outward
        let (edge, g) = sdf.sample(52.0, 32.0);
        assert!(edge.abs() < 1.5, "edge {edge}");
        assert!(g[0] > 0.7 && g[1].abs() < 0.3, "gradient {g:?}");
        let len = (g[0] * g[0] + g[1] * g[1]).sqrt();
        assert!((len - 1.0).abs() < 0.3, "gradient length {len}");
        // continuous through the boundary: small values on both sides
        let (a, _) = sdf.sample(50.0, 32.0);
        let (b, _) = sdf.sample(54.0, 32.0);
        assert!(a < 0.8 && a > -2.5, "just inside {a}");
        assert!(b > -0.8 && b < 2.5, "just outside {b}");
    }

    fn view_ref(view: &str, mask: Mask) -> RefImage {
        // orthographic views of a 120 mm tall, 120 mm wide box (2 mm per pixel, 60×60)
        let (origin, u_mm) = match view {
            "front" => (Vec3::new(-60.0, 0.0, 120.0), Vec3::new(120.0, 0.0, 0.0)),
            "back" => (Vec3::new(60.0, 0.0, 120.0), Vec3::new(-120.0, 0.0, 0.0)),
            "left" => (Vec3::new(0.0, -60.0, 120.0), Vec3::new(0.0, 120.0, 0.0)),
            _ => (Vec3::new(0.0, 60.0, 120.0), Vec3::new(0.0, -120.0, 0.0)),
        };
        RefImage {
            id: 0,
            view: view.to_string(),
            rect: WorldRect {
                origin,
                u_mm,
                v_mm: Vec3::new(0.0, 0.0, -120.0),
            },
            width: 60,
            height: 60,
            mask,
            source_path: String::new(),
            landmarks: vec![],
            feature_masks: vec![],
            rgb: None,
        }
    }

    #[test]
    fn smooth_refine_matches_ellipsoid_targets_and_stays_watertight() {
        use sculpt_sdf::Primitive;
        let mut grid = Grid::new(2.0, 3.0);
        grid.add_primitive(&Primitive::Sphere {
            center: [0.0, 0.0, 60.0],
            radius: 30.0,
        });
        let before = grid.extract_mesh();
        assert!(before.is_watertight(), "base mesh must be watertight");
        // targets: ellipsoid semi-axes (36, 26, 30) → 2 mm/px frames, centre (30, 30)
        let px = 2.0;
        let front_back = ellipse_mask(60, 60, 30.0, 30.0, 36.0 / px, 30.0 / px);
        let side = ellipse_mask(60, 60, 30.0, 30.0, 26.0 / px, 30.0 / px);
        let refs = [
            ("front", view_ref("front", front_back.clone())),
            ("back", view_ref("back", front_back.clone())),
            ("left", view_ref("left", side.clone())),
            ("right", view_ref("right", side.clone())),
        ];
        let views: Vec<RefineView> = refs
            .iter()
            .map(|(name, img)| RefineView {
                view: name,
                image: img,
                raw: None,
                weight: 1.0,
            })
            .collect();
        let iou0: Vec<f32> = refs
            .iter()
            .map(|(_, img)| silhouette_metrics(&grid, img).iou)
            .collect();
        let opts = RefineOptions {
            rounds: 4,
            cage_mm: 12.0,
            cg_iters: 80,
            max_samples: 20_000,
            smooth: 0.25,
            arap: 0.3,
            max_step_mm: 20.0,
            max_residual_mm: 15.0,
            ..Default::default()
        };
        let mut msgs = Vec::new();
        let out = smooth_refine(&grid, &views, &opts, &mut |f, m| {
            msgs.push((f, m.to_string()))
        });
        let rep = &out.report;
        assert!(rep.enabled);
        assert_eq!(
            rep.symmetry, "strict",
            "symmetric targets → strict symmetry"
        );
        assert!(
            rep.constraints_first > 200,
            "constraints {}",
            rep.constraints_first
        );
        assert!(!rep.history.is_empty());
        for (i, (name, img)) in refs.iter().enumerate() {
            let m = silhouette_metrics(&out.grid, img);
            assert!(
                iou0[i] < 0.9,
                "{name}: base already matches? iou0={}",
                iou0[i]
            );
            // the toy grid (h = 2 mm = 1 px) has a mask-quantization floor around 0.92-0.95
            assert!(
                m.iou > 0.90 && m.iou > iou0[i] + 0.05,
                "{name}: after IoU {} (before {})",
                m.iou,
                iou0[i]
            );
        }
        assert!(
            rep.after_mean_target > 0.90,
            "mean {}",
            rep.after_mean_target
        );
        // silhouette extents along the axes: the ellipsoid is (36, 26, 30) from (0, 0, 60)
        let c = Vec3::new(0.0, 0.0, 60.0);
        let cross = |dir: Vec3| -> f32 {
            let mut prev = out.grid.sample(c);
            let mut t = 1.0f32;
            while t < 60.0 {
                let v = out.grid.sample(c + dir * t);
                if v >= 0.0 {
                    return t - 1.0 + (-prev) / (v - prev);
                }
                prev = v;
                t += 1.0;
            }
            t
        };
        let (ex, ey, ez) = (cross(Vec3::X), cross(Vec3::Y), cross(Vec3::Z));
        assert!((ex - 36.0).abs() < 2.0, "x extent {ex}");
        assert!((ey - 26.0).abs() < 2.0, "y extent {ey}");
        assert!((ez - 30.0).abs() < 2.5, "z extent {ez}");
        // true zero level set vs the analytic ellipsoid (visual-hull ambiguity allows a few mm
        // on the diagonals; the silhouettes themselves are matched within a pixel)
        let samples = surface_samples(&out.grid, 40_000);
        assert!(samples.pos.len() > 500);
        let mut errs: Vec<f32> = samples
            .pos
            .iter()
            .map(|p| {
                let r = Vec3::new(p.x / 36.0, p.y / 26.0, (p.z - 60.0) / 30.0);
                let f: f32 = r.length_squared() - 1.0;
                let g = Vec3::new(
                    p.x / (36.0 * 36.0),
                    p.y / (26.0 * 26.0),
                    (p.z - 60.0) / (30.0 * 30.0),
                );
                (f / (2.0 * g.length())).abs()
            })
            .collect();
        errs.sort_by(f32::total_cmp);
        let mean = errs.iter().sum::<f32>() / errs.len() as f32;
        let p95 = errs[(errs.len() as f32 * 0.95) as usize];
        assert!(mean < 3.5, "ellipsoid mean error {mean:.3} mm");
        assert!(p95 < 7.0, "ellipsoid p95 error {p95:.3} mm");
        assert!(
            rep.max_disp_mm > 2.0 && rep.max_disp_mm < 25.0,
            "max disp {}",
            rep.max_disp_mm
        );
        let after = out.grid.extract_mesh();
        assert!(after.is_watertight(), "refined mesh must stay watertight");
        // symmetry: the refined field is mirror-symmetric in x for symmetric targets
        let probe = |p: Vec3| out.grid.sample(p);
        for p in [
            Vec3::new(12.0, 4.0, 70.0),
            Vec3::new(25.0, -10.0, 45.0),
            Vec3::new(34.0, 0.0, 60.0),
        ] {
            let a = probe(p);
            let b = probe(Vec3::new(-p.x, p.y, p.z));
            assert!((a - b).abs() < 0.2, "asymmetric field at {p}: {a} vs {b}");
        }
    }

    #[test]
    fn zero_rounds_returns_the_base_field() {
        let mut grid = Grid::new(4.0, 3.0);
        grid.add_primitive(&sculpt_sdf::Primitive::Sphere {
            center: [0.0, 0.0, 40.0],
            radius: 20.0,
        });
        let img = view_ref("front", ellipse_mask(60, 60, 30.0, 30.0, 12.0, 12.0));
        let views = [RefineView {
            view: "front",
            image: &img,
            raw: None,
            weight: 1.0,
        }];
        let opts = RefineOptions {
            rounds: 0,
            ..Default::default()
        };
        let out = smooth_refine(&grid, &views, &opts, &mut |_, _| {});
        assert!(out.report.skipped.is_some());
        assert_eq!(out.report.before_mean_target, out.report.after_mean_target);
        assert!(out.report.history.is_empty());
    }
}
