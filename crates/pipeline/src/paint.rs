//! Photo colour projection -> albedo, region styles and palette fallback (M4).
//!
//! Runs on the refined field (after [`crate::refine`]) so the colours sit on the final surface:
//!
//! 1. every surface cell (`|phi| <= 1.5 h`) is projected into the canonical reference sheets
//!    (`refs/<view>.png` + `refs/<view>_mask.png`, 3.7 mm/px, 1850 mm tall, Z up). A view
//!    contributes when the outward normal faces it, the cell is on the visible side of the
//!    silhouette along the view axis and the projected pixel lies inside the reference mask;
//! 2. the **albedo** of a cell is the linear-RGB blend of the contributing views weighted by
//!    facing × view weight (observed photos 1.0, mirrored/fallback sheets 0.5);
//! 3. **evidence state** per cell: `confirmed` (at least one observed photo sees it and the
//!    photos agree in Lab and colour class), `disputed` (observed photos disagree: ΔE > 26 or
//!    class conflict with ΔE > 14), `synthetic` (only mirrored/fallback sheets see it),
//!    `unseen` (no sheet sees it);
//! 4. **disputed** cells are re-labelled by the photo **palette** — a k-means (k = 8, Lab) of
//!    the observed photo pixels; the palette colours become `palette_0..palette_7` regions with
//!    fixed styles;
//! 5. **region styles** are re-estimated from the projected albedo (per-channel median of the
//!    confirmed cells of every region, at least 20 cells), so the studio's colour mode and the
//!    exported GLB carry the photo colours instead of hand-picked defaults;
//! 6. **accuracy** of the colouring is measured per observed view: the visible region colour is
//!    splatted back to the sheet and compared by colour class with the photo's class map.
//!
//! The albedo is exported as a sparse `albedo.bin` sidecar and embedded into the GLB as
//! `COLOR_0` vertex colours.

use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use glam::{IVec3, Vec3};
use sculpt_sdf::block::{BS, BlockKey, cell_to_block, decode_code, local_coords, local_index};
use sculpt_sdf::export::vertex_normals;
use sculpt_sdf::{Grid, Mesh, Region, RegionStyle};
use serde_json::{Value, json};

/// Canonical sheet pixel size, mm.
pub const SHEET_MM_PER_PX: f32 = 3.7;
/// Canonical sheet height in mm.
pub const SHEET_HEIGHT_MM: f32 = 1850.0;
/// Canonical view order.
pub const VIEWS: [&str; 4] = ["front", "left", "right", "back"];
/// Colour class names (same order and thresholds as the worker's `label_ref`).
pub const CLASS_NAMES: [&str; 7] = ["none", "dark", "red", "skin", "teeth", "olive", "grey"];
const DARK: u8 = 1;
const RED: u8 = 2;
const SKIN: u8 = 3;
const TEETH: u8 = 4;
const OLIVE: u8 = 5;
const GREY: u8 = 6;

/// Lab ΔE above which two observed photos disagree on a cell.
pub const DISPUTE_DE: f32 = 26.0;
/// Lab ΔE above which a colour-class conflict counts as a dispute.
pub const DISPUTE_CLASS_DE: f32 = 14.0;
/// Number of photo palette clusters.
pub const PALETTE_K: usize = 8;
/// Minimum confirmed cells needed to re-estimate a region's style colour.
pub const MIN_STYLE_CELLS: usize = 20;

// ----------------------------------------------------------------------------------------------
// colour math (D65, same as skimage.color.rgb2lab)
// ----------------------------------------------------------------------------------------------

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB 0..=1 → CIE Lab (D65).
pub fn srgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.95047;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.08883;
    let f = |t: f32| {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn lab_inv_f(t: f32) -> f32 {
    let t3 = t * t * t;
    if t3 > 0.008_856 {
        t3
    } else {
        (t - 16.0 / 116.0) / 7.787
    }
}

/// CIE Lab (D65) → sRGB 0..=1 (clamped).
pub fn lab_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let x = 0.95047 * lab_inv_f(fx);
    let y = lab_inv_f(fy);
    let z = 1.08883 * lab_inv_f(fz);
    let r = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let g = -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z;
    let b = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;
    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

/// Euclidean distance in Lab.
pub fn delta_e(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
}

fn lab_of_u8(c: [u8; 3]) -> [f32; 3] {
    srgb_to_lab([
        c[0] as f32 / 255.0,
        c[1] as f32 / 255.0,
        c[2] as f32 / 255.0,
    ])
}

fn f_to_u8(c: [f32; 3]) -> [u8; 3] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Colour class of Lab values with the worker's thresholds (`label_ref.ref_classes`).
pub fn class_of_lab(l: f32, a: f32, b: f32) -> u8 {
    let red = a > 19.0 && l >= 14.0 && a > 0.9 * b.max(0.0) + 6.0;
    let skin = l > 50.0 && a > 7.0 && a < 30.0 && b > 4.0 && !red;
    let teeth = l > 76.0 && a < 12.0 && b < 14.0 && !red;
    let olive = b >= 7.0 && a < 12.0 && l >= 12.0 && !red && !skin && !teeth;
    let dark = l < 56.0 && b < 7.0 && a < 12.0 && !red && !skin && !teeth && !olive;
    if dark {
        DARK
    } else if olive {
        OLIVE
    } else if red {
        RED
    } else if skin {
        SKIN
    } else if teeth {
        TEETH
    } else {
        GREY
    }
}

/// Colour class of an sRGB colour.
pub fn class_of_rgb(rgb: [u8; 3]) -> u8 {
    let lab = lab_of_u8(rgb);
    class_of_lab(lab[0], lab[1], lab[2])
}

// ----------------------------------------------------------------------------------------------
// canonical views and sheet sampling
// ----------------------------------------------------------------------------------------------

struct ViewImg {
    name: String,
    w: usize,
    h: usize,
    /// 3×3 median-filtered sRGB, 0..=1.
    rgb: Vec<[f32; 3]>,
    cls: Vec<u8>,
    raw_cls: Vec<u8>,
    mask: Vec<bool>,
    observed: bool,
    weight: f32,
}

fn median3x3(src: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    let mut out = src.to_vec();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            for ch in 0..3 {
                let mut v = [0.0f32; 9];
                let mut k = 0;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let xx = (x as i32 + dx) as usize;
                        let yy = (y as i32 + dy) as usize;
                        v[k] = src[xx + yy * w][ch];
                        k += 1;
                    }
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                out[x + y * w][ch] = v[4];
            }
        }
    }
    out
}

fn majority_class(raw: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut cnt = [0u8; 7];
            let mut total = 0u8;
            for dy in -1i32..=1 {
                let yy = y as i32 + dy;
                if yy < 0 || yy >= h as i32 {
                    continue;
                }
                for dx in -1i32..=1 {
                    let xx = x as i32 + dx;
                    if xx < 0 || xx >= w as i32 {
                        continue;
                    }
                    let c = raw[xx as usize + yy as usize * w];
                    if c != 0 {
                        cnt[c as usize] += 1;
                        total += 1;
                    }
                }
            }
            if total > 0 {
                let mut best = 1usize;
                for k in 2..7 {
                    if cnt[k] > cnt[best] {
                        best = k;
                    }
                }
                out[x + y * w] = best as u8;
            }
        }
    }
    out
}

/// Sigma (sheet px) of the Gaussian blur that turns an observed sheet into "material" colours
/// for the hidden-cell look-through fill (canonical sheet: 3.7 mm/px, so 6 px ~ 22 mm).
const LOOK_SIGMA: f32 = 6.0;
/// Blur kernel radius in px (3 sigma).
const LOOK_RADIUS: usize = 18;
/// Minimum blurred-mask weight for a projected pixel to count as covered by the photo.
const LOOK_MIN_W: f32 = 0.30;
/// Jacobi iterations of the hidden-cell Laplacian smoothing and their step.
const HIDDEN_SMOOTH_ITERS: usize = 8;
const HIDDEN_SMOOTH_LAMBDA: f32 = 0.8;

/// Gaussian-blurred copy of one sheet, normalised by the blurred mask so background pixels never
/// bleed into the colours (weighted convolution). Returns (blurred sRGB 0..=1, mask weight 0..=1).
fn blurred_sheet(v: &ViewImg) -> (Vec<[f32; 3]>, Vec<f32>) {
    let (w, h) = (v.w, v.h);
    let mut k = vec![0.0f32; 2 * LOOK_RADIUS + 1];
    for (i, kv) in k.iter_mut().enumerate() {
        let x = i as f32 - LOOK_RADIUS as f32;
        *kv = (-0.5 * (x / LOOK_SIGMA) * (x / LOOK_SIGMA)).exp();
    }
    let ks: f32 = k.iter().sum();
    for kv in &mut k {
        *kv /= ks;
    }
    let src: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            if v.mask[i] {
                [v.rgb[i][0], v.rgb[i][1], v.rgb[i][2], 1.0]
            } else {
                [0.0; 4]
            }
        })
        .collect();
    let r = LOOK_RADIUS as i32;
    let mut tmp = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for (t, &kv) in k.iter().enumerate() {
                let xx = x as i32 + t as i32 - r;
                if xx < 0 || xx >= w as i32 {
                    continue;
                }
                let s = src[xx as usize + y * w];
                for c in 0..4 {
                    acc[c] += kv * s[c];
                }
            }
            tmp[x + y * w] = acc;
        }
    }
    let mut out_rgb = vec![[0.0f32; 3]; w * h];
    let mut out_w = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for (t, &kv) in k.iter().enumerate() {
                let yy = y as i32 + t as i32 - r;
                if yy < 0 || yy >= h as i32 {
                    continue;
                }
                let s = tmp[x + yy as usize * w];
                for c in 0..4 {
                    acc[c] += kv * s[c];
                }
            }
            let ww = acc[3];
            out_w[x + y * w] = ww;
            if ww > 1e-6 {
                out_rgb[x + y * w] = [acc[0] / ww, acc[1] / ww, acc[2] / ww];
            }
        }
    }
    (out_rgb, out_w)
}

fn load_views(refs_dir: &Path, report: &Value) -> Result<Vec<ViewImg>, String> {
    let observed: Vec<String> = report
        .get("views_present")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let mut views = Vec::new();
    for name in VIEWS {
        let rgb_path = refs_dir.join(format!("{name}.png"));
        let mask_path = refs_dir.join(format!("{name}_mask.png"));
        if !rgb_path.is_file() || !mask_path.is_file() {
            continue;
        }
        let (w, h, raw) = sculpt_refs::load_rgb(&rgb_path).map_err(|e| e.to_string())?;
        let mask = sculpt_refs::load_mask(&mask_path).map_err(|e| e.to_string())?;
        if mask.width != w || mask.height != h || w == 0 || h == 0 {
            return Err(format!(
                "{name}: mask size does not match the reference sheet"
            ));
        }
        let src: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                [
                    raw[3 * i] as f32 / 255.0,
                    raw[3 * i + 1] as f32 / 255.0,
                    raw[3 * i + 2] as f32 / 255.0,
                ]
            })
            .collect();
        let med = median3x3(&src, w, h);
        let is_obs = observed.iter().any(|v| v == name);
        let mut raw_cls = vec![0u8; w * h];
        let mut cls = vec![0u8; w * h];
        let mask_data = &mask.data;
        for i in 0..w * h {
            if !mask_data[i] {
                continue;
            }
            let lab = srgb_to_lab(med[i]);
            raw_cls[i] = class_of_lab(lab[0], lab[1], lab[2]);
        }
        cls.copy_from_slice(&majority_class(&raw_cls, w, h));
        for i in 0..w * h {
            if !mask_data[i] {
                cls[i] = 0;
            }
        }
        views.push(ViewImg {
            name: name.to_string(),
            w,
            h,
            rgb: med,
            cls,
            raw_cls,
            mask: mask.data,
            observed: is_obs,
            weight: if is_obs { 1.0 } else { 0.5 },
        });
    }
    Ok(views)
}

/// Continuous sheet coordinates `(col, row)` of a world point; pixel indices are `floor`.
fn project(view: &str, p: Vec3, w: usize) -> (f32, f32) {
    let row = (SHEET_HEIGHT_MM - p.z) / SHEET_MM_PER_PX;
    let hw = w as f32 * 0.5;
    let col = match view {
        "front" => p.x / SHEET_MM_PER_PX + hw,
        "back" => hw - p.x / SHEET_MM_PER_PX,
        "left" => p.y / SHEET_MM_PER_PX + hw,
        "right" => hw - p.y / SHEET_MM_PER_PX,
        _ => f32::NAN,
    };
    (col, row)
}

/// Outward-facing direction (towards the camera) of a view.
fn facing_dir(view: &str) -> Vec3 {
    match view {
        "front" => Vec3::NEG_Y,
        "back" => Vec3::Y,
        "left" => Vec3::X,
        "right" => Vec3::NEG_X,
        _ => Vec3::ZERO,
    }
}

/// Depth coordinate towards the camera (mm, bigger = closer).
fn depth_coord(view: &str, p: Vec3) -> f32 {
    match view {
        "front" => -p.y,
        "back" => p.y,
        "left" => p.x,
        "right" => -p.x,
        _ => 0.0,
    }
}

// ----------------------------------------------------------------------------------------------
// dense helpers
// ----------------------------------------------------------------------------------------------

struct Dense {
    lo: IVec3,
    nx: usize,
    ny: usize,
    nz: usize,
    inside: Vec<bool>,
    first_x: Vec<i32>,
    last_x: Vec<i32>,
    first_y: Vec<i32>,
    last_y: Vec<i32>,
}

impl Dense {
    fn build(grid: &Grid) -> Option<Self> {
        let mut keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
        keys.extend(grid.solid.iter_set());
        if keys.is_empty() {
            return None;
        }
        let min = keys
            .iter()
            .fold(BlockKey::new(i32::MAX, i32::MAX, i32::MAX), |a, k| {
                BlockKey::new(a.x.min(k.x), a.y.min(k.y), a.z.min(k.z))
            });
        let max = keys
            .iter()
            .fold(BlockKey::new(i32::MIN, i32::MIN, i32::MIN), |a, k| {
                BlockKey::new(a.x.max(k.x), a.y.max(k.y), a.z.max(k.z))
            });
        let lo = min.origin_cell();
        let hi = max.origin_cell() + IVec3::splat(BS as i32);
        let nx = (hi.x - lo.x) as usize;
        let ny = (hi.y - lo.y) as usize;
        let nz = (hi.z - lo.z) as usize;
        let total = nx.checked_mul(ny)?.checked_mul(nz)?;
        let mut inside = vec![false; total];
        let mut d = Dense {
            lo,
            nx,
            ny,
            nz,
            inside: Vec::new(),
            first_x: Vec::new(),
            last_x: Vec::new(),
            first_y: Vec::new(),
            last_y: Vec::new(),
        };
        for key in grid.blocks.keys() {
            let origin = key.origin_cell();
            let ox = (origin.x - lo.x) as usize;
            let oy = (origin.y - lo.y) as usize;
            let oz = (origin.z - lo.z) as usize;
            let block = &grid.blocks[key];
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        if block.phi[local_index(lx, ly, lz)] < 0 {
                            let i = (ox + lx) + nx * ((oy + ly) + ny * (oz + lz));
                            inside[i] = true;
                        }
                    }
                }
            }
        }
        for key in grid.solid.iter_set() {
            let origin = key.origin_cell();
            let ox = (origin.x - lo.x) as usize;
            let oy = (origin.y - lo.y) as usize;
            let oz = (origin.z - lo.z) as usize;
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        inside[(ox + lx) + nx * ((oy + ly) + ny * (oz + lz))] = true;
                    }
                }
            }
        }
        // first / last solid index along x and y for visibility along the four view axes
        let mut first_x = vec![-1i32; ny * nz];
        let mut last_x = vec![-1i32; ny * nz];
        for iz in 0..nz {
            for iy in 0..ny {
                let base = iy * nx + iz * nx * ny;
                let mut f = -1i32;
                let mut l = -1i32;
                for ix in 0..nx {
                    if inside[base + ix] {
                        if f < 0 {
                            f = ix as i32;
                        }
                        l = ix as i32;
                    }
                }
                first_x[iy + ny * iz] = f;
                last_x[iy + ny * iz] = l;
            }
        }
        let mut first_y = vec![-1i32; nx * nz];
        let mut last_y = vec![-1i32; nx * nz];
        for iz in 0..nz {
            for ix in 0..nx {
                let mut f = -1i32;
                let mut l = -1i32;
                for iy in 0..ny {
                    if inside[ix + nx * (iy + ny * iz)] {
                        if f < 0 {
                            f = iy as i32;
                        }
                        l = iy as i32;
                    }
                }
                first_y[ix + nx * iz] = f;
                last_y[ix + nx * iz] = l;
            }
        }
        d.inside = inside;
        d.first_x = first_x;
        d.last_x = last_x;
        d.first_y = first_y;
        d.last_y = last_y;
        Some(d)
    }

    /// Whether a surface cell is visible from `view` (cell coordinates `c`, tolerance in cells).
    fn visible(&self, view: &str, c: IVec3, tol_c: i32) -> bool {
        let ix = c.x - self.lo.x;
        let iy = c.y - self.lo.y;
        let iz = c.z - self.lo.z;
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= self.nx as i32
            || iy >= self.ny as i32
            || iz >= self.nz as i32
        {
            return false;
        }
        let (ix, iy, iz) = (ix as usize, iy as usize, iz as usize);
        match view {
            "front" => {
                let f = self.first_y[ix + self.nx * iz];
                f >= 0 && c.y - (self.lo.y + f) <= tol_c
            }
            "back" => {
                let l = self.last_y[ix + self.nx * iz];
                l >= 0 && c.y >= self.lo.y + l - tol_c
            }
            "right" => {
                let f = self.first_x[iy + self.ny * iz];
                f >= 0 && c.x - (self.lo.x + f) <= tol_c
            }
            "left" => {
                let l = self.last_x[iy + self.ny * iz];
                l >= 0 && c.x >= self.lo.x + l - tol_c
            }
            _ => false,
        }
    }
}

// ----------------------------------------------------------------------------------------------
// palette + k-means
// ----------------------------------------------------------------------------------------------

/// One photo palette entry: colour class, Lab centroid and sRGB colour.
#[derive(Clone, Copy)]
struct PalEntry {
    cls: u8,
    lab: [f32; 3],
    rgb: [u8; 3],
}

fn kmeans_palette(samples: &[[f32; 3]], k: usize) -> Vec<([f32; 3], [u8; 3])> {
    let n = samples.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let k = k.min(n);
    // farthest-point initialisation (deterministic): start at the sample with median L
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        samples[a][0]
            .partial_cmp(&samples[b][0])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut centers: Vec<[f32; 3]> = vec![samples[order[n / 2]]];
    let mut min_d = vec![f32::INFINITY; n];
    while centers.len() < k {
        let last = *centers.last().unwrap();
        let mut best_i = 0usize;
        let mut best_d = -1.0f32;
        for i in 0..n {
            let d = delta_e(samples[i], last);
            if d < min_d[i] {
                min_d[i] = d;
            }
            if min_d[i] > best_d {
                best_d = min_d[i];
                best_i = i;
            }
        }
        centers.push(samples[best_i]);
    }
    let mut assign = vec![0usize; n];
    for _iter in 0..14 {
        let mut changed = false;
        for i in 0..n {
            let mut bi = 0usize;
            let mut bd = f32::INFINITY;
            for (ci, c) in centers.iter().enumerate() {
                let d = delta_e(samples[i], *c);
                if d < bd {
                    bd = d;
                    bi = ci;
                }
            }
            if assign[i] != bi {
                assign[i] = bi;
                changed = true;
            }
        }
        let mut sum = vec![[0.0f64; 3]; k];
        let mut cnt = vec![0u64; k];
        for i in 0..n {
            let a = assign[i];
            cnt[a] += 1;
            for ch in 0..3 {
                sum[a][ch] += samples[i][ch] as f64;
            }
        }
        for ci in 0..k {
            if cnt[ci] > 0 {
                centers[ci] = [
                    (sum[ci][0] / cnt[ci] as f64) as f32,
                    (sum[ci][1] / cnt[ci] as f64) as f32,
                    (sum[ci][2] / cnt[ci] as f64) as f32,
                ];
            }
        }
        if !changed {
            break;
        }
    }
    // sort by cluster size descending for stable palette_0 = dominant colour
    let mut cnt = vec![0u64; k];
    for &a in &assign {
        cnt[a] += 1;
    }
    let mut idx: Vec<usize> = (0..k).collect();
    idx.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]).then(a.cmp(&b)));
    idx.into_iter()
        .map(|ci| {
            let lab = centers[ci];
            let rgb = f_to_u8(lab_to_srgb(lab));
            (lab, rgb)
        })
        .collect()
}

// ----------------------------------------------------------------------------------------------
// main entry
// ----------------------------------------------------------------------------------------------

/// Result of the colour projection pass.
pub struct PaintOutcome {
    /// Sparse surface albedo: cell -> sRGB.
    pub albedo: HashMap<IVec3, [u8; 3]>,
    /// JSON report (`paint` section of `report.json`).
    pub report: Value,
    pub seconds: f32,
    pub albedo_cells: usize,
    /// Cell size (mm) of the grid the albedo map belongs to.
    pub cell_h: f32,
    /// Per-surface-cell evidence (confirmed / disputed / synthetic / hidden + view bitmasks).
    pub evidence: HashMap<IVec3, EvidenceCell>,
    /// Header summary of the evidence map.
    pub evidence_summary: EvidenceSummary,
}

/// Evidence state of a surface cell (also used as the colour index in the studio's evidence mode).
pub const ST_CONFIRMED: u8 = 0;
pub const ST_DISPUTED: u8 = 1;
pub const ST_SYNTHETIC: u8 = 2;
pub const ST_UNSEEN: u8 = 3;
/// Names of the four evidence states in the canonical view order.
pub const STATE_NAMES: [&str; 4] = ["confirmed", "disputed", "synthetic", "hidden"];
/// Canonical reference order used for the evidence view bitmask (front=1, left=2, right=4, back=8).
pub const VIEW_BITS: [&str; 4] = ["front", "left", "right", "back"];

/// Canonical evidence bit of a view name (`0` for an unknown name). The bit does not depend on
/// which sheets are actually present: a job with only front+back sheets still sets bit 8 for back.
pub fn view_bit(name: &str) -> u8 {
    VIEW_BITS
        .iter()
        .position(|v| *v == name)
        .map(|i| 1u8 << i)
        .unwrap_or(0)
}

/// One cell of the evidence map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvidenceCell {
    /// [`ST_CONFIRMED`], [`ST_DISPUTED`], [`ST_SYNTHETIC`] or [`ST_UNSEEN`] (hidden from all views).
    pub state: u8,
    /// Observed views that actually see the cell (bits: front=1, left=2, right=4, back=8).
    pub obs: u8,
    /// Mirrored/fallback sheets that see the cell.
    pub syn: u8,
    /// Confidence 0..=255: confirmed 165/215/255 for 1/2/3+ observed views, disputed 110,
    /// synthetic 70, hidden 30.
    pub conf: u8,
}

/// Header of the evidence sidecar (`EVID0001`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvidenceSummary {
    pub cell_h: f32,
    pub observed_mask: u8,
    pub synthetic_mask: u8,
    /// Surface cells whose projection lies inside at least one observed photo silhouette with a
    /// compatible normal (regardless of occlusion).
    pub supported: u32,
    /// Cell counts per state (confirmed, disputed, synthetic, hidden).
    pub counts: [u32; 4],
    pub cells: u32,
}

impl EvidenceSummary {
    pub fn frac(&self, state: usize) -> f64 {
        if self.cells == 0 {
            0.0
        } else {
            (self.counts[state] as f64 / self.cells as f64 * 10_000.0).round() / 10_000.0
        }
    }
    pub fn supported_frac(&self) -> f64 {
        if self.cells == 0 {
            0.0
        } else {
            (self.supported as f64 / self.cells as f64 * 10_000.0).round() / 10_000.0
        }
    }
    pub fn visible_frac(&self) -> f64 {
        if self.cells == 0 {
            0.0
        } else {
            (((self.counts[0] + self.counts[1]) as f64 / self.cells as f64) * 10_000.0).round()
                / 10_000.0
        }
    }
    pub fn view_names(mask: u8) -> Vec<&'static str> {
        VIEW_BITS
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, n)| *n)
            .collect()
    }
    /// Hints for views that are not directly observed: mirrored sheets are flagged as synthetic,
    /// views without any sheet are flagged as missing.
    pub fn default_hints(&self) -> Vec<Value> {
        let mut hints: Vec<Value> = Vec::new();
        for (i, name) in VIEW_BITS.iter().enumerate() {
            if self.observed_mask & (1 << i) != 0 {
                continue;
            }
            if self.synthetic_mask & (1 << i) != 0 {
                hints.push(json!({
                    "view": name,
                    "kind": "mirrored",
                    "text": format!("вид «{name}» зеркалирован с противоположного — доснимите его для реальных деталей"),
                }));
            } else {
                hints.push(json!({
                    "view": name,
                    "kind": "missing",
                    "text": format!("вид «{name}» не снят — эта сторона додумана генератором"),
                }));
            }
        }
        hints
    }
    /// JSON block `evidence_map` of `report.json` (counts, fractions, view masks, hints).
    pub fn json(&self, hints: &[Value]) -> Value {
        let hidden_frac = self.frac(3);
        let synthetic_frac = self.frac(2);
        let supported = self.supported_frac();
        let observed = Self::view_names(self.observed_mask);
        let synthetic_views = Self::view_names(self.synthetic_mask);
        let missing: Vec<&str> = VIEW_BITS
            .iter()
            .enumerate()
            .filter(|(i, _)| self.observed_mask & (1 << i) == 0)
            .map(|(_, n)| *n)
            .collect();
        json!({
            "cells": self.cells,
            "cell_h_mm": self.cell_h,
            "states": {
                "confirmed": self.counts[0],
                "disputed": self.counts[1],
                "synthetic": self.counts[2],
                "hidden": self.counts[3],
            },
            "fracs": {
                "confirmed": self.frac(0),
                "disputed": self.frac(1),
                "synthetic": synthetic_frac,
                "hidden": hidden_frac,
            },
            "visible_frac": self.visible_frac(),
            "supported_frac": supported,
            "unsupported_frac": ((1.0 - supported) * 10_000.0).round() / 10_000.0,
            "occluded_frac": ((synthetic_frac + hidden_frac) * 10_000.0).round() / 10_000.0,
            "views_observed": observed,
            "views_synthetic": synthetic_views,
            "views_missing": missing,
            "hints": hints,
        })
    }
}

impl PaintOutcome {
    /// Nearest surface albedo colour for a world point (mm); searches the 27 cells around it.
    pub fn colour_at(&self, p: Vec3, fallback: [u8; 3]) -> [u8; 3] {
        let q = p / self.cell_h;
        let c = q.round().as_ivec3();
        let mut best: Option<[u8; 3]> = None;
        let mut best_d = f32::INFINITY;
        for dz in -1i32..=1 {
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let k = c + IVec3::new(dx, dy, dz);
                    if let Some(col) = self.albedo.get(&k) {
                        let d = (k.as_vec3() - q).length_squared();
                        if d < best_d {
                            best_d = d;
                            best = Some(*col);
                        }
                    }
                }
            }
        }
        best.unwrap_or(fallback)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    srgb: [f32; 3],
    lab: [f32; 3],
    cls: u8,
    w: f32,
    observed: bool,
    view: i8,
}

struct SurfRec {
    c: IVec3,
    label_orig: u16,
    label: u16,
    n: Vec3,
    albedo: [u8; 3],
    lab: [f32; 3],
    state: u8,
    /// Winning photo colour class among the observed samples (0 = unknown).
    photo_cls: u8,
    /// Index in `views` of the best-facing contributing view (-1 = none).
    best_view: i8,
    /// Observed views that see the cell (bit per view index in canonical order).
    obs_mask: u8,
    /// Synthetic sheets that see the cell.
    syn_mask: u8,
    /// Observed views whose photo silhouette covers the cell's projection & facing (even if occluded).
    face_obs: u8,
}

/// Projects the photo colours onto the field: updates region styles, adds palette regions for
/// disputed cells and returns the sparse albedo + report. `report` is the worker job report
/// (`views_present`, `views_mirrored`).
pub fn paint_job_field(
    grid: &mut Grid,
    out_dir: &Path,
    report: &Value,
    progress: &mut dyn FnMut(f32, &str),
) -> Result<PaintOutcome, String> {
    let t0 = Instant::now();
    let refs_dir = out_dir.join("refs");
    let views = load_views(&refs_dir, report)?;
    if views.is_empty() {
        return Err("no reference sheets in refs/".into());
    }
    // blurred copies of the observed sheets for the hidden-cell look-through fill (step 5)
    let blurred: Vec<(Vec<[f32; 3]>, Vec<f32>)> = views
        .iter()
        .map(|v| {
            if v.observed {
                blurred_sheet(v)
            } else {
                (Vec::new(), Vec::new())
            }
        })
        .collect();
    progress(0.05, "проекция цветов фото на поверхность");
    let dense = Dense::build(grid).ok_or_else(|| "empty field".to_string())?;
    let h = grid.h;
    let band = grid.band_cells;
    let tol_c = (3.0 / h).ceil() as i32;
    let surf_mm = 1.5 * h;

    // ---- 1. surface cells + projected samples -------------------------------------------------
    let mut recs: Vec<SurfRec> = Vec::new();
    // (region -> sampled palette pixels for k-means) collected in a second scan below
    let keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
    for key in &keys {
        let block = &grid.blocks[key];
        let Some(labels) = &block.labels else {
            continue;
        };
        let origin = key.origin_cell();
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let li = local_index(lx, ly, lz);
                    let phi = decode_code(block.phi[li], band) * h;
                    if phi.abs() > surf_mm {
                        continue;
                    }
                    let label = labels[li];
                    if label == 0 {
                        continue;
                    }
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    // normal from neighbouring cells
                    let g = Vec3::new(
                        grid.sample_cell(c + IVec3::X) - grid.sample_cell(c - IVec3::X),
                        grid.sample_cell(c + IVec3::Y) - grid.sample_cell(c - IVec3::Y),
                        grid.sample_cell(c + IVec3::Z) - grid.sample_cell(c - IVec3::Z),
                    );
                    let Some(n) = g.try_normalize() else {
                        continue;
                    };
                    let p = c.as_vec3() * h;
                    let mut samples: Vec<Sample> = Vec::with_capacity(4);
                    let mut obs_mask = 0u8;
                    let mut syn_mask = 0u8;
                    let mut face_obs = 0u8;
                    for (vi, v) in views.iter().enumerate() {
                        let facing = n.dot(facing_dir(&v.name));
                        if facing <= 0.05 {
                            continue;
                        }
                        let (col, row) = project(&v.name, p, v.w);
                        let px = col.floor() as i32;
                        let py = row.floor() as i32;
                        if px < 0 || py < 0 || px >= v.w as i32 || py >= v.h as i32 {
                            continue;
                        }
                        let pi = px as usize + py as usize * v.w;
                        if !v.mask[pi] {
                            continue;
                        }
                        // silhouette-level support: the photo region covers this cell's projection
                        let bit = view_bit(&v.name);
                        if v.observed {
                            face_obs |= bit;
                        }
                        if !dense.visible(&v.name, c, tol_c) {
                            continue; // occluded from this camera
                        }
                        if v.observed {
                            obs_mask |= bit;
                        } else {
                            syn_mask |= bit;
                        }
                        let srgb = v.rgb[pi];
                        let w = facing.clamp(0.0, 1.0).powf(1.2) * v.weight;
                        samples.push(Sample {
                            srgb,
                            lab: srgb_to_lab(srgb),
                            cls: v.raw_cls[pi],
                            w,
                            observed: v.observed,
                            view: vi as i8,
                        });
                    }
                    // evidence state and blended albedo
                    let obs: Vec<&Sample> = samples.iter().filter(|s| s.observed).collect();
                    let syn = samples.len() - obs.len();
                    let mut state = if obs.is_empty() {
                        if syn > 0 { ST_SYNTHETIC } else { ST_UNSEEN }
                    } else {
                        ST_CONFIRMED
                    };
                    if obs.len() >= 2 {
                        let mut max_de = 0.0f32;
                        let mut conflict = false;
                        for i in 0..obs.len() {
                            for j in i + 1..obs.len() {
                                let de = delta_e(obs[i].lab, obs[j].lab);
                                if de > max_de {
                                    max_de = de;
                                }
                                if obs[i].cls != 0 && obs[j].cls != 0 && obs[i].cls != obs[j].cls {
                                    conflict = true;
                                }
                            }
                        }
                        if max_de > DISPUTE_DE || (conflict && max_de > DISPUTE_CLASS_DE) {
                            state = ST_DISPUTED;
                        }
                    }
                    // confirmed/disputed use observed views; synthetic uses the synthetic sheets
                    let usable: Vec<&Sample> = samples
                        .iter()
                        .filter(|s| {
                            if state == ST_SYNTHETIC {
                                !s.observed
                            } else {
                                s.observed
                            }
                        })
                        .collect();
                    let best = usable
                        .iter()
                        .copied()
                        .max_by(|a, b| a.w.partial_cmp(&b.w).unwrap_or(std::cmp::Ordering::Equal));
                    let mut lin = [0.0f32; 3];
                    let mut wsum = 0.0f32;
                    if let Some(b) = best {
                        // edge-preserving blend: only views close in Lab to the best-facing view
                        // contribute, so a class/colour boundary between views is not averaged out
                        for s in &usable {
                            // only views that agree with the best-facing view almost exactly are
                            // blended; any visible shading/class difference keeps the crisp winner
                            if delta_e(s.lab, b.lab) > 2.0 {
                                continue;
                            }
                            let w = s.w;
                            lin[0] += w * srgb_to_linear(s.srgb[0]);
                            lin[1] += w * srgb_to_linear(s.srgb[1]);
                            lin[2] += w * srgb_to_linear(s.srgb[2]);
                            wsum += w;
                        }
                    }
                    let albedo = if wsum > 0.0 {
                        f_to_u8([
                            linear_to_srgb(lin[0] / wsum),
                            linear_to_srgb(lin[1] / wsum),
                            linear_to_srgb(lin[2] / wsum),
                        ])
                    } else {
                        [0, 0, 0]
                    };
                    // winning photo class: the best-facing observed view decides; ties fall back to
                    // a facing-weighted vote among the observed samples
                    let mut photo_cls = best.filter(|b| b.observed).map(|b| b.cls).unwrap_or(0);
                    if photo_cls == 0 {
                        let mut votes = [0.0f32; 7];
                        for s in &samples {
                            if s.observed && s.cls != 0 {
                                votes[s.cls as usize] += s.w.max(0.01);
                            }
                        }
                        let mut best_k = 0usize;
                        let mut best_v = 0.0f32;
                        for (k, &v) in votes.iter().enumerate().skip(1) {
                            if v > best_v {
                                best_v = v;
                                best_k = k;
                            }
                        }
                        photo_cls = best_k as u8;
                    }
                    recs.push(SurfRec {
                        c,
                        label_orig: label,
                        label,
                        n,
                        albedo,
                        lab: lab_of_u8(albedo),
                        state,
                        photo_cls,
                        best_view: best.map(|b| b.view).unwrap_or(-1),
                        obs_mask,
                        syn_mask,
                        face_obs,
                    });
                }
            }
        }
    }
    progress(0.35, "палитра и стили регионов");

    // ---- 2. photo palette: per-class k-means over observed pixels -----------------------------
    // Every colour class present in the photos gets at least one palette colour and clusters are
    // proportional to the class pixel share; a disputed cell is then represented by a palette
    // colour of its own winning class (the palette never has to borrow a colour of another class).
    let mut by_class: [Vec<[f32; 3]>; 7] = Default::default();
    for v in &views {
        if !v.observed {
            continue;
        }
        let n_px = v.w * v.h;
        let stride = (n_px / 12_000).max(1);
        let mut i = 0usize;
        while i < n_px {
            if v.mask[i] {
                let c = class_of_rgb(f_to_u8(v.rgb[i]));
                if c != 0 {
                    by_class[c as usize].push(srgb_to_lab(v.rgb[i]));
                }
            }
            i += stride;
        }
    }
    let totals: Vec<usize> = by_class.iter().map(|v| v.len()).collect();
    let n_all: usize = totals.iter().sum();
    let mut k_alloc = [0usize; 7];
    if n_all > 0 {
        for k in 1..7 {
            if totals[k] >= 30 {
                k_alloc[k] = 1;
            }
        }
        let mut budget: usize = k_alloc.iter().sum::<usize>().max(PALETTE_K);
        // distribute the remaining clusters by pixel share (largest classes first)
        while budget > k_alloc.iter().sum::<usize>() {
            let mut best = 0usize;
            let mut best_need = -1.0f64;
            for k in 1..7 {
                if totals[k] < 30 || k_alloc[k] >= 4 || k_alloc[k] >= totals[k] / 50 {
                    continue;
                }
                let share = (totals[k] as f64) / (k_alloc[k] as f64);
                if share > best_need {
                    best_need = share;
                    best = k;
                }
            }
            if best == 0 {
                break;
            }
            k_alloc[best] += 1;
        }
        let _ = &mut budget;
    }
    let mut palette: Vec<PalEntry> = Vec::new();
    for k in 1..7 {
        if k_alloc[k] == 0 {
            continue;
        }
        for (lab, rgb) in kmeans_palette(&by_class[k], k_alloc[k]) {
            palette.push(PalEntry {
                cls: k as u8,
                lab,
                rgb,
            });
        }
    }

    // ---- 3. styles from projected albedo (confirmed cells of the dominant photo class) -------
    // Taking only the dominant photo class per region keeps a single style colour crisp: shading
    // or neighbouring colours bleeding into a region do not turn skin grey or teeth pink.
    let mut per_region: HashMap<u16, Vec<([u8; 3], u8)>> = HashMap::new();
    for r in &recs {
        if r.state == ST_CONFIRMED {
            per_region
                .entry(r.label_orig)
                .or_default()
                .push((r.albedo, r.photo_cls));
        }
    }
    let mut styles_updated = Vec::new();
    let mut regions_by_id: HashMap<u16, String> = grid
        .regions
        .iter()
        .map(|r| (r.id, r.name.clone()))
        .collect();
    let mut ids: Vec<u16> = per_region.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let all = &per_region[&id];
        let mut cls_count = [0usize; 7];
        for &(_, pc) in all {
            if pc != 0 {
                cls_count[pc as usize] += 1;
            }
        }
        let mut dom = 0usize;
        for k in 1..7 {
            if cls_count[k] > cls_count[dom] {
                dom = k;
            }
        }
        let cols: Vec<[u8; 3]> = if dom != 0 && cls_count[dom] >= MIN_STYLE_CELLS {
            all.iter()
                .filter(|&&(_, pc)| pc as usize == dom)
                .map(|&(c, _)| c)
                .collect()
        } else {
            Vec::new()
        };
        if cols.len() < MIN_STYLE_CELLS {
            continue;
        }
        let mut med = [0u8; 3];
        for ch in 0..3 {
            let mut v: Vec<u8> = cols.iter().map(|c| c[ch]).collect();
            v.sort_unstable();
            med[ch] = v[v.len() / 2];
        }
        let old = grid.style(id).color;
        let de = delta_e(lab_of_u8(old), lab_of_u8(med));
        // Class guard: take the projected colour only when it belongs to the same photo colour
        // class as the region's palette style and that class is the region's dominant photo class.
        // Heterogeneous or tiny semantic regions (teeth, eyes, claws, mouth) keep their palette
        // style instead of drifting towards a neighbouring colour that bleeds into the samples.
        let old_cls = class_of_rgb(old);
        let new_cls = class_of_rgb(med);
        if old_cls == new_cls && new_cls == dom as u8 && de > 0.5 && de <= 30.0 && old != med {
            let mut st = grid.style(id);
            st.color = med;
            grid.set_style(id, Some(st));
            styles_updated.push(json!({
                "region": regions_by_id.get(&id).cloned().unwrap_or_default(),
                "id": id,
                "old": old,
                "new": med,
                "cells": cols.len(),
                "class": CLASS_NAMES[dom],
                "delta_e": (de * 10.0).round() / 10.0,
            }));
        }
        regions_by_id
            .entry(id)
            .or_insert_with(|| format!("region_{id}"));
    }

    // ---- 4. palette regions + disputed cell relabelling --------------------------------------
    let next_id = grid.regions.iter().map(|r| r.id).max().unwrap_or(0) + 1;
    let mut palette_ids: Vec<u16> = Vec::new();
    let mut palette_cells = vec![0u64; palette.len()];
    let mut changes: HashMap<BlockKey, Vec<(usize, u16)>> = HashMap::new();
    if !palette.is_empty() {
        let new_regions: Vec<Region> = palette
            .iter()
            .enumerate()
            .map(|(pi, pe)| Region {
                id: next_id + pi as u16,
                name: format!("palette_{}", CLASS_NAMES[pe.cls as usize]),
                parent: None,
                locked: false,
            })
            .collect();
        Arc::make_mut(&mut grid.regions).extend(new_regions);
        for (pi, pe) in palette.iter().enumerate() {
            let id = next_id + pi as u16;
            grid.set_style(id, Some(RegionStyle::new(pe.rgb, 0.62, 0.0)));
            palette_ids.push(id);
        }
        for r in recs.iter_mut() {
            if r.state != ST_DISPUTED {
                continue;
            }
            // candidate palette colours of the cell's winning class, nearest in Lab
            let mut best = usize::MAX;
            let mut bd = f32::INFINITY;
            for (pi, pe) in palette.iter().enumerate() {
                if r.photo_cls != 0 && pe.cls != r.photo_cls {
                    continue;
                }
                let d = delta_e(r.lab, pe.lab);
                if d < bd {
                    bd = d;
                    best = pi;
                }
            }
            if best == usize::MAX {
                bd = f32::INFINITY;
                for (pi, pe) in palette.iter().enumerate() {
                    let d = delta_e(r.lab, pe.lab);
                    if d < bd {
                        bd = d;
                        best = pi;
                    }
                }
            }
            r.label = palette_ids[best];
            r.albedo = palette[best].rgb;
            palette_cells[best] += 1;
            let key = cell_to_block(r.c);
            let lc = local_coords(r.c);
            changes
                .entry(key)
                .or_default()
                .push((local_index(lc[0], lc[1], lc[2]), r.label));
        }
    }
    for (key, list) in &changes {
        let blocks = grid.blocks_mut();
        if let Some(blk) = blocks.get_mut(key) {
            let b = Arc::make_mut(blk);
            if let Some(labels) = b.labels.as_mut() {
                for &(li, new_label) in list {
                    labels[li] = new_label;
                }
            }
        }
    }

    // ---- 5. final albedo map (disputed -> palette, hidden -> blurred look-through + smoothing) + evidence ----
    // A hidden cell (ST_UNSEEN) has no photo evidence of its own. Instead of copying the colour of
    // its single nearest evidenced cell (a Voronoi patchwork of rim pixels: grey/dark outline specks
    // and highlight fragments spread over the back), its colour is the Gaussian-blurred observed
    // photo at the cell's own canonical projection — the material visible in front of it along the
    // view axis (pink hair stays pink on the back of the head, dark dress stays dark, tail dark,
    // stockings grey; the blur removes face features and outline speckle). The observed view the
    // cell faces away from the most is used. Cells whose projection is not covered by any observed
    // sheet keep the multi-source BFS colour of the nearest evidenced cell (region style if
    // unreachable). Finally the seam to the crisp evidenced cells is healed and the hidden fill is
    // smoothed with a few Jacobi iterations of the 26-neighbour graph Laplacian; evidenced cells
    // (confirmed / disputed / synthetic) stay fixed as a Dirichlet boundary and never change.
    let index_of: HashMap<IVec3, usize> = recs.iter().enumerate().map(|(i, r)| (r.c, i)).collect();
    let mut colour_src: Vec<Option<[u8; 3]>> = recs
        .iter()
        .map(|r| (r.state != ST_UNSEEN).then_some(r.albedo))
        .collect();
    let mut queue: std::collections::VecDeque<usize> = recs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.state != ST_UNSEEN)
        .map(|(i, _)| i)
        .collect();
    while let Some(i) = queue.pop_front() {
        let ci = recs[i].c;
        let src = colour_src[i];
        for (dx, dy, dz) in [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ] {
            if let Some(&j) = index_of.get(&(ci + IVec3::new(dx, dy, dz)))
                && colour_src[j].is_none()
            {
                colour_src[j] = src;
                queue.push_back(j);
            }
        }
    }

    // 5b. hidden cells: initial float colours (blurred look-through > BFS colour > region style)
    let mut col: Vec<[f32; 3]> = recs
        .iter()
        .map(|r| {
            let c = r.albedo;
            [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
            ]
        })
        .collect();
    let obs_views: Vec<usize> = views
        .iter()
        .enumerate()
        .filter(|(_, v)| v.observed)
        .map(|(i, _)| i)
        .collect();
    let mut hidden_idx: Vec<usize> = Vec::new();
    let mut hid_pos: Vec<u32> = vec![u32::MAX; recs.len()];
    for (i, r) in recs.iter().enumerate() {
        if r.state != ST_UNSEEN {
            continue;
        }
        hid_pos[i] = hidden_idx.len() as u32;
        hidden_idx.push(i);
        let p = r.c.as_vec3() * h;
        // blurred look-through colour: the observed view the cell faces away from the most
        let mut best: Option<(f32, usize, usize)> = None;
        for &vi in &obs_views {
            let v = &views[vi];
            let facing = r.n.dot(facing_dir(&v.name));
            let (cc, rr) = project(&v.name, p, v.w);
            let px = cc.floor() as i32;
            let py = rr.floor() as i32;
            if px < 0 || py < 0 || px >= v.w as i32 || py >= v.h as i32 {
                continue;
            }
            let pi = px as usize + py as usize * v.w;
            if blurred[vi].1[pi] < LOOK_MIN_W {
                continue;
            }
            if best.map(|(bf, _, _)| facing < bf).unwrap_or(true) {
                best = Some((facing, vi, pi));
            }
        }
        if let Some((_, vi, pi)) = best {
            col[i] = blurred[vi].0[pi];
        } else if let Some(c) = colour_src[i] {
            col[i] = [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
            ];
        } else {
            let c = grid.style(r.label).color;
            col[i] = [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
            ];
        }
    }

    // 5c. CSR of the 26-neighbour edges of the hidden rows (weight 1/len scaled to u8: 255/180/147)
    //     + Jacobi smoothing; non-hidden neighbours contribute their fixed albedo (Dirichlet).
    let m = hidden_idx.len();
    let mut off: Vec<u32> = Vec::with_capacity(m + 1);
    let mut nbr: Vec<u32> = Vec::with_capacity(m * 14);
    let mut wts: Vec<u8> = Vec::with_capacity(m * 14);
    let mut deg: Vec<u32> = Vec::with_capacity(m);
    let mut dirs: Vec<(i32, i32, i32, u8)> = Vec::with_capacity(26);
    for dx in -1i32..=1 {
        for dy in -1i32..=1 {
            for dz in -1i32..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let len = ((dx * dx + dy * dy + dz * dz) as f32).sqrt();
                dirs.push((dx, dy, dz, (255.0 / len).round() as u8));
            }
        }
    }
    off.push(0);
    for &i in &hidden_idx {
        let ci = recs[i].c;
        let mut dsum: u32 = 0;
        for &(dx, dy, dz, w) in &dirs {
            if let Some(&j) = index_of.get(&(ci + IVec3::new(dx, dy, dz))) {
                nbr.push(j as u32);
                wts.push(w);
                dsum += w as u32;
            }
        }
        deg.push(dsum);
        off.push(nbr.len() as u32);
    }
    let mut xnext: Vec<[f32; 3]> = vec![[0.0; 3]; m];
    for _ in 0..HIDDEN_SMOOTH_ITERS {
        for a in 0..m {
            let (s, e) = (off[a] as usize, off[a + 1] as usize);
            let ds = deg[a];
            if ds == 0 {
                xnext[a] = col[hidden_idx[a]];
                continue;
            }
            let mut acc = [0.0f32; 3];
            for k in s..e {
                let c = col[nbr[k] as usize];
                let w = wts[k] as f32;
                acc[0] += w * c[0];
                acc[1] += w * c[1];
                acc[2] += w * c[2];
            }
            let xi = col[hidden_idx[a]];
            let inv = 1.0 / ds as f32;
            for ch in 0..3 {
                let mean = acc[ch] * inv;
                xnext[a][ch] = (xi[ch] + HIDDEN_SMOOTH_LAMBDA * (mean - xi[ch])).clamp(0.0, 1.0);
            }
        }
        for (a, &i) in hidden_idx.iter().enumerate() {
            col[i] = xnext[a];
        }
    }
    let hidden_albedo: Vec<[u8; 3]> = hidden_idx.iter().map(|&i| f_to_u8(col[i])).collect();
    let mut albedo: HashMap<IVec3, [u8; 3]> = HashMap::with_capacity(recs.len());
    let mut evidence: HashMap<IVec3, EvidenceCell> = HashMap::with_capacity(recs.len());
    let mut counts = [0u64; 4];
    let mut supported = 0u64;
    for (i, r) in recs.iter_mut().enumerate() {
        counts[r.state as usize] += 1;
        if r.face_obs != 0 {
            supported += 1;
        }
        if r.state == ST_UNSEEN {
            // inferred colour: blurred look-through / nearest evidenced colour, smoothed
            r.albedo = hidden_albedo[hid_pos[i] as usize];
            r.lab = lab_of_u8(r.albedo);
        }
        albedo.insert(r.c, r.albedo);
        let conf = match r.state {
            ST_CONFIRMED => match r.obs_mask.count_ones() {
                0 | 1 => 165,
                2 => 215,
                _ => 255,
            },
            ST_DISPUTED => 110,
            ST_SYNTHETIC => 70,
            _ => 30,
        };
        evidence.insert(
            r.c,
            EvidenceCell {
                state: r.state,
                obs: r.obs_mask,
                syn: r.syn_mask,
                conf,
            },
        );
    }
    let observed_mask = views.iter().fold(
        0u8,
        |m, v| if v.observed { m | view_bit(&v.name) } else { m },
    );
    let synthetic_mask = views.iter().fold(0u8, |m, v| {
        if !v.observed {
            m | view_bit(&v.name)
        } else {
            m
        }
    });
    let evidence_summary = EvidenceSummary {
        cell_h: h,
        observed_mask,
        synthetic_mask,
        supported: supported as u32,
        counts: [
            counts[0] as u32,
            counts[1] as u32,
            counts[2] as u32,
            counts[3] as u32,
        ],
        cells: recs.len() as u32,
    };
    let hints = evidence_summary.default_hints();
    let evidence_json = evidence_summary.json(&hints);

    // ---- 6. colouring accuracy per observed view ----------------------------------------------
    // Primary metric: the painted surface (albedo colours, palette colours on disputed cells) is
    // splatted back to every observed sheet; per pixel its colour class must match the photo's
    // class map (`accuracy`). Diagnostic: the same with the flat region style colours of the
    // studio's colour mode (`style_accuracy`).
    progress(0.72, "точность раскраски по фото");
    let mut style_class: HashMap<u16, u8> = HashMap::new();
    for reg in grid.regions.iter() {
        style_class.insert(reg.id, class_of_rgb(grid.style(reg.id).color));
    }
    let mut per_view = serde_json::Map::new();
    let mut tot_px = 0u64;
    let mut tot_ok = 0u64;
    let mut tot_raw_ok = 0u64;
    let mut sup = [0u64; 7];
    let mut hit = [0u64; 7];
    let mut pred_cnt = [0u64; 7];
    let mut pred_ok = [0u64; 7];
    let mut st_tot = 0u64;
    let mut st_ok = 0u64;
    let mut confusion = [[0u64; 7]; 7];
    let mut st_sup = [0u64; 7];
    let mut st_hit = [0u64; 7];
    let mut st_pred = [0u64; 7];
    let mut st_pred_ok = [0u64; 7];
    for v in &views {
        if !v.observed {
            continue;
        }
        let n_px = v.w * v.h;
        let mut zbuf = vec![f32::NEG_INFINITY; n_px];
        let mut hits = vec![u32::MAX; n_px];
        for (ri, r) in recs.iter().enumerate() {
            if r.label == 0 {
                continue;
            }
            let facing = r.n.dot(facing_dir(&v.name));
            if facing <= 0.05 || !dense.visible(&v.name, r.c, tol_c) {
                continue;
            }
            let p = r.c.as_vec3() * h;
            let (col, row) = project(&v.name, p, v.w);
            let px = col.floor() as i32;
            let py = row.floor() as i32;
            if px < 0 || py < 0 || px >= v.w as i32 || py >= v.h as i32 {
                continue;
            }
            let pi = px as usize + py as usize * v.w;
            let d = depth_coord(&v.name, p);
            if d > zbuf[pi] {
                zbuf[pi] = d;
                hits[pi] = ri as u32;
            }
        }
        let mut tot = 0u64;
        let mut ok = 0u64;
        let mut maj_ok = 0u64;
        let mut v_sup = [0u64; 7];
        let mut v_hit = [0u64; 7];
        let mut v_pred = [0u64; 7];
        let mut v_pred_ok = [0u64; 7];
        let mut v_st_tot = 0u64;
        let mut v_st_ok = 0u64;
        let mut hit_state = [0u64; 4];
        let mut hit_state_ok = [0u64; 4];
        let mut hits_best = 0u64;
        let mut ok_best = 0u64;
        let mut ok_best_raw = 0u64;
        let vi_cur = views.iter().position(|x| x.name == v.name).unwrap_or(0) as i8;
        for i in 0..n_px {
            let ri = hits[i];
            if ri == u32::MAX {
                continue;
            }
            if !v.mask[i] {
                continue;
            }
            let photo = v.raw_cls[i];
            if photo == 0 {
                continue;
            }
            let rec = &recs[ri as usize];
            let pred = class_of_rgb(rec.albedo);
            tot += 1;
            confusion[photo as usize][pred as usize] += 1;
            hit_state[rec.state as usize] += 1;
            v_sup[photo as usize] += 1;
            v_pred[pred as usize] += 1;
            if rec.best_view == vi_cur {
                hits_best += 1;
                if pred == photo {
                    ok_best += 1;
                }
                if pred == v.raw_cls[i] {
                    ok_best_raw += 1;
                }
            }
            if pred == photo {
                ok += 1;
                hit_state_ok[rec.state as usize] += 1;
                v_hit[photo as usize] += 1;
                v_pred_ok[pred as usize] += 1;
            }
            if pred == v.cls[i] {
                maj_ok += 1;
            }
            if let Some(&sp) = style_class.get(&rec.label) {
                v_st_tot += 1;
                st_sup[photo as usize] += 1;
                st_pred[sp as usize] += 1;
                if sp == photo {
                    v_st_ok += 1;
                    st_hit[photo as usize] += 1;
                    st_pred_ok[sp as usize] += 1;
                }
            }
        }
        tot_px += tot;
        tot_ok += ok;
        tot_raw_ok += maj_ok;
        st_tot += v_st_tot;
        st_ok += v_st_ok;
        for k in 1..7 {
            sup[k] += v_sup[k];
            hit[k] += v_hit[k];
            pred_cnt[k] += v_pred[k];
            pred_ok[k] += v_pred_ok[k];
        }
        let mut classes = serde_json::Map::new();
        for k in 1..7 {
            if v_sup[k] == 0 {
                continue;
            }
            let recall = v_hit[k] as f64 / v_sup[k] as f64;
            let precision = if v_pred[k] > 0 {
                v_pred_ok[k] as f64 / v_pred[k] as f64
            } else {
                0.0
            };
            classes.insert(
                CLASS_NAMES[k].to_string(),
                json!({
                    "recall": round4(recall),
                    "precision": round4(precision),
                    "support": v_sup[k],
                }),
            );
        }
        per_view.insert(
            v.name.clone(),
            json!({
                "pixels": tot,
                "accuracy": round4(if tot > 0 { ok as f64 / tot as f64 } else { 0.0 }),
                "majority_accuracy": round4(if tot > 0 { maj_ok as f64 / tot as f64 } else { 0.0 }),
                "style_accuracy": round4(if v_st_tot > 0 { v_st_ok as f64 / v_st_tot as f64 } else { 0.0 }),
                "hits_confirmed": hit_state[0],
                "hits_disputed": hit_state[1],
                "hits_synthetic": hit_state[2],
                "hits_unseen": hit_state[3],
                "ok_confirmed": hit_state_ok[0],
                "hits_best_view": hits_best,
                "ok_best_view": ok_best,
                "ok_best_view_raw": ok_best_raw,
                "ok_disputed": hit_state_ok[1],
                "per_class": classes,
            }),
        );
    }
    let mut classes_all = serde_json::Map::new();
    let mut macro_recall = 0.0f64;
    let mut n_classes = 0usize;
    for k in 1..7 {
        if sup[k] == 0 {
            continue;
        }
        let recall = hit[k] as f64 / sup[k] as f64;
        let precision = if pred_cnt[k] > 0 {
            pred_ok[k] as f64 / pred_cnt[k] as f64
        } else {
            0.0
        };
        macro_recall += recall;
        n_classes += 1;
        classes_all.insert(
            CLASS_NAMES[k].to_string(),
            json!({
                "recall": round4(recall),
                "precision": round4(precision),
                "support": sup[k],
                "predicted": pred_cnt[k],
            }),
        );
    }
    let mut st_classes = serde_json::Map::new();
    let mut st_macro = 0.0f64;
    let mut st_n = 0usize;
    for k in 1..7 {
        if st_sup[k] == 0 {
            continue;
        }
        let recall = st_hit[k] as f64 / st_sup[k] as f64;
        let precision = if st_pred[k] > 0 {
            st_pred_ok[k] as f64 / st_pred[k] as f64
        } else {
            0.0
        };
        st_macro += recall;
        st_n += 1;
        st_classes.insert(
            CLASS_NAMES[k].to_string(),
            json!({
                "recall": round4(recall),
                "precision": round4(precision),
                "support": st_sup[k],
            }),
        );
    }
    let n_surface = recs.len() as u64;
    let frac = |n: u64| -> f64 {
        if n_surface > 0 {
            round4(n as f64 / n_surface as f64)
        } else {
            0.0
        }
    };
    let palette_json: Vec<Value> = palette
        .iter()
        .enumerate()
        .map(|(pi, pe)| {
            json!({
                "id": palette_ids[pi],
                "name": format!("palette_{}", CLASS_NAMES[pe.cls as usize]),
                "class": CLASS_NAMES[pe.cls as usize],
                "color": pe.rgb,
                "cells": palette_cells[pi],
            })
        })
        .collect();
    let seconds = t0.elapsed().as_secs_f32();
    let report_json = json!({
        "views": views.iter().map(|v| v.name.clone()).collect::<Vec<_>>(),
        "observed": views.iter().filter(|v| v.observed).map(|v| v.name.clone()).collect::<Vec<_>>(),
        "synthetic": views.iter().filter(|v| !v.observed).map(|v| v.name.clone()).collect::<Vec<_>>(),
        "surface_cells": n_surface,
        "confirmed": counts[ST_CONFIRMED as usize],
        "disputed": counts[ST_DISPUTED as usize],
        "synthetic_cells": counts[ST_SYNTHETIC as usize],
        "unseen": counts[ST_UNSEEN as usize],
        "hidden": counts[ST_UNSEEN as usize],
        "evidence_map": evidence_json,
        "confirmed_frac": frac(counts[ST_CONFIRMED as usize]),
        "disputed_frac": frac(counts[ST_DISPUTED as usize]),
        "inferred_frac": frac(counts[ST_SYNTHETIC as usize] + counts[ST_UNSEEN as usize]),
        "palette": { "k": palette.len(), "budget": PALETTE_K, "regions": palette_json },
        "styles_updated": styles_updated,
        "accuracy": {
            "per_view": per_view,
            "pixels": tot_px,
            "overall": round4(if tot_px > 0 { tot_ok as f64 / tot_px as f64 } else { 0.0 }),
            "majority_overall": round4(if tot_px > 0 { tot_raw_ok as f64 / tot_px as f64 } else { 0.0 }),
            "macro_recall": round4(if n_classes > 0 { macro_recall / n_classes as f64 } else { 0.0 }),
            "per_class": classes_all,
        },
        "style_accuracy": {
            "overall": round4(if st_tot > 0 { st_ok as f64 / st_tot as f64 } else { 0.0 }),
            "macro_recall": round4(if st_n > 0 { st_macro / st_n as f64 } else { 0.0 }),
            "per_class": st_classes,
        },
        "confusion": (1..7).map(|ph| {
            let mut row = serde_json::Map::new();
            for pr in 1..7 {
                if confusion[ph][pr] > 0 {
                    row.insert(CLASS_NAMES[pr].to_string(), json!(confusion[ph][pr]));
                }
            }
            (CLASS_NAMES[ph].to_string(), Value::Object(row))
        }).collect::<serde_json::Map<String, Value>>(),
        "albedo_cells": albedo.len(),
        "seconds": (seconds * 10.0).round() / 10.0,
    });
    progress(1.0, "раскраска готова");
    Ok(PaintOutcome {
        albedo_cells: albedo.len(),
        albedo,
        report: report_json,
        seconds,
        cell_h: h,
        evidence,
        evidence_summary,
    })
}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Per-vertex albedo colours for the exported GLB (`COLOR_0`).
pub fn vertex_colours(grid: &Grid, outcome: &PaintOutcome, mesh: &Mesh) -> Vec<[u8; 3]> {
    let normals = vertex_normals(mesh);
    let mut out = Vec::with_capacity(mesh.positions.len());
    for (i, p) in mesh.positions.iter().enumerate() {
        let fallback = grid
            .style(grid.surface_region(*p, normals[i], grid.h * 1.5))
            .color;
        out.push(outcome.colour_at(*p, fallback));
    }
    out
}

/// Sparse albedo sidecar: magic `ALBD0001`, u32 cell count, then `(i32 x, y, z, u8 r, g, b)`.
pub fn write_albedo_bin(path: &Path, albedo: &HashMap<IVec3, [u8; 3]>) -> io::Result<usize> {
    let mut keys: Vec<IVec3> = albedo.keys().copied().collect();
    keys.sort_by_key(|k| (k.z, k.y, k.x));
    let mut out: Vec<u8> = Vec::with_capacity(12 + keys.len() * 15);
    out.extend_from_slice(b"ALBD0001");
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for k in keys {
        out.extend_from_slice(&k.x.to_le_bytes());
        out.extend_from_slice(&k.y.to_le_bytes());
        out.extend_from_slice(&k.z.to_le_bytes());
        let c = albedo[&k];
        out.extend_from_slice(&c);
    }
    std::fs::write(path, &out)?;
    Ok(out.len())
}

/// Reads a sparse albedo sidecar written by [`write_albedo_bin`].
pub fn read_albedo_bin(path: &Path) -> io::Result<HashMap<IVec3, [u8; 3]>> {
    let data = std::fs::read(path)?;
    if data.len() < 12 || &data[..8] != b"ALBD0001" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not an albedo sidecar",
        ));
    }
    let n = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    if data.len() != 12 + n * 15 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated albedo sidecar",
        ));
    }
    let mut out = HashMap::with_capacity(n);
    for i in 0..n {
        let b = &data[12 + i * 15..12 + (i + 1) * 15];
        let x = i32::from_le_bytes(b[0..4].try_into().unwrap());
        let y = i32::from_le_bytes(b[4..8].try_into().unwrap());
        let z = i32::from_le_bytes(b[8..12].try_into().unwrap());
        out.insert(IVec3::new(x, y, z), [b[12], b[13], b[14]]);
    }
    Ok(out)
}

/// Sparse evidence sidecar (`EVID0001`): 40-byte header (cell size, view masks, supported count,
/// state counts, cell count) followed by 16-byte cells: `(i32 x, y, z, u8 state, u8 obs, u8 syn,
/// u8 conf)`.
pub fn write_evidence_bin(
    path: &Path,
    cells: &HashMap<IVec3, EvidenceCell>,
    summary: &EvidenceSummary,
) -> io::Result<usize> {
    let mut keys: Vec<IVec3> = cells.keys().copied().collect();
    keys.sort_by_key(|k| (k.z, k.y, k.x));
    let mut out: Vec<u8> = Vec::with_capacity(40 + keys.len() * 16);
    out.extend_from_slice(EVIDENCE_MAGIC);
    out.extend_from_slice(&summary.cell_h.to_le_bytes());
    out.push(summary.observed_mask);
    out.push(summary.synthetic_mask);
    out.extend_from_slice(&[0u8, 0u8]);
    out.extend_from_slice(&summary.supported.to_le_bytes());
    for c in summary.counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    debug_assert_eq!(out.len(), 40);
    for k in keys {
        let c = cells[&k];
        out.extend_from_slice(&k.x.to_le_bytes());
        out.extend_from_slice(&k.y.to_le_bytes());
        out.extend_from_slice(&k.z.to_le_bytes());
        out.extend_from_slice(&[c.state, c.obs, c.syn, c.conf]);
    }
    std::fs::write(path, &out)?;
    Ok(out.len())
}

/// Reads an evidence sidecar written by [`write_evidence_bin`].
pub fn read_evidence_bin(
    path: &Path,
) -> io::Result<(EvidenceSummary, HashMap<IVec3, EvidenceCell>)> {
    let data = std::fs::read(path)?;
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    if data.len() < 40 || &data[..8] != EVIDENCE_MAGIC {
        return Err(bad("not an evidence sidecar"));
    }
    let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let summary = EvidenceSummary {
        cell_h: f32::from_le_bytes(data[8..12].try_into().unwrap()),
        observed_mask: data[12],
        synthetic_mask: data[13],
        supported: u32_at(16),
        counts: [u32_at(20), u32_at(24), u32_at(28), u32_at(32)],
        cells: u32_at(36),
    };
    let n = summary.cells as usize;
    if data.len() != 40 + n * 16 {
        return Err(bad("truncated evidence sidecar"));
    }
    let mut cells = HashMap::with_capacity(n);
    for i in 0..n {
        let b = &data[40 + i * 16..40 + (i + 1) * 16];
        let x = i32::from_le_bytes(b[0..4].try_into().unwrap());
        let y = i32::from_le_bytes(b[4..8].try_into().unwrap());
        let z = i32::from_le_bytes(b[8..12].try_into().unwrap());
        cells.insert(
            IVec3::new(x, y, z),
            EvidenceCell {
                state: b[12],
                obs: b[13],
                syn: b[14],
                conf: b[15],
            },
        );
    }
    Ok((summary, cells))
}

/// Reads only the 40-byte header of an evidence sidecar (cheap summary for `/api/meta`).
pub fn read_evidence_header(path: &Path) -> io::Result<EvidenceSummary> {
    use std::io::Read;
    let mut buf = [0u8; 40];
    std::fs::File::open(path)?.read_exact(&mut buf)?;
    if &buf[..8] != EVIDENCE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not an evidence sidecar",
        ));
    }
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    Ok(EvidenceSummary {
        cell_h: f32::from_le_bytes(buf[8..12].try_into().unwrap()),
        observed_mask: buf[12],
        synthetic_mask: buf[13],
        supported: u32_at(16),
        counts: [u32_at(20), u32_at(24), u32_at(28), u32_at(32)],
        cells: u32_at(36),
    })
}

/// Magic of the evidence sidecar.
pub const EVIDENCE_MAGIC: &[u8; 8] = b"EVID0001";

/// Evidence state of the nearest surface cell to a world point (mm); [`ST_UNSEEN`] when none of
/// the 27 surrounding cells is in the map.
pub fn evidence_state_at(cells: &HashMap<IVec3, EvidenceCell>, p: Vec3, cell_h: f32) -> u8 {
    let q = p / cell_h;
    let c = q.round().as_ivec3();
    let mut best: Option<(u8, f32)> = None;
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let k = c + IVec3::new(dx, dy, dz);
                if let Some(ev) = cells.get(&k) {
                    let d = (k.as_vec3() - q).length_squared();
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((ev.state, d));
                    }
                }
            }
        }
    }
    best.map(|(s, _)| s).unwrap_or(ST_UNSEEN)
}

/// Albedo colour (sRGB) of the nearest surface cell to a world point (mm) from a sparse
/// `albedo.bin` map; `None` when none of the 27 surrounding cells is in the map.
pub fn albedo_rgb_at(cells: &HashMap<IVec3, [u8; 3]>, p: Vec3, cell_h: f32) -> Option<[u8; 3]> {
    let q = p / cell_h;
    let c = q.round().as_ivec3();
    let mut best: Option<([u8; 3], f32)> = None;
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let k = c + IVec3::new(dx, dy, dz);
                if let Some(col) = cells.get(&k) {
                    let d = (k.as_vec3() - q).length_squared();
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((*col, d));
                    }
                }
            }
        }
    }
    best.map(|(c, _)| c)
}

// ----------------------------------------------------------------------------------------------
// tests
// ----------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use sculpt_sdf::Primitive;
    use sculpt_sdf::block::BS3;
    use sculpt_sdf::field_io::write_field;

    #[test]
    fn view_bits_follow_canonical_order() {
        assert_eq!(view_bit("front"), 1);
        assert_eq!(view_bit("left"), 2);
        assert_eq!(view_bit("right"), 4);
        assert_eq!(view_bit("back"), 8);
        assert_eq!(view_bit("top"), 0);
    }

    #[test]
    fn lab_roundtrip_and_class_thresholds() {
        for c in [
            [200u8, 180, 160],
            [40, 38, 36],
            [190, 60, 50],
            [20, 15, 14],
            [220, 210, 200],
            [110, 100, 80],
        ] {
            let lab = lab_of_u8(c);
            let back = f_to_u8(lab_to_srgb(lab));
            for k in 0..3 {
                assert!(
                    (back[k] as i32 - c[k] as i32).abs() <= 2,
                    "{c:?} -> {back:?}"
                );
            }
        }
        assert_eq!(class_of_rgb([200, 40, 40]), RED);
        assert_eq!(class_of_rgb([220, 215, 200]), TEETH);
        assert_eq!(class_of_rgb([25, 20, 18]), DARK);
        assert_eq!(class_of_rgb([150, 120, 80]), OLIVE);
    }

    #[test]
    fn kmeans_palette_is_deterministic_and_separates_two_colours() {
        let mut pts = Vec::new();
        for i in 0..100 {
            let t = i as f32 / 100.0;
            pts.push(srgb_to_lab([0.05 + 0.01 * t, 0.05, 0.05]));
            pts.push(srgb_to_lab([0.8, 0.1 + 0.01 * t, 0.1]));
        }
        let p1 = kmeans_palette(&pts, 2);
        let p2 = kmeans_palette(&pts, 2);
        assert_eq!(p1.len(), 2);
        assert_eq!(p1[0].1, p2[0].1);
        assert_eq!(p1[1].1, p2[1].1);
        // one dark and one red cluster
        let mut cls: Vec<u8> = p1.iter().map(|(_, rgb)| class_of_rgb(*rgb)).collect();
        cls.sort_unstable();
        assert_eq!(cls, vec![DARK, RED]);
    }

    #[test]
    fn albedo_sidecar_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ai-sculpt-paint-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("albedo.bin");
        let mut m = HashMap::new();
        m.insert(IVec3::new(1, -2, 3), [10, 20, 30]);
        m.insert(IVec3::new(-5, 6, 7), [200, 100, 50]);
        let n = write_albedo_bin(&p, &m).unwrap();
        assert_eq!(n, 12 + 2 * 15);
        let back = read_albedo_bin(&p).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[&IVec3::new(1, -2, 3)], [10, 20, 30]);
        assert_eq!(back[&IVec3::new(-5, 6, 7)], [200, 100, 50]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Sphere field labelled "coat": a red front sheet and a dark left sheet (no back/right).
    /// Front-only cells confirm the red style, the shared front-left quadrant is disputed ->
    /// palette, the unseen back side stays inferred.
    #[test]
    fn paint_projects_colours_and_palette_handles_conflicts() {
        let dir = std::env::temp_dir().join(format!("ai-sculpt-paint-proj-{}", std::process::id()));
        let refs = dir.join("refs");
        std::fs::create_dir_all(&refs).unwrap();
        let mut grid = Grid::new(4.0, 4.0);
        let coat = grid.ensure_region("coat", None);
        grid.set_style(coat, Some(RegionStyle::new([10, 10, 10], 0.6, 0.0)));
        grid.add_primitive(&Primitive::Sphere {
            center: [0.0, 0.0, 900.0],
            radius: 60.0,
        });
        let keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
        for k in &keys {
            let b = Arc::make_mut(grid.blocks_mut().get_mut(k).unwrap());
            b.labels = Some(Box::new([coat; BS3]));
        }
        let sheet = |w: usize, h: usize, color: [u8; 3]| -> (Vec<u8>, sculpt_refs::Mask) {
            let mut rgb = vec![255u8; w * h * 3];
            let mut mask = vec![false; w * h];
            for y in 0..h {
                for x in 0..w {
                    let u = (x as f32 + 0.5 - w as f32 * 0.5) * SHEET_MM_PER_PX;
                    let z = SHEET_HEIGHT_MM - (y as f32 + 0.5) * SHEET_MM_PER_PX;
                    let dv = z - 900.0;
                    // sphere of radius 60 mm in both sheets (front sheet u = x, left sheet u = y;
                    // the sphere spans [-60, 60] in every horizontal axis)
                    if (u * u + dv * dv).sqrt() <= 62.0 {
                        mask[x + y * w] = true;
                        for c in 0..3 {
                            rgb[(x + y * w) * 3 + c] = color[c];
                        }
                    }
                }
            }
            (rgb, sculpt_refs::Mask::new(w, h, mask))
        };
        let (front, fmask) = sheet(254, 500, [210, 40, 36]);
        let (left, lmask) = sheet(136, 500, [26, 24, 22]);
        sculpt_refs::write_png(
            &refs.join("front.png"),
            &sculpt_refs::encode_rgb_png(&front, 254, 500),
        )
        .unwrap();
        sculpt_refs::write_png(
            &refs.join("front_mask.png"),
            &sculpt_refs::mask_to_png(&fmask),
        )
        .unwrap();
        sculpt_refs::write_png(
            &refs.join("left.png"),
            &sculpt_refs::encode_rgb_png(&left, 136, 500),
        )
        .unwrap();
        sculpt_refs::write_png(
            &refs.join("left_mask.png"),
            &sculpt_refs::mask_to_png(&lmask),
        )
        .unwrap();
        let report = json!({"views_present": ["front", "left"], "views_mirrored": {}});
        let out = paint_job_field(&mut grid, &dir, &report, &mut |_, _| {}).unwrap();
        assert!(out.albedo_cells > 1000, "albedo cells {}", out.albedo_cells);
        let pr = &out.report;
        assert!(
            pr["confirmed"].as_u64().unwrap() > 0,
            "confirmed: {}",
            pr["confirmed"]
        );
        assert!(
            pr["disputed"].as_u64().unwrap() > 0,
            "front red vs left dark in the shared quadrant must be disputed: {}",
            pr["disputed"]
        );
        assert!(
            pr["inferred_frac"].as_f64().unwrap() > 0.1,
            "the unseen back side is inferred: {}",
            pr["inferred_frac"]
        );
        assert!(pr["palette"]["regions"].as_array().unwrap().len() >= 2);
        // style of the coat moved towards the projected photo colour (reddish)
        let st = grid.style(coat);
        assert!(st.color[0] > st.color[2], "coat style {st:?}");
        // the field survives a save/load roundtrip with palette regions and styles
        let fp = dir.join("out.field");
        write_field(&fp, &grid).unwrap();
        let back = sculpt_sdf::field_io::read_field(&fp).unwrap();
        assert!(back.regions.iter().any(|r| r.name.starts_with("palette_")));
        assert!(back.styles.len() > 2);
        // accuracy was measured
        let acc = pr["accuracy"]["overall"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&acc), "accuracy {acc}");
        // evidence map: observed views front+left, missing back -> mirrored/missing hints, the
        // mirrored/synthetic state must not appear here (no synthetic sheets), hidden cells exist
        let em = &pr["evidence_map"];
        assert_eq!(em["views_observed"], json!(["front", "left"]));
        assert_eq!(em["views_missing"], json!(["right", "back"]));
        assert_eq!(em["states"]["confirmed"], pr["confirmed"]);
        assert_eq!(em["states"]["disputed"], pr["disputed"]);
        assert!(
            em["hints"]
                .as_array()
                .unwrap()
                .iter()
                .any(|h| h["view"] == "right" && h["kind"] == "missing")
        );
        let ind = &em["fracs"];
        let sum: f64 = ["confirmed", "disputed", "synthetic", "hidden"]
            .iter()
            .map(|k| ind[*k].as_f64().unwrap())
            .sum();
        assert!((sum - 1.0).abs() < 0.002, "evidence fracs sum {sum}: {ind}");
        // hidden cells (back-facing, occluded from the two observed sheets) are real: the sphere
        // back side is not seen by front or left
        assert!(out.evidence_summary.counts[ST_UNSEEN as usize] > 0);
        // per-cell evidence: front-only cell visible from the front sheet
        let front_cell = out
            .evidence
            .iter()
            .find(|(_, e)| e.state == ST_CONFIRMED && e.obs == 1)
            .map(|(k, e)| (*k, *e));
        let Some((k, cell)) = front_cell else {
            panic!("no front-only confirmed cell in the evidence map");
        };
        assert_eq!(cell.obs, 1, "observed bit = front");
        assert_eq!(cell.conf, 165);
        assert_eq!(
            evidence_state_at(&out.evidence, k.as_vec3() * out.cell_h, out.cell_h),
            ST_CONFIRMED
        );
        // sidecar roundtrip preserves the header and every cell
        let ep = dir.join("evid.bin");
        let n = write_evidence_bin(&ep, &out.evidence, &out.evidence_summary).unwrap();
        assert_eq!(n, 40 + out.evidence.len() * 16);
        let (summ, cells) = read_evidence_bin(&ep).unwrap();
        assert_eq!(summ, out.evidence_summary);
        assert_eq!(read_evidence_header(&ep).unwrap(), out.evidence_summary);
        assert_eq!(cells.len(), out.evidence.len());
        assert_eq!(cells[&k], cell);
        // missing-view hints: right/back missing, mirroring not applicable without synthetic sheets
        let _ = std::fs::remove_dir_all(&dir);
    }
}
