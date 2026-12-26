//! Shading analysis of a reference image: depth cues for a text-only agent.
//!
//! Luminance of the stored RGB pixels inside a selection mask is summarised as
//! contrast, gradient statistics, the direction in which brightness grows and
//! a coarse 0..9 luminance grid. A smooth brightness ramp across a ray means a
//! rounded (conical) surface; flat steps mean flat faces.

use crate::mask::Mask;
use crate::store::RefImage;

/// Result of [`shading_report`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShadingReport {
    /// Grid columns and rows.
    pub cols: usize,
    pub rows: usize,
    /// Bounding box of the selection in image pixels `[x0, y0, x1, y1)`.
    pub roi_px: [usize; 4],
    /// Rows of digits `0..9` (darkest..brightest luminance in the selection);
    /// `.` marks grid cells without selected pixels.
    pub grid: Vec<String>,
    pub luma_min: f32,
    pub luma_max: f32,
    pub luma_mean: f32,
    /// `(p95 - p05) / 255` of luminance, `0..1`.
    pub contrast: f32,
    /// Mean and p90 gradient magnitude, luminance units per pixel.
    pub grad_mean: f32,
    pub grad_p90: f32,
    /// Direction of increasing brightness in image coordinates (degrees:
    /// 0 = +x right, 90 = +y down), from the mean gradient vector.
    pub bright_dir_deg: f32,
    /// Number of selected (foreground) pixels.
    pub pixels: usize,
}

fn luma(rgb: &[u8], i: usize) -> f32 {
    0.299 * rgb[i] as f32 + 0.587 * rgb[i + 1] as f32 + 0.114 * rgb[i + 2] as f32
}

/// Shading analysis of the reference inside `selection` (same pixel grid as
/// the reference; usually a feature mask from `ref_add_mask` or `r.mask`).
/// `cols` is clamped to `4..=32`. Returns `None` when the reference has no RGB
/// pixels, the sizes differ or the selection is empty.
pub fn shading_report(r: &RefImage, selection: &Mask, cols: usize) -> Option<ShadingReport> {
    let rgb = r.rgb.as_ref()?;
    let (w, h) = (r.width, r.height);
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return None;
    }
    if selection.width != w || selection.height != h {
        return None;
    }
    // Mask::bbox() is inclusive; work with a half-open box [x0, x1) x [y0, y1).
    let [bx0, by0, bx1, by1] = selection.bbox()?;
    let (x0, y0, x1, y1) = (bx0, by0, bx1 + 1, by1 + 1);
    let cols = cols.clamp(4, 32);
    let mut l = vec![0f32; w * h];
    for (i, px) in l.iter_mut().enumerate() {
        *px = luma(rgb, i * 3);
    }
    // Selected luminance values, gradient magnitudes and the summed gradient.
    let mut vals: Vec<f32> = Vec::new();
    let mut mags: Vec<f32> = Vec::new();
    let (mut gx_sum, mut gy_sum) = (0f64, 0f64);
    for y in 0..h {
        for x in 0..w {
            if !selection.get(x, y) {
                continue;
            }
            let c = l[x + y * w];
            vals.push(c);
            // One-sided differences at the selection boundary: luminance
            // outside the selection (background) must not leak into the gradient.
            let xm = if x > 0 && selection.get(x - 1, y) {
                x - 1
            } else {
                x
            };
            let xp = if x + 1 < w && selection.get(x + 1, y) {
                x + 1
            } else {
                x
            };
            let ym = if y > 0 && selection.get(x, y - 1) {
                y - 1
            } else {
                y
            };
            let yp = if y + 1 < h && selection.get(x, y + 1) {
                y + 1
            } else {
                y
            };
            let gx = (l[xp + y * w] - l[xm + y * w]) / ((xp - xm).max(1) as f32);
            let gy = (l[x + yp * w] - l[x + ym * w]) / ((yp - ym).max(1) as f32);
            mags.push((gx * gx + gy * gy).sqrt());
            gx_sum += gx as f64;
            gy_sum += gy as f64;
        }
    }
    let n = vals.len();
    if n == 0 {
        return None;
    }
    let luma_mean = vals.iter().sum::<f32>() / n as f32;
    let mut sorted = vals.clone();
    sorted.sort_by(f32::total_cmp);
    let pct = |q: f32| -> f32 {
        let idx = ((q * (n - 1) as f32).round() as usize).min(n - 1);
        sorted[idx]
    };
    let luma_min = sorted[0];
    let luma_max = sorted[n - 1];
    let contrast = (pct(0.95) - pct(0.05)) / 255.0;
    let grad_mean = mags.iter().sum::<f32>() / n as f32;
    mags.sort_by(f32::total_cmp);
    let grad_p90 = mags[((0.9 * (n - 1) as f32).round() as usize).min(n - 1)];
    let bright_dir_deg = (gy_sum.atan2(gx_sum).to_degrees() as f32 + 360.0) % 360.0;

    // Coarse luminance grid over the selection bounding box.
    let (rw, rh) = (x1 - x0, y1 - y0);
    let rows = (((rh as f32) * cols as f32 / rw as f32).round() as usize).clamp(1, 32);
    let mut sum = vec![0f64; cols * rows];
    let mut cnt = vec![0usize; cols * rows];
    for y in y0..y1 {
        for x in x0..x1 {
            if !selection.get(x, y) {
                continue;
            }
            let cx = ((x - x0) * cols / rw).min(cols - 1);
            let cy = ((y - y0) * rows / rh).min(rows - 1);
            sum[cx + cy * cols] += l[x + y * w] as f64;
            cnt[cx + cy * cols] += 1;
        }
    }
    let span = (luma_max - luma_min).max(1e-6);
    let mut grid = Vec::with_capacity(rows);
    for cy in 0..rows {
        let mut row = String::with_capacity(cols);
        for cx in 0..cols {
            let i = cx + cy * cols;
            if cnt[i] == 0 {
                row.push('.');
            } else {
                let v = (sum[i] / cnt[i] as f64) as f32;
                let d = (((v - luma_min) / span) * 9.999).clamp(0.0, 9.0) as u8;
                row.push((b'0' + d) as char);
            }
        }
        grid.push(row);
    }
    Some(ShadingReport {
        cols,
        rows,
        roi_px: [x0, y0, x1, y1],
        grid,
        luma_min,
        luma_max,
        luma_mean,
        contrast,
        grad_mean,
        grad_p90,
        bright_dir_deg,
        pixels: n,
    })
}
