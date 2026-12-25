//! Deviation overlay: the model silhouette against a reference silhouette,
//! pixel-coloured by class (overlap / missing / excess) with the reference
//! contour drawn on top.

use sculpt_sdf::Grid;

use crate::fit::model_mask;
use crate::mask::{boundary_pixels, encode_rgb_png, iou_masks};
use crate::store::RefImage;

/// Result of a deviation overlay render.
#[derive(Clone, Debug)]
pub struct OverlayResult {
    pub width: usize,
    pub height: usize,
    pub png: Vec<u8>,
    pub iou: f32,
    /// Share of image pixels that are reference-only (missing material).
    pub missing_frac: f32,
    /// Share of image pixels that are model-only (excess material).
    pub excess_frac: f32,
    /// Share of image pixels where model and reference overlap.
    pub overlap_frac: f32,
}

const BG: [u8; 3] = [26, 28, 32];
const OVERLAP: [u8; 3] = [132, 140, 128];
const CONTOUR: [u8; 3] = [245, 245, 240];
const MISSING: [u8; 3] = [64, 116, 226];
const EXCESS: [u8; 3] = [230, 82, 60];

/// Colours: overlap gray-green, reference contour white, reference-only blue
/// (material is missing), model-only red (excess material).
pub fn deviation_overlay(grid: &Grid, r: &RefImage) -> OverlayResult {
    let model = model_mask(grid, r, 1);
    let (w, h) = (r.width, r.height);
    let mut on_contour = vec![false; w * h];
    for (x, y) in boundary_pixels(&r.mask) {
        on_contour[x + y * w] = true;
    }
    let mut rgb = vec![0u8; w * h * 3];
    let (mut missing, mut excess, mut both) = (0usize, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = x + y * w;
            let m = model.get(x, y);
            let t = r.mask.get(x, y);
            let col = match (m, t) {
                (true, true) => {
                    both += 1;
                    if on_contour[i] { CONTOUR } else { OVERLAP }
                }
                (false, true) => {
                    missing += 1;
                    MISSING
                }
                (true, false) => {
                    excess += 1;
                    EXCESS
                }
                (false, false) => BG,
            };
            rgb[i * 3..i * 3 + 3].copy_from_slice(&col);
        }
    }
    let n = (w * h).max(1) as f32;
    OverlayResult {
        width: w,
        height: h,
        png: encode_rgb_png(&rgb, w, h),
        iou: iou_masks(&model, &r.mask),
        missing_frac: missing as f32 / n,
        excess_frac: excess as f32 / n,
        overlap_frac: both as f32 / n,
    }
}
