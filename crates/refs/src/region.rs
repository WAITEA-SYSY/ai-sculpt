//! Region masks: the projection of a document region's solid compared with a
//! named feature mask on a reference image (e.g. the mouth or an eye).
//!
//! The model side is the union projection of the region solid — inside band
//! cells whose region label matches plus the region's solid blocks — the same
//! construction as the silhouette, restricted to one region. The reference
//! side is the feature mask attached with `ref_add_mask`.

use glam::{IVec3, Vec3};
use sculpt_sdf::block::{BS, BlockKey, local_index};
use sculpt_sdf::{Grid, GridView};

use crate::fit::projected_mask_with;
use crate::mask::{Mask, chamfer_mm, downsample_mask, iou_masks};
use crate::store::RefImage;

/// Metrics of a model region mask against a reference feature mask.
#[derive(Clone, Debug)]
pub struct RegionMaskMetrics {
    pub iou: f32,
    pub chamfer_mm: f32,
    /// Share of foreground pixels in the model and reference masks.
    pub model_frac: f32,
    pub ref_frac: f32,
    pub width: usize,
    pub height: usize,
    /// Model region mask (downsampled by `step`).
    pub model: Mask,
    /// Reference feature mask (downsampled by `step`).
    pub target: Mask,
}

/// Inside boundary-layer cells of one region: cells of the region with at
/// least one face neighbour that is outside the solid or belongs to another
/// region. Their projection covers the projection of the whole region solid.
fn region_inside_points(grid: &Grid, id: u16) -> Vec<Vec3> {
    const DIRS: [IVec3; 6] = [
        IVec3::new(1, 0, 0),
        IVec3::new(-1, 0, 0),
        IVec3::new(0, 1, 0),
        IVec3::new(0, -1, 0),
        IVec3::new(0, 0, 1),
        IVec3::new(0, 0, -1),
    ];
    let h = grid.h;
    let gv = GridView::new(grid);
    let mut pts = Vec::new();
    for (key, block) in grid.blocks.iter() {
        let origin = key.origin_cell();
        let chunk = gv.chunk(*key);
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    if block.phi[local_index(lx, ly, lz)] >= 0 {
                        continue;
                    }
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    if chunk.label_at(c) != id {
                        continue;
                    }
                    let boundary = DIRS.iter().any(|d| {
                        let n = c + *d;
                        chunk.sample_cell(n) >= 0.0 || chunk.label_at(n) != id
                    });
                    if boundary {
                        pts.push((c.as_vec3() + Vec3::splat(0.5)) * h);
                    }
                }
            }
        }
    }
    pts
}

/// Projected mask of a document region at the reference resolution divided by
/// `step`. `None` when the region does not exist. A region with no inside
/// cells yields an empty mask.
pub fn region_model_mask(grid: &Grid, r: &RefImage, region: &str, step: usize) -> Option<Mask> {
    let id = grid.region_by_name(region)?.id;
    let points = region_inside_points(grid, id);
    let solids: Vec<BlockKey> = grid
        .solid
        .iter_set()
        .filter(|k| grid.solid_region.get(k).copied().unwrap_or(0) == id)
        .collect();
    let full = projected_mask_with(grid, &points, &solids, r, None);
    Some(downsample_mask(&full, step.max(1)))
}

/// Region mask metrics against the reference's feature mask of the same name.
/// `None` when the region does not exist on the model, or the reference has no
/// feature mask with that name.
pub fn region_mask_metrics(
    grid: &Grid,
    r: &RefImage,
    region: &str,
    step: usize,
) -> Option<RegionMaskMetrics> {
    let target_full = r.feature_mask(region)?;
    let step = step.max(1);
    let model = region_model_mask(grid, r, region, step)?;
    let target = downsample_mask(target_full, step);
    let (px_u, px_v) = r.pixel_mm();
    let n = (model.width * model.height).max(1) as f32;
    Some(RegionMaskMetrics {
        iou: iou_masks(&model, &target),
        chamfer_mm: chamfer_mm(&model, &target, px_u * step as f32, px_v * step as f32),
        model_frac: model.count() as f32 / n,
        ref_frac: target.count() as f32 / n,
        width: model.width,
        height: model.height,
        model,
        target,
    })
}
