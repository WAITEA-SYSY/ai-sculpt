//! `sculpt-refs` — reference silhouettes, landmarks and silhouette fitting.

pub mod deform;
pub mod fit;
pub mod landmark;
pub mod mask;
pub mod overlay;
pub mod region;
pub mod shading;
pub mod store;

pub use deform::{
    CanonicalView, LandmarkErrors, MaskSdf, RefineOptions, RefineOutput, RefineReport, RefineView,
    RoundLog, Symmetry, ViewMetrics, canonical_view, smooth_refine,
};

pub use fit::{
    MorphParams, SilhouetteMetrics, apply_morph, default_pivot, fit_morphs, fit_silhouette,
    iou_model_ref, iou_morphed, model_mask, silhouette_metrics,
};
pub use landmark::{
    LandmarkError, landmark_errors, landmark_errors_indexed, landmark_line, landmark_target,
    max_error, p95, region_anchor,
};
pub use mask::image_from_bytes;
pub use mask::{
    Mask, MaskStats, boundary_pixels, chamfer_mm, decode_png, downsample_mask, encode_rgb_png,
    extract_mask_from_image, iou_masks, load_mask, load_rgb, mask_to_png, mask_to_reference_png,
    write_png,
};
pub use overlay::{OverlayResult, deviation_overlay, mask_overlay_png};
pub use region::{RegionMaskMetrics, region_mask_metrics, region_model_mask};
pub use shading::{ShadingReport, shading_report};
pub use store::{
    FeatureMask, Landmark, LandmarkAnchor, RefImage, RefStore, WorldRect, projected_colour,
};

/// Errors returned by reference handling.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum RefError {
    #[error("файл/IO: {0}")]
    Io(String),
    #[error("изображение: {0}")]
    Image(String),
    #[error("силуэт: {0}")]
    EmptyMask(String),
    #[error("референс {0} не найден")]
    NotFound(u32),
    #[error("неверные аргументы: {0}")]
    BadInput(String),
}
