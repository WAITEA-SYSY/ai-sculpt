//! `sculpt-measure` — read-only measurements and metrics over the sculpt
//! SDF field and its Dual Contouring mesh.

pub mod diff;
pub mod mass;
pub mod probe;
pub mod project;
pub mod ray;
pub mod slice;
pub mod surface;
pub mod symmetry;
pub mod thickness;

pub use diff::{
    DeltaSummary, DiffSummary, changed_region, delta_summary, diff_grids, diff_grids_with,
};
pub use mass::{
    Component, MassProps, cell_occupancy, components, mass_props, mass_props_with_mesh,
};
pub use probe::{ProbeResult, probe};
pub use project::{ProjectResult, project, project_indexed, project_on_mesh};
pub use ray::{Hit, RayMode, raycast};
pub use slice::{PlaneFrame, SliceLoop, SliceResult, SliceSpec, SliceView, plane_frame, slice};
pub use surface::{ClosestHit, SurfaceIndex, closest_on_triangle};
pub use symmetry::{SymmetryReport, symmetry_error};
pub use thickness::{
    DEFAULT_REPORT_SAMPLES, ThicknessReport, ThicknessResult, thickness_at, thickness_at_indexed,
    thickness_report, thickness_report_with_mesh,
};

/// Errors returned by measurement functions.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MeasureError {
    #[error("plane normal must be non-zero")]
    ZeroNormal,
    #[error("invalid measurement input: {0}")]
    InvalidInput(String),
}
