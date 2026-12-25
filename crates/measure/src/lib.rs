//! `sculpt-measure` — read-only measurements and metrics over the sculpt
//! SDF field and its Dual Contouring mesh.

pub mod mass;
pub mod probe;
pub mod project;
pub mod ray;
pub mod slice;
pub mod surface;

pub use mass::{Component, MassProps, cell_occupancy, components, mass_props};
pub use probe::{ProbeResult, probe};
pub use project::{ProjectResult, project, project_indexed, project_on_mesh};
pub use ray::{Hit, RayMode, raycast};
pub use slice::{PlaneFrame, SliceLoop, SliceResult, SliceSpec, SliceView, plane_frame, slice};
pub use surface::{ClosestHit, SurfaceIndex, closest_on_triangle};

/// Errors returned by measurement functions.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MeasureError {
    #[error("plane normal must be non-zero")]
    ZeroNormal,
    #[error("invalid measurement input: {0}")]
    InvalidInput(String),
}
