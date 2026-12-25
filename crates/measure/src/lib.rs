//! `sculpt-measure` — read-only measurements and metrics over the sculpt
//! SDF field and its Dual Contouring mesh.

pub mod probe;
pub mod project;
pub mod ray;
pub mod surface;

pub use probe::{ProbeResult, probe};
pub use project::{ProjectResult, project, project_indexed, project_on_mesh};
pub use ray::{Hit, RayMode, raycast};
pub use surface::{ClosestHit, SurfaceIndex, closest_on_triangle};
