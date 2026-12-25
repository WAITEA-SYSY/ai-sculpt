//! Projection of an arbitrary point onto the zero level set.

use glam::Vec3;
use sculpt_sdf::{Grid, Mesh};

use crate::surface::SurfaceIndex;

/// Result of projecting a point onto the surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectResult {
    /// Closest point on the surface, mm.
    pub closest: Vec3,
    /// Distance from the query point to `closest`, mm.
    pub distance_mm: f32,
    /// Outward unit normal at `closest`.
    pub normal: Vec3,
    /// Region on the solid side of the surface at `closest`.
    pub region: u16,
}

/// Projects `point` onto the current surface. The mesh is extracted on every
/// call; batch callers should use [`project_indexed`] with a shared index.
/// Returns `None` for an empty grid.
pub fn project(grid: &Grid, point: Vec3) -> Option<ProjectResult> {
    let mesh = grid.extract_mesh();
    project_on_mesh(grid, &mesh, point)
}

/// Same as [`project`], reusing an already extracted mesh.
pub fn project_on_mesh(grid: &Grid, mesh: &Mesh, point: Vec3) -> Option<ProjectResult> {
    let index = SurfaceIndex::new(mesh, 4.0 * grid.h);
    project_indexed(grid, &index, point)
}

/// Same as [`project`], reusing a prebuilt [`SurfaceIndex`] of the mesh.
pub fn project_indexed(grid: &Grid, index: &SurfaceIndex, point: Vec3) -> Option<ProjectResult> {
    let hit = index.closest_hit(point)?;
    let closest = hit.point;
    // The field gradient is smooth and accurate in open areas; fall back to
    // the geometric triangle normal on creases and medial axes.
    let g = grid.gradient(closest);
    let normal = if g.length() > 0.2 {
        g.normalize()
    } else {
        index
            .triangle_normal(hit.triangle)
            .unwrap_or_else(|| -(point - closest).normalize_or_zero())
    };
    let solid_cell = ((closest - normal * (0.5 * grid.h)) / grid.h)
        .floor()
        .as_ivec3();
    Some(ProjectResult {
        closest,
        distance_mm: hit.distance,
        normal,
        region: grid.label_at(solid_cell),
    })
}
