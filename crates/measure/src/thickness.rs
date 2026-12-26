//! Wall thickness probes and statistical thickness reports.

use glam::Vec3;
use sculpt_sdf::{Grid, Mesh, Selector};

use crate::project::project_indexed;
use crate::ray::{RayMode, raycast};
use crate::surface::SurfaceIndex;

/// Result of a local thickness probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThicknessResult {
    /// Median thickness over the rays that hit the far side, mm.
    pub thickness_mm: f32,
    /// Number of rays that hit the far side.
    pub samples: usize,
    /// Share of requested directions that produced a hit, 0..=1.
    pub confidence: f32,
}

/// Casts an inward ray from `surface_point` along `inward` (unit, pointing
/// into the solid) and returns the distance to the opposite surface.
fn ray_thickness(grid: &Grid, surface_point: Vec3, inward: Vec3, max_mm: f32) -> Option<f32> {
    let start = 0.25 * grid.h;
    let origin = surface_point + inward * start;
    // The start point must be inside the solid; otherwise the wall is thinner
    // than a quarter cell or the direction is wrong.
    if grid.sample(origin) >= 0.0 {
        return None;
    }
    let hits = raycast(grid, origin, inward, max_mm, RayMode::First);
    let hit = hits.first()?;
    // Starting inside, the first crossing must be an exit; an entering hit
    // means we left the solid earlier (degenerate thin feature).
    if hit.entering {
        return None;
    }
    Some(hit.t_mm + start)
}

/// Probes the wall thickness at `point`.
///
/// The point is first projected onto the surface. By default a single ray is
/// cast inward along the inverted surface normal. If `dirs` is given, each
/// direction is normalized and flipped inward when needed, and the median of
/// the successful hits is returned; `confidence` is the share of directions
/// that hit the far side.
pub fn thickness_at(grid: &Grid, point: Vec3, dirs: Option<&[Vec3]>) -> Option<ThicknessResult> {
    let mesh = grid.extract_mesh();
    let index = SurfaceIndex::new(&mesh, 4.0 * grid.h);
    thickness_at_indexed(grid, &index, point, dirs)
}

/// Same as [`thickness_at`], reusing a prebuilt [`SurfaceIndex`].
pub fn thickness_at_indexed(
    grid: &Grid,
    index: &SurfaceIndex,
    point: Vec3,
    dirs: Option<&[Vec3]>,
) -> Option<ThicknessResult> {
    let pr = project_indexed(grid, index, point)?;
    let n = pr.normal;
    let requested: Vec<Vec3> = match dirs {
        Some(list) if !list.is_empty() => list
            .iter()
            .filter_map(|d| d.try_normalize())
            .map(|d| if d.dot(n) > 0.0 { -d } else { d })
            .collect(),
        _ => vec![-n],
    };
    if requested.is_empty() {
        return None;
    }
    let mut vals: Vec<f32> = Vec::new();
    for d in &requested {
        if let Some(t) = ray_thickness(grid, pr.closest, *d, 0.0) {
            vals.push(t);
        }
    }
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f32::total_cmp);
    let thickness = vals[vals.len() / 2];
    Some(ThicknessResult {
        thickness_mm: thickness,
        samples: vals.len(),
        confidence: vals.len() as f32 / requested.len() as f32,
    })
}

/// Statistical wall thickness over surface samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThicknessReport {
    pub min_mm: f32,
    pub p05_mm: f32,
    pub median_mm: f32,
    pub max_mm: f32,
    /// Samples thinner than the `min_mm` threshold passed to the report.
    pub below_min_cells: u64,
    /// Number of surface samples that produced a thickness value.
    pub samples: usize,
}

/// Default cap on the number of surface samples in a report.
pub const DEFAULT_REPORT_SAMPLES: usize = 5000;

/// Casts inward rays from surface samples (mesh vertices, optionally filtered
/// by a selector). At most `max_samples` vertices are probed, evenly strided
/// in deterministic mesh order.
pub fn thickness_report(
    grid: &Grid,
    selector: Option<&Selector>,
    min_mm: f32,
    max_samples: Option<usize>,
) -> ThicknessReport {
    let mesh = grid.extract_mesh();
    let index = SurfaceIndex::new(&mesh, 4.0 * grid.h);
    thickness_report_with_mesh(grid, &mesh, &index, selector, min_mm, max_samples)
}

/// Same as [`thickness_report`], reusing a precomputed mesh and its
/// [`SurfaceIndex`].
pub fn thickness_report_with_mesh(
    grid: &Grid,
    mesh: &Mesh,
    index: &SurfaceIndex,
    selector: Option<&Selector>,
    min_mm: f32,
    max_samples: Option<usize>,
) -> ThicknessReport {
    let limit = max_samples
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_REPORT_SAMPLES);
    let mesh_points: Vec<Vec3> = mesh
        .positions
        .iter()
        .copied()
        .filter(|&p| match selector {
            Some(sel) => {
                let c = (p / grid.h).floor().as_ivec3();
                grid.selector_contains(sel, c)
            }
            None => true,
        })
        .collect();
    let n = mesh_points.len();
    let stride = n.div_ceil(limit).max(1);
    let mut vals: Vec<f32> = Vec::new();
    for i in (0..n).step_by(stride) {
        let p = mesh_points[i];
        if let Some(pr) = project_indexed(grid, index, p)
            && let Some(t) = ray_thickness(grid, pr.closest, -pr.normal, 0.0)
        {
            vals.push(t);
        }
    }
    let zero = ThicknessReport {
        min_mm: 0.0,
        p05_mm: 0.0,
        median_mm: 0.0,
        max_mm: 0.0,
        below_min_cells: 0,
        samples: 0,
    };
    if vals.is_empty() {
        return zero;
    }
    vals.sort_by(f32::total_cmp);
    let count = vals.len();
    let pick = |q: f32| vals[((count - 1) as f32 * q) as usize];
    ThicknessReport {
        min_mm: vals[0],
        p05_mm: pick(0.05),
        median_mm: pick(0.5),
        max_mm: vals[count - 1],
        below_min_cells: vals.iter().filter(|&&v| v < min_mm).count() as u64,
        samples: count,
    }
}
