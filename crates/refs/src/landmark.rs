//! 2D landmarks → 3D targets and errors against the current model.

use glam::Vec3;
use sculpt_measure as m;
use sculpt_sdf::Grid;

use crate::store::{Landmark, RefImage, RefStore};

/// The 2D landmark's viewing line in world space: a point on the reference
/// plane and the plane normal.
pub fn landmark_line(r: &RefImage, l: &Landmark) -> (Vec3, Vec3) {
    (r.pixel_to_world(l.pixel[0], l.pixel[1]), r.normal())
}

/// Closest point between two lines (midpoint of the common perpendicular),
/// `None` for (nearly) parallel lines.
fn closest_between_lines(p1: Vec3, d1: Vec3, p2: Vec3, d2: Vec3) -> Option<Vec3> {
    let a = d1.dot(d1);
    let b = d1.dot(d2);
    let c = d2.dot(d2);
    let w = p1 - p2;
    let d = d1.dot(w);
    let e = d2.dot(w);
    let denom = a * c - b * b;
    if denom.abs() < 1e-4 * a * c {
        return None;
    }
    let t = (b * e - c * d) / denom;
    let s = (a * e - b * d) / denom;
    let x1 = p1 + d1 * t;
    let x2 = p2 + d2 * s;
    Some((x1 + x2) * 0.5)
}

/// World target of a named landmark.
///
/// With landmarks of the same name in two views whose normals are not
/// parallel, the target is the intersection of the two viewing lines. With a
/// single view (or parallel views) the target is the model surface point
/// visible from the `+normal` side along the line; if the line misses the
/// model, the closest surface point to the line's plane point is used.
pub fn landmark_target(refs: &RefStore, grid: &Grid, name: &str) -> Option<Vec3> {
    let lines: Vec<(&RefImage, &Landmark)> = refs
        .all()
        .iter()
        .filter_map(|r| r.landmarks.iter().find(|l| l.name == name).map(|l| (r, l)))
        .collect();
    if lines.is_empty() {
        return None;
    }
    let mut best: Option<(f32, Vec3)> = None;
    for i in 0..lines.len() {
        for j in (i + 1)..lines.len() {
            let (q1, n1) = landmark_line(lines[i].0, lines[i].1);
            let (q2, n2) = landmark_line(lines[j].0, lines[j].1);
            if let Some(p) = closest_between_lines(q1, n1, q2, n2) {
                let score = n1.cross(n2).length();
                if best.is_none_or(|(s, _)| score > s) {
                    best = Some((score, p));
                }
            }
        }
    }
    if let Some((_, p)) = best {
        return Some(p);
    }
    let (r, l) = lines[0];
    let (q, n) = landmark_line(r, l);
    let bounds = grid.bounds_mm()?;
    let dist = (q - bounds.center()).length()
        + (bounds.max - bounds.min).length()
        + 2.0 * grid.band_mm()
        + 4.0 * grid.h;
    let hits = m::raycast(grid, q + n * dist, -n, 0.0, m::RayMode::First);
    if let Some(h) = hits.first() {
        Some(h.point)
    } else {
        m::project(grid, q).map(|p| p.closest)
    }
}

/// Landmark error: distance from the landmark's 3D target to the model surface.
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarkError {
    pub name: String,
    pub error_mm: f32,
    pub target: Vec3,
}

/// Errors for the requested names (default: every landmark name in the store).
/// Landmarks whose target cannot be computed are skipped.
pub fn landmark_errors(
    refs: &RefStore,
    grid: &Grid,
    names: Option<&[String]>,
) -> Vec<LandmarkError> {
    let mesh = grid.extract_mesh();
    if mesh.triangles.is_empty() {
        return Vec::new();
    }
    let index = m::SurfaceIndex::new(&mesh, 4.0 * grid.h);
    landmark_errors_indexed(refs, grid, &index, names)
}

/// Same as [`landmark_errors`], reusing a prebuilt [`sculpt_measure::SurfaceIndex`].
pub fn landmark_errors_indexed(
    refs: &RefStore,
    grid: &Grid,
    index: &m::SurfaceIndex,
    names: Option<&[String]>,
) -> Vec<LandmarkError> {
    let mut selected: Vec<String> = match names {
        Some(ns) => ns.to_vec(),
        None => {
            let mut all = Vec::new();
            for r in refs.all() {
                for l in &r.landmarks {
                    if !all.contains(&l.name) {
                        all.push(l.name.clone());
                    }
                }
            }
            all
        }
    };
    selected.truncate(50);
    let mut out = Vec::new();
    for name in &selected {
        let Some(target) = landmark_target(refs, grid, name) else {
            continue;
        };
        let Some(pr) = m::project_indexed(grid, index, target) else {
            continue;
        };
        out.push(LandmarkError {
            name: name.clone(),
            error_mm: pr.distance_mm,
            target,
        });
    }
    out
}

/// p95 of a list of errors (0 for an empty list).
pub fn p95(errors: &[LandmarkError]) -> f32 {
    if errors.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f32> = errors.iter().map(|e| e.error_mm).collect();
    v.sort_by(f32::total_cmp);
    // Nearest-rank percentile: p95 of two samples is the larger one.
    let idx = ((0.95 * v.len() as f32).ceil() as usize).saturating_sub(1);
    v[idx.min(v.len() - 1)]
}
