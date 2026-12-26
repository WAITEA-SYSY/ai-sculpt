//! 2D landmarks → 3D targets and errors against the current model.
//!
//! Two kinds of landmarks are supported:
//!
//! * **plain** (`region == None`): the error is the distance from the
//!   landmark's target to the model surface. With two non-parallel views the
//!   target is the intersection of the viewing lines; with a single view it
//!   is the surface point the line hits, so the error only says whether the
//!   line reaches the model;
//! * **region-tied** (`region == Some(name)`): the model side is the anchor
//!   point of a document region (volume centroid, or the extreme cells along
//!   `dir`). The error is the distance from that anchor to the viewing line
//!   (single view) or to the triangulated target (two non-parallel views), so
//!   it measures where a named feature actually sits.

use glam::{DVec3, IVec3, Vec3};
use sculpt_measure as m;
use sculpt_sdf::block::BS;
use sculpt_sdf::{Grid, GridView};

use crate::store::{Landmark, LandmarkAnchor, RefImage, RefStore};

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

/// All occurrences of the named landmark across the references.
fn occurrences<'a>(refs: &'a RefStore, name: &str) -> Vec<(&'a RefImage, &'a Landmark)> {
    refs.all()
        .iter()
        .filter_map(|r| r.landmarks.iter().find(|l| l.name == name).map(|l| (r, l)))
        .collect()
}

/// Triangulated target from the landmark's viewing lines: the midpoint of the
/// common perpendicular of the most orthogonal pair of non-parallel lines.
fn triangulated(lines: &[(&RefImage, &Landmark)]) -> Option<Vec3> {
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
    best.map(|(_, p)| p)
}

/// Nearest point to `p` on the first viewing line of the landmark.
fn nearest_on_line(lines: &[(&RefImage, &Landmark)], p: Vec3) -> Option<Vec3> {
    let (r, l) = lines.first()?;
    let (q, n) = landmark_line(r, l);
    Some(q + n * (p - q).dot(n))
}

/// World target of a named landmark.
///
/// With landmarks of the same name in two views whose normals are not
/// parallel, the target is the intersection of the two viewing lines. With a
/// single view (or parallel views) the target is the model surface point
/// visible from the `+normal` side along the line; if the line misses the
/// model, the closest surface point to the line's plane point is used.
pub fn landmark_target(refs: &RefStore, grid: &Grid, name: &str) -> Option<Vec3> {
    let lines = occurrences(refs, name);
    if lines.is_empty() {
        return None;
    }
    if let Some(p) = triangulated(&lines) {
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

/// Anchor point of a document region in world mm.
///
/// * `Centroid`: volume centroid of the region's solid. Inside band cells
///   carry their occupancy as weight; solid blocks of the region count as
///   whole blocks. Region `"body"` (id 0) also owns every unlabelled cell.
/// * `Extreme`: occupancy-weighted centre of the region's top layer of
///   inside cells along `dir` (cells within half a cell of the farthest
///   projection); falls back to the farthest solid block centre when the
///   region has no band cells.
///
/// Returns `None` for an unknown or empty region, and for `Extreme` without
/// a finite non-zero `dir`.
pub fn region_anchor(
    grid: &Grid,
    region: &str,
    anchor: LandmarkAnchor,
    dir: Option<Vec3>,
) -> Option<Vec3> {
    let id = grid.region_by_name(region)?.id;
    let h = grid.h;
    let dir = match anchor {
        LandmarkAnchor::Centroid => None,
        LandmarkAnchor::Extreme => Some(dir?.try_normalize()?),
    };

    let gv = GridView::new(grid);
    let mut keys: Vec<sculpt_sdf::BlockKey> = grid.blocks.keys().copied().collect();
    keys.sort_unstable();

    let mut wsum = 0.0f64;
    let mut psum = DVec3::ZERO;
    let mut add = |w: f64, p: Vec3| {
        wsum += w;
        psum += p.as_dvec3() * w;
    };
    // Extreme anchoring: all inside band cells of the region as (dot, weight, pos).
    let mut band_cells: Vec<(f32, f32, Vec3)> = Vec::new();

    for key in keys {
        let chunk = gv.chunk(key);
        let origin = key.origin_cell();
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    if chunk.label_at(c) != id || chunk.sample_cell(c) >= 0.0 {
                        continue;
                    }
                    let w = chunk.cell_occupancy(c);
                    if w <= 0.0 {
                        continue;
                    }
                    let p = (c.as_vec3() + Vec3::splat(0.5)) * h;
                    match dir {
                        None => add(w as f64, p),
                        Some(d) => band_cells.push((p.dot(d), w, p)),
                    }
                }
            }
        }
    }

    // Solid blocks of the region: whole 16³ blocks.
    let block_w = (BS * BS * BS) as f64;
    let mut solid_best: Option<(f32, Vec3)> = None;
    for key in grid.solid.iter_set() {
        let rid = grid.solid_region.get(&key).copied().unwrap_or(0);
        if rid != id {
            continue;
        }
        let p = (key.origin_cell().as_vec3() + Vec3::splat(BS as f32 * 0.5)) * h;
        match dir {
            None => add(block_w, p),
            Some(d) => {
                let dot = p.dot(d);
                if solid_best.is_none_or(|(best, _)| dot > best) {
                    solid_best = Some((dot, p));
                }
            }
        }
    }

    match dir {
        None => {
            if wsum > 0.0 {
                Some((psum / wsum).as_vec3())
            } else {
                None
            }
        }
        Some(_) => {
            if let Some(&(max_dot, _, _)) = band_cells.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
                let (mut sw, mut sp) = (0.0f32, Vec3::ZERO);
                for &(dot, w, p) in &band_cells {
                    if dot >= max_dot - 0.5 * h {
                        sw += w;
                        sp += p * w;
                    }
                }
                Some(sp / sw)
            } else {
                solid_best.map(|(_, p)| p)
            }
        }
    }
}

/// Landmark error: distance from the landmark's 3D target to the model
/// surface (plain landmarks) or from the region anchor to the viewing line /
/// triangulated target (region-tied landmarks).
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarkError {
    pub name: String,
    pub error_mm: f32,
    pub target: Vec3,
    /// Region the landmark is tied to, if any.
    pub region: Option<String>,
    /// Region anchor point (world mm) for region-tied landmarks.
    pub anchor: Option<Vec3>,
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
        let lines = occurrences(refs, name);
        if lines.is_empty() {
            continue;
        }
        // A region-tied landmark is driven by the model-side region anchor:
        // the error is the distance from the anchor to the landmark geometry.
        if let Some(lm) = lines
            .iter()
            .find_map(|(_, l)| l.region.as_ref().map(|r| (*l, r)))
        {
            let (l, region) = lm;
            let Some(anchor) = region_anchor(grid, region, l.anchor, l.dir) else {
                continue;
            };
            let target = triangulated(&lines).or_else(|| nearest_on_line(&lines, anchor));
            let Some(target) = target else {
                continue;
            };
            out.push(LandmarkError {
                name: name.clone(),
                error_mm: (anchor - target).length(),
                target,
                region: Some(region.clone()),
                anchor: Some(anchor),
            });
            continue;
        }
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
            region: None,
            anchor: None,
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

/// Maximum error (0 for an empty list).
pub fn max_error(errors: &[LandmarkError]) -> f32 {
    errors.iter().map(|e| e.error_mm).fold(0.0f32, f32::max)
}
