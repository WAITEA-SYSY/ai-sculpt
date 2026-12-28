//! Orthographic silhouette rendering from the field, IoU/chamfer metrics,
//! global morph search and contour-driven silhouette refinement.

use glam::Vec3;
use sculpt_measure as m;
use sculpt_sdf::block::{BS, BlockKey, local_index};
use sculpt_sdf::{Grid, SdfError, Selector};

use crate::mask::{Mask, chamfer_mm, downsample_mask, iou_masks};
use crate::store::RefImage;

/// Metrics of the model silhouette against a reference view.
#[derive(Clone, Debug)]
pub struct SilhouetteMetrics {
    pub iou: f32,
    pub chamfer_mm: f32,
    /// Share of foreground pixels in the model and reference masks.
    pub model_frac: f32,
    pub ref_frac: f32,
    /// Model silhouette mask at the reference resolution.
    pub mask: Mask,
}

/// Global morph: anisotropic scale about `pivot`, then translation.
/// Applied to the field as `phi'(p) = phi(pivot + (p - translate - pivot) / scale)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphParams {
    pub pivot: Vec3,
    pub translate: Vec3,
    pub scale: Vec3,
}

impl MorphParams {
    pub fn identity(pivot: Vec3) -> Self {
        Self {
            pivot,
            translate: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.translate == Vec3::ZERO && self.scale == Vec3::ONE
    }
}

/// Default pivot for morphs: the center of the occupied bounds.
pub fn default_pivot(grid: &Grid) -> Vec3 {
    grid.bounds_mm().map(|b| b.center()).unwrap_or(Vec3::ZERO)
}

/// Fills the convex hull of `pts` (coarse pixel coordinates) in `mask`.
fn fill_convex(mask: &mut Mask, pts: &[(f32, f32)]) {
    let mut p: Vec<(f32, f32)> = pts
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    if p.len() < 3 {
        return;
    }
    p.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut hull: Vec<(f32, f32)> = Vec::with_capacity(p.len() * 2);
    for &pt in &p {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    let lower = hull.len() + 1;
    for &pt in p.iter().rev() {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    hull.pop();
    if hull.len() < 3 {
        return;
    }
    let (w, h) = (mask.width as i32, mask.height as i32);
    let ymin = hull
        .iter()
        .map(|q| q.1)
        .fold(f32::INFINITY, f32::min)
        .max(0.0)
        .floor() as i32;
    let ymax = (hull
        .iter()
        .map(|q| q.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .min(h as f32 - 1.0))
    .ceil() as i32;
    let n = hull.len();
    for y in ymin..=ymax {
        let yc = y as f32 + 0.5;
        let mut xs: Vec<f32> = Vec::new();
        for i in 0..n {
            let a = hull[i];
            let b = hull[(i + 1) % n];
            if (a.1 <= yc && b.1 > yc) || (b.1 <= yc && a.1 > yc) {
                let t = (yc - a.1) / (b.1 - a.1);
                xs.push(a.0 + (b.0 - a.0) * t);
            }
        }
        xs.sort_by(f32::total_cmp);
        for pair in xs.chunks(2) {
            if pair.len() == 2 {
                let x0 = pair[0].floor().max(0.0) as i32;
                let x1 = (pair[1].ceil() as i32 - 1).min(w - 1);
                for x in x0..=x1 {
                    if x >= 0 {
                        mask.set(x as usize, y as usize, true);
                    }
                }
            }
        }
    }
}

/// Centres of all inside cells (stored code < 0) of the band blocks. Cached
/// Inside cell centres that can contribute to an orthographic silhouette.
///
/// A cell whose six face neighbours are all inside is fully covered by their
/// projections from any direction: moving a point along the view ray exits the
/// cell through a face shared with an inside neighbour, which projects onto
/// the same pixel. Only the boundary layer of inside cells (those with at
/// least one face neighbour outside) is returned, which is a small fraction
/// of all inside cells and gives the same silhouette.
pub fn inside_points(grid: &Grid) -> Vec<Vec3> {
    use sculpt_sdf::block::{BandBlock, BlockKey};

    let mut pts = Vec::new();
    let h = grid.h;
    for (key, block) in grid.blocks.iter() {
        let origin = key.origin_cell();
        // Face neighbour blocks: band blocks, or solid / empty markers.
        let mut nbs: [Option<&BandBlock>; 6] = [None; 6];
        let mut nb_solid = [false; 6];
        for axis in 0..3 {
            for sgn in [-1i32, 1i32] {
                let k = match axis {
                    0 => BlockKey::new(key.x + sgn, key.y, key.z),
                    1 => BlockKey::new(key.x, key.y + sgn, key.z),
                    _ => BlockKey::new(key.x, key.y, key.z + sgn),
                };
                let slot = axis * 2 + usize::from(sgn > 0);
                match grid.blocks.get(&k) {
                    Some(nb) => nbs[slot] = Some(nb),
                    None => nb_solid[slot] = grid.solid.get(k),
                }
            }
        }
        let inside = |axis: usize, sgn: i32, lx: usize, ly: usize, lz: usize| -> bool {
            let (mut nx, mut ny, mut nz) = (lx as i32, ly as i32, lz as i32);
            let mut crossed = false;
            match axis {
                0 => {
                    nx += sgn;
                    if nx < 0 {
                        nx = BS as i32 - 1;
                        crossed = true;
                    } else if nx >= BS as i32 {
                        nx = 0;
                        crossed = true;
                    }
                }
                1 => {
                    ny += sgn;
                    if ny < 0 {
                        ny = BS as i32 - 1;
                        crossed = true;
                    } else if ny >= BS as i32 {
                        ny = 0;
                        crossed = true;
                    }
                }
                _ => {
                    nz += sgn;
                    if nz < 0 {
                        nz = BS as i32 - 1;
                        crossed = true;
                    } else if nz >= BS as i32 {
                        nz = 0;
                        crossed = true;
                    }
                }
            }
            let li = local_index(nx as usize, ny as usize, nz as usize);
            if crossed {
                let slot = axis * 2 + usize::from(sgn > 0);
                match nbs[slot] {
                    Some(nb) => nb.phi[li] < 0,
                    None => nb_solid[slot],
                }
            } else {
                block.phi[li] < 0
            }
        };
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    if block.phi[local_index(lx, ly, lz)] >= 0 {
                        continue;
                    }
                    let surface = (0..6).any(|slot| {
                        let axis = slot / 2;
                        let sgn = if slot % 2 == 0 { -1 } else { 1 };
                        !inside(axis, sgn, lx, ly, lz)
                    });
                    if !surface {
                        continue;
                    }
                    let c = origin + glam::IVec3::new(lx as i32, ly as i32, lz as i32);
                    // Lattice point c holds phi at world `c * h` (see Grid::sample_cell); the
                    // cell's footprint is a cube of edge h centred on it.
                    pts.push(c.as_vec3() * h);
                }
            }
        }
    }
    pts
}

/// Orthographic silhouette by projection: every inside cell centre (from
/// `points`) lands on a pixel, and every solid block fills the convex hull of
/// its projected corners. `morph` (if given) is applied to points before
/// projection, so the morph search never rebuilds the field.
pub(crate) fn projected_mask(
    grid: &Grid,
    points: &[Vec3],
    r: &RefImage,
    morph: Option<&MorphParams>,
) -> Mask {
    let solids: Vec<BlockKey> = grid.solid.iter_set().collect();
    projected_mask_with(grid, points, &solids, r, morph)
}

/// Projection of `points` plus the convex hulls of the projected corners of
/// `solids` (solid blocks wholly inside the shape).
pub(crate) fn projected_mask_with(
    grid: &Grid,
    points: &[Vec3],
    solids: &[BlockKey],
    r: &RefImage,
    morph: Option<&MorphParams>,
) -> Mask {
    let (cw, ch) = (r.width, r.height);
    let mut mask = Mask::filled(cw, ch, false);
    let uu = r.rect.u_mm.length_squared();
    let vv = r.rect.v_mm.length_squared();
    if uu < 1e-12 || vv < 1e-12 {
        return mask;
    }
    // Compose the morph (forward) with the world->pixel projection into one
    // affine map: px = p·ax + ox, py = p·ay + oy.
    let (ms, mc) = match morph {
        Some(m) => (m.scale, m.translate + m.pivot - m.pivot * m.scale),
        None => (Vec3::ONE, Vec3::ZERO),
    };
    let au = r.rect.u_mm * (cw as f32 / uu);
    let av = r.rect.v_mm * (ch as f32 / vv);
    let ax = Vec3::new(au.x * ms.x, au.y * ms.y, au.z * ms.z);
    let ay = Vec3::new(av.x * ms.x, av.y * ms.y, av.z * ms.z);
    let ox = mc.dot(au) - r.rect.origin.dot(au);
    let oy = mc.dot(av) - r.rect.origin.dot(av);
    // Each inside cell is a cube of edge `grid.h`. Its projected footprint
    // spans `±ex, ±ey` around the projected centre (for an affine map the
    // exact footprint is the convex hull of the eight projected corners, which
    // is contained in this box). Rasterising pixels whose centre falls in the
    // box keeps the silhouette closed even when a cell covers several pixels
    // (coarse grid or a high-resolution reference).
    let hs = 0.5 * grid.h;
    let ex = hs * (ax.x.abs() + ax.y.abs() + ax.z.abs());
    let ey = hs * (ay.x.abs() + ay.y.abs() + ay.z.abs());
    // Pixel j is covered when its centre j + 0.5 lies in [c - e, c + e].
    let (lx, hx) = (ex + 0.5, ex - 0.5);
    let (ly, hy) = (ey + 0.5, ey - 0.5);
    let (sx, sy, sz) = (ax.x, ax.y, ax.z);
    let (tx, ty, tz) = (ay.x, ay.y, ay.z);
    let (wf, hf) = (cw as f32 - 1.0, ch as f32 - 1.0);
    for p in points {
        let cx = p.x * sx + p.y * sy + p.z * sz + ox;
        let cy = p.x * tx + p.y * ty + p.z * tz + oy;
        let x0f = (cx - lx).ceil();
        let x1f = (cx + hx).floor();
        let y0f = (cy - ly).ceil();
        let y1f = (cy + hy).floor();
        if x0f > x1f || y0f > y1f || x1f < 0.0 || y1f < 0.0 || x0f > wf || y0f > hf {
            continue;
        }
        let x0 = x0f.max(0.0) as i32;
        let x1 = (x1f.min(wf)) as i32;
        let y0 = y0f.max(0.0) as i32;
        let y1 = (y1f.min(hf)) as i32;
        if y0 == y1 && x0 == x1 {
            mask.data[y0 as usize * cw + x0 as usize] = true;
        } else {
            for y in y0..=y1 {
                let row = y as usize * cw;
                for x in x0..=x1 {
                    mask.data[row + x as usize] = true;
                }
            }
        }
    }
    let bs = BS as f32 * grid.h;
    let to_px = |p: Vec3| -> (f32, f32) {
        (
            p.x * ax.x + p.y * ax.y + p.z * ax.z + ox,
            p.x * ay.x + p.y * ay.y + p.z * ay.z + oy,
        )
    };
    for &key in solids {
        // Solid block = cells origin..origin+15, each a cube of edge h centred on its lattice
        // point, so the block hull spans [origin*h - h/2, origin*h + 15.5*h].
        let o = key.origin_cell().as_vec3() * grid.h - Vec3::splat(0.5 * grid.h);
        let mut pts = [(0.0f32, 0.0f32); 8];
        for (i, pt) in pts.iter_mut().enumerate() {
            let p = o + Vec3::new(
                ((i & 1) as f32) * bs,
                (((i >> 1) & 1) as f32) * bs,
                (((i >> 2) & 1) as f32) * bs,
            );
            *pt = to_px(p);
        }
        fill_convex(&mut mask, &pts);
    }
    mask
}

/// Model silhouette at the reference resolution divided by `step` (projected
/// at full resolution, then majority-downsampled exactly like the reference).
pub fn model_mask(grid: &Grid, r: &RefImage, step: usize) -> Mask {
    let pts = inside_points(grid);
    downsample_mask(&projected_mask(grid, &pts, r, None), step)
}

/// IoU of the model against `r` at resolution divided by `step` (no morph).
pub fn iou_model_ref(grid: &Grid, r: &RefImage, step: usize) -> f32 {
    let model = model_mask(grid, r, step);
    let target = downsample_mask(&r.mask, step);
    iou_masks(&model, &target)
}

/// IoU of a morphed model (given its precomputed inside points) against `r`.
fn iou_morphed_with(
    grid: &Grid,
    points: &[Vec3],
    r: &RefImage,
    step: usize,
    p: &MorphParams,
) -> f32 {
    let model = downsample_mask(&projected_mask(grid, points, r, Some(p)), step);
    let target = downsample_mask(&r.mask, step);
    iou_masks(&model, &target)
}

/// IoU of the morphed model against `r` at resolution divided by `step`.
pub fn iou_morphed(grid: &Grid, r: &RefImage, step: usize, p: &MorphParams) -> f32 {
    let pts = inside_points(grid);
    iou_morphed_with(grid, &pts, r, step, p)
}

/// Full-resolution silhouette metrics against one reference view.
pub fn silhouette_metrics(grid: &Grid, r: &RefImage) -> SilhouetteMetrics {
    let model = model_mask(grid, r, 1);
    let (px_u, px_v) = r.pixel_mm();
    let n = (r.width * r.height).max(1) as f32;
    SilhouetteMetrics {
        iou: iou_masks(&model, &r.mask),
        chamfer_mm: chamfer_mm(&model, &r.mask, px_u, px_v),
        model_frac: model.count() as f32 / n,
        ref_frac: r.mask.count() as f32 / n,
        mask: model,
    }
}

/// Deterministic pattern search over the 6 global morph parameters
/// (translation xyz, anisotropic scale xyz) maximizing the mean silhouette
/// IoU over `refs`. Returns the best parameters and the number of evaluations.
pub fn fit_morphs(
    base: &Grid,
    refs: &[&RefImage],
    step: usize,
    eval_budget: usize,
) -> (MorphParams, usize) {
    let pivot = default_pivot(base);
    let points = inside_points(base);
    let score = |p: &MorphParams| -> f32 {
        if refs.is_empty() {
            return 0.0;
        }
        let s: f32 = refs
            .iter()
            .map(|r| iou_morphed_with(base, &points, r, step, p))
            .sum();
        s / refs.len() as f32
    };
    let mut best = MorphParams::identity(pivot);
    let mut best_s = score(&best);
    let mut evals = 1usize;
    let mut d_t = 2.0f32;
    let mut d_s = 0.08f32;
    'outer: for _round in 0..3 {
        let mut pass = 0;
        while pass < 4 {
            pass += 1;
            let mut improved = false;
            for i in 0..6 {
                for dir in [1.0f32, -1.0] {
                    if evals >= eval_budget {
                        break 'outer;
                    }
                    let mut cand = best;
                    match i {
                        0..=2 => {
                            let mut t = cand.translate;
                            t[i] += dir * d_t;
                            cand.translate = t.clamp(Vec3::splat(-30.0), Vec3::splat(30.0));
                        }
                        _ => {
                            let mut s = cand.scale;
                            s[i - 3] = (s[i - 3] + dir * d_s).clamp(0.5, 2.0);
                            cand.scale = s;
                        }
                    }
                    if cand == best {
                        continue;
                    }
                    let sc = score(&cand);
                    evals += 1;
                    if sc > best_s + 1e-4 {
                        best = cand;
                        best_s = sc;
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        d_t *= 0.5;
        d_s *= 0.5;
    }
    (best, evals)
}

/// Applies a global morph to a copy of `base` as a single anisotropic warp.
pub fn apply_morph(base: &Grid, p: &MorphParams) -> Result<Grid, SdfError> {
    let mut g = base.clone();
    if !p.is_identity() {
        g.warp_aniso(&Selector::All, p.pivot, p.translate, p.scale, 0.0)?;
    }
    Ok(g)
}

/// Connected blobs of `true` pixels: `(area_px, centroid_x, centroid_y)`.
fn find_blobs(mask: &Mask) -> Vec<(usize, f32, f32)> {
    let (w, h) = (mask.width, mask.height);
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for sy in 0..h {
        for sx in 0..w {
            if !mask.get(sx, sy) || seen[sx + sy * w] {
                continue;
            }
            seen[sx + sy * w] = true;
            stack.push((sx, sy));
            let (mut area, mut sum_x, mut sum_y) = (0usize, 0f64, 0f64);
            while let Some((x, y)) = stack.pop() {
                area += 1;
                sum_x += x as f64;
                sum_y += y as f64;
                let mut push = |nx: usize, ny: usize| {
                    let i = nx + ny * w;
                    if !seen[i] && mask.data[i] {
                        seen[i] = true;
                        stack.push((nx, ny));
                    }
                };
                if x > 0 {
                    push(x - 1, y);
                }
                if x + 1 < w {
                    push(x + 1, y);
                }
                if y > 0 {
                    push(x, y - 1);
                }
                if y + 1 < h {
                    push(x, y + 1);
                }
            }
            out.push((
                area,
                (sum_x / area as f64) as f32,
                (sum_y / area as f64) as f32,
            ));
        }
    }
    out
}

/// Local contour refinement: compares the model silhouette with each
/// reference at reduced resolution and inflates / deflates the surface near
/// the largest missing (reference-only) and excess (model-only) blobs.
/// Recomputes the masks after each iteration. Returns the number of
/// iterations that changed the model.
pub fn fit_silhouette(grid: &mut Grid, refs: &[&RefImage], max_iter: usize) -> usize {
    let step = 2usize;
    let mut done = 0usize;
    for _ in 0..max_iter {
        let mut changed = false;
        // Surface index for `project`, rebuilt once per iteration.
        let mesh = grid.extract_mesh();
        if mesh.triangles.is_empty() {
            break;
        }
        let index = m::SurfaceIndex::new(&mesh, 4.0 * grid.h);
        for r in refs {
            let model = model_mask(grid, r, step);
            let target = downsample_mask(&r.mask, step);
            if iou_masks(&model, &target) >= 0.985 {
                continue;
            }
            let (cw, ch) = (model.width, model.height);
            // Ignore tiny boundary blobs (discretisation noise): the silhouette
            // masks agree to about a pixel along the contour.
            let min_area = (((cw * ch) as f32 * 0.006) as usize).max(6);
            let (px_u, px_v) = r.pixel_mm();
            let mut applied = 0usize;
            for sign in [1.0f32, -1.0f32] {
                // sign > 0: reference-only pixels (need growth); sign < 0: excess.
                let mut diff = Mask::filled(cw, ch, false);
                for y in 0..ch {
                    for x in 0..cw {
                        let m_on = model.get(x, y);
                        let t_on = target.get(x, y);
                        diff.set(
                            x,
                            y,
                            if sign > 0.0 {
                                t_on && !m_on
                            } else {
                                m_on && !t_on
                            },
                        );
                    }
                }
                let mut blobs = find_blobs(&diff);
                blobs.retain(|b| b.0 >= min_area);
                blobs.sort_by_key(|b| std::cmp::Reverse(b.0));
                for (area, cx, cy) in blobs.into_iter().take(2) {
                    if applied >= 3 {
                        break;
                    }
                    let fx = ((cx + 0.5) * step as f32).min(r.width as f32 - 0.01);
                    let fy = ((cy + 0.5) * step as f32).min(r.height as f32 - 0.01);
                    let q = r.pixel_to_world(fx, fy);
                    let Some(pr) = m::project_indexed(grid, &index, q) else {
                        continue;
                    };
                    let area_mm2 = area as f32 * (step as f32 * px_u) * (step as f32 * px_v);
                    let radius_mm = (area_mm2 / std::f32::consts::PI).sqrt();
                    // Tight selector: the blob radius sets the patch, the push
                    // equals the equivalent radius so the contour moves by about
                    // the missing depth.
                    let sel = Selector::Sphere {
                        center: pr.closest,
                        radius: (radius_mm * 0.9).clamp(1.2, 6.0),
                    };
                    let amount = sign * radius_mm.clamp(0.5, 3.0);
                    let falloff = (radius_mm * 0.45).clamp(0.4, 3.0);
                    if let Ok(st) = grid.inflate(&sel, amount, falloff)
                        && st.cells_changed > 0
                    {
                        changed = true;
                        applied += 1;
                    }
                }
            }
        }
        if !changed {
            break;
        }
        done += 1;
    }
    done
}
