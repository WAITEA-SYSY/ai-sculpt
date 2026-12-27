//! Ray casting against the field by conservative sphere tracing.

use glam::Vec3;
use sculpt_sdf::Grid;

/// Which crossings of a ray to report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayMode {
    /// Only the first crossing along the ray.
    First,
    /// Only the last crossing along the ray.
    Last,
    /// Every crossing, ordered by distance.
    All,
}

/// One surface crossing of a ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Distance along the ray in mm.
    pub t_mm: f32,
    /// Hit point in mm.
    pub point: Vec3,
    /// Outward unit normal of the surface at the hit.
    pub normal: Vec3,
    /// Region on the solid side of the crossing.
    pub region: u16,
    /// True when the ray enters the solid (outside → inside).
    pub entering: bool,
}

/// Ray-box intersection: returns the `[t_enter, t_exit]` interval, or `None`
/// when the ray misses the box.
fn slab_interval(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<(f32, f32)> {
    let mut t0 = f32::NEG_INFINITY;
    let mut t1 = f32::INFINITY;
    for a in 0..3 {
        let o = origin[a];
        let d = dir[a];
        if d.abs() < 1e-12 {
            if o < min[a] || o > max[a] {
                return None;
            }
        } else {
            let mut ta = (min[a] - o) / d;
            let mut tb = (max[a] - o) / d;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
        }
    }
    if t0 > t1 { None } else { Some((t0, t1)) }
}

/// Casts a ray from `origin` along `dir` (need not be normalized) and returns
/// the surface crossings up to `max_mm` (non-positive or infinite `max_mm`
/// means up to the occupied bounds).
///
/// The field is conservative everywhere (`|phi| <= true distance`), so sphere
/// tracing with `step = |phi|` never jumps over a surface. Crossings are
/// refined by bisection to a fraction of a cell.
pub fn raycast(grid: &Grid, origin: Vec3, dir: Vec3, max_mm: f32, mode: RayMode) -> Vec<Hit> {
    let Some(dir) = dir.try_normalize() else {
        return Vec::new();
    };
    if !origin.is_finite() || !dir.is_finite() {
        return Vec::new();
    }
    let Some(bounds) = grid.bounds_mm() else {
        return Vec::new();
    };
    let h = grid.h;
    let band = grid.band_mm();
    // Everything outside the occupied bounds is empty: restrict the march to
    // the ray's crossing of the bounds expanded by the band.
    let padded = bounds.expand(band + 2.0 * h);
    let Some((bx0, bx1)) = slab_interval(origin, dir, padded.min, padded.max) else {
        return Vec::new();
    };
    let t_limit = if max_mm > 0.0 && max_mm.is_finite() {
        max_mm
    } else {
        f32::INFINITY
    };
    let t_start = bx0.max(0.0);
    let t_end = bx1.min(t_limit);
    if t_end < t_start {
        return Vec::new();
    }
    let eps = h * 0.05;

    let mut hits: Vec<Hit> = Vec::new();
    let mut t = t_start;
    let mut phi = grid.sample(origin + dir * t);
    let mut inside = phi < 0.0;
    let mut iters = 0usize;
    while t <= t_end && iters < 200_000 {
        iters += 1;
        let step = phi.abs().max(eps * 0.25);
        let t_next = (t + step).min(t_end);
        if t_next <= t {
            break;
        }
        let phi_next = grid.sample(origin + dir * t_next);
        let inside_next = phi_next < 0.0;
        if inside_next != inside {
            // Crossing in (t, t_next]: refine by bisection.
            let (mut a, mut b) = (t, t_next);
            for _ in 0..40 {
                let m = 0.5 * (a + b);
                let pm = grid.sample(origin + dir * m);
                if (pm < 0.0) == inside {
                    a = m;
                } else {
                    b = m;
                }
                if b - a <= eps * 0.05 {
                    break;
                }
            }
            let t_hit = 0.5 * (a + b);
            let point = origin + dir * t_hit;
            let entering = !inside;
            let mut normal = grid
                .normal_at(point)
                .unwrap_or(if entering { -dir } else { dir });
            // Orient by the crossing direction: the outward normal opposes the
            // ray when entering and follows it when exiting.
            let along = normal.dot(dir);
            if (entering && along > 0.0) || (!entering && along < 0.0) {
                normal = -normal;
            }
            // Look half a cell inside the surface, at the deepest lattice
            // corner around that point: the rounded cell itself can be an
            // outside cell (label 0 = body) on diagonal surfaces.
            let region = grid.surface_region(point, normal, 0.5 * h);
            hits.push(Hit {
                t_mm: t_hit,
                point,
                normal,
                region,
                entering,
            });
            if mode == RayMode::First {
                break;
            }
            // Continue just past the surface on the new side.
            t = t_hit + eps * 0.5;
            if t > t_end {
                break;
            }
            phi = grid.sample(origin + dir * t);
            inside = phi < 0.0;
        } else {
            if t_next >= t_end {
                break;
            }
            t = t_next;
            phi = phi_next;
            inside = inside_next;
        }
    }
    match mode {
        RayMode::First => {
            hits.truncate(1);
        }
        RayMode::Last => {
            if hits.len() > 1 {
                let last = *hits.last().unwrap();
                hits.clear();
                hits.push(last);
            }
        }
        RayMode::All => {}
    }
    hits
}
