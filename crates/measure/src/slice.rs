//! Planar slices: marching squares over the sampled field, area/perimeter,
//! loop topology, PNG and SVG output.

use glam::Vec3;
use sculpt_sdf::Grid;

use crate::MeasureError;

/// Orthonormal frame of the slicing plane: `origin`, in-plane axes `u`, `v`
/// (right-handed: `u × v = n`).
#[derive(Clone, Copy, Debug)]
pub struct PlaneFrame {
    pub origin: Vec3,
    pub normal: Vec3,
    pub u: Vec3,
    pub v: Vec3,
}

/// Builds a deterministic orthonormal frame for the plane `(origin, normal)`.
pub fn plane_frame(origin: Vec3, normal: Vec3) -> Result<PlaneFrame, MeasureError> {
    let n = normal.try_normalize().ok_or(MeasureError::ZeroNormal)?;
    if !n.is_finite() || !origin.is_finite() {
        return Err(MeasureError::InvalidInput("non-finite plane".into()));
    }
    // Deterministic helper axis that is not parallel to the normal.
    let helper = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = (helper - n * helper.dot(n))
        .try_normalize()
        .ok_or(MeasureError::ZeroNormal)?;
    let v = n.cross(u);
    Ok(PlaneFrame {
        origin,
        normal: n,
        u,
        v,
    })
}

/// Parameters of one slice.
#[derive(Clone, Copy, Debug)]
pub struct SliceSpec {
    pub origin: Vec3,
    pub normal: Vec3,
    /// Side length in mm of the square view; `None` = cover the model.
    pub extent_mm: Option<f32>,
    /// Raster resolution for the PNG in pixels per mm.
    pub px_per_mm: f32,
    pub want_png: bool,
    pub want_svg: bool,
}

impl SliceSpec {
    pub fn new(origin: Vec3, normal: Vec3) -> Self {
        Self {
            origin,
            normal,
            extent_mm: None,
            px_per_mm: 4.0,
            want_png: false,
            want_svg: false,
        }
    }
}

/// The view window of a slice in plane coordinates (mm along `u` and `v`
/// relative to `PlaneFrame::origin`).
#[derive(Clone, Copy, Debug)]
pub struct SliceView {
    pub frame: PlaneFrame,
    pub center_u: f32,
    pub center_v: f32,
    pub side_mm: f32,
}

/// One closed contour loop of the slice.
#[derive(Clone, Debug)]
pub struct SliceLoop {
    /// Net area of an outer loop (own area minus the holes directly inside it).
    /// Hole loops are not listed separately.
    pub area_mm2: f32,
    /// Own boundary length in mm.
    pub perimeter_mm: f32,
    /// Number of holes directly inside this loop.
    pub holes: usize,
    /// Depth in the loop nesting tree (0 for outer loops).
    pub depth: usize,
    /// Contour polygon in 3D, mm.
    pub points: Vec<Vec3>,
}

/// Result of slicing.
pub struct SliceResult {
    /// Net solid area inside the view, mm².
    pub area_mm2: f32,
    /// Total boundary length of the solid inside the view, mm.
    pub perimeter_mm: f32,
    /// Outer loops with their net areas and hole counts.
    pub loops: Vec<SliceLoop>,
    /// Number of hole loops.
    pub hole_count: usize,
    /// 3D bounding box of all contour points (`None` when the slice is empty).
    pub bounds_mm: Option<sculpt_sdf::Aabb>,
    pub view: SliceView,
    /// PNG file bytes, when requested.
    pub png: Option<Vec<u8>>,
    /// SVG document text, when requested.
    pub svg: Option<String>,
    /// Raster size `(width, height)` in pixels, when a PNG was rendered.
    pub image_px: Option<(u32, u32)>,
}

impl std::fmt::Debug for SliceResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SliceResult")
            .field("area_mm2", &self.area_mm2)
            .field("perimeter_mm", &self.perimeter_mm)
            .field("loops", &self.loops.len())
            .field("hole_count", &self.hole_count)
            .field("bounds_mm", &self.bounds_mm)
            .field("png_bytes", &self.png.as_ref().map(|p| p.len()))
            .field("svg_bytes", &self.svg.as_ref().map(|s| s.len()))
            .field("image_px", &self.image_px)
            .finish()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct EdgeKey {
    /// 0 = horizontal edge from (i, j) to (i+1, j); 1 = vertical edge (i, j)-(i, j+1).
    kind: u8,
    i: i32,
    j: i32,
}

#[derive(Clone, Copy, Debug)]
struct Seg {
    a: EdgeKey,
    b: EdgeKey,
    pa: [f32; 2],
    pb: [f32; 2],
}

fn project_bounds_to_plane(grid: &Grid, frame: &PlaneFrame) -> Option<[f32; 4]> {
    let keys = grid.occupied_keys();
    if keys.is_empty() {
        return None;
    }
    let bs = sculpt_sdf::BS as f32 * grid.h;
    let mut umin = f32::INFINITY;
    let mut umax = f32::NEG_INFINITY;
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for k in keys {
        let o = k.origin_cell().as_vec3() * grid.h;
        for cx in [o.x, o.x + bs] {
            for cy in [o.y, o.y + bs] {
                for cz in [o.z, o.z + bs] {
                    let q = Vec3::new(cx, cy, cz) - frame.origin;
                    let u = q.dot(frame.u);
                    let v = q.dot(frame.v);
                    umin = umin.min(u);
                    umax = umax.max(u);
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                }
            }
        }
    }
    Some([umin, umax, vmin, vmax])
}

fn sample_plane(grid: &Grid, frame: &PlaneFrame, u: f32, v: f32) -> f32 {
    grid.sample(frame.origin + frame.u * u + frame.v * v)
}

fn polygon_area(pts: &[[f32; 2]]) -> f32 {
    let mut a = 0.0f64;
    let n = pts.len();
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        a += p[0] as f64 * q[1] as f64 - q[0] as f64 * p[1] as f64;
    }
    (a * 0.5) as f32
}

fn polygon_perimeter(pts: &[[f32; 2]]) -> f32 {
    let mut p = 0.0f64;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let dx = (b[0] - a[0]) as f64;
        let dy = (b[1] - a[1]) as f64;
        p += (dx * dx + dy * dy).sqrt();
    }
    p as f32
}

fn point_in_polygon(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        if ((a[1] > p[1]) != (b[1] > p[1]))
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Slices the grid with the plane. Geometry is always computed; PNG and/or SVG
/// are rendered when requested in `spec`.
pub fn slice(grid: &Grid, spec: &SliceSpec) -> Result<SliceResult, MeasureError> {
    let frame = plane_frame(spec.origin, spec.normal)?;
    let h = grid.h;

    // View window: explicit square extent or auto around the projected bounds.
    let pb = project_bounds_to_plane(grid, &frame);
    let (center_u, center_v, auto_side) = match pb {
        Some([umin, umax, vmin, vmax]) => (
            0.5 * (umin + umax),
            0.5 * (vmin + vmax),
            (umax - umin).max(vmax - vmin),
        ),
        None => (0.0, 0.0, 0.0),
    };
    let side_mm = match spec.extent_mm {
        Some(e) if e.is_finite() && e > 0.0 => e,
        _ => {
            if auto_side <= 0.0 {
                10.0
            } else {
                // Round the auto side up to an even millimetre, with a margin.
                let want = auto_side + 2.0;
                (want / 2.0).ceil() * 2.0
            }
        }
    };
    let view = SliceView {
        frame,
        center_u,
        center_v,
        side_mm,
    };

    let s = h;
    let half = side_mm * 0.5;
    // Lattice covering the view; align to the plane origin so that repeated
    // slices of the same plane reuse the same structure.
    let ni = (2.0 * half / s).ceil() as i32;
    let nj = ni;
    let u0 = center_u - half;
    let v0 = center_v - half;
    let (nx, ny) = (ni as usize + 1, nj as usize + 1);
    let mut phi = vec![0.0f32; nx * ny];
    for j in 0..ny {
        let v = v0 + j as f32 * s;
        for i in 0..nx {
            let u = u0 + i as f32 * s;
            phi[i + nx * j] = sample_plane(grid, &frame, u, v);
        }
    }
    let at = |i: usize, j: usize| phi[i + nx * j];
    let pos = |u: f32, v: f32| -> [f32; 2] { [u0 + u * s, v0 + v * s] };

    // Marching squares.
    let mut segs: Vec<Seg> = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let a = at(i, j);
            let b = at(i + 1, j);
            let c = at(i, j + 1);
            let d = at(i + 1, j + 1);
            let (in_a, in_b, in_c, in_d) = (a < 0.0, b < 0.0, c < 0.0, d < 0.0);
            if in_a == in_b && in_b == in_c && in_c == in_d {
                continue;
            }
            let (ui, vj) = (i as i32, j as i32);
            let hb = EdgeKey {
                kind: 0,
                i: ui,
                j: vj,
            };
            let vt = EdgeKey {
                kind: 1,
                i: ui + 1,
                j: vj,
            };
            let ht = EdgeKey {
                kind: 0,
                i: ui,
                j: vj + 1,
            };
            let vl = EdgeKey {
                kind: 1,
                i: ui,
                j: vj,
            };
            let p_bottom = pos(i as f32 + a / (a - b), j as f32);
            let p_top = pos(i as f32 + c / (c - d), j as f32 + 1.0);
            let p_left = pos(i as f32, j as f32 + a / (a - c));
            let p_right = pos(i as f32 + 1.0, j as f32 + b / (b - d));

            let mut push = |ka: EdgeKey, pa: [f32; 2], kb: EdgeKey, pb: [f32; 2]| {
                segs.push(Seg {
                    a: ka,
                    b: kb,
                    pa,
                    pb,
                });
            };

            let count = (!in_a != !in_b) as u8
                + (!in_b != !in_d) as u8
                + (!in_c != !in_d) as u8
                + (!in_a != !in_c) as u8;
            match count {
                2 => {
                    let mut crossed: Vec<(EdgeKey, [f32; 2])> = Vec::with_capacity(2);
                    if in_a != in_b {
                        crossed.push((hb, p_bottom));
                    }
                    if in_b != in_d {
                        crossed.push((vt, p_right));
                    }
                    if in_c != in_d {
                        crossed.push((ht, p_top));
                    }
                    if in_a != in_c {
                        crossed.push((vl, p_left));
                    }
                    push(crossed[0].0, crossed[0].1, crossed[1].0, crossed[1].1);
                }
                4 => {
                    // Saddle: the bilinear centre decides which corners merge.
                    let centre = 0.25 * (a + b + c + d);
                    if (a < 0.0) == (centre < 0.0) {
                        // a and d connect: isolate b (bottom-right) and c (top-left).
                        push(hb, p_bottom, vt, p_right);
                        push(ht, p_top, vl, p_left);
                    } else {
                        // b and c connect: isolate a (bottom-left) and d (top-right).
                        push(hb, p_bottom, vl, p_left);
                        push(vt, p_right, ht, p_top);
                    }
                }
                _ => {}
            }
        }
    }

    // Chain segments into loops using the shared edge keys.
    let mut adj: std::collections::HashMap<EdgeKey, Vec<usize>> = std::collections::HashMap::new();
    for (si, sg) in segs.iter().enumerate() {
        adj.entry(sg.a).or_default().push(si);
        adj.entry(sg.b).or_default().push(si);
    }
    let mut used = vec![false; segs.len()];
    let mut raw_loops: Vec<Vec<[f32; 2]>> = Vec::new();
    for s0 in 0..segs.len() {
        if used[s0] {
            continue;
        }
        let start_key = segs[s0].a;
        let mut k = start_key;
        let mut cur = s0;
        let mut pts: Vec<[f32; 2]> = Vec::new();
        loop {
            used[cur] = true;
            let sg = segs[cur];
            let (next_key, pt) = if sg.a == k {
                (sg.b, sg.pa)
            } else {
                (sg.a, sg.pb)
            };
            pts.push(pt);
            k = next_key;
            if k == start_key {
                break;
            }
            let next = adj
                .get(&k)
                .and_then(|v| v.iter().copied().find(|&si| !used[si]));
            match next {
                Some(nsi) => cur = nsi,
                None => break, // open chain at the view border: close with a chord
            }
            if pts.len() > 4_000_000 {
                break;
            }
        }
        if pts.len() >= 3 {
            raw_loops.push(pts);
        }
    }

    // Nesting: depth = number of other loops containing the loop's first point.
    let nl = raw_loops.len();
    let areas: Vec<f32> = raw_loops.iter().map(|l| polygon_area(l).abs()).collect();
    let mut depth = vec![0usize; nl];
    let mut parent: Vec<Option<usize>> = vec![None; nl];
    for a in 0..nl {
        let p = raw_loops[a][0];
        let mut best: Option<(usize, f32)> = None;
        for b in 0..nl {
            if a == b {
                continue;
            }
            if point_in_polygon(p, &raw_loops[b]) {
                depth[a] += 1;
                // Immediate parent = the containing loop with the smallest area.
                if best.is_none() || areas[b] < best.unwrap().1 {
                    best = Some((b, areas[b]));
                }
            }
        }
        parent[a] = best.map(|(b, _)| b);
    }
    let mut hole_counts = vec![0usize; nl];
    for a in 0..nl {
        if depth[a] % 2 == 1
            && let Some(p) = parent[a]
        {
            hole_counts[p] += 1;
        }
    }

    let mut loops: Vec<SliceLoop> = Vec::new();
    let mut total_area = 0.0f64;
    let mut total_perimeter = 0.0f64;
    let mut hole_count = 0usize;
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for a in 0..nl {
        let per = polygon_perimeter(&raw_loops[a]);
        total_perimeter += per as f64;
        for p in &raw_loops[a] {
            let q = frame.origin + frame.u * p[0] + frame.v * p[1];
            bmin = bmin.min(q);
            bmax = bmax.max(q);
        }
        if depth[a] % 2 == 1 {
            hole_count += 1;
            continue;
        }
        // Net area: own area minus the holes directly inside this loop.
        let mut net = areas[a] as f64;
        if hole_counts[a] > 0 {
            for b in 0..nl {
                if parent[b] == Some(a) && depth[b] % 2 == 1 {
                    net -= areas[b] as f64;
                }
            }
        }
        total_area += net;
        let points: Vec<Vec3> = raw_loops[a]
            .iter()
            .map(|p| frame.origin + frame.u * p[0] + frame.v * p[1])
            .collect();
        loops.push(SliceLoop {
            area_mm2: net as f32,
            perimeter_mm: per,
            holes: hole_counts[a],
            depth: depth[a],
            points,
        });
    }
    let bounds_mm = if loops.is_empty() && hole_count == 0 {
        None
    } else {
        Some(sculpt_sdf::Aabb::new(bmin, bmax))
    };

    let mut result = SliceResult {
        area_mm2: total_area as f32,
        perimeter_mm: total_perimeter as f32,
        loops,
        hole_count,
        bounds_mm,
        view,
        png: None,
        svg: None,
        image_px: None,
    };

    if spec.want_svg {
        result.svg = Some(render_svg(&result.view, &raw_loops, &depth));
    }
    if spec.want_png {
        let (bytes, w, h_px) = render_png(grid, &result.view, spec.px_per_mm);
        result.png = Some(bytes);
        result.image_px = Some((w, h_px));
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Artwork
// ---------------------------------------------------------------------------

const CLAY: [u8; 3] = [206, 196, 180];
const BG: [u8; 3] = [26, 28, 32];
const EDGE: [u8; 3] = [250, 245, 235];
const AXIS: [u8; 3] = [86, 120, 164];
const STRIP: [u8; 3] = [44, 47, 53];
const RULER: [u8; 3] = [232, 232, 232];

/// Renders the slice to RGB PNG bytes. The image is **not** resampled from the
/// geometry: every pixel samples the field directly, so the raster matches
/// `probe` at the same point.
fn render_png(grid: &Grid, view: &SliceView, px_per_mm: f32) -> (Vec<u8>, u32, u32) {
    let ppm = if px_per_mm.is_finite() && px_per_mm > 0.0 {
        px_per_mm
    } else {
        4.0
    };
    let w = ((view.side_mm * ppm).round() as i64).clamp(16, 2048) as u32;
    let h = w;
    let frame = &view.frame;
    let half = view.side_mm * 0.5;
    let step_u = view.side_mm / w as f32;
    let step_v = view.side_mm / h as f32;

    let mut inside = vec![false; (w * h) as usize];
    for r in 0..h {
        let v = view.center_v + half - (r as f32 + 0.5) * step_v;
        for c in 0..w {
            let u = view.center_u - half + (c as f32 + 0.5) * step_u;
            let i = (c + w * r) as usize;
            inside[i] = sample_plane(grid, frame, u, v) < 0.0;
        }
    }

    let mut img = vec![0u8; (w * h * 3) as usize];
    for r in 0..h {
        let v = view.center_v + half - (r as f32 + 0.5) * step_v;
        for c in 0..w {
            let u = view.center_u - half + (c as f32 + 0.5) * step_u;
            let i = (c + w * r) as usize;
            let mut col = if inside[i] { CLAY } else { BG };
            if inside[i] {
                let edge = (c > 0 && !inside[i - 1])
                    || (c + 1 < w && !inside[i + 1])
                    || (r > 0 && !inside[i - w as usize])
                    || (r + 1 < h && !inside[i + w as usize]);
                if edge {
                    col = EDGE;
                }
            }
            // Origin axes: u = 0 and v = 0.
            let on_u_axis = u.abs() <= step_u * 0.5;
            let on_v_axis = v.abs() <= step_v * 0.5;
            if on_u_axis || on_v_axis {
                col = if inside[i] { [124, 146, 176] } else { AXIS };
            }
            img[i * 3..i * 3 + 3].copy_from_slice(&col);
        }
    }

    // Bottom ruler strip.
    let strip_h = (h / 16).clamp(14, 26);
    let y0 = h - strip_h;
    for r in y0..h {
        for c in 0..w {
            let i = ((c + w * r) * 3) as usize;
            img[i..i + 3].copy_from_slice(&STRIP);
        }
    }
    let mid = y0 + strip_h / 2;
    let bar_candidates = [100.0f32, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0];
    let max_bar_px = (w as f32 - 32.0).max(4.0);
    let bar_mm = bar_candidates
        .iter()
        .copied()
        .find(|&b| b * step_u <= max_bar_px)
        .unwrap_or(1.0);
    let bar_px = (bar_mm / step_u).round() as i32;
    let x_start = 14i32;
    let set_px = |img: &mut Vec<u8>, x: i32, y: i32, col: [u8; 3]| {
        if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
            let i = ((x as u32 + w * y as u32) * 3) as usize;
            img[i..i + 3].copy_from_slice(&col);
        }
    };
    for x in x_start..=(x_start + bar_px) {
        set_px(&mut img, x, mid as i32, RULER);
    }
    let tick_mm = if bar_mm <= 10.0 { 1.0 } else { bar_mm / 10.0 };
    let ticks = (bar_mm / tick_mm).round() as i32;
    for t in 0..=ticks {
        let x = x_start + (t as f32 / ticks as f32 * bar_px as f32).round() as i32;
        let half_len = if t == 0 || t == ticks {
            strip_h as i32 / 3
        } else {
            strip_h as i32 / 5
        };
        for dy in -half_len..=half_len {
            set_px(&mut img, x, mid as i32 + dy, RULER);
        }
    }

    // Encode as PNG.
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(&img).expect("png data");
    }
    (out, w, h)
}

fn render_svg(view: &SliceView, raw_loops: &[Vec<[f32; 2]>], _depth: &[usize]) -> String {
    let side = view.side_mm;
    let half = side * 0.5;
    let to_xy = |p: [f32; 2]| -> (f32, f32) {
        let x = p[0] - (view.center_u - half);
        let y = (view.center_v + half) - p[1];
        (x, y)
    };
    let mut s = String::new();
    s.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {side:.2} {side:.2}\" width=\"{side:.2}mm\" height=\"{side:.2}mm\">\n"
    ));
    s.push_str(&format!(
        "<rect x=\"0\" y=\"0\" width=\"{side:.2}\" height=\"{side:.2}\" fill=\"#1a1c20\"/>\n"
    ));
    // Solid region: all loops in one path with even-odd fill so holes are cut.
    if !raw_loops.is_empty() {
        let mut d = String::new();
        for lp in raw_loops {
            for (k, p) in lp.iter().enumerate() {
                let (x, y) = to_xy(*p);
                if k == 0 {
                    d.push_str(&format!("M{x:.2} {y:.2}"));
                } else {
                    d.push_str(&format!(" L{x:.2} {y:.2}"));
                }
            }
            d.push_str(" Z ");
        }
        s.push_str(&format!(
            "<path d=\"{d}\" fill=\"#cec4b4\" fill-rule=\"evenodd\" stroke=\"#faf5eb\" stroke-width=\"0.18\" stroke-linejoin=\"round\"/>\n"
        ));
    }
    // Origin axes.
    let (ox, oy) = to_xy([0.0, 0.0]);
    if oy >= 0.0 && oy <= side {
        s.push_str(&format!(
            "<line x1=\"0\" y1=\"{oy:.2}\" x2=\"{side:.2}\" y2=\"{oy:.2}\" stroke=\"#5678a4\" stroke-width=\"0.15\"/>\n"
        ));
    }
    if ox >= 0.0 && ox <= side {
        s.push_str(&format!(
            "<line x1=\"{ox:.2}\" y1=\"0\" x2=\"{ox:.2}\" y2=\"{side:.2}\" stroke=\"#5678a4\" stroke-width=\"0.15\"/>\n"
        ));
    }
    // Ruler strip along the bottom: 10 mm (or 5 if the view is small).
    let strip_h = (side / 16.0).clamp(0.8, 1.6);
    let y0 = side - strip_h;
    let mid = y0 + strip_h * 0.5;
    let bar_mm = [100.0f32, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0]
        .iter()
        .copied()
        .find(|&b| b <= side * 0.6)
        .unwrap_or(1.0);
    s.push_str(&format!(
        "<rect x=\"0\" y=\"{y0:.2}\" width=\"{side:.2}\" height=\"{strip_h:.2}\" fill=\"#2c2f35\"/>\n"
    ));
    let x0 = 1.6f32;
    s.push_str(&format!(
        "<line x1=\"{x0:.2}\" y1=\"{mid:.2}\" x2=\"{:.2}\" y2=\"{mid:.2}\" stroke=\"#e8e8e8\" stroke-width=\"0.18\"/>\n",
        x0 + bar_mm
    ));
    let ticks = 10;
    for t in 0..=ticks {
        let x = x0 + bar_mm * t as f32 / ticks as f32;
        let hl = if t == 0 || t == ticks {
            strip_h * 0.33
        } else {
            strip_h * 0.2
        };
        s.push_str(&format!(
            "<line x1=\"{x:.2}\" y1=\"{:.2}\" x2=\"{x:.2}\" y2=\"{:.2}\" stroke=\"#e8e8e8\" stroke-width=\"0.15\"/>\n",
            mid - hl,
            mid + hl
        ));
    }
    s.push_str(&format!(
        "<rect x=\"0\" y=\"0\" width=\"{side:.2}\" height=\"{side:.2}\" fill=\"none\" stroke=\"#3a3d44\" stroke-width=\"0.2\"/>\n"
    ));
    s.push_str("</svg>\n");
    s
}
