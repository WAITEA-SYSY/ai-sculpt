//! `sculpt-render` — offscreen CPU rendering of the SDF model: orthographic
//! views in clay shading, mean-curvature colours or per-region style colours. Silhouette masks and the
//! deviation overlay against references live in `sculpt-refs` / `sculpt-measure`.

use glam::Vec3;
use sculpt_sdf::{Aabb, Grid};

/// Shading mode of a rendered view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    /// Clay material: Lambert diffuse + soft specular highlight.
    Clay,
    /// Mean curvature colour map: convex = warm, concave = blue, flat = gray.
    Curvature,
}

/// Options of one render.
#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    pub mode: RenderMode,
    /// Square image size in pixels (clamped to 32..=1024).
    pub size_px: u32,
    /// Square view side in mm; `None` = fit the model bounds with a margin.
    pub extent_mm: Option<f32>,
}

impl RenderOptions {
    pub fn new(mode: RenderMode) -> Self {
        Self {
            mode,
            size_px: 320,
            extent_mm: None,
        }
    }
}

/// A rendered PNG image and its framebuffer statistics.
#[derive(Clone, Debug)]
pub struct RenderedImage {
    pub width: u32,
    pub height: u32,
    /// PNG file bytes.
    pub png: Vec<u8>,
    /// Share of pixels that hit the model.
    pub coverage: f32,
    pub hits: usize,
}

const BG: [u8; 3] = [26, 28, 32];
const CLAY: [f32; 3] = [206.0, 196.0, 180.0];

/// Camera direction (from the subject towards the camera) of a named or
/// custom view in the sculpt world (+Z up, the face looks towards −Y):
/// `front` (camera at −Y), `back` (+Y), `right` (+X), `left` (−X),
/// `top` (+Z), `bottom` (−Z), `iso`..`iso4` (three-quarter views: `iso` is
/// front-right-top like the studio's «Изо», the rest are its mirror/back
/// variants), or `"x,y,z"` in world space.
pub fn parse_view(name: &str) -> Option<Vec3> {
    let v = match name.trim() {
        "front" => Vec3::new(0.0, -1.0, 0.0),
        "back" => Vec3::new(0.0, 1.0, 0.0),
        "right" => Vec3::X,
        "left" => -Vec3::X,
        "top" => Vec3::Z,
        "bottom" => -Vec3::Z,
        "iso" => Vec3::new(0.62, -0.95, 0.42),
        "iso2" => Vec3::new(-0.62, -0.95, 0.42),
        "iso3" => Vec3::new(0.62, 0.95, 0.42),
        "iso4" => Vec3::new(-0.62, 0.95, 0.42),
        other => {
            let parts: Vec<f32> = other
                .split(',')
                .map(|s| s.trim().parse::<f32>().ok())
                .collect::<Option<Vec<f32>>>()?;
            if parts.len() != 3 {
                return None;
            }
            Vec3::new(parts[0], parts[1], parts[2])
        }
    };
    let n = v.try_normalize()?;
    if n.is_finite() { Some(n) } else { None }
}

/// Screen right and up axes for a camera at `camera_dir` looking at the origin.
/// The sculpt world is Z-up with the front towards −Y, so world +Z is the
/// screen up for every non-vertical view; looking straight down or up keeps
/// the front (−Y) at the bottom of the frame.
fn camera_frame(camera_dir: Vec3) -> (Vec3, Vec3) {
    let forward = -camera_dir;
    let up_hint = if camera_dir.z.abs() > 0.9 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = forward.cross(up_hint).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(forward).try_normalize().unwrap_or(Vec3::Y);
    (right, up)
}

/// Fast conservative sphere tracing for a single primary ray: returns the
/// first surface point and its outward normal. No bisection: a ray that comes
/// within `eps` of the surface counts as a hit (sub-pixel accuracy is enough
/// for shading).
fn trace(grid: &Grid, origin: Vec3, dir: Vec3, eps: f32, bounds: &Aabb) -> Option<(Vec3, Vec3)> {
    let mut t0 = 0.0f32;
    let mut t1 = f32::INFINITY;
    for a in 0..3 {
        let o = origin[a];
        let d = dir[a];
        if d.abs() < 1e-12 {
            if o < bounds.min[a] || o > bounds.max[a] {
                return None;
            }
        } else {
            let mut ta = (bounds.min[a] - o) / d;
            let mut tb = (bounds.max[a] - o) / d;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
        }
    }
    if t0 > t1 {
        return None;
    }
    let mut t = t0.max(0.0);
    for _ in 0..800 {
        let p = origin + dir * t;
        let phi = grid.sample(p);
        if phi <= eps {
            let n = grid.normal_at(p).unwrap_or(-dir);
            return Some((p, n));
        }
        t += phi.max(eps * 0.5);
        if t > t1 {
            break;
        }
    }
    None
}

/// Mean curvature `H = ½ div(n)` in 1/mm at `p`, from finite differences of
/// the unit normal (sphere of radius r gives `H ≈ 1/r`).
pub fn mean_curvature(grid: &Grid, p: Vec3) -> f32 {
    let e = grid.h;
    let mut div = 0.0f32;
    let mut used = 0.0f32;
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        if let (Some(a), Some(b)) = (grid.normal_at(p + axis * e), grid.normal_at(p - axis * e)) {
            div += (a.dot(axis) - b.dot(axis)) / (2.0 * e);
            used += 1.0;
        }
    }
    if used > 0.0 {
        0.5 * div * (3.0 / used)
    } else {
        0.0
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Curvature colour map: convex (positive H) warm, concave (negative H) blue.
fn curvature_color(h: f32, shade: f32) -> [u8; 3] {
    let v = (h * 7.0).clamp(-1.0, 1.0);
    let grey = [150.0, 150.0, 150.0];
    let c = if v >= 0.0 {
        lerp3(grey, [232.0, 105.0, 60.0], v)
    } else {
        lerp3(grey, [66.0, 118.0, 228.0], -v)
    };
    [
        (c[0] * shade).clamp(0.0, 255.0) as u8,
        (c[1] * shade).clamp(0.0, 255.0) as u8,
        (c[2] * shade).clamp(0.0, 255.0) as u8,
    ]
}

fn encode_png(rgb: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(rgb).expect("png data");
    }
    out
}

/// Renders the model from an orthographic camera at `camera_dir` (pointing
/// from the model towards the camera).
pub fn render_view(grid: &Grid, camera_dir: Vec3, opts: &RenderOptions) -> RenderedImage {
    let mode = opts.mode;
    render_trace(
        grid,
        camera_dir,
        opts,
        move |_grid, p, n, light, half_vec| match mode {
            RenderMode::Clay => clay_colour(n, light, half_vec),
            RenderMode::Curvature => {
                let hc = mean_curvature(grid, p);
                let shade = 0.40 + 0.60 * n.dot(light).max(0.0);
                curvature_color(hc, shade)
            }
        },
    )
}

/// Textured render: every hit pixel takes `sample(p, n)` — the reference
/// image colour projected onto the surface — when it returns one; hits
/// without a projected colour fall back to clay shading. `opts.mode` is ignored.
pub fn render_view_textured(
    grid: &Grid,
    camera_dir: Vec3,
    opts: &RenderOptions,
    mut sample: impl FnMut(Vec3, Vec3) -> Option<[u8; 3]>,
) -> RenderedImage {
    render_trace(
        grid,
        camera_dir,
        opts,
        move |_grid, p, n, light, half_vec| {
            sample(p, n).unwrap_or_else(|| clay_colour(n, light, half_vec))
        },
    )
}

/// Orthographic render with each region's own style colour ([`Grid::style`]):
/// the hit point is looked up just inside the surface, so per-region colours
/// and region boundaries read directly. Shading is Lambert plus a soft
/// specular scaled by the style's roughness and metalness.
pub fn render_view_styled(grid: &Grid, camera_dir: Vec3, opts: &RenderOptions) -> RenderedImage {
    let h = grid.h;
    render_trace(
        grid,
        camera_dir,
        opts,
        move |grid, p, n, light, half_vec| {
            // The hit lies on the zero level set: look one cell inside along
            // the normal, at the deepest of the surrounding lattice corners,
            // so the label is the surface's own region and not 0 (body).
            let st = grid.style(grid.surface_region(p, n, h));
            let diff = n.dot(light).max(0.0);
            let spec = n.dot(half_vec).max(0.0).powf(24.0)
                * (0.30 * (1.0 - st.roughness) + 0.05 * st.metalness);
            let inten = 0.32 + 0.68 * diff;
            let mut out = [0u8; 3];
            for i in 0..3 {
                let base = st.color[i] as f32 * (1.0 - 0.30 * st.metalness) + 45.0 * st.metalness;
                out[i] = (base * inten + 255.0 * spec).clamp(0.0, 255.0) as u8;
            }
            out
        },
    )
}

fn clay_colour(n: Vec3, light: Vec3, half_vec: Vec3) -> [u8; 3] {
    let diff = n.dot(light).max(0.0);
    let spec = n.dot(half_vec).max(0.0).powf(28.0) * 0.28;
    let inten = 0.20 + 0.80 * diff;
    [
        (CLAY[0] * inten + 255.0 * spec).min(255.0) as u8,
        (CLAY[1] * inten + 255.0 * spec).min(255.0) as u8,
        (CLAY[2] * inten + 255.0 * spec).min(255.0) as u8,
    ]
}

/// Orthographic render: every hit pixel gets its colour from `colour(p, n,
/// light, half_vec, grid)`; misses keep the background.
fn render_trace(
    grid: &Grid,
    camera_dir: Vec3,
    opts: &RenderOptions,
    mut colour: impl FnMut(&Grid, Vec3, Vec3, Vec3, Vec3) -> [u8; 3],
) -> RenderedImage {
    let d = camera_dir.try_normalize().unwrap_or(Vec3::Z);
    let size = opts.size_px.clamp(32, 1024);
    let n_px = (size * size) as usize;
    let mut rgb = vec![0u8; n_px * 3];
    let (pixels, _) = rgb.as_chunks_mut::<3>();
    for px in pixels {
        *px = BG;
    }
    let Some(bounds) = grid.bounds_mm() else {
        return RenderedImage {
            width: size,
            height: size,
            png: encode_png(&rgb, size, size),
            coverage: 0.0,
            hits: 0,
        };
    };
    let (right, up) = camera_frame(d);
    let center = bounds.center();
    let half = (bounds.max - bounds.min) * 0.5;
    // Projection of the box half-extents onto the screen axes.
    let hw = half.x * right.x.abs() + half.y * right.y.abs() + half.z * right.z.abs();
    let hh = half.x * up.x.abs() + half.y * up.y.abs() + half.z * up.z.abs();
    let extent = opts
        .extent_mm
        .filter(|e| e.is_finite() && *e > 0.0)
        .unwrap_or_else(|| 2.0 * (hw.max(hh) + 2.0 * grid.h));
    let dist = half.length() + grid.band_mm() + 4.0 * grid.h + 2.0;
    let padded = bounds.expand(grid.band_mm() + 2.0 * grid.h);
    let eps = 0.35 * grid.h;
    let light = (d + up * 0.45 + right * 0.35).normalize();
    let half_vec = (light + d).normalize();
    let inv = 1.0 / size as f32;
    let mut hits = 0usize;
    for row in 0..size {
        let v = (0.5 - (row as f32 + 0.5) * inv) * extent;
        for col in 0..size {
            let u = ((col as f32 + 0.5) * inv - 0.5) * extent;
            let p0 = center + right * u + up * v;
            let Some((p, n)) = trace(grid, p0 + d * dist, -d, eps, &padded) else {
                continue;
            };
            hits += 1;
            let col_rgb = colour(grid, p, n, light, half_vec);
            let i = ((col + row * size) * 3) as usize;
            rgb[i..i + 3].copy_from_slice(&col_rgb);
        }
    }
    RenderedImage {
        width: size,
        height: size,
        png: encode_png(&rgb, size, size),
        coverage: hits as f32 / n_px as f32,
        hits,
    }
}
