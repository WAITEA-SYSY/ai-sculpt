//! Typed command registry: JSON args (serde + JSON Schema via schemars),
//! annotations (read-only / mutating), dispatch to a [`Session`] and compact
//! responses `{ok, rev, data, summary}` / `{ok:false, error:{code,message}}`.

use std::path::PathBuf;

use glam::Vec3;
use schemars::JsonSchema;
use sculpt_measure as m;
use sculpt_refs as refs;
use sculpt_render as render;
use sculpt_sdf::{
    Aabb, Combine, DeformKind, Grid, Primitive, SdfError, Selector, StrokeKind, export, field_io,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::criteria::{CheckResult, Criterion, criteria_check, criteria_set};
use crate::diff::diff_revs;
use crate::{Document, RevId};

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

/// Tool kind: read-only tools never change the document; mutating tools
/// append a new revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    ReadOnly,
    /// Appends a revision.
    Mutating,
    /// Changes document state (e.g. criteria) without a revision.
    StateMutating,
}

/// Tool description for `tools/list`.
#[derive(Clone, Debug, Serialize)]
pub struct ToolInfo {
    pub name: String,
    pub description: String,
    pub kind: ToolKind,
    /// True if the edit can be undone by `rollback` to the previous revision.
    pub undoable: bool,
    pub input_schema: Value,
}

/// Structured tool error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolError {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

impl ToolError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
            details: None,
        }
    }
}

/// Registry response: `{ok:true, rev, data, summary}` or `{ok:false, rev?, error}`.
#[derive(Clone, Debug, Serialize)]
pub struct Response {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rev: Option<RevId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ToolError>,
}

impl Response {
    fn ok(rev: RevId, data: Value, summary: String) -> Self {
        Self {
            ok: true,
            rev: Some(rev),
            data: Some(data),
            summary: Some(summary),
            error: None,
        }
    }

    fn err(rev: Option<RevId>, error: ToolError) -> Self {
        Self {
            ok: false,
            rev,
            data: None,
            summary: None,
            error: Some(error),
        }
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// One editing session: the document plus the directory where artifacts
/// (slice PNG/SVG) are written.
pub struct Session {
    pub doc: Document,
    pub out_dir: PathBuf,
    /// Library model this session is working on (`load_model` / `save_model`
    /// set it; the studio sets it when a model is opened). Published with the
    /// UI snapshot so the studio knows whether an agent edited the same file.
    pub model_path: Option<PathBuf>,
    next_artifact: u32,
}

impl Session {
    pub fn new(h: f32, band_cells: f32, out_dir: impl Into<PathBuf>) -> Self {
        Self {
            doc: Document::new(h, band_cells),
            out_dir: out_dir.into(),
            model_path: None,
            next_artifact: 0,
        }
    }

    pub fn from_document(doc: Document, out_dir: impl Into<PathBuf>) -> Self {
        Self {
            doc,
            out_dir: out_dir.into(),
            model_path: None,
            next_artifact: 0,
        }
    }

    /// Writes artifact bytes into the output directory and returns a
    /// forward-slash path.
    fn save_artifact(&mut self, ext: &str, bytes: &[u8]) -> Result<String, ToolError> {
        std::fs::create_dir_all(&self.out_dir).map_err(|e| {
            ToolError::new(
                "IO",
                format!("не удалось создать каталог {}: {e}", self.out_dir.display()),
            )
        })?;
        self.next_artifact += 1;
        let path = self
            .out_dir
            .join(format!("artifact_{:04}.{ext}", self.next_artifact));
        std::fs::write(&path, bytes).map_err(|e| {
            ToolError::new("IO", format!("не удалось записать {}: {e}", path.display()))
        })?;
        Ok(path.to_string_lossy().replace('\\', "/"))
    }
}

// ---------------------------------------------------------------------------
// Argument types
// ---------------------------------------------------------------------------

type P3 = [f32; 3];

fn vec3(p: P3) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct SphereSel {
    /// Center [x, y, z] in mm.
    pub center: P3,
    /// Radius in mm.
    pub radius_mm: f32,
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct AabbSel {
    /// Minimum corner [x, y, z] in mm.
    pub min: P3,
    /// Maximum corner [x, y, z] in mm.
    pub max: P3,
}

/// Brush stroke selection: the union of spheres along a painted path (the
/// studio brush sends exactly this as `selection` in `ui_messages`).
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct BrushSel {
    /// Painted surface points [x, y, z] in mm (1..=256 points).
    pub points: Vec<P3>,
    /// Brush radius in mm (0 < r <= 100).
    pub radius_mm: f32,
}

/// Area selection. Omit for the whole model (`all`). Exactly one of `all`,
/// `region`, `sphere`, `aabb`, `brush` should be given.
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct SelectorArg {
    /// Select the whole model.
    #[serde(default)]
    pub all: Option<bool>,
    /// Region name (includes its child regions).
    #[serde(default)]
    pub region: Option<String>,
    /// Sphere around a point.
    #[serde(default)]
    pub sphere: Option<SphereSel>,
    /// Axis-aligned box.
    #[serde(default)]
    pub aabb: Option<AabbSel>,
    /// Brush stroke from the studio: `{points: [[x,y,z],...], radius_mm}`.
    #[serde(default)]
    pub brush: Option<BrushSel>,
}

impl SelectorArg {
    fn resolve(&self, grid: &Grid) -> Result<Selector, ToolError> {
        let mut chosen: Vec<Selector> = Vec::new();
        if self.all == Some(true) {
            chosen.push(Selector::All);
        }
        if let Some(name) = &self.region {
            let r = grid
                .region_by_name(name)
                .ok_or_else(|| ToolError::new("NOT_FOUND", format!("регион «{name}» не найден")))?;
            chosen.push(Selector::Region { id: r.id });
        }
        if let Some(sp) = &self.sphere {
            if !sp.radius_mm.is_finite() || sp.radius_mm <= 0.0 {
                return Err(ToolError::new("INVALID_ARGS", "radius_mm должен быть > 0"));
            }
            chosen.push(Selector::Sphere {
                center: vec3(sp.center),
                radius: sp.radius_mm,
            });
        }
        if let Some(ab) = &self.aabb {
            chosen.push(Selector::Aabb {
                min: vec3(ab.min),
                max: vec3(ab.max),
            });
        }
        if let Some(br) = &self.brush {
            if br.points.is_empty() || br.points.len() > 256 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "brush.points: нужно 1..=256 точек [x, y, z] в мм",
                ));
            }
            if !br.radius_mm.is_finite() || br.radius_mm <= 0.0 || br.radius_mm > 100.0 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "brush.radius_mm должен быть в диапазоне (0, 100] мм",
                ));
            }
            if br
                .points
                .iter()
                .any(|p| p.iter().any(|x| !x.is_finite()) || p.iter().any(|x| x.abs() > 1.0e5))
            {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "brush.points: координаты должны быть конечными числами (мм)",
                ));
            }
            chosen.push(Selector::Brush {
                points: br.points.iter().map(|p| vec3(*p)).collect(),
                radius: br.radius_mm,
            });
        }
        match chosen.len() {
            0 => Ok(Selector::All),
            1 => Ok(chosen.pop().unwrap()),
            _ => Err(ToolError::new(
                "INVALID_ARGS",
                "selector должен задавать ровно один вариант: all, region, sphere, aabb или brush",
            )),
        }
    }
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct EmptyArgs {}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct HistoryArgs {
    /// Maximum number of entries, 1..=20 (newest first).
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DiffRevsArgs {
    /// First revision id.
    pub a: u32,
    /// Second revision id.
    pub b: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProbeArgs {
    /// Point [x, y, z] in mm.
    pub point: P3,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RaycastArgs {
    /// Ray origin [x, y, z] in mm.
    pub origin: P3,
    /// Ray direction (need not be normalized).
    pub dir: P3,
    /// Maximum distance in mm; 0 or omitted = up to the model bounds.
    #[serde(default)]
    pub max_mm: Option<f32>,
    /// "first" (default), "last" or "all".
    #[serde(default)]
    pub mode: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProjectArgs {
    /// Point [x, y, z] in mm.
    pub point: P3,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SliceArgs {
    /// A point on the cutting plane [x, y, z] in mm (default origin).
    #[serde(default)]
    pub plane_origin: Option<P3>,
    /// Plane normal (default +Z).
    #[serde(default)]
    pub plane_normal: Option<P3>,
    /// Side of the square view in mm; omit to cover the model.
    #[serde(default)]
    pub extent_mm: Option<f32>,
    /// Raster scale of the PNG in pixels per mm (default 4, max 32).
    #[serde(default)]
    pub px_per_mm: Option<f32>,
    /// "png" (default), "svg" or "both".
    #[serde(default)]
    pub want: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ThicknessAtArgs {
    /// Point near the surface [x, y, z] in mm.
    pub point: P3,
    /// Optional alternative ray directions (flipped inward when needed).
    #[serde(default)]
    pub dirs: Option<Vec<P3>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ThicknessReportArgs {
    /// Surface samples to probe (default: whole model).
    #[serde(default)]
    pub selector: Option<SelectorArg>,
    /// Maximum number of samples (default 5000, strided).
    #[serde(default)]
    pub samples: Option<usize>,
    /// Thickness threshold in mm for `below_min_cells` (default 1.0).
    #[serde(default)]
    pub min_mm: Option<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SymmetryArgs {
    /// Mirror plane axis: 0 (YZ), 1 (XZ) or 2 (XY).
    pub axis: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CriteriaSetArgs {
    /// Acceptance criteria.
    pub items: Vec<Criterion>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AddPrimitiveArgs {
    /// "sphere", "ellipsoid", "box", "capsule", "torus", "prism" or "cone".
    pub kind: String,
    /// Center [x, y, z] in mm for sphere/ellipsoid/box.
    #[serde(default)]
    pub center: Option<P3>,
    /// Radius in mm for sphere or capsule.
    #[serde(default)]
    pub radius_mm: Option<f32>,
    /// Radii [rx, ry, rz] in mm for ellipsoid.
    #[serde(default)]
    pub radii_mm: Option<P3>,
    /// Half extents [hx, hy, hz] in mm for box.
    #[serde(default)]
    pub half_extents_mm: Option<P3>,
    /// Torus major radius in mm (radius of the generating circle).
    #[serde(default)]
    pub major_radius_mm: Option<f32>,
    /// Torus minor (tube) radius in mm.
    #[serde(default)]
    pub minor_radius_mm: Option<f32>,
    /// Torus axis (hole direction), default [0, 0, 1].
    #[serde(default)]
    pub axis: Option<P3>,
    /// Rotation in degrees around X, Y, Z for box / ellipsoid (applied X, then Y, then Z).
    #[serde(default)]
    pub rot_deg: Option<P3>,
    /// Capsule start [x, y, z] in mm.
    #[serde(default)]
    pub a: Option<P3>,
    /// Capsule end [x, y, z] in mm.
    #[serde(default)]
    pub b: Option<P3>,
    /// Prism outline: convex polygon vertices [[x, z], ...] in mm relative to
    /// `center`, in the XZ plane, 3..=16 vertices, either winding.
    #[serde(default)]
    pub vertices_mm: Option<Vec<[f32; 2]>>,
    /// Prism half thickness along Y in mm (> 0).
    #[serde(default)]
    pub half_depth_mm: Option<f32>,
    /// Cone base centre [x, y, z] in mm (the flat disk of `radius_mm`).
    #[serde(default)]
    pub base: Option<P3>,
    /// Cone apex [x, y, z] in mm (the point the cone tapers to).
    #[serde(default)]
    pub apex: Option<P3>,
    /// Corner/edge rounding radius in mm for `box` (0 = sharp, clamped to the
    /// smallest half extent).
    #[serde(default)]
    pub round_mm: Option<f32>,
    /// "union" (default), "smooth_union", "subtract" or "intersect".
    #[serde(default)]
    pub combine: Option<String>,
    /// Blend width in mm for smooth_union and subtract (clamped to the band;
    /// a smooth subtraction rounds the cut rim).
    #[serde(default)]
    pub blend_mm: Option<f32>,
    /// Region name for the geometry the primitive contributes (created if
    /// missing): the added solid for union / smooth_union, the cut cavity
    /// surface for subtract, the kept part for intersect.
    #[serde(default)]
    pub region: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct InflateArgs {
    /// Area to inflate.
    #[serde(default)]
    pub selector: SelectorArg,
    /// Distance in mm (negative deflates).
    pub amount_mm: f32,
    /// Falloff width in mm (0 = hard edge).
    #[serde(default)]
    pub falloff_mm: Option<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SmoothArgs {
    /// Area to smooth.
    #[serde(default)]
    pub selector: SelectorArg,
    /// Diffusion strength 0..0.49 (default 0.35).
    #[serde(default)]
    pub strength: Option<f32>,
    /// Number of iterations, 1..=10 (default 2).
    #[serde(default)]
    pub iterations: Option<usize>,
    /// Falloff width in mm (default 0).
    #[serde(default)]
    pub falloff_mm: Option<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct StrokeArgs {
    /// "inflate", "crease", "pinch" or "flatten".
    pub kind: String,
    /// Path along the surface: at least one point [x, y, z] in mm.
    pub path: Vec<P3>,
    /// Influence radius in mm.
    pub radius_mm: f32,
    /// Strength in mm (sign depends on the kind).
    pub amount_mm: f32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GrabArgs {
    /// Area affected (falloff still applies).
    #[serde(default)]
    pub selector: SelectorArg,
    /// Surface point to pull from [x, y, z] in mm.
    pub from: P3,
    /// Destination point [x, y, z] in mm.
    pub to: P3,
    /// Sphere of influence radius in mm.
    pub falloff_mm: f32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WarpArgs {
    /// Area to transform.
    #[serde(default)]
    pub selector: SelectorArg,
    /// Pivot for rotation and scale [x, y, z] in mm (default origin).
    #[serde(default)]
    pub pivot: Option<P3>,
    /// Translation in mm.
    #[serde(default)]
    pub translate_mm: Option<P3>,
    /// Rotation in degrees around X, Y, Z (applied X then Y then Z).
    #[serde(default)]
    pub rotate_deg: Option<P3>,
    /// Uniform scale (default 1.0).
    #[serde(default)]
    pub scale: Option<f32>,
    /// Falloff width in mm (default 0 = whole selector moves rigidly).
    #[serde(default)]
    pub falloff_mm: Option<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DeformArgs {
    /// "bend", "twist" or "taper".
    pub kind: String,
    /// Area to deform.
    #[serde(default)]
    pub selector: SelectorArg,
    /// Deformation axis [x, y, z].
    pub axis: P3,
    /// Twist: radians per mm; taper/bend: 1/mm.
    pub amount: f32,
    /// Falloff width in mm (default 0).
    #[serde(default)]
    pub falloff_mm: Option<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SymmetrizeArgs {
    /// Mirror plane axis: 0 (YZ), 1 (XZ) or 2 (XY).
    pub axis: u32,
    /// +1 (default): keep the positive half and mirror it; -1: keep the
    /// negative half; 0: union both halves.
    #[serde(default)]
    pub keep: Option<i8>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AssignRegionArgs {
    /// Area to label.
    #[serde(default)]
    pub selector: SelectorArg,
    /// Region name; created if missing.
    pub name: String,
    /// Parent region name (optional).
    #[serde(default)]
    pub parent: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LockRegionArgs {
    /// Region name.
    pub name: String,
    /// True to lock, false to unlock.
    pub locked: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RollbackArgs {
    /// Revision to restore.
    pub rev: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExportMeshArgs {
    /// Output path (relative paths are resolved against the working directory).
    pub path: String,
    /// "stl" or "obj"; omitted = from the file extension.
    #[serde(default)]
    pub format: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExportFieldArgs {
    /// Output path for the binary field snapshot.
    pub path: String,
}

/// Colour argument: `"#rrggbb"` or `[r, g, b]` in 0..=255.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ColorArg {
    Hex(String),
    Rgb([u8; 3]),
}

impl ColorArg {
    fn parse(&self) -> Result<[u8; 3], ToolError> {
        match self {
            ColorArg::Hex(s) => sculpt_sdf::RegionStyle::parse_hex(s).ok_or_else(|| {
                ToolError::new(
                    "INVALID_ARGS",
                    format!("цвет должен быть в формате #rrggbb, получено «{s}»"),
                )
            }),
            ColorArg::Rgb(c) => Ok(*c),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RegionStyleArgs {
    /// Region name.
    pub region: String,
    /// Colour `#rrggbb` or `[r, g, b]` (0..=255); omitted = keep the current colour.
    #[serde(default)]
    pub color: Option<ColorArg>,
    /// Roughness 0..=1 (0 = glossy, 1 = matte).
    #[serde(default)]
    pub roughness: Option<f32>,
    /// Metalness 0..=1.
    #[serde(default)]
    pub metalness: Option<f32>,
    /// Reset the region to its default look (by name); other fields are ignored.
    #[serde(default)]
    pub reset: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadModelArgs {
    /// Model id (`models/sun.field`), display name (`sun`) or a path to a `.field` file.
    pub model: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SaveModelArgs {
    /// Model name in the library: saved to `<out>/models/<name>.field`.
    pub name: String,
}

/// One view input of `pipeline_run` in labelled mode: a path to a photo/cutout, or an object with
/// `image` plus optional canonical `mask` and `ref` images.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ViewInput {
    /// Photo or prepared RGBA cutout.
    Path(String),
    /// Detailed view: the generator input (`image`) and optional canonical sheet images.
    Detailed {
        image: String,
        /// Canonical silhouette mask image (white = inside).
        #[serde(default)]
        mask: Option<String>,
        /// Canonical RGB reference image for the colour-driven region labels.
        #[serde(default, rename = "ref")]
        reference: Option<String>,
    },
}

/// One photo of `pipeline_run` in auto mode (unordered): a path, or `{path, view?}` with an optional
/// explicit view hint (`front`/`left`/`right`/`back`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PhotoInput {
    /// Path to a photo or RGBA cutout; the view is inferred from evidence.
    Path(String),
    /// Photo with an optional explicit view hint.
    Hinted {
        path: String,
        /// View hint: `front`, `left`, `right` or `back`.
        #[serde(default)]
        view: Option<String>,
    },
}

/// Manual primary-photo override: 0-based index in `photos` or a view name.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PrimaryInput {
    /// 0-based index in `photos`.
    Index(i64),
    /// View name (`front`, `left`, `right`, `back`): the occupant of that slot becomes primary.
    View(String),
}

/// Starts a photo -> 3D pipeline job (queued; one GPU job runs at a time).
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct PipelineRunArgs {
    /// Name of the resulting model in the library (default: `pipeline-<job id>`).
    #[serde(default)]
    pub name: Option<String>,
    /// Labelled mode: view inputs keyed by view name (`front`, `left`, `right`, `back`); labels are trusted.
    #[serde(default)]
    pub views: Option<std::collections::BTreeMap<String, ViewInput>>,
    /// Auto mode (recommended): unordered photos (paths or `{path, view?}`); the worker assesses every
    /// photo, picks the primary and fills view slots from evidence. Cannot be combined with `views`.
    #[serde(default)]
    pub photos: Option<Vec<PhotoInput>>,
    /// Auto mode: manual primary override — 0-based photo index or view name (ignored if unusable).
    #[serde(default)]
    pub primary: Option<PrimaryInput>,
    /// Diffusion steps of Hunyuan3D-2mv (default 30).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Random seed of the first seed (default 1234).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Number of seeds to generate and compare against the evidence silhouettes (default 1, max 8;
    /// the model is loaded once per batch).
    #[serde(default)]
    pub seed_count: Option<u32>,
    /// Explicit seed list (overrides `seed`/`seed_count`, max 8).
    #[serde(default)]
    pub seeds: Option<Vec<u64>>,
    /// Mesh decoder octree resolution (default 384).
    #[serde(default)]
    pub octree: Option<u32>,
    /// Classifier-free guidance scale (default 7.5).
    #[serde(default)]
    pub cfg: Option<f32>,
    /// Field cell size in mm (default 2.0).
    #[serde(default)]
    pub h: Option<f32>,
    /// Smooth silhouette refinement rounds per stage (Rust cage refinement: coarse + fine; default
    /// 3 coarse + 2 fine rounds). 0 disables the Rust refinement and keeps the raw field.
    #[serde(default)]
    pub rounds: Option<u32>,
    /// Reuse a cached generation when inputs and generator params match (default true).
    #[serde(default)]
    pub reuse: Option<bool>,
    /// Close-up detail pass (default true): the best close-up photo is cropped to the head, generated
    /// in the same model load, aligned and voxelised into a local h=1 mm patch (`<name>_head.field`)
    /// that is also grafted into the main field. `false` skips the close-up pass.
    #[serde(default)]
    pub detail: Option<bool>,
    /// Optional Hunyuan3D-2.1 paintpbr texture pass in the worker (default false). Needs the compiled
    /// CUDA rasterizer (`custom_rasterizer_kernel`, `mesh_inpaint_processor`) in the portable Hunyuan3D
    /// install — `tools/worker/setup_paintpbr_cuda.ps1` installs CUDA 13.x (micromamba, no admin) and
    /// builds them. On this machine they are built (CUDA 13.5, D:\3D\cuda134); without them the job
    /// keeps the photo-projected albedo/vertex colours and reports `paintpbr.mode = "unavailable"`.
    /// Adds ~4.8 min (model load ~150 s + 512 px six-view diffusion/bake) and up to ~11.7 GB VRAM.
    #[serde(default)]
    pub paint: Option<bool>,
    /// Mesh mode (no neural generation): path to an already built mesh (OBJ/STL/GLB, mm, Z up,
    /// front faces -Y, e.g. from Sculta or Blender) that goes straight into the voxel field +
    /// Rust refinement/paint. Combine with `views` (silhouette masks/references) and `mesh_frame`.
    #[serde(default)]
    pub mesh: Option<String>,
    /// Frame of the `mesh` input: `world` (canonical mm frame, used as is; default) or `align`
    /// (auto orientation + normalize_initial + fit_anisotropic against the view masks).
    #[serde(default)]
    pub mesh_frame: Option<String>,
}

/// Status of pipeline jobs: the list or one job by id.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct PipelineStatusArgs {
    /// Job id; omitted = list all jobs (newest first).
    #[serde(default)]
    pub job_id: Option<String>,
}

/// Cancels a pipeline job.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PipelineCancelArgs {
    /// Job id to cancel.
    pub job_id: String,
}

/// Absolute input path: as given when it exists, else relative to `<out>`.
fn abs_input(p: &str, out_dir: &std::path::Path) -> String {
    let path = std::path::Path::new(p);
    let cand = if path.is_absolute() || path.exists() {
        path.to_path_buf()
    } else {
        out_dir.join(path)
    };
    let canon = std::fs::canonicalize(&cand).unwrap_or(cand);
    let s = canon.to_string_lossy().replace('\\', "/");
    s.strip_prefix("//?/").map(str::to_string).unwrap_or(s)
}

/// JSON form of a region style (`explicit` = stored in the document).
fn style_json(style: sculpt_sdf::RegionStyle, explicit: bool) -> Value {
    let r3 = |x: f32| (x as f64 * 1000.0).round() / 1000.0;
    json!({
        "color": style.hex(),
        "roughness": r3(style.roughness),
        "metalness": r3(style.metalness),
        "explicit": explicit,
    })
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct WorldRectArg {
    /// World point of the image's top-left corner [x, y, z] in mm.
    pub origin: P3,
    /// World vector from the left edge to the right edge, mm.
    pub u_mm: P3,
    /// World vector from the top edge to the bottom edge, mm.
    pub v_mm: P3,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RefAddArgs {
    /// View name: "front", "side", "top" or a custom label.
    pub view: String,
    /// Path to the reference image (PNG/JPEG/BMP), object on a plain background.
    pub image_path: String,
    /// Placement of the image in world space (mm).
    pub world_rect_mm: WorldRectArg,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RefAddMaskArgs {
    /// Reference id (or use `view`; omitted = the only reference).
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// Reference view name (used when `ref_id` is omitted).
    #[serde(default)]
    pub view: Option<String>,
    /// Feature name: matches a document region name (e.g. "mouth", "eye_l").
    pub region: String,
    /// Path to the mask image (PNG/JPEG/BMP): a shape on a plain background
    /// or alpha; must have the same size as the reference image.
    pub image_path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RegionMaskArgs {
    /// Reference id (or use `view`; omitted = the only reference).
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// Reference view name.
    #[serde(default)]
    pub view: Option<String>,
    /// Document region name (attach its reference mask with ref_add_mask first).
    pub region: String,
    /// Target raster size in pixels (long side); default = reference resolution.
    #[serde(default)]
    pub px: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UiMessagesArgs {
    /// Return every message with id > after (0/absent: only pending unanswered
    /// user messages are listed in `pending`).
    #[serde(default)]
    pub after: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UiReplyArgs {
    /// Reply text shown in the UI chat (1..=4000 characters).
    pub text: String,
    /// Answer only user messages with id <= to (default: all pending).
    #[serde(default)]
    pub to: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RefShadingArgs {
    /// Reference id (or use `view`; omitted = the only reference).
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// Reference view name.
    #[serde(default)]
    pub view: Option<String>,
    /// Feature mask name (attached with ref_add_mask) to restrict the analysis;
    /// default: the whole reference silhouette.
    #[serde(default)]
    pub region: Option<String>,
    /// Optional pixel box [x0, y0, x1, y1] (half-open, clamped) to restrict the analysis.
    #[serde(default)]
    pub pixel_bbox: Option<[f32; 4]>,
    /// Grid columns, 4..=32 (default 16).
    #[serde(default)]
    pub cols: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LandmarkArg {
    /// Landmark name; the same name in two views marks the same 3D point.
    pub name: String,
    /// Pixel coordinates [px, py] in the reference image.
    pub pixel: [f32; 2],
    /// Optional document region name: the error is measured from the region's
    /// anchor point to the viewing line (single view) or to the triangulated
    /// target (two non-parallel views) instead of the surface hit.
    #[serde(default)]
    pub region: Option<String>,
    /// Anchor rule for a region landmark: "centroid" (default) or "extreme".
    #[serde(default)]
    pub anchor: Option<String>,
    /// Direction [x, y, z] in world mm for the "extreme" anchor.
    #[serde(default)]
    pub dir: Option<P3>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RefLandmarksArgs {
    /// Reference id.
    pub ref_id: u32,
    /// Landmarks to store (1..=50; replaces landmarks with the same name).
    pub landmarks: Vec<LandmarkArg>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LandmarkErrorArgs {
    /// Use the landmarks of this reference (and restrict `names` to it).
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// Landmark names (default: all landmarks of the reference / of all refs).
    #[serde(default)]
    pub names: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SilhouetteArgs {
    /// Reference id (or use `view`).
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// View name.
    #[serde(default)]
    pub view: Option<String>,
    /// Target raster size in pixels (long side); default = reference resolution.
    #[serde(default)]
    pub px: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RenderArgs {
    /// Camera positions in the sculpt world (+Z up, face towards −Y): "front" (−Y), "back" (+Y),
    /// "right" (+X), "left" (−X), "top" (+Z), "bottom" (−Z), "iso".."iso4" (three-quarter views,
    /// "iso" = front-right-top) or "x,y,z". Default: ["front", "iso"]. Ignored for mode "deviation".
    #[serde(default)]
    pub views: Option<Vec<String>>,
    /// "clay" (default), "curvature" (mean curvature colours), "styled" (each
    /// region painted with its own region_style colour), "textured"
    /// (reference image colours projected onto the surface; needs ref_id/view,
    /// views is ignored) or "deviation" (silhouette difference against a reference).
    #[serde(default)]
    pub mode: Option<String>,
    /// Square image size in pixels, 64..=768 (default 320).
    #[serde(default)]
    pub size_px: Option<u32>,
    /// Square view side in mm; default fits the model bounds.
    #[serde(default)]
    pub extent_mm: Option<f32>,
    /// Reference id for mode "deviation".
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// Reference view name for mode "deviation".
    #[serde(default)]
    pub view: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FitArgs {
    /// Primary reference id (the fit uses all references of the document).
    #[serde(default)]
    pub ref_id: Option<u32>,
    /// Primary reference view name.
    #[serde(default)]
    pub view: Option<String>,
    /// Accepted for API compatibility; the fit currently uses all references.
    #[serde(default)]
    pub selector: SelectorArg,
    /// "both" (default), "morphs" (global anisotropic scale + translation) or "silhouette" (local contour inflate/deflate).
    #[serde(default)]
    pub mode: Option<String>,
    /// Silhouette refinement iterations, 1..=6 (default 3).
    #[serde(default)]
    pub max_iter: Option<usize>,
    /// Reserved (currently ignored).
    #[serde(default)]
    pub weight: Option<f32>,
}

// ---------------------------------------------------------------------------
// Tool table
// ---------------------------------------------------------------------------

struct ToolDef {
    name: &'static str,
    description: &'static str,
    kind: ToolKind,
    undoable: bool,
    schema: fn() -> Value,
}

fn schema_of<T: JsonSchema>() -> Value {
    serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null)
}

fn tool_defs() -> Vec<ToolDef> {
    use ToolKind::*;
    vec![
        ToolDef {
            name: "get_state",
            description: "State of the current revision: rev, cell size, bounds, block counts, memory, regions with volumes, criteria count.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<EmptyArgs>,
        },
        ToolDef {
            name: "history",
            description: "Lineage of the current revision, newest first (limit default 10, max 20).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<HistoryArgs>,
        },
        ToolDef {
            name: "diff_revs",
            description: "Compare two revisions: IoU, volume, surface distances A->B, changed bounds.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<DiffRevsArgs>,
        },
        ToolDef {
            name: "probe",
            description: "Probe the field at a point: inside, phi_mm, far (outside narrow band), region, locked.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<ProbeArgs>,
        },
        ToolDef {
            name: "raycast",
            description: "Cast a ray against the model; hits with distance, point, normal, region, entering.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<RaycastArgs>,
        },
        ToolDef {
            name: "project",
            description: "Closest point on the surface to a point: closest, distance_mm, normal, region.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<ProjectArgs>,
        },
        ToolDef {
            name: "slice",
            description: "Cut the model with a plane: area, perimeter, loops (with holes), optional PNG and SVG files.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<SliceArgs>,
        },
        ToolDef {
            name: "mass_props",
            description: "Volume, surface area, centroid, bounds and inertia of the model.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<EmptyArgs>,
        },
        ToolDef {
            name: "thickness_at",
            description: "Wall thickness at a surface point along the inward normal (or given directions).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<ThicknessAtArgs>,
        },
        ToolDef {
            name: "thickness_report",
            description: "Statistical wall thickness over surface samples: min, p05, median, max, below_min_cells.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<ThicknessReportArgs>,
        },
        ToolDef {
            name: "components",
            description: "Connected solid components: count and per-component volume, centroid, bounds, region.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<EmptyArgs>,
        },
        ToolDef {
            name: "symmetry_error",
            description: "Mirror symmetry across coord[axis] = 0: IoU, mean/p95 field difference, asymmetric volume.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<SymmetryArgs>,
        },
        ToolDef {
            name: "criteria_set",
            description: "Replace the acceptance criteria list (name, metric, args?, op: >=|<=|==|within, value).",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<CriteriaSetArgs>,
        },
        ToolDef {
            name: "criteria_check",
            description: "Evaluate all criteria against the current revision: value, target, pass, margin.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<EmptyArgs>,
        },
        ToolDef {
            name: "ref_add",
            description: "Register a reference image (silhouette on a plain background): extracts the mask, stores it with its world rect, saves a preview PNG.",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<RefAddArgs>,
        },
        ToolDef {
            name: "ref_add_mask",
            description: "Attach a named feature mask (region ROI, e.g. mouth or eye) to a reference: shape on a plain background or alpha, same size as the reference; the name matches a document region.",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<RefAddMaskArgs>,
        },
        ToolDef {
            name: "ref_landmarks",
            description: "Store named 2D landmarks (pixel coordinates) on a reference; the same name in two views defines one 3D target. With region (+ anchor centroid|extreme, dir for extreme) the error is measured from the region anchor to the viewing line.",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<RefLandmarksArgs>,
        },
        ToolDef {
            name: "landmark_error",
            description: "Distance in mm from each landmark to the current model: target-to-surface for plain landmarks, region anchor-to-line/target for region-tied ones (p95, max, items with region/anchor).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<LandmarkErrorArgs>,
        },
        ToolDef {
            name: "silhouette",
            description: "Render the model's orthographic silhouette for a reference view: IoU, chamfer_mm, bounds_px and a mask PNG.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<SilhouetteArgs>,
        },
        ToolDef {
            name: "ref_shading",
            description: "Analyse reference image shading (depth cues for 3D form): luminance contrast, gradient statistics, brightness growth direction and a coarse 0-9 luminance grid (rows of digits, '.' = no silhouette) for the whole silhouette, a feature mask region or a pixel bbox. Needs RGB pixels from ref_add.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<RefShadingArgs>,
        },
        ToolDef {
            name: "region_mask",
            description: "Compare a model region's projected mask (inside cells labelled with the region) with the named feature mask of a reference: IoU, chamfer_mm, fractions, mask PNG and overlay PNG.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<RegionMaskArgs>,
        },
        ToolDef {
            name: "render",
            description: "Render orthographic PNG views of the model: clay shading, curvature colours, styled (each region painted with its region_style colour), textured (reference colours projected onto the surface, needs a reference), or a deviation overlay against a reference view.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<RenderArgs>,
        },
        ToolDef {
            name: "fit_to_reference",
            description: "Fit the model to the references (one revision): global morphs (anisotropic scale + translation) and/or local silhouette contour refinement; returns IoU before/after and surface displacement.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<FitArgs>,
        },
        ToolDef {
            name: "add_primitive",
            description: "Combine the model with an analytic primitive via union (default), smooth_union, subtract or intersect.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<AddPrimitiveArgs>,
        },
        ToolDef {
            name: "inflate",
            description: "Move the surface outward (positive amount) or inward (negative) in the selector; hard lock aware.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<InflateArgs>,
        },
        ToolDef {
            name: "smooth",
            description: "Diffuse the field (Laplacian smoothing) inside the selector.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<SmoothArgs>,
        },
        ToolDef {
            name: "stroke",
            description: "Sculpting stroke along a path: inflate, crease, pinch or flatten.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<StrokeArgs>,
        },
        ToolDef {
            name: "grab",
            description: "Pull geometry near `from` towards `to` with a spherical falloff.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<GrabArgs>,
        },
        ToolDef {
            name: "warp",
            description: "Affine warp of the selector around a pivot: rotate, uniform scale, translate.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<WarpArgs>,
        },
        ToolDef {
            name: "deform",
            description: "Non-rigid deformation of the selector: bend, twist or taper around an axis.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<DeformArgs>,
        },
        ToolDef {
            name: "symmetrize",
            description: "Mirror one half of the model onto the other across coord[axis] = 0.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<SymmetrizeArgs>,
        },
        ToolDef {
            name: "assign_region",
            description: "Label the selector with a region name (created under parent if new).",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<AssignRegionArgs>,
        },
        ToolDef {
            name: "lock_region",
            description: "Lock or unlock a region: locked regions reject hard edits with LOCKED.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<LockRegionArgs>,
        },
        ToolDef {
            name: "rollback",
            description: "Restore the state of an earlier revision by appending a new revision.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<RollbackArgs>,
        },
        ToolDef {
            name: "export_mesh",
            description: "Export the current mesh to STL, OBJ or GLB (glTF 2.0 binary; glTF coordinates are metres, converted from mm).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<ExportMeshArgs>,
        },
        ToolDef {
            name: "export_field",
            description: "Save the current field snapshot (binary .field file).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<ExportFieldArgs>,
        },
        ToolDef {
            name: "ui_messages",
            description: "Visual UI chat bridge: list comments/instructions the user sent from the web UI together with their selection (region name or sphere around a surface point). Call it when the user works in the UI, then edit the model with normal tools (region/sphere selectors) and answer with ui_reply.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<UiMessagesArgs>,
        },
        ToolDef {
            name: "ui_reply",
            description: "Visual UI chat bridge: send an agent reply to the web UI and mark pending user messages as answered.",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<UiReplyArgs>,
        },
        ToolDef {
            name: "region_style",
            description: "Set the look of a region (sRGB colour, roughness, metalness) or reset it to the default; colors are stored in the document, shown by the app and saved in .field files.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<RegionStyleArgs>,
        },
        ToolDef {
            name: "list_models",
            description: "List the model library: .field snapshots under <out>/models and <out> (id, name, size, modification time).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<EmptyArgs>,
        },
        ToolDef {
            name: "load_model",
            description: "Load a library model (.field snapshot) into the document as a new revision; references and criteria are cleared.",
            kind: Mutating,
            undoable: true,
            schema: schema_of::<LoadModelArgs>,
        },
        ToolDef {
            name: "save_model",
            description: "Save the current document into the model library as <out>/models/<name>.field.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<SaveModelArgs>,
        },
        ToolDef {
            name: "pipeline_run",
            description: "Start a photo -> 3D pipeline job (Hunyuan3D-2mv generation, evidence-driven views, Rust smooth silhouette refinement, close-up head patch h=1, photo colour projection/albedo + palette, optional paintpbr, library publish). Auto mode: photos = unordered list of paths or {path, view?}; every photo is assessed (quality, view guess), the primary is picked (override with primary = index or view name) and only evidence-backed slots are generated; extra photos become evidence and the report shows IoU per photo. Labelled mode: views = {front,left,right,back: path or {image, mask?, ref?}}. seeds/seed_count generate several seeds (one model load) and keep the best against evidence masks. Queued behind the single GPU slot; poll pipeline_status.",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<PipelineRunArgs>,
        },
        ToolDef {
            name: "pipeline_status",
            description: "Pipeline jobs: list all (newest first) or one job by id with progress, stage events, artifacts, metrics and log.",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<PipelineStatusArgs>,
        },
        ToolDef {
            name: "pipeline_cancel",
            description: "Cancel a queued or running pipeline job (the worker process is killed).",
            kind: StateMutating,
            undoable: false,
            schema: schema_of::<PipelineCancelArgs>,
        },
        ToolDef {
            name: "pipeline_models",
            description: "Pipeline models and worker: manifest status (present/missing weight files, sizes, licenses), worker python/script availability and GPU info (hello).",
            kind: ReadOnly,
            undoable: false,
            schema: schema_of::<EmptyArgs>,
        },
    ]
}

/// All registered tools with their JSON Schema.
pub fn list_tools() -> Vec<ToolInfo> {
    tool_defs()
        .into_iter()
        .map(|d| ToolInfo {
            name: d.name.to_string(),
            description: d.description.to_string(),
            kind: d.kind,
            undoable: d.undoable,
            input_schema: (d.schema)(),
        })
        .collect()
}

fn kind_of(name: &str) -> Option<ToolKind> {
    tool_defs().iter().find(|d| d.name == name).map(|d| d.kind)
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

fn parse<T: DeserializeOwned + JsonSchema>(args: Value) -> Result<T, ToolError> {
    let v = if args.is_null() { json!({}) } else { args };
    serde_json::from_value(v)
        .map_err(|e| ToolError::new("INVALID_ARGS", format!("неверные аргументы: {e}")))
}

fn map_sdf_err(e: SdfError) -> ToolError {
    match e {
        SdfError::Locked { op, region } => ToolError::new(
            "LOCKED",
            format!("регион «{region}» заперт: операция {op} запрещена"),
        ),
        SdfError::RegionNotFound(name) => {
            ToolError::new("NOT_FOUND", format!("регион «{name}» не найден"))
        }
    }
}

enum Outcome {
    Observed {
        data: Value,
        summary: String,
    },
    Edited {
        tool: &'static str,
        grid: Grid,
        summary: String,
        data: Value,
    },
}

fn observed(data: Value, summary: String) -> Result<Outcome, ToolError> {
    Ok(Outcome::Observed { data, summary })
}

fn edited(
    tool: &'static str,
    grid: Grid,
    data: Value,
    summary: String,
) -> Result<Outcome, ToolError> {
    Ok(Outcome::Edited {
        tool,
        grid,
        summary,
        data,
    })
}

/// Runs one tool call against the session and returns the JSON response.
pub fn dispatch(session: &mut Session, name: &str, args: Value) -> Response {
    let Some(kind) = kind_of(name) else {
        return Response::err(
            Some(session.doc.current_id()),
            ToolError::new("UNKNOWN_TOOL", format!("неизвестный инструмент «{name}»")),
        );
    };
    match call(session, name, args) {
        Ok(Outcome::Observed { data, summary }) => {
            Response::ok(session.doc.current_id(), data, summary)
        }
        Ok(Outcome::Edited {
            tool,
            grid,
            summary,
            mut data,
        }) => {
            debug_assert_eq!(kind, ToolKind::Mutating);
            let rev = session.doc.commit(tool, summary.clone(), grid);
            let rec = session.doc.revision(rev).expect("fresh revision");
            let d = rec.op.delta.unwrap_or(crate::diff::DeltaSummary {
                volume_mm3: 0.0,
                volume_delta_mm3: 0.0,
                iou_prev: 1.0,
            });
            let bounds = session.doc.grid().bounds_mm();
            let delta = json!({
                "volume_mm3": round(d.volume_mm3, 2),
                "volume_delta_mm3": round(d.volume_delta_mm3, 2),
                "iou_prev": round(d.iou_prev, 3),
                "bounds_mm": aabb_json(bounds, 2),
            });
            if let Value::Object(map) = &mut data {
                map.insert("delta".into(), delta);
            }
            let full = format!(
                "{summary}; объём {:.1} мм³ ({:+.1}), IoU с прошлой {:.3}",
                d.volume_mm3, d.volume_delta_mm3, d.iou_prev
            );
            Response::ok(rev, data, full)
        }
        Err(e) => Response::err(Some(session.doc.current_id()), e),
    }
}

// ---------------------------------------------------------------------------
// Rounding helpers
// ---------------------------------------------------------------------------

fn round(x: f32, digits: i32) -> f64 {
    let p = 10f64.powi(digits);
    let v = (x as f64 * p).round() / p;
    if v == 0.0 { 0.0 } else { v }
}

fn v3_json(v: Vec3, d: i32) -> Value {
    json!([round(v.x, d), round(v.y, d), round(v.z, d)])
}

fn aabb_json(a: Option<Aabb>, d: i32) -> Value {
    match a {
        Some(a) => json!({"min": v3_json(a.min, d), "max": v3_json(a.max, d)}),
        None => Value::Null,
    }
}

fn fmt3(v: Vec3) -> String {
    format!("({:.1}, {:.1}, {:.1})", v.x, v.y, v.z)
}

fn edit_stats_json(st: &sculpt_sdf::EditStats) -> Value {
    json!({
        "cells_changed": st.cells_changed,
        "locked_skipped": st.locked_skipped,
        "roi_blocks": st.roi_blocks,
        "changed_blocks": st.changed_blocks,
    })
}

fn lock_note(st: &sculpt_sdf::EditStats) -> String {
    if st.locked_skipped > 0 {
        format!(", пропущено запертых ячеек: {}", st.locked_skipped)
    } else {
        String::new()
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

fn call(session: &mut Session, name: &str, args: Value) -> Result<Outcome, ToolError> {
    match name {
        "get_state" => {
            let _: EmptyArgs = parse(args)?;
            let doc = &session.doc;
            let g = doc.grid();
            let stats = g.stats();
            let mp = doc.mass_props();
            let bounds = g.bounds_mm();
            let mem_bytes = stats.band_bytes + stats.solid_bytes;
            // Region volumes from the component labels.
            let comps = doc.components();
            let mut vols: std::collections::BTreeMap<u16, f64> = std::collections::BTreeMap::new();
            for c in comps.iter() {
                *vols.entry(c.region).or_insert(0.0) += c.volume_mm3 as f64;
            }
            let regions: Vec<Value> = g
                .regions
                .iter()
                .map(|r| {
                    json!({
                        "name": r.name,
                        "parent": r.parent.map(|p| g.regions[p as usize].name.clone()),
                        "locked": r.locked,
                        "volume_mm3": round(*vols.get(&r.id).unwrap_or(&0.0) as f32, 1),
                        "style": style_json(g.style(r.id), g.style_raw(r.id).is_some()),
                    })
                })
                .collect();
            let refs_list: Vec<Value> = doc
                .refs
                .all()
                .iter()
                .map(|r| {
                    json!({
                        "id": r.id,
                        "view": r.view,
                        "width": r.width,
                        "height": r.height,
                        "has_image": r.rgb.is_some(),
                        "world_rect_mm": {
                            "origin": v3_json(r.rect.origin, 2),
                            "u_mm": v3_json(r.rect.u_mm, 2),
                            "v_mm": v3_json(r.rect.v_mm, 2),
                        },
                    })
                })
                .collect();
            let data = json!({
                "rev": doc.current_id(),
                "cell_mm": g.h,
                "band_mm": round(g.band_mm(), 3),
                "bounds_mm": aabb_json(bounds, 2),
                "blocks": {"band": stats.band_blocks, "solid": stats.solid_blocks},
                "memory_mb": round(mem_bytes as f32 / (1024.0 * 1024.0), 3),
                "triangles": mp.triangles,
                "volume_mm3": round(mp.volume_mm3, 1),
                "regions": regions,
                "region_count": g.regions.len(),
                "refs": refs_list,
                "ref_count": doc.refs.len(),
                "criteria_count": doc.criteria.len(),
            });
            let summary = format!(
                "ревизия {}: {} band + {} solid блоков, {} МБ, объём {:.1} мм³, регионов {}, критериев {}",
                doc.current_id(),
                stats.band_blocks,
                stats.solid_blocks,
                mem_bytes as f32 / (1024.0 * 1024.0),
                mp.volume_mm3,
                regions.len(),
                doc.criteria.len()
            );
            observed(data, summary)
        }
        "history" => {
            let a: HistoryArgs = parse(args)?;
            let limit = a.limit.unwrap_or(10).clamp(1, 20);
            let hist = session.doc.history(Some(limit));
            let items: Vec<Value> = hist
                .iter()
                .map(|h| {
                    json!({
                        "rev": h.rev,
                        "parent": h.parent,
                        "tool": h.tool,
                        "summary": h.summary,
                        "delta": h.delta.map(|d| json!({
                            "volume_delta_mm3": round(d.volume_delta_mm3, 1),
                            "iou_prev": round(d.iou_prev, 3),
                        })),
                    })
                })
                .collect();
            let data = json!({"count": items.len(), "items": items});
            observed(
                data,
                format!(
                    "история: {} записей от ревизии {}",
                    items.len(),
                    session.doc.current_id()
                ),
            )
        }
        "diff_revs" => {
            let a: DiffRevsArgs = parse(args)?;
            let d = diff_revs(&session.doc, a.a, a.b)
                .map_err(|e| ToolError::new("NOT_FOUND", e.to_string()))?;
            let data = json!({
                "a": a.a, "b": a.b,
                "iou": round(d.iou, 4),
                "volume_a_mm3": round(d.volume_a_mm3, 2),
                "volume_b_mm3": round(d.volume_b_mm3, 2),
                "volume_delta_mm3": round(d.volume_delta_mm3, 2),
                "mean_surface_mm": round(d.mean_surface_mm, 3),
                "p95_surface_mm": round(d.p95_surface_mm, 3),
                "max_surface_mm": round(d.max_surface_mm, 3),
                "changed_blocks": d.changed_blocks,
                "changed_bounds_mm": aabb_json(d.changed_bounds_mm, 2),
            });
            let summary = format!(
                "ревизии {} → {}: IoU {:.3}, Δобъёма {:+.1} мм³, поверхность A→B: среднее {:.2} мм, p95 {:.2} мм",
                a.a, a.b, d.iou, d.volume_delta_mm3, d.mean_surface_mm, d.p95_surface_mm
            );
            observed(data, summary)
        }
        "probe" => {
            let a: ProbeArgs = parse(args)?;
            let p = vec3(a.point);
            let r = m::probe(session.doc.grid(), p);
            let data = json!({
                "point": v3_json(p, 2),
                "inside": r.inside,
                "phi_mm": round(r.phi_mm, 3),
                "far": r.far,
                "region": session.doc.grid().regions.get(r.region as usize).map(|x| x.name.clone()).unwrap_or_default(),
                "locked": r.locked,
            });
            let summary = format!(
                "точка {}: {}, φ = {:.2} мм{}{}{}",
                fmt3(p),
                if r.inside {
                    "внутри"
                } else {
                    "снаружи"
                },
                r.phi_mm,
                if r.far {
                    " (вне полосы, оценка)"
                } else {
                    ""
                },
                if r.region != 0 {
                    format!(", регион «{}»", data["region"].as_str().unwrap_or(""))
                } else {
                    String::new()
                },
                if r.locked { ", заперто" } else { "" }
            );
            observed(data, summary)
        }
        "raycast" => {
            let a: RaycastArgs = parse(args)?;
            let mode = match a.mode.as_deref().unwrap_or("first") {
                "first" => m::RayMode::First,
                "last" => m::RayMode::Last,
                "all" => m::RayMode::All,
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!("mode должен быть first, last или all, получено «{other}»"),
                    ));
                }
            };
            let hits = m::raycast(
                session.doc.grid(),
                vec3(a.origin),
                vec3(a.dir),
                a.max_mm.unwrap_or(0.0),
                mode,
            );
            let total = hits.len();
            let items: Vec<Value> = hits
                .iter()
                .take(20)
                .map(|h| {
                    json!({
                        "t_mm": round(h.t_mm, 3),
                        "point": v3_json(h.point, 2),
                        "normal": v3_json(h.normal, 3),
                        "region": session.doc.grid().regions.get(h.region as usize).map(|x| x.name.clone()).unwrap_or_default(),
                        "entering": h.entering,
                    })
                })
                .collect();
            let data = json!({"count": total, "truncated": total > 20, "hits": items});
            let summary = if total == 0 {
                "луч не попал в поверхность".to_string()
            } else {
                format!(
                    "луч: {} пересечен{}: первое t = {:.2} мм, точка {}, {}",
                    total,
                    if total == 1 { "ие" } else { "ий" },
                    hits[0].t_mm,
                    fmt3(hits[0].point),
                    if hits[0].entering {
                        "вход"
                    } else {
                        "выход"
                    }
                )
            };
            observed(data, summary)
        }
        "project" => {
            let a: ProjectArgs = parse(args)?;
            let p = vec3(a.point);
            let index = session.doc.surface_index();
            let r = m::project_indexed(session.doc.grid(), &index, p)
                .ok_or_else(|| ToolError::new("INVALID_STATE", "модель пуста"))?;
            let data = json!({
                "closest": v3_json(r.closest, 3),
                "distance_mm": round(r.distance_mm, 3),
                "normal": v3_json(r.normal, 4),
                "region": session.doc.grid().regions.get(r.region as usize).map(|x| x.name.clone()).unwrap_or_default(),
            });
            observed(
                data,
                format!(
                    "ближайшая точка поверхности {}, расстояние {:.2} мм",
                    fmt3(r.closest),
                    r.distance_mm
                ),
            )
        }
        "slice" => {
            let a: SliceArgs = parse(args)?;
            let origin = a.plane_origin.map(vec3).unwrap_or(Vec3::ZERO);
            let normal = a.plane_normal.map(vec3).unwrap_or(Vec3::Z);
            let want = a.want.as_deref().unwrap_or("png");
            let (want_png, want_svg) = match want {
                "png" => (true, false),
                "svg" => (false, true),
                "both" => (true, true),
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!("want должен быть png, svg или both, получено «{other}»"),
                    ));
                }
            };
            let mut spec = m::SliceSpec::new(origin, normal);
            spec.extent_mm = a.extent_mm;
            spec.px_per_mm = a.px_per_mm.unwrap_or(4.0).clamp(0.25, 32.0);
            spec.want_png = want_png;
            spec.want_svg = want_svg;
            let res = m::slice(session.doc.grid(), &spec)
                .map_err(|e| ToolError::new("INVALID_ARGS", e.to_string()))?;
            let mut png_path: Option<String> = None;
            let mut svg_path: Option<String> = None;
            if let Some(bytes) = &res.png {
                png_path = Some(session.save_artifact("png", bytes)?);
            }
            if let Some(text) = &res.svg {
                svg_path = Some(session.save_artifact("svg", text.as_bytes())?);
            }
            let loops: Vec<Value> = res
                .loops
                .iter()
                .take(20)
                .map(|l| {
                    json!({
                        "area_mm2": round(l.area_mm2, 2),
                        "perimeter_mm": round(l.perimeter_mm, 2),
                        "holes": l.holes,
                    })
                })
                .collect();
            let mut data = json!({
                "area_mm2": round(res.area_mm2, 2),
                "perimeter_mm": round(res.perimeter_mm, 2),
                "loops": loops,
                "loops_total": res.loops.len(),
                "hole_count": res.hole_count,
                "bounds_mm": aabb_json(res.bounds_mm, 2),
                "view_mm": round(res.view.side_mm, 2),
            });
            if let Some(p) = &png_path {
                data["png_path"] = json!(p);
            }
            if let Some(p) = &svg_path {
                data["svg_path"] = json!(p);
            }
            if let Some((w, h)) = res.image_px {
                data["image_px"] = json!([w, h]);
            }
            let files = match (&png_path, &svg_path) {
                (Some(p), Some(s)) => format!(", файлы: {p}, {s}"),
                (Some(p), None) => format!(", файл: {p}"),
                (None, Some(s)) => format!(", файл: {s}"),
                (None, None) => String::new(),
            };
            let summary = format!(
                "срез: площадь {:.1} мм², периметр {:.1} мм, контуров {}{}{}",
                res.area_mm2,
                res.perimeter_mm,
                res.loops.len(),
                if res.hole_count > 0 {
                    format!(" (+{} дыр)", res.hole_count)
                } else {
                    String::new()
                },
                files
            );
            observed(data, summary)
        }
        "mass_props" => {
            let _: EmptyArgs = parse(args)?;
            let mp = session.doc.mass_props();
            let [ixx, iyy, izz, ixy, ixz, iyz] = mp.inertia;
            let data = json!({
                "volume_mm3": round(mp.volume_mm3, 2),
                "surface_area_mm2": round(mp.surface_area_mm2, 2),
                "centroid": v3_json(mp.centroid, 3),
                "bounds": aabb_json(mp.bounds, 3),
                "inertia": [round(ixx, 1), round(iyy, 1), round(izz, 1), round(ixy, 1), round(ixz, 1), round(iyz, 1)],
                "triangles": mp.triangles,
            });
            let summary = format!(
                "объём {:.1} мм³, площадь {:.1} мм², центр {}, габарит {}",
                mp.volume_mm3,
                mp.surface_area_mm2,
                fmt3(mp.centroid),
                mp.bounds
                    .map(|b| format!("{}..{}", fmt3(b.min), fmt3(b.max)))
                    .unwrap_or_else(|| "нет".into())
            );
            observed(data, summary)
        }
        "thickness_at" => {
            let a: ThicknessAtArgs = parse(args)?;
            let dirs: Option<Vec<Vec3>> = a
                .dirs
                .as_ref()
                .map(|v| v.iter().map(|&p| vec3(p)).collect());
            let index = session.doc.surface_index();
            let r = m::thickness_at_indexed(
                session.doc.grid(),
                &index,
                vec3(a.point),
                dirs.as_deref(),
            )
            .ok_or_else(|| ToolError::new("INVALID_STATE", "не удалось измерить толщину в этой точке (модель пуста или луч не дошёл до противоположной стороны)"))?;
            let data = json!({
                "thickness_mm": round(r.thickness_mm, 3),
                "samples": r.samples,
                "confidence": round(r.confidence, 2),
            });
            observed(
                data,
                format!(
                    "толщина {:.2} мм (лучей {}, уверенность {:.0}%)",
                    r.thickness_mm,
                    r.samples,
                    r.confidence * 100.0
                ),
            )
        }
        "thickness_report" => {
            let a: ThicknessReportArgs = parse(args)?;
            let min_mm = a.min_mm.unwrap_or(1.0);
            let r = match &a.selector {
                None => session.doc.thickness_report(min_mm, a.samples),
                Some(s) => {
                    let grid = session.doc.grid();
                    let sel = s.resolve(grid)?;
                    let mesh = session.doc.mesh();
                    let index = session.doc.surface_index();
                    m::thickness_report_with_mesh(
                        grid,
                        &mesh,
                        &index,
                        Some(&sel),
                        min_mm,
                        a.samples,
                    )
                }
            };
            let data = json!({
                "min_mm": round(r.min_mm, 3),
                "p05_mm": round(r.p05_mm, 3),
                "median_mm": round(r.median_mm, 3),
                "max_mm": round(r.max_mm, 3),
                "below_min_cells": r.below_min_cells,
                "min_threshold_mm": round(min_mm, 3),
                "samples": r.samples,
            });
            let summary = format!(
                "толщина: min {:.2}, p05 {:.2}, медиана {:.2}, max {:.2} мм; тоньше {:.1} мм: {} из {} проб",
                r.min_mm, r.p05_mm, r.median_mm, r.max_mm, min_mm, r.below_min_cells, r.samples
            );
            observed(data, summary)
        }
        "components" => {
            let _: EmptyArgs = parse(args)?;
            let grid = session.doc.grid();
            let comps = session.doc.components();
            let total = comps.len();
            let items: Vec<Value> = comps
                .iter()
                .take(20)
                .map(|c| {
                    json!({
                        "id": c.id,
                        "volume_mm3": round(c.volume_mm3, 1),
                        "centroid": v3_json(c.centroid, 2),
                        "bounds": aabb_json(Some(c.bounds), 2),
                        "region": grid.regions.get(c.region as usize).map(|x| x.name.clone()).unwrap_or_default(),
                    })
                })
                .collect();
            let data = json!({"count": total, "truncated": total > 20, "items": items});
            let summary = if total == 0 {
                "модель пуста: компонентов нет".to_string()
            } else {
                format!(
                    "компонентов: {}; крупнейший — {:.1} мм³, центр {}, регион «{}»",
                    total,
                    comps[0].volume_mm3,
                    fmt3(comps[0].centroid),
                    grid.regions
                        .get(comps[0].region as usize)
                        .map(|x| x.name.as_str())
                        .unwrap_or("")
                )
            };
            observed(data, summary)
        }
        "symmetry_error" => {
            let a: SymmetryArgs = parse(args)?;
            if a.axis > 2 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "axis должен быть 0, 1 или 2",
                ));
            }
            let r = session.doc.symmetry(a.axis as usize);
            let data = json!({
                "axis": a.axis,
                "iou": round(r.iou, 4),
                "mean_mm": round(r.mean_mm, 3),
                "p95_mm": round(r.p95_mm, 3),
                "volume_asym_mm3": round(r.volume_asym_mm3, 1),
                "band_points": r.band_points,
            });
            observed(
                data,
                format!(
                    "симметрия по оси {}: IoU {:.3}, среднее отклонение {:.2} мм, p95 {:.2} мм, несимметричный объём {:.1} мм³",
                    a.axis, r.iou, r.mean_mm, r.p95_mm, r.volume_asym_mm3
                ),
            )
        }
        "criteria_set" => {
            let a: CriteriaSetArgs = parse(args)?;
            if a.items.len() > 40 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "не больше 40 критериев за раз",
                ));
            }
            let n = criteria_set(&mut session.doc, a.items);
            let names: Vec<String> = session
                .doc
                .criteria
                .iter()
                .map(|c| c.name.clone())
                .collect();
            observed(
                json!({"count": n, "names": names}),
                format!("установлено критериев: {n} ({})", names.join(", ")),
            )
        }
        "criteria_check" => {
            let _: EmptyArgs = parse(args)?;
            let res = criteria_check(&session.doc);
            let total = res.len();
            let passed = res.iter().filter(|r| r.pass).count();
            let items: Vec<Value> = res.iter().take(40).map(check_result_json).collect();
            let failed: Vec<String> = res
                .iter()
                .filter(|r| !r.pass)
                .map(|r| r.name.clone())
                .collect();
            let data =
                json!({"pass": passed == total, "passed": passed, "total": total, "items": items});
            let summary = if total == 0 {
                "критерии не заданы (criteria_set)".to_string()
            } else if failed.is_empty() {
                format!("все критерии пройдены: {passed} из {total}")
            } else {
                format!(
                    "пройдено {passed} из {total}; не пройдены: {}",
                    failed.join(", ")
                )
            };
            observed(data, summary)
        }
        "add_primitive" => {
            let a: AddPrimitiveArgs = parse(args)?;
            let mut g = session.doc.grid().clone();
            let center = || -> Result<Vec3, ToolError> {
                a.center
                    .map(vec3)
                    .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен center для этой фигуры"))
            };
            let (prim, what) = match a.kind.as_str() {
                "sphere" => {
                    let r = a
                        .radius_mm
                        .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен radius_mm"))?;
                    (
                        Primitive::sphere(center()?, r),
                        format!("сфера r={r} мм в {}", fmt3(center()?)),
                    )
                }
                "ellipsoid" => {
                    let r = a
                        .radii_mm
                        .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен radii_mm"))?;
                    let c = center()?;
                    let (prim, rot_note) = match a.rot_deg {
                        Some(rot) if rot != [0.0; 3] => (
                            Primitive::ellipsoid_rotated(c, vec3(r), vec3(rot)),
                            format!(", поворот ({:.0},{:.0},{:.0})°", rot[0], rot[1], rot[2]),
                        ),
                        _ => (Primitive::ellipsoid(c, vec3(r)), String::new()),
                    };
                    (
                        prim,
                        format!(
                            "эллипсоид ({:.1},{:.1},{:.1}) мм в {}{rot_note}",
                            r[0],
                            r[1],
                            r[2],
                            fmt3(c)
                        ),
                    )
                }
                "box" => {
                    let h = a
                        .half_extents_mm
                        .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен half_extents_mm"))?;
                    let c = center()?;
                    let round = a.round_mm.unwrap_or(0.0);
                    if !round.is_finite() || round < 0.0 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "round_mm должен быть конечным и >= 0",
                        ));
                    }
                    let he = vec3(h);
                    let round = round.min(he.min_element().max(0.0));
                    let rot = match a.rot_deg {
                        Some(r) if r != [0.0; 3] => Some(vec3(r)),
                        _ => None,
                    };
                    let prim = Primitive::box_rounded(c, he, round, rot.unwrap_or(Vec3::ZERO));
                    let mut rot_note = String::new();
                    if let Some(r) = rot {
                        rot_note += &format!(", поворот ({:.0},{:.0},{:.0})°", r.x, r.y, r.z);
                    }
                    if round > 0.0 {
                        rot_note += &format!(", скругление {round:.1} мм");
                    }
                    (
                        prim,
                        format!(
                            "коробка half=({:.1},{:.1},{:.1}) мм в {}{rot_note}",
                            h[0],
                            h[1],
                            h[2],
                            fmt3(c)
                        ),
                    )
                }
                "torus" => {
                    let big = a.major_radius_mm.ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен major_radius_mm (радиус кольца)")
                    })?;
                    let small = a.minor_radius_mm.ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен minor_radius_mm (радиус трубки)")
                    })?;
                    if !big.is_finite() || !small.is_finite() || small <= 0.0 || big <= small {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "для тора нужны 0 < minor_radius_mm < major_radius_mm",
                        ));
                    }
                    let c = center()?;
                    let axis = a.axis.map(vec3).unwrap_or(Vec3::Z);
                    let an = axis.try_normalize().unwrap_or(Vec3::Z);
                    (
                        Primitive::torus(c, big, small, an),
                        format!("тор R={big} r={small} мм в {}, ось {}", fmt3(c), fmt3(an)),
                    )
                }
                "capsule" => {
                    let r = a
                        .radius_mm
                        .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен radius_mm"))?;
                    let pa =
                        a.a.map(vec3)
                            .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен a"))?;
                    let pb =
                        a.b.map(vec3)
                            .ok_or_else(|| ToolError::new("INVALID_ARGS", "нужен b"))?;
                    (
                        Primitive::capsule(pa, pb, r),
                        format!("капсула r={r} мм {}→{}", fmt3(pa), fmt3(pb)),
                    )
                }
                "prism" => {
                    let c = center()?;
                    let verts = a.vertices_mm.clone().ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен vertices_mm [[x, z], ...] для призмы")
                    })?;
                    if verts.len() < 3 || verts.len() > 16 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            format!("vertices_mm: от 3 до 16 вершин, получено {}", verts.len()),
                        ));
                    }
                    if verts.iter().any(|v| !v[0].is_finite() || !v[1].is_finite()) {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "vertices_mm: координаты должны быть конечными числами",
                        ));
                    }
                    let hd = a.half_depth_mm.ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен half_depth_mm для призмы")
                    })?;
                    if !hd.is_finite() || hd <= 0.0 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "half_depth_mm должен быть конечным и > 0",
                        ));
                    }
                    // Convexity: consecutive edge turns keep one sign; non-zero area.
                    let n = verts.len();
                    let mut sign = 0.0f32;
                    let mut area2 = 0.0f32;
                    for i in 0..n {
                        let p0 = verts[i];
                        let p1 = verts[(i + 1) % n];
                        let p2 = verts[(i + 2) % n];
                        let ex = p1[0] - p0[0];
                        let ez = p1[1] - p0[1];
                        let fx = p2[0] - p1[0];
                        let fz = p2[1] - p1[1];
                        area2 += p0[0] * p1[1] - p1[0] * p0[1];
                        let cr = ex * fz - ez * fx;
                        if cr.abs() < 1e-6 {
                            continue;
                        }
                        let s = cr.signum();
                        if sign == 0.0 {
                            sign = s;
                        } else if s != sign {
                            return Err(ToolError::new(
                                "INVALID_ARGS",
                                "vertices_mm: многоугольник призмы должен быть выпуклым",
                            ));
                        }
                    }
                    if sign == 0.0 || area2.abs() < 1e-6 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "vertices_mm: вырожденный многоугольник",
                        ));
                    }
                    (
                        Primitive::prism(c, verts, hd),
                        format!(
                            "призма ({} вершин, глубина {:.1} мм) в {}",
                            n,
                            2.0 * hd,
                            fmt3(c)
                        ),
                    )
                }
                "cone" => {
                    let r = a.radius_mm.ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен radius_mm для конуса")
                    })?;
                    if !r.is_finite() || r <= 0.0 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "radius_mm конуса должен быть конечным и > 0",
                        ));
                    }
                    let base = a.base.map(vec3).ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен base [x, y, z] для конуса")
                    })?;
                    let apex = a.apex.map(vec3).ok_or_else(|| {
                        ToolError::new("INVALID_ARGS", "нужен apex [x, y, z] для конуса")
                    })?;
                    if !base.is_finite() || !apex.is_finite() {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "base и apex конуса должны быть конечными",
                        ));
                    }
                    let len = (apex - base).length();
                    if len < 1e-3 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "base и apex конуса совпадают: нужна ненулевая высота",
                        ));
                    }
                    (
                        Primitive::cone(base, apex, r),
                        format!(
                            "конус r={r:.2} мм {}→{} (h={len:.1})",
                            fmt3(base),
                            fmt3(apex)
                        ),
                    )
                }
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!(
                            "kind должен быть sphere, ellipsoid, box, capsule, torus, prism или cone, получено «{other}»"
                        ),
                    ));
                }
            };
            let combine = match a.combine.as_deref().unwrap_or("union") {
                "union" => Combine::Union,
                "smooth_union" => Combine::SmoothUnion,
                "subtract" => Combine::Subtract,
                "intersect" => Combine::Intersect,
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!(
                            "combine должен быть union, smooth_union, subtract или intersect, получено «{other}»"
                        ),
                    ));
                }
            };
            let region_id: u16 = match &a.region {
                Some(name) => {
                    if name.trim().is_empty() || name.len() > 40 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "имя региона: 1..40 символов",
                        ));
                    }
                    g.ensure_region(name, None)
                }
                None => 0,
            };
            let blend = a.blend_mm.unwrap_or(0.0);
            let stats = g.combine_primitive(&prim, combine, blend, region_id);
            let combine_name = match combine {
                Combine::Union => "union",
                Combine::SmoothUnion => "smooth_union",
                Combine::Subtract => "subtract",
                Combine::Intersect => "intersect",
            };
            let data = json!({
                "kind": a.kind, "combine": combine_name,
                "band_blocks": stats.band_blocks, "solid_blocks": stats.solid_blocks,
                "changed_blocks": stats.changed_blocks, "cells_evaluated": stats.cells_evaluated,
                "cells_pruned": stats.cells_pruned,
                "cells_changed": 0u64, "locked_skipped": 0u64,
            });
            let summary = format!(
                "{what}: {combine_name}{}",
                if matches!(combine, Combine::SmoothUnion | Combine::Subtract) && blend > 0.0 {
                    format!(", сглаживание {blend} мм")
                } else {
                    String::new()
                }
            );
            edited("add_primitive", g, data, summary)
        }
        "inflate" => {
            let a: InflateArgs = parse(args)?;
            let mut g = session.doc.grid().clone();
            let sel = a.selector.resolve(&g)?;
            let falloff = a.falloff_mm.unwrap_or(0.0);
            let st = g.inflate(&sel, a.amount_mm, falloff).map_err(map_sdf_err)?;
            let roi = st.roi_blocks;
            let summary = format!(
                "свеллинг {:+.2} мм (falloff {:.2} мм), блоков в ROI {roi}{}",
                a.amount_mm,
                falloff,
                lock_note(&st)
            );
            edited("inflate", g, edit_stats_json(&st), summary)
        }
        "smooth" => {
            let a: SmoothArgs = parse(args)?;
            let mut g = session.doc.grid().clone();
            let sel = a.selector.resolve(&g)?;
            let strength = a.strength.unwrap_or(0.35);
            let iter = a.iterations.unwrap_or(2).clamp(1, 10);
            let falloff = a.falloff_mm.unwrap_or(0.0);
            let st = g
                .smooth(&sel, falloff, strength, iter)
                .map_err(map_sdf_err)?;
            let summary = format!(
                "сглаживание: сила {:.2}, итераций {iter}{}",
                strength,
                lock_note(&st)
            );
            edited("smooth", g, edit_stats_json(&st), summary)
        }
        "stroke" => {
            let a: StrokeArgs = parse(args)?;
            if a.path.is_empty() {
                return Err(ToolError::new("INVALID_ARGS", "path не должен быть пустым"));
            }
            if a.path.len() > 64 {
                return Err(ToolError::new("INVALID_ARGS", "path: не больше 64 точек"));
            }
            let kind = match a.kind.as_str() {
                "inflate" => StrokeKind::Inflate,
                "crease" => StrokeKind::Crease,
                "pinch" => StrokeKind::Pinch,
                "flatten" => StrokeKind::Flatten,
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!(
                            "kind штриха должен быть inflate, crease, pinch или flatten, получено «{other}»"
                        ),
                    ));
                }
            };
            let mut g = session.doc.grid().clone();
            let path: Vec<Vec3> = a.path.iter().map(|&p| vec3(p)).collect();
            let st = g
                .stroke(kind, &path, a.radius_mm, a.amount_mm)
                .map_err(map_sdf_err)?;
            let summary = format!(
                "штрих «{}»: радиус {:.2} мм, амплитуда {:.2} мм, точек {}",
                a.kind,
                a.radius_mm,
                a.amount_mm,
                path.len()
            );
            edited("stroke", g, edit_stats_json(&st), summary)
        }
        "grab" => {
            let a: GrabArgs = parse(args)?;
            let mut g = session.doc.grid().clone();
            let sel = a.selector.resolve(&g)?;
            let from = vec3(a.from);
            let to = vec3(a.to);
            let st = g.grab(&sel, from, to, a.falloff_mm).map_err(map_sdf_err)?;
            let summary = format!(
                "захват {} → {}, falloff {:.2} мм{}",
                fmt3(from),
                fmt3(to),
                a.falloff_mm,
                lock_note(&st)
            );
            edited("grab", g, edit_stats_json(&st), summary)
        }
        "warp" => {
            let a: WarpArgs = parse(args)?;
            let mut g = session.doc.grid().clone();
            let sel = a.selector.resolve(&g)?;
            let pivot = a.pivot.map(vec3).unwrap_or(Vec3::ZERO);
            let translate = a.translate_mm.map(vec3).unwrap_or(Vec3::ZERO);
            let rotate = a.rotate_deg.map(vec3).unwrap_or(Vec3::ZERO);
            let scale = a.scale.unwrap_or(1.0);
            if !scale.is_finite() || scale <= 0.0 {
                return Err(ToolError::new("INVALID_ARGS", "scale должен быть > 0"));
            }
            let falloff = a.falloff_mm.unwrap_or(0.0);
            let st = g
                .warp(&sel, pivot, translate, rotate, scale, falloff)
                .map_err(map_sdf_err)?;
            let summary = format!(
                "варп: сдвиг {}, поворот ({:.0},{:.0},{:.0})°, масштаб {:.3} около {}{}",
                fmt3(translate),
                rotate.x,
                rotate.y,
                rotate.z,
                scale,
                fmt3(pivot),
                lock_note(&st)
            );
            edited("warp", g, edit_stats_json(&st), summary)
        }
        "deform" => {
            let a: DeformArgs = parse(args)?;
            let kind = match a.kind.as_str() {
                "bend" => DeformKind::Bend,
                "twist" => DeformKind::Twist,
                "taper" => DeformKind::Taper,
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!(
                            "kind деформации должен быть bend, twist или taper, получено «{other}»"
                        ),
                    ));
                }
            };
            let mut g = session.doc.grid().clone();
            let sel = a.selector.resolve(&g)?;
            let axis = vec3(a.axis);
            if axis.length_squared() < 1e-12 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "axis не должен быть нулевым",
                ));
            }
            let st = g
                .deform(kind, &sel, axis, a.amount, a.falloff_mm.unwrap_or(0.0))
                .map_err(map_sdf_err)?;
            let summary = format!(
                "деформация «{}»: ось {}, амплитуда {:.4}{}",
                a.kind,
                fmt3(axis),
                a.amount,
                lock_note(&st)
            );
            edited("deform", g, edit_stats_json(&st), summary)
        }
        "symmetrize" => {
            let a: SymmetrizeArgs = parse(args)?;
            if a.axis > 2 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "axis должен быть 0, 1 или 2",
                ));
            }
            let keep = a.keep.unwrap_or(1);
            if !(-1..=1).contains(&keep) {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "keep должен быть -1, 0 или 1",
                ));
            }
            let mut g = session.doc.grid().clone();
            let st = g.symmetrize(a.axis as usize, keep).map_err(map_sdf_err)?;
            let what = match keep {
                1 => "зеркалирую положительную половину",
                -1 => "зеркалирую отрицательную половину",
                _ => "объединяю половины",
            };
            let summary = format!(
                "симметрия по оси {}: {what}, блоков в ROI {}",
                a.axis, st.roi_blocks
            );
            edited("symmetrize", g, edit_stats_json(&st), summary)
        }
        "assign_region" => {
            let a: AssignRegionArgs = parse(args)?;
            if a.name.trim().is_empty() || a.name.len() > 40 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "имя региона: 1..40 символов",
                ));
            }
            let mut g = session.doc.grid().clone();
            let sel = a.selector.resolve(&g)?;
            let parent = match &a.parent {
                Some(p) => Some(
                    g.region_by_name(p)
                        .ok_or_else(|| {
                            ToolError::new("NOT_FOUND", format!("регион «{p}» не найден"))
                        })?
                        .id,
                ),
                None => None,
            };
            let n = g
                .assign_region(&sel, &a.name, parent)
                .map_err(map_sdf_err)?;
            let data = json!({"name": a.name, "cells_labelled": n, "cells_changed": n, "locked_skipped": 0u64});
            let summary = format!(
                "регион «{}»: помечено ячеек {n}{}",
                a.name,
                a.parent
                    .as_ref()
                    .map(|p| format!(" (родитель «{p}»)"))
                    .unwrap_or_default()
            );
            edited("assign_region", g, data, summary)
        }
        "lock_region" => {
            let a: LockRegionArgs = parse(args)?;
            let mut g = session.doc.grid().clone();
            g.lock_region(&a.name, a.locked).map_err(map_sdf_err)?;
            let data = json!({"name": a.name, "locked": a.locked, "cells_changed": 0u64, "locked_skipped": 0u64});
            let summary = format!(
                "регион «{}» {}",
                a.name,
                if a.locked {
                    "заперт"
                } else {
                    "отперт"
                }
            );
            edited("lock_region", g, data, summary)
        }
        "rollback" => {
            let a: RollbackArgs = parse(args)?;
            let target = session
                .doc
                .revision(a.rev)
                .map_err(|e| ToolError::new("NOT_FOUND", e.to_string()))?;
            let grid = target.grid.clone();
            let summary = format!("откат к ревизии {}", a.rev);
            let data = json!({"rollback_to": a.rev, "cells_changed": 0u64, "locked_skipped": 0u64});
            edited("rollback", grid, data, summary)
        }
        "ref_add" => {
            let a: RefAddArgs = parse(args)?;
            if a.view.trim().is_empty() || a.view.len() > 40 {
                return Err(ToolError::new("INVALID_ARGS", "view: 1..40 символов"));
            }
            let path = std::path::Path::new(&a.image_path);
            let mask =
                refs::load_mask(path).map_err(|e| ToolError::new("INVALID_ARGS", e.to_string()))?;
            let (w, h) = (mask.width, mask.height);
            let stats = refs::MaskStats::of(&mask);
            let rect = refs::WorldRect {
                origin: vec3(a.world_rect_mm.origin),
                u_mm: vec3(a.world_rect_mm.u_mm),
                v_mm: vec3(a.world_rect_mm.v_mm),
            };
            if rect.u_mm.length() < 1e-3 || rect.v_mm.length() < 1e-3 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "u_mm и v_mm должны быть ненулевыми",
                ));
            }
            let id = session
                .doc
                .refs
                .add(&a.view, rect, &a.image_path, mask.clone());
            // Keep the RGB pixels too: the textured render projects them onto the surface.
            if let Ok((rw, rh, rgb)) = refs::load_rgb(path)
                && rw == w
                && rh == h
            {
                session.doc.refs.set_rgb(id, rgb);
            }
            let png_path = session.save_artifact("png", &refs::mask_to_png(&mask))?;
            let data = json!({
                "ref_id": id,
                "view": a.view,
                "width": w,
                "height": h,
                "foreground_frac": round(stats.foreground_frac, 3),
                "bbox_px": stats.bbox_px.map(|b| json!(b)),
                "pixel_mm": [round(rect.u_mm.length() / w as f32, 4), round(rect.v_mm.length() / h as f32, 4)],
                "silhouette_png": png_path,
            });
            let summary = format!(
                "референс #{id} «{}»: {w}×{h} px, силуэт занимает {:.1}% кадра, PNG: {png_path}",
                a.view,
                stats.foreground_frac * 100.0
            );
            observed(data, summary)
        }
        "ref_add_mask" => {
            let a: RefAddMaskArgs = parse(args)?;
            if a.region.trim().is_empty() || a.region.len() > 40 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "имя региона маски: 1..40 символов",
                ));
            }
            let (ref_id, view, rw, rh) = {
                let r = resolve_ref_by(&session.doc, a.ref_id, a.view.as_deref())?;
                (r.id, r.view.clone(), r.width, r.height)
            };
            let mask = refs::load_mask(std::path::Path::new(&a.image_path))
                .map_err(|e| ToolError::new("INVALID_ARGS", e.to_string()))?;
            if mask.width != rw || mask.height != rh {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    format!(
                        "размер маски {}×{} не совпадает с референсом #{ref_id} ({rw}×{rh})",
                        mask.width, mask.height
                    ),
                ));
            }
            let stats = refs::MaskStats::of(&mask);
            let count = session
                .doc
                .refs
                .set_feature_mask(ref_id, &a.region, mask.clone())
                .ok_or_else(|| {
                    ToolError::new(
                        "INVALID_ARGS",
                        format!("референс #{ref_id} не найден или на нём уже 16 масок фич"),
                    )
                })?;
            let png = session.save_artifact("png", &refs::mask_to_png(&mask))?;
            let data = json!({
                "ref_id": ref_id,
                "view": view,
                "region": a.region,
                "width": mask.width,
                "height": mask.height,
                "foreground_frac": round(stats.foreground_frac, 3),
                "bbox_px": stats.bbox_px.map(|b| json!(b)),
                "masks": count,
                "mask_png": png,
            });
            let summary = format!(
                "маска фичи «{}» на референсе #{ref_id} «{view}»: {}×{} px, {:.1}% кадра, масок на референсе {count}",
                a.region,
                mask.width,
                mask.height,
                stats.foreground_frac * 100.0
            );
            observed(data, summary)
        }
        "ref_landmarks" => {
            let a: RefLandmarksArgs = parse(args)?;
            let (w, h, rect, view) = {
                let r = session.doc.refs.get(a.ref_id).ok_or_else(|| {
                    ToolError::new("NOT_FOUND", format!("референс {} не найден", a.ref_id))
                })?;
                (r.width as f32, r.height as f32, r.rect, r.view.clone())
            };
            if a.landmarks.is_empty() || a.landmarks.len() > 50 {
                return Err(ToolError::new("INVALID_ARGS", "landmarks: 1..=50"));
            }
            let grid = session.doc.grid().clone();
            let mut parsed: Vec<(refs::Landmark, Value)> = Vec::with_capacity(a.landmarks.len());
            for l in &a.landmarks {
                if l.name.trim().is_empty() || l.name.len() > 40 {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        "имя лендмарка: 1..40 символов",
                    ));
                }
                let [px, py] = l.pixel;
                if !px.is_finite() || !py.is_finite() || px < 0.0 || py < 0.0 || px > w || py > h {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!(
                            "лендмарк «{}» вне изображения: pixel [{px}, {py}] при размере {w}×{h}",
                            l.name
                        ),
                    ));
                }
                let mut anchor = refs::LandmarkAnchor::Centroid;
                let mut dir = None;
                if let Some(region) = &l.region {
                    if region.trim().is_empty() || region.len() > 40 {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "имя региона лендмарка: 1..40 символов",
                        ));
                    }
                    if grid.region_by_name(region).is_none() {
                        return Err(ToolError::new(
                            "NOT_FOUND",
                            format!(
                                "регион «{region}» не найден: сначала assign_region или add_primitive с region"
                            ),
                        ));
                    }
                    match l.anchor.as_deref() {
                        None | Some("centroid") => {}
                        Some("extreme") => anchor = refs::LandmarkAnchor::Extreme,
                        Some(other) => {
                            return Err(ToolError::new(
                                "INVALID_ARGS",
                                format!(
                                    "anchor должен быть centroid или extreme, получено «{other}»"
                                ),
                            ));
                        }
                    }
                    if anchor == refs::LandmarkAnchor::Extreme {
                        let d = l.dir.ok_or_else(|| {
                            ToolError::new(
                                "INVALID_ARGS",
                                format!(
                                    "лендмарк «{}»: для anchor extreme нужен dir [x, y, z]",
                                    l.name
                                ),
                            )
                        })?;
                        let v = vec3(d);
                        if !v.is_finite() || v.length() < 1e-6 {
                            return Err(ToolError::new(
                                "INVALID_ARGS",
                                format!(
                                    "лендмарк «{}»: dir должен быть ненулевым конечным вектором",
                                    l.name
                                ),
                            ));
                        }
                        dir = Some(v);
                    }
                } else if l.anchor.is_some() || l.dir.is_some() {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!(
                            "лендмарк «{}»: anchor/dir задаются только вместе с region",
                            l.name
                        ),
                    ));
                }
                let world =
                    rect.origin + rect.u_mm * (l.pixel[0] / w) + rect.v_mm * (l.pixel[1] / h);
                let mut item = json!({
                    "name": l.name,
                    "pixel": [round(l.pixel[0], 2), round(l.pixel[1], 2)],
                    "world": v3_json(world, 2),
                });
                if let Some(region) = &l.region {
                    item["region"] = json!(region);
                    item["anchor"] = json!(anchor.name());
                    if let Some(d) = dir {
                        item["dir"] = v3_json(d, 2);
                    }
                }
                parsed.push((
                    refs::Landmark {
                        name: l.name.clone(),
                        pixel: l.pixel,
                        region: l.region.clone(),
                        anchor,
                        dir,
                    },
                    item,
                ));
            }
            let mut items = Vec::with_capacity(parsed.len());
            for (lm, item) in parsed {
                session.doc.refs.set_landmark(a.ref_id, lm).ok_or_else(|| {
                    ToolError::new("NOT_FOUND", format!("референс {} не найден", a.ref_id))
                })?;
                items.push(item);
            }
            let count = session
                .doc
                .refs
                .get(a.ref_id)
                .map(|r| r.landmarks.len())
                .unwrap_or(0);
            let n_region = a.landmarks.iter().filter(|l| l.region.is_some()).count();
            let reg_note = if n_region > 0 {
                format!(", из них региональных {n_region}")
            } else {
                String::new()
            };
            observed(
                json!({"ref_id": a.ref_id, "count": count, "items": items}),
                format!(
                    "лендмарки «{view}»: добавлено {}{reg_note}, всего {count}",
                    a.landmarks.len()
                ),
            )
        }
        "landmark_error" => {
            let a: LandmarkErrorArgs = parse(args)?;
            if session.doc.refs.is_empty() {
                return Err(ToolError::new(
                    "INVALID_STATE",
                    "референсов нет: сначала ref_add",
                ));
            }
            let names: Option<Vec<String>> = match (a.ref_id, &a.names) {
                (Some(id), names) => {
                    let r = session.doc.refs.get(id).ok_or_else(|| {
                        ToolError::new("NOT_FOUND", format!("референс {id} не найден"))
                    })?;
                    match names {
                        Some(ns) => Some(
                            ns.iter()
                                .filter(|n| r.landmarks.iter().any(|l| &l.name == *n))
                                .cloned()
                                .collect(),
                        ),
                        None => Some(r.landmarks.iter().map(|l| l.name.clone()).collect()),
                    }
                }
                (None, names) => names.clone(),
            };
            let index = session.doc.surface_index();
            let errs = refs::landmark_errors_indexed(
                &session.doc.refs,
                session.doc.grid(),
                &index,
                names.as_deref(),
            );
            if errs.is_empty() {
                return Err(ToolError::new(
                    "NOT_FOUND",
                    "лендмарки не найдены: сначала ref_landmarks",
                ));
            }
            let p95 = refs::p95(&errs);
            let max = errs.iter().map(|e| e.error_mm).fold(0.0f32, f32::max);
            let items: Vec<Value> = errs
                .iter()
                .take(20)
                .map(|e| {
                    let mut item = json!({
                        "name": e.name,
                        "error_mm": round(e.error_mm, 3),
                        "target": v3_json(e.target, 2),
                    });
                    if let Some(region) = &e.region {
                        item["region"] = json!(region);
                    }
                    if let Some(anchor) = e.anchor {
                        item["anchor"] = v3_json(anchor, 2);
                    }
                    item
                })
                .collect();
            let worst = errs
                .iter()
                .max_by(|a, b| a.error_mm.total_cmp(&b.error_mm))
                .map(|e| e.name.clone())
                .unwrap_or_default();
            let data = json!({
                "p95_mm": round(p95, 3),
                "max_mm": round(max, 3),
                "count": errs.len(),
                "items": items,
            });
            observed(
                data,
                format!(
                    "ошибка лендмарков: p95 {:.2} мм, max {:.2} мм ({} шт., худший — «{worst}»)",
                    p95,
                    max,
                    errs.len()
                ),
            )
        }
        "silhouette" => {
            let a: SilhouetteArgs = parse(args)?;
            let r = resolve_ref_by(&session.doc, a.ref_id, a.view.as_deref())?.clone();
            let mut step = 1usize;
            if let Some(px) = a.px {
                let px = px.clamp(16, 512) as usize;
                let long = r.width.max(r.height);
                if px < long {
                    step = long.div_ceil(px).max(1);
                }
            }
            let model = refs::model_mask(session.doc.grid(), &r, step);
            let target = refs::downsample_mask(&r.mask, step);
            let iou = refs::iou_masks(&model, &target);
            let (px_u, px_v) = r.pixel_mm();
            let chamfer = refs::chamfer_mm(&model, &target, px_u * step as f32, px_v * step as f32);
            let png = session.save_artifact("png", &refs::mask_to_png(&model))?;
            let data = json!({
                "ref_id": r.id,
                "view": r.view,
                "size_px": [model.width, model.height],
                "iou": round(iou, 4),
                "chamfer_mm": round(chamfer, 3),
                "bounds_px": model.bbox().map(|b| json!(b)),
                "foreground_frac": round(model.count() as f32 / (model.width * model.height) as f32, 3),
                "mask_png": png,
            });
            observed(
                data,
                format!(
                    "силуэт «{}»: IoU {:.3} с референсом, контур (chamfer) {:.2} мм, PNG: {png}",
                    r.view, iou, chamfer
                ),
            )
        }
        "ref_shading" => {
            let a: RefShadingArgs = parse(args)?;
            let r = resolve_ref_by(&session.doc, a.ref_id, a.view.as_deref())?.clone();
            if r.rgb.is_none() {
                return Err(ToolError::new(
                    "INVALID_STATE",
                    format!(
                        "у референса #{} нет RGB-пикселей: пересоздайте его через ref_add",
                        r.id
                    ),
                ));
            }
            let mut sel = match &a.region {
                Some(name) => r.feature_mask(name).cloned().ok_or_else(|| {
                    ToolError::new(
                        "NOT_FOUND",
                        format!(
                            "у референса #{} «{}» нет маски фичи «{name}»: сначала ref_add_mask",
                            r.id, r.view
                        ),
                    )
                })?,
                None => r.mask.clone(),
            };
            if let Some(b) = a.pixel_bbox {
                let [bx0, by0, bx1, by1] = b;
                if !(bx0.is_finite() && by0.is_finite() && bx1.is_finite() && by1.is_finite())
                    || bx1 <= bx0
                    || by1 <= by0
                {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        "pixel_bbox: нужен [x0, y0, x1, y1] с x1 > x0 и y1 > y0",
                    ));
                }
                let x0 = bx0.floor().max(0.0) as usize;
                let y0 = by0.floor().max(0.0) as usize;
                let x1 = (bx1.ceil().max(0.0) as usize).min(r.width);
                let y1 = (by1.ceil().max(0.0) as usize).min(r.height);
                if x1 <= x0 || y1 <= y0 {
                    return Err(ToolError::new("INVALID_ARGS", "pixel_bbox вне изображения"));
                }
                for y in 0..r.height {
                    for x in 0..r.width {
                        if x < x0 || x >= x1 || y < y0 || y >= y1 {
                            sel.set(x, y, false);
                        }
                    }
                }
            }
            let cols = a.cols.unwrap_or(16) as usize;
            let rep = refs::shading_report(&r, &sel, cols).ok_or_else(|| {
                ToolError::new(
                    "INVALID_ARGS",
                    "область анализа пуста: выберите region/pixel_bbox внутри силуэта",
                )
            })?;
            let mut data = json!({
                "ref_id": r.id,
                "view": r.view,
                "cols": rep.cols,
                "rows": rep.rows,
                "roi_px": rep.roi_px,
                "grid": rep.grid,
                "luma_min": round(rep.luma_min, 1),
                "luma_max": round(rep.luma_max, 1),
                "luma_mean": round(rep.luma_mean, 1),
                "contrast": round(rep.contrast, 3),
                "grad_mean": round(rep.grad_mean, 2),
                "grad_p90": round(rep.grad_p90, 2),
                "bright_dir_deg": round(rep.bright_dir_deg, 0),
                "pixels": rep.pixels,
            });
            if let Some(name) = &a.region {
                data["region"] = json!(name);
            }
            let scope = a
                .region
                .as_ref()
                .map(|n| format!(" (регион «{n}»)"))
                .unwrap_or_default();
            observed(
                data,
                format!(
                    "светотень «{}»{scope}: контраст {:.0}%, градиент {:.1} (p90 {:.1}), ярче к {:.0}°; сетка {}×{}",
                    r.view,
                    rep.contrast * 100.0,
                    rep.grad_mean,
                    rep.grad_p90,
                    rep.bright_dir_deg,
                    rep.cols,
                    rep.rows
                ),
            )
        }
        "region_mask" => {
            let a: RegionMaskArgs = parse(args)?;
            if session.doc.grid().region_by_name(&a.region).is_none() {
                return Err(ToolError::new(
                    "NOT_FOUND",
                    format!("регион «{}» не найден", a.region),
                ));
            }
            let r = resolve_ref_by(&session.doc, a.ref_id, a.view.as_deref())?.clone();
            if r.feature_mask(&a.region).is_none() {
                return Err(ToolError::new(
                    "NOT_FOUND",
                    format!(
                        "у референса #{} «{}» нет маски фичи «{}»: сначала ref_add_mask",
                        r.id, r.view, a.region
                    ),
                ));
            }
            let mut step = 1usize;
            if let Some(px) = a.px {
                let px = px.clamp(16, 512) as usize;
                let long = r.width.max(r.height);
                if px < long {
                    step = long.div_ceil(px).max(1);
                }
            }
            let m = refs::region_mask_metrics(session.doc.grid(), &r, &a.region, step).ok_or_else(
                || {
                    ToolError::new(
                        "NOT_FOUND",
                        format!("регион «{}» или маска фичи не найдены", a.region),
                    )
                },
            )?;
            let mask_png = session.save_artifact("png", &refs::mask_to_png(&m.model))?;
            let overlay_png =
                session.save_artifact("png", &refs::mask_overlay_png(&m.model, &m.target))?;
            let data = json!({
                "ref_id": r.id,
                "view": r.view,
                "region": a.region,
                "size_px": [m.width, m.height],
                "iou": round(m.iou, 4),
                "chamfer_mm": round(m.chamfer_mm, 3),
                "model_frac": round(m.model_frac, 4),
                "ref_frac": round(m.ref_frac, 4),
                "bounds_px": m.model.bbox().map(|b| json!(b)),
                "mask_png": mask_png,
                "overlay_png": overlay_png,
            });
            observed(
                data,
                format!(
                    "маска региона «{}»: IoU {:.3} с референсом, контур {:.2} мм, PNG: {overlay_png}",
                    a.region, m.iou, m.chamfer_mm
                ),
            )
        }
        "fit_to_reference" => {
            let a: FitArgs = parse(args)?;
            if session.doc.refs.is_empty() {
                return Err(ToolError::new(
                    "INVALID_STATE",
                    "референсов нет: сначала ref_add",
                ));
            }
            if let Some(id) = a.ref_id
                && session.doc.refs.get(id).is_none()
            {
                return Err(ToolError::new(
                    "NOT_FOUND",
                    format!("референс {id} не найден"),
                ));
            }
            if let Some(v) = a.view.as_deref()
                && session.doc.refs.by_view(v).is_none()
            {
                return Err(ToolError::new(
                    "NOT_FOUND",
                    format!("референс «{v}» не найден"),
                ));
            }
            let mode = match a.mode.as_deref().unwrap_or("both") {
                "both" => "both",
                "morphs" => "morphs",
                "silhouette" => "silhouette",
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!("mode должен быть both, morphs или silhouette, получено «{other}»"),
                    ));
                }
            };
            let max_iter = a.max_iter.unwrap_or(3).clamp(1, 6);
            let base = session.doc.grid().clone();
            let ref_list: Vec<refs::RefImage> = session.doc.refs.all().to_vec();
            let ref_slices: Vec<&refs::RefImage> = ref_list.iter().collect();
            let before: Vec<f32> = ref_slices
                .iter()
                .map(|r| refs::iou_model_ref(&base, r, 1))
                .collect();
            let mut working = base.clone();
            let mut evals = 0usize;
            let mut sil_iters = 0usize;
            let mut params = refs::MorphParams::identity(refs::default_pivot(&base));
            if mode != "silhouette" {
                let (best, n) = refs::fit_morphs(&base, &ref_slices, 2, 140);
                evals += n;
                params = best;
                if !best.is_identity() {
                    working = refs::apply_morph(&base, &best).map_err(map_sdf_err)?;
                }
            }
            if mode != "morphs" {
                sil_iters = refs::fit_silhouette(&mut working, &ref_slices, max_iter);
            }
            let after: Vec<f32> = ref_slices
                .iter()
                .map(|r| refs::iou_model_ref(&working, r, 1))
                .collect();
            let base_mesh = session.doc.mesh();
            let working_mesh = working.extract_mesh();
            let working_index = m::SurfaceIndex::new(&working_mesh, 4.0 * working.h);
            let disp = m::diff_grids_with(&base, &working, &base_mesh, &working_index);
            let mean = |v: &[f32]| -> f32 {
                if v.is_empty() {
                    0.0
                } else {
                    v.iter().sum::<f32>() / v.len() as f32
                }
            };
            let per_view: Vec<Value> = ref_slices
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    json!({
                        "ref_id": r.id,
                        "view": r.view,
                        "iou_before": round(before[i], 4),
                        "iou_after": round(after[i], 4),
                    })
                })
                .collect();
            let (mb, ma) = (mean(&before), mean(&after));
            let data = json!({
                "mode": mode,
                "iterations": evals + sil_iters,
                "fit": {
                    "iou_before": round(mb, 4),
                    "iou_after": round(ma, 4),
                    "per_view": per_view,
                    "displacement": {
                        "mean_mm": round(disp.mean_surface_mm, 3),
                        "p95_mm": round(disp.p95_surface_mm, 3),
                        "max_mm": round(disp.max_surface_mm, 3),
                    },
                    "morph": {
                        "translate_mm": v3_json(params.translate, 3),
                        "scale": v3_json(params.scale, 4),
                    },
                    "evals": evals,
                    "silhouette_iterations": sil_iters,
                },
                "cells_changed": 0u64,
                "locked_skipped": 0u64,
            });
            let summary = format!(
                "подгонка ({mode}): IoU {:.3} → {:.3}, смещение поверхности: среднее {:.2} мм, p95 {:.2} мм (оценок морфов {evals}, итераций силуэта {sil_iters})",
                mb, ma, disp.mean_surface_mm, disp.p95_surface_mm
            );
            edited("fit_to_reference", working, data, summary)
        }
        "render" => {
            let a: RenderArgs = parse(args)?;
            let mode = a.mode.as_deref().unwrap_or("clay");
            let size = a.size_px.unwrap_or(320).clamp(64, 768);
            if session.doc.grid().bounds_mm().is_none() {
                return Err(ToolError::new(
                    "INVALID_STATE",
                    "модель пуста: нечего рендерить",
                ));
            }
            match mode {
                "clay" | "curvature" | "styled" => {
                    let rmode = if mode == "curvature" {
                        render::RenderMode::Curvature
                    } else {
                        render::RenderMode::Clay
                    };
                    let views = a
                        .views
                        .clone()
                        .unwrap_or_else(|| vec!["front".to_string(), "iso".to_string()]);
                    if views.is_empty() || views.len() > 6 {
                        return Err(ToolError::new("INVALID_ARGS", "views: 1..=6"));
                    }
                    let mut dirs = Vec::with_capacity(views.len());
                    for v in &views {
                        let d = render::parse_view(v).ok_or_else(|| {
                            ToolError::new(
                                "INVALID_ARGS",
                                format!("неизвестный вид «{v}» (front/back/left/right/top/bottom/iso..iso4 или \"x,y,z\")"),
                            )
                        })?;
                        dirs.push(d);
                    }
                    let opts = render::RenderOptions {
                        mode: rmode,
                        size_px: size,
                        extent_mm: a.extent_mm,
                    };
                    let mut images: Vec<Value> = Vec::new();
                    for (v, d) in views.iter().zip(dirs) {
                        let img = if mode == "styled" {
                            render::render_view_styled(session.doc.grid(), d, &opts)
                        } else {
                            render::render_view(session.doc.grid(), d, &opts)
                        };
                        let path = session.save_artifact("png", &img.png)?;
                        images.push(json!({
                            "view": v,
                            "path": path,
                            "width": img.width,
                            "height": img.height,
                            "coverage": round(img.coverage, 3),
                        }));
                    }
                    let paths: Vec<String> = images
                        .iter()
                        .filter_map(|i| i["path"].as_str().map(String::from))
                        .collect();
                    observed(
                        json!({"mode": mode, "size_px": size, "images": images}),
                        format!(
                            "рендер ({mode}, {size} px): {} вид(ов) → {}",
                            images.len(),
                            paths.join(", ")
                        ),
                    )
                }
                "textured" => {
                    if session.doc.refs.is_empty() {
                        return Err(ToolError::new(
                            "INVALID_STATE",
                            "для режима textured нужен референс: сначала ref_add",
                        ));
                    }
                    let r = resolve_ref_by(&session.doc, a.ref_id, a.view.as_deref())?.clone();
                    if r.rgb.is_none() {
                        return Err(ToolError::new(
                            "INVALID_STATE",
                            format!(
                                "у референса #{} нет RGB-пикселей: пересоздайте его через ref_add",
                                r.id
                            ),
                        ));
                    }
                    // The reference frame is drawn as seen from the -normal side.
                    let dir = -r.normal();
                    let opts = render::RenderOptions {
                        mode: render::RenderMode::Clay,
                        size_px: size,
                        extent_mm: a.extent_mm,
                    };
                    let img =
                        render::render_view_textured(session.doc.grid(), dir, &opts, |p, _n| {
                            refs::projected_colour(&r, p)
                        });
                    let path = session.save_artifact("png", &img.png)?;
                    let data = json!({
                        "mode": mode,
                        "ref_id": r.id,
                        "view": r.view,
                        "size_px": size,
                        "images": [{
                            "view": r.view,
                            "path": path,
                            "width": img.width,
                            "height": img.height,
                            "coverage": round(img.coverage, 3),
                        }],
                    });
                    observed(
                        data,
                        format!(
                            "текстурный рендер (проекция референса #{} «{}», {size} px) → {path}",
                            r.id, r.view
                        ),
                    )
                }
                "deviation" => {
                    if session.doc.refs.is_empty() {
                        return Err(ToolError::new(
                            "INVALID_STATE",
                            "для режима deviation нужен референс: сначала ref_add",
                        ));
                    }
                    let r = resolve_ref_by(&session.doc, a.ref_id, a.view.as_deref())?.clone();
                    let ov = refs::deviation_overlay(session.doc.grid(), &r);
                    let path = session.save_artifact("png", &ov.png)?;
                    observed(
                        json!({
                            "mode": "deviation",
                            "ref_id": r.id,
                            "view": r.view,
                            "path": path,
                            "width": ov.width,
                            "height": ov.height,
                            "iou": round(ov.iou, 4),
                            "missing_frac": round(ov.missing_frac, 3),
                            "excess_frac": round(ov.excess_frac, 3),
                            "overlap_frac": round(ov.overlap_frac, 3),
                        }),
                        format!(
                            "отклонения от «{}»: IoU {:.3}, не хватает {:.1}% кадра, лишнее {:.1}%, PNG: {path}",
                            r.view,
                            ov.iou,
                            ov.missing_frac * 100.0,
                            ov.excess_frac * 100.0
                        ),
                    )
                }
                other => Err(ToolError::new(
                    "INVALID_ARGS",
                    format!(
                        "mode должен быть clay, curvature, styled, textured или deviation, получено «{other}»"
                    ),
                )),
            }
        }
        "export_mesh" => {
            let a: ExportMeshArgs = parse(args)?;
            let mesh = session.doc.mesh();
            if mesh.triangles.is_empty() {
                return Err(ToolError::new(
                    "INVALID_STATE",
                    "модель пуста: нечего экспортировать",
                ));
            }
            let path = PathBuf::from(&a.path);
            let fmt = a.format.clone().unwrap_or_else(|| {
                path.extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("stl")
                    .to_ascii_lowercase()
            });
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    ToolError::new("IO", format!("каталог {}: {e}", parent.display()))
                })?;
            }
            match fmt.as_str() {
                "stl" => export::write_stl_binary(&path, &mesh)
                    .map_err(|e| ToolError::new("IO", e.to_string()))?,
                "obj" => export::write_obj(&path, &mesh)
                    .map_err(|e| ToolError::new("IO", e.to_string()))?,
                "glb" => export::write_glb(&path, &mesh)
                    .map_err(|e| ToolError::new("IO", e.to_string()))?,
                other => {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        format!("формат «{other}» пока не поддерживается (есть stl, obj, glb)"),
                    ));
                }
            }
            let wt = mesh.is_watertight();
            let vol = mesh.volume();
            let tris = mesh.triangles.len();
            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let data = json!({
                "path": path.to_string_lossy().replace('\\', "/"),
                "format": fmt,
                "units": if fmt == "glb" { "m" } else { "mm" },
                "bytes": bytes,
                "triangles": tris,
                "watertight": wt,
                "volume_mm3": round(vol, 2),
            });
            observed(
                data,
                format!(
                    "экспорт {fmt}: {tris} треугольников, watertight {}, объём {:.1} мм³ → {}",
                    if wt { "да" } else { "НЕТ" },
                    vol,
                    path.display()
                ),
            )
        }
        "export_field" => {
            let a: ExportFieldArgs = parse(args)?;
            let path = PathBuf::from(&a.path);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    ToolError::new("IO", format!("каталог {}: {e}", parent.display()))
                })?;
            }
            let bytes = field_io::write_field(&path, session.doc.grid())
                .map_err(|e| ToolError::new("IO", e.to_string()))?;
            observed(
                json!({"path": path.to_string_lossy().replace('\\', "/"), "bytes": bytes}),
                format!("поле сохранено: {} ({bytes} байт)", path.display()),
            )
        }
        "ui_messages" => {
            let a: UiMessagesArgs = parse(args)?;
            let out = &session.out_dir;
            let pending = crate::ui_bridge::pending(out);
            let pending_json: Vec<Value> = pending.iter().map(|m| m.to_json()).collect();
            let last = crate::ui_bridge::last_id(out);
            let mut data = json!({
                "pending": pending_json,
                "pending_count": pending.len(),
                "last_id": last,
                "total": crate::ui_bridge::total(out),
                "rev": session.doc.current_id(),
            });
            if let Some(after) = a.after {
                let all: Vec<Value> = crate::ui_bridge::messages_after(out, after)
                    .iter()
                    .map(|m| m.to_json())
                    .collect();
                data["after"] = json!(after);
                data["messages"] = json!(all);
            }
            let summary = if pending.is_empty() {
                format!("UI: нет новых сообщений от пользователя (всего {last})")
            } else {
                let first = pending[0].text.chars().take(80).collect::<String>();
                format!(
                    "UI: {} сообщ. от пользователя (последнее #{}): «{}»",
                    pending.len(),
                    pending.last().map(|m| m.id).unwrap_or(0),
                    first
                )
            };
            observed(data, summary)
        }
        "ui_reply" => {
            let a: UiReplyArgs = parse(args)?;
            let text = a.text.trim();
            if text.is_empty() || text.chars().count() > 4000 {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "текст ответа: 1..4000 символов",
                ));
            }
            let rev = session.doc.current_id();
            let out = &session.out_dir;
            let (msg, answered) = crate::ui_bridge::post_reply(out, text, a.to, rev);
            observed(
                json!({
                    "id": msg.id,
                    "answered": answered,
                    "last_id": crate::ui_bridge::last_id(out),
                    "rev": rev,
                }),
                format!(
                    "ответ в UI (#{}): «{}»",
                    msg.id,
                    text.chars().take(80).collect::<String>()
                ),
            )
        }
        "region_style" => {
            let a: RegionStyleArgs = parse(args)?;
            let grid0 = session.doc.grid();
            let Some(region) = grid0.region_by_name(&a.region) else {
                return Err(ToolError::new(
                    "NOT_FOUND",
                    format!("регион «{}» не найден", a.region),
                ));
            };
            let id = region.id;
            let mut g = grid0.clone();
            let (style, explicit, summary) = if a.reset == Some(true) {
                g.set_style(id, None);
                (
                    g.style(id),
                    false,
                    format!("стиль региона «{}» сброшен к умолчанию", a.region),
                )
            } else {
                let mut s = g.style(id);
                if let Some(c) = &a.color {
                    s.color = c.parse()?;
                }
                if let Some(r) = a.roughness {
                    if !r.is_finite() {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "roughness должен быть числом",
                        ));
                    }
                    s.roughness = r;
                }
                if let Some(m) = a.metalness {
                    if !m.is_finite() {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "metalness должен быть числом",
                        ));
                    }
                    s.metalness = m;
                }
                let s = sculpt_sdf::RegionStyle::new(s.color, s.roughness, s.metalness);
                g.set_style(id, Some(s));
                (
                    s,
                    true,
                    format!(
                        "стиль региона «{}»: цвет {}, шероховатость {:.2}, металличность {:.2}",
                        a.region,
                        s.hex(),
                        s.roughness,
                        s.metalness
                    ),
                )
            };
            let data = json!({"region": a.region, "style": style_json(style, explicit)});
            edited("region_style", g, data, summary)
        }
        "list_models" => {
            let _: EmptyArgs = parse(args)?;
            let out_dir = &session.out_dir;
            let models = crate::library::list_models(out_dir);
            let items: Vec<Value> = models
                .iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "name": m.name,
                        "dir": m.dir,
                        "size_kb": round(m.size_bytes as f32 / 1024.0, 1),
                        "modified_ms": m.modified_ms,
                        "removable": m.removable,
                    })
                })
                .collect();
            let names: Vec<&str> = models.iter().take(12).map(|m| m.name.as_str()).collect();
            observed(
                json!({
                    "count": items.len(),
                    "library_dir": crate::library::models_dir(out_dir).to_string_lossy().replace('\\', "/"),
                    "models": items,
                }),
                format!(
                    "моделей в библиотеке: {} ({}{})",
                    items.len(),
                    names.join(", "),
                    if items.len() > names.len() {
                        ", …"
                    } else {
                        ""
                    }
                ),
            )
        }
        "load_model" => {
            let a: LoadModelArgs = parse(args)?;
            let path =
                crate::library::resolve_model(&session.out_dir, &a.model).ok_or_else(|| {
                    ToolError::new(
                        "NOT_FOUND",
                        format!(
                            "модель «{}» не найдена: list_models покажет доступные",
                            a.model
                        ),
                    )
                })?;
            let grid = field_io::read_field(&path).map_err(|e| {
                ToolError::new(
                    "IO",
                    format!("не удалось прочитать {}: {e}", path.display()),
                )
            })?;
            let stats = grid.stats();
            let data = json!({
                "model": path.to_string_lossy().replace('\\', "/"),
                "regions": grid.regions.len(),
                "cell_mm": grid.h,
                "blocks": {"band": stats.band_blocks, "solid": stats.solid_blocks},
            });
            let summary = format!(
                "загружена модель «{}» ({} регионов, {} блоков)",
                path.file_stem().unwrap_or_default().to_string_lossy(),
                grid.regions.len(),
                stats.band_blocks + stats.solid_blocks
            );
            // A loaded snapshot replaces the geometry: stale references and
            // criteria of the previous model must not linger.
            session.doc.criteria.clear();
            session.doc.refs = refs::RefStore::new();
            session.model_path = Some(path.clone());
            edited("load_model", grid, data, summary)
        }
        "save_model" => {
            let a: SaveModelArgs = parse(args)?;
            let path = crate::library::model_file(&session.out_dir, &a.name).ok_or_else(|| {
                ToolError::new(
                    "INVALID_ARGS",
                    "имя модели: 1..64 символов (буквы, цифры, пробел, - _ .), не с точки",
                )
            })?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    ToolError::new("IO", format!("каталог {}: {e}", parent.display()))
                })?;
            }
            let tmp = path.with_extension("field.tmp");
            let bytes = field_io::write_field(&tmp, session.doc.grid())
                .map_err(|e| ToolError::new("IO", format!("{}: {e}", path.display())))?;
            std::fs::rename(&tmp, &path)
                .map_err(|e| ToolError::new("IO", format!("{}: {e}", path.display())))?;
            session.model_path = Some(path.clone());
            let id = format!(
                "models/{}.field",
                crate::library::sanitize_name(&a.name).unwrap_or_default()
            );
            observed(
                json!({
                    "id": id,
                    "name": crate::library::sanitize_name(&a.name).unwrap_or_default(),
                    "path": path.to_string_lossy().replace('\\', "/"),
                    "bytes": bytes,
                }),
                format!(
                    "модель сохранена в библиотеку: {} ({bytes} байт)",
                    path.display()
                ),
            )
        }
        "pipeline_models" => {
            let _: EmptyArgs = parse(args)?;
            let mgr = crate::pipeline_state::manager(&session.out_dir);
            let cfg = mgr.worker_config();
            let models = sculpt_pipeline::models::status(&cfg.models_dir);
            let hello = if cfg.ready() {
                sculpt_pipeline::neuro::hello(&cfg).ok()
            } else {
                None
            };
            let required_present = models.iter().filter(|m| m.required).all(|m| m.present);
            let present = models.iter().filter(|m| m.present).count();
            let worker_ready = cfg.ready();
            observed(
                json!({
                    "models_dir": cfg.models_dir.to_string_lossy().replace('\\', "/"),
                    "worker": {
                        "ready": worker_ready,
                        "python": cfg.python.to_string_lossy().replace('\\', "/"),
                        "script": cfg.script.to_string_lossy().replace('\\', "/"),
                        "python_exists": cfg.python_exists(),
                        "script_exists": cfg.script_exists(),
                        "unavailable_reason": cfg.unavailable_reason(),
                        "hello": hello,
                    },
                    "models": models,
                    "required_present": required_present,
                }),
                format!(
                    "модели пайплайна: {present} из {} готовы; воркер {}",
                    models_len(&models),
                    if worker_ready {
                        "готов"
                    } else {
                        "недоступен"
                    }
                ),
            )
        }
        "pipeline_run" => {
            let a: PipelineRunArgs = parse(args)?;
            let out_dir = session.out_dir.clone();
            let mgr = crate::pipeline_state::manager(&out_dir);
            if a.views.is_some() && a.photos.is_some() {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "укажите что-то одно: views (явные метки видов) или photos (авто-режим)",
                ));
            }
            let mut inputs: Vec<String> = Vec::new();
            let mut params = serde_json::Map::new();
            if let Some(n) = &a.name {
                params.insert("name".into(), json!(n));
            }
            if let Some(v) = a.steps {
                params.insert("steps".into(), json!(v));
            }
            if let Some(v) = a.seed {
                params.insert("seed".into(), json!(v));
            }
            if let Some(v) = a.seed_count {
                if v == 0 || v > 8 {
                    return Err(ToolError::new("INVALID_ARGS", "seed_count: от 1 до 8"));
                }
                params.insert("seed_count".into(), json!(v));
            }
            if let Some(vs) = &a.seeds {
                if vs.is_empty() || vs.len() > 8 {
                    return Err(ToolError::new("INVALID_ARGS", "seeds: от 1 до 8 значений"));
                }
                params.insert("seeds".into(), json!(vs));
            }
            if let Some(v) = a.octree {
                params.insert("octree".into(), json!(v));
            }
            if let Some(v) = a.cfg {
                params.insert("cfg".into(), json!(v));
            }
            if let Some(v) = a.h {
                params.insert("h".into(), json!(v));
            }
            if let Some(v) = a.rounds {
                if v > 8 {
                    return Err(ToolError::new("INVALID_ARGS", "rounds: от 0 до 8"));
                }
                params.insert("refine_rounds".into(), json!(v));
            }
            if let Some(v) = a.reuse {
                params.insert("reuse".into(), json!(v));
            }
            if let Some(v) = a.detail {
                params.insert("detail".into(), json!(v));
            }
            if let Some(v) = a.paint {
                params.insert("paint".into(), json!(v));
            }
            if let Some(m) = &a.mesh {
                let m = abs_input(m, &out_dir);
                inputs.push(m.clone());
                params.insert("mesh".into(), json!(m));
            }
            if let Some(f) = &a.mesh_frame {
                let f = f.trim().to_ascii_lowercase();
                if !matches!(f.as_str(), "world" | "align") {
                    return Err(ToolError::new("INVALID_ARGS", "mesh_frame: world | align"));
                }
                params.insert("mesh_frame".into(), json!(f));
            }
            let primary_val = a.primary.as_ref().map(|p| match p {
                PrimaryInput::Index(i) => json!(i),
                PrimaryInput::View(s) => json!(s.trim().to_ascii_lowercase()),
            });
            let (job_params, summary) = if let Some(vs) = &a.views {
                let mut views = serde_json::Map::new();
                for (k, v) in vs {
                    let key = k.trim().to_ascii_lowercase();
                    if !matches!(key.as_str(), "front" | "left" | "right" | "back") {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            format!("неизвестный вид «{k}»: front | left | right | back"),
                        ));
                    }
                    let (image, mask, reference) = match v {
                        ViewInput::Path(p) => (p.clone(), None, None),
                        ViewInput::Detailed {
                            image,
                            mask,
                            reference,
                        } => (image.clone(), mask.clone(), reference.clone()),
                    };
                    let image = abs_input(&image, &out_dir);
                    inputs.push(image.clone());
                    let mut obj = serde_json::Map::new();
                    obj.insert("image".into(), json!(image));
                    if let Some(m) = mask {
                        let m = abs_input(&m, &out_dir);
                        inputs.push(m.clone());
                        obj.insert("mask".into(), json!(m));
                    }
                    if let Some(r) = reference {
                        let r = abs_input(&r, &out_dir);
                        obj.insert("ref".into(), json!(r));
                    }
                    views.insert(key, Value::Object(obj));
                }
                if views.is_empty() {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        "views пуст: укажите front/left/right/back",
                    ));
                }
                let mut jp =
                    json!({ "views": Value::Object(views), "params": Value::Object(params) });
                if let Some(p) = primary_val.clone() {
                    jp["primary"] = p;
                }
                let n = vs.len();
                let mode_txt = if a.mesh.is_some() {
                    ", меш без генерации"
                } else {
                    ""
                };
                (jp, format!("видов: {n} (явные метки){mode_txt}"))
            } else if let Some(photos) = &a.photos {
                if photos.is_empty() {
                    return Err(ToolError::new(
                        "INVALID_ARGS",
                        "photos пуст: укажите хотя бы одно фото",
                    ));
                }
                let mut list = Vec::new();
                for (i, p) in photos.iter().enumerate() {
                    match p {
                        PhotoInput::Path(path) => {
                            let path = abs_input(path, &out_dir);
                            inputs.push(path.clone());
                            list.push(json!(path));
                        }
                        PhotoInput::Hinted { path, view } => {
                            let path = abs_input(path, &out_dir);
                            inputs.push(path.clone());
                            let mut obj = serde_json::Map::new();
                            obj.insert("path".into(), json!(path));
                            if let Some(v) = view {
                                let v = v.trim().to_ascii_lowercase();
                                if !matches!(v.as_str(), "front" | "left" | "right" | "back") {
                                    return Err(ToolError::new(
                                        "INVALID_ARGS",
                                        format!(
                                            "фото #{i}: неизвестный view «{v}» (front | left | right | back)"
                                        ),
                                    ));
                                }
                                obj.insert("view".into(), json!(v));
                            }
                            list.push(Value::Object(obj));
                        }
                    }
                }
                let mut jp = json!({ "photos": list, "params": Value::Object(params) });
                if let Some(p) = primary_val.clone() {
                    let ok = match &p {
                        Value::Number(n) => n
                            .as_i64()
                            .map(|i| i >= 0 && (i as usize) < photos.len())
                            .unwrap_or(false),
                        Value::String(s) => {
                            matches!(s.as_str(), "front" | "left" | "right" | "back")
                        }
                        _ => false,
                    };
                    if !ok {
                        return Err(ToolError::new(
                            "INVALID_ARGS",
                            "primary: индекс фото (0..N-1) или имя вида (front|left|right|back)",
                        ));
                    }
                    jp["primary"] = p;
                }
                let n = photos.len();
                let mut extra = Vec::new();
                if a.detail.unwrap_or(true) {
                    extra.push("крупный план h=1");
                }
                if a.paint.unwrap_or(false) {
                    extra.push("paintpbr");
                }
                let tail = if extra.is_empty() {
                    String::new()
                } else {
                    format!(", {}", extra.join(", "))
                };
                (jp, format!("фото: {n} (авто-режим){tail}"))
            } else {
                return Err(ToolError::new(
                    "INVALID_ARGS",
                    "нужно указать photos ([пути или {path, view?}]) или views (front/left/right/back)",
                ));
            };
            let name = a.name.clone();
            let job = mgr.submit("photo_to_3d", name, job_params, inputs);
            let busy = mgr.active_job().is_some();
            observed(
                json!({ "job": job, "active": mgr.active_job(), "busy": busy }),
                format!(
                    "задача {} поставлена в очередь ({}, {})",
                    job.id, job.name, summary
                ),
            )
        }
        "pipeline_status" => {
            let a: PipelineStatusArgs = parse(args)?;
            let mgr = crate::pipeline_state::manager(&session.out_dir);
            if let Some(id) = &a.job_id {
                let job = mgr.job(id).ok_or_else(|| {
                    ToolError::new("NOT_FOUND", format!("задача «{id}» не найдена"))
                })?;
                let summary = format!(
                    "задача {} [{}]: {:.0}% — {}",
                    job.id,
                    job.stage,
                    job.progress * 100.0,
                    job.message
                );
                observed(json!({ "job": job, "active": mgr.active_job() }), summary)
            } else {
                let jobs = mgr.jobs();
                let active = mgr.active_job();
                let summary = match &active {
                    Some(id) => format!("задач: {}, активна {id}", jobs.len()),
                    None => format!("задач: {}, очередь свободна", jobs.len()),
                };
                observed(json!({ "jobs": jobs, "active": active }), summary)
            }
        }
        "pipeline_cancel" => {
            let a: PipelineCancelArgs = parse(args)?;
            let mgr = crate::pipeline_state::manager(&session.out_dir);
            let cancelled = mgr.cancel(&a.job_id);
            let job = mgr.job(&a.job_id);
            let summary = if cancelled {
                format!("отмена задачи {}", a.job_id)
            } else {
                format!("задача {} не найдена или уже завершена", a.job_id)
            };
            observed(json!({ "cancelled": cancelled, "job": job }), summary)
        }
        other => Err(ToolError::new(
            "UNKNOWN_TOOL",
            format!("неизвестный инструмент «{other}»"),
        )),
    }
}

fn models_len(models: &[sculpt_pipeline::ModelStatus]) -> usize {
    models.len()
}

fn resolve_ref_by<'a>(
    doc: &'a Document,
    ref_id: Option<u32>,
    view: Option<&str>,
) -> Result<&'a refs::RefImage, ToolError> {
    if let Some(id) = ref_id {
        return doc
            .refs
            .get(id)
            .ok_or_else(|| ToolError::new("NOT_FOUND", format!("референс {id} не найден")));
    }
    if let Some(v) = view {
        return doc
            .refs
            .by_view(v)
            .ok_or_else(|| ToolError::new("NOT_FOUND", format!("референс «{v}» не найден")));
    }
    if doc.refs.len() == 1 {
        return Ok(&doc.refs.all()[0]);
    }
    Err(ToolError::new("INVALID_ARGS", "укажите ref_id или view"))
}

fn check_result_json(r: &CheckResult) -> Value {
    let mut v = json!({
        "name": r.name,
        "metric": r.metric,
        "value": round(r.value as f32, 3),
        "target": round(r.target as f32, 3),
        "pass": r.pass,
        "margin": round(r.margin as f32, 3),
    });
    if let Some(e) = &r.error {
        v["error"] = json!(e);
    }
    v
}
