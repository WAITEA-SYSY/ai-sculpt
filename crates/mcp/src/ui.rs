//! Local UI server (std-only HTTP/1.1) for ai-sculpt: the desktop studio
//! window (`ai-sculpt-gui`), the browser UI and MCP workers all use it.
//!
//! The page (`ui.html`, three.js studio: 3D viewer with colors / materials /
//! lighting / screenshots, region style editor, model library, selection
//! comments and chat) is served from the same origin as the JSON API, and
//! three.js is embedded in the binary (`vendor/`), so the app works offline.
//!
//! Pages and assets:
//!
//! * `GET /` — the single-page app; `GET /vendor/*` — embedded three.js r160.
//!
//! Model:
//!
//! * `GET /api/meta` — revision, source (`local` | `published`), bounds,
//!   regions with styles, chat counters, current local model;
//! * `GET /api/mesh.glb`, `GET /api/labels.bin`, `GET /api/evidence.bin` (per-vertex
//!   photo-evidence states of an opened pipeline model, from `<name>_evidence.bin`;
//!   also summarised in `/api/meta` under `local_model.evidence`), `GET /api/albedo.bin`
//!   (per-vertex photo-projected colours from `<name>_albedo.bin` for the «Цвета» mode),
//!   `GET /api/pick?x&y&z`, `GET /api/raycast?ox&oy&oz&dx&dy&dz&max` (first SDF surface
//!   hit + normal, used by the brush cursor and brush painting).
//!
//! Styles, references and library:
//!
//! * `POST /api/style` — `{region, color?, roughness?, metalness?, reset?}`;
//! * `POST /api/refs/add?view=front&fit=silhouette` (raw PNG/JPEG/BMP body) —
//!   uploads a photo as a reference view placed around the model; the
//!   silhouette bbox (or the whole frame) is mapped onto the model bounds;
//!   `POST /api/refs/delete` — `{id}`;
//! * `GET /api/models` — library list (`<out>/models/*.field`, `<out>/*.field`);
//! * `POST /api/models/open|save|new|delete`, `GET /api/models/preview?id=`;
//! * `GET /api/refs`, `GET /api/ref/image?view=`, `GET /api/ref/mask?view=` —
//!   reference images for the projected-texture surface mode;
//! * `POST /api/render` — PNG body saved to `<out>/renders/render_<ms>.png`.
//!
//! History:
//!
//! * `GET /api/history` — undo timeline of the local document (steps, cursor,
//!   `can_undo` / `can_redo`, deltas); `POST /api/history/restore`
//!   `{index}` or `{rev}` — rolls the model back to that step (a new revision
//!   is appended, so the rollback itself can be undone);
//! * `POST /api/history/undo` / `POST /api/history/redo` — one step back/forward.
//!
//! Chat and agents:
//!
//! * `GET /api/messages?since=N`, `POST /api/messages`;
//! * `GET /api/agents`, `POST /api/agent`, `POST /api/agents/probe` — choose
//!   who answers the chat: `external` (an MCP agent through the inbox,
//!   default) or a built-in OpenAI-compatible LLM profile from
//!   `opencode.json` / `<out>/agents.json` (the runner only exists in the
//!   desktop studio process); `probe` checks profile availability in the
//!   background and reports it in `health`, while `external` is available
//!   while a pooled MCP worker refreshes its heartbeat in `<out>/ui_workers`.
//!
//! **Two sources, latest edit wins.** A UI server has its own session (local
//! model: opened from the library, style edits) and also sees snapshots
//! published by MCP workers (`<out>/ui_published/published.field` +
//! `published.json`). The published snapshot is shown while its file is newer
//! than the last local action (or the server was never claimed locally); a
//! newer published snapshot is adopted into the local document as a new
//! revision (by the studio's sync loop or on the next local action), so the
//! undo history covers agent edits too. Chat messages live in
//! `<out>/ui_inbox.json` (shared by every process).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::agent::{self, AgentCache, HealthCache};
use glam::{IVec3, Vec3};
use sculpt_ops::{Document, Session, library, ui};
use sculpt_refs::{RefImage, WorldRect};
use sculpt_sdf::{Grid, Mesh, RegionStyle, export::glb_bytes, field_io};
use serde_json::{Value, json};

const INDEX_HTML: &str = include_str!("ui.html");
// three.js r160 (MIT, see vendor/LICENSE-three.txt), embedded so the desktop
// app and the browser UI need no CDN.
const VENDOR_THREE: &str = include_str!("vendor/three.module.js");
const VENDOR_ORBIT: &str = include_str!("vendor/addons/controls/OrbitControls.js");
const VENDOR_GLTF: &str = include_str!("vendor/addons/loaders/GLTFLoader.js");
const VENDOR_BGU: &str = include_str!("vendor/addons/utils/BufferGeometryUtils.js");
const VENDOR_ROOM_ENV: &str = include_str!("vendor/addons/environments/RoomEnvironment.js");

/// Address and state of a running UI server.
#[derive(Clone)]
pub struct UiHandle {
    pub addr: SocketAddr,
    state: Arc<UiState>,
}

impl UiHandle {
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub(crate) fn state(&self) -> &Arc<UiState> {
        &self.state
    }

    /// Makes the server's own session the shown model (desktop app startup).
    pub fn claim_local(&self) {
        touch_local(&self.state);
    }

    /// Loads a `.field` snapshot into the server's local session (plus the
    /// optional `<name>.refs.json` reference sidecar next to it).
    pub fn open_local_file(&self, path: &Path) -> std::io::Result<()> {
        let grid = field_io::read_field(path)?;
        let mut doc = Document::from_grid(grid);
        load_refs_sidecar(&mut doc, path);
        {
            let mut s = lock_session(&self.state.shared);
            s.doc = doc;
            s.model_path = Some(path.to_path_buf());
        }
        self.state.local_gen.fetch_add(1, Ordering::Relaxed);
        history_reset(&self.state, 0);
        touch_local(&self.state);
        remember_clean_open(&self.state, path);
        Ok(())
    }

    /// Path of the model currently open in the local session.
    pub fn local_model_path(&self) -> Option<PathBuf> {
        lock_session(&self.state.shared).model_path.clone()
    }

    /// Revision of the local session.
    pub fn local_rev(&self) -> u32 {
        lock_session(&self.state.shared).doc.current_id()
    }

    /// True when the UI currently shows the local session (not a published snapshot).
    pub fn showing_local(&self) -> bool {
        !current_view(&self.state).published
    }

    /// Adopts a newer published agent snapshot into the local document as a
    /// new revision (and a new undo step). Returns true when one was adopted.
    pub fn sync_published(&self) -> bool {
        sync_published(&self.state)
    }

    /// Saves the local session's field to `path` atomically (plus the
    /// reference sidecar when the document has references with RGB pixels).
    pub fn save_local_to(&self, path: &Path) -> std::io::Result<usize> {
        let s = lock_session(&self.state.shared);
        let tmp = path.with_extension("field.tmp");
        let n = field_io::write_field(&tmp, s.doc.grid())?;
        fs::rename(&tmp, path)?;
        let _ = save_refs_sidecar(&s.doc, path);
        Ok(n)
    }
}

pub(crate) struct UiState {
    pub(crate) shared: Arc<Mutex<Session>>,
    /// `<out>` directory shared by all workers (chat inbox, library, renders).
    pub(crate) out_dir: PathBuf,
    /// `<out>/ui_published` written by MCP workers after each edit.
    publish_dir: PathBuf,
    view: Mutex<ViewCache>,
    /// Wall-clock ms of the last local action; a published snapshot newer
    /// than this is shown instead of the local session.
    local_touched_ms: AtomicU64,
    /// Generation of the local document (bumped when the document is replaced).
    local_gen: AtomicU64,
    /// Undo timeline of the local document (steps the user can return to).
    history: Mutex<Timeline>,
    /// Cached built-in agent profiles (loaded from the config on demand).
    pub(crate) agent_cache: Mutex<AgentCache>,
    /// Cached availability probes of built-in agent profiles.
    pub(crate) agent_health: Arc<Mutex<HealthCache>>,
    /// True when the built-in agent runner lives in this process (desktop studio).
    pub(crate) builtin_agent: AtomicBool,
    /// True while the built-in agent is working on a chat message.
    pub(crate) agent_busy: AtomicBool,
    /// Identity of a freshly opened, not-yet-edited library model: the display mesh cache
    /// (`<out>/ui_cache/`) is only valid while this token matches the current view.
    clean_open: Mutex<Option<CleanOpen>>,
}

/// Freshly opened library model: path + file stamp + the session revision/generation it was
/// opened at (any edit changes `rev`/`stamp` and disables the display cache).
#[derive(Clone)]
struct CleanOpen {
    path: PathBuf,
    mtime_ms: u64,
    size: u64,
    rev: u32,
    stamp: u64,
}

fn file_stamp(path: &Path) -> Option<(u64, u64)> {
    let md = fs::metadata(path).ok()?;
    let mtime_ms = md
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_millis() as u64;
    Some((mtime_ms, md.len()))
}

fn remember_clean_open(state: &UiState, path: &Path) {
    let (mtime_ms, size) = file_stamp(path).unwrap_or((0, 0));
    let rev = lock_session(&state.shared).doc.current_id();
    let stamp = state.local_gen.load(Ordering::Relaxed);
    if let Ok(mut c) = state.clean_open.lock() {
        *c = Some(CleanOpen {
            path: path.to_path_buf(),
            mtime_ms,
            size,
            rev,
            stamp,
        });
    }
}

fn forget_clean_open(state: &UiState) {
    if let Ok(mut c) = state.clean_open.lock() {
        *c = None;
    }
}

/// Disk-cache id of the unedited library model currently shown (display mesh + sidecars).
fn clean_cache_id(state: &UiState, view: &View) -> Option<String> {
    if view.published {
        return None;
    }
    let path = lock_session(&state.shared).model_path.clone()?;
    let (mtime_ms, size) = file_stamp(&path)?;
    let co = state.clean_open.lock().ok()?.clone()?;
    if co.path != path
        || co.mtime_ms != mtime_ms
        || co.size != size
        || co.rev != view.rev
        || co.stamp != view.stamp
    {
        return None;
    }
    let stem = path.file_stem()?.to_string_lossy().into_owned();
    Some(format!("{stem}_{mtime_ms:x}_{size:x}"))
}

fn ui_cache_read(state: &UiState, name: &str) -> Option<Vec<u8>> {
    fs::read(state.out_dir.join("ui_cache").join(name)).ok()
}

fn ui_cache_write(state: &UiState, name: &str, bytes: &[u8]) {
    let dir = state.out_dir.join("ui_cache");
    let _ = fs::create_dir_all(&dir);
    let _ = fs::write(dir.join(name), bytes);
}

/// Maximum triangle count of the display mesh served to the browser (`/api/mesh.glb`).
/// Pipeline models extracted from a dense field reach 3-5 M triangles; that is slow to load and
/// expensive to draw in the browser. The served copy is vertex-clustered down to this budget; the
/// `.field` itself is untouched (exports use the full mesh). Per-vertex sidecar endpoints
/// (`labels.bin`, `albedo.bin`, `evidence.bin`) are computed for the same display mesh.
const DISPLAY_MAX_TRIS: usize = 1_200_000;

/// Vertex-clustered decimation: merge vertices on a cubic grid whose cell grows until the
/// triangle count fits `max_tris`; each kept vertex is the mean position of its cluster.
fn decimate_display(mesh: &Mesh, max_tris: usize) -> Mesh {
    if mesh.triangles.len() <= max_tris || mesh.positions.is_empty() {
        return mesh.clone();
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        let a = p.to_array();
        for k in 0..3 {
            mn[k] = mn[k].min(a[k]);
            mx[k] = mx[k].max(a[k]);
        }
    }
    let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2))
        .sqrt()
        .max(1e-6);
    let mut cell = diag / 512.0;
    for _ in 0..16 {
        let out = cluster_mesh(mesh, cell);
        if out.triangles.len() <= max_tris {
            return out;
        }
        cell *= 1.3;
    }
    cluster_mesh(mesh, cell)
}

fn cluster_mesh(mesh: &Mesh, cell: f32) -> Mesh {
    use std::collections::{HashMap, HashSet};
    let inv = 1.0 / cell.max(1e-9);
    let mut map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(mesh.positions.len() / 2);
    let mut sums: Vec<[f64; 3]> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    for p in &mesh.positions {
        let a = p.to_array();
        let key = (
            (a[0] * inv).floor() as i32,
            (a[1] * inv).floor() as i32,
            (a[2] * inv).floor() as i32,
        );
        let idx = match map.get(&key) {
            Some(&i) => i,
            None => {
                let i = sums.len() as u32;
                map.insert(key, i);
                sums.push([0.0; 3]);
                counts.push(0);
                i
            }
        };
        let s = &mut sums[idx as usize];
        s[0] += a[0] as f64;
        s[1] += a[1] as f64;
        s[2] += a[2] as f64;
        counts[idx as usize] += 1;
        remap.push(idx);
    }
    let positions: Vec<Vec3> = sums
        .iter()
        .zip(&counts)
        .map(|(s, &c)| {
            let c = c.max(1) as f64;
            Vec3::new((s[0] / c) as f32, (s[1] / c) as f32, (s[2] / c) as f32)
        })
        .collect();
    let mut seen: HashSet<[u32; 3]> = HashSet::with_capacity(mesh.triangles.len() / 2);
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(mesh.triangles.len() / 2 + 16);
    for t in &mesh.triangles {
        let a = remap[t[0] as usize];
        let b = remap[t[1] as usize];
        let c = remap[t[2] as usize];
        if a == b || b == c || a == c {
            continue;
        }
        let mut k = [a, b, c];
        k.sort_unstable();
        if seen.insert(k) {
            triangles.push([a, b, c]);
        }
    }
    Mesh {
        positions,
        triangles,
    }
}

/// Undo timeline: revision ids of the local document the user has visited
/// (chronological) and the cursor of the current state. Restoring a step
/// appends a rollback revision to the document but only moves the cursor here;
/// a new edit truncates the redo tail and appends a new step.
#[derive(Default)]
pub(crate) struct Timeline {
    pub(crate) entries: Vec<u32>,
    pub(crate) cursor: usize,
}

#[derive(Default)]
struct ViewCache {
    /// Cache key: `(rev, stamp, published)`.
    key: Option<(u32, u64, bool)>,
    grid: Option<Grid>,
    mesh: Option<Arc<Mesh>>,
    labels: Option<Arc<Vec<u8>>>,
    /// Per-vertex photo-evidence state bytes (M5) of the opened library model, if it has a
    /// `<name>_evidence.bin` sidecar next to its `.field`.
    evidence: Option<Arc<Vec<u8>>>,
    /// Per-vertex photo-projected albedo bytes (sRGB, 3 per vertex) of the opened library model,
    /// from the `<name>_albedo.bin` sidecar next to its `.field` (studio «Цвета» mode).
    albedo: Option<Arc<Vec<u8>>>,
}

/// The model currently shown by the UI.
struct View {
    grid: Grid,
    rev: u32,
    published: bool,
    /// Monotonic key of the shown model: mtime ms for published snapshots,
    /// local document generation for the local session.
    stamp: u64,
}

/// Monotonic suffix for uploaded files (several photos can be uploaded in the same millisecond).
static UPLOAD_SEQ: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn mtime_ms(path: &Path) -> Option<u64> {
    fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_millis() as u64)
}

pub(crate) fn lock_session(shared: &Mutex<Session>) -> MutexGuard<'_, Session> {
    shared.lock().unwrap_or_else(|p| p.into_inner())
}

fn lock_view(state: &UiState) -> MutexGuard<'_, ViewCache> {
    state.view.lock().unwrap_or_else(|p| p.into_inner())
}

pub(crate) fn touch_local(state: &UiState) {
    state.local_touched_ms.store(now_ms(), Ordering::Relaxed);
}

fn lock_history(state: &UiState) -> MutexGuard<'_, Timeline> {
    state.history.lock().unwrap_or_else(|p| p.into_inner())
}

/// Makes sure the undo timeline has a starting point. Called with the document
/// before a new revision is appended (or from readers when it is empty).
pub(crate) fn history_ensure(state: &UiState, doc: &Document) {
    let mut h = lock_history(state);
    if h.entries.is_empty() {
        h.entries.push(doc.current_id());
        h.cursor = 0;
    } else if h.cursor >= h.entries.len() {
        h.cursor = h.entries.len() - 1;
    }
}

/// Starts a fresh timeline at `rev` (the document was replaced).
fn history_reset(state: &UiState, rev: u32) {
    let mut h = lock_history(state);
    h.entries = vec![rev];
    h.cursor = 0;
}

/// Records a freshly committed revision as a new undo step (drops the redo tail).
pub(crate) fn history_push(state: &UiState, rev: u32) {
    let mut h = lock_history(state);
    if h.entries.is_empty() {
        h.entries.push(rev);
        h.cursor = 0;
        return;
    }
    let cur = h.cursor;
    h.entries.truncate(cur + 1);
    if h.entries.last() != Some(&rev) {
        h.entries.push(rev);
    }
    h.cursor = h.entries.len() - 1;
}

/// Path equality for model files (canonical, case-insensitive on Windows).
fn same_path(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| -> String {
        let c = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let s = c.to_string_lossy().replace('\\', "/");
        if cfg!(windows) { s.to_lowercase() } else { s }
    };
    norm(a) == norm(b)
}

fn published_rev(publish_dir: &Path) -> Option<u32> {
    let text = fs::read_to_string(publish_dir.join("published.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    v.get("rev").and_then(Value::as_u64).map(|r| r as u32)
}

/// A published snapshot (rev + mtime of `published.json`), when complete.
fn published_snapshot(publish_dir: &Path) -> Option<(u32, u64)> {
    let rev = published_rev(publish_dir)?;
    let mtime = mtime_ms(&publish_dir.join("published.json"))?;
    if !publish_dir.join("published.field").is_file() {
        return None;
    }
    Some((rev, mtime))
}

/// True while the published snapshot is what the UI should show.
fn published_wins(state: &UiState) -> bool {
    let local_t = state.local_touched_ms.load(Ordering::Relaxed);
    match published_snapshot(&state.publish_dir) {
        Some((_, mtime)) => local_t == 0 || mtime > local_t,
        None => false,
    }
}

/// Current model for the UI: the published snapshot when a worker published
/// it more recently than the last local action, otherwise the local session.
fn current_view(state: &UiState) -> View {
    let mut cache = lock_view(state);
    if published_wins(state)
        && let Some((rev, mtime)) = published_snapshot(&state.publish_dir)
    {
        let key = (rev, mtime, true);
        if cache.key != Some(key)
            && let Ok(grid) = field_io::read_field(state.publish_dir.join("published.field"))
        {
            cache.key = Some(key);
            cache.grid = Some(grid);
            cache.mesh = None;
            cache.labels = None;
            cache.evidence = None;
            cache.albedo = None;
        }
        if cache.key == Some(key)
            && let Some(grid) = &cache.grid
        {
            return View {
                grid: grid.clone(),
                rev,
                published: true,
                stamp: mtime,
            };
        }
    }
    let s = lock_session(&state.shared);
    let rev = s.doc.current_id();
    let stamp = state.local_gen.load(Ordering::Relaxed);
    let key = (rev, stamp, false);
    if cache.key != Some(key) {
        cache.key = Some(key);
        cache.grid = Some(s.doc.grid().clone());
        cache.mesh = None;
        cache.labels = None;
        cache.evidence = None;
        cache.albedo = None;
    }
    View {
        grid: cache.grid.clone().unwrap_or_else(|| s.doc.grid().clone()),
        rev,
        published: false,
        stamp,
    }
}

/// Mesh of the current view (cached per revision).
fn current_mesh(state: &UiState) -> Option<Arc<Mesh>> {
    let _ = current_view(state); // make sure the cache holds the current source
    let cache = lock_view(state);
    let key = cache.key?;
    if let Some(m) = &cache.mesh {
        return Some(m.clone());
    }
    let grid = cache.grid.clone()?;
    drop(cache);
    let mesh = Arc::new(decimate_display(&grid.extract_mesh(), DISPLAY_MAX_TRIS));
    let mut cache = lock_view(state);
    if cache.key == Some(key) {
        cache.mesh = Some(mesh.clone());
    }
    Some(mesh)
}

/// If the UI should show a published agent snapshot that is newer than the
/// local session, adopts it into the local document as a new revision (so the
/// studio's undo history covers agent edits too) and records it in the undo
/// timeline. Autosave stays on the open library file only when the agent
/// edited that same file (`published.json` carries the worker's model path).
/// Returns true when a snapshot was adopted.
pub(crate) fn sync_published(state: &UiState) -> bool {
    if !published_wins(state) {
        return false;
    }
    let Some((pub_rev, _mtime)) = published_snapshot(&state.publish_dir) else {
        return false;
    };
    let Ok(grid) = field_io::read_field(state.publish_dir.join("published.field")) else {
        return false;
    };
    let meta: Value = fs::read_to_string(state.publish_dir.join("published.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    let tool = meta
        .get("tool")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("agent");
    let summary = match meta
        .get("summary")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        Some(s) => format!("внешний агент: {s}"),
        None => format!("внешний агент: правка модели (ревизия {pub_rev})"),
    };
    let pub_model = meta.get("model").and_then(Value::as_str).map(PathBuf::from);
    let mut s = lock_session(&state.shared);
    history_ensure(state, &s.doc);
    let same = match (&s.model_path, &pub_model) {
        (Some(a), Some(b)) => same_path(a, b),
        _ => false,
    };
    let new_rev = s.doc.commit(tool, summary, grid);
    history_push(state, new_rev);
    if !same {
        // The agent's model is not the open library file: keep autosave away.
        s.model_path = None;
    }
    drop(s);
    touch_local(state);
    true
}

/// Region label at a world point (mm): the most frequent non-zero label among
/// the 3x3x3 cells around the point, or 0 (`body`) when there is none.
/// Evidence sidecar (`<name>_evidence.bin`) next to the opened library model, if present.
fn evidence_sidecar_path(state: &UiState, view: &View) -> Option<PathBuf> {
    sidecar_path(state, view, "evidence.bin")
}

/// Albedo sidecar (`<name>_albedo.bin`) next to the opened library model, if present.
fn albedo_sidecar_path(state: &UiState, view: &View) -> Option<PathBuf> {
    sidecar_path(state, view, "albedo.bin")
}

/// `<stem>_<suffix>` next to the opened library model, if the file exists.
fn sidecar_path(state: &UiState, view: &View, suffix: &str) -> Option<PathBuf> {
    if view.published {
        return None;
    }
    let path = lock_session(&state.shared).model_path.clone()?;
    let stem = path.file_stem()?.to_string_lossy().into_owned();
    let cand = path.with_file_name(format!("{stem}_{suffix}"));
    cand.is_file().then_some(cand)
}

fn region_label_at(grid: &Grid, p_mm: [f32; 3]) -> u16 {
    let h = grid.h;
    let c = IVec3::new(
        (p_mm[0] / h).floor() as i32,
        (p_mm[1] / h).floor() as i32,
        (p_mm[2] / h).floor() as i32,
    );
    let mut counts: std::collections::BTreeMap<u16, u32> = std::collections::BTreeMap::new();
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let l = grid.label_at(c + IVec3::new(dx, dy, dz));
                if l != 0 {
                    *counts.entry(l).or_insert(0) += 1;
                }
            }
        }
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
        .map(|(id, _)| id)
        .unwrap_or(0)
}

fn region_name(grid: &Grid, id: u16) -> String {
    grid.regions
        .get(id as usize)
        .map(|r| r.name.clone())
        .unwrap_or_else(|| "body".to_string())
}

fn v3_json(v: [f32; 3]) -> Value {
    json!([
        (v[0] * 100.0).round() / 100.0,
        (v[1] * 100.0).round() / 100.0,
        (v[2] * 100.0).round() / 100.0
    ])
}

fn style_json(style: RegionStyle, explicit: bool) -> Value {
    let r3 = |x: f32| (x as f64 * 1000.0).round() / 1000.0;
    json!({
        "color": style.hex(),
        "roughness": r3(style.roughness),
        "metalness": r3(style.metalness),
        "explicit": explicit,
    })
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
                out.push(b'%');
                i += 1;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_params(query: &str) -> std::collections::BTreeMap<String, String> {
    let mut map = std::collections::BTreeMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(url_decode(k), url_decode(v));
    }
    map
}

// ---------------------------------------------------------------------------
// Reference sidecar: <model>.refs.json + <model>.ref*.png next to a .field
// ---------------------------------------------------------------------------

fn refs_sidecar(field: &Path) -> Option<PathBuf> {
    let stem = field.file_stem()?.to_string_lossy().into_owned();
    Some(field.with_file_name(format!("{stem}.refs.json")))
}

fn sidecar_ref_images(field: &Path) -> Vec<PathBuf> {
    let mut imgs = Vec::new();
    let Some(j) = refs_sidecar(field) else {
        return imgs;
    };
    let dir = field.parent().unwrap_or(Path::new(".")).to_path_buf();
    if let Ok(txt) = fs::read_to_string(&j)
        && let Ok(v) = serde_json::from_str::<Value>(&txt)
        && let Some(arr) = v.get("refs").and_then(Value::as_array)
    {
        for r in arr {
            if let Some(name) = r.get("image").and_then(Value::as_str) {
                imgs.push(dir.join(name));
            }
            if let Some(name) = r.get("mask").and_then(Value::as_str) {
                imgs.push(dir.join(name));
            }
        }
    }
    imgs.push(j);
    imgs
}

fn rect_from_json(r: &Value) -> Option<WorldRect> {
    let p3 = |k: &str| -> Option<Vec3> {
        let a = r.get(k)?.as_array()?;
        if a.len() != 3 {
            return None;
        }
        Some(Vec3::new(
            a[0].as_f64()? as f32,
            a[1].as_f64()? as f32,
            a[2].as_f64()? as f32,
        ))
    };
    Some(WorldRect {
        origin: p3("origin")?,
        u_mm: p3("u_mm")?,
        v_mm: p3("v_mm")?,
    })
}

/// Adds references stored in `<name>.refs.json` next to a model snapshot to
/// `doc.refs` (so the texture mode works for library models).
fn load_refs_sidecar(doc: &mut Document, field: &Path) {
    let Some(json_path) = refs_sidecar(field) else {
        return;
    };
    let Ok(txt) = fs::read_to_string(&json_path) else {
        return;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return;
    };
    let dir = field.parent().unwrap_or(Path::new("."));
    let Some(arr) = v.get("refs").and_then(Value::as_array) else {
        return;
    };
    for r in arr {
        let view = r.get("view").and_then(Value::as_str).unwrap_or("front");
        let Some(img_rel) = r.get("image").and_then(Value::as_str) else {
            continue;
        };
        let img = dir.join(img_rel);
        let Some(rect) = rect_from_json(r) else {
            continue;
        };
        // The sidecar keeps the silhouette mask as its own PNG (beige shape on
        // a dark background); fall back to extracting it from the image.
        let mask = match r.get("mask").and_then(Value::as_str) {
            Some(mask_rel) => match sculpt_refs::load_rgb(&dir.join(mask_rel)) {
                Ok((mw, mh, mrgb)) if mw > 0 && mh > 0 => {
                    let data: Vec<bool> =
                        mrgb.as_chunks::<3>().0.iter().map(|c| c[0] > 128).collect();
                    Some(sculpt_refs::Mask::new(mw, mh, data))
                }
                _ => None,
            },
            None => None,
        };
        let Some(mask) = mask.or_else(|| sculpt_refs::load_mask(&img).ok()) else {
            continue;
        };
        let (w, h) = (mask.width, mask.height);
        let id = doc
            .refs
            .add(view, rect, &img.to_string_lossy(), mask.clone());
        if let Ok((rw, rh, rgb)) = sculpt_refs::load_rgb(&img)
            && rw == w
            && rh == h
        {
            doc.refs.set_rgb(id, rgb);
        }
    }
}

/// Writes `<name>.refs.json` + `<name>.ref*.png` for the references that have
/// RGB pixels; removes a stale sidecar when there are none.
fn save_refs_sidecar(doc: &Document, field: &Path) -> std::io::Result<()> {
    let dir = field.parent().unwrap_or(Path::new("."));
    let stem = field
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    for p in sidecar_ref_images(field) {
        let _ = fs::remove_file(p);
    }
    let with_rgb: Vec<&RefImage> = doc.refs.all().iter().filter(|r| r.rgb.is_some()).collect();
    if with_rgb.is_empty() {
        // No photo references left: clear the sidecar so it cannot point at
        // the image files that were just removed.
        fs::write(
            refs_sidecar(field).unwrap_or_else(|| dir.join("refs.json")),
            json!({"refs": []}).to_string(),
        )?;
        return Ok(());
    }
    let mut arr = Vec::new();
    for (i, r) in with_rgb.iter().enumerate() {
        let img_name = if i == 0 {
            format!("{stem}.ref.png")
        } else {
            format!("{stem}.ref{i}.png")
        };
        let png = sculpt_refs::encode_rgb_png(r.rgb.as_deref().unwrap_or(&[]), r.width, r.height);
        fs::write(dir.join(&img_name), png)?;
        let mask_name = if i == 0 {
            format!("{stem}.refmask.png")
        } else {
            format!("{stem}.refmask{i}.png")
        };
        fs::write(dir.join(&mask_name), sculpt_refs::mask_to_png(&r.mask))?;
        arr.push(json!({
            "view": r.view,
            "image": img_name,
            "mask": mask_name,
            "origin": r.rect.origin.to_array(),
            "u_mm": r.rect.u_mm.to_array(),
            "v_mm": r.rect.v_mm.to_array(),
        }));
    }
    fs::write(
        refs_sidecar(field).unwrap_or_else(|| dir.join("refs.json")),
        json!({"refs": arr}).to_string(),
    )
}

// ---------------------------------------------------------------------------
// Model library actions
// ---------------------------------------------------------------------------

fn open_model(state: &UiState, id: &str) -> Result<Value, String> {
    let path = library::resolve_model(&state.out_dir, id)
        .ok_or_else(|| format!("модель «{id}» не найдена"))?;
    let grid = field_io::read_field(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut doc = Document::from_grid(grid);
    load_refs_sidecar(&mut doc, &path);
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let regions = doc.grid().regions.len();
    let refs = doc.refs.len();
    {
        let mut s = lock_session(&state.shared);
        s.doc = doc;
        s.model_path = Some(path.clone());
    }
    state.local_gen.fetch_add(1, Ordering::Relaxed);
    history_reset(state, 0);
    touch_local(state);
    remember_clean_open(state, &path);
    Ok(
        json!({"ok": true, "name": name, "regions": regions, "refs": refs, "path": path.to_string_lossy().replace('\\', "/")}),
    )
}

fn new_model(state: &UiState, cell_mm: Option<f32>) -> Value {
    let h = cell_mm.unwrap_or(0.5).clamp(0.25, 2.0);
    {
        let mut s = lock_session(&state.shared);
        s.doc = Document::new(h, 4.0);
        s.model_path = None;
    }
    state.local_gen.fetch_add(1, Ordering::Relaxed);
    history_reset(state, 0);
    touch_local(state);
    forget_clean_open(state);
    json!({"ok": true, "cell_mm": h})
}

fn save_model(state: &UiState, name: &str) -> Result<Value, String> {
    let Some(path) = library::model_file(&state.out_dir, name) else {
        return Err("имя модели: 1..64 символов (буквы, цифры, пробел, - _ .), не с точки".into());
    };
    let _ = sync_published(state);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut s = lock_session(&state.shared);
    let tmp = path.with_extension("field.tmp");
    let n =
        field_io::write_field(&tmp, s.doc.grid()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    let _ = save_refs_sidecar(&s.doc, &path);
    s.model_path = Some(path.clone());
    drop(s);
    forget_clean_open(state);
    let clean = library::sanitize_name(name).unwrap_or_default();
    let id = format!("models/{clean}.field");
    let _ = fs::remove_file(library::preview_file(&state.out_dir, &id));
    touch_local(state);
    Ok(
        json!({"ok": true, "id": id, "name": clean, "path": path.to_string_lossy().replace('\\', "/"), "bytes": n}),
    )
}

fn delete_model(state: &UiState, id: &str) -> Result<Value, String> {
    let Some(m) = library::list_models(&state.out_dir)
        .into_iter()
        .find(|m| m.id == id || m.name == id)
    else {
        return Err(format!("модель «{id}» не найдена"));
    };
    if !m.removable {
        return Err("удалять можно только модели из каталога models/".into());
    }
    if let Some(cur) = lock_session(&state.shared).model_path.clone()
        && cur == m.path
    {
        return Err("модель открыта сейчас: сначала откройте другую".into());
    }
    for p in sidecar_ref_images(&m.path) {
        let _ = fs::remove_file(p);
    }
    let _ = fs::remove_file(library::preview_file(&state.out_dir, &m.id));
    fs::remove_file(&m.path).map_err(|e| format!("{}: {e}", m.path.display()))?;
    Ok(json!({"ok": true, "id": m.id, "name": m.name}))
}

fn model_preview(state: &UiState, id: &str) -> Option<Vec<u8>> {
    let m = library::list_models(&state.out_dir)
        .into_iter()
        .find(|m| m.id == id)?;
    let cache = library::preview_file(&state.out_dir, &m.id);
    if let Ok(meta) = fs::metadata(&cache)
        && let (Ok(cm), Ok(mm)) = (
            meta.modified(),
            fs::metadata(&m.path).and_then(|x| x.modified()),
        )
        && cm >= mm
        && let Ok(bytes) = fs::read(&cache)
    {
        return Some(bytes);
    }
    let grid = field_io::read_field(&m.path).ok()?;
    grid.bounds_mm()?;
    let opts = sculpt_render::RenderOptions {
        mode: sculpt_render::RenderMode::Clay,
        size_px: 320,
        extent_mm: None,
    };
    let dir = sculpt_render::parse_view("0.75,0.45,1.0").unwrap_or(Vec3::new(1.0, 1.0, 1.0));
    let img = sculpt_render::render_view(&grid, dir, &opts);
    if let Some(parent) = cache.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&cache, &img.png);
    Some(img.png)
}

fn apply_style(state: &UiState, v: &Value) -> Result<Value, String> {
    let region = v
        .get("region")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if region.is_empty() {
        return Err("region обязателен".into());
    }
    let reset = v.get("reset").and_then(Value::as_bool) == Some(true);
    let _ = sync_published(state);
    let mut s = lock_session(&state.shared);
    history_ensure(state, &s.doc);
    let g0 = s.doc.grid().clone();
    let Some(r) = g0.region_by_name(&region) else {
        return Err(format!("регион «{region}» не найден"));
    };
    let id = r.id;
    let mut g = g0;
    let (style, explicit, summary) = if reset {
        g.set_style(id, None);
        (
            g.style(id),
            false,
            format!("стиль региона «{region}» сброшен к умолчанию"),
        )
    } else {
        let mut st = g.style(id);
        if let Some(c) = v.get("color") {
            let color = if let Some(hex) = c.as_str() {
                RegionStyle::parse_hex(hex).ok_or_else(|| format!("цвет «{hex}» не #rrggbb"))?
            } else if let Some(a) = c.as_array()
                && a.len() == 3
            {
                [
                    a[0].as_u64().unwrap_or(0).min(255) as u8,
                    a[1].as_u64().unwrap_or(0).min(255) as u8,
                    a[2].as_u64().unwrap_or(0).min(255) as u8,
                ]
            } else {
                return Err("color: #rrggbb или [r,g,b]".into());
            };
            st.color = color;
        }
        if let Some(x) = v.get("roughness").and_then(Value::as_f64) {
            if !x.is_finite() {
                return Err("roughness должен быть числом".into());
            }
            st.roughness = x as f32;
        }
        if let Some(x) = v.get("metalness").and_then(Value::as_f64) {
            if !x.is_finite() {
                return Err("metalness должен быть числом".into());
            }
            st.metalness = x as f32;
        }
        let st = RegionStyle::new(st.color, st.roughness, st.metalness);
        g.set_style(id, Some(st));
        (
            st,
            true,
            format!(
                "стиль региона «{region}»: цвет {}, шероховатость {:.2}, металличность {:.2}",
                st.hex(),
                st.roughness,
                st.metalness
            ),
        )
    };
    s.doc.commit("region_style", summary, g);
    history_push(state, s.doc.current_id());
    touch_local(state);
    Ok(json!({
        "ok": true,
        "region": region,
        "region_id": id,
        "style": style_json(style, explicit),
        "rev": s.doc.current_id(),
    }))
}

// ---------------------------------------------------------------------------
// References: uploaded photos, listing and deletion
// ---------------------------------------------------------------------------

fn ref_item(r: &RefImage) -> Value {
    let frac = r.stats().foreground_frac;
    json!({
        "id": r.id,
        "view": r.view,
        "width": r.width,
        "height": r.height,
        "has_image": r.rgb.is_some(),
        "foreground_frac": (frac * 1000.0).round() / 1000.0,
        "world_rect_mm": {
            "origin": r.rect.origin.to_array(),
            "u_mm": r.rect.u_mm.to_array(),
            "v_mm": r.rect.v_mm.to_array(),
        },
        "preview": if r.rgb.is_some() {
            Some(format!("/api/ref/image?id={}", r.id))
        } else {
            None
        },
    })
}

fn refs_list(refs: &[RefImage]) -> Value {
    json!({"refs": refs.iter().map(ref_item).collect::<Vec<_>>()})
}

fn refs_json(state: &UiState) -> Value {
    let _ = sync_published(state);
    let s = lock_session(&state.shared);
    refs_list(s.doc.refs.all())
}

/// View names accepted for uploaded photos.
const REF_VIEWS: [&str; 5] = ["front", "right", "back", "left", "top"];

/// Model-space frame of a view: `(u_dir, v_dir, corner, extent_u, extent_v)` —
/// `u_dir` is image right, `v_dir` is image down (unit vectors), `corner` is
/// the world point of the model's bounding-box corner that becomes the image's
/// top-left, and the extents are the model sizes along u and v in mm.
fn ref_view_frame(view: &str, bmin: Vec3, bmax: Vec3) -> Option<(Vec3, Vec3, Vec3, f32, f32)> {
    let c = (bmin + bmax) * 0.5;
    let (dx, dy, dz) = (bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z);
    match view {
        "front" => Some((Vec3::X, -Vec3::Z, Vec3::new(bmin.x, c.y, bmax.z), dx, dz)),
        "back" => Some((-Vec3::X, -Vec3::Z, Vec3::new(bmax.x, c.y, bmax.z), dx, dz)),
        "right" => Some((Vec3::Y, -Vec3::Z, Vec3::new(c.x, bmin.y, bmax.z), dy, dz)),
        "left" => Some((-Vec3::Y, -Vec3::Z, Vec3::new(c.x, bmax.y, bmax.z), dy, dz)),
        "top" => Some((Vec3::X, -Vec3::Y, Vec3::new(bmin.x, bmax.y, c.z), dx, dy)),
        _ => None,
    }
}

/// Decodes an uploaded photo and adds it as the reference view `view`.
/// `fit = "silhouette"` maps the extracted silhouette's bounding box onto the
/// model's bounds in that view; `fit = "frame"` maps the whole photo frame.
/// An existing reference with the same view is replaced.
fn add_ref(state: &UiState, bytes: &[u8], view: &str, fit: &str) -> Result<Value, String> {
    let view = view.trim();
    if !REF_VIEWS.contains(&view) {
        return Err(format!("view: одно из {}", REF_VIEWS.join(", ")));
    }
    let fit = if fit.is_empty() { "silhouette" } else { fit };
    if !matches!(fit, "silhouette" | "frame") {
        return Err("fit: silhouette или frame".into());
    }
    if bytes.is_empty() {
        return Err("пустое изображение".into());
    }
    // Photos are kept at most 1536 px on the long side: plenty for texture
    // projection and silhouette fitting, small enough for the sidecar PNGs.
    let (w, h, rgb, mask_opt) =
        sculpt_refs::image_from_bytes(bytes, 1536).map_err(|e| e.to_string())?;
    let mask_auto = mask_opt.is_some();
    let mask = mask_opt.unwrap_or_else(|| sculpt_refs::Mask::filled(w, h, true));
    let _ = sync_published(state);
    let mut s = lock_session(&state.shared);
    history_ensure(state, &s.doc);
    // An empty document still accepts photos: the frame is a 100 mm cube.
    let (bmin, bmax) = match s.doc.grid().bounds_mm() {
        Some(b) => (b.min, b.max),
        None => (Vec3::splat(-50.0), Vec3::splat(50.0)),
    };
    let (u_dir, v_dir, corner, ext_u, ext_v) =
        ref_view_frame(view, bmin, bmax).ok_or("неизвестный вид")?;
    let (sx, sy, x0, y0) = match (fit, mask.bbox()) {
        ("silhouette", Some(bb)) => {
            let bw = (bb[2] - bb[0] + 1).max(1) as f32;
            let bh = (bb[3] - bb[1] + 1).max(1) as f32;
            (
                ext_u.max(1.0) / bw,
                ext_v.max(1.0) / bh,
                bb[0] as f32,
                bb[1] as f32,
            )
        }
        _ => (
            ext_u.max(1.0) / (w.max(1) as f32),
            ext_v.max(1.0) / (h.max(1) as f32),
            0.0,
            0.0,
        ),
    };
    let origin = corner - u_dir * (x0 * sx) - v_dir * (y0 * sy);
    let rect = WorldRect {
        origin,
        u_mm: u_dir * (w as f32 * sx),
        v_mm: v_dir * (h as f32 * sy),
    };
    let old: Vec<u32> = s
        .doc
        .refs
        .all()
        .iter()
        .filter(|r| r.view == view)
        .map(|r| r.id)
        .collect();
    let replaced = !old.is_empty();
    for id in old {
        s.doc.refs.remove(id);
    }
    let id = s.doc.refs.add(view, rect, "upload", mask.clone());
    s.doc.refs.set_rgb(id, rgb);
    if let Some(path) = s.model_path.clone() {
        let _ = save_refs_sidecar(&s.doc, &path);
    }
    let item = ref_item(s.doc.refs.get(id).expect("fresh reference"));
    let bbox_px = s.doc.refs.get(id).and_then(|r| r.stats().bbox_px);
    drop(s);
    touch_local(state);
    Ok(json!({
        "ok": true,
        "ref_id": id,
        "ref": item,
        "fit": fit,
        "mask_auto": mask_auto,
        "replaced": replaced,
        "bbox_px": bbox_px,
        "pixel_mm": [(sx * 1000.0).round() / 1000.0, (sy * 1000.0).round() / 1000.0],
    }))
}

fn delete_ref(state: &UiState, v: &Value) -> Result<Value, String> {
    let id = v
        .get("id")
        .and_then(Value::as_u64)
        .map(|x| x as u32)
        .ok_or("id обязателен")?;
    let _ = sync_published(state);
    let mut s = lock_session(&state.shared);
    if s.doc.refs.get(id).is_none() {
        return Err(format!("референс #{id} не найден"));
    }
    s.doc.refs.remove(id);
    if let Some(path) = s.model_path.clone() {
        let _ = save_refs_sidecar(&s.doc, &path);
    }
    let list = refs_list(s.doc.refs.all());
    drop(s);
    touch_local(state);
    Ok(json!({"ok": true, "removed": id, "refs": list["refs"]}))
}

// ---------------------------------------------------------------------------
// Undo history
// ---------------------------------------------------------------------------

fn history_json(state: &UiState) -> Value {
    let _ = sync_published(state);
    let s = lock_session(&state.shared);
    let doc = &s.doc;
    history_ensure(state, doc);
    let h = lock_history(state);
    let entries: Vec<Value> = h
        .entries
        .iter()
        .enumerate()
        .map(|(i, &rev)| match doc.revision(rev) {
            Ok(r) => {
                let delta = r.op.delta.map(|d| {
                    json!({
                        "volume_delta_mm3": (d.volume_delta_mm3 as f64 * 10.0).round() / 10.0,
                        "iou_prev": (d.iou_prev as f64 * 1000.0).round() / 1000.0,
                    })
                });
                json!({
                    "index": i,
                    "rev": rev,
                    "tool": r.op.tool,
                    "summary": r.op.summary,
                    "created_ms": r.created_ms,
                    "delta": delta,
                    "current": i == h.cursor,
                })
            }
            Err(_) => json!({
                "index": i, "rev": rev, "tool": "?", "summary": "ревизия недоступна",
                "current": i == h.cursor,
            }),
        })
        .collect();
    json!({
        "rev": doc.current_id(),
        "total_revisions": doc.len(),
        "cursor": h.cursor,
        "can_undo": h.cursor > 0,
        "can_redo": h.cursor + 1 < h.entries.len(),
        "entries": entries,
    })
}

fn history_restore(
    state: &UiState,
    index: Option<usize>,
    rev: Option<u32>,
) -> Result<Value, String> {
    let _ = sync_published(state);
    if index.is_none() && rev.is_none() {
        return Err("нужен index или rev".into());
    }
    let mut s = lock_session(&state.shared);
    history_ensure(state, &s.doc);
    let mut h = lock_history(state);
    let idx = match index {
        Some(i) => {
            if i >= h.entries.len() {
                return Err(format!("шаг {i} вне истории (всего {})", h.entries.len()));
            }
            i
        }
        None => {
            let r = rev.unwrap_or(0);
            match h.entries.iter().position(|&x| x == r) {
                Some(i) => i,
                None => {
                    s.doc.revision(r).map_err(|e| e.to_string())?;
                    // A document revision outside the timeline: make it the
                    // current step right after the cursor.
                    let cur = h.cursor;
                    h.entries.truncate(cur + 1);
                    h.entries.push(r);
                    h.cursor = h.entries.len() - 1;
                    h.cursor
                }
            }
        }
    };
    let target = h.entries[idx];
    if idx == h.cursor {
        return Ok(json!({
            "ok": true, "unchanged": true, "index": idx,
            "rev": s.doc.current_id(), "state_rev": target,
        }));
    }
    // Rollback appends a revision holding the target grid; the timeline keeps
    // its steps, so the rollback itself can be undone (redo).
    let summary = format!("возврат к шагу {} (ревизия {target})", idx);
    let new_rev = s.doc.rollback(target).map_err(|e| e.to_string())?;
    h.cursor = idx;
    drop(h);
    drop(s);
    touch_local(state);
    Ok(json!({
        "ok": true, "unchanged": false, "rev": new_rev,
        "state_rev": target, "index": idx, "summary": summary,
    }))
}

fn history_step(state: &UiState, delta: i32) -> Result<Value, String> {
    let _ = sync_published(state);
    let (cur, len) = {
        let s = lock_session(&state.shared);
        history_ensure(state, &s.doc);
        let h = lock_history(state);
        (h.cursor as i32, h.entries.len() as i32)
    };
    let target = cur + delta;
    if target < 0 {
        return Err("отменять нечего".into());
    }
    if target >= len {
        return Err("возвращать нечего".into());
    }
    history_restore(state, Some(target as usize), None)
}

/// Reference selected by `?id=` or `?view=` in the local session.
fn find_ref<'a>(
    s: &'a Session,
    params: &std::collections::BTreeMap<String, String>,
) -> Option<&'a RefImage> {
    let want_view = params.get("view").map(String::as_str);
    if let Some(id) = params.get("id").and_then(|v| v.parse::<u32>().ok()) {
        return s.doc.refs.get(id);
    }
    if let Some(v) = want_view {
        return s.doc.refs.by_view(v);
    }
    s.doc.refs.all().iter().find(|r| r.rgb.is_some())
}

fn ref_image_png(
    state: &UiState,
    params: &std::collections::BTreeMap<String, String>,
) -> Option<Vec<u8>> {
    let s = lock_session(&state.shared);
    let r = find_ref(&s, params)?;
    let rgb = r.rgb.as_ref()?;
    Some(sculpt_refs::encode_rgb_png(rgb, r.width, r.height))
}

/// Foreground (silhouette) mask of a reference as a PNG: white = subject.
fn ref_mask_png(
    state: &UiState,
    params: &std::collections::BTreeMap<String, String>,
) -> Option<Vec<u8>> {
    let s = lock_session(&state.shared);
    let r = find_ref(&s, params)?;
    Some(sculpt_refs::mask_to_png(&r.mask))
}

// ---------------------------------------------------------------------------
// HTTP routing
// ---------------------------------------------------------------------------

enum HttpReply {
    Json(Value),
    Bytes {
        content_type: &'static str,
        body: Vec<u8>,
        rev: Option<u32>,
    },
    Empty,
}

fn route(method: &str, path: &str, query: &str, body: &[u8], state: &UiState) -> HttpReply {
    let params = query_params(query);
    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => HttpReply::Bytes {
            content_type: "text/html; charset=utf-8",
            body: INDEX_HTML.as_bytes().to_vec(),
            rev: None,
        },
        ("GET", p) if p.starts_with("/vendor/") => {
            let file = match &p["/vendor/".len()..] {
                "three.module.js" => VENDOR_THREE,
                "addons/controls/OrbitControls.js" => VENDOR_ORBIT,
                "addons/loaders/GLTFLoader.js" => VENDOR_GLTF,
                "addons/utils/BufferGeometryUtils.js" => VENDOR_BGU,
                "addons/environments/RoomEnvironment.js" => VENDOR_ROOM_ENV,
                _ => {
                    return HttpReply::Json(json!({"ok": false, "error": "vendor file not found"}));
                }
            };
            HttpReply::Bytes {
                content_type: "text/javascript; charset=utf-8",
                body: file.as_bytes().to_vec(),
                rev: None,
            }
        }
        ("GET", "/api/meta") => {
            let view = current_view(state);
            let bounds = view.grid.bounds_mm().map(|b| {
                json!({
                    "min": v3_json(b.min.to_array()),
                    "max": v3_json(b.max.to_array()),
                })
            });
            let regions: Vec<Value> = view
                .grid
                .regions
                .iter()
                .map(|r| {
                    json!({
                        "id": r.id,
                        "name": r.name,
                        "parent": r.parent,
                        "locked": r.locked,
                        "style": style_json(view.grid.style(r.id), view.grid.style_raw(r.id).is_some()),
                    })
                })
                .collect();
            let criteria = lock_session(&state.shared).doc.criteria.len();
            let local = lock_session(&state.shared).model_path.clone();
            // evidence map summary of the opened library model (M5): `<name>_evidence.bin` sidecar
            let evidence_json = if view.published {
                Value::Null
            } else {
                evidence_sidecar_path(state, &view)
                    .and_then(|p| sculpt_pipeline::paint::read_evidence_header(&p).ok())
                    .map(|sum| {
                        let hints = sum.default_hints();
                        sum.json(&hints)
                    })
                    .unwrap_or(Value::Null)
            };
            let local_json = local.as_ref().map(|p| {
                let name = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let rel = p
                    .strip_prefix(&state.out_dir)
                    .map(|x| x.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|_| p.to_string_lossy().replace('\\', "/"));
                json!({"name": name, "id": rel, "path": p.to_string_lossy().replace('\\', "/"),
                       "evidence": evidence_json.clone()})
            });
            HttpReply::Json(json!({
                "rev": view.rev,
                "stamp": view.stamp,
                "published": view.published,
                "source": if view.published { "published" } else { "local" },
                "h_mm": view.grid.h,
                "band_cells": view.grid.band_cells,
                "bounds_mm": bounds,
                "regions": regions,
                "criteria": criteria,
                "local_model": local_json,
                "chat": {
                    "last_id": ui::last_id(&state.out_dir),
                    "pending": ui::pending(&state.out_dir).len(),
                },
                "agent": agent::meta_json(state),
            }))
        }
        ("GET", "/api/mesh.glb") => {
            let view = current_view(state);
            let cache_id = clean_cache_id(state, &view);
            if let Some(id) = &cache_id
                && let Some(bytes) = ui_cache_read(state, &format!("{id}.glb"))
            {
                return HttpReply::Bytes {
                    content_type: "model/gltf-binary",
                    body: bytes,
                    rev: Some(view.rev),
                };
            }
            let Some(mesh) = current_mesh(state) else {
                return HttpReply::Empty;
            };
            if mesh.triangles.is_empty() {
                return HttpReply::Empty;
            }
            match glb_bytes(&mesh) {
                Ok(bytes) => {
                    if let Some(id) = &cache_id {
                        ui_cache_write(state, &format!("{id}.glb"), &bytes);
                    }
                    HttpReply::Bytes {
                        content_type: "model/gltf-binary",
                        body: bytes,
                        rev: Some(view.rev),
                    }
                }
                Err(_) => HttpReply::Empty,
            }
        }
        ("GET", "/api/labels.bin") => {
            let view = current_view(state);
            {
                let cache = lock_view(state);
                if let Some(l) = &cache.labels {
                    return HttpReply::Bytes {
                        content_type: "application/octet-stream",
                        body: l.as_ref().clone(),
                        rev: Some(view.rev),
                    };
                }
            }
            let cache_id = clean_cache_id(state, &view);
            let cached = cache_id
                .as_deref()
                .and_then(|id| ui_cache_read(state, &format!("{id}.labels")));
            let bytes = match cached {
                Some(b) => b,
                None => {
                    let Some(mesh) = current_mesh(state) else {
                        return HttpReply::Empty;
                    };
                    let mut bytes = Vec::with_capacity(mesh.positions.len() * 2);
                    for p in &mesh.positions {
                        let id = region_label_at(&view.grid, p.to_array());
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                    if let Some(id) = &cache_id {
                        ui_cache_write(state, &format!("{id}.labels"), &bytes);
                    }
                    bytes
                }
            };
            let arc = Arc::new(bytes);
            lock_view(state).labels = Some(arc.clone());
            HttpReply::Bytes {
                content_type: "application/octet-stream",
                body: arc.as_ref().clone(),
                rev: Some(view.rev),
            }
        }
        ("GET", "/api/evidence.bin") => {
            // per-vertex evidence states (0 confirmed, 1 disputed, 2 synthetic, 3 hidden) of the
            // opened photo-pipeline model; 204 when the model has no evidence sidecar
            let view = current_view(state);
            {
                let cache = lock_view(state);
                if let Some(e) = &cache.evidence {
                    return HttpReply::Bytes {
                        content_type: "application/octet-stream",
                        body: e.as_ref().clone(),
                        rev: Some(view.rev),
                    };
                }
            }
            let cache_id = clean_cache_id(state, &view);
            if let Some(id) = &cache_id
                && let Some(b) = ui_cache_read(state, &format!("{id}.evidence"))
            {
                let arc = Arc::new(b);
                lock_view(state).evidence = Some(arc.clone());
                return HttpReply::Bytes {
                    content_type: "application/octet-stream",
                    body: arc.as_ref().clone(),
                    rev: Some(view.rev),
                };
            }
            let Some(mesh) = current_mesh(state) else {
                return HttpReply::Empty;
            };
            let Some(path) = evidence_sidecar_path(state, &view) else {
                return HttpReply::Empty;
            };
            let Ok((summary, cells)) = sculpt_pipeline::paint::read_evidence_bin(&path) else {
                return HttpReply::Empty;
            };
            let mut bytes = Vec::with_capacity(mesh.positions.len());
            for p in &mesh.positions {
                bytes.push(sculpt_pipeline::paint::evidence_state_at(
                    &cells,
                    *p,
                    summary.cell_h,
                ));
            }
            if let Some(id) = &cache_id {
                ui_cache_write(state, &format!("{id}.evidence"), &bytes);
            }
            let arc = Arc::new(bytes);
            lock_view(state).evidence = Some(arc.clone());
            HttpReply::Bytes {
                content_type: "application/octet-stream",
                body: arc.as_ref().clone(),
                rev: Some(view.rev),
            }
        }
        ("GET", "/api/albedo.bin") => {
            // per-vertex photo-projected albedo (sRGB, 3 bytes per vertex) of the opened
            // photo-pipeline model; 204 when the model has no albedo sidecar
            let view = current_view(state);
            {
                let cache = lock_view(state);
                if let Some(a) = &cache.albedo {
                    return HttpReply::Bytes {
                        content_type: "application/octet-stream",
                        body: a.as_ref().clone(),
                        rev: Some(view.rev),
                    };
                }
            }
            let cache_id = clean_cache_id(state, &view);
            if let Some(id) = &cache_id
                && let Some(b) = ui_cache_read(state, &format!("{id}.albedo"))
            {
                let arc = Arc::new(b);
                lock_view(state).albedo = Some(arc.clone());
                return HttpReply::Bytes {
                    content_type: "application/octet-stream",
                    body: arc.as_ref().clone(),
                    rev: Some(view.rev),
                };
            }
            let Some(mesh) = current_mesh(state) else {
                return HttpReply::Empty;
            };
            let Some(path) = albedo_sidecar_path(state, &view) else {
                return HttpReply::Empty;
            };
            let Ok(cells) = sculpt_pipeline::paint::read_albedo_bin(&path) else {
                return HttpReply::Empty;
            };
            let mut bytes = Vec::with_capacity(mesh.positions.len() * 3);
            for p in &mesh.positions {
                let c = sculpt_pipeline::paint::albedo_rgb_at(&cells, *p, view.grid.h)
                    .unwrap_or([128, 128, 128]);
                bytes.extend_from_slice(&c);
            }
            if let Some(id) = &cache_id {
                ui_cache_write(state, &format!("{id}.albedo"), &bytes);
            }
            let arc = Arc::new(bytes);
            lock_view(state).albedo = Some(arc.clone());
            HttpReply::Bytes {
                content_type: "application/octet-stream",
                body: arc.as_ref().clone(),
                rev: Some(view.rev),
            }
        }
        ("GET", "/api/messages") => {
            let since: u32 = params
                .get("since")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let view = current_view(state);
            let msgs: Vec<Value> = ui::messages_after(&state.out_dir, since)
                .iter()
                .map(|m| m.to_json())
                .collect();
            HttpReply::Json(json!({
                "rev": view.rev,
                "last_id": ui::last_id(&state.out_dir),
                "pending": ui::pending(&state.out_dir).len(),
                "messages": msgs,
            }))
        }
        ("POST", "/api/messages") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            let text = v.get("text").and_then(Value::as_str).unwrap_or("").trim();
            if text.is_empty() || text.chars().count() > 4000 {
                return HttpReply::Json(
                    json!({"ok": false, "error": "text: 1..4000 characters required"}),
                );
            }
            let selection = v.get("selection").filter(|s| s.is_object()).cloned();
            let view = current_view(state);
            let msg = ui::post_user(&state.out_dir, text, selection, view.rev);
            HttpReply::Json(json!({"ok": true, "message": msg.to_json(), "rev": view.rev}))
        }
        ("GET", "/api/pick") => {
            let axis = |k: &str| -> Option<f32> {
                params
                    .get(k)
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|x| x.is_finite())
            };
            let (Some(x), Some(y), Some(z)) = (axis("x"), axis("y"), axis("z")) else {
                return HttpReply::Json(
                    json!({"ok": false, "error": "query x, y, z (mm) required"}),
                );
            };
            let view = current_view(state);
            let id = region_label_at(&view.grid, [x, y, z]);
            HttpReply::Json(json!({
                "ok": true,
                "rev": view.rev,
                "region_id": id,
                "region": region_name(&view.grid, id),
                "point_mm": v3_json([x, y, z]),
            }))
        }
        ("GET", "/api/raycast") => {
            let f = |k: &str| -> Option<f32> {
                params
                    .get(k)
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|x| x.is_finite())
            };
            let (Some(ox), Some(oy), Some(oz), Some(dx), Some(dy), Some(dz)) =
                (f("ox"), f("oy"), f("oz"), f("dx"), f("dy"), f("dz"))
            else {
                return HttpReply::Json(
                    json!({"ok": false, "error": "query ox, oy, oz, dx, dy, dz (mm) required"}),
                );
            };
            let dir = Vec3::new(dx, dy, dz);
            if dir.length_squared() < 1e-12 {
                return HttpReply::Json(json!({"ok": false, "error": "zero ray direction"}));
            }
            let max_mm = f("max").unwrap_or(0.0).clamp(0.0, 5000.0);
            let view = current_view(state);
            let hits = sculpt_measure::raycast(
                &view.grid,
                Vec3::new(ox, oy, oz),
                dir,
                max_mm,
                sculpt_measure::RayMode::First,
            );
            match hits.first() {
                Some(hit) => HttpReply::Json(json!({
                    "ok": true,
                    "hit": true,
                    "rev": view.rev,
                    "point_mm": v3_json(hit.point.to_array()),
                    "normal": [
                        (hit.normal.x * 1000.0).round() / 1000.0,
                        (hit.normal.y * 1000.0).round() / 1000.0,
                        (hit.normal.z * 1000.0).round() / 1000.0,
                    ],
                    "region_id": hit.region,
                    "region": region_name(&view.grid, hit.region),
                    "t_mm": (hit.t_mm * 100.0).round() / 100.0,
                })),
                None => HttpReply::Json(json!({"ok": true, "hit": false, "rev": view.rev})),
            }
        }
        ("GET", "/api/refs") => HttpReply::Json(refs_json(state)),
        ("GET", "/api/ref/image") => match ref_image_png(state, &params) {
            Some(png) => HttpReply::Bytes {
                content_type: "image/png",
                body: png,
                rev: None,
            },
            None => HttpReply::Empty,
        },
        ("GET", "/api/ref/mask") => match ref_mask_png(state, &params) {
            Some(png) => HttpReply::Bytes {
                content_type: "image/png",
                body: png,
                rev: None,
            },
            None => HttpReply::Empty,
        },
        ("POST", "/api/refs/add") => {
            let view = params.get("view").map(String::as_str).unwrap_or("front");
            let fit = params
                .get("fit")
                .map(String::as_str)
                .unwrap_or("silhouette");
            HttpReply::Json(match add_ref(state, body, view, fit) {
                Ok(j) => j,
                Err(e) => json!({"ok": false, "error": e}),
            })
        }
        ("POST", "/api/refs/delete") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            HttpReply::Json(match delete_ref(state, &v) {
                Ok(j) => j,
                Err(e) => json!({"ok": false, "error": e}),
            })
        }
        ("GET", "/api/history") => HttpReply::Json(history_json(state)),
        ("POST", "/api/history/restore") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            let index = v.get("index").and_then(Value::as_u64).map(|x| x as usize);
            let rev = v.get("rev").and_then(Value::as_u64).map(|x| x as u32);
            HttpReply::Json(match history_restore(state, index, rev) {
                Ok(j) => j,
                Err(e) => json!({"ok": false, "error": e}),
            })
        }
        ("POST", "/api/history/undo") => HttpReply::Json(match history_step(state, -1) {
            Ok(j) => j,
            Err(e) => json!({"ok": false, "error": e}),
        }),
        ("POST", "/api/history/redo") => HttpReply::Json(match history_step(state, 1) {
            Ok(j) => j,
            Err(e) => json!({"ok": false, "error": e}),
        }),
        ("GET", "/api/agents") => HttpReply::Json(agent::agents_json(state)),
        ("POST", "/api/agents/probe") => {
            let v: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
            let ids: Vec<String> = v
                .get("ids")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            let force = v.get("force").and_then(Value::as_bool).unwrap_or(false);
            HttpReply::Json(agent::probe_agents(state, &ids, force))
        }
        ("POST", "/api/agent") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            let id = v.get("id").and_then(Value::as_str).unwrap_or("external");
            HttpReply::Json(match agent::select_agent(state, id) {
                Ok(j) => j,
                Err(e) => json!({"ok": false, "error": e}),
            })
        }
        ("GET", "/api/models") => {
            let cur = lock_session(&state.shared).model_path.clone();
            let models: Vec<Value> = library::list_models(&state.out_dir)
                .iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "name": m.name,
                        "dir": m.dir,
                        "size_kb": (m.size_bytes as f64 / 102.4).round() / 10.0,
                        "modified_ms": m.modified_ms,
                        "removable": m.removable,
                        "current": cur.as_deref() == Some(m.path.as_path()),
                        "preview": format!("/api/models/preview?id={}&t={}", url_encode(&m.id), m.modified_ms),
                    })
                })
                .collect();
            HttpReply::Json(json!({
                "models": models,
                "library_dir": library::models_dir(&state.out_dir).to_string_lossy().replace('\\', "/"),
            }))
        }
        ("GET", "/api/models/preview") => {
            let id = params.get("id").map(String::as_str).unwrap_or("");
            match model_preview(state, id) {
                Some(png) => HttpReply::Bytes {
                    content_type: "image/png",
                    body: png,
                    rev: None,
                },
                None => HttpReply::Empty,
            }
        }
        ("POST", p) if p.starts_with("/api/models/") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            let id = v.get("id").and_then(Value::as_str).unwrap_or("");
            let name = v.get("name").and_then(Value::as_str).unwrap_or("");
            let res = match p {
                "/api/models/open" => open_model(state, id),
                "/api/models/save" => save_model(state, name),
                "/api/models/delete" => delete_model(state, id),
                "/api/models/new" => {
                    let h = v.get("cell_mm").and_then(Value::as_f64).map(|x| x as f32);
                    Ok(new_model(state, h))
                }
                _ => Err("unknown models action".into()),
            };
            HttpReply::Json(match res {
                Ok(mut j) => {
                    if let Value::Object(m) = &mut j {
                        m.insert("ok".into(), json!(true));
                    }
                    j
                }
                Err(e) => json!({"ok": false, "error": e}),
            })
        }
        ("POST", "/api/style") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            HttpReply::Json(match apply_style(state, &v) {
                Ok(j) => j,
                Err(e) => json!({"ok": false, "error": e}),
            })
        }
        ("POST", "/api/render") => {
            if body.len() < 8 || &body[..4] != b"\x89PNG" {
                return HttpReply::Json(json!({"ok": false, "error": "PNG body required"}));
            }
            let dir = state.out_dir.join("renders");
            if let Err(e) = fs::create_dir_all(&dir) {
                return HttpReply::Json(json!({"ok": false, "error": e.to_string()}));
            }
            let file = dir.join(format!("render_{}.png", now_ms()));
            match fs::write(&file, body) {
                Ok(()) => HttpReply::Json(json!({
                    "ok": true,
                    "path": file.to_string_lossy().replace('\\', "/"),
                    "bytes": body.len(),
                })),
                Err(e) => HttpReply::Json(json!({"ok": false, "error": e.to_string()})),
            }
        }
        ("POST", "/api/pipeline/upload") => {
            let view = params
                .get("view")
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty() && s != "auto");
            if let Some(v) = &view
                && !matches!(v.as_str(), "front" | "left" | "right" | "back")
            {
                return HttpReply::Json(
                    json!({"ok": false, "error": {"code": "INVALID_ARGS", "message": "view must be front|left|right|back (or omitted in auto mode)"}}),
                );
            }
            let ext = if body.starts_with(&[0x89, b'P', b'N', b'G']) {
                "png"
            } else if body.starts_with(&[0xFF, 0xD8]) {
                "jpg"
            } else if body.starts_with(b"BM") {
                "bmp"
            } else {
                let e = params
                    .get("ext")
                    .map(|x| x.to_ascii_lowercase())
                    .unwrap_or_default();
                match e.as_str() {
                    "png" => "png",
                    "jpg" | "jpeg" => "jpg",
                    "bmp" => "bmp",
                    _ => "bin",
                }
            };
            if ext == "bin" || body.is_empty() {
                return HttpReply::Json(
                    json!({"ok": false, "error": {"code": "INVALID_ARGS", "message": "PNG, JPEG or BMP image body expected"}}),
                );
            }
            let dir = state.out_dir.join("pipeline").join("uploads");
            if let Err(e) = fs::create_dir_all(&dir) {
                return HttpReply::Json(
                    json!({"ok": false, "error": {"code": "IO", "message": e.to_string()}}),
                );
            }
            let tag = view.clone().unwrap_or_else(|| "photo".to_string());
            let seq = UPLOAD_SEQ.fetch_add(1, Ordering::Relaxed);
            let file = dir.join(format!("{}_{}_{}.{ext}", now_ms(), seq, tag));
            match fs::write(&file, body) {
                Ok(()) => HttpReply::Json(json!({
                    "ok": true,
                    "view": view,
                    "path": file.to_string_lossy().replace('\\', "/"),
                    "bytes": body.len(),
                })),
                Err(e) => HttpReply::Json(
                    json!({"ok": false, "error": {"code": "IO", "message": e.to_string()}}),
                ),
            }
        }
        ("GET", "/api/pipeline/models") => {
            HttpReply::Json(dispatch_data(state, "pipeline_models", json!({})))
        }
        ("GET", "/api/pipeline/status") => {
            let args = match params.get("job_id") {
                Some(id) if !id.is_empty() => json!({ "job_id": id }),
                _ => json!({}),
            };
            HttpReply::Json(dispatch_data(state, "pipeline_status", args))
        }
        ("POST", "/api/pipeline/run") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            HttpReply::Json(dispatch_data(state, "pipeline_run", v))
        }
        ("POST", "/api/pipeline/cancel") => {
            let Ok(v) = serde_json::from_slice::<Value>(body) else {
                return HttpReply::Json(json!({"ok": false, "error": "invalid JSON body"}));
            };
            let id = v.get("job_id").and_then(Value::as_str).unwrap_or("");
            HttpReply::Json(dispatch_data(
                state,
                "pipeline_cancel",
                json!({ "job_id": id }),
            ))
        }
        _ => HttpReply::Json(json!({"ok": false, "error": "not found"})),
    }
}

/// Runs a registry command for the studio API and flattens the response into a plain JSON object:
/// `{ok:true, ...data, summary}` or `{ok:false, error:{code,message}}`.
fn dispatch_data(state: &UiState, name: &str, args: Value) -> Value {
    let resp = {
        let mut session = lock_session(&state.shared);
        sculpt_ops::dispatch(&mut session, name, args)
    };
    if resp.ok {
        match resp.data {
            Some(Value::Object(mut m)) => {
                m.insert("ok".into(), json!(true));
                if let Some(s) = resp.summary {
                    m.insert("summary".into(), json!(s));
                }
                Value::Object(m)
            }
            Some(d) => json!({"ok": true, "data": d, "summary": resp.summary}),
            None => json!({"ok": true, "summary": resp.summary}),
        }
    } else {
        let err = resp
            .error
            .map(|e| json!({"code": e.code, "message": e.message}))
            .unwrap_or_else(|| json!({"code": "ERROR", "message": "failed"}));
        json!({"ok": false, "error": err})
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn handle_conn(mut stream: TcpStream, state: &UiState) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(120)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse().unwrap_or(0).min(64 << 20);
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    let reply = route(&method, path, query, &body, state);
    match reply {
        HttpReply::Empty => {
            write!(
                stream,
                "HTTP/1.1 204 No Content\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
            )?;
        }
        HttpReply::Json(v) => {
            let bytes = serde_json::to_vec(&v).unwrap_or_else(|_| b"{}".to_vec());
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
                bytes.len()
            )?;
            stream.write_all(&bytes)?;
        }
        HttpReply::Bytes {
            content_type,
            body,
            rev,
        } => {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n",
                body.len()
            )?;
            if let Some(rev) = rev {
                write!(stream, "X-Sculpt-Rev: {rev}\r\n")?;
            }
            write!(stream, "\r\n")?;
            stream.write_all(&body)?;
        }
    }
    stream.flush()
}

/// Starts the UI server on `127.0.0.1:port` (`0` = any free port) in a
/// background thread. The thread lives until the process exits.
pub fn start(shared: Arc<Mutex<Session>>, port: u16) -> std::io::Result<UiHandle> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let addr = listener.local_addr()?;
    let out_dir = {
        let s = lock_session(&shared);
        s.out_dir.clone()
    };
    let state = Arc::new(UiState {
        publish_dir: out_dir.join("ui_published"),
        out_dir,
        shared,
        view: Mutex::new(ViewCache::default()),
        local_touched_ms: AtomicU64::new(0),
        local_gen: AtomicU64::new(0),
        history: Mutex::new(Timeline::default()),
        agent_cache: Mutex::new(AgentCache::default()),
        agent_health: Arc::new(Mutex::new(HealthCache::default())),
        builtin_agent: AtomicBool::new(false),
        agent_busy: AtomicBool::new(false),
        clean_open: Mutex::new(None),
    });
    eprintln!("ai-sculpt UI: http://{addr}");
    let server_state = state.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let state = server_state.clone();
            std::thread::spawn(move || {
                let _ = handle_conn(stream, &state);
            });
        }
    });
    Ok(UiHandle { addr, state })
}
