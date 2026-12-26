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
//! * `GET /api/mesh.glb`, `GET /api/labels.bin`, `GET /api/pick?x&y&z`,
//!   `GET /api/raycast?ox&oy&oz&dx&dy&dz&max` (first SDF surface hit + normal,
//!   used by the brush cursor and brush painting).
//!
//! Styles and library:
//!
//! * `POST /api/style` — `{region, color?, roughness?, metalness?, reset?}`;
//! * `GET /api/models` — library list (`<out>/models/*.field`, `<out>/*.field`);
//! * `POST /api/models/open|save|new|delete`, `GET /api/models/preview?id=`;
//! * `GET /api/refs`, `GET /api/ref/image?view=`, `GET /api/ref/mask?view=` —
//!   reference images for the projected-texture surface mode;
//! * `POST /api/render` — PNG body saved to `<out>/renders/render_<ms>.png`.
//!
//! Chat:
//!
//! * `GET /api/messages?since=N`, `POST /api/messages`.
//!
//! **Two sources, latest edit wins.** A UI server has its own session (local
//! model: opened from the library, style edits) and also sees snapshots
//! published by MCP workers (`<out>/ui_published/published.field` +
//! `published.json`). The published snapshot is shown while its file is newer
//! than the last local action (or the server was never claimed locally); any
//! local action (open, new, style, save, `claim_local` of the desktop app)
//! switches the view to the local session. Local edits first adopt the shown
//! published snapshot, so styling a model an agent just built continues from
//! that model. Chat messages live in `<out>/ui_inbox.json` (shared by every
//! process).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
        }
        self.state.local_gen.fetch_add(1, Ordering::Relaxed);
        set_local_model(&self.state, Some(path.to_path_buf()));
        touch_local(&self.state);
        Ok(())
    }

    /// Path of the model currently open in the local session.
    pub fn local_model_path(&self) -> Option<PathBuf> {
        lock_local_model(&self.state).clone()
    }

    /// Revision of the local session.
    pub fn local_rev(&self) -> u32 {
        lock_session(&self.state.shared).doc.current_id()
    }

    /// True when the UI currently shows the local session (not a published snapshot).
    pub fn showing_local(&self) -> bool {
        !current_view(&self.state).published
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

struct UiState {
    shared: Arc<Mutex<Session>>,
    /// `<out>` directory shared by all workers (chat inbox, library, renders).
    out_dir: PathBuf,
    /// `<out>/ui_published` written by MCP workers after each edit.
    publish_dir: PathBuf,
    view: Mutex<ViewCache>,
    /// Wall-clock ms of the last local action; a published snapshot newer
    /// than this is shown instead of the local session.
    local_touched_ms: AtomicU64,
    /// Generation of the local document (bumped when the document is replaced).
    local_gen: AtomicU64,
    /// `.field` path of the model open in the local session (`None` = unsaved).
    local_model: Mutex<Option<PathBuf>>,
}

#[derive(Default)]
struct ViewCache {
    /// Cache key: `(rev, stamp, published)`.
    key: Option<(u32, u64, bool)>,
    grid: Option<Grid>,
    mesh: Option<Arc<Mesh>>,
    labels: Option<Arc<Vec<u8>>>,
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

fn lock_session(shared: &Mutex<Session>) -> MutexGuard<'_, Session> {
    shared.lock().unwrap_or_else(|p| p.into_inner())
}

fn lock_view(state: &UiState) -> MutexGuard<'_, ViewCache> {
    state.view.lock().unwrap_or_else(|p| p.into_inner())
}

fn lock_local_model(state: &UiState) -> MutexGuard<'_, Option<PathBuf>> {
    state.local_model.lock().unwrap_or_else(|p| p.into_inner())
}

fn touch_local(state: &UiState) {
    state.local_touched_ms.store(now_ms(), Ordering::Relaxed);
}

fn set_local_model(state: &UiState, path: Option<PathBuf>) {
    *lock_local_model(state) = path;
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
    let mesh = Arc::new(grid.extract_mesh());
    let mut cache = lock_view(state);
    if cache.key == Some(key) {
        cache.mesh = Some(mesh.clone());
    }
    Some(mesh)
}

/// If the UI shows a published snapshot, loads it into the local session so a
/// local edit continues from the shown model.
fn adopt_published(state: &UiState) {
    if !published_wins(state) {
        return;
    }
    if let Ok(grid) = field_io::read_field(state.publish_dir.join("published.field")) {
        {
            let mut s = lock_session(&state.shared);
            s.doc = Document::from_grid(grid);
        }
        state.local_gen.fetch_add(1, Ordering::Relaxed);
        // The agent's model is not a file of the library: keep autosave away.
        set_local_model(state, None);
    }
}

/// Region label at a world point (mm): the most frequent non-zero label among
/// the 3x3x3 cells around the point, or 0 (`body`) when there is none.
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
    }
    state.local_gen.fetch_add(1, Ordering::Relaxed);
    set_local_model(state, Some(path.clone()));
    touch_local(state);
    Ok(
        json!({"ok": true, "name": name, "regions": regions, "refs": refs, "path": path.to_string_lossy().replace('\\', "/")}),
    )
}

fn new_model(state: &UiState, cell_mm: Option<f32>) -> Value {
    let h = cell_mm.unwrap_or(0.5).clamp(0.25, 2.0);
    {
        let mut s = lock_session(&state.shared);
        s.doc = Document::new(h, 4.0);
    }
    state.local_gen.fetch_add(1, Ordering::Relaxed);
    set_local_model(state, None);
    touch_local(state);
    json!({"ok": true, "cell_mm": h})
}

fn save_model(state: &UiState, name: &str) -> Result<Value, String> {
    let Some(path) = library::model_file(&state.out_dir, name) else {
        return Err("имя модели: 1..64 символов (буквы, цифры, пробел, - _ .), не с точки".into());
    };
    adopt_published(state);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let s = lock_session(&state.shared);
    let tmp = path.with_extension("field.tmp");
    let n =
        field_io::write_field(&tmp, s.doc.grid()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    let _ = save_refs_sidecar(&s.doc, &path);
    drop(s);
    let clean = library::sanitize_name(name).unwrap_or_default();
    let id = format!("models/{clean}.field");
    let _ = fs::remove_file(library::preview_file(&state.out_dir, &id));
    set_local_model(state, Some(path.clone()));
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
    if let Some(cur) = lock_local_model(state).clone()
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
    adopt_published(state);
    let mut s = lock_session(&state.shared);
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
    touch_local(state);
    Ok(json!({
        "ok": true,
        "region": region,
        "region_id": id,
        "style": style_json(style, explicit),
        "rev": s.doc.current_id(),
    }))
}

fn refs_json(state: &UiState) -> Value {
    if published_wins(state) {
        // Published snapshots carry geometry only; references live in the
        // local session of the desktop app.
        return refs_list(&[]);
    }
    let s = lock_session(&state.shared);
    refs_list(s.doc.refs.all())
}

fn refs_list(refs: &[RefImage]) -> Value {
    let items: Vec<Value> = refs
        .iter()
        .map(|r| {
            json!({
                "id": r.id,
                "view": r.view,
                "width": r.width,
                "height": r.height,
                "has_image": r.rgb.is_some(),
                "world_rect_mm": {
                    "origin": r.rect.origin.to_array(),
                    "u_mm": r.rect.u_mm.to_array(),
                    "v_mm": r.rect.v_mm.to_array(),
                },
            })
        })
        .collect();
    json!({"refs": items})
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
    if published_wins(state) {
        return None;
    }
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
    if published_wins(state) {
        return None;
    }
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
            let local = lock_local_model(state).clone();
            let local_json = local.as_ref().map(|p| {
                let name = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let rel = p
                    .strip_prefix(&state.out_dir)
                    .map(|x| x.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|_| p.to_string_lossy().replace('\\', "/"));
                json!({"name": name, "id": rel, "path": p.to_string_lossy().replace('\\', "/")})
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
            }))
        }
        ("GET", "/api/mesh.glb") => {
            let Some(mesh) = current_mesh(state) else {
                return HttpReply::Empty;
            };
            if mesh.triangles.is_empty() {
                return HttpReply::Empty;
            }
            let rev = lock_view(state).key.map(|k| k.0);
            match glb_bytes(&mesh) {
                Ok(bytes) => HttpReply::Bytes {
                    content_type: "model/gltf-binary",
                    body: bytes,
                    rev,
                },
                Err(_) => HttpReply::Empty,
            }
        }
        ("GET", "/api/labels.bin") => {
            let view = current_view(state);
            let Some(mesh) = current_mesh(state) else {
                return HttpReply::Empty;
            };
            let mut cache = lock_view(state);
            if let Some(l) = &cache.labels {
                return HttpReply::Bytes {
                    content_type: "application/octet-stream",
                    body: l.as_ref().clone(),
                    rev: Some(view.rev),
                };
            }
            let mut bytes = Vec::with_capacity(mesh.positions.len() * 2);
            for p in &mesh.positions {
                let id = region_label_at(&view.grid, p.to_array());
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            cache.labels = Some(Arc::new(bytes.clone()));
            HttpReply::Bytes {
                content_type: "application/octet-stream",
                body: bytes,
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
        ("GET", "/api/models") => {
            let cur = lock_local_model(state).clone();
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
        _ => HttpReply::Json(json!({"ok": false, "error": "not found"})),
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
        local_model: Mutex::new(None),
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
