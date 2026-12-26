//! Local web UI server (std-only HTTP/1.1) for ai-sculpt.
//!
//! The page (`ui.html`, three.js viewer + chat) is served from the same
//! origin as the JSON API, so no CORS is needed:
//!
//! * `GET /` — the single-page app;
//! * `GET /api/meta` — revision, bounds, regions, chat counters;
//! * `GET /api/mesh.glb` — the current mesh as binary glTF (metres);
//! * `GET /api/labels.bin` — `u16` LE region label per mesh vertex;
//! * `GET /api/messages?since=N` — chat messages with id > N;
//! * `POST /api/messages` — `{text, selection?}`: a user comment for the agent;
//! * `GET /api/pick?x=&y=&z=` — region at a world point (mm).
//!
//! **Shared state.** OpenCode may run several pooled MCP workers with the same
//! `--out` directory; only one of them binds the UI port. Therefore the model
//! shown here comes from `<out>/ui_published/published.field` + `published.json`
//! (written atomically by every worker that handles an agent tool call), with
//! the server's own session as a fallback (standalone `sculpt ui` /
//! `ai-sculpt-gui`). Chat messages live in `<out>/ui_inbox.json` (see
//! `sculpt_ops::ui_bridge`), so the browser, the UI server and any MCP worker
//! share one dialogue.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use glam::IVec3;
use sculpt_ops::{Session, ui};
use sculpt_sdf::{Grid, Mesh, export::glb_bytes, field_io};
use serde_json::{Value, json};

const INDEX_HTML: &str = include_str!("ui.html");

/// Address of a running UI server.
#[derive(Clone, Debug)]
pub struct UiHandle {
    pub addr: SocketAddr,
}

impl UiHandle {
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

struct UiState {
    shared: Arc<Mutex<Session>>,
    /// `<out>` directory shared by all workers (chat inbox lives here).
    out_dir: PathBuf,
    /// `<out>/ui_published` written by MCP workers after each edit.
    publish_dir: PathBuf,
    view: Mutex<ViewCache>,
}

#[derive(Default)]
struct ViewCache {
    /// Key of the cached published model: `(rev, published)`.
    key: Option<(u32, bool)>,
    grid: Option<Grid>,
    mesh: Option<Arc<Mesh>>,
    labels: Option<Arc<Vec<u8>>>,
}

fn lock_session(shared: &Mutex<Session>) -> MutexGuard<'_, Session> {
    shared.lock().unwrap_or_else(|p| p.into_inner())
}

fn lock_view(state: &UiState) -> MutexGuard<'_, ViewCache> {
    state.view.lock().unwrap_or_else(|p| p.into_inner())
}

fn published_rev(publish_dir: &Path) -> Option<u32> {
    let text = fs::read_to_string(publish_dir.join("published.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    v.get("rev").and_then(Value::as_u64).map(|r| r as u32)
}

/// Current model for the UI: the published snapshot when a worker has written
/// one, otherwise the server session's own document.
fn current_view(state: &UiState) -> (Grid, u32, bool) {
    let mut cache = lock_view(state);
    if let Some(rev) = published_rev(&state.publish_dir) {
        let key = (rev, true);
        if cache.key != Some(key) {
            let file = state.publish_dir.join("published.field");
            if let Ok(grid) = field_io::read_field(&file) {
                cache.key = Some(key);
                cache.grid = Some(grid);
                cache.mesh = None;
                cache.labels = None;
            }
        }
        if cache.key == Some(key)
            && let Some(grid) = &cache.grid
        {
            return (grid.clone(), rev, true);
        }
    }
    let s = lock_session(&state.shared);
    let rev = s.doc.current_id();
    let key = (rev, false);
    if cache.key != Some(key) {
        cache.key = Some(key);
        cache.grid = Some(s.doc.grid().clone());
        cache.mesh = None;
        cache.labels = None;
    }
    (
        cache.grid.clone().unwrap_or_else(|| s.doc.grid().clone()),
        rev,
        false,
    )
}

/// Mesh of the current view (cached per revision).
fn current_mesh(state: &UiState) -> Option<Arc<Mesh>> {
    let (grid, _, _) = current_view(state);
    let mut cache = lock_view(state);
    if let Some(m) = &cache.mesh {
        return Some(m.clone());
    }
    let mesh = Arc::new(grid.extract_mesh());
    cache.mesh = Some(mesh.clone());
    Some(mesh)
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
        ("GET", "/api/meta") => {
            let (grid, rev, published) = current_view(state);
            let bounds = grid.bounds_mm().map(|b| {
                json!({
                    "min": v3_json(b.min.to_array()),
                    "max": v3_json(b.max.to_array()),
                })
            });
            let regions: Vec<Value> = grid
                .regions
                .iter()
                .map(
                    |r| json!({"id": r.id, "name": r.name, "parent": r.parent, "locked": r.locked}),
                )
                .collect();
            let criteria = lock_session(&state.shared).doc.criteria.len();
            HttpReply::Json(json!({
                "rev": rev,
                "published": published,
                "h_mm": grid.h,
                "band_cells": grid.band_cells,
                "bounds_mm": bounds,
                "regions": regions,
                "criteria": criteria,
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
            let (grid, rev, _) = current_view(state);
            let Some(mesh) = current_mesh(state) else {
                return HttpReply::Empty;
            };
            let mut cache = lock_view(state);
            if let Some(l) = &cache.labels {
                return HttpReply::Bytes {
                    content_type: "application/octet-stream",
                    body: l.as_ref().clone(),
                    rev: Some(rev),
                };
            }
            let mut bytes = Vec::with_capacity(mesh.positions.len() * 2);
            for p in &mesh.positions {
                let id = region_label_at(&grid, p.to_array());
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            cache.labels = Some(Arc::new(bytes.clone()));
            HttpReply::Bytes {
                content_type: "application/octet-stream",
                body: bytes,
                rev: Some(rev),
            }
        }
        ("GET", "/api/messages") => {
            let since: u32 = params
                .get("since")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let (_, rev, _) = current_view(state);
            let msgs: Vec<Value> = ui::messages_after(&state.out_dir, since)
                .iter()
                .map(|m| m.to_json())
                .collect();
            HttpReply::Json(json!({
                "rev": rev,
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
            let (_, rev, _) = current_view(state);
            let msg = ui::post_user(&state.out_dir, text, selection, rev);
            HttpReply::Json(json!({"ok": true, "message": msg.to_json(), "rev": rev}))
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
            let (grid, rev, _) = current_view(state);
            let id = region_label_at(&grid, [x, y, z]);
            HttpReply::Json(json!({
                "ok": true,
                "rev": rev,
                "region_id": id,
                "region": region_name(&grid, id),
                "point_mm": v3_json([x, y, z]),
            }))
        }
        _ => HttpReply::Json(json!({"ok": false, "error": "not found"})),
    }
}

fn handle_conn(mut stream: TcpStream, state: &UiState) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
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
            content_length = v.trim().parse().unwrap_or(0).min(1 << 20);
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
    });
    eprintln!("ai-sculpt UI: http://{addr}");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let state = state.clone();
            std::thread::spawn(move || {
                let _ = handle_conn(stream, &state);
            });
        }
    });
    Ok(UiHandle { addr })
}
