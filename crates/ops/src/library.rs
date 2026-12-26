//! Model library: `.field` snapshots available under the output directory.
//!
//! The library lives in `<out>/models/*.field`; `.field` files directly in
//! `<out>` are listed as well so ad-hoc snapshots (`export_field out/x.field`)
//! are visible. Saved models are plain field snapshots, so the same files open
//! in the desktop window, the web UI and MCP agents.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// One model file of the library.
#[derive(Clone, Debug)]
pub struct ModelEntry {
    /// Stable id: path relative to `<out>` with forward slashes (`models/sun.field`).
    pub id: String,
    /// Display name (file stem).
    pub name: String,
    /// Absolute or `<out>`-relative path on disk.
    pub path: PathBuf,
    /// `models` for the library directory, `out` for files in `<out>` itself.
    pub dir: &'static str,
    pub size_bytes: u64,
    /// Modification time in milliseconds since the Unix epoch.
    pub modified_ms: u64,
    /// True when the file lives in `<out>/models` (safe to delete from the UI).
    pub removable: bool,
}

/// `<out>/models` — the library directory (created on save).
pub fn models_dir(out_dir: &Path) -> PathBuf {
    out_dir.join("models")
}

/// `<out>/models/.previews` — cached preview thumbnails.
pub fn previews_dir(out_dir: &Path) -> PathBuf {
    models_dir(out_dir).join(".previews")
}

/// Validates a user-supplied model name: 1..=64 chars of letters, digits,
/// space, `-`, `_`, `.`; must not start with a dot or be empty.
pub fn sanitize_name(name: &str) -> Option<String> {
    let n = name.trim().trim_end_matches(".field");
    if n.is_empty() || n.len() > 64 || n.starts_with('.') {
        return None;
    }
    if !n
        .chars()
        .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.'))
    {
        return None;
    }
    Some(n.to_string())
}

/// `<out>/models/<name>.field` for a sanitized name.
pub fn model_file(out_dir: &Path, name: &str) -> Option<PathBuf> {
    Some(models_dir(out_dir).join(format!("{}.field", sanitize_name(name)?)))
}

fn entry(out_dir: &Path, path: &Path, dir: &'static str) -> Option<ModelEntry> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let name = path.file_stem()?.to_string_lossy().into_owned();
    let rel = path
        .strip_prefix(out_dir)
        .ok()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
    let modified_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    Some(ModelEntry {
        id: rel,
        name,
        path: path.to_path_buf(),
        dir,
        size_bytes: meta.len(),
        modified_ms,
        removable: dir == "models",
    })
}

/// Lists `.field` models: `<out>/models/*.field` first (by name), then
/// `<out>/*.field`.
pub fn list_models(out_dir: &Path) -> Vec<ModelEntry> {
    let mut models: Vec<ModelEntry> = Vec::new();
    for (dir, tag) in [
        (models_dir(out_dir), "models"),
        (out_dir.to_path_buf(), "out"),
    ] {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut found: Vec<ModelEntry> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("field"))
            })
            .filter_map(|p| entry(out_dir, &p, tag))
            .collect();
        found.sort_by_key(|a| a.name.to_lowercase());
        models.extend(found);
    }
    models
}

/// Resolves a model by library id (`models/sun.field`), display name (`sun`),
/// or a direct path to an existing `.field` file.
pub fn resolve_model(out_dir: &Path, id_or_name: &str) -> Option<PathBuf> {
    let q = id_or_name
        .trim()
        .trim_end_matches('\\')
        .trim_end_matches('/');
    if q.is_empty() {
        return None;
    }
    for m in list_models(out_dir) {
        if m.id == q || m.id.replace('\\', "/") == q || m.name == q {
            return Some(m.path);
        }
    }
    let p = PathBuf::from(q);
    let is_field = p
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("field"));
    if is_field && p.is_file() {
        return Some(p);
    }
    None
}

/// Path of the cached preview PNG for a model id.
pub fn preview_file(out_dir: &Path, id: &str) -> PathBuf {
    let key: String = id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    previews_dir(out_dir).join(format!("{key}.png"))
}
