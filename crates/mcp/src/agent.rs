//! Built-in chat agent for the desktop studio.
//!
//! The studio chat is file-based (see `sculpt_ops::ui_bridge`): user comments
//! are written to `<out>/ui_inbox.json`, replies to the same file. By default
//! an external MCP agent (OpenCode and the like) answers through `ui_messages`
//! / `ui_reply`. This module adds a second option: the studio process itself
//! can answer pending messages with an OpenAI-compatible LLM profile, calling
//! the same sculpt tool registry in-process on the studio's document.
//!
//! Profiles come from two places:
//!
//! * `<out>/agents.json` — studio-local agents:
//!   `{"agents": [{"id": "my", "name": "Мой агент", "base_url": "https://…/v1",
//!   "api_key": "…" (or "api_key_env": "MY_KEY"), "model": "…",
//!   "system_prompt": "…" (optional), "timeout_s": 240 (optional)}]}`;
//! * OpenCode config (`$OPENCODE_CONFIG`, `~/.config/opencode/opencode.json`,
//!   `%APPDATA%/opencode/opencode.json`, `./opencode.json`): every provider of
//!   its `providers` map with `settings.baseURL` and `models` becomes a profile
//!   (`oc:<provider>:<model>`).
//!
//! The choice is stored in `<out>/ui_agent.json` (`{"id":"external"}` or a
//! profile id). HTTP requests are made with the system `curl` binary (config
//! and body passed through stdin / a temp file, so the API key never appears
//! on the command line), which keeps the crate free of TLS dependencies.
//!
//! Availability: `POST /api/agents/probe` checks profiles in background
//! threads (`GET {base_url}/models`, then a minimal `/chat/completions` ping
//! so quota and model errors show up too) and caches the result in
//! [`HealthCache`]. The external agent is considered available while at least
//! one pooled MCP worker is alive: workers refresh `<out>/ui_workers/<pid>.json`
//! every few seconds via [`start_worker_heartbeat`].

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sculpt_ops::{dispatch, list_tools, ui};
use serde_json::{Value, json};

use crate::ui::{
    UiHandle, UiState, history_ensure, history_push, lock_session, sync_published, touch_local,
};

/// The external-agent choice id.
pub const EXTERNAL: &str = "external";
const EXTERNAL_LABEL: &str = "внешний (OpenCode / MCP)";
/// Maximum LLM rounds (tool call batch + answer) for one user message.
const MAX_ROUNDS: usize = 16;
/// Tool results are cut to this many characters before going back to the LLM.
const TOOL_RESULT_CHARS: usize = 6000;

/// One selectable chat agent.
#[derive(Clone, Debug)]
pub struct AgentProfile {
    /// Stable id: `oc:<provider>:<model>` or the studio-local id / `custom:…`.
    pub id: String,
    /// Human label shown in the chat and the agent picker.
    pub label: String,
    /// Provider display name (used to group the picker).
    pub provider: String,
    /// Model id sent to the API.
    pub model: String,
    /// OpenAI-compatible API root, e.g. `https://api.example.com/v1`.
    pub base_url: String,
    /// Bearer token (kept server-side, never sent to the browser).
    pub api_key: String,
    /// Extra system prompt appended to the built-in instructions.
    pub system_prompt: Option<String>,
    /// HTTP timeout per model call, seconds.
    pub timeout_s: u64,
    /// `custom` (`<out>/agents.json`) or `opencode` (OpenCode config).
    pub source: String,
}

#[derive(Default)]
pub(crate) struct AgentCache {
    pub(crate) loaded: bool,
    pub(crate) profiles: Vec<AgentProfile>,
}

/// Result of the last availability probe of one profile.
#[derive(Clone, Debug)]
pub struct HealthEntry {
    /// `available` or `unavailable`.
    pub status: String,
    /// Short human-readable reason (error text, latency note).
    pub detail: String,
    /// How long the probe took, ms.
    pub latency_ms: u64,
    /// Wall-clock ms when the probe finished.
    pub checked_ms: u64,
}

/// Shared availability state of the UI server: cached probe results and the
/// ids currently being probed (background threads update it).
#[derive(Default)]
pub(crate) struct HealthCache {
    pub(crate) entries: HashMap<String, HealthEntry>,
    pub(crate) checking: HashSet<String>,
}

/// Probes are reused for this long unless forced.
const HEALTH_TTL_MS: u64 = 180_000;
/// At most this many ids are probed per `POST /api/agents/probe` call.
const PROBE_BATCH_MAX: usize = 24;
/// Parallel probes inside one batch.
const PROBE_CONCURRENCY: usize = 3;
/// A worker heartbeat file is trusted for this long.
const WORKER_FRESH_MS: u64 = 10_000;
/// Heartbeat refresh period of a pooled MCP worker.
const WORKER_BEAT_MS: u64 = 3_000;

// ---------------------------------------------------------------------------
// Profiles and the saved choice
// ---------------------------------------------------------------------------

fn slug(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "agent".to_string()
    } else {
        trimmed.chars().take(40).collect()
    }
}

fn host_of(url: &str) -> String {
    let no_scheme = url.split_once("://").map(|(_, r)| r).unwrap_or(url);
    no_scheme
        .split('/')
        .next()
        .unwrap_or(url)
        .trim()
        .to_string()
}

fn find_opencode_config() -> Option<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("OPENCODE_CONFIG")
        && !p.trim().is_empty()
    {
        paths.push(PathBuf::from(p));
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home) = std::env::var(var)
            && !home.trim().is_empty()
        {
            paths.push(
                PathBuf::from(&home)
                    .join(".config")
                    .join("opencode")
                    .join("opencode.json"),
            );
        }
    }
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        paths.push(
            PathBuf::from(appdata)
                .join("opencode")
                .join("opencode.json"),
        );
    }
    paths.push(PathBuf::from("opencode.json"));
    paths.into_iter().find(|p| p.is_file())
}

/// Loads agent profiles for `<out>`: `<out>/agents.json` plus the providers of
/// the OpenCode config found on this machine.
pub fn load_profiles(out_dir: &Path) -> Vec<AgentProfile> {
    load_profiles_with(out_dir, None)
}

/// [`load_profiles`] with an explicit OpenCode config path (another config is
/// not searched); `None` means auto-discovery.
pub fn load_profiles_with(out_dir: &Path, opencode_cfg: Option<&Path>) -> Vec<AgentProfile> {
    let mut out: Vec<AgentProfile> = Vec::new();
    // 1. Studio-local agents: <out>/agents.json
    if let Ok(txt) = fs::read_to_string(out_dir.join("agents.json"))
        && let Ok(v) = serde_json::from_str::<Value>(&txt)
        && let Some(arr) = v.get("agents").and_then(Value::as_array)
    {
        for a in arr {
            let name = a
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let model = a
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let base_url = a
                .get("base_url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .trim_end_matches('/')
                .to_string();
            if model.is_empty() || base_url.is_empty() {
                continue;
            }
            let id = a
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| {
                    format!(
                        "custom:{}",
                        slug(if name.is_empty() { &model } else { &name })
                    )
                });
            if out.iter().any(|p| p.id == id) {
                continue;
            }
            let api_key = a
                .get("api_key")
                .and_then(Value::as_str)
                .map(String::from)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    a.get("api_key_env")
                        .and_then(Value::as_str)
                        .and_then(|k| std::env::var(k).ok())
                        .filter(|s| !s.trim().is_empty())
                })
                .unwrap_or_default();
            let provider = if name.is_empty() {
                host_of(&base_url)
            } else {
                name.clone()
            };
            let label = if name.is_empty() {
                format!("{} · {}", host_of(&base_url), model)
            } else {
                name
            };
            out.push(AgentProfile {
                id,
                label,
                provider,
                model,
                base_url,
                api_key,
                system_prompt: a
                    .get("system_prompt")
                    .and_then(Value::as_str)
                    .map(String::from),
                timeout_s: a.get("timeout_s").and_then(Value::as_u64).unwrap_or(240),
                source: "custom".to_string(),
            });
        }
    }
    // 2. OpenCode providers: providers.<id>.settings.{baseURL, apiKey}, models.
    let oc_path: Option<PathBuf> = match opencode_cfg {
        Some(p) => Some(p.to_path_buf()),
        None => find_opencode_config(),
    };
    if let Some(p) = oc_path
        && let Ok(txt) = fs::read_to_string(&p)
        && let Ok(cfg) = serde_json::from_str::<Value>(&txt)
        && let Some(provs) = cfg
            .get("providers")
            .or_else(|| cfg.get("provider"))
            .and_then(Value::as_object)
    {
        for (pid, pv) in provs {
            let pname = pv
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(pid)
                .to_string();
            let base_url = pv
                .pointer("/settings/baseURL")
                .or_else(|| pv.pointer("/settings/baseUrl"))
                .or_else(|| pv.get("baseURL"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .trim_end_matches('/')
                .to_string();
            if base_url.is_empty() {
                continue;
            }
            let api_key = pv
                .pointer("/settings/apiKey")
                .or_else(|| pv.get("apiKey"))
                .and_then(Value::as_str)
                .map(String::from)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    pv.get("env").and_then(Value::as_array).and_then(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .find_map(|k| std::env::var(k).ok().filter(|v| !v.trim().is_empty()))
                    })
                })
                .unwrap_or_default();
            let Some(models) = pv.get("models").and_then(Value::as_object) else {
                continue;
            };
            for model in models.keys() {
                let id = format!("oc:{pid}:{model}");
                if out.iter().any(|p| p.id == id) {
                    continue;
                }
                out.push(AgentProfile {
                    id,
                    label: format!("{pname} · {model}"),
                    provider: pname.clone(),
                    model: model.clone(),
                    base_url: base_url.clone(),
                    api_key: api_key.clone(),
                    system_prompt: None,
                    timeout_s: 240,
                    source: "opencode".to_string(),
                });
            }
        }
    }
    out
}

fn choice_file(out_dir: &Path) -> PathBuf {
    out_dir.join("ui_agent.json")
}

/// Id saved in `<out>/ui_agent.json` (`external` when absent or unreadable).
pub fn load_agent_choice(out_dir: &Path) -> String {
    fs::read_to_string(choice_file(out_dir))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("id").and_then(Value::as_str).map(String::from))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| EXTERNAL.to_string())
}

fn save_agent_choice(out_dir: &Path, id: &str) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let tmp = out_dir.join(format!("ui_agent.tmp.{}.json", std::process::id()));
    fs::write(&tmp, json!({"id": id}).to_string())
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, choice_file(out_dir)).map_err(|e| format!("{}: {e}", tmp.display()))
}

/// Cached profiles of the server (loaded on first use).
fn agent_profiles(state: &UiState) -> Vec<AgentProfile> {
    let mut c = state.agent_cache.lock().unwrap_or_else(|p| p.into_inner());
    if !c.loaded {
        c.profiles = load_profiles(&state.out_dir);
        c.loaded = true;
    }
    c.profiles.clone()
}

/// Re-reads the profile sources (config files changed on disk).
pub(crate) fn refresh_profiles(state: &UiState) -> Vec<AgentProfile> {
    let mut c = state.agent_cache.lock().unwrap_or_else(|p| p.into_inner());
    c.profiles = load_profiles(&state.out_dir);
    c.loaded = true;
    c.profiles.clone()
}

/// Effective choice: `(id, profile)`. Built-in choices need the runner in
/// this process and a profile that still exists; otherwise `external`.
fn effective_choice(state: &UiState) -> (String, Option<AgentProfile>) {
    let id = load_agent_choice(&state.out_dir);
    if id == EXTERNAL || id.is_empty() || !state.builtin_agent.load(Ordering::Relaxed) {
        return (EXTERNAL.to_string(), None);
    }
    match agent_profiles(state).into_iter().find(|p| p.id == id) {
        Some(p) => (id, Some(p)),
        None => (EXTERNAL.to_string(), None),
    }
}

/// `agent` block of `GET /api/meta`: who answers the chat right now.
pub(crate) fn meta_json(state: &UiState) -> Value {
    let (id, profile) = effective_choice(state);
    let available = state.builtin_agent.load(Ordering::Relaxed);
    let label = match &profile {
        Some(p) => p.label.clone(),
        None => EXTERNAL_LABEL.to_string(),
    };
    json!({
        "id": id,
        "label": label,
        "builtin_available": available,
        "busy": state.agent_busy.load(Ordering::Relaxed),
    })
}

/// `GET /api/agents`: selectable agents (no keys), the current choice and the
/// cached availability of every known agent (`health` / `current_health`).
pub(crate) fn agents_json(state: &UiState) -> Value {
    let profiles = refresh_profiles(state);
    let available = state.builtin_agent.load(Ordering::Relaxed);
    let (id, profile) = effective_choice(state);
    let items: Vec<Value> = profiles
        .iter()
        .map(|p| {
            json!({
                "id": p.id,
                "label": p.label,
                "provider": p.provider,
                "model": p.model,
                "source": p.source,
            })
        })
        .collect();
    let health = health_snapshot(state);
    let current_health = health
        .get(&id)
        .cloned()
        .unwrap_or_else(|| json!({"status": "unknown"}));
    json!({
        "ok": true,
        "builtin_available": available,
        "busy": state.agent_busy.load(Ordering::Relaxed),
        "current": id,
        "selected_label": profile.map(|p| p.label).unwrap_or_else(|| EXTERNAL_LABEL.to_string()),
        "agents": items,
        "health": health,
        "current_health": current_health,
    })
}

/// `POST /api/agent`: switches the chat agent and persists the choice.
pub(crate) fn select_agent(state: &UiState, id: &str) -> Result<Value, String> {
    let id = id.trim();
    if id != EXTERNAL {
        if !state.builtin_agent.load(Ordering::Relaxed) {
            return Err("встроенные агенты доступны только в окне студии (ai-sculpt-gui)".into());
        }
        let profiles = refresh_profiles(state);
        if !profiles.iter().any(|p| p.id == id) {
            return Err(format!("агент «{id}» не найден"));
        }
    }
    save_agent_choice(&state.out_dir, id)?;
    Ok(agents_json(state))
}

// ---------------------------------------------------------------------------
// Availability: probes of built-in profiles and the external worker heartbeat
// ---------------------------------------------------------------------------

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn health_entry_json(e: &HealthEntry) -> Value {
    json!({
        "status": e.status,
        "detail": e.detail,
        "latency_ms": e.latency_ms,
        "checked_ms": e.checked_ms,
    })
}

/// Every known availability: `external` (live worker heartbeat) plus cached
/// and in-flight probe results of built-in profiles.
fn health_snapshot(state: &UiState) -> Value {
    let mut map = serde_json::Map::new();
    map.insert(EXTERNAL.to_string(), external_health(&state.out_dir));
    let h = state.agent_health.lock().unwrap_or_else(|p| p.into_inner());
    for (id, e) in &h.entries {
        map.insert(id.clone(), health_entry_json(e));
    }
    for id in &h.checking {
        map.insert(id.clone(), json!({"status": "checking"}));
    }
    Value::Object(map)
}

/// Starts background probes for the given profile ids (unknown ids and
/// `external` are ignored). Results newer than the TTL are reused unless
/// `force` is set; an id that is already being probed is not queued twice.
/// Returns the `GET /api/agents` snapshot immediately, so new probes show up
/// as `checking` and finished ones replace them in `health`.
pub(crate) fn probe_agents(state: &UiState, ids: &[String], force: bool) -> Value {
    let profiles = agent_profiles(state);
    let now = now_ms();
    let mut to_probe: Vec<AgentProfile> = Vec::new();
    {
        let mut h = state.agent_health.lock().unwrap_or_else(|p| p.into_inner());
        for id in ids.iter().take(PROBE_BATCH_MAX) {
            if id == EXTERNAL || to_probe.iter().any(|p| &p.id == id) {
                continue;
            }
            let Some(p) = profiles.iter().find(|p| &p.id == id) else {
                continue;
            };
            if h.checking.contains(id) {
                continue;
            }
            if !force
                && let Some(e) = h.entries.get(id)
                && now.saturating_sub(e.checked_ms) < HEALTH_TTL_MS
            {
                continue;
            }
            h.checking.insert(id.clone());
            to_probe.push(p.clone());
        }
    }
    if !to_probe.is_empty() {
        let cache = state.agent_health.clone();
        std::thread::spawn(move || {
            for chunk in to_probe.chunks(PROBE_CONCURRENCY) {
                let mut handles = Vec::new();
                for p in chunk {
                    let p = p.clone();
                    let cache = cache.clone();
                    handles.push(std::thread::spawn(move || {
                        let entry = probe_profile(&p);
                        let mut guard = cache.lock().unwrap_or_else(|x| x.into_inner());
                        guard.checking.remove(&p.id);
                        guard.entries.insert(p.id.clone(), entry);
                    }));
                }
                for handle in handles {
                    let _ = handle.join();
                }
            }
        });
    }
    agents_json(state)
}

fn http_error_text(code: u16, body: &[u8]) -> String {
    let msg = api_error_message(body)
        .unwrap_or_else(|| snippet(&String::from_utf8_lossy(body)))
        .trim()
        .to_string();
    if msg.is_empty() {
        format!("HTTP {code}")
    } else {
        format!("HTTP {code}: {msg}")
    }
}

/// Probes one profile: `GET /models` first (fast; quota/auth errors already
/// show up on some providers), then a one-token `/chat/completions` ping so
/// that model-level and quota failures (402/429/5xx) are caught as well.
fn probe_profile(profile: &AgentProfile) -> HealthEntry {
    let t0 = Instant::now();
    let finish = |status: &str, detail: String| HealthEntry {
        status: status.to_string(),
        detail: truncate_chars(detail.trim(), 200),
        latency_ms: t0.elapsed().as_millis() as u64,
        checked_ms: now_ms(),
    };
    let base = profile.base_url.trim_end_matches('/');
    let models_url = format!("{base}/models");
    match curl_probe("GET", &models_url, &profile.api_key, None, 8) {
        Err(e) => return finish("unavailable", e),
        Ok((code, body)) => {
            if (200..300).contains(&code) {
                if let Some(err) = body_error_message(&body) {
                    return finish("unavailable", err);
                }
            } else if !matches!(code, 404 | 405 | 501) {
                return finish("unavailable", http_error_text(code, &body));
            }
        }
    }
    let ping = json!({
        "model": profile.model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "stream": false,
    });
    let bytes = match serde_json::to_vec(&ping) {
        Ok(b) => b,
        Err(e) => return finish("unavailable", e.to_string()),
    };
    let url = format!("{base}/chat/completions");
    let timeout = profile.timeout_s.clamp(10, 20);
    match curl_probe("POST", &url, &profile.api_key, Some(&bytes), timeout) {
        Err(e) => finish("unavailable", e),
        Ok((code, body)) => {
            if !(200..300).contains(&code) {
                return finish("unavailable", http_error_text(code, &body));
            }
            if let Some(err) = body_error_message(&body) {
                return finish("unavailable", err);
            }
            match serde_json::from_slice::<Value>(&body) {
                Ok(v) => {
                    let has_choices = v
                        .get("choices")
                        .and_then(Value::as_array)
                        .is_some_and(|a| !a.is_empty());
                    if has_choices {
                        finish("available", "модель отвечает".into())
                    } else {
                        finish(
                            "unavailable",
                            format!("в ответе нет choices: {}", snippet(&v.to_string())),
                        )
                    }
                }
                Err(_) => finish(
                    "unavailable",
                    format!(
                        "ответ не JSON: {}",
                        snippet(&String::from_utf8_lossy(&body))
                    ),
                ),
            }
        }
    }
}

fn workers_dir(out_dir: &Path) -> PathBuf {
    out_dir.join("ui_workers")
}

/// Writes/refreshes the heartbeat file of this process as a pooled MCP worker
/// (`<out>/ui_workers/<pid>.json`).
pub fn touch_worker_heartbeat(out_dir: &Path) -> std::io::Result<PathBuf> {
    let dir = workers_dir(out_dir);
    fs::create_dir_all(&dir)?;
    let pid = std::process::id();
    let path = dir.join(format!("{pid}.json"));
    let tmp = dir.join(format!("{pid}.tmp.json"));
    fs::write(
        &tmp,
        json!({"pid": pid, "touched_ms": now_ms(), "version": 1}).to_string(),
    )?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Keeps this MCP worker's heartbeat fresh while the process lives (called for
/// `sculpt mcp --ui-port`), so the studio can show whether the external agent
/// (OpenCode / MCP) is connected right now. Stale files of dead workers are
/// removed along the way.
pub fn start_worker_heartbeat(out_dir: &Path) {
    let out_dir = out_dir.to_path_buf();
    std::thread::spawn(move || {
        loop {
            let _ = touch_worker_heartbeat(&out_dir);
            let now = now_ms();
            if let Ok(rd) = fs::read_dir(workers_dir(&out_dir)) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) != Some("json") {
                        continue;
                    }
                    let touched = fs::read_to_string(&p)
                        .ok()
                        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                        .and_then(|v| v.get("touched_ms").and_then(Value::as_u64))
                        .unwrap_or(0);
                    if now.saturating_sub(touched) > 4 * WORKER_FRESH_MS {
                        let _ = fs::remove_file(&p);
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(WORKER_BEAT_MS));
        }
    });
}

/// Health of the external agent: available while at least one pooled MCP
/// worker refreshes its heartbeat file.
pub(crate) fn external_health(out_dir: &Path) -> Value {
    let now = now_ms();
    let mut pids: Vec<u64> = Vec::new();
    let mut stale: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = fs::read_dir(workers_dir(out_dir)) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(v) = fs::read_to_string(&p)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            else {
                continue;
            };
            let touched = v.get("touched_ms").and_then(Value::as_u64).unwrap_or(0);
            let age = now.saturating_sub(touched);
            if age <= WORKER_FRESH_MS {
                if let Some(pid) = v.get("pid").and_then(Value::as_u64) {
                    pids.push(pid);
                }
            } else if age > 6 * WORKER_FRESH_MS {
                stale.push(p); // long-dead worker: clean the file up
            }
        }
    }
    for p in stale {
        let _ = fs::remove_file(p);
    }
    pids.sort_unstable();
    pids.dedup();
    if pids.is_empty() {
        json!({
            "status": "unavailable",
            "detail": "MCP-воркер не запущен: откройте OpenCode с ai-sculpt (sculpt mcp --ui-port 8765)",
            "latency_ms": 0,
            "checked_ms": now,
        })
    } else {
        let list: Vec<String> = pids.iter().map(|p| p.to_string()).collect();
        json!({
            "status": "available",
            "detail": format!("MCP-воркер на связи (PID {})", list.join(", ")),
            "latency_ms": 0,
            "checked_ms": now,
            "workers": pids,
        })
    }
}

// ---------------------------------------------------------------------------
// Tool schemas for function calling
// ---------------------------------------------------------------------------

fn collect_defs(defs: &Value) -> &Value {
    defs.get("definitions")
        .or_else(|| defs.get("$defs"))
        .unwrap_or(&Value::Null)
}

/// Inlines `$ref`s against JSON-Schema `definitions`, drops keys that
/// OpenAI-compatible endpoints reject or ignore (`$schema`, `title`, `format`,
/// defaults, definitions) and keeps the rest of the tool schema intact.
pub fn sanitize_schema(schema: &Value) -> Value {
    let defs = collect_defs(schema);
    walk_schema(schema, defs, 0)
}

fn walk_schema(v: &Value, defs: &Value, depth: usize) -> Value {
    match v {
        Value::Object(map) => {
            if let Some(r) = map.get("$ref").and_then(Value::as_str) {
                let name = r.rsplit('/').next().unwrap_or("");
                if depth < 10
                    && let Some(target) = defs.get(name)
                {
                    let mut resolved = walk_schema(target, defs, depth + 1);
                    if let Value::Object(ro) = &mut resolved {
                        for (k, val) in map {
                            if !matches!(
                                k.as_str(),
                                "$ref" | "definitions" | "$defs" | "$schema" | "title" | "format"
                            ) {
                                ro.insert(k.clone(), val.clone());
                            }
                        }
                    }
                    return resolved;
                }
                return map
                    .get("description")
                    .map(|d| json!({"description": d}))
                    .unwrap_or_else(|| json!({}));
            }
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                match k.as_str() {
                    "$schema" | "title" | "format" | "definitions" | "$defs" | "default" => {}
                    "properties" | "patternProperties" => {
                        let mut props = serde_json::Map::new();
                        if let Value::Object(pm) = val {
                            for (pk, pv) in pm {
                                props.insert(pk.clone(), walk_schema(pv, defs, depth));
                            }
                        }
                        out.insert(k.clone(), Value::Object(props));
                    }
                    _ => {
                        out.insert(k.clone(), walk_schema(val, defs, depth));
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(|x| walk_schema(x, defs, depth)).collect())
        }
        other => other.clone(),
    }
}

/// Function-calling tool list for the LLM: every registry tool except the
/// chat bridge itself (`ui_messages` / `ui_reply` are replaced by the agent
/// loop's own final message).
pub fn tool_definitions() -> Vec<Value> {
    list_tools()
        .into_iter()
        .filter(|t| !matches!(t.name.as_str(), "ui_messages" | "ui_reply"))
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": sanitize_schema(&t.input_schema),
                },
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// HTTP: OpenAI-compatible chat completions through the system curl
// ---------------------------------------------------------------------------

static CURL_SEQ: AtomicU64 = AtomicU64::new(0);

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max).collect();
    out.push('…');
    out
}

fn snippet(s: &str) -> String {
    truncate_chars(s.trim(), 300)
}

fn curl_post(url: &str, api_key: &str, body: &[u8], timeout_s: u64) -> Result<Vec<u8>, String> {
    let dir = std::env::temp_dir().join("ai-sculpt-agent");
    fs::create_dir_all(&dir).map_err(|e| format!("каталог {}: {e}", dir.display()))?;
    let file = dir.join(format!(
        "req_{}_{}.json",
        std::process::id(),
        CURL_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&file, body).map_err(|e| format!("не удалось записать запрос: {e}"))?;
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "--max-time",
        &timeout_s.max(10).to_string(),
        "-K",
        "-",
        "-H",
        "Content-Type: application/json",
        "-H",
        "Expect:",
        "--data-binary",
        &format!("@{}", file.display()),
        url,
    ]);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_file(&file);
            return Err(format!("не удалось запустить curl: {e}"));
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let cfg = if api_key.is_empty() {
            String::new()
        } else {
            format!(
                "header = \"Authorization: Bearer {}\"\n",
                api_key.replace('\\', "\\\\").replace('"', "\\\"")
            )
        };
        let _ = stdin.write_all(cfg.as_bytes());
    }
    let out = child.wait_with_output();
    let _ = fs::remove_file(&file);
    let out = out.map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let so = String::from_utf8_lossy(&out.stdout);
        let msg = if err.trim().is_empty() { &so } else { &err };
        return Err(format!("curl: {}", snippet(msg)));
    }
    Ok(out.stdout)
}

/// Runs curl and returns `(http_status, body)`; transport errors are `Err`.
/// Used by availability probes, which need the status code of 4xx/5xx replies.
fn curl_probe(
    method: &str,
    url: &str,
    api_key: &str,
    body: Option<&[u8]>,
    timeout_s: u64,
) -> Result<(u16, Vec<u8>), String> {
    let dir = std::env::temp_dir().join("ai-sculpt-agent");
    fs::create_dir_all(&dir).map_err(|e| format!("каталог {}: {e}", dir.display()))?;
    let mut body_file: Option<PathBuf> = None;
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "--max-time",
        &timeout_s.max(3).to_string(),
        "-K",
        "-",
        "-H",
        "Expect:",
        "-w",
        "\n__HTTP__%{http_code}",
    ]);
    if method.eq_ignore_ascii_case("GET") {
        cmd.arg("-X").arg("GET");
    }
    if let Some(b) = body {
        let file = dir.join(format!(
            "probe_{}_{}.json",
            std::process::id(),
            CURL_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&file, b).map_err(|e| format!("не удалось записать запрос: {e}"))?;
        cmd.args([
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            &format!("@{}", file.display()),
        ]);
        body_file = Some(file);
    }
    cmd.arg(url);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            if let Some(f) = &body_file {
                let _ = fs::remove_file(f);
            }
            return Err(format!("не удалось запустить curl: {e}"));
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let cfg = if api_key.is_empty() {
            String::new()
        } else {
            format!(
                "header = \"Authorization: Bearer {}\"\n",
                api_key.replace('\\', "\\\\").replace('"', "\\\"")
            )
        };
        let _ = stdin.write_all(cfg.as_bytes());
    }
    let out = child.wait_with_output();
    if let Some(f) = &body_file {
        let _ = fs::remove_file(f);
    }
    let out = out.map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let so = String::from_utf8_lossy(&out.stdout);
        let msg = if err.trim().is_empty() { &so } else { &err };
        return Err(format!("curl: {}", snippet(msg)));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some((body, code)) = text.rsplit_once("\n__HTTP__") else {
        return Err(format!("неожиданный ответ curl: {}", snippet(&text)));
    };
    let status: u16 = code.trim().parse().unwrap_or(0);
    Ok((status, body.as_bytes().to_vec()))
}

/// Human-readable error message from an OpenAI-style error body
/// (`{"error":{"message":…}}`, `{"error":"…"}`, `{"message":…}`).
fn api_error_message(body: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(body).ok()?;
    if let Some(e) = v.get("error") {
        if let Some(m) = e.get("message").and_then(Value::as_str) {
            return Some(m.trim().to_string());
        }
        if let Some(m) = e.as_str() {
            return Some(m.trim().to_string());
        }
        if !e.is_null() {
            return Some(e.to_string());
        }
    }
    v.get("message")
        .and_then(Value::as_str)
        .map(|m| m.trim().to_string())
}

/// An `error` field inside an otherwise successful (2xx) JSON body.
fn body_error_message(body: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let e = v.get("error")?;
    if e.is_null() || e.as_str().is_some_and(|s| s.trim().is_empty()) {
        return None;
    }
    Some(api_error_message(body).unwrap_or_else(|| e.to_string()))
}

fn chat_completion(profile: &AgentProfile, body: &Value) -> Result<Value, String> {
    let bytes = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let url = format!(
        "{}/chat/completions",
        profile.base_url.trim_end_matches('/')
    );
    let out = curl_post(&url, &profile.api_key, &bytes, profile.timeout_s)?;
    let v: Value = serde_json::from_slice(&out).map_err(|e| {
        format!(
            "ответ не JSON ({e}): {}",
            snippet(&String::from_utf8_lossy(&out))
        )
    })?;
    if let Some(err) = v.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| err.to_string());
        return Err(format!("ошибка API: {}", snippet(&msg)));
    }
    if v.get("choices")
        .and_then(Value::as_array)
        .is_none_or(|a| a.is_empty())
    {
        return Err(format!("в ответе нет choices: {}", snippet(&v.to_string())));
    }
    Ok(v)
}

// ---------------------------------------------------------------------------
// Agent loop
// ---------------------------------------------------------------------------

fn system_prompt(profile: &AgentProfile, ctx: &str) -> String {
    let mut s = String::from(
        "Ты — агент-скульптор в студии ai-sculpt. Ты работаешь с текущей моделью \
         пользователя через инструменты: SDF-поле в миллиметрах, +Z — вверх, −Y — перед \
         (лицо), +X — вправо.\n\
         Правила:\n\
         1. Сначала вызови get_state: там ревизия, габариты, регионы со стилями и фото-референсы.\n\
         2. Правь модель инструментами. Каждая правка создаёт ревизию и возвращает delta \
         (объём, IoU). Проверяй результат измерениями (mass_props, slice, raycast, probe, \
         silhouette, criteria_check); PASS выдаёт только criteria_check.\n\
         3. Выделение пользователя (если оно есть в сообщении) передавай в selector как есть: \
         kind=region → {\"region\":\"имя\"}; kind=sphere → {\"sphere\":{\"center\":[…],\"radius_mm\":R}}; \
         kind=brush → {\"brush\":{\"points\":[…],\"radius_mm\":R}} без изменения точек; \
         kind=aabb → {\"aabb\":{\"min\":[…],\"max\":[…]}}.\n\
         4. Фото-референсы пользователя уже лежат в документе (вид, размер, world_rect): \
         используй silhouette, fit_to_reference, ref_shading, render с mode:\"textured\" или \
         mode:\"deviation\", region_mask.\n\
         5. Инструменты ui_messages и ui_reply тебе не нужны: твой финальный ответ сам \
         попадёт в чат пользователю.\n\
         6. В финальном ответе кратко по-русски (2–5 пунктов): что сделано, ревизия, \
         объём/IoU, что можно поправить. Не задавай лишних вопросов — если можно разумно \
         продолжить, действуй.\n",
    );
    s.push_str("\nТекущее состояние студии:\n");
    s.push_str(ctx);
    s.push('\n');
    if let Some(extra) = &profile.system_prompt
        && !extra.trim().is_empty()
    {
        s.push_str("\nДополнительные указания:\n");
        s.push_str(extra);
        s.push('\n');
    }
    s
}

fn studio_context(state: &UiState) -> String {
    let s = lock_session(&state.shared);
    let g = s.doc.grid();
    let mut parts: Vec<String> = Vec::new();
    let model = s
        .model_path
        .as_ref()
        .and_then(|p| p.file_stem())
        .map(|x| x.to_string_lossy().into_owned());
    parts.push(format!(
        "модель: {}",
        model.unwrap_or_else(|| "без имени (не сохранена в библиотеку)".into())
    ));
    parts.push(format!("ревизия: {}", s.doc.current_id()));
    match g.bounds_mm() {
        Some(b) => parts.push(format!(
            "габариты, мм: x {:.1}..{:.1}, y {:.1}..{:.1}, z {:.1}..{:.1}",
            b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z
        )),
        None => parts.push("модель пуста".into()),
    }
    parts.push(format!("регионов: {}", g.regions.len()));
    let refs: Vec<String> = s
        .doc
        .refs
        .all()
        .iter()
        .map(|r| {
            format!(
                "#{} {} {}×{} px, силуэт {:.0}%{}",
                r.id,
                r.view,
                r.width,
                r.height,
                r.stats().foreground_frac * 100.0,
                if r.rgb.is_some() {
                    ", фото загружено"
                } else {
                    ""
                }
            )
        })
        .collect();
    parts.push(if refs.is_empty() {
        "референсы: нет".into()
    } else {
        format!("референсы: {}", refs.join("; "))
    });
    parts.join("\n")
}

fn user_content(msg: &ui::UiMessage) -> String {
    let mut c = msg.text.trim().to_string();
    if let Some(sel) = &msg.selection {
        let kind = sel.get("kind").and_then(Value::as_str).unwrap_or("");
        c.push_str(if kind == "brush" {
            "\n\n[Выделение пользователя — кисть (JSON), передай в selector как {\"brush\":{\"points\":[…],\"radius_mm\":…}}: "
        } else {
            "\n\n[Выделение пользователя (JSON): "
        });
        c.push_str(&serde_json::to_string(sel).unwrap_or_default());
        c.push(']');
    }
    c
}

/// Recent dialogue before `msg` as alternating role/content messages
/// (consecutive same-role messages are merged).
fn dialog_messages(out_dir: &Path, msg_id: u32) -> Vec<(String, String)> {
    let all = ui::messages_after(out_dir, 0);
    let mut dialog: Vec<ui::UiMessage> = all
        .into_iter()
        .filter(|m| m.id < msg_id && (m.role != "user" || m.answered))
        .collect();
    if dialog.len() > 10 {
        dialog = dialog.split_off(dialog.len() - 10);
    }
    let mut out: Vec<(String, String)> = Vec::new();
    for m in dialog {
        let role = if m.role == "user" {
            "user"
        } else {
            "assistant"
        };
        let text = if role == "user" {
            user_content(&m)
        } else {
            m.text.trim().to_string()
        };
        let text = truncate_chars(&text, 2000);
        if text.is_empty() {
            continue;
        }
        match out.last_mut() {
            Some((r, c)) if r == role => {
                c.push_str("\n\n");
                c.push_str(&text);
            }
            _ => out.push((role.to_string(), text)),
        }
    }
    out
}

fn run_builtin_agent(
    state: &UiState,
    profile: &AgentProfile,
    msg: &ui::UiMessage,
) -> Result<String, String> {
    let ctx = studio_context(state);
    let mut messages: Vec<Value> = vec![json!({
        "role": "system",
        "content": system_prompt(profile, &ctx),
    })];
    for (role, content) in dialog_messages(&state.out_dir, msg.id) {
        messages.push(json!({"role": role, "content": content}));
    }
    messages.push(json!({"role": "user", "content": user_content(msg)}));
    let tools = tool_definitions();
    let mut calls_made = 0usize;
    let mut last_text = String::new();

    for round in 0..MAX_ROUNDS {
        let body = json!({
            "model": profile.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        });
        let resp = chat_completion(profile, &body)?;
        let msg_v = resp.pointer("/choices/0/message").cloned().ok_or_else(|| {
            format!(
                "в ответе нет choices[0].message: {}",
                snippet(&resp.to_string())
            )
        })?;
        let content = msg_v
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let calls = msg_v
            .get("tool_calls")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if calls.is_empty() {
            if content.is_empty() {
                return Err("модель вернула пустой ответ".into());
            }
            return Ok(content);
        }
        let norm_calls: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let id = c
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("call_{round}_{i}"));
                let name = c
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let args = c
                    .pointer("/function/arguments")
                    .cloned()
                    .unwrap_or_else(|| json!("{}"));
                json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
            })
            .collect();
        messages.push(json!({
            "role": "assistant",
            "content": if content.is_empty() { Value::Null } else { Value::String(content.clone()) },
            "tool_calls": norm_calls,
        }));
        last_text = content;
        for c in &norm_calls {
            let id = c["id"].as_str().unwrap_or("").to_string();
            let name = c["function"]["name"].as_str().unwrap_or("").to_string();
            let args_str = c["function"]["arguments"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| c["function"]["arguments"].to_string());
            calls_made += 1;
            let result_text = if calls_made > 64 {
                "{\"ok\":false,\"error\":{\"code\":\"LIMIT\",\"message\":\"слишком много вызовов инструментов\"}}".to_string()
            } else {
                match serde_json::from_str::<Value>(&args_str) {
                    Ok(args) => {
                        let args = if args.is_object() { args } else { json!({}) };
                        let (resp_val, changed) = {
                            let mut s = lock_session(&state.shared);
                            history_ensure(state, &s.doc);
                            let before = s.doc.current_id();
                            let resp = dispatch(&mut s, &name, args);
                            let after = s.doc.current_id();
                            if after != before {
                                history_push(state, after);
                            }
                            (resp, after != before)
                        };
                        if changed {
                            touch_local(state);
                        }
                        truncate_chars(
                            &serde_json::to_string(&resp_val).unwrap_or_else(|_| "{}".into()),
                            TOOL_RESULT_CHARS,
                        )
                    }
                    Err(e) => format!(
                        "{{\"ok\":false,\"error\":{{\"code\":\"INVALID_ARGS\",\"message\":\"аргументы не JSON: {}\"}}}}",
                        snippet(&e.to_string())
                    ),
                }
            };
            messages.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": result_text,
            }));
        }
    }
    if !last_text.is_empty() {
        Ok(format!("{last_text}\n\n(лимит шагов агента исчерпан)"))
    } else {
        Err(format!("агент не уложился в {MAX_ROUNDS} шагов"))
    }
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

/// Marks this process as the studio (built-in agents can answer here) and
/// preloads the agent profiles. Does not start the polling thread.
pub fn init_runner(handle: &UiHandle) {
    handle.state().builtin_agent.store(true, Ordering::Relaxed);
    let _ = agent_profiles(handle.state());
}

/// One synchronous tick of the studio runner: adopts a newer published agent
/// snapshot into the undo history, then answers at most one pending chat
/// message with the selected built-in agent. Returns true when a message was
/// answered.
pub fn run_pending_once(handle: &UiHandle) -> bool {
    let state = handle.state();
    if !state.builtin_agent.load(Ordering::Relaxed) {
        return false;
    }
    let (id, profile) = effective_choice(state);
    if id == EXTERNAL {
        return false;
    }
    let Some(profile) = profile else {
        return false;
    };
    if state
        .agent_busy
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return false;
    }
    let _ = sync_published(state);
    let pending = ui::pending(&state.out_dir);
    let Some(msg) = pending.into_iter().next() else {
        state.agent_busy.store(false, Ordering::SeqCst);
        return false;
    };
    let result = run_builtin_agent(state, &profile, &msg);
    let rev = lock_session(&state.shared).doc.current_id();
    let reply_text = match result {
        Ok(t) if !t.trim().is_empty() => t,
        Ok(_) => "Готово.".to_string(),
        Err(e) => format!("⚠ Не удалось ответить ({}): {e}", profile.label),
    };
    ui::post_reply_by(
        &state.out_dir,
        &reply_text,
        Some(msg.id),
        rev,
        Some(&profile.label),
    );
    state.agent_busy.store(false, Ordering::SeqCst);
    true
}

/// Starts the studio background thread: every 500 ms adopts newer published
/// agent snapshots into the undo history and runs [`run_pending_once`].
pub fn start_runner(handle: UiHandle) {
    init_runner(&handle);
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let _ = handle.sync_published();
            let _ = run_pending_once(&handle);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ai_sculpt_agent_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tool_definitions_exclude_ui_tools_and_resolve_refs() {
        let defs = tool_definitions();
        assert!(defs.len() >= 30, "{}", defs.len());
        let names: Vec<&str> = defs
            .iter()
            .map(|d| d["function"]["name"].as_str().unwrap())
            .collect();
        assert!(!names.contains(&"ui_messages"));
        assert!(!names.contains(&"ui_reply"));
        assert!(names.contains(&"add_primitive"));
        for d in &defs {
            let name = d["function"]["name"].as_str().unwrap();
            let params = &d["function"]["parameters"];
            assert!(params.is_object(), "{name}: {params}");
            let s = params.to_string();
            assert!(!s.contains("$ref"), "unresolved $ref in {name}: {s}");
            assert!(!s.contains("\"definitions\""), "definitions left in {name}");
            assert!(!s.contains("\"$defs\""), "$defs left in {name}");
            assert!(!s.contains("$schema"), "$schema left in {name}");
        }
        // Some raw registry schemas do use $ref, so the sanitizer has real work.
        let raw_refs = list_tools()
            .iter()
            .filter(|t| t.input_schema.to_string().contains("$ref"))
            .count();
        assert!(raw_refs > 0, "expected some raw schemas with $ref");
        // A selector argument is inlined with its concrete fields.
        let inflate = defs
            .iter()
            .find(|d| d["function"]["name"] == "inflate")
            .unwrap();
        let s = inflate["function"]["parameters"].to_string();
        assert!(s.contains("\"selector\""), "{s}");
        assert!(s.contains("\"brush\""), "selector must be resolved: {s}");
        assert!(s.contains("\"sphere\""), "{s}");
    }

    #[test]
    fn sanitize_schema_resolves_refs_and_merges_siblings() {
        let raw = json!({
            "type": "object",
            "definitions": {
                "A": {
                    "type": "object",
                    "properties": {"x": {"type": "number", "default": 1.0}},
                    "required": ["x"],
                    "description": "doc A"
                }
            },
            "properties": {
                "first": {"$ref": "#/definitions/A", "description": "pick one"},
                "list": {"type": "array", "items": {"$ref": "#/definitions/A"}},
                "plain": {"type": "string"}
            },
            "required": ["first"]
        });
        let s = sanitize_schema(&raw);
        assert!(s.get("definitions").is_none(), "{s}");
        let first = &s["properties"]["first"];
        assert_eq!(first["type"], "object", "{s}");
        // Sibling keys win over the referenced definition's own keys.
        assert_eq!(first["description"], "pick one", "{s}");
        assert_eq!(first["properties"]["x"]["type"], "number", "{s}");
        assert!(first["properties"]["x"].get("default").is_none(), "{s}");
        assert_eq!(first["required"], json!(["x"]), "{s}");
        let item = &s["properties"]["list"]["items"];
        assert_eq!(item["type"], "object", "{s}");
        assert_eq!(item["properties"]["x"]["type"], "number", "{s}");
        assert_eq!(s["properties"]["plain"]["type"], "string");
        assert!(!s.to_string().contains("$ref"), "{s}");

        // $defs style refs and an unknown ref (reduced to its description).
        let d = json!({
            "$defs": {"B": {"type": "integer"}},
            "properties": {"b": {"$ref": "#/$defs/B"}, "gone": {"$ref": "#/$defs/Missing", "description": "was here"}}
        });
        let s = sanitize_schema(&d);
        assert_eq!(s["properties"]["b"]["type"], "integer", "{s}");
        assert_eq!(s["properties"]["gone"]["description"], "was here", "{s}");

        // Recursive definitions terminate (depth-limited).
        let cyclic = json!({
            "definitions": {"Loop": {"type": "object", "properties": {"next": {"$ref": "#/definitions/Loop"}}}},
            "$ref": "#/definitions/Loop"
        });
        let c = sanitize_schema(&cyclic);
        assert_eq!(c["type"], "object", "{c}");
    }

    #[test]
    fn load_profiles_reads_custom_and_opencode_configs() {
        let dir = tmp_dir("profiles");
        fs::write(
            dir.join("agents.json"),
            json!({"agents": [
                {
                    "name": "Local LLM",
                    "base_url": "http://127.0.0.1:8080/v1/",
                    "model": "test-model",
                    "api_key": "sk-local",
                    "system_prompt": "Будь краток.",
                    "timeout_s": 42
                },
                {
                    "name": "From Env",
                    "base_url": "https://env.example/v1",
                    "model": "m-env",
                    "api_key_env": "AI_SCULPT_AGENT_TEST_KEY"
                },
                {"name": "No Model", "base_url": "https://x.example/v1"},
                {"name": "No URL", "model": "m"},
                {"name": "Duplicate", "base_url": "https://dup.example/v1", "model": "m", "id": "custom:local-llm"}
            ]})
            .to_string(),
        )
        .unwrap();
        let oc = dir.join("opencode.json");
        fs::write(
            &oc,
            json!({
                "providers": {
                    "acme": {
                        "name": "Acme AI",
                        "settings": {"baseURL": "https://api.acme.test/v1/", "apiKey": "sk-acme"},
                        "models": {"m-1": {}, "m-2": {}}
                    },
                    "envp": {
                        "settings": {"baseURL": "https://env.test/v1"},
                        "env": ["AI_SCULPT_AGENT_TEST_OC_KEY"],
                        "models": {"em": {}}
                    },
                    "nourl": {"models": {"x": {}}},
                    "nomodels": {"settings": {"baseURL": "https://nomodels.test/v1"}}
                }
            })
            .to_string(),
        )
        .unwrap();
        // SAFETY: the test only sets variables unique to this test.
        unsafe {
            std::env::set_var("AI_SCULPT_AGENT_TEST_KEY", "sk-from-env");
            std::env::set_var("AI_SCULPT_AGENT_TEST_OC_KEY", "sk-oc-env");
        }
        let profiles = load_profiles_with(&dir, Some(&oc));
        let ids: Vec<&str> = profiles.iter().map(|p| p.id.as_str()).collect();

        let local = profiles
            .iter()
            .find(|p| p.id == "custom:local-llm")
            .unwrap();
        assert_eq!(local.label, "Local LLM");
        assert_eq!(local.provider, "Local LLM");
        assert_eq!(local.model, "test-model");
        assert_eq!(local.base_url, "http://127.0.0.1:8080/v1");
        assert_eq!(local.api_key, "sk-local");
        assert_eq!(local.system_prompt.as_deref(), Some("Будь краток."));
        assert_eq!(local.timeout_s, 42);
        assert_eq!(local.source, "custom");
        // Duplicate ids are skipped (first definition wins).
        assert_eq!(
            ids.iter().filter(|id| **id == "custom:local-llm").count(),
            1
        );
        // Key from an environment variable, default timeout.
        let env = profiles.iter().find(|p| p.id == "custom:from-env").unwrap();
        assert_eq!(env.api_key, "sk-from-env");
        assert_eq!(env.timeout_s, 240);
        // Agents without a URL or a model are dropped.
        assert!(
            !profiles
                .iter()
                .any(|p| p.label == "No Model" || p.label == "No URL")
        );

        let m1 = profiles.iter().find(|p| p.id == "oc:acme:m-1").unwrap();
        assert_eq!(m1.label, "Acme AI · m-1");
        assert_eq!(m1.provider, "Acme AI");
        assert_eq!(m1.model, "m-1");
        assert_eq!(m1.base_url, "https://api.acme.test/v1");
        assert_eq!(m1.api_key, "sk-acme");
        assert_eq!(m1.source, "opencode");
        assert!(ids.contains(&"oc:acme:m-2"));
        let em = profiles.iter().find(|p| p.id == "oc:envp:em").unwrap();
        assert_eq!(em.api_key, "sk-oc-env");
        assert_eq!(em.provider, "envp", "provider without a name uses its id");
        assert!(!profiles.iter().any(|p| p.id.starts_with("oc:nourl:")));
        assert!(!profiles.iter().any(|p| p.id.starts_with("oc:nomodels:")));

        // No OpenCode path given and no config auto-found → only custom agents.
        let only_custom = load_profiles_with(&dir, None);
        assert!(only_custom.iter().any(|p| p.id == "custom:local-llm"));

        unsafe {
            std::env::remove_var("AI_SCULPT_AGENT_TEST_KEY");
            std::env::remove_var("AI_SCULPT_AGENT_TEST_OC_KEY");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn agent_choice_round_trip() {
        let dir = tmp_dir("choice");
        assert_eq!(load_agent_choice(&dir), EXTERNAL);
        save_agent_choice(&dir, "oc:acme:m-1").unwrap();
        assert_eq!(load_agent_choice(&dir), "oc:acme:m-1");
        let v: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("ui_agent.json")).unwrap()).unwrap();
        assert_eq!(v["id"], "oc:acme:m-1");
        save_agent_choice(&dir, EXTERNAL).unwrap();
        assert_eq!(load_agent_choice(&dir), EXTERNAL);
        // Corrupt or empty files fall back to the external agent.
        fs::write(dir.join("ui_agent.json"), "{not json").unwrap();
        assert_eq!(load_agent_choice(&dir), EXTERNAL);
        fs::write(dir.join("ui_agent.json"), json!({"id": "  "}).to_string()).unwrap();
        assert_eq!(load_agent_choice(&dir), EXTERNAL);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn error_texts_and_worker_heartbeat() {
        assert_eq!(
            api_error_message(br#"{"error":{"message":"quota exhausted"}}"#).as_deref(),
            Some("quota exhausted")
        );
        assert_eq!(
            api_error_message(br#"{"error":"bad key"}"#).as_deref(),
            Some("bad key")
        );
        assert_eq!(
            api_error_message(br#"{"message":"nope"}"#).as_deref(),
            Some("nope")
        );
        assert_eq!(api_error_message(b"plain text"), None);
        assert_eq!(
            body_error_message(br#"{"error":{"message":"overloaded"}}"#).as_deref(),
            Some("overloaded")
        );
        assert_eq!(body_error_message(br#"{"error":null,"data":[]}"#), None);
        assert_eq!(body_error_message(br#"{"error":""}"#), None);
        assert_eq!(body_error_message(br#"{"choices":[]}"#), None);

        // Heartbeat: a fresh file makes the external agent available, stale
        // files of dead workers are ignored.
        let dir = tmp_dir("heartbeat");
        assert_eq!(external_health(&dir)["status"], "unavailable");
        let hb = touch_worker_heartbeat(&dir).unwrap();
        let h = external_health(&dir);
        assert_eq!(h["status"], "available", "{h}");
        let pid = std::process::id().to_string();
        assert!(h["detail"].as_str().unwrap().contains(&pid), "{h}");
        fs::write(
            dir.join("ui_workers").join("42.json"),
            json!({"pid": 42, "touched_ms": 1}).to_string(),
        )
        .unwrap();
        let h = external_health(&dir);
        assert_eq!(h["workers"].as_array().unwrap().len(), 1, "{h}");
        assert_eq!(h["workers"][0], std::process::id());
        assert!(hb.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
