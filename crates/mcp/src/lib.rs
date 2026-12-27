//! Minimal MCP (Model Context Protocol) stdio server exposing the ai-sculpt
//! tool registry: JSON-RPC 2.0 over newline-delimited JSON on stdin/stdout.
//!
//! Supported methods: `initialize`, `notifications/initialized`, `ping`,
//! `tools/list`, `tools/call` (plus empty `resources/list` / `prompts/list`).
//!
//! With [`serve_with_ui`] the server also hosts the local web UI
//! ([`ui`]): a three.js viewer plus a chat bridge (`ui_messages` / `ui_reply`
//! tools) so a person can inspect the model, select a part and leave a comment
//! for the agent.

pub mod agent;
pub mod ui;

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use sculpt_ops::{Session, ToolKind, dispatch, list_tools};
use serde_json::{Value, json};

pub use ui::UiHandle;

pub const SERVER_NAME: &str = "ai-sculpt";
pub const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const PROTOCOL_VERSION: &str = "2025-06-18";

const INSTRUCTIONS: &str = "ai-sculpt: 3D sculpting with deterministic SDF solvers. \
Coordinates in mm, object space. Start with get_state; measure before and after edits \
(probe, raycast, project, slice, mass_props, thickness_report, symmetry_error, components). \
Every mutating tool appends a revision and returns {ok, rev, data, summary} with a delta. \
Set acceptance criteria with criteria_set; only criteria_check reports PASS/FAIL. \
Use rollback(rev) to undo a failed edit. Slices are saved as PNG/SVG files under the out dir.";

/// Handles one JSON-RPC message. Returns `None` for notifications (no `id`).
pub fn handle_message(session: &mut Session, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    let result: Result<Value, (i64, String)> = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": SERVER_NAME, "version": SERVER_VERSION },
            "instructions": INSTRUCTIONS,
        })),
        "notifications/initialized" | "notifications/cancelled" => return None,
        "ping" => Ok(json!({})),
        "tools/list" => {
            let tools: Vec<Value> = list_tools()
                .into_iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.input_schema,
                        "annotations": {
                            "readOnlyHint": t.kind == ToolKind::ReadOnly,
                            "destructiveHint": t.kind == ToolKind::Mutating,
                            "idempotentHint": false,
                        },
                    })
                })
                .collect();
            Ok(json!({ "tools": tools }))
        }
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            let resp = dispatch(session, name, args);
            let text = serde_json::to_string(&resp).unwrap_or_else(|_| {
                "{\"ok\":false,\"error\":{\"code\":\"INTERNAL\",\"message\":\"serialization failed\"}}"
                    .to_string()
            });
            let is_error = !resp.ok;
            Ok(json!({
                "content": [ { "type": "text", "text": text } ],
                "structuredContent": resp,
                "isError": is_error,
            }))
        }
        "resources/list" => Ok(json!({ "resources": [] })),
        "prompts/list" => Ok(json!({ "prompts": [] })),
        other => Err((-32601, format!("method not found: {other}"))),
    };
    let id = id?;
    Some(match result {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err((code, message)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message },
        }),
    })
}

/// Serves newline-delimited JSON-RPC until the reader reaches EOF.
pub fn serve<R: BufRead, W: Write>(
    session: &mut Session,
    mut reader: R,
    mut writer: W,
) -> io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(msg) => handle_message(session, &msg),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": format!("parse error: {e}") },
            })),
        };
        if let Some(resp) = resp {
            serde_json::to_writer(&mut writer, &resp)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// Writes the current model snapshot for the web UI into `dir` (atomic rename):
/// `published.field` plus `published.json` with the revision, what produced it
/// (`tool`, `summary`, `created_ms`) and the library model it belongs to
/// (`model`, when known). Every pooled MCP worker publishes here, so the single
/// process that serves the UI port always shows the latest model regardless of
/// which worker handled the edit.
pub fn publish_snapshot(session: &Session, dir: &Path, rev: u32) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let pid = std::process::id();
    let tmp_field = dir.join(format!("published.tmp.{pid}.field"));
    sculpt_sdf::field_io::write_field(&tmp_field, session.doc.grid())?;
    std::fs::rename(&tmp_field, dir.join("published.field"))?;
    let mut meta = json!({ "rev": rev });
    if let Ok(r) = session.doc.revision(rev) {
        meta["tool"] = json!(r.op.tool);
        meta["summary"] = json!(r.op.summary);
        meta["created_ms"] = json!(r.created_ms);
    }
    if let Some(p) = &session.model_path {
        let abs = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        meta["model"] = json!(abs.to_string_lossy().replace('\\', "/"));
    }
    let tmp_meta = dir.join(format!("published.tmp.{pid}.json"));
    std::fs::write(&tmp_meta, meta.to_string())?;
    std::fs::rename(&tmp_meta, dir.join("published.json"))?;
    Ok(())
}

/// Revision recorded in `dir/published.json`, if a readable snapshot is there.
pub fn published_rev_on_disk(dir: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(dir.join("published.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    u32::try_from(v.get("rev")?.as_u64()?).ok()
}

/// Serves JSON-RPC on `reader`/`writer` for a session shared with another
/// thread. When `publish_dir` is set, the model snapshot for the web UI is
/// published there after every tool call that changed the document (and once
/// on the first message). A freshly started pooled worker holds an empty
/// document (rev 0): it does not overwrite a snapshot that another worker has
/// already published, so idle pool workers cannot blank the UI. The session
/// lock is held only while one message is handled.
pub fn serve_shared_publishing<R: BufRead, W: Write>(
    session: Arc<Mutex<Session>>,
    mut reader: R,
    mut writer: W,
    publish_dir: Option<PathBuf>,
) -> io::Result<()> {
    let mut published_rev: Option<u32> = None;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = {
            let mut guard = session.lock().unwrap_or_else(|p| p.into_inner());
            let resp = match serde_json::from_str::<Value>(trimmed) {
                Ok(msg) => handle_message(&mut guard, &msg),
                Err(e) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") },
                })),
            };
            if let Some(dir) = &publish_dir {
                let rev = resp
                    .as_ref()
                    .and_then(|r| r.pointer("/result/structuredContent"))
                    .and_then(|sc| {
                        if sc.get("ok").and_then(Value::as_bool) == Some(true) {
                            sc.get("rev").and_then(Value::as_u64).map(|v| v as u32)
                        } else {
                            None
                        }
                    });
                if published_rev.is_none() {
                    let cur = guard.doc.current_id();
                    // An empty, never-edited worker must not clobber the model
                    // another pooled worker published.
                    if cur == 0 && published_rev_on_disk(dir).is_some_and(|r| r > 0) {
                        published_rev = Some(0);
                    } else if publish_snapshot(&guard, dir, cur).is_ok() {
                        published_rev = Some(cur);
                    }
                }
                if let Some(r) = rev
                    && r > 0
                    && Some(r) != published_rev
                    && publish_snapshot(&guard, dir, r).is_ok()
                {
                    published_rev = Some(r);
                }
            }
            resp
        };
        if let Some(resp) = resp {
            serde_json::to_writer(&mut writer, &resp)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// Same as [`serve_shared_publishing`] without publishing a model snapshot.
pub fn serve_shared<R: BufRead, W: Write>(
    session: Arc<Mutex<Session>>,
    reader: R,
    writer: W,
) -> io::Result<()> {
    serve_shared_publishing(session, reader, writer, None)
}

/// Binds the web UI on `127.0.0.1:ui_port` (`0` = any free port) and serves
/// JSON-RPC while publishing model snapshots into `<out_dir>/ui_published`.
pub fn serve_with_ui<R: BufRead, W: Write>(
    session: Arc<Mutex<Session>>,
    reader: R,
    writer: W,
    ui_port: u16,
) -> io::Result<UiHandle> {
    let handle = ui::start(session.clone(), ui_port)?;
    let publish_dir = {
        let s = session.lock().unwrap_or_else(|p| p.into_inner());
        s.out_dir.join("ui_published")
    };
    serve_shared_publishing(session, reader, writer, Some(publish_dir))?;
    Ok(handle)
}
