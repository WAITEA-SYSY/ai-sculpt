//! Minimal MCP (Model Context Protocol) stdio server exposing the ai-sculpt
//! tool registry: JSON-RPC 2.0 over newline-delimited JSON on stdin/stdout.
//!
//! Supported methods: `initialize`, `notifications/initialized`, `ping`,
//! `tools/list`, `tools/call` (plus empty `resources/list` / `prompts/list`).

use std::io::{self, BufRead, Write};

use sculpt_ops::{Session, ToolKind, dispatch, list_tools};
use serde_json::{Value, json};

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
