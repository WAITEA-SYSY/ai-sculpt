//! MCP stdio tests: JSON-RPC framing, initialize, tools/list, tools/call.

use std::io::Cursor;

use sculpt_mcp::{PROTOCOL_VERSION, SERVER_NAME, handle_message, serve};
use sculpt_ops::Session;
use serde_json::{Value, json};

fn tmp_out(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("ai_sculpt_mcp_{name}_{}", std::process::id()))
}

#[test]
fn mcp_serve_round_trip_over_stdio() {
    let out = tmp_out("serve");
    let _ = std::fs::remove_dir_all(&out);
    let mut session = Session::new(0.25, 4.0, &out);
    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "add_primitive", "arguments": {"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0}}}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "probe", "arguments": {"point": [0, 0, 0]}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}),
        json!({"jsonrpc": "2.0", "id": 6, "method": "bogus/method"}),
        json!({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
    ];
    let mut input = String::new();
    for r in &requests {
        input.push_str(&serde_json::to_string(r).unwrap());
        input.push('\n');
    }
    input.push_str("not json at all\n");
    let mut output: Vec<u8> = Vec::new();
    serve(&mut session, Cursor::new(input), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // 8 requests: 7 with ids get a response (notification skipped), plus the
    // parse error response with id null.
    assert_eq!(lines.len(), 8, "lines: {text}");

    // initialize
    let init = &lines[0];
    assert_eq!(init["jsonrpc"], "2.0");
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["protocolVersion"], PROTOCOL_VERSION);
    assert_eq!(init["result"]["serverInfo"]["name"], SERVER_NAME);
    assert!(init["result"]["capabilities"]["tools"].is_object());
    assert!(
        init["result"]["instructions"]
            .as_str()
            .unwrap()
            .contains("criteria_check")
    );

    // tools/list
    let list = &lines[1];
    assert_eq!(list["id"], 2);
    let tools = list["result"]["tools"].as_array().unwrap();
    assert!(tools.len() >= 27, "tools: {}", tools.len());
    let add = tools.iter().find(|t| t["name"] == "add_primitive").unwrap();
    assert_eq!(add["annotations"]["readOnlyHint"], false);
    assert_eq!(add["annotations"]["destructiveHint"], true);
    assert!(add["inputSchema"]["properties"]["kind"].is_object());
    let probe = tools.iter().find(|t| t["name"] == "probe").unwrap();
    assert_eq!(probe["annotations"]["readOnlyHint"], true);

    // tools/call add_primitive
    let add_resp = &lines[2];
    assert_eq!(add_resp["id"], 3);
    let res = &add_resp["result"];
    assert_eq!(res["isError"], false);
    assert_eq!(res["structuredContent"]["ok"], true);
    assert_eq!(res["structuredContent"]["rev"], 1);
    assert!(
        res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("сфера")
    );
    let structured: Value =
        serde_json::from_str(res["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(structured, res["structuredContent"]);

    // tools/call probe
    let probe_resp = &lines[3];
    assert_eq!(
        probe_resp["result"]["structuredContent"]["data"]["inside"],
        true
    );
    assert_eq!(
        probe_resp["result"]["structuredContent"]["data"]["far"],
        true
    );

    // unknown tool → ok:false, isError:true, code UNKNOWN_TOOL
    let bad = &lines[4]["result"];
    assert_eq!(bad["isError"], true);
    assert_eq!(bad["structuredContent"]["ok"], false);
    assert_eq!(bad["structuredContent"]["error"]["code"], "UNKNOWN_TOOL");

    // unknown method → JSON-RPC error -32601
    assert_eq!(lines[5]["id"], 6);
    assert_eq!(lines[5]["error"]["code"], -32601);

    // ping
    assert_eq!(lines[6], json!({"jsonrpc": "2.0", "id": 7, "result": {}}));

    // malformed line → parse error -32700
    assert_eq!(lines[7]["error"]["code"], -32700);
    assert!(lines[7]["id"].is_null());

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn mcp_notifications_get_no_response() {
    let out = tmp_out("notif");
    let mut session = Session::new(0.25, 4.0, &out);
    assert!(
        handle_message(
            &mut session,
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .is_none()
    );
    assert!(handle_message(&mut session, &json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}})).is_none());
    // A request without an id is also not answered.
    assert!(handle_message(&mut session, &json!({"jsonrpc": "2.0", "method": "ping"})).is_none());
    // Session state is unchanged by notifications.
    assert_eq!(session.doc.current_id(), 0);
}

#[test]
fn mcp_tools_call_full_cycle() {
    let out = tmp_out("cycle");
    let _ = std::fs::remove_dir_all(&out);
    let mut session = Session::new(0.25, 4.0, &out);
    let mut next_id = 0;
    let mut call = |session: &mut Session, name: &str, args: Value| -> Value {
        next_id += 1;
        let resp = handle_message(
            session,
            &json!({"jsonrpc": "2.0", "id": next_id, "method": "tools/call", "params": {"name": name, "arguments": args}}),
        )
        .unwrap();
        assert_eq!(resp["id"], next_id);
        resp["result"]["structuredContent"].clone()
    };

    let r = call(
        &mut session,
        "add_primitive",
        json!({"kind": "sphere", "radius_mm": 10.0, "center": [0, 0, 0]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 1);
    let r = call(
        &mut session,
        "assign_region",
        json!({"selector": {"sphere": {"center": [10, 0, 0], "radius_mm": 3.0}}, "name": "cheek"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut session,
        "inflate",
        json!({"selector": {"region": "cheek"}, "amount_mm": 0.5, "falloff_mm": 1.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = call(
        &mut session,
        "slice",
        json!({"plane_normal": [0, 0, 1], "want": "png"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let png = r["data"]["png_path"].as_str().unwrap();
    assert!(std::path::Path::new(png).exists(), "slice png {png}");
    let r = call(
        &mut session,
        "criteria_set",
        json!({"items": [{"name": "vol", "metric": "volume.mm3", "op": ">=", "value": 4000.0}]}),
    );
    assert_eq!(r["data"]["count"], 1);
    let r = call(&mut session, "criteria_check", json!({}));
    assert_eq!(r["data"]["pass"], true, "{r}");
    let stl = out.join("out.stl");
    let r = call(
        &mut session,
        "export_mesh",
        json!({"path": stl.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["watertight"], true);
    assert!(stl.exists());
    let r = call(&mut session, "rollback", json!({"rev": 1}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 4);

    let _ = std::fs::remove_dir_all(&out);
}
