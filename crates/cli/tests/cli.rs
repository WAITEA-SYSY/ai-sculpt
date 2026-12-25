//! CLI tests: the real `sculpt` binary as an MCP stdio server and the
//! state / measure / edit / export commands over field snapshots.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{Value, json};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_sculpt")
}

fn tmp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ai_sculpt_cli_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) -> (Option<i32>, Value, String) {
    let out = Command::new(bin()).args(args).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let parsed: Value = serde_json::from_str(stdout.trim()).unwrap_or(Value::Null);
    (
        out.status.code(),
        parsed,
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

fn rpc(stdin: &mut dyn Write, reader: &mut dyn BufRead, msg: &Value) -> Option<Value> {
    let line = serde_json::to_string(msg).unwrap();
    stdin.write_all(line.as_bytes()).unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
    msg.get("id")?;
    let mut resp = String::new();
    let n = reader.read_line(&mut resp).unwrap();
    assert!(n > 0, "server closed stdout before answering");
    Some(serde_json::from_str(resp.trim()).unwrap())
}

fn tool_call(
    stdin: &mut dyn Write,
    reader: &mut dyn BufRead,
    id: i64,
    name: &str,
    args: Value,
) -> Value {
    let resp = rpc(
        stdin,
        reader,
        &json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}}),
    )
    .unwrap();
    assert_eq!(resp["id"], id);
    resp["result"]["structuredContent"].clone()
}

#[test]
fn mcp_stdio_server_binary_smoke() {
    let dir = tmp_dir("mcp");
    let mut child = Command::new(bin())
        .args(["mcp", "--out"])
        .arg(dir.join("out"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculpt mcp");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    // initialize handshake
    let init = rpc(
        &mut stdin,
        &mut reader,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "cli-smoke", "version": "0.1"}}}),
    )
    .unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "ai-sculpt");
    assert!(init["result"]["capabilities"]["tools"].is_object());
    rpc(
        &mut stdin,
        &mut reader,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
    );

    // tools/list
    let list = rpc(
        &mut stdin,
        &mut reader,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    )
    .unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    assert!(tools.len() >= 27, "tools: {}", tools.len());
    for t in tools {
        assert!(t["name"].is_string());
        assert!(t["inputSchema"].is_object());
    }

    // Scenario: add_primitive -> assign_region -> inflate(region) -> slice -> criteria_check -> export
    let r = tool_call(
        &mut stdin,
        &mut reader,
        3,
        "add_primitive",
        json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 1);
    let r = tool_call(
        &mut stdin,
        &mut reader,
        4,
        "assign_region",
        json!({"selector": {"sphere": {"center": [10, 0, 0], "radius_mm": 3.0}}, "name": "nose"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = tool_call(
        &mut stdin,
        &mut reader,
        5,
        "inflate",
        json!({"selector": {"region": "nose"}, "amount_mm": 0.6, "falloff_mm": 1.5}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["rev"], 3);
    assert!(r["data"]["delta"]["volume_delta_mm3"].as_f64().unwrap() > 0.0);
    let r = tool_call(
        &mut stdin,
        &mut reader,
        6,
        "slice",
        json!({"plane_origin": [0, 0, 0], "plane_normal": [0, 0, 1], "want": "png"}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let png = PathBuf::from(r["data"]["png_path"].as_str().unwrap());
    assert!(png.exists(), "slice png must exist: {}", png.display());
    assert!(
        png.starts_with(dir.join("out")),
        "artifact must live in --out: {}",
        png.display()
    );
    let r = tool_call(
        &mut stdin,
        &mut reader,
        7,
        "criteria_set",
        json!({"items": [
            {"name": "vol", "metric": "volume.mm3", "op": ">=", "value": 4000.0},
            {"name": "sym", "metric": "symmetry.iou", "args": {"axis": 0}, "op": ">=", "value": 0.999}
        ]}),
    );
    assert_eq!(r["ok"], true, "{r}");
    let r = tool_call(&mut stdin, &mut reader, 8, "criteria_check", json!({}));
    assert_eq!(
        r["data"]["pass"], false,
        "asymmetric nose must fail strict symmetry: {r}"
    );
    assert_eq!(r["data"]["passed"], 1);
    let stl = dir.join("out").join("model.stl");
    let r = tool_call(
        &mut stdin,
        &mut reader,
        9,
        "export_mesh",
        json!({"path": stl.to_string_lossy()}),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["data"]["watertight"], true);
    assert!(stl.exists());
    let r = tool_call(&mut stdin, &mut reader, 10, "rollback", json!({"rev": 1}));
    assert_eq!(r["ok"], true, "{r}");
    let r = tool_call(&mut stdin, &mut reader, 11, "criteria_check", json!({}));
    assert_eq!(r["data"]["pass"], true, "{r}");

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(
        status.success(),
        "server must exit cleanly on EOF: {status:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_state_measure_edit_export_roundtrip() {
    let dir = tmp_dir("roundtrip");
    let doc = dir.join("model.field");
    let doc_s = doc.to_string_lossy().to_string();

    // state of a missing snapshot: empty document
    let (code, v, _) = run_cli(&["state", "--doc", &doc_s]);
    assert_eq!(code, Some(0));
    assert_eq!(v["ok"], true);
    assert_eq!(v["data"]["blocks"]["band"], 0);
    assert!(!doc.exists(), "state must not create the snapshot");

    // edit: add sphere, creates the snapshot
    let (code, v, _) = run_cli(&[
        "edit",
        &doc_s,
        "add_primitive",
        r#"{"kind":"sphere","center":[0,0,0],"radius_mm":10}"#,
    ]);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(v["ok"], true);
    assert_eq!(v["rev"], 1);
    assert!(doc.exists());

    // edit: label + inflate region
    let (code, v, _) = run_cli(&[
        "edit",
        &doc_s,
        "assign_region",
        r#"{"selector":{"sphere":{"center":[10,0,0],"radius_mm":3}},"name":"nose"}"#,
    ]);
    assert_eq!(code, Some(0), "{v}");
    let (code, v, _) = run_cli(&[
        "edit",
        &doc_s,
        "inflate",
        r#"{"selector":{"region":"nose"},"amount_mm":0.5,"falloff_mm":1.0}"#,
    ]);
    assert_eq!(code, Some(0), "{v}");
    assert!(v["data"]["delta"]["volume_delta_mm3"].as_f64().unwrap() > 0.0);

    // a succeeding edit saves the snapshot (each CLI run is a fresh document
    // loaded from the snapshot, so revisions restart at 0 and the edit is rev 1)
    let before = std::fs::read(&doc).unwrap();
    let (code, v, _) = run_cli(&[
        "edit",
        &doc_s,
        "inflate",
        r#"{"selector":{"region":"nose"},"amount_mm":0.1}"#,
    ]);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(v["ok"], true);
    assert_eq!(v["rev"], 1);
    let after_ok = std::fs::read(&doc).unwrap();
    assert_ne!(after_ok, before);
    // a failing edit leaves the snapshot untouched
    let (code, v, _) = run_cli(&[
        "edit",
        &doc_s,
        "inflate",
        r#"{"selector":{"all":true,"region":"nose"},"amount_mm":0.1}"#,
    ]);
    assert_eq!(code, Some(1), "invalid selector must fail: {v}");
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"]["code"], "INVALID_ARGS");
    assert_eq!(
        std::fs::read(&doc).unwrap(),
        after_ok,
        "failed edit must not touch the snapshot"
    );

    // measure: probe, mass_props, slice (artifacts next to the snapshot)
    let (code, v, _) = run_cli(&["measure", &doc_s, "probe", r#"{"point":[10.2,0,0]}"#]);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(v["data"]["inside"], true);
    assert_eq!(v["data"]["region"], "nose");
    let (code, v, _) = run_cli(&["measure", &doc_s, "mass_props", "{}"]);
    assert_eq!(code, Some(0), "{v}");
    let vol = v["data"]["volume_mm3"].as_f64().unwrap();
    assert!(vol > 4200.0, "volume {vol}");
    let (code, v, _) = run_cli(&[
        "measure",
        &doc_s,
        "slice",
        r#"{"plane_normal":[0,0,1],"extent_mm":30,"want":"both"}"#,
    ]);
    assert_eq!(code, Some(0), "{v}");
    let png = v["data"]["png_path"].as_str().unwrap();
    assert!(PathBuf::from(png).exists(), "slice png {png}");
    assert!(v["data"]["svg_path"].as_str().unwrap().ends_with(".svg"));

    // export mesh + field
    let stl = dir.join("model.stl").to_string_lossy().to_string();
    let (code, v, _) = run_cli(&["export", &doc_s, &stl]);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(v["watertight"], true);
    assert!(v["triangles"].as_u64().unwrap() > 1000);
    assert!(PathBuf::from(&stl).exists());
    let obj = dir.join("model.obj").to_string_lossy().to_string();
    let (code, v, _) = run_cli(&["export", &doc_s, &obj, "--format", "obj"]);
    assert_eq!(code, Some(0), "{v}");
    assert!(v["bytes"].as_u64().unwrap() > 1000);
    let copy = dir.join("copy.field").to_string_lossy().to_string();
    let (code, v, _) = run_cli(&["export", &doc_s, &copy]);
    assert_eq!(code, Some(0), "{v}");
    assert_eq!(v["format"], "field");
    let (code, v, _) = run_cli(&["state", "--doc", &copy]);
    assert_eq!(code, Some(0));
    assert!(v["data"]["blocks"]["band"].as_u64().unwrap() > 50);

    let _ = std::fs::remove_dir_all(&dir);
}
