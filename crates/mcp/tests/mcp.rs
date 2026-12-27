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

mod ui_http {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::{Arc, Mutex};

    use sculpt_ops::{Session, dispatch};
    use serde_json::{Value, json};

    fn http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, Vec<u8>) {
        http_bytes(addr, method, path, body.unwrap_or("").as_bytes())
    }

    fn http_bytes(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: &[u8],
    ) -> (u16, Vec<u8>) {
        let mut s = TcpStream::connect(addr).unwrap();
        let ctype = if body.starts_with(b"\x89PNG") {
            "image/png"
        } else {
            "application/json"
        };
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(body).unwrap();
        // Read until EOF. Windows may report a connection reset when the
        // server closes right after writing the response: keep what arrived.
        let mut buf = Vec::new();
        let mut chunk = [0u8; 65536];
        loop {
            match s.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                    panic!("connection reset before response head ({method} {path}): {e}");
                }
                Err(e) => panic!("read failed ({method} {path}): {e}"),
            }
        }
        let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            panic!("no response head ({method} {path}): {} bytes", buf.len());
        };
        let head = String::from_utf8_lossy(&buf[..pos]).to_string();
        let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, buf[pos + 4..].to_vec())
    }

    #[test]
    fn ui_server_serves_page_mesh_labels_and_chat() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let mut sess = Session::new(0.5, 4.0, &out);
        let r = dispatch(
            &mut sess,
            "add_primitive",
            json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0, "region": "ball"}),
        );
        assert!(r.ok, "{}", r.summary.clone().unwrap_or_default());
        let shared = Arc::new(Mutex::new(sess));
        sculpt_ops::ui::reset(&out);

        // serve_with_ui binds the UI server and returns the handle after EOF.
        let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}});
        let handle = sculpt_mcp::serve_with_ui(
            shared.clone(),
            std::io::Cursor::new(format!("{init}\n")),
            Vec::new(),
            0,
        )
        .unwrap();
        let addr = handle.addr;

        // The single-page app.
        let (status, body) = http(addr, "GET", "/", None);
        assert_eq!(status, 200);
        let html = String::from_utf8_lossy(&body);
        assert!(
            html.contains("ai-sculpt") && html.contains("three.module.js"),
            "html len {}",
            html.len()
        );

        // Meta: revision, regions, bounds.
        let (status, body) = http(addr, "GET", "/api/meta", None);
        assert_eq!(status, 200);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["rev"], 1);
        assert!(
            meta["regions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["name"] == "ball"),
            "{meta}"
        );
        assert!(
            meta["bounds_mm"]["min"][0].as_f64().unwrap() < -9.0,
            "{meta}"
        );

        // Mesh as GLB (magic "glTF") and u16 labels per vertex (all "ball").
        let (status, glb) = http(addr, "GET", "/api/mesh.glb", None);
        assert_eq!(status, 200);
        assert_eq!(&glb[..4], b"glTF");
        let (status, labels) = http(addr, "GET", "/api/labels.bin", None);
        assert_eq!(status, 200);
        assert!(labels.len() >= 2 && labels.len() % 2 == 0);
        let ball_id = meta["regions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "ball")
            .unwrap()["id"]
            .as_u64()
            .unwrap() as u16;
        let first = u16::from_le_bytes([labels[0], labels[1]]);
        assert_eq!(first, ball_id, "vertex labels carry the region");

        // Pick a point inside the ball: region "ball"; far outside: body (0).
        let (_, body) = http(addr, "GET", "/api/pick?x=9.5&y=0&z=0", None);
        let pick: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pick["region"], "ball", "{pick}");
        let (_, body) = http(addr, "GET", "/api/pick?x=50&y=0&z=0", None);
        let pick: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pick["region_id"], 0, "{pick}");

        // Chat: POST a user comment with a selection, then read it back.
        let post = json!({"text": "сделай шипы", "selection": {"kind": "region", "region": "ball", "region_id": ball_id}});
        let (status, body) = http(addr, "POST", "/api/messages", Some(&post.to_string()));
        assert_eq!(status, 200);
        let sent: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(sent["ok"], true, "{sent}");
        assert_eq!(sent["message"]["text"], "сделай шипы");
        let (status, body) = http(addr, "GET", "/api/messages?since=0", None);
        assert_eq!(status, 200);
        let msgs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(msgs["messages"].as_array().unwrap().len(), 1);
        assert_eq!(msgs["pending"], 1);
        assert_eq!(msgs["messages"][0]["selection"]["region"], "ball");
        // The agent side sees it through the MCP tool in the same inbox.
        let mut guard = shared.lock().unwrap();
        let r = dispatch(&mut guard, "ui_messages", json!({}));
        assert_eq!(
            r.data.as_ref().unwrap()["pending_count"],
            1,
            "{}",
            r.summary.clone().unwrap_or_default()
        );
        let r = dispatch(&mut guard, "ui_reply", json!({"text": "Готово"}));
        assert!(r.ok);
        drop(guard);
        let (_, body) = http(addr, "GET", "/api/messages?since=1", None);
        let msgs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(msgs["messages"][0]["role"], "assistant");
        assert_eq!(msgs["pending"], 0);

        // Bad input is rejected without panicking.
        let (status, body) = http(addr, "POST", "/api/messages", Some("{\"text\": \"   \"}"));
        assert_eq!(status, 200);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["ok"], false);

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn ui_published_model_and_shared_inbox_across_workers() {
        // Pooled MCP workers: worker A binds the UI port and serves an empty
        // session; worker B (another process in real life) edits a different
        // Session with the same --out directory and publishes snapshots.
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_pool_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let shared_a = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        sculpt_ops::ui::reset(&out);
        let handle = sculpt_mcp::ui::start(shared_a.clone(), 0).unwrap();
        let addr = handle.addr;

        let mut sess_b = Session::new(0.5, 4.0, &out);
        let r = dispatch(
            &mut sess_b,
            "add_primitive",
            json!({"kind": "cone", "base": [0, 0, 0], "apex": [0, 0, 20], "radius_mm": 5.0, "region": "ray"}),
        );
        assert!(r.ok);
        let publish_dir = out.join("ui_published");
        sculpt_mcp::publish_snapshot(&sess_b, &publish_dir, 1).unwrap();

        // The UI served by worker A shows worker B's model.
        let (status, body) = http(addr, "GET", "/api/meta", None);
        assert_eq!(status, 200);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["rev"], 1, "{meta}");
        assert_eq!(meta["published"], true, "{meta}");
        assert!(
            meta["regions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["name"] == "ray"),
            "{meta}"
        );
        let (status, glb) = http(addr, "GET", "/api/mesh.glb", None);
        assert_eq!(status, 200);
        assert_eq!(&glb[..4], b"glTF");

        // A comment posted in the UI is visible to worker B and its reply comes back.
        let post = json!({"text": "вытяни луч", "selection": {"kind": "sphere", "point_mm": [0.0, 0.0, 12.0], "radius_mm": 6.0}});
        let (_, body) = http(addr, "POST", "/api/messages", Some(&post.to_string()));
        let sent: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(sent["ok"], true, "{sent}");
        assert_eq!(sent["message"]["rev"], 1);
        let r = dispatch(&mut sess_b, "ui_messages", json!({}));
        assert_eq!(
            r.data.as_ref().unwrap()["pending_count"],
            1,
            "{}",
            r.summary.clone().unwrap_or_default()
        );
        assert_eq!(
            r.data.as_ref().unwrap()["pending"][0]["selection"]["kind"],
            "sphere"
        );
        let r = dispatch(&mut sess_b, "ui_reply", json!({"text": "вытянул"}));
        assert!(r.ok);
        let (_, body) = http(addr, "GET", "/api/messages?since=1", None);
        let msgs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(msgs["messages"][0]["text"], "вытянул");
        assert_eq!(msgs["pending"], 0);

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn fresh_worker_does_not_clobber_published_snapshot() {
        // Worker B published an edited model (rev 3).
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_pool2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let publish_dir = out.join("ui_published");
        let mut sess_b = Session::new(0.5, 4.0, &out);
        let r = dispatch(
            &mut sess_b,
            "add_primitive",
            json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 8.0, "region": "ball"}),
        );
        assert!(r.ok);
        sculpt_mcp::publish_snapshot(&sess_b, &publish_dir, 3).unwrap();
        let before = std::fs::read(publish_dir.join("published.field")).unwrap();
        let read_call = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_state", "arguments": {}}});

        // A freshly spawned pool worker (empty document, rev 0) handles a read
        // call: the published snapshot stays as worker B left it.
        let add_call = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "add_primitive", "arguments": {"kind": "sphere", "center": [0, 0, 0], "radius_mm": 4.0, "region": "dot"}}});
        let fresh = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        let mut out_buf = Vec::new();
        let mut reader = std::io::Cursor::new(format!("{read_call}\n"));
        // First message: read only.
        sculpt_mcp::serve_shared_publishing(
            fresh.clone(),
            &mut reader,
            &mut out_buf,
            Some(publish_dir.clone()),
        )
        .unwrap();
        assert!(
            String::from_utf8_lossy(&out_buf).contains("\"rev\":0"),
            "{}",
            String::from_utf8_lossy(&out_buf)
        );
        assert_eq!(
            std::fs::read(publish_dir.join("published.field")).unwrap(),
            before,
            "an empty fresh worker must not overwrite the published model"
        );
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(publish_dir.join("published.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(meta["rev"], 3, "{meta}");

        // The same worker now edits its document (rev 1): the snapshot is replaced.
        let mut out_buf = Vec::new();
        sculpt_mcp::serve_shared_publishing(
            fresh,
            std::io::Cursor::new(format!("{add_call}\n")),
            &mut out_buf,
            Some(publish_dir.clone()),
        )
        .unwrap();
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(publish_dir.join("published.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(meta["rev"], 1, "{meta}");
        assert_ne!(
            std::fs::read(publish_dir.join("published.field")).unwrap(),
            before
        );

        // Without any snapshot on disk a fresh worker publishes its empty model.
        let out2 = std::env::temp_dir().join(format!("ai_sculpt_ui_pool3_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out2);
        let dir2 = out2.join("ui_published");
        let fresh2 = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out2)));
        sculpt_mcp::serve_shared_publishing(
            fresh2,
            std::io::Cursor::new(format!("{read_call}\n")),
            Vec::new(),
            Some(dir2.clone()),
        )
        .unwrap();
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(dir2.join("published.json")).unwrap())
                .unwrap();
        assert_eq!(meta["rev"], 0, "{meta}");
        assert!(dir2.join("published.field").exists());

        let _ = std::fs::remove_dir_all(&out);
        let _ = std::fs::remove_dir_all(&out2);
    }

    #[test]
    fn ui_studio_styles_models_refs_and_render() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_studio_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        sculpt_ops::ui::reset(&out);
        let mut sess = Session::new(0.5, 4.0, &out);
        let r = dispatch(
            &mut sess,
            "add_primitive",
            json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0, "region": "ball"}),
        );
        assert!(r.ok);
        let r = dispatch(
            &mut sess,
            "add_primitive",
            json!({"kind": "box", "center": [14, 0, 0], "half_extents_mm": [3, 3, 3], "region": "dot"}),
        );
        assert!(r.ok);
        // A reference with RGB pixels for the texture mode.
        let rect = sculpt_refs::WorldRect {
            origin: glam::Vec3::new(-20.0, 0.0, 20.0),
            u_mm: glam::Vec3::new(40.0, 0.0, 0.0),
            v_mm: glam::Vec3::new(0.0, 0.0, -40.0),
        };
        let mask = sculpt_refs::Mask::filled(16, 16, true);
        let id = sess.doc.refs.add("front", rect, "synthetic", mask);
        sess.doc.refs.set_rgb(id, vec![200u8; 16 * 16 * 3]);
        let shared = Arc::new(Mutex::new(sess));
        let handle = sculpt_mcp::ui::start(shared.clone(), 0).unwrap();
        handle.claim_local();
        let addr = handle.addr;

        // Page + vendored three.js (works offline, no CDN).
        let (status, body) = http(addr, "GET", "/", None);
        assert_eq!(status, 200);
        let html = String::from_utf8_lossy(&body);
        assert!(
            html.contains("/vendor/three.module.js"),
            "page must use vendored three.js"
        );
        assert!(!html.contains("cdn.jsdelivr.net"), "no CDN dependency");
        let (status, js) = http(addr, "GET", "/vendor/three.module.js", None);
        assert_eq!(status, 200);
        assert!(String::from_utf8_lossy(&js).contains("REVISION"));
        for f in [
            "/vendor/addons/controls/OrbitControls.js",
            "/vendor/addons/loaders/GLTFLoader.js",
            "/vendor/addons/utils/BufferGeometryUtils.js",
            "/vendor/addons/environments/RoomEnvironment.js",
        ] {
            let (status, js) = http(addr, "GET", f, None);
            assert_eq!(status, 200, "{f}");
            assert!(js.len() > 500, "{f}");
        }

        // Region style: explicit colour, roughness, metalness.
        let body =
            json!({"region": "ball", "color": "#3366cc", "roughness": 0.2, "metalness": 0.8})
                .to_string();
        let (_, body) = http(addr, "POST", "/api/style", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["style"]["color"], "#3366cc");
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["rev"], 3, "{meta}");
        assert_eq!(meta["source"], "local");
        let ball = meta["regions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "ball")
            .unwrap();
        assert_eq!(ball["style"]["color"], "#3366cc");
        assert_eq!(ball["style"]["explicit"], true);
        assert_eq!(ball["style"]["metalness"], 0.8);
        let (status, glb) = http(addr, "GET", "/api/mesh.glb", None);
        assert_eq!(status, 200);
        assert_eq!(&glb[..4], b"glTF");
        // Reset → default style by name.
        let body = json!({"region": "ball", "reset": true}).to_string();
        let (_, body) = http(addr, "POST", "/api/style", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["style"]["explicit"], false, "{res}");
        // Unknown region → ok:false.
        let body = json!({"region": "nope", "color": "#000000"}).to_string();
        let (_, body) = http(addr, "POST", "/api/style", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false);

        // Model library: empty, save, list, preview, new, open.
        let (_, body) = http(addr, "GET", "/api/models", None);
        let list: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(list["models"].as_array().unwrap().len(), 0, "{list}");
        let body = json!({"name": "studio test"}).to_string();
        let (_, body) = http(addr, "POST", "/api/models/save", Some(&body));
        let saved: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(saved["ok"], true, "{saved}");
        assert_eq!(saved["id"], "models/studio test.field");
        assert!(out.join("models").join("studio test.field").is_file());
        // The reference sidecar is saved next to the model.
        assert!(out.join("models").join("studio test.refs.json").is_file());
        assert!(out.join("models").join("studio test.ref.png").is_file());
        let (_, body) = http(addr, "GET", "/api/models", None);
        let list: Value = serde_json::from_slice(&body).unwrap();
        let models = list["models"].as_array().unwrap();
        assert_eq!(models.len(), 1, "{list}");
        assert_eq!(models[0]["name"], "studio test");
        assert_eq!(models[0]["current"], true);
        let preview_url = models[0]["preview"].as_str().unwrap().to_string();
        let (status, png) = http(addr, "GET", &preview_url, None);
        assert_eq!(status, 200);
        assert!(
            png.len() > 500 && &png[..4] == b"\x89PNG",
            "preview png len {}",
            png.len()
        );

        // New model: empty document, no local model.
        let (_, body) = http(addr, "POST", "/api/models/new", Some("{}"));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["rev"], 0);
        assert!(meta["local_model"].is_null(), "{meta}");
        assert_eq!(meta["regions"].as_array().unwrap().len(), 1);

        // Open the saved model by id: both regions and the reference come back.
        let body = json!({"id": "models/studio test.field"}).to_string();
        let (_, body) = http(addr, "POST", "/api/models/open", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["name"], "studio test");
        assert_eq!(res["regions"], 3, "{res}");
        assert_eq!(res["refs"], 1, "{res}");
        let (_, body) = http(addr, "GET", "/api/refs", None);
        let refs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(refs["refs"].as_array().unwrap().len(), 1, "{refs}");
        assert_eq!(refs["refs"][0]["has_image"], true);
        assert_eq!(refs["refs"][0]["view"], "front");
        let (status, img) = http(addr, "GET", "/api/ref/image?view=front", None);
        assert_eq!(status, 200);
        assert_eq!(&img[..4], b"\x89PNG");
        let (status, msk) = http(addr, "GET", "/api/ref/mask?view=front", None);
        assert_eq!(status, 200);
        assert_eq!(&msk[..4], b"\x89PNG");

        // Brush raycast endpoint: exact first surface hit + normal + region.
        let (_, body) = http(
            addr,
            "GET",
            "/api/raycast?ox=0&oy=-40&oz=0&dx=0&dy=1&dz=0&max=0",
            None,
        );
        let rc: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(rc["ok"], true, "{rc}");
        assert_eq!(rc["hit"], true, "{rc}");
        let py = rc["point_mm"][1].as_f64().unwrap();
        assert!((py + 10.0).abs() < 0.35, "{rc}");
        assert!(rc["normal"][1].as_f64().unwrap() < -0.9, "{rc}");
        // The surface itself is the boundary: the solid-side cell is either
        // the primitive's region or the surrounding body.
        assert!(
            matches!(rc["region"].as_str(), Some("ball") | Some("body")),
            "{rc}"
        );
        // A ray pointing away misses.
        let (_, body) = http(
            addr,
            "GET",
            "/api/raycast?ox=0&oy=-40&oz=0&dx=0&dy=-1&dz=0",
            None,
        );
        let rc: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(rc["hit"], false, "{rc}");

        // Deleting the open model is refused; deleting another library model works.
        let body = json!({"id": "models/studio test.field"}).to_string();
        let (_, body) = http(addr, "POST", "/api/models/delete", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false, "{res}");
        std::fs::copy(
            out.join("models").join("studio test.field"),
            out.join("models").join("copy.field"),
        )
        .unwrap();
        let body = json!({"id": "models/copy.field"}).to_string();
        let (_, body) = http(addr, "POST", "/api/models/delete", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert!(!out.join("models").join("copy.field").exists());

        // Screenshot: a PNG body is saved under <out>/renders.
        let mut png_body = b"\x89PNG\r\n\x1a\n".to_vec();
        png_body.extend_from_slice(&[0u8; 16]);
        let (_, body) = http_bytes(addr, "POST", "/api/render", &png_body);
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        let path = std::path::PathBuf::from(res["path"].as_str().unwrap());
        assert!(
            path.is_file() && path.starts_with(out.join("renders")),
            "{}",
            res["path"]
        );
        let (_, body) = http_bytes(addr, "POST", "/api/render", b"not a png");
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false);

        // Brush selection comments travel through the inbox unchanged.
        let sel = json!({
            "kind": "brush", "region": "brush", "radius_mm": 6.0,
            "points": [[10.0, 0.0, 0.0], [11.0, 0.0, 2.0]],
            "point_mm": [10.5, 0.0, 1.0],
            "bbox_mm": {"min": [10.0, 0.0, 0.0], "max": [11.0, 0.0, 2.0]}
        });
        let post = json!({"text": "вытяни здесь", "selection": sel}).to_string();
        let (_, body) = http(addr, "POST", "/api/messages", Some(&post));
        let sent: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(sent["ok"], true, "{sent}");
        {
            let mut guard = shared.lock().unwrap();
            let r = dispatch(&mut guard, "ui_messages", json!({}));
            let pend = r.data.as_ref().unwrap()["pending"][0]["selection"].clone();
            assert_eq!(pend["kind"], "brush", "{pend}");
            assert_eq!(pend["radius_mm"], 6.0, "{pend}");
            assert_eq!(pend["points"].as_array().unwrap().len(), 2, "{pend}");
            let r = dispatch(&mut guard, "ui_reply", json!({"text": "готово"}));
            assert!(r.ok);
        }

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn ui_published_wins_until_local_action_adopts_it() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_adopt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        sculpt_ops::ui::reset(&out);
        let shared = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        let handle = sculpt_mcp::ui::start(shared.clone(), 0).unwrap();
        let addr = handle.addr;

        // A pooled MCP worker publishes a model with a "ray" region (rev 5).
        let mut sess_b = Session::new(0.5, 4.0, &out);
        let r = dispatch(
            &mut sess_b,
            "add_primitive",
            json!({"kind": "cone", "base": [0, 0, 0], "apex": [0, 0, 20], "radius_mm": 5.0, "region": "ray"}),
        );
        assert!(r.ok);
        let publish_dir = out.join("ui_published");
        sculpt_mcp::publish_snapshot(&sess_b, &publish_dir, 5).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));

        // The published snapshot is shown (the local session was never touched).
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["rev"], 5, "{meta}");
        assert_eq!(meta["source"], "published", "{meta}");

        // A local style edit adopts the published model into the local session
        // as a new revision (so the undo history keeps the agent's edit) and
        // commits the style on top of it.
        let body = json!({"region": "ray", "color": "#ff0000"}).to_string();
        let (_, body) = http(addr, "POST", "/api/style", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["source"], "local", "{meta}");
        assert_eq!(meta["rev"], 2, "{meta}");
        assert!(meta["local_model"].is_null(), "{meta}");
        let ray = meta["regions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "ray")
            .unwrap();
        assert_eq!(ray["style"]["color"], "#ff0000");
        {
            let s = shared.lock().unwrap();
            let g = s.doc.grid();
            let id = g.region_by_name("ray").unwrap().id;
            assert_eq!(g.style(id).hex(), "#ff0000");
            // The adopted geometry is the agent's cone.
            assert!(g.bounds_mm().is_some());
        }

        // A newer agent publish wins again.
        std::thread::sleep(std::time::Duration::from_millis(15));
        let r = dispatch(
            &mut sess_b,
            "add_primitive",
            json!({"kind": "sphere", "center": [0, 0, 25], "radius_mm": 3.0, "region": "tip"}),
        );
        assert!(r.ok);
        sculpt_mcp::publish_snapshot(&sess_b, &publish_dir, 6).unwrap();
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["rev"], 6, "{meta}");
        assert_eq!(meta["source"], "published", "{meta}");

        // The desktop app claiming the local session switches the view back.
        handle.claim_local();
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["source"], "local", "{meta}");
        assert_eq!(meta["rev"], 2, "{meta}");

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    fn close(a: f64, b: f32) -> bool {
        (a - b as f64).abs() < 0.011
    }

    fn v3j(v: &Value) -> [f64; 3] {
        let a = v.as_array().unwrap();
        [
            a[0].as_f64().unwrap(),
            a[1].as_f64().unwrap(),
            a[2].as_f64().unwrap(),
        ]
    }

    fn near3(got: &Value, want: [f64; 3]) -> bool {
        let g = v3j(got);
        (0..3).all(|i| (g[i] - want[i]).abs() < 0.02)
    }

    /// RGB PNG: near-white background, optional dark red subject rectangle
    /// `(x0, y0, x1, y1)` inclusive.
    fn test_png(w: usize, h: usize, rect: Option<(usize, usize, usize, usize)>) -> Vec<u8> {
        let mut rgb = vec![240u8; w * h * 3];
        if let Some((x0, y0, x1, y1)) = rect {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let i = (y * w + x) * 3;
                    rgb[i] = 200;
                    rgb[i + 1] = 30;
                    rgb[i + 2] = 30;
                }
            }
        }
        sculpt_refs::encode_rgb_png(&rgb, w, h)
    }

    #[test]
    fn ui_photo_refs_upload_fit_replace_delete() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_photo_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        sculpt_ops::ui::reset(&out);
        let shared = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        let handle = sculpt_mcp::ui::start(shared.clone(), 0).unwrap();
        let addr = handle.addr;
        {
            let mut s = shared.lock().unwrap();
            let r = dispatch(
                &mut s,
                "add_primitive",
                json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0, "region": "ball"}),
            );
            assert!(r.ok);
        }
        // Save the model first: uploaded photos go into the sidecar at once.
        let body = json!({"name": "photo test"}).to_string();
        let (_, body) = http(addr, "POST", "/api/models/save", Some(&body));
        let saved: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(saved["ok"], true, "{saved}");

        let b = shared.lock().unwrap().doc.grid().bounds_mm().unwrap();
        let (bmin, bmax) = (b.min, b.max);
        let (ex, ey, ez) = (bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z);
        let (cx, cy) = ((bmin.x + bmax.x) * 0.5, (bmin.y + bmax.y) * 0.5);

        // 1. Front photo, silhouette fit: subject x 8..=23 (16 px), y 5..=19 (15 px)
        // on a 40x30 canvas.
        let png = test_png(40, 30, Some((8, 5, 23, 19)));
        let (status, body) = http_bytes(
            addr,
            "POST",
            "/api/refs/add?view=front&fit=silhouette",
            &png,
        );
        assert_eq!(status, 200);
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["mask_auto"], true, "{res}");
        assert_eq!(res["replaced"], false, "{res}");
        assert_eq!(res["fit"], "silhouette", "{res}");
        assert_eq!(res["bbox_px"], json!([8, 5, 23, 19]), "{res}");
        let sx = ex / 16.0;
        let sy = ez / 15.0;
        assert!(close(res["pixel_mm"][0].as_f64().unwrap(), sx), "{res}");
        assert!(close(res["pixel_mm"][1].as_f64().unwrap(), sy), "{res}");
        let front_id = res["ref_id"].as_u64().unwrap();
        let r0 = &res["ref"];
        assert_eq!(r0["id"], front_id);
        assert_eq!(r0["view"], "front");
        assert_eq!(r0["width"], 40);
        assert_eq!(r0["height"], 30);
        assert_eq!(r0["has_image"], true);
        assert!(close(
            r0["foreground_frac"].as_f64().unwrap(),
            240.0 / 1200.0
        ));
        assert_eq!(r0["preview"], format!("/api/ref/image?id={front_id}"));
        // Front camera at -Y: image right = +X, image down = -Z; the subject's
        // bbox maps exactly onto the model's bounds in this view.
        let rect = &r0["world_rect_mm"];
        assert!(
            near3(
                &rect["origin"],
                [
                    bmin.x as f64 - 8.0 * sx as f64,
                    cy as f64,
                    bmax.z as f64 + 5.0 * sy as f64
                ]
            ),
            "{rect}"
        );
        assert!(near3(&rect["u_mm"], [40.0 * sx as f64, 0.0, 0.0]), "{rect}");
        assert!(
            near3(&rect["v_mm"], [0.0, 0.0, -30.0 * sy as f64]),
            "{rect}"
        );
        // Pixel (8, 5) lands on the bbox top-left (bmin.x, *, bmax.z), pixel
        // (24, 20) (just past the subject) on the bottom-right (bmax.x, *, bmin.z).
        let (o, u, v) = (v3j(&rect["origin"]), v3j(&rect["u_mm"]), v3j(&rect["v_mm"]));
        let at = |px: f64, py: f64| {
            [
                o[0] + u[0] * px / 40.0 + v[0] * py / 30.0,
                o[2] + u[2] * px / 40.0 + v[2] * py / 30.0,
            ]
        };
        let tl = at(8.0, 5.0);
        let br = at(24.0, 20.0);
        assert!(
            (tl[0] - bmin.x as f64).abs() < 0.02 && (tl[1] - bmax.z as f64).abs() < 0.02,
            "{tl:?}"
        );
        assert!(
            (br[0] - bmax.x as f64).abs() < 0.02 && (br[1] - bmin.z as f64).abs() < 0.02,
            "{br:?}"
        );

        // Listing, image, mask (by id and by view) and the sidecar files.
        let (_, body) = http(addr, "GET", "/api/refs", None);
        let refs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(refs["refs"].as_array().unwrap().len(), 1, "{refs}");
        assert_eq!(refs["refs"][0]["id"], front_id);
        for path in [
            format!("/api/ref/image?id={front_id}"),
            format!("/api/ref/mask?id={front_id}"),
            "/api/ref/image?view=front".to_string(),
            "/api/ref/mask?view=front".to_string(),
        ] {
            let (status, data) = http(addr, "GET", &path, None);
            assert_eq!(status, 200, "{path}");
            assert_eq!(&data[..4], b"\x89PNG", "{path}");
        }
        let sidecar = out.join("models").join("photo test.refs.json");
        let sc: Value = serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(sc["refs"].as_array().unwrap().len(), 1, "{sc}");
        assert_eq!(sc["refs"][0]["view"], "front", "{sc}");
        assert!(out.join("models").join("photo test.ref.png").is_file());
        assert!(out.join("models").join("photo test.refmask.png").is_file());

        // 2. A second front photo (fit=frame) replaces the first one: the whole
        // frame maps onto the model bounds, so the origin is the bbox corner.
        let png = test_png(20, 20, Some((6, 6, 12, 12)));
        let (_, body) = http_bytes(addr, "POST", "/api/refs/add?view=front&fit=frame", &png);
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["replaced"], true, "{res}");
        assert_eq!(res["fit"], "frame", "{res}");
        assert_eq!(res["mask_auto"], true, "{res}");
        let front2 = res["ref_id"].as_u64().unwrap();
        assert_ne!(front2, front_id);
        let rect = &res["ref"]["world_rect_mm"];
        assert!(
            near3(&rect["origin"], [bmin.x as f64, cy as f64, bmax.z as f64]),
            "{rect}"
        );
        assert!(near3(&rect["u_mm"], [ex as f64, 0.0, 0.0]), "{rect}");
        assert!(near3(&rect["v_mm"], [0.0, 0.0, -ez as f64]), "{rect}");
        let (_, body) = http(addr, "GET", "/api/refs", None);
        let refs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(refs["refs"].as_array().unwrap().len(), 1, "{refs}");
        assert_eq!(refs["refs"][0]["id"], front2);
        assert_eq!(refs["refs"][0]["width"], 20);
        let (status, old) = http(addr, "GET", &format!("/api/ref/image?id={front_id}"), None);
        assert!(
            status != 200 || !old.starts_with(b"\x89PNG"),
            "replaced reference must be gone"
        );

        // 3. Right view: image right = +Y, image down = -Z, top-left = (cx, bmin.y, bmax.z).
        let png = test_png(20, 20, Some((2, 2, 17, 17)));
        let (_, body) = http_bytes(addr, "POST", "/api/refs/add?view=right&fit=frame", &png);
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["replaced"], false, "{res}");
        let right_id = res["ref_id"].as_u64().unwrap();
        let rect = &res["ref"]["world_rect_mm"];
        assert!(
            near3(&rect["origin"], [cx as f64, bmin.y as f64, bmax.z as f64]),
            "{rect}"
        );
        assert!(near3(&rect["u_mm"], [0.0, ey as f64, 0.0]), "{rect}");
        assert!(near3(&rect["v_mm"], [0.0, 0.0, -ez as f64]), "{rect}");
        let (_, body) = http(addr, "GET", "/api/refs", None);
        let refs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(refs["refs"].as_array().unwrap().len(), 2, "{refs}");

        // 4. Bad requests are rejected without touching the stored references.
        for (query, png, needle) in [
            (
                "view=diagonal&fit=silhouette",
                test_png(8, 8, Some((2, 2, 5, 5))),
                "view",
            ),
            (
                "view=left&fit=stretch",
                test_png(8, 8, Some((2, 2, 5, 5))),
                "fit",
            ),
            (
                "view=left&fit=silhouette",
                b"not an image at all".to_vec(),
                "",
            ),
            ("view=left&fit=silhouette", Vec::new(), ""),
        ] {
            let (_, body) = http_bytes(addr, "POST", &format!("/api/refs/add?{query}"), &png);
            let res: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(res["ok"], false, "{query}: {res}");
            if !needle.is_empty() {
                assert!(
                    res["error"].as_str().unwrap().contains(needle),
                    "{query}: {res}"
                );
            }
        }
        let (_, body) = http(addr, "GET", "/api/refs", None);
        let refs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(refs["refs"].as_array().unwrap().len(), 2, "{refs}");

        // 5. Delete by id; the sidecar is rewritten immediately.
        let body = json!({"id": front2}).to_string();
        let (_, body) = http(addr, "POST", "/api/refs/delete", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["removed"], front2, "{res}");
        assert_eq!(res["refs"].as_array().unwrap().len(), 1, "{res}");
        assert_eq!(res["refs"][0]["id"], right_id);
        let body = json!({"id": front2}).to_string();
        let (_, body) = http(addr, "POST", "/api/refs/delete", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false, "{res}");
        assert!(
            res["error"].as_str().unwrap().contains("не найден"),
            "{res}"
        );
        let (_, body) = http(addr, "POST", "/api/refs/delete", Some("{}"));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false, "{res}");
        let body = json!({"id": right_id}).to_string();
        let (_, body) = http(addr, "POST", "/api/refs/delete", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        let (_, body) = http(addr, "GET", "/api/refs", None);
        let refs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(refs["refs"].as_array().unwrap().len(), 0, "{refs}");
        let sc: Value = serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(sc["refs"].as_array().unwrap().len(), 0, "{sc}");
        assert!(!out.join("models").join("photo test.ref.png").exists());

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn ui_history_undo_redo_restore_and_agent_step() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_history_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        sculpt_ops::ui::reset(&out);
        let shared = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        let handle = sculpt_mcp::ui::start(shared.clone(), 0).unwrap();
        let addr = handle.addr;
        {
            let mut s = shared.lock().unwrap();
            let r = dispatch(
                &mut s,
                "add_primitive",
                json!({"kind": "sphere", "center": [0, 0, 0], "radius_mm": 10.0, "region": "ball"}),
            );
            assert!(r.ok);
        }
        let hist = || -> Value {
            let (_, body) = http(addr, "GET", "/api/history", None);
            serde_json::from_slice(&body).unwrap()
        };
        let meta = || -> Value {
            let (_, body) = http(addr, "GET", "/api/meta", None);
            serde_json::from_slice(&body).unwrap()
        };
        let ball_color = || -> (String, bool) {
            let m = meta();
            let ball = m["regions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["name"] == "ball")
                .unwrap()
                .clone();
            (
                ball["style"]["color"].as_str().unwrap_or("").to_string(),
                ball["style"]["explicit"].as_bool().unwrap_or(false),
            )
        };
        let style = |color: &str| -> Value {
            let body = json!({"region": "ball", "color": color}).to_string();
            let (_, body) = http(addr, "POST", "/api/style", Some(&body));
            serde_json::from_slice(&body).unwrap()
        };
        let post = |path: &str, body: Value| -> Value {
            let (_, body) = http(addr, "POST", path, Some(&body.to_string()));
            serde_json::from_slice(&body).unwrap()
        };
        let revs = |h: &Value| -> Vec<u64> {
            h["entries"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["rev"].as_u64().unwrap())
                .collect()
        };

        // Step 0 = the revision made before the timeline existed; the two
        // style edits become steps 1 and 2.
        let h = hist();
        assert_eq!(revs(&h), vec![1], "{h}");
        assert_eq!(h["can_undo"], false);
        assert_eq!(h["can_redo"], false);
        assert_eq!(h["cursor"], 0);
        assert_eq!(style("#aa0000")["ok"], true);
        assert_eq!(style("#00aa00")["ok"], true);
        let h = hist();
        let entries = h["entries"].as_array().unwrap();
        assert_eq!(revs(&h), vec![1, 2, 3], "{h}");
        assert_eq!(h["cursor"], 2);
        assert_eq!(h["rev"], 3);
        assert_eq!(entries[0]["tool"], "add_primitive");
        assert_eq!(entries[1]["tool"], "region_style");
        assert!(
            entries[1]["summary"].as_str().unwrap().contains("#aa0000"),
            "{h}"
        );
        assert!(entries[1]["delta"]["iou_prev"].is_number(), "{h}");
        assert!(entries[1]["delta"]["volume_delta_mm3"].is_number(), "{h}");
        assert!(entries[1]["created_ms"].as_u64().unwrap() > 0);
        assert_eq!(entries[2]["current"], true);
        assert_eq!(entries[1]["current"], false);
        assert_eq!(
            h["total_revisions"].as_u64().unwrap() as usize,
            shared.lock().unwrap().doc.len()
        );
        assert_eq!(ball_color(), ("#00aa00".to_string(), true));

        // Undo one step: a rollback revision is appended, the timeline stays.
        let res = post("/api/history/undo", json!({}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["unchanged"], false, "{res}");
        assert_eq!(res["index"], 1, "{res}");
        assert_eq!(res["state_rev"], 2, "{res}");
        assert_eq!(res["rev"], 4, "{res}");
        assert_eq!(meta()["rev"], 4);
        assert_eq!(ball_color(), ("#aa0000".to_string(), true));
        let h = hist();
        assert_eq!(revs(&h), vec![1, 2, 3], "{h}");
        assert_eq!(h["cursor"], 1);
        assert_eq!(h["can_undo"], true);
        assert_eq!(h["can_redo"], true);
        assert_eq!(h["entries"][2]["current"], false, "{h}");

        // Redo forward again.
        let res = post("/api/history/redo", json!({}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["index"], 2, "{res}");
        assert_eq!(res["state_rev"], 3, "{res}");
        assert_eq!(res["rev"], 5, "{res}");
        assert_eq!(ball_color(), ("#00aa00".to_string(), true));
        assert_eq!(hist()["can_redo"], false);

        // Jump to any step: step 0 restores the default style.
        let res = post("/api/history/restore", json!({"index": 0}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["index"], 0, "{res}");
        assert_eq!(res["state_rev"], 1, "{res}");
        assert_eq!(res["rev"], 6, "{res}");
        let (c0, ex0) = ball_color();
        assert!(
            !ex0 && c0 != "#aa0000" && c0 != "#00aa00",
            "default style expected: {c0}"
        );
        // The rollback itself can be undone: back to step 2 (the latest look).
        let res = post("/api/history/restore", json!({"index": 2}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["state_rev"], 3, "{res}");
        assert_eq!(res["rev"], 7, "{res}");
        assert_eq!(ball_color(), ("#00aa00".to_string(), true));
        // Restoring the current step is a no-op.
        let res = post("/api/history/restore", json!({"index": 2}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["unchanged"], true, "{res}");
        assert_eq!(res["rev"], 7, "{res}");
        // Out-of-range / empty requests are rejected.
        let res = post("/api/history/restore", json!({"index": 99}));
        assert_eq!(res["ok"], false, "{res}");
        assert!(
            res["error"].as_str().unwrap().contains("вне истории"),
            "{res}"
        );
        let res = post("/api/history/restore", json!({}));
        assert_eq!(res["ok"], false, "{res}");
        let res = post("/api/history/restore", json!({"rev": 999}));
        assert_eq!(res["ok"], false, "{res}");

        // Boundaries: nothing to undo at step 0, nothing to redo at the end.
        assert_eq!(post("/api/history/restore", json!({"index": 0}))["rev"], 8);
        let res = post("/api/history/undo", json!({}));
        assert_eq!(res["ok"], false, "{res}");
        assert!(
            res["error"].as_str().unwrap().contains("отменять нечего"),
            "{res}"
        );
        let res = post("/api/history/redo", json!({}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(
            (
                res["rev"].as_u64().unwrap(),
                res["state_rev"].as_u64().unwrap()
            ),
            (9, 2)
        );
        assert_eq!(ball_color(), ("#aa0000".to_string(), true));
        let res = post("/api/history/redo", json!({}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(
            (
                res["rev"].as_u64().unwrap(),
                res["state_rev"].as_u64().unwrap()
            ),
            (10, 3)
        );
        let res = post("/api/history/redo", json!({}));
        assert_eq!(res["ok"], false, "{res}");
        assert!(
            res["error"].as_str().unwrap().contains("возвращать нечего"),
            "{res}"
        );

        // A new edit after undo truncates the redo tail.
        let res = post("/api/history/undo", json!({}));
        assert_eq!(res["rev"], 11, "{res}");
        assert_eq!(style("#0000cc")["ok"], true);
        let h = hist();
        assert_eq!(revs(&h), vec![1, 2, 12], "{h}");
        assert_eq!(h["cursor"], 2);
        assert_eq!(h["can_redo"], false);
        assert_eq!(ball_color(), ("#0000cc".to_string(), true));

        // Restore by revision id (not index); the timeline survives.
        let res = post("/api/history/restore", json!({"rev": 1}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["index"], 0, "{res}");
        assert_eq!(res["state_rev"], 1, "{res}");
        assert_eq!(res["rev"], 13, "{res}");
        let h = hist();
        assert_eq!(revs(&h), vec![1, 2, 12], "{h}");
        assert_eq!(h["cursor"], 0);
        assert_eq!(h["can_redo"], true);
        assert!(
            !ball_color().1,
            "default style expected after restoring step 0"
        );
        assert_eq!(post("/api/history/redo", json!({}))["state_rev"], 2);
        let res = post("/api/history/redo", json!({}));
        assert_eq!(res["state_rev"], 12, "{res}");
        assert_eq!(res["rev"], 15, "{res}");
        assert_eq!(ball_color(), ("#0000cc".to_string(), true));

        // An external agent publish is adopted as a timeline step of its own.
        let mut sess_b = Session::new(0.5, 4.0, &out);
        let r = dispatch(
            &mut sess_b,
            "add_primitive",
            json!({"kind": "cone", "base": [0, 0, 0], "apex": [0, 0, 20], "radius_mm": 5.0, "region": "ray"}),
        );
        assert!(r.ok);
        let publish_dir = out.join("ui_published");
        std::thread::sleep(std::time::Duration::from_millis(15));
        sculpt_mcp::publish_snapshot(&sess_b, &publish_dir, 1).unwrap();
        assert!(handle.sync_published());
        assert!(
            !handle.sync_published(),
            "adopted snapshot must not be adopted twice"
        );
        let h = hist();
        let entries = h["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 4, "{h}");
        assert_eq!(h["cursor"], 3);
        assert_eq!(entries[3]["tool"], "add_primitive");
        assert!(
            entries[3]["summary"]
                .as_str()
                .unwrap()
                .starts_with("внешний агент: "),
            "{h}"
        );
        let agent_rev = entries[3]["rev"].as_u64().unwrap();
        let m = meta();
        assert_eq!(m["rev"], agent_rev, "{m}");
        assert_eq!(m["source"], "local", "{m}");
        assert!(
            m["regions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["name"] == "ray"),
            "{m}"
        );

        // The agent's edit can be undone from the timeline (back to step 2)...
        let res = post("/api/history/restore", json!({"index": 2}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["state_rev"], 12, "{res}");
        let m = meta();
        assert!(
            !m["regions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["name"] == "ray"),
            "{m}"
        );
        assert_eq!(ball_color(), ("#0000cc".to_string(), true));
        // ...and redone (step 3 = the adopted agent revision).
        let res = post("/api/history/restore", json!({"index": 3}));
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["state_rev"], agent_rev, "{res}");
        let m = meta();
        assert_eq!(m["source"], "local", "{m}");
        assert!(
            m["regions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["name"] == "ray"),
            "{m}"
        );

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    /// Minimal OpenAI-compatible server: answers connection `i` with
    /// `replies[i]`, sends (headers, body) of every request to the returned
    /// channel.
    fn fake_llm(replies: Vec<Value>) -> (u16, std::sync::mpsc::Receiver<(String, String)>) {
        use std::io::BufRead;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for reply in replies {
                let Ok((stream, _)) = listener.accept() else {
                    break;
                };
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                let mut len = 0usize;
                loop {
                    let mut l = String::new();
                    if reader.read_line(&mut l).unwrap_or(0) == 0 || l.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = l.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        len = v.trim().parse().unwrap_or(0);
                    }
                    head.push_str(&l);
                }
                let mut body = vec![0u8; len];
                let _ = reader.read_exact(&mut body);
                let _ = tx.send((head, String::from_utf8_lossy(&body).to_string()));
                let payload = reply.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                let mut w = stream;
                let _ = w.write_all(resp.as_bytes());
                let _ = w.flush();
            }
        });
        (port, rx)
    }

    #[test]
    fn ui_agents_picker_and_builtin_agent_loop() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_agents_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        sculpt_ops::ui::reset(&out);

        let tool_call = json!({"choices": [{"message": {
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "add_primitive",
                    "arguments": "{\"kind\":\"sphere\",\"center\":[0,0,0],\"radius_mm\":10,\"region\":\"ball\"}"
                }
            }]
        }}]});
        let final_text = json!({"choices": [{"message": {
            "role": "assistant",
            "content": "Готово: добавил шар ball."
        }}]});
        let (llm_port, rx) = fake_llm(vec![tool_call, final_text]);

        std::fs::write(
            out.join("agents.json"),
            json!({"agents": [
                {
                    "name": "Local LLM",
                    "base_url": format!("http://127.0.0.1:{llm_port}/v1"),
                    "model": "test-model",
                    "api_key": "secret-key-123",
                    "timeout_s": 30,
                    "system_prompt": "Будь краток."
                },
                {"name": "Broken", "base_url": "http://127.0.0.1:9/v1"},
                {
                    "id": "custom:explicit",
                    "model": "m2",
                    "base_url": "https://example.invalid/v1",
                    "api_key_env": "AI_SCULPT_TEST_MISSING_ENV"
                }
            ]})
            .to_string(),
        )
        .unwrap();

        let shared = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        let handle = sculpt_mcp::ui::start(shared.clone(), 0).unwrap();
        let addr = handle.addr;
        let get_agents = || -> Value {
            let (_, body) = http(addr, "GET", "/api/agents", None);
            let text = String::from_utf8_lossy(&body).to_string();
            assert!(!text.contains("secret-key-123"), "api key leaked: {text}");
            assert!(!text.contains("api_key"), "api_key field leaked: {text}");
            serde_json::from_str(&text).unwrap()
        };
        let find_agent = |a: &Value, id: &str| -> Option<Value> {
            a["agents"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["id"] == id)
                .cloned()
        };

        // Outside the desktop studio only the external agent is available.
        let a = get_agents();
        assert_eq!(a["ok"], true, "{a}");
        assert_eq!(a["builtin_available"], false, "{a}");
        assert_eq!(a["current"], "external", "{a}");
        let local = find_agent(&a, "custom:local-llm").expect("custom agent listed");
        assert_eq!(local["label"], "Local LLM", "{local}");
        assert_eq!(local["model"], "test-model", "{local}");
        assert_eq!(local["provider"], "Local LLM", "{local}");
        assert_eq!(local["source"], "custom", "{local}");
        let explicit = find_agent(&a, "custom:explicit").expect("explicit id kept");
        assert_eq!(explicit["model"], "m2", "{explicit}");
        assert!(
            !a["agents"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x["label"] == "Broken"),
            "agent without a model must be skipped: {a}"
        );
        let res = json!({"id": "custom:local-llm"});
        let (_, body) = http(addr, "POST", "/api/agent", Some(&res.to_string()));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false, "{res}");
        assert!(
            res["error"].as_str().unwrap().contains("ai-sculpt-gui"),
            "{res}"
        );
        assert!(!out.join("ui_agent.json").exists());
        let res = json!({"id": "external"});
        let (_, body) = http(addr, "POST", "/api/agent", Some(&res.to_string()));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["current"], "external", "{res}");
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("ui_agent.json")).unwrap())
                .unwrap();
        assert_eq!(saved["id"], "external");

        // In the studio process built-in agents can be chosen and persisted.
        sculpt_mcp::agent::init_runner(&handle);
        let a = get_agents();
        assert_eq!(a["builtin_available"], true, "{a}");
        let res = json!({"id": "custom:local-llm"});
        let (_, body) = http(addr, "POST", "/api/agent", Some(&res.to_string()));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["current"], "custom:local-llm", "{res}");
        assert_eq!(res["selected_label"], "Local LLM", "{res}");
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("ui_agent.json")).unwrap())
                .unwrap();
        assert_eq!(saved["id"], "custom:local-llm");
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["agent"]["id"], "custom:local-llm", "{meta}");
        assert_eq!(meta["agent"]["label"], "Local LLM", "{meta}");
        assert_eq!(meta["agent"]["builtin_available"], true, "{meta}");
        assert_eq!(meta["agent"]["busy"], false, "{meta}");
        let res = json!({"id": "custom:nope"});
        let (_, body) = http(addr, "POST", "/api/agent", Some(&res.to_string()));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], false, "{res}");
        assert!(
            res["error"].as_str().unwrap().contains("не найден"),
            "{res}"
        );

        // A chat message is answered by the built-in agent: it calls a tool
        // and then replies with the final text, labelled with the agent.
        assert!(!sculpt_mcp::agent::run_pending_once(&handle));
        let body = json!({"text": "добавь шар в центр"}).to_string();
        let (_, body) = http(addr, "POST", "/api/messages", Some(&body));
        let sent: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(sent["ok"], true, "{sent}");
        let t0 = std::time::Instant::now();
        assert!(sculpt_mcp::agent::run_pending_once(&handle));
        assert!(!sculpt_mcp::agent::run_pending_once(&handle));
        let msgs = sculpt_ops::ui::messages_after(&out, 0);
        assert_eq!(msgs.len(), 2, "{msgs:?}");
        assert_eq!(msgs[0].role, "user");
        assert!(msgs[0].answered);
        assert_eq!(msgs[1].role, "assistant");
        assert!(msgs[1].text.contains("Готово"), "{}", msgs[1].text);
        assert_eq!(msgs[1].agent.as_deref(), Some("Local LLM"));
        assert!(sculpt_ops::ui::pending(&out).is_empty());
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["chat"]["pending"], 0, "{meta}");
        assert_eq!(meta["agent"]["busy"], false, "{meta}");
        // The tool call changed the document through the normal dispatch
        // path: rev 1, region "ball", and an undo step in the timeline.
        assert_eq!(handle.local_rev(), 1);
        assert!(
            shared
                .lock()
                .unwrap()
                .doc
                .grid()
                .region_by_name("ball")
                .is_some()
        );
        let (_, body) = http(addr, "GET", "/api/history", None);
        let h: Value = serde_json::from_slice(&body).unwrap();
        let entries = h["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 2, "{h}");
        assert_eq!(entries[1]["rev"], 1, "{h}");
        assert_eq!(entries[1]["tool"], "add_primitive", "{h}");
        assert_eq!(h["cursor"], 1, "{h}");
        assert!(h["can_undo"] == true, "{h}");

        // What the model saw: the tool call round-trip and the auth header.
        let (head1, body1) = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(
            head1
                .to_ascii_lowercase()
                .contains("authorization: bearer secret-key-123"),
            "auth header missing: {head1}"
        );
        let req1: Value = serde_json::from_str(&body1).unwrap();
        assert_eq!(req1["model"], "test-model", "{req1}");
        let ms = req1["messages"].as_array().unwrap();
        let sys = ms[0]["content"].as_str().unwrap();
        assert!(
            sys.contains("ai-sculpt") && sys.contains("Будь краток."),
            "{sys}"
        );
        assert_eq!(ms.last().unwrap()["role"], "user", "{req1}");
        assert!(
            ms.last().unwrap()["content"]
                .as_str()
                .unwrap()
                .contains("добавь шар")
        );
        let tools = req1["tools"].as_array().unwrap();
        assert!(tools.len() >= 30, "tools: {}", tools.len());
        let ts = serde_json::to_string(tools).unwrap();
        assert!(
            !ts.contains("$ref") && !ts.contains("\"definitions\""),
            "raw schema sent: {ts:.200}"
        );
        assert!(!ts.contains("\"ui_messages\"") && !ts.contains("\"ui_reply\""));
        let (_, body2) = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let req2: Value = serde_json::from_str(&body2).unwrap();
        let ms2 = req2["messages"].as_array().unwrap();
        let tool_msg = ms2
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("tool result sent back");
        assert_eq!(tool_msg["tool_call_id"], "call_1", "{req2}");
        let tc = tool_msg["content"].as_str().unwrap();
        assert!(tc.contains("\"ok\":true") && tc.contains("сфера"), "{tc}");
        assert!(
            ms2.iter()
                .any(|m| m["role"] == "assistant" && m["tool_calls"][0]["id"] == "call_1"),
            "{req2}"
        );

        // Back to the external agent: pending messages are left for OpenCode.
        let res = json!({"id": "external"});
        let (_, body) = http(addr, "POST", "/api/agent", Some(&res.to_string()));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        let body = json!({"text": "ещё одна правка"}).to_string();
        let (_, body) = http(addr, "POST", "/api/messages", Some(&body));
        let sent: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(sent["ok"], true, "{sent}");
        assert!(!sculpt_mcp::agent::run_pending_once(&handle));
        assert_eq!(sculpt_ops::ui::pending(&out).len(), 1);
        assert!(t0.elapsed() < std::time::Duration::from_secs(30));

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }

    /// Minimal HTTP server for availability probes: `/ok` answers 200 on both
    /// `/models` and `/chat/completions`, `/err` answers 200 on `/models` but
    /// 402 on the chat ping, `/nomodels` has no `/models` (404, falls back to
    /// the chat ping). Returns the port, request count and `path auth=…` log.
    fn fake_probe_server() -> (
        u16,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        use std::io::BufRead;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let hits = std::sync::Arc::new(AtomicUsize::new(0));
        let seen: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(Mutex::new(Vec::new()));
        let (h2, s2) = (hits.clone(), seen.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                if reader.read_line(&mut first).unwrap_or(0) == 0 {
                    continue;
                }
                let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut len = 0usize;
                let mut head = first.clone();
                loop {
                    let mut l = String::new();
                    if reader.read_line(&mut l).unwrap_or(0) == 0 || l.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = l.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        len = v.trim().parse().unwrap_or(0);
                    }
                    head.push_str(&l);
                }
                let mut body = vec![0u8; len];
                let _ = reader.read_exact(&mut body);
                h2.fetch_add(1, Ordering::SeqCst);
                s2.lock().unwrap().push(format!(
                    "{path} auth={}",
                    head.to_ascii_lowercase()
                        .contains("authorization: bearer secret-key-123")
                ));
                let (code, payload) = match path.as_str() {
                    "/ok/v1/models" => (200, json!({"data": [{"id": "good-model"}]}).to_string()),
                    "/ok/v1/chat/completions" => (
                        200,
                        json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": "p"}}]})
                            .to_string(),
                    ),
                    "/err/v1/models" => (200, json!({"data": [{"id": "bad-model"}]}).to_string()),
                    "/err/v1/chat/completions" => (
                        402,
                        json!({"error": {"message": "quota exhausted"}}).to_string(),
                    ),
                    "/nomodels/v1/models" => (
                        404,
                        json!({"error": {"message": "not found"}}).to_string(),
                    ),
                    "/nomodels/v1/chat/completions" => {
                        (200, json!({"choices": [{"message": {"content": "p"}}]}).to_string())
                    }
                    _ => (404, json!({"error": {"message": "unknown path"}}).to_string()),
                };
                let resp = format!(
                    "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                let mut w = stream;
                let _ = w.write_all(resp.as_bytes());
                let _ = w.flush();
            }
        });
        (port, hits, seen)
    }

    #[test]
    fn ui_agent_probe_and_worker_heartbeat() {
        let out = std::env::temp_dir().join(format!("ai_sculpt_ui_probe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        sculpt_ops::ui::reset(&out);
        let (port, hits, seen) = fake_probe_server();
        std::fs::write(
            out.join("agents.json"),
            json!({"agents": [
                {"id": "ok", "name": "OK LLM", "base_url": format!("http://127.0.0.1:{port}/ok/v1"), "model": "good-model", "api_key": "secret-key-123", "timeout_s": 15},
                {"id": "err", "name": "Err LLM", "base_url": format!("http://127.0.0.1:{port}/err/v1"), "model": "bad-model", "api_key": "secret-key-123", "timeout_s": 15},
                {"id": "nomodels", "name": "NoModels LLM", "base_url": format!("http://127.0.0.1:{port}/nomodels/v1"), "model": "fallback-model", "api_key": "secret-key-123", "timeout_s": 15},
                {"id": "down", "name": "Down LLM", "base_url": "http://127.0.0.1:9/v1", "model": "x", "timeout_s": 15}
            ]})
            .to_string(),
        )
        .unwrap();
        let shared = Arc::new(Mutex::new(Session::new(0.5, 4.0, &out)));
        let handle = sculpt_mcp::ui::start(shared.clone(), 0).unwrap();
        let addr = handle.addr;
        let agents = || -> Value {
            let (status, body) = http(addr, "GET", "/api/agents", None);
            assert_eq!(status, 200);
            let text = String::from_utf8_lossy(&body).to_string();
            assert!(!text.contains("secret-key-123"), "api key leaked: {text}");
            assert!(!text.contains("api_key"), "api_key field leaked: {text}");
            serde_json::from_str(&text).unwrap()
        };
        let health_status = |a: &Value, id: &str| -> String {
            a["health"][id]["status"]
                .as_str()
                .unwrap_or("missing")
                .to_string()
        };

        // No MCP worker is running: the external agent is unavailable.
        let a = agents();
        assert_eq!(health_status(&a, "external"), "unavailable", "{a}");
        assert_eq!(a["current"], "external", "{a}");
        assert_eq!(a["current_health"]["status"], "unavailable", "{a}");
        assert!(a["health"]["ok"].is_null(), "{a}");

        // Unknown ids are ignored; the batch is accepted and probes start.
        let body =
            json!({"ids": ["nope", "ok", "err", "nomodels", "down"], "force": true}).to_string();
        let (status, body) = http(addr, "POST", "/api/agents/probe", Some(&body));
        assert_eq!(status, 200);
        let mut a: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(a["ok"], true, "{a}");
        assert!(a["health"]["nope"].is_null(), "{a}");

        // Wait for the background probes to finish.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(40);
        loop {
            let done = ["ok", "err", "nomodels", "down"]
                .iter()
                .all(|id| matches!(health_status(&a, id).as_str(), "available" | "unavailable"));
            if done || std::time::Instant::now() > deadline {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(120));
            a = agents();
        }
        assert_eq!(health_status(&a, "ok"), "available", "{a}");
        assert_eq!(health_status(&a, "nomodels"), "available", "{a}");
        assert_eq!(health_status(&a, "err"), "unavailable", "{a}");
        let err_detail = a["health"]["err"]["detail"].as_str().unwrap();
        assert!(
            err_detail.contains("402") && err_detail.contains("quota exhausted"),
            "{err_detail}"
        );
        assert_eq!(health_status(&a, "down"), "unavailable", "{a}");
        // Every probe carried the bearer token; /nomodels fell back to chat.
        let log = seen.lock().unwrap().clone();
        assert!(log.iter().all(|s| s.ends_with("auth=true")), "{log:?}");
        for want in [
            "/ok/v1/models",
            "/ok/v1/chat/completions",
            "/nomodels/v1/models",
            "/nomodels/v1/chat/completions",
            "/err/v1/chat/completions",
        ] {
            assert!(
                log.iter().any(|s| s == &format!("{want} auth=true")),
                "missing {want}: {log:?}"
            );
        }

        // Fresh results are reused without touching the network again...
        let before = hits.load(std::sync::atomic::Ordering::SeqCst);
        let body = json!({"ids": ["ok"]}).to_string();
        let (_, body) = http(addr, "POST", "/api/agents/probe", Some(&body));
        let cached: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health_status(&cached, "ok"), "available", "{cached}");
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(
            hits.load(std::sync::atomic::Ordering::SeqCst),
            before,
            "cached probe must not hit the network"
        );
        // ...while force re-probes.
        let old_ms = cached["health"]["nomodels"]["checked_ms"].as_u64().unwrap();
        let body = json!({"ids": ["nomodels"], "force": true}).to_string();
        let (_, _) = http(addr, "POST", "/api/agents/probe", Some(&body));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let cur = agents();
            let ms = cur["health"]["nomodels"]["checked_ms"]
                .as_u64()
                .unwrap_or(0);
            if ms != old_ms && health_status(&cur, "nomodels") != "checking" {
                assert_eq!(health_status(&cur, "nomodels"), "available", "{cur}");
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "forced re-probe timed out: {cur}"
            );
            std::thread::sleep(std::time::Duration::from_millis(100));
        }

        // Worker heartbeat: an external MCP worker makes the external agent available.
        let hb = sculpt_mcp::agent::touch_worker_heartbeat(&out).unwrap();
        assert!(hb.exists());
        let a = agents();
        assert_eq!(health_status(&a, "external"), "available", "{a}");
        let pid = std::process::id().to_string();
        assert!(
            a["health"]["external"]["detail"]
                .as_str()
                .unwrap()
                .contains(&pid),
            "{a}"
        );
        // A stale heartbeat file of a dead worker is ignored.
        std::fs::write(
            out.join("ui_workers").join("999999.json"),
            json!({"pid": 999999, "touched_ms": 1}).to_string(),
        )
        .unwrap();
        let a = agents();
        let workers = a["health"]["external"]["workers"].as_array().unwrap();
        assert_eq!(workers.len(), 1, "{a}");
        assert_eq!(workers[0], std::process::id());

        // Switching to a built-in agent: current_health follows the choice.
        sculpt_mcp::agent::init_runner(&handle);
        let body = json!({"id": "ok"}).to_string();
        let (_, body) = http(addr, "POST", "/api/agent", Some(&body));
        let sel: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(sel["ok"], true, "{sel}");
        assert_eq!(sel["current"], "ok", "{sel}");
        assert_eq!(sel["current_health"]["status"], "available", "{sel}");
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["agent"]["id"], "ok", "{meta}");

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }
}
