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
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let pos = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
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

        // A local style edit adopts the published model into the local session.
        let body = json!({"region": "ray", "color": "#ff0000"}).to_string();
        let (_, body) = http(addr, "POST", "/api/style", Some(&body));
        let res: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(res["ok"], true, "{res}");
        let (_, body) = http(addr, "GET", "/api/meta", None);
        let meta: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["source"], "local", "{meta}");
        assert_eq!(meta["rev"], 1, "{meta}");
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
        assert_eq!(meta["rev"], 1, "{meta}");

        sculpt_ops::ui::reset(&out);
        let _ = std::fs::remove_dir_all(&out);
    }
}
