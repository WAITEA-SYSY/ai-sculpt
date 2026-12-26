//! `ai-sculpt-gui` — friendly desktop launcher for the web UI: opens a field
//! snapshot (or an empty document) in the local 3D viewer + chat page, opens
//! the default browser and saves the snapshot back whenever the document
//! revision changes.
//!
//! For the agent-connected mode start the MCP server with `--ui-port`
//! (`sculpt mcp --out out --ui-port 8765`): the same page is then served by the
//! MCP process itself and the agent reads the chat through `ui_messages` /
//! `ui_reply`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sculpt_ops::{Document, Session};
use sculpt_sdf::field_io;

fn print_help() {
    println!(
        "ai-sculpt-gui [--doc model.field] [--port 8777] [--out out/ui] [--no-save] [--no-open]\n\
         \n\
         Opens the local web UI (3D viewer + chat bridge). A existing .field snapshot is\n\
         loaded and saved back automatically after agent edits."
    );
}

fn main() {
    let mut doc: Option<PathBuf> = None;
    let mut port: u16 = 8777;
    let mut out = PathBuf::from("out/ui");
    let mut save = true;
    let mut open = true;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--doc" => doc = args.next().map(PathBuf::from),
            "--port" => port = args.next().and_then(|v| v.parse().ok()).unwrap_or(port),
            "--out" => out = args.next().map(PathBuf::from).unwrap_or(out),
            "--no-save" => save = false,
            "--no-open" => open = false,
            "--help" | "-h" => {
                print_help();
                return;
            }
            other => {
                eprintln!("неизвестный аргумент: {other}");
                print_help();
                std::process::exit(2);
            }
        }
    }
    let session = match &doc {
        Some(p) if p.exists() => match field_io::read_field(p) {
            Ok(grid) => Session::from_document(Document::from_grid(grid), &out),
            Err(e) => {
                eprintln!("не удалось прочитать {}: {e}", p.display());
                std::process::exit(1);
            }
        },
        _ => Session::new(0.25, 4.0, &out),
    };
    let shared = Arc::new(Mutex::new(session));
    let handle = match sculpt_mcp::ui::start(shared.clone(), port) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("не удалось занять порт {port}: {e}");
            std::process::exit(1);
        }
    };
    println!("ai-sculpt UI: {}", handle.url());
    if let Some(p) = &doc {
        println!("модель: {}", p.display());
    }
    if open {
        let _ = open_browser(&handle.url());
    }
    let mut last_rev: Option<u32> = {
        let s = shared.lock().unwrap_or_else(|p| p.into_inner());
        Some(s.doc.current_id())
    };
    loop {
        std::thread::sleep(Duration::from_millis(1500));
        if !save {
            continue;
        }
        let Some(path) = &doc else { continue };
        let (rev, grid) = {
            let s = shared.lock().unwrap_or_else(|p| p.into_inner());
            (s.doc.current_id(), s.doc.grid().clone())
        };
        if last_rev == Some(rev) {
            continue;
        }
        last_rev = Some(rev);
        let tmp = path.with_extension("field.tmp");
        let res = field_io::write_field(&tmp, &grid).and_then(|_| std::fs::rename(&tmp, path));
        match res {
            Ok(_) => println!("сохранено: {} (ревизия {rev})", path.display()),
            Err(e) => eprintln!("ошибка сохранения {}: {e}", path.display()),
        }
    }
}

fn open_browser(url: &str) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn()
            .map(|_| ())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(url)
            .spawn()
            .map(|_| ())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(url)
            .spawn()
            .map(|_| ())
    }
}
