//! `ai-sculpt-gui` — desktop studio for ai-sculpt: a native window (WebView2
//! on Windows) with the 3D viewer, region colour editor, model library and
//! the agent chat. No browser is opened by default.
//!
//! The window shows the UI server hosted in this process (`ui::start`): the
//! server owns a local session (open/save models from the library, edit
//! colours) and also displays snapshots published by MCP workers (agent
//! edits) — whichever changed last; newer published snapshots are adopted into
//! the local document as revisions, so the studio's undo history covers agent
//! edits too. The local model is saved back automatically whenever its
//! revision changes. `agent::start_runner` answers chat messages when a
//! built-in agent profile is selected in the window.
//!
//! ```text
//! ai-sculpt-gui [--doc model.field] [--port 8765] [--out out]
//!               [--window native|edge|browser] [--no-save]
//! ```
//!
//! `--window edge` opens an Edge app window (`msedge --app`), `browser` opens
//! the default browser, `native` (default) creates the WebView2 window and
//! falls back to Edge / the default browser when WebView2 is unavailable.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sculpt_ops::{Document, Session};
use sculpt_sdf::field_io;

#[derive(Clone, Copy, PartialEq, Eq)]
enum WindowMode {
    Native,
    Edge,
    Browser,
}

fn print_help() {
    println!(
        "ai-sculpt-gui [--doc model.field] [--port 8765] [--out out] [--window native|edge|browser] [--no-save]\n\
         \n\
         Desktop studio: 3D viewer with colours, materials, lighting and screenshots,\n\
         region style editor, model library (open / save / new) and the agent chat.\n\
         Opens a native window (WebView2) by default; --window browser opens the\n\
         same UI in the default browser instead. A .field snapshot passed with --doc\n\
         is loaded and saved back automatically after edits."
    );
}

/// Default `<out>`: `out` in the working directory, or the repository's `out`
/// when the binary sits in `target/release` (double-click from Explorer).
fn default_out() -> PathBuf {
    let cwd = PathBuf::from("out");
    if cwd.is_dir() {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let up = dir.join("..").join("..").join("..").join("out");
        if up.is_dir() {
            return up.canonicalize().unwrap_or(up);
        }
    }
    cwd
}

fn main() {
    let mut doc: Option<PathBuf> = None;
    let mut port: u16 = 8765;
    let mut out: Option<PathBuf> = None;
    let mut save = true;
    let mut window = WindowMode::Native;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--doc" => doc = args.next().map(PathBuf::from),
            "--port" => port = args.next().and_then(|v| v.parse().ok()).unwrap_or(port),
            "--out" => out = args.next().map(PathBuf::from),
            "--no-save" => save = false,
            "--browser" => window = WindowMode::Browser,
            "--window" => {
                window = match args.next().as_deref() {
                    Some("native") => WindowMode::Native,
                    Some("edge") => WindowMode::Edge,
                    Some("browser") => WindowMode::Browser,
                    other => {
                        eprintln!("--window: неизвестный режим {other:?} (native|edge|browser)");
                        std::process::exit(2);
                    }
                }
            }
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
    let out = out.unwrap_or_else(default_out);
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("не удалось создать {}: {e}", out.display());
        std::process::exit(1);
    }
    let session = match &doc {
        Some(p) if p.exists() => match field_io::read_field(p) {
            Ok(grid) => Session::from_document(Document::from_grid(grid), &out),
            Err(e) => {
                eprintln!("не удалось прочитать {}: {e}", p.display());
                std::process::exit(1);
            }
        },
        Some(p) => {
            eprintln!("файл не найден: {}", p.display());
            std::process::exit(1);
        }
        None => Session::new(0.5, 4.0, &out),
    };
    let shared = Arc::new(Mutex::new(session));
    // Prefer the default port; if another UI server (e.g. the MCP pool) owns
    // it, take any free port instead — the desktop window is self-contained.
    let handle = match sculpt_mcp::ui::start(shared.clone(), port) {
        Ok(h) => h,
        Err(e) if port != 0 => {
            eprintln!("порт {port} занят ({e}), беру свободный");
            match sculpt_mcp::ui::start(shared.clone(), 0) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("не удалось запустить UI-сервер: {e}");
                    std::process::exit(1);
                }
            }
        }
        Err(e) => {
            eprintln!("не удалось запустить UI-сервер: {e}");
            std::process::exit(1);
        }
    };
    handle.claim_local();
    if let Some(p) = &doc
        && let Err(e) = handle.open_local_file(p)
    {
        eprintln!("не удалось открыть {}: {e}", p.display());
        std::process::exit(1);
    }
    // Studio runner: adopts newer published agent snapshots into the undo
    // history and answers chat messages when a built-in agent is selected in
    // the window (the choice is stored in <out>/ui_agent.json; default is the
    // external MCP agent through the inbox).
    sculpt_mcp::agent::start_runner(handle.clone());
    let url = handle.url();
    println!("ai-sculpt studio: {url}");
    println!("каталог: {}", out.display());
    if let Some(p) = &doc {
        println!("модель: {}", p.display());
    }

    // Autosave: whenever the local model's revision changes, write it back.
    if save {
        let h = handle.clone();
        std::thread::spawn(move || {
            let mut last: Option<(PathBuf, u32)> = None;
            loop {
                std::thread::sleep(Duration::from_millis(900));
                let Some(path) = h.local_model_path() else {
                    last = None;
                    continue;
                };
                let rev = h.local_rev();
                match &last {
                    Some((p, r)) if *p == path && *r == rev => continue,
                    Some((p, _)) if *p == path => match h.save_local_to(&path) {
                        Ok(n) => {
                            println!("сохранено: {} (ревизия {rev}, {n} байт)", path.display())
                        }
                        Err(e) => eprintln!("ошибка сохранения {}: {e}", path.display()),
                    },
                    _ => {} // opened/switched model: the file is already current
                }
                last = Some((path, rev));
            }
        });
    }

    let title = match &doc {
        Some(p) => format!(
            "ai-sculpt — {}",
            p.file_stem().unwrap_or_default().to_string_lossy()
        ),
        None => "ai-sculpt — 3D студия".to_string(),
    };

    match window {
        WindowMode::Native => match open_native_window(&url, &title) {
            Ok(()) => {}
            Err(e) => {
                eprintln!("нативное окно недоступно ({e}); открываю окно Edge");
                if open_edge_app(&url, &title).is_err() {
                    eprintln!("Edge не найден; открываю браузер по умолчанию");
                    let _ = open_browser(&url);
                }
                stay_alive();
            }
        },
        WindowMode::Edge => {
            if let Err(e) = open_edge_app(&url, &title) {
                eprintln!("Edge не найден ({e}); открываю браузер по умолчанию");
                let _ = open_browser(&url);
            }
            stay_alive();
        }
        WindowMode::Browser => {
            let _ = open_browser(&url);
            println!("UI открыт в браузере; Ctrl+C — выход");
            stay_alive();
        }
    }
}

/// Keeps the server process alive while an external window/browser is used.
fn stay_alive() -> ! {
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

/// Native WebView2 window (Windows). Returns `Ok(())` when the window closes.
#[cfg(target_os = "windows")]
fn open_native_window(url: &str, title: &str) -> Result<(), String> {
    use tao::dpi::LogicalSize;
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoop};
    use tao::window::WindowBuilder;
    use wry::WebViewBuilder;

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title(title)
        .with_inner_size(LogicalSize::new(1440.0, 900.0))
        .with_min_inner_size(LogicalSize::new(1024.0, 640.0))
        .build(&event_loop)
        .map_err(|e| e.to_string())?;
    let webview = WebViewBuilder::new()
        .with_url(url)
        .with_devtools(true)
        .build(&window)
        .map_err(|e| e.to_string())?;
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
        let _ = &webview;
    });
}

#[cfg(not(target_os = "windows"))]
fn open_native_window(_url: &str, _title: &str) -> Result<(), String> {
    Err("нативное окно поддерживается только в Windows".to_string())
}

/// Edge (or Chrome) in app mode: a standalone window without tabs or address bar.
fn open_edge_app(url: &str, title: &str) -> std::io::Result<()> {
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ]
    } else if cfg!(target_os = "macos") {
        &["/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
    } else {
        &["microsoft-edge"]
    };
    // Edge uses the page title for the window title; `title` is kept for the
    // `--window edge` help text and future per-window profiles.
    let _ = title;
    for exe in candidates {
        if cfg!(target_os = "windows") && !Path::new(exe).exists() {
            continue;
        }
        return std::process::Command::new(exe)
            .arg(format!("--app={url}"))
            .arg("--window-size=1440,900")
            .arg("--user-data-dir=ai-sculpt-window")
            .spawn()
            .map(|_| ());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "msedge.exe не найден",
    ))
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
