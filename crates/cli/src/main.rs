//! `sculpt` CLI — M3: MCP stdio server plus `state` / `measure` / `edit` /
//! `export` over binary field snapshots (`.field`). A missing snapshot means
//! an empty document; `edit` saves the result back to the same file.

use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use sculpt_ops::{Document, Response, Session, dispatch};
use sculpt_sdf::{Grid, export, field_io};
use serde_json::{Value, json};

#[derive(Parser, Debug)]
#[command(
    name = "sculpt",
    version,
    about = "ai-sculpt: deterministic 3D sculpting (SDF) with an MCP server"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Run the MCP stdio server (newline-delimited JSON-RPC on stdin/stdout).
    Mcp {
        /// Directory for generated artifacts (slice PNG/SVG).
        #[arg(long, default_value = "out")]
        out: PathBuf,
        /// Cell size in mm for a fresh document.
        #[arg(long, default_value_t = 0.25)]
        h: f32,
        /// Band half-width in cells for a fresh document.
        #[arg(long, default_value_t = 4.0)]
        band: f32,
    },
    /// Print the state JSON of a field snapshot (empty document if missing).
    State {
        #[arg(long)]
        doc: PathBuf,
    },
    /// Run a read-only registry tool: sculpt measure <doc> <tool> [json-args]
    Measure {
        doc: PathBuf,
        tool: String,
        #[arg(default_value = "{}")]
        args: String,
    },
    /// Run a mutating registry tool and save the new snapshot back to <doc>
    Edit {
        doc: PathBuf,
        tool: String,
        #[arg(default_value = "{}")]
        args: String,
    },
    /// Export the mesh (.stl / .obj by extension) or the field (.field)
    Export {
        doc: PathBuf,
        out: PathBuf,
        #[arg(long)]
        format: Option<String>,
    },
}

fn load_session(doc: &Path) -> Result<Session, String> {
    let grid = if doc.exists() {
        field_io::read_field(doc)
            .map_err(|e| format!("не удалось прочитать {}: {e}", doc.display()))?
    } else {
        Grid::new(0.25, 4.0)
    };
    let out_dir = doc
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
        .join("artifacts");
    Ok(Session::from_document(Document::from_grid(grid), out_dir))
}

fn parse_args(s: &str) -> Result<Value, String> {
    serde_json::from_str(s).map_err(|e| format!("аргументы должны быть JSON-объектом: {e}"))
}

fn print_response(resp: &Response) {
    let mut out = io::stdout().lock();
    let _ = serde_json::to_writer(&mut out, resp);
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

fn run() -> Result<i32, String> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Mcp { out, h, band } => {
            let mut session = Session::new(h, band, out);
            let stdin = io::stdin();
            let stdout = io::stdout();
            match sculpt_mcp::serve(&mut session, stdin.lock(), BufWriter::new(stdout.lock())) {
                Ok(()) => Ok(0),
                Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(0),
                Err(e) => Err(format!("ошибка stdio: {e}")),
            }
        }
        Cmd::State { doc } => {
            let mut session = load_session(&doc)?;
            let resp = dispatch(&mut session, "get_state", json!({}));
            print_response(&resp);
            Ok(0)
        }
        Cmd::Measure { doc, tool, args } => {
            let mut session = load_session(&doc)?;
            let resp = dispatch(&mut session, &tool, parse_args(&args)?);
            let ok = resp.ok;
            print_response(&resp);
            Ok(if ok { 0 } else { 1 })
        }
        Cmd::Edit { doc, tool, args } => {
            let mut session = load_session(&doc)?;
            let resp = dispatch(&mut session, &tool, parse_args(&args)?);
            let ok = resp.ok;
            if ok {
                if let Some(parent) = doc.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("каталог {}: {e}", parent.display()))?;
                }
                field_io::write_field(&doc, session.doc.grid())
                    .map_err(|e| format!("не удалось сохранить {}: {e}", doc.display()))?;
            }
            print_response(&resp);
            Ok(if ok { 0 } else { 1 })
        }
        Cmd::Export { doc, out, format } => {
            let session = load_session(&doc)?;
            let grid = session.doc.grid();
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("каталог {}: {e}", parent.display()))?;
            }
            let fmt = format.unwrap_or_else(|| {
                out.extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("stl")
                    .to_ascii_lowercase()
            });
            match fmt.as_str() {
                "field" | "sdf" => {
                    let bytes = field_io::write_field(&out, grid).map_err(|e| e.to_string())?;
                    let v = json!({
                        "ok": true,
                        "path": out.to_string_lossy().replace('\\', "/"),
                        "format": "field",
                        "bytes": bytes,
                    });
                    println!("{v}");
                    Ok(0)
                }
                "stl" | "obj" => {
                    let mesh = grid.extract_mesh();
                    if mesh.triangles.is_empty() {
                        return Err("модель пуста: нечего экспортировать".into());
                    }
                    if fmt == "stl" {
                        export::write_stl_binary(&out, &mesh)
                    } else {
                        export::write_obj(&out, &mesh)
                    }
                    .map_err(|e| e.to_string())?;
                    let v = json!({
                        "ok": true,
                        "path": out.to_string_lossy().replace('\\', "/"),
                        "format": fmt,
                        "triangles": mesh.triangles.len(),
                        "watertight": mesh.is_watertight(),
                        "volume_mm3": (mesh.volume() * 100.0).round() / 100.0,
                        "bytes": std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0),
                    });
                    println!("{v}");
                    Ok(0)
                }
                other => Err(format!(
                    "неизвестный формат экспорта «{other}» (stl, obj, field)"
                )),
            }
        }
    }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("sculpt: {e}");
            std::process::exit(2);
        }
    }
}
