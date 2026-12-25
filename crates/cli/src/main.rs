//! `sculpt` CLI — M0: build a primitive SDF, print metrics, export STL/OBJ.

use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use glam::Vec3;
use sculpt_sdf::{Grid, Primitive, export};

#[derive(Parser, Debug)]
#[command(name = "sculpt", version, about = "ai-sculpt CLI (M0)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Debug, Clone)]
struct Common {
    /// Cell size in mm
    #[arg(long, default_value_t = 0.25)]
    h: f32,
    /// Band half-width in cells
    #[arg(long, default_value_t = 4.0)]
    band: f32,
    /// Center x,y,z in mm
    #[arg(long, value_delimiter = ',', default_value = "0,0,0")]
    center: Vec<f32>,
    /// Output mesh path (.stl or .obj)
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Sphere
    Sphere {
        #[command(flatten)]
        common: Common,
        /// Radius in mm
        #[arg(long)]
        radius: f32,
    },
    /// Ellipsoid with radii x,y,z
    Ellipsoid {
        #[command(flatten)]
        common: Common,
        /// Radii x,y,z in mm
        #[arg(long, value_delimiter = ',')]
        radii: Vec<f32>,
    },
    /// Axis-aligned box with half extents x,y,z
    Boxy {
        #[command(flatten)]
        common: Common,
        /// Half extents x,y,z in mm
        #[arg(long, value_delimiter = ',')]
        half: Vec<f32>,
    },
    /// Capsule between points a and b
    Capsule {
        #[command(flatten)]
        common: Common,
        /// Start point x,y,z in mm
        #[arg(long, value_delimiter = ',')]
        a: Vec<f32>,
        /// End point x,y,z in mm
        #[arg(long, value_delimiter = ',')]
        b: Vec<f32>,
        /// Radius in mm
        #[arg(long)]
        radius: f32,
    },
}

fn v3(v: &[f32], name: &str) -> Vec3 {
    if v.len() != 3 {
        eprintln!("--{name} expects three comma-separated numbers x,y,z");
        std::process::exit(2);
    }
    Vec3::new(v[0], v[1], v[2])
}

fn main() {
    let cli = Cli::parse();
    let (prim, common, label) = match cli.cmd {
        Cmd::Sphere { common, radius } => {
            let label = format!("sphere radius={radius} mm");
            (
                Primitive::sphere(v3(&common.center, "center"), radius),
                common,
                label,
            )
        }
        Cmd::Ellipsoid { common, radii } => {
            let r = v3(&radii, "radii");
            let label = format!("ellipsoid radii=({},{},{}) mm", r.x, r.y, r.z);
            (
                Primitive::ellipsoid(v3(&common.center, "center"), r),
                common,
                label,
            )
        }
        Cmd::Boxy { common, half } => {
            let he = v3(&half, "half");
            let label = format!("box half=({},{},{}) mm", he.x, he.y, he.z);
            (
                Primitive::boxy(v3(&common.center, "center"), he),
                common,
                label,
            )
        }
        Cmd::Capsule {
            common,
            a,
            b,
            radius,
        } => {
            let label = format!("capsule radius={radius} mm");
            (
                Primitive::capsule(v3(&a, "a"), v3(&b, "b"), radius),
                common,
                label,
            )
        }
    };

    let t0 = Instant::now();
    let mut grid = Grid::new(common.h, common.band);
    let rstats = grid.add_primitive(&prim);
    let t_field = t0.elapsed();
    let gstats = grid.stats();
    let mesh = grid.extract_mesh();
    let t_total = t0.elapsed();

    println!("shape: {label}");
    println!(
        "grid: h={} mm, band={} cells ({} mm)",
        common.h,
        common.band,
        grid.band_mm()
    );
    println!(
        "field: band_blocks={} ({} KiB), solid_blocks={} ({} KiB bitset), evaluated_cells={}, changed_blocks={}",
        gstats.band_blocks,
        gstats.band_bytes / 1024,
        gstats.solid_blocks,
        gstats.solid_bytes.div_ceil(1024),
        rstats.cells_evaluated,
        rstats.changed_blocks
    );
    println!(
        "mesh: vertices={}, triangles={}, watertight={}",
        mesh.positions.len(),
        mesh.triangles.len(),
        mesh.is_watertight()
    );
    println!("volume: {:.3} mm^3", mesh.volume());
    println!("area: {:.3} mm^2", mesh.surface_area());
    if let Some(b) = mesh.bounds() {
        println!(
            "bounds: min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3}) mm",
            b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z
        );
    }
    println!("time: field={:?}, field+mesh={:?}", t_field, t_total);

    if let Some(out) = &common.out {
        let ext = out
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "stl".to_string());
        let res = match ext.as_str() {
            "obj" => export::write_obj(out, &mesh),
            "stl" => export::write_stl_binary(out, &mesh),
            other => {
                eprintln!("unsupported output extension: {other} (use .stl or .obj)");
                std::process::exit(2);
            }
        };
        match res {
            Ok(()) => {
                let bytes = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
                println!("exported: {} ({} bytes)", out.display(), bytes);
            }
            Err(e) => {
                eprintln!("export failed: {e}");
                std::process::exit(1);
            }
        }
    }
}
