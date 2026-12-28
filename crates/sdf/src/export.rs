//! Mesh export: binary STL, OBJ and binary glTF 2.0 (.glb).

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use glam::Vec3;

use crate::mesh::Mesh;

/// Writes a binary STL file.
pub fn write_stl_binary(path: impl AsRef<Path>, mesh: &Mesh) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    let mut header = [0u8; 80];
    let text = b"ai-sculpt binary STL";
    header[..text.len()].copy_from_slice(text);
    w.write_all(&header)?;
    w.write_all(&(mesh.triangles.len() as u32).to_le_bytes())?;
    for t in &mesh.triangles {
        let a = mesh.positions[t[0] as usize];
        let b = mesh.positions[t[1] as usize];
        let c = mesh.positions[t[2] as usize];
        let n = (b - a).cross(c - a).normalize_or_zero();
        for v in [n, a, b, c] {
            for f in v.to_array() {
                w.write_all(&f.to_le_bytes())?;
            }
        }
        w.write_all(&0u16.to_le_bytes())?;
    }
    w.flush()
}

/// Writes a Wavefront OBJ file (vertices in mm, triangles).
pub fn write_obj(path: impl AsRef<Path>, mesh: &Mesh) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "# ai-sculpt mesh, units: mm")?;
    for p in &mesh.positions {
        writeln!(w, "v {:.6} {:.6} {:.6}", p.x, p.y, p.z)?;
    }
    for t in &mesh.triangles {
        writeln!(w, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
    }
    w.flush()
}

/// Area-weighted smooth vertex normals of a mesh.
pub fn vertex_normals(mesh: &Mesh) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; mesh.positions.len()];
    for t in &mesh.triangles {
        let a = mesh.positions[t[0] as usize];
        let b = mesh.positions[t[1] as usize];
        let c = mesh.positions[t[2] as usize];
        let n = (b - a).cross(c - a); // length = 2 * triangle area
        for &i in t {
            acc[i as usize] += n;
        }
    }
    acc.into_iter()
        .map(|v| v.try_normalize().unwrap_or(Vec3::Z))
        .collect()
}

/// Writes a binary glTF 2.0 (.glb) file with one mesh: POSITION, NORMAL and
/// u32 indices. glTF units are metres, so coordinates are converted from
/// millimetres (mm -> m, x0.001).
pub fn write_glb(path: impl AsRef<Path>, mesh: &Mesh) -> io::Result<()> {
    let bytes = glb_bytes(mesh)?;
    std::fs::write(path, bytes)
}

/// Like [`write_glb`], with per-vertex sRGB albedo colours embedded as `COLOR_0`
/// (normalized VEC4 unsigned bytes, alpha = 255). `colors.len()` must equal
/// `mesh.positions.len()`.
pub fn write_glb_vertex_colors(
    path: impl AsRef<Path>,
    mesh: &Mesh,
    colors: &[[u8; 3]],
) -> io::Result<()> {
    let bytes = glb_bytes_vertex_colors(mesh, colors)?;
    std::fs::write(path, bytes)
}

/// Same as [`write_glb_vertex_colors`], returning the `.glb` bytes in memory.
pub fn glb_bytes_vertex_colors(mesh: &Mesh, colors: &[[u8; 3]]) -> io::Result<Vec<u8>> {
    if colors.len() != mesh.positions.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "vertex colour count does not match the vertex count",
        ));
    }
    glb_bytes_impl(mesh, Some(colors))
}

/// Same as [`write_glb`], returning the `.glb` bytes in memory (for the web UI).
pub fn glb_bytes(mesh: &Mesh) -> io::Result<Vec<u8>> {
    glb_bytes_impl(mesh, None)
}

fn glb_bytes_impl(mesh: &Mesh, colors: Option<&[[u8; 3]]>) -> io::Result<Vec<u8>> {
    if mesh.triangles.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "empty mesh: nothing to export",
        ));
    }
    let normals = vertex_normals(mesh);
    let n_verts = mesh.positions.len();
    let n_idx = mesh.triangles.len() * 3;
    let has_col = colors.is_some();
    let col_bytes = if has_col { n_verts * 4 } else { 0 };
    let mut bin: Vec<u8> = Vec::with_capacity(n_verts * 24 + col_bytes + n_idx * 4);
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for p in &mesh.positions {
        let q = *p * 0.001;
        min = min.min(q);
        max = max.max(q);
        for f in q.to_array() {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    for n in &normals {
        for f in n.to_array() {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    if let Some(cols) = colors {
        for c in cols {
            bin.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    for t in &mesh.triangles {
        for &i in t {
            bin.extend_from_slice(&i.to_le_bytes());
        }
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let pos_bytes = n_verts * 12;
    let nrm_bytes = n_verts * 12;
    let idx_bytes = n_idx * 4;
    let idx_off = pos_bytes + nrm_bytes + col_bytes;
    let fmt3 = |v: Vec3| format!("[{:.6},{:.6},{:.6}]", v.x, v.y, v.z);
    let (attrs, views, accessors) = if has_col {
        (
            "{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2}",
            format!(
                "{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{pos_bytes},\"target\":34962}},\
                 {{\"buffer\":0,\"byteOffset\":{pos_bytes},\"byteLength\":{nrm_bytes},\"target\":34962}},\
                 {{\"buffer\":0,\"byteOffset\":{col_off},\"byteLength\":{col_bytes},\"target\":34962}},\
                 {{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_bytes},\"target\":34963}}",
                col_off = pos_bytes + nrm_bytes,
            ),
            format!(
                "{{\"bufferView\":0,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\",\"min\":{min},\"max\":{max}}},\
                 {{\"bufferView\":1,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\"}},\
                 {{\"bufferView\":2,\"componentType\":5121,\"normalized\":true,\"count\":{nv},\"type\":\"VEC4\"}},\
                 {{\"bufferView\":3,\"componentType\":5125,\"count\":{nidx},\"type\":\"SCALAR\"}}",
                nv = n_verts,
                nidx = n_idx,
                min = fmt3(min),
                max = fmt3(max),
            ),
        )
    } else {
        (
            "{\"POSITION\":0,\"NORMAL\":1}",
            format!(
                "{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{pos_bytes},\"target\":34962}},\
                 {{\"buffer\":0,\"byteOffset\":{pos_bytes},\"byteLength\":{nrm_bytes},\"target\":34962}},\
                 {{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_bytes},\"target\":34963}}",
            ),
            format!(
                "{{\"bufferView\":0,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\",\"min\":{min},\"max\":{max}}},\
                 {{\"bufferView\":1,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\"}},\
                 {{\"bufferView\":2,\"componentType\":5125,\"count\":{nidx},\"type\":\"SCALAR\"}}",
                nv = n_verts,
                nidx = n_idx,
                min = fmt3(min),
                max = fmt3(max),
            ),
        )
    };
    let json = format!(
        concat!(
            "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"ai-sculpt\"}},",
            "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],",
            "\"meshes\":[{{\"primitives\":[{{\"attributes\":{attrs},\"indices\":{idx_acc},\"mode\":4}}]}}],",
            "\"buffers\":[{{\"byteLength\":{bin_len}}}],",
            "\"bufferViews\":[{views}],",
            "\"accessors\":[{accessors}]}}"
        ),
        attrs = attrs,
        idx_acc = if has_col { 3 } else { 2 },
        bin_len = bin.len(),
        views = views,
        accessors = accessors,
    );
    let mut jbytes = json.into_bytes();
    while !jbytes.len().is_multiple_of(4) {
        jbytes.push(b' ');
    }
    let total = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&jbytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0x42, 0x49, 0x4E, 0x00]);
    out.extend_from_slice(&bin);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetra() -> Mesh {
        Mesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(0.0, 10.0, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        }
    }

    #[test]
    fn glb_stays_valid_and_vertex_colours_add_color_0() {
        let mesh = tetra();
        let plain = glb_bytes(&mesh).unwrap();
        assert_eq!(&plain[..4], b"glTF");
        let jlen = u32::from_le_bytes(plain[12..16].try_into().unwrap()) as usize;
        let json = std::str::from_utf8(&plain[20..20 + jlen]).unwrap();
        assert!(!json.contains("COLOR_0"), "{json}");
        assert!(json.contains("\"indices\":2"), "{json}");

        let cols = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]];
        let colored = glb_bytes_vertex_colors(&mesh, &cols).unwrap();
        let jlen = u32::from_le_bytes(colored[12..16].try_into().unwrap()) as usize;
        let json = std::str::from_utf8(&colored[20..20 + jlen]).unwrap();
        assert!(json.contains("\"COLOR_0\":2"), "{json}");
        assert!(json.contains("5121"), "{json}");
        assert!(json.contains("normalized\":true"), "{json}");
        assert!(json.contains("\"indices\":3"), "{json}");
        // 4 vertices * 4 bytes of RGBA colours are present in the binary chunk
        let bin_len = colored.len() - (20 + jlen + 8);
        assert_eq!(bin_len, 4 * 12 + 4 * 12 + 4 * 4 + 4 * 3 * 4);
        // wrong colour count is rejected
        assert!(glb_bytes_vertex_colors(&mesh, &cols[..2]).is_err());
    }
}
