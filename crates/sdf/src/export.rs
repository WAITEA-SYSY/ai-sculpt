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

/// Same as [`write_glb`], returning the `.glb` bytes in memory (for the web UI).
pub fn glb_bytes(mesh: &Mesh) -> io::Result<Vec<u8>> {
    if mesh.triangles.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "empty mesh: nothing to export",
        ));
    }
    let normals = vertex_normals(mesh);
    let n_verts = mesh.positions.len();
    let n_idx = mesh.triangles.len() * 3;
    let mut bin: Vec<u8> = Vec::with_capacity(n_verts * 24 + n_idx * 4);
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
    let fmt3 = |v: Vec3| format!("[{:.6},{:.6},{:.6}]", v.x, v.y, v.z);
    let json = format!(
        concat!(
            "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"ai-sculpt\"}},",
            "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],",
            "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1}},\"indices\":2,\"mode\":4}}]}}],",
            "\"buffers\":[{{\"byteLength\":{bin_len}}}],",
            "\"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{pos_len},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{nrm_off},\"byteLength\":{nrm_len},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_len},\"target\":34963}}],",
            "\"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\",\"min\":{min},\"max\":{max}}},",
            "{{\"bufferView\":1,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\"}},",
            "{{\"bufferView\":2,\"componentType\":5125,\"count\":{nidx},\"type\":\"SCALAR\"}}]}}"
        ),
        bin_len = bin.len(),
        pos_len = pos_bytes,
        nrm_off = pos_bytes,
        nrm_len = nrm_bytes,
        idx_off = pos_bytes + nrm_bytes,
        idx_len = idx_bytes,
        nv = n_verts,
        nidx = n_idx,
        min = fmt3(min),
        max = fmt3(max),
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
