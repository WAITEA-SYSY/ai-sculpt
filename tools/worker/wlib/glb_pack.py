"""Minimal textured GLB packer for the paintpbr OBJ output (M4).

The upstream `convert_obj_to_glb()` uses Blender's `bpy`, which is not installed in the portable
Python, so the texture pass would leave only an OBJ + MTL + three JPEG maps on disk. This module
packs that OBJ into a standard glTF 2.0 binary with one PBR material:

    pbrMetallicRoughness: baseColorTexture (map_Kd), metallicRoughnessTexture (G = map_Pr
    roughness, B = map_Pm metallic, R = 1 occlusion), roughnessFactor = metallicFactor = 1

Geometry: POSITION, NORMAL, TEXCOORD_0, u32 indices, all embedded in the BIN chunk. No external
dependencies beyond numpy/PIL (already required by the worker).
"""
from __future__ import annotations

import io
import json
import struct

import numpy as np
from PIL import Image


def _parse_mtl(mtl_path):
    maps = {}
    with open(mtl_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 2 and p[0] in ("map_Kd", "map_Pr", "map_Pm", "map_Bump", "norm"):
                maps[p[0]] = " ".join(p[1:])
    return maps


def load_obj(obj_path):
    """Parses an OBJ (v/vt/vn/f) into indexed (positions, uvs, normals, triangles) + material maps."""
    import os

    vs, vts, vns = [], [], []
    tris = []
    mtllib = None
    with open(obj_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                vts.append((float(p[1]), 1.0 - float(p[2])))  # OBJ v is bottom-up, glTF top-down
            elif line.startswith("vn "):
                p = line.split()
                vns.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("mtllib"):
                mtllib = line.split(None, 1)[1].strip()
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    parts = tok.split("/")
                    vi = int(parts[0]) - 1
                    ti = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else -1
                    ni = int(parts[2]) - 1 if len(parts) > 2 and parts[2] else -1
                    idx.append((vi, ti, ni))
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    vs = np.asarray(vs, dtype=np.float32)
    vts = np.asarray(vts, dtype=np.float32) if vts else np.zeros((0, 2), np.float32)
    vns = np.asarray(vns, dtype=np.float32) if vns else np.zeros((0, 3), np.float32)
    # dedupe (v, vt, vn) triples into glTF vertices
    key = {}
    remap = []
    for tri in tris:
        for t in tri:
            if t not in key:
                key[t] = len(remap)
                remap.append(t)
    order = np.asarray(remap, dtype=np.int64)
    vi = order[:, 0]
    ti = order[:, 1]
    ni = order[:, 2]
    pos = vs[vi]
    uv = vts[np.clip(ti, 0, max(len(vts) - 1, 0))] if len(vts) else np.zeros((len(order), 2), np.float32)
    if len(vns):
        nrm = vns[np.clip(ni, 0, len(vns) - 1)]
    else:
        nrm = _face_normals(pos, np.asarray([[key[t] for t in tri] for tri in tris], dtype=np.int64))
    faces = np.asarray([[key[t] for t in tri] for tri in tris], dtype=np.int64)
    maps = {}
    base = os.path.dirname(os.path.abspath(obj_path))
    if mtllib:
        mp = os.path.join(base, mtllib)
        if os.path.isfile(mp):
            maps = _parse_mtl(mp)
    return pos, nrm, uv, faces, maps, base


def _face_normals(pos, faces):
    n = np.zeros_like(pos)
    a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-12)).astype(np.float32)


def _image_bytes(path):
    img = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), img.size


def _orm_bytes(rough_path, metal_path, size):
    w, h = size
    orm = np.zeros((h, w, 3), dtype=np.uint8)
    orm[..., 0] = 255
    if rough_path:
        g = Image.open(rough_path).convert("L").resize((w, h), Image.BILINEAR)
        orm[..., 1] = np.asarray(g)
    else:
        orm[..., 1] = 255
    if metal_path:
        b = Image.open(metal_path).convert("L").resize((w, h), Image.BILINEAR)
        orm[..., 2] = np.asarray(b)
    buf = io.BytesIO()
    Image.fromarray(orm).save(buf, format="PNG")
    return buf.getvalue()


def pack_glb(obj_path, glb_path):
    """Packs `obj_path` + its MTL texture maps into a PBR GLB. Returns (bytes, info dict)."""
    import os

    pos, nrm, uv, faces, maps, base = load_obj(obj_path)

    def mp(key):
        p = maps.get(key)
        if not p:
            return None
        p = p if os.path.isabs(p) else os.path.join(base, p)
        return p if os.path.isfile(p) else None

    kd = mp("map_Kd")
    pr = mp("map_Pr")
    pm = mp("map_Pm")
    if kd:
        base_bytes, size = _image_bytes(kd)
    else:
        size = (64, 64)
        buf = io.BytesIO()
        Image.new("RGB", size, (200, 200, 200)).save(buf, format="JPEG")
        base_bytes = buf.getvalue()
    orm_bytes = _orm_bytes(pr, pm, size)

    idx = faces.astype(np.uint32).ravel()
    # pad buffers to 4-byte alignment
    def pad(b):
        return b + b"\x00" * ((4 - len(b) % 4) % 4)

    pos_b = pad(pos.astype("<f4").tobytes())
    nrm_b = pad(nrm.astype("<f4").tobytes())
    uv_b = pad(uv.astype("<f4").tobytes())
    idx_b = pad(idx.astype("<u4").tobytes())
    base_b = pad(base_bytes)
    orm_b = pad(orm_bytes)
    chunks = [pos_b, nrm_b, uv_b, idx_b, base_b, orm_b]
    offs = []
    o = 0
    for c in chunks:
        offs.append(o)
        o += len(c)
    bin_all = b"".join(chunks)
    nv = len(pos)
    mn = pos.min(axis=0).tolist()
    mx = pos.max(axis=0).tolist()
    gltf = {
        "asset": {"version": "2.0", "generator": "ai-sculpt paintpbr (glb_pack)"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0, "mode": 4,
        }]}],
        "materials": [{
            "name": "paintpbr",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 1},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": True,
        }],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}, {"bufferView": 5, "mimeType": "image/png"}],
        "buffers": [{"byteLength": len(bin_all)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offs[0], "byteLength": len(pos_b), "target": 34962},
            {"buffer": 0, "byteOffset": offs[1], "byteLength": len(nrm_b), "target": 34962},
            {"buffer": 0, "byteOffset": offs[2], "byteLength": len(uv_b), "target": 34962},
            {"buffer": 0, "byteOffset": offs[3], "byteLength": len(idx_b), "target": 34963},
            {"buffer": 0, "byteOffset": offs[4], "byteLength": len(base_b)},
            {"buffer": 0, "byteOffset": offs[5], "byteLength": len(orm_b)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "min": mn, "max": mx},
            {"bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": nv, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(len(idx)), "type": "SCALAR"},
        ],
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bin_all)
    out = bytearray()
    out += b"glTF" + struct.pack("<II", 2, total)
    out += struct.pack("<I", len(jb)) + b"JSON" + jb
    out += struct.pack("<I", len(bin_all)) + b"BIN\x00" + bin_all
    with open(glb_path, "wb") as f:
        f.write(out)
    info = {"triangles": int(len(faces)), "vertices": int(nv), "bytes": len(out),
            "base_color_tex": bool(kd), "roughness_tex": bool(pr), "metallic_tex": bool(pm)}
    return bytes(out), info
