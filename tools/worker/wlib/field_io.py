"""Read/write ai-sculpt `.field` snapshots (SCLDFLD1) from Python + dense helpers."""
from __future__ import annotations

import struct
import numpy as np

BS = 16
BS3 = BS * BS * BS
CODE_MAX = 32767
MAGIC = b"SCLDFLD1"
STYLE_MAGIC = b"STYL"


def _rstr(f):
    (n,) = struct.unpack("<I", f.read(4))
    return f.read(n).decode("utf-8")


def read_field(path):
    with open(path, "rb") as f:
        data = f.read()
    off = 0

    def take(n):
        nonlocal off
        b = data[off:off + n]
        off += n
        return b

    assert take(8) == MAGIC, "not a field"
    h, band = struct.unpack("<ff", take(8))
    (n_reg,) = struct.unpack("<I", take(4))
    regions = []
    for _ in range(n_reg):
        (ln,) = struct.unpack("<I", take(4))
        name = take(ln).decode("utf-8")
        (rid,) = struct.unpack("<H", take(2))
        has_p = take(1)[0]
        parent = struct.unpack("<H", take(2))[0] if has_p else None
        locked = take(1)[0] != 0
        regions.append({"id": rid, "name": name, "parent": parent, "locked": locked})
    (n_band,) = struct.unpack("<I", take(4))
    band_blocks = {}
    for _ in range(n_band):
        key = struct.unpack("<iii", take(12))
        phi = np.frombuffer(take(BS3 * 2), dtype="<i2").reshape(BS3).copy()
        has_l = take(1)[0]
        labels = np.frombuffer(take(BS3 * 2), dtype="<u2").reshape(BS3).copy() if has_l else None
        band_blocks[key] = (phi, labels)
    (n_solid,) = struct.unpack("<I", take(4))
    solid = {}
    for _ in range(n_solid):
        key = struct.unpack("<iii", take(12))
        (reg,) = struct.unpack("<H", take(2))
        solid[key] = reg
    styles = {}
    if off + 4 <= len(data) and data[off:off + 4] == STYLE_MAGIC:
        off += 4
        (n,) = struct.unpack("<I", take(4))
        for _ in range(n):
            (rid,) = struct.unpack("<H", take(2))
            col = tuple(take(3))
            rough, metal = struct.unpack("<ff", take(8))
            styles[rid] = {"color": col, "roughness": rough, "metalness": metal}
    return {
        "h": h, "band": band, "regions": regions,
        "band_blocks": band_blocks, "solid": solid, "styles": styles,
    }


def _local_index(lx, ly, lz):
    return lx + ly * BS + lz * BS * BS


def decode_phi(code, band):
    return code.astype(np.float32) / CODE_MAX * band


def encode_phi(phi_cells, band):
    t = np.clip(phi_cells / band, -1.0, 1.0)
    return np.round(t * CODE_MAX).astype(np.int16)


def field_bounds_cells(fld):
    keys = list(fld["band_blocks"].keys()) + list(fld["solid"].keys())
    ks = np.array(keys, dtype=np.int32)
    return ks.min(axis=0) * BS, (ks.max(axis=0) + 1) * BS  # [lo, hi) in cells


def dense_from_field(fld, pad=1):
    """Dense phi (mm), labels (u16), in cell space [lo-pad, hi+pad)."""
    lo_b, hi_b = field_bounds_cells(fld)
    lo = lo_b - pad * BS
    hi = hi_b + pad * BS
    shape = tuple((hi - lo).tolist())
    phi = np.full(shape, fld["band"] * fld["h"], dtype=np.float32)
    lab = np.zeros(shape, dtype=np.uint16)
    h, band = fld["h"], fld["band"]
    for (kx, ky, kz), (code, labels) in fld["band_blocks"].items():
        x0 = kx * BS - lo[0]; y0 = ky * BS - lo[1]; z0 = kz * BS - lo[2]
        # file order: flat = lx + ly*BS + lz*BS*BS (x fastest); reshape gives [lz, ly, lx]
        p = decode_phi(code, band).reshape(BS, BS, BS).transpose(2, 1, 0) * h  # [lx,ly,lz]
        phi[x0:x0 + BS, y0:y0 + BS, z0:z0 + BS] = p
        if labels is not None:
            lab[x0:x0 + BS, y0:y0 + BS, z0:z0 + BS] = labels.reshape(BS, BS, BS).transpose(2, 1, 0)
    band_mm = band * h
    for (kx, ky, kz), reg in fld["solid"].items():
        x0 = kx * BS - lo[0]; y0 = ky * BS - lo[1]; z0 = kz * BS - lo[2]
        phi[x0:x0 + BS, y0:y0 + BS, z0:z0 + BS] = -band_mm
        lab[x0:x0 + BS, y0:y0 + BS, z0:z0 + BS] = reg
    return phi, lab, lo


def field_from_dense(phi, lab, lo, h, band, regions, styles=None):
    """phi/lab dense arrays with cell-space origin lo (cell coords of index 0)."""
    fld = {"h": float(h), "band": float(band), "regions": regions,
           "band_blocks": {}, "solid": {}, "styles": styles or {}}
    nx, ny, nz = phi.shape
    # grow to block multiples: the first block starts at floor(lo / BS) * BS, so the dense
    # index 0 sits lo % BS cells past that block origin (valid for negative lo as well)
    pad_b = [int(lo[i] % BS) for i in range(3)]
    nbx = (nx + pad_b[0] + BS - 1) // BS
    nby = (ny + pad_b[1] + BS - 1) // BS
    nbz = (nz + pad_b[2] + BS - 1) // BS
    full_shape = (nbx * BS, nby * BS, nbz * BS)
    P = np.full(full_shape, band * h, dtype=np.float32)
    L = np.zeros(full_shape, dtype=np.uint16)
    P[pad_b[0]:pad_b[0] + nx, pad_b[1]:pad_b[1] + ny, pad_b[2]:pad_b[2] + nz] = phi
    L[pad_b[0]:pad_b[0] + nx, pad_b[1]:pad_b[1] + ny, pad_b[2]:pad_b[2] + nz] = lab
    lo_full = [lo[i] - pad_b[i] for i in range(3)]
    k0 = [lo_full[i] // BS for i in range(3)]
    codes = encode_phi(P / h, band)
    band_mm = band * h
    for bz in range(nbz):
        for by in range(nby):
            for bx in range(nbx):
                sl = (slice(bx * BS, bx * BS + BS), slice(by * BS, by * BS + BS), slice(bz * BS, bz * BS + BS))
                c = codes[sl]
                if np.all(c >= CODE_MAX):
                    continue  # empty
                key = (k0[0] + bx, k0[1] + by, k0[2] + bz)
                if np.all(c <= -CODE_MAX):
                    l = L[sl].ravel()
                    vals, cnt = np.unique(l, return_counts=True)
                    # majority, ties → lowest id
                    best = vals[np.lexsort((vals, -cnt))[0]]
                    fld["solid"][key] = int(best)
                    if int(best) != 0:
                        pass
                else:
                    blk_lab = L[sl]
                    labels = np.ascontiguousarray(np.transpose(blk_lab, (2, 1, 0))).reshape(BS3).astype("<u2").copy()
                    blk_phi = np.ascontiguousarray(np.transpose(c.reshape(BS, BS, BS), (2, 1, 0))).reshape(BS3).astype("<i2").copy()
                    # keep labels only if any nonzero (file size)
                    if labels.any():
                        fld["band_blocks"][key] = (blk_phi, labels)
                    else:
                        fld["band_blocks"][key] = (blk_phi, None)
    return fld


def write_field(path, fld):
    out = bytearray()
    out += MAGIC
    out += struct.pack("<ff", fld["h"], fld["band"])
    regs = fld["regions"]
    out += struct.pack("<I", len(regs))
    for r in regs:
        nb = r["name"].encode("utf-8")
        out += struct.pack("<I", len(nb)) + nb
        out += struct.pack("<H", r["id"])
        if r["parent"] is not None:
            out += b"\x01" + struct.pack("<H", r["parent"])
        else:
            out += b"\x00"
        out += b"\x01" if r.get("locked") else b"\x00"
    keys = sorted(fld["band_blocks"].keys())
    out += struct.pack("<I", len(keys))
    for key in keys:
        phi, labels = fld["band_blocks"][key]
        out += struct.pack("<iii", *key)
        out += np.asarray(phi, dtype="<i2").tobytes()
        if labels is not None:
            out += b"\x01" + np.asarray(labels, dtype="<u2").tobytes()
        else:
            out += b"\x00"
    skeys = sorted(fld["solid"].keys())
    out += struct.pack("<I", len(skeys))
    for key in skeys:
        out += struct.pack("<iiiH", *key, int(fld["solid"][key]))
    out += STYLE_MAGIC
    styles = fld["styles"]
    out += struct.pack("<I", len(styles))
    for rid in sorted(styles.keys()):
        s = styles[rid]
        out += struct.pack("<H", rid) + bytes(s["color"])
        out += struct.pack("<ff", s["roughness"], s["metalness"])
    with open(path, "wb") as f:
        f.write(out)
    return len(out)


def sample_trilinear(phi, lo, h, pts):
    """Sample dense phi (origin cell lo, spacing h) at world points (N,3)."""
    q = pts / h - lo
    i = np.floor(q).astype(np.int32)
    f = q - i
    i = np.clip(i, 0, np.array(phi.shape) - 2)
    x0, y0, z0 = i[:, 0], i[:, 1], i[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

    def c(dx, dy, dz):
        return phi[x0 + dx, y0 + dy, z0 + dz]

    c00 = c(0, 0, 0) * (1 - fx) + c(1, 0, 0) * fx
    c10 = c(0, 1, 0) * (1 - fx) + c(1, 1, 0) * fx
    c01 = c(0, 0, 1) * (1 - fx) + c(1, 0, 1) * fx
    c11 = c(0, 1, 1) * (1 - fx) + c(1, 1, 1) * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


if __name__ == "__main__":
    import sys
    fld = read_field(sys.argv[1])
    print("h", fld["h"], "band", fld["band"], "regions", len(fld["regions"]),
          "band blocks", len(fld["band_blocks"]), "solid", len(fld["solid"]), "styles", len(fld["styles"]))
    for r in fld["regions"]:
        print(" ", r)
    lo, hi = field_bounds_cells(fld)
    print("cell bounds", lo, hi)
