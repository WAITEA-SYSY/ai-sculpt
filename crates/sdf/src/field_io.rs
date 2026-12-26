//! Binary field snapshot: save and load a whole [`Grid`] (band blocks, solid
//! bitset, region table) as a compact little-endian file.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::block::{BS3, BandBlock, BlockKey};
use crate::grid::Grid;
use crate::region::{Region, RegionStyle};

const MAGIC: &[u8; 8] = b"SCLDFLD1";
/// Trailing style section marker (older files end right before it).
const STYLE_MAGIC: &[u8; 4] = b"STYL";

fn write_key<W: Write>(w: &mut W, k: BlockKey) -> io::Result<()> {
    w.write_all(&k.x.to_le_bytes())?;
    w.write_all(&k.y.to_le_bytes())?;
    w.write_all(&k.z.to_le_bytes())?;
    Ok(())
}

fn read_key<R: Read>(r: &mut R) -> io::Result<BlockKey> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    let x = i32::from_le_bytes(b);
    r.read_exact(&mut b)?;
    let y = i32::from_le_bytes(b);
    r.read_exact(&mut b)?;
    let z = i32::from_le_bytes(b);
    Ok(BlockKey::new(x, y, z))
}

fn write_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(&(s.len() as u32).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn read_str<R: Read>(r: &mut R) -> io::Result<String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    let len = u32::from_le_bytes(b) as usize;
    if len > 1 << 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string too long",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Saves the grid to `path`. Returns the number of bytes written.
pub fn write_field(path: impl AsRef<Path>, grid: &Grid) -> io::Result<usize> {
    let mut w = BufWriter::new(File::create(path.as_ref())?);
    w.write_all(MAGIC)?;
    w.write_all(&grid.h.to_le_bytes())?;
    w.write_all(&grid.band_cells.to_le_bytes())?;
    w.write_all(&(grid.regions.len() as u32).to_le_bytes())?;
    for r in grid.regions.iter() {
        write_str(&mut w, &r.name)?;
        w.write_all(&r.id.to_le_bytes())?;
        match r.parent {
            Some(p) => {
                w.write_all(&[1])?;
                w.write_all(&p.to_le_bytes())?;
            }
            None => w.write_all(&[0])?,
        }
        w.write_all(&[r.locked as u8])?;
    }
    let mut keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
    keys.sort_unstable();
    w.write_all(&(keys.len() as u32).to_le_bytes())?;
    for k in &keys {
        let b = &grid.blocks[k];
        write_key(&mut w, *k)?;
        for code in b.phi.iter() {
            w.write_all(&code.to_le_bytes())?;
        }
        match &b.labels {
            Some(l) => {
                w.write_all(&[1])?;
                for &x in l.iter() {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
            None => w.write_all(&[0])?,
        }
    }
    let mut skeys: Vec<BlockKey> = grid.solid.iter_set().collect();
    skeys.sort_unstable();
    w.write_all(&(skeys.len() as u32).to_le_bytes())?;
    for k in &skeys {
        write_key(&mut w, *k)?;
        let r = grid.solid_region.get(k).copied().unwrap_or(0);
        w.write_all(&r.to_le_bytes())?;
    }
    // Region styles (optional trailing section).
    let mut styled: Vec<u16> = grid.styles.keys().copied().collect();
    styled.sort_unstable();
    w.write_all(STYLE_MAGIC)?;
    w.write_all(&(styled.len() as u32).to_le_bytes())?;
    for id in styled {
        let s = grid.styles[&id];
        w.write_all(&id.to_le_bytes())?;
        w.write_all(&s.color)?;
        w.write_all(&s.roughness.clamp(0.0, 1.0).to_le_bytes())?;
        w.write_all(&s.metalness.clamp(0.0, 1.0).to_le_bytes())?;
    }
    w.flush()?;
    Ok(std::fs::metadata(path.as_ref())?.len() as usize)
}

/// Loads a grid saved by [`write_field`].
pub fn read_field(path: impl AsRef<Path>) -> io::Result<Grid> {
    let mut r = BufReader::new(File::open(path.as_ref())?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(invalid("not an ai-sculpt field file"));
    }
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4)?;
    let h = f32::from_le_bytes(b4);
    r.read_exact(&mut b4)?;
    let band_cells = f32::from_le_bytes(b4);
    if !(h > 0.0 && h.is_finite()) || !(band_cells >= 1.0 && band_cells.is_finite()) {
        return Err(invalid("bad grid header"));
    }
    let mut grid = Grid::new(h, band_cells);

    r.read_exact(&mut b4)?;
    let n_regions = u32::from_le_bytes(b4) as usize;
    let mut regions: Vec<Region> = Vec::with_capacity(n_regions);
    for _ in 0..n_regions {
        let name = read_str(&mut r)?;
        let mut b2 = [0u8; 2];
        let mut b1 = [0u8; 1];
        r.read_exact(&mut b2)?;
        let id = u16::from_le_bytes(b2);
        r.read_exact(&mut b1)?;
        let parent = if b1[0] != 0 {
            r.read_exact(&mut b2)?;
            Some(u16::from_le_bytes(b2))
        } else {
            None
        };
        r.read_exact(&mut b1)?;
        regions.push(Region {
            id,
            name,
            parent,
            locked: b1[0] != 0,
        });
    }
    if regions.is_empty() {
        return Err(invalid("region table is empty"));
    }
    grid.regions = Arc::new(regions);

    r.read_exact(&mut b4)?;
    let n_band = u32::from_le_bytes(b4) as usize;
    for _ in 0..n_band {
        let key = read_key(&mut r)?;
        let mut phi: Box<[i16; BS3]> = Box::new([0; BS3]);
        let mut b2 = [0u8; 2];
        for code in phi.iter_mut() {
            r.read_exact(&mut b2)?;
            *code = i16::from_le_bytes(b2);
        }
        let mut b1 = [0u8; 1];
        r.read_exact(&mut b1)?;
        let labels = if b1[0] != 0 {
            let mut l: Box<[u16; BS3]> = Box::new([0; BS3]);
            for x in l.iter_mut() {
                r.read_exact(&mut b2)?;
                *x = u16::from_le_bytes(b2);
            }
            Some(l)
        } else {
            None
        };
        grid.blocks_mut()
            .insert(key, Arc::new(BandBlock { phi, labels }));
    }

    r.read_exact(&mut b4)?;
    let n_solid = u32::from_le_bytes(b4) as usize;
    let mut solid_entries: Vec<(BlockKey, u16)> = Vec::with_capacity(n_solid);
    for _ in 0..n_solid {
        let key = read_key(&mut r)?;
        let mut b2 = [0u8; 2];
        r.read_exact(&mut b2)?;
        solid_entries.push((key, u16::from_le_bytes(b2)));
    }
    if !solid_entries.is_empty() {
        let mut kmin = solid_entries[0].0;
        let mut kmax = kmin;
        for (k, _) in &solid_entries {
            kmin.x = kmin.x.min(k.x);
            kmin.y = kmin.y.min(k.y);
            kmin.z = kmin.z.min(k.z);
            kmax.x = kmax.x.max(k.x);
            kmax.y = kmax.y.max(k.y);
            kmax.z = kmax.z.max(k.z);
        }
        grid.ensure_bounds(kmin, kmax);
        for (k, r) in solid_entries {
            grid.set_solid(k, r);
        }
    }
    // Optional style section; older snapshots end here (EOF).
    let mut tag = [0u8; 4];
    match r.read_exact(&mut tag) {
        Ok(()) => {
            if &tag != STYLE_MAGIC {
                return Err(invalid("bad style section marker"));
            }
            r.read_exact(&mut b4)?;
            let n = u32::from_le_bytes(b4) as usize;
            if n > 65536 {
                return Err(invalid("too many region styles"));
            }
            let mut styles = im::HashMap::new();
            for _ in 0..n {
                let mut b2 = [0u8; 2];
                let mut col = [0u8; 3];
                r.read_exact(&mut b2)?;
                let id = u16::from_le_bytes(b2);
                r.read_exact(&mut col)?;
                r.read_exact(&mut b4)?;
                let rough = f32::from_le_bytes(b4);
                r.read_exact(&mut b4)?;
                let metal = f32::from_le_bytes(b4);
                if !(rough.is_finite() && metal.is_finite()) {
                    return Err(invalid("bad style values"));
                }
                styles.insert(id, RegionStyle::new(col, rough, metal));
            }
            grid.styles = Arc::new(styles);
        }
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {}
        Err(e) => return Err(e),
    }
    Ok(grid)
}
