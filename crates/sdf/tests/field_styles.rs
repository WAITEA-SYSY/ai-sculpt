//! Region styles: defaults by name, storage in the grid, `.field` persistence
//! and backward compatibility with snapshots written before styles existed.

use glam::Vec3;
use sculpt_sdf::field_io::{read_field, write_field};
use sculpt_sdf::{Grid, Primitive, RegionStyle};

#[test]
fn region_styles_roundtrip_and_old_files_still_load() {
    let mut g = Grid::new(0.5, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    let id = g.ensure_region("horn", None);
    assert_eq!(g.style(id), RegionStyle::default_for("horn"));
    assert!(g.style_raw(id).is_none());

    let custom = RegionStyle::new([10, 20, 30], 0.25, 0.75);
    g.set_style(id, Some(custom));
    assert_eq!(g.style(id), custom);

    let dir = std::env::temp_dir().join(format!("ai_sculpt_styles_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("s.field");
    let total = write_field(&path, &g).unwrap();
    let g2 = read_field(&path).unwrap();
    assert_eq!(g2.style_raw(id), Some(custom));
    assert_eq!(g2.style_raw(0), None);
    assert_eq!(g2.style(0), RegionStyle::default_for("body"));

    // Resetting removes the explicit style: the default by name is back.
    let mut g3 = g2.clone();
    g3.set_style(id, None);
    assert_eq!(g3.style(id), RegionStyle::default_for("horn"));
    assert!(g3.style_raw(id).is_none());

    // Snapshots written before the style section (the file just ends there)
    // still load: cut the trailing "STYL" + count + one entry (id 2 + rgb 3 +
    // roughness 4 + metalness 4 = 13 bytes).
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(total, bytes.len());
    let section = 8 + 13;
    let old_path = dir.join("old.field");
    std::fs::write(&old_path, &bytes[..bytes.len() - section]).unwrap();
    let g_old = read_field(&old_path).unwrap();
    assert!(g_old.styles.is_empty(), "old snapshot has no styles");
    assert_eq!(g_old.regions.len(), g2.regions.len());
    assert_eq!(g_old.style(id), RegionStyle::default_for("horn"));

    // Garbage in the style section is rejected, not silently ignored.
    let mut bad = bytes.clone();
    let n = bad.len();
    bad[n - section..n - section + 4].copy_from_slice(b"JUNK");
    let bad_path = dir.join("bad.field");
    std::fs::write(&bad_path, &bad).unwrap();
    assert!(read_field(&bad_path).is_err());

    let _ = std::fs::remove_dir_all(&dir);

    // Default palette by region name.
    assert_eq!(RegionStyle::default_for("tooth_u3").color, [244, 240, 228]);
    assert_eq!(RegionStyle::default_for("tongue").color, [214, 74, 82]);
    assert_eq!(RegionStyle::default_for("eye_l").color, [250, 250, 252]);
    assert_eq!(RegionStyle::default_for("mouth").color, [64, 30, 32]);
    assert_eq!(RegionStyle::default_for("horn").color, [244, 170, 62]);
    assert_eq!(RegionStyle::default_for("body").color, [240, 138, 46]);
    // Unknown names get a stable palette colour that is not the body colour.
    assert_eq!(
        RegionStyle::default_for("ear_left"),
        RegionStyle::default_for("ear_left")
    );
    assert_ne!(RegionStyle::default_for("ear_left").color, [240, 138, 46]);

    // Hex parsing and clamping.
    assert_eq!(RegionStyle::parse_hex("#FF9a3c"), Some([255, 154, 60]));
    assert_eq!(RegionStyle::parse_hex("00ff10"), Some([0, 255, 16]));
    assert_eq!(RegionStyle::parse_hex("nope"), None);
    assert_eq!(RegionStyle::parse_hex("#12345"), None);
    let clamped = RegionStyle::new([1, 2, 3], 2.0, -1.0);
    assert_eq!(clamped.roughness, 1.0);
    assert_eq!(clamped.metalness, 0.0);
    assert_eq!(custom.hex(), "#0a141e");
}
