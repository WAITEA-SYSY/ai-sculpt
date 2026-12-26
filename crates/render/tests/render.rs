//! Render tests: view parsing, clay lighting, curvature colours, PNG output.

use glam::Vec3;
use sculpt_render::{
    RenderMode, RenderOptions, mean_curvature, parse_view, render_view, render_view_textured,
};
use sculpt_sdf::{Grid, Primitive};

fn decode(png: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut dec = png::Decoder::new(std::io::Cursor::new(png));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgb);
    buf.truncate((info.width * info.height * 3) as usize);
    (info.width, info.height, buf)
}

fn px(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * w + x) * 3) as usize;
    [buf[i], buf[i + 1], buf[i + 2]]
}

#[test]
fn parse_views() {
    assert_eq!(parse_view("front"), Some(Vec3::Z));
    assert_eq!(parse_view("back"), Some(-Vec3::Z));
    assert_eq!(parse_view("top"), Some(Vec3::Y));
    assert_eq!(parse_view("right"), Some(Vec3::X));
    assert_eq!(parse_view("left"), Some(-Vec3::X));
    let iso = parse_view("iso").unwrap();
    assert!((iso.length() - 1.0).abs() < 1e-6 && iso.x > 0.5 && iso.y > 0.5 && iso.z > 0.5);
    let custom = parse_view("0, 0, -2").unwrap();
    assert!((custom - Vec3::NEG_Z).length() < 1e-6);
    assert!(parse_view("nope").is_none());
    assert!(parse_view("1,2").is_none());
    assert!(parse_view("0,0,0").is_none());
}

#[test]
fn clay_render_sphere_and_lighting() {
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    let mut opts = RenderOptions::new(RenderMode::Clay);
    opts.size_px = 128;
    let img = render_view(&g, parse_view("front").unwrap(), &opts);
    assert_eq!((img.width, img.height), (128, 128));
    assert_eq!(&img.png[..8], b"\x89PNG\r\n\x1a\n");
    let (w, h, buf) = decode(&img.png);
    assert_eq!((w, h), (128, 128));

    // Corner is background, centre is lit clay.
    assert_eq!(px(&buf, w, 2, 2), [26, 28, 32]);
    let c = px(&buf, w, 64, 64);
    assert!(c[0] > 100 && c[0] > c[2], "centre must be lit clay: {c:?}");
    // Upper part of the sphere is drawn.
    assert_ne!(px(&buf, w, 64, 30), [26, 28, 32]);

    // Block-aligned bounds are +-12 mm; extent = 2*(12 + 0.5) = 25 mm, so the
    // sphere covers pi * (10/25)^2 of the frame.
    let want = std::f32::consts::PI * (10.0f32 / 25.0).powi(2);
    assert!(
        (img.coverage - want).abs() < 0.03,
        "coverage {} vs {want}",
        img.coverage
    );

    // Lighting: the light sits up-right of the camera, so the upper-right of
    // the sphere is much brighter than the lower-left.
    let bright = px(&buf, w, 64 + 25, 64 - 25);
    let dark = px(&buf, w, 64 - 25, 64 + 25);
    assert!(
        bright[0] as i32 > dark[0] as i32 + 30,
        "lighting gradient: bright {bright:?} dark {dark:?}"
    );

    // Iso view: the sphere is still drawn and covers a plausible share.
    let img_iso = render_view(&g, parse_view("iso").unwrap(), &opts);
    let (wi, _, buf_iso) = decode(&img_iso.png);
    assert!(
        img_iso.coverage > 0.15 && img_iso.coverage < 0.35,
        "iso coverage {}",
        img_iso.coverage
    );
    let ci = px(&buf_iso, wi, 64, 64);
    assert!(ci[0] > 80, "iso centre {ci:?}");

    // Empty grid: background only.
    let empty = Grid::new(0.25, 4.0);
    let e = render_view(&empty, Vec3::Z, &opts);
    assert_eq!(e.hits, 0);
    assert_eq!(e.coverage, 0.0);
    assert_eq!(&e.png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn curvature_render_colours_sphere_and_box() {
    // Sphere: convex everywhere -> warm colour (red channel dominates).
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    let mut opts = RenderOptions::new(RenderMode::Curvature);
    opts.size_px = 96;
    let img = render_view(&g, parse_view("front").unwrap(), &opts);
    let (w, h, buf) = decode(&img.png);
    assert_eq!((w, h), (96, 96));
    let c = px(&buf, w, 48, 46);
    assert!(
        c[0] as i32 > c[2] as i32 + 30,
        "convex sphere must be warm: {c:?}"
    );
    assert_eq!(px(&buf, w, 1, 1), [26, 28, 32]);

    // Box: flat faces -> near-neutral gray (curvature ~ 0).
    let mut b = Grid::new(0.25, 4.0);
    b.add_primitive(&Primitive::boxy(Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0)));
    let img = render_view(&b, parse_view("front").unwrap(), &opts);
    let (w, _, buf) = decode(&img.png);
    let c = px(&buf, w, 48, 46);
    let diff = (c[0] as i32 - c[2] as i32).abs();
    assert!(diff < 16, "flat face must be neutral: {c:?}");

    // Direct mean curvature: sphere r=10 -> ~0.1 1/mm, box face -> ~0.
    let h_sphere = mean_curvature(&g, Vec3::new(10.0, 0.0, 0.0));
    assert!((h_sphere - 0.1).abs() < 0.02, "sphere H = {h_sphere}");
    let h_box = mean_curvature(&b, Vec3::new(8.0, 0.0, 0.0));
    assert!(h_box.abs() < 0.02, "box face H = {h_box}");
}

#[test]
fn textured_render_uses_sampler_and_clay_fallback() {
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 10.0));
    let mut opts = RenderOptions::new(RenderMode::Clay);
    opts.size_px = 96;
    // Camera at +Z: screen right = +X, up = +Y. The right half gets red from
    // the sampler, the left half gets None and falls back to clay.
    let img = render_view_textured(&g, Vec3::Z, &opts, |p, _n| {
        if p.x > 0.0 { Some([200, 30, 20]) } else { None }
    });
    let (w, h, buf) = decode(&img.png);
    assert_eq!((w, h), (96, 96));
    let right = px(&buf, w, 60, 48);
    assert_eq!(
        right,
        [200, 30, 20],
        "right centre must be the projected colour: {right:?}"
    );
    let left = px(&buf, w, 36, 48);
    assert!(
        left[0] > 90 && left[0] > left[2] && left != [200, 30, 20],
        "left must fall back to clay: {left:?}"
    );
    assert_eq!(px(&buf, w, 1, 1), [26, 28, 32]);
    assert!(
        img.coverage > 0.1 && img.coverage < 0.6,
        "coverage {}",
        img.coverage
    );
}
