//! Render tests: view parsing, clay lighting, curvature colours, PNG output.

use glam::Vec3;
use sculpt_render::{
    RenderMode, RenderOptions, mean_curvature, parse_view, render_view, render_view_styled,
    render_view_textured,
};
use sculpt_sdf::{Combine, Grid, Primitive, RegionStyle};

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
    // Sculpt world: +Z is up, the face looks towards −Y, so "front" is the
    // camera at −Y (not +Z — that one is the top view).
    assert_eq!(parse_view("front"), Some(Vec3::new(0.0, -1.0, 0.0)));
    assert_eq!(parse_view("back"), Some(Vec3::new(0.0, 1.0, 0.0)));
    assert_eq!(parse_view("top"), Some(Vec3::Z));
    assert_eq!(parse_view("bottom"), Some(-Vec3::Z));
    assert_eq!(parse_view("right"), Some(Vec3::X));
    assert_eq!(parse_view("left"), Some(-Vec3::X));
    let iso = parse_view("iso").unwrap();
    assert!(
        (iso.length() - 1.0).abs() < 1e-6 && iso.x > 0.3 && iso.y < -0.5 && iso.z > 0.3,
        "iso = front-right-top: {iso:?}"
    );
    let iso3 = parse_view("iso3").unwrap();
    assert!(
        iso3.x > 0.3 && iso3.y > 0.5 && iso3.z > 0.3,
        "iso3 = back-right-top: {iso3:?}"
    );
    let custom = parse_view("0, 0, -2").unwrap();
    assert!((custom - Vec3::NEG_Z).length() < 1e-6);
    assert!(parse_view("nope").is_none());
    assert!(parse_view("1,2").is_none());
    assert!(parse_view("0,0,0").is_none());
}

#[test]
fn named_views_look_from_the_right_side_in_the_z_up_world() {
    // Normals are coloured by axis; the pixel at the centre of the projected
    // sphere shows which side of the model faces the camera.
    let mut g = Grid::new(0.5, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 20.0));
    let opts = RenderOptions {
        mode: RenderMode::Clay,
        size_px: 96,
        extent_mm: Some(60.0),
    };
    let colour = |_p: Vec3, n: Vec3| -> Option<[u8; 3]> {
        if n.z > 0.8 {
            Some([255, 0, 0]) // +Z (crown)
        } else if n.z < -0.8 {
            Some([0, 255, 0]) // −Z (underside)
        } else if n.y < -0.8 {
            Some([0, 0, 255]) // −Y (face)
        } else if n.y > 0.8 {
            Some([255, 255, 0]) // +Y (back)
        } else if n.x > 0.8 {
            Some([255, 0, 255]) // +X
        } else if n.x < -0.8 {
            Some([0, 255, 255]) // −X
        } else {
            None
        }
    };
    let centre = |name: &str| -> [u8; 3] {
        let img = render_view_textured(&g, parse_view(name).unwrap(), &opts, colour);
        let (w, h, buf) = decode(&img.png);
        let mut n = 0u64;
        for y in 0..h {
            for x in 0..w {
                if px(&buf, w, x, y) != [26, 28, 32] {
                    n += 1;
                }
            }
        }
        assert!(n > 1000, "{name}: sphere not drawn ({n} px)");
        px(&buf, w, w / 2, h / 2)
    };
    assert_eq!(
        centre("front"),
        [0, 0, 255],
        "front camera must see the −Y (face) side"
    );
    assert_eq!(
        centre("back"),
        [255, 255, 0],
        "back camera must see the +Y side"
    );
    assert_eq!(
        centre("top"),
        [255, 0, 0],
        "top camera must see the +Z crown"
    );
    assert_eq!(
        centre("bottom"),
        [0, 255, 0],
        "bottom camera must see the −Z underside"
    );
    assert_eq!(
        centre("right"),
        [255, 0, 255],
        "right camera must see the +X side"
    );
    assert_eq!(
        centre("left"),
        [0, 255, 255],
        "left camera must see the −X side"
    );
    // The named views are exactly the explicit world-space directions.
    for (name, dir) in [("front", "0,-1,0"), ("top", "0,0,1"), ("right", "1,0,0")] {
        let a = render_view(
            &g,
            parse_view(name).unwrap(),
            &RenderOptions::new(RenderMode::Clay),
        );
        let b = render_view(
            &g,
            parse_view(dir).unwrap(),
            &RenderOptions::new(RenderMode::Clay),
        );
        assert_eq!(a.png, b.png, "{name} must equal {dir}");
    }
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

#[test]
fn styled_render_paints_each_region_with_its_style() {
    let mut g = Grid::new(0.5, 4.0);
    let cap = g.ensure_region("cap", None);
    let blue = g.ensure_region("blue", None);
    g.set_style(cap, Some(RegionStyle::new([210, 40, 30], 0.6, 0.0)));
    g.set_style(blue, Some(RegionStyle::new([30, 60, 220], 0.6, 0.0)));
    // Body is unlabelled here: make it green so a single outside cell sampled
    // on a region surface (label 0) shows up instead of blending into red.
    g.set_style(0, Some(RegionStyle::new([20, 200, 20], 0.6, 0.0)));
    // A rotated ellipsoid has oblique normals in every direction, where the
    // cell nearest a surface point often lies just outside the surface.
    g.combine_primitive(
        &Primitive::ellipsoid_rotated(
            Vec3::new(-14.0, 0.0, 0.0),
            Vec3::new(10.0, 12.0, 9.5),
            Vec3::new(15.0, 20.0, 10.0),
        ),
        Combine::Union,
        0.0,
        cap,
    );
    g.combine_primitive(
        &Primitive::sphere(Vec3::new(14.0, 0.0, 0.0), 9.0),
        Combine::Union,
        0.0,
        blue,
    );
    let mut opts = RenderOptions::new(RenderMode::Clay);
    opts.size_px = 96;
    // Front camera (−Y): screen right = +X, so the ellipsoid is left, sphere right.
    let img = render_view_styled(&g, parse_view("front").unwrap(), &opts);
    let (w, h, buf) = decode(&img.png);
    assert_eq!((w, h), (96, 96));
    let mut red = 0;
    let mut blue_px = 0;
    let mut green = 0;
    for y in 0..h {
        for x in 0..w {
            let c = px(&buf, w, x, y);
            if c == [26, 28, 32] {
                continue;
            }
            // Widen to i32 first: u8 addition wraps in release builds.
            let (r, gg, b) = (c[0] as i32, c[1] as i32, c[2] as i32);
            if r > gg + 40 && r > b + 40 {
                red += 1;
            } else if b > r + 40 && b > gg + 40 {
                blue_px += 1;
            } else if gg > r + 20 && gg > b + 20 {
                green += 1;
            }
        }
    }
    assert!(
        red > 200,
        "expected the left ellipsoid in red, got {red} px"
    );
    assert!(
        blue_px > 200,
        "expected the right sphere in blue, got {blue_px} px"
    );
    assert_eq!(
        green, 0,
        "{green} pixels sampled the body style on a region surface"
    );
    assert!(
        img.coverage > 0.1 && img.coverage < 0.7,
        "coverage {}",
        img.coverage
    );
}
