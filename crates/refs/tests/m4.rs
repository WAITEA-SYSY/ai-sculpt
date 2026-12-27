//! M4 tests: mask extraction, silhouettes, landmarks and 3D targets.

use glam::Vec3;
use sculpt_refs::{
    FeatureMask, Landmark, LandmarkAnchor, Mask, RefImage, RefStore, WorldRect, decode_png,
    landmark_errors, landmark_target, load_mask, mask_to_reference_png, model_mask, p95,
    projected_colour, region_anchor, region_mask_metrics, region_model_mask, shading_report,
    silhouette_metrics, write_png,
};
use sculpt_sdf::{Grid, Primitive, Selector};

fn sphere(center: Vec3, r: f32) -> Grid {
    let mut g = Grid::new(0.25, 4.0);
    g.add_primitive(&Primitive::sphere(center, r));
    g
}

/// Front view (plane z = 0, looking along -Z): world x in [-15, 15],
/// world z in [-15, 15], 60x60 px -> 0.5 mm/px.
fn front_rect() -> WorldRect {
    WorldRect {
        origin: Vec3::new(-15.0, 0.0, 15.0),
        u_mm: Vec3::new(30.0, 0.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -30.0),
    }
}

/// Side view (plane x = 0): world y in [-15, 15] across the image, world z in
/// [-15, 15] down the image, 60x60 px.
fn side_rect() -> WorldRect {
    WorldRect {
        origin: Vec3::new(0.0, -15.0, 15.0),
        u_mm: Vec3::new(0.0, 30.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -30.0),
    }
}

fn ref_image(id: u32, view: &str, rect: WorldRect, mask: Mask) -> RefImage {
    RefImage {
        id,
        view: view.to_string(),
        rect,
        width: mask.width,
        height: mask.height,
        mask,
        source_path: String::new(),
        landmarks: Vec::new(),
        feature_masks: Vec::new(),
        rgb: None,
    }
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ai_sculpt_refs_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn silhouette_mask_png_roundtrip_and_iou() {
    let dir = tmp_dir("masks");
    let g = sphere(Vec3::ZERO, 10.0);
    let rect = front_rect();
    let placeholder = Mask::filled(60, 60, false);
    let mut ref_img = ref_image(1, "front", rect, placeholder);
    // Silhouette of the sphere itself defines the reference mask.
    let model = model_mask(&g, &ref_img, 1);
    let count = model.count();
    assert!(
        (count as f32 - 1256.0).abs() < 60.0,
        "circle area ~ pi*20^2 = 1256 px at 0.5 mm/px, got {count}"
    );
    ref_img.mask = model.clone();
    ref_img.width = 60;
    ref_img.height = 60;

    // Self-reference: IoU = 1, chamfer = 0.
    let m = silhouette_metrics(&g, &ref_img);
    assert!((m.iou - 1.0).abs() < 1e-6, "self iou {}", m.iou);
    assert!(m.chamfer_mm.abs() < 1e-6, "self chamfer {}", m.chamfer_mm);
    assert!((m.model_frac - m.ref_frac).abs() < 1e-6);

    // Reference image round trip: black shape on white -> PNG file -> mask.
    let png = mask_to_reference_png(&model);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let decoded = decode_png(&png).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (60, 60));
    let path = dir.join("ref_front.png");
    write_png(&path, &png).unwrap();
    let loaded = load_mask(&path).unwrap();
    assert_eq!(loaded, model, "extracted mask must equal the rendered mask");

    // A preview PNG is coloured clay/background.
    let preview = sculpt_refs::mask_to_png(&model);
    let rgba = decode_png(&preview).unwrap();
    let inside = rgba.get_pixel(30, 30);
    assert_eq!([inside[0], inside[1], inside[2]], [206, 196, 180]);
    let outside = rgba.get_pixel(2, 2);
    assert_eq!([outside[0], outside[1], outside[2]], [26, 28, 32]);

    // Shifted sphere: analytic 2D IoU of two circles r=10 offset 2 mm.
    let g2 = sphere(Vec3::new(2.0, 0.0, 0.0), 10.0);
    let m2 = silhouette_metrics(&g2, &ref_img);
    let d = 2.0f32;
    let r = 10.0f32;
    let lens = 2.0 * r * r * (d / (2.0 * r)).acos() - 0.5 * d * (4.0 * r * r - d * d).sqrt();
    let iou_exact = lens / (2.0 * std::f32::consts::PI * r * r - lens);
    assert!(
        (m2.iou - iou_exact).abs() < 0.03,
        "shifted iou {} vs analytic {iou_exact}",
        m2.iou
    );
    assert!(
        m2.chamfer_mm > 0.3 && m2.chamfer_mm < 2.0,
        "shifted chamfer {}",
        m2.chamfer_mm
    );

    // Empty grid: empty silhouette.
    let empty = Grid::new(0.25, 4.0);
    let me = silhouette_metrics(&empty, &ref_img);
    assert_eq!(me.iou, 0.0);
    assert!(me.mask.data.iter().all(|&b| !b));

    // A uniform image has no silhouette.
    let flat = image::RgbImage::from_pixel(16, 16, image::Rgb([255, 255, 255]));
    let err =
        sculpt_refs::extract_mask_from_image(&image::DynamicImage::ImageRgb8(flat)).unwrap_err();
    assert!(matches!(err, sculpt_refs::RefError::EmptyMask(_)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn silhouette_mask_is_centred_on_the_field_lattice_on_a_coarse_grid() {
    // h = 2 mm on a 1 mm/px reference: a sphere centred at the origin must stay centred in the
    // image (the projection used to place cells at (c + 0.5) * h, shifting the mask by half a cell).
    let mut g = Grid::new(2.0, 4.0);
    g.add_primitive(&Primitive::sphere(Vec3::ZERO, 20.0));
    let rect = WorldRect {
        origin: Vec3::new(-32.0, 0.0, 32.0),
        u_mm: Vec3::new(64.0, 0.0, 0.0),
        v_mm: Vec3::new(0.0, 0.0, -64.0),
    };
    let ref_img = ref_image(1, "front", rect, Mask::filled(64, 64, false));
    let model = model_mask(&g, &ref_img, 1);
    let [x0, y0, x1, y1] = model.bbox().expect("non-empty silhouette");
    // Inside lattice points reach ±18 mm (±10 are on the surface, phi == 0) and every cell is a
    // cube of edge h = 2 mm, so the footprint spans ±19 mm → pixel centres 0.5..63.5 → cols 13..=50.
    assert_eq!((x0, x1), (13, 50), "x bbox must be centred on the sphere");
    assert_eq!((y0, y1), (13, 50), "y bbox must be centred on the sphere");
    // Mirror-symmetric about the image centre.
    for y in 0..64 {
        for x in 0..64 {
            assert_eq!(
                model.get(x, y),
                model.get(63 - x, y),
                "asymmetric at ({x},{y})"
            );
        }
    }
}

#[test]
fn landmarks_two_views_intersect_and_single_view_hits_surface() {
    let g = sphere(Vec3::ZERO, 10.0);
    let empty = Mask::filled(60, 60, false);
    let mut store = RefStore::new();
    let front_id = store.add("front", front_rect(), "front.png", empty.clone());
    let side_id = store.add("side", side_rect(), "side.png", empty);
    assert_eq!((front_id, side_id), (1, 2));
    assert_eq!(store.len(), 2);
    assert!(store.by_view("side").is_some());
    assert!(store.get(99).is_none());

    // World point P = (12, 0, 0): on the +X axis, 2 mm outside the sphere.
    let p = Vec3::new(12.0, 0.0, 0.0);
    let front = store.get(front_id).unwrap().clone();
    assert!(
        (front.pixel_to_world(54.0, 30.0) - p).length() < 1e-4,
        "front pixel (54, 30) is P"
    );
    let fp = front.world_to_pixel(p).unwrap();
    assert!(
        (fp[0] - 54.0).abs() < 1e-4 && (fp[1] - 30.0).abs() < 1e-4,
        "front pixel {fp:?}"
    );
    let side = store.get(side_id).unwrap().clone();
    let sp = side.world_to_pixel(p).unwrap();
    assert!(
        (sp[0] - 30.0).abs() < 1e-4 && (sp[1] - 30.0).abs() < 1e-4,
        "side pixel {sp:?}"
    );

    // Both views: the two viewing lines intersect exactly at P.
    store
        .set_landmark(front_id, Landmark::new("probe", fp))
        .unwrap();
    store
        .set_landmark(side_id, Landmark::new("probe", sp))
        .unwrap();
    let target = landmark_target(&store, &g, "probe").unwrap();
    assert!((target - p).length() < 1e-3, "two-view target {target:?}");

    // Error = distance from P to the sphere surface = 2 mm.
    let errs = landmark_errors(&store, &g, None);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].name, "probe");
    assert!(
        (errs[0].error_mm - 2.0).abs() < 0.08,
        "error {}",
        errs[0].error_mm
    );
    assert!(p95(&errs) > 1.9);

    // Single view: the target lies on the surface visible from the +normal
    // side of the front view (normal is -Z, so the visible point is (0,0,-10)).
    store
        .set_landmark(front_id, Landmark::new("front_only", [30.0, 50.0]))
        .unwrap();
    let t = landmark_target(&store, &g, "front_only").unwrap();
    assert!(
        (t - Vec3::new(0.0, 0.0, -10.0)).length() < 0.15,
        "single-view target {t:?}"
    );
    let only = vec!["probe".to_string()];
    let errs = landmark_errors(&store, &g, Some(&only));
    assert_eq!(errs.len(), 1);
    let both = landmark_errors(&store, &g, None);
    assert_eq!(both.len(), 2);
    let f = both.iter().find(|e| e.name == "front_only").unwrap();
    assert!(
        f.error_mm < 0.1,
        "single-view landmark must sit on the surface: {}",
        f.error_mm
    );
    assert!(p95(&both) > 1.9, "p95 takes the upper tail");

    // After inflating the +X side by 2 mm the probe error drops.
    let mut g2 = g.clone();
    g2.inflate(
        &sculpt_sdf::Selector::Sphere {
            center: Vec3::new(10.0, 0.0, 0.0),
            radius: 2.5,
        },
        2.0,
        0.0,
    )
    .unwrap();
    let errs = landmark_errors(&store, &g2, Some(&only));
    assert!(
        errs[0].error_mm < 0.6,
        "inflated +X must reduce the landmark error, got {}",
        errs[0].error_mm
    );

    // world_to_pixel / pixel_to_world are inverse of each other on the plane.
    let q = Vec3::new(-3.0, 0.0, 4.0);
    let px = front.world_to_pixel(q).unwrap();
    assert!((front.pixel_to_world(px[0], px[1]) - q).length() < 1e-4);

    // Unknown landmark name yields an empty error list.
    assert!(landmark_errors(&store, &g, Some(&["missing".to_string()])).is_empty());
    assert!(landmark_target(&store, &g, "missing").is_none());
}

#[test]
fn region_landmarks_measure_anchor_offset() {
    // Body sphere r=8 at the origin plus a separate ear sphere r=3.5 at (11.5, 0, 0),
    // the ear region is the sphere around the ear centre minus the body side.
    let mut g = sphere(Vec3::ZERO, 8.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(11.5, 0.0, 0.0), 3.5));
    g.assign_region(
        &Selector::Sphere {
            center: Vec3::new(11.5, 0.0, 0.0),
            radius: 3.2,
        },
        "ear",
        None,
    )
    .unwrap();

    // Region anchors: centroid ~ sphere centre, extreme along +X ~ ear tip.
    let centroid = region_anchor(&g, "ear", LandmarkAnchor::Centroid, None).unwrap();
    assert!(
        (centroid - Vec3::new(11.5, 0.0, 0.0)).length() < 0.25,
        "ear centroid {centroid:?}"
    );
    let tip = region_anchor(&g, "ear", LandmarkAnchor::Extreme, Some(Vec3::X)).unwrap();
    assert!(
        tip.x > 13.9 && tip.x < 14.9 && tip.y.abs() < 0.2 && tip.z.abs() < 0.2,
        "ear tip {tip:?}"
    );
    assert!(region_anchor(&g, "ear", LandmarkAnchor::Extreme, None).is_none());
    assert!(region_anchor(&g, "ear", LandmarkAnchor::Extreme, Some(Vec3::ZERO)).is_none());
    assert!(region_anchor(&g, "missing", LandmarkAnchor::Centroid, None).is_none());
    let body_centroid = region_anchor(&g, "body", LandmarkAnchor::Centroid, None).unwrap();
    assert!(body_centroid.x < 3.0, "body centroid {body_centroid:?}");

    // Front view: plane z = 0, 0.5 mm/px. The centroid has z = 0, so its pixel
    // line passes through it: the error must be ~0.
    let mut store = RefStore::new();
    store.add(
        "front",
        front_rect(),
        "front.png",
        Mask::filled(60, 60, false),
    );
    let front = store.get(1).unwrap().clone();
    let cp = front.world_to_pixel(centroid).unwrap();
    store
        .set_landmark(
            1,
            Landmark::on_region("ear_c", cp, "ear", LandmarkAnchor::Centroid, None),
        )
        .unwrap();

    // Tip landmark with an extreme anchor: pixel = projection of the tip.
    let tp = front.world_to_pixel(tip).unwrap();
    store
        .set_landmark(
            1,
            Landmark::on_region("ear_tip", tp, "ear", LandmarkAnchor::Extreme, Some(Vec3::X)),
        )
        .unwrap();

    let errs = landmark_errors(&store, &g, None);
    assert_eq!(errs.len(), 2, "{errs:?}");
    for e in &errs {
        assert_eq!(e.region.as_deref(), Some("ear"));
        assert!(e.anchor.is_some());
        assert!(e.error_mm < 0.2, "{} error {}", e.name, e.error_mm);
    }
    // Two-view? No: single view, target is the nearest point on the pixel line.
    let ec = errs.iter().find(|e| e.name == "ear_c").unwrap();
    assert!((ec.target - centroid).length() < 0.05);

    // Shift the centroid pixel by 6 px along u (3 mm) and 4 px along v (2 mm):
    // the error is the in-plane offset, sqrt(3^2 + 2^2) = 3.606 mm.
    store
        .set_landmark(
            1,
            Landmark::on_region(
                "ear_c",
                [cp[0] + 6.0, cp[1] + 4.0],
                "ear",
                LandmarkAnchor::Centroid,
                None,
            ),
        )
        .unwrap();
    let errs = landmark_errors(&store, &g, Some(&["ear_c".to_string()]));
    let want = (3.0f32 * 3.0 + 2.0 * 2.0).sqrt();
    assert!(
        (errs[0].error_mm - want).abs() < 0.2,
        "offset error {} vs {want}",
        errs[0].error_mm
    );

    // Second view (plane x = 0): with both views the target is triangulated;
    // the error is the 3D distance from the anchor to the triangulated point.
    store.add("side", side_rect(), "side.png", Mask::filled(60, 60, false));
    let side = store.get(2).unwrap().clone();
    let sp = side.world_to_pixel(centroid).unwrap();
    // Restore the exact front pixel and add the exact side pixel: error ~ 0.
    store
        .set_landmark(
            1,
            Landmark::on_region("ear_c", cp, "ear", LandmarkAnchor::Centroid, None),
        )
        .unwrap();
    store
        .set_landmark(
            2,
            Landmark::on_region("ear_c", sp, "ear", LandmarkAnchor::Centroid, None),
        )
        .unwrap();
    let errs = landmark_errors(&store, &g, Some(&["ear_c".to_string()]));
    assert!(
        errs[0].error_mm < 0.15,
        "two-view error {}",
        errs[0].error_mm
    );
    assert!(
        (errs[0].target - centroid).length() < 0.15,
        "triangulated target {:?}",
        errs[0].target
    );
    // Move the front pixel 6 px (3 mm along X): the triangulated target moves 3 mm in X.
    store
        .set_landmark(
            1,
            Landmark::on_region(
                "ear_c",
                [cp[0] + 6.0, cp[1]],
                "ear",
                LandmarkAnchor::Centroid,
                None,
            ),
        )
        .unwrap();
    let errs = landmark_errors(&store, &g, Some(&["ear_c".to_string()]));
    assert!(
        (errs[0].error_mm - 3.0).abs() < 0.2,
        "two-view offset error {}",
        errs[0].error_mm
    );

    // A region landmark whose region does not exist on the model is skipped.
    store
        .set_landmark(
            1,
            Landmark::on_region(
                "ghost",
                cp,
                "no_such_region",
                LandmarkAnchor::Centroid,
                None,
            ),
        )
        .unwrap();
    assert!(landmark_errors(&store, &g, Some(&["ghost".to_string()])).is_empty());
}

#[test]
fn region_mask_metrics_and_feature_masks() {
    // Body sphere r=8 at the origin plus a separate ear sphere r=3.5 at (11.5, 0, 0).
    let mut g = sphere(Vec3::ZERO, 8.0);
    g.add_primitive(&Primitive::sphere(Vec3::new(11.5, 0.0, 0.0), 3.5));
    g.assign_region(
        &Selector::Sphere {
            center: Vec3::new(11.5, 0.0, 0.0),
            radius: 3.45,
        },
        "ear",
        None,
    )
    .unwrap();

    let mut r = ref_image(1, "front", front_rect(), Mask::filled(60, 60, false));
    r.mask = model_mask(&g, &r, 1);

    // No feature mask yet: metrics unavailable, model mask still available.
    assert!(region_model_mask(&g, &r, "ear", 1).is_some());
    assert!(region_mask_metrics(&g, &r, "ear", 1).is_none());
    assert!(region_model_mask(&g, &r, "nope", 1).is_none());

    // Hand-built feature mask: a circle of radius 3.45 mm around (11.5, 0) in
    // the front rect (60x60 px, 0.5 mm/px, u = +X, v = -Z).
    let disc = |cx: f32, radius: f32| -> Mask {
        let mut m = Mask::filled(60, 60, false);
        for py in 0..60 {
            for px in 0..60 {
                let wx = -15.0 + (px as f32 + 0.5) * 0.5;
                let wz = 15.0 - (py as f32 + 0.5) * 0.5;
                if ((wx - cx).powi(2) + wz * wz).sqrt() <= radius {
                    m.set(px, py, true);
                }
            }
        }
        m
    };
    let ear_mask = disc(11.5, 3.45);
    let ear_count = ear_mask.count();
    r.feature_masks.push(FeatureMask {
        name: "ear".to_string(),
        mask: ear_mask.clone(),
    });
    let m = region_mask_metrics(&g, &r, "ear", 1).unwrap();
    assert_eq!((m.width, m.height), (60, 60));
    assert_eq!(m.target.count(), ear_count);
    assert!(
        m.iou > 0.9 && m.iou <= 1.0,
        "ear mask IoU {} (model {} px, ref {} px)",
        m.iou,
        m.model.count(),
        m.target.count()
    );
    assert!(m.chamfer_mm < 0.6, "ear chamfer {}", m.chamfer_mm);
    assert!(
        m.model_frac > 0.02 && m.model_frac < 0.15,
        "model frac {}",
        m.model_frac
    );
    assert!((m.ref_frac - ear_count as f32 / 3600.0).abs() < 1e-6);

    // The body region is a completely different mask: low IoU against the ear disc.
    r.feature_masks.push(FeatureMask {
        name: "body".to_string(),
        mask: ear_mask.clone(),
    });
    let mb = region_mask_metrics(&g, &r, "body", 1).unwrap();
    assert!(mb.iou < 0.3, "body vs ear disc IoU {}", mb.iou);
    assert!(
        mb.model.count() > 2 * m.model.count(),
        "body is much larger than the ear"
    );

    // Downsampled by 2: same picture at 30x30.
    let md = region_mask_metrics(&g, &r, "ear", 2).unwrap();
    assert_eq!((md.width, md.height), (30, 30));
    assert!(md.iou > 0.85, "downsampled ear IoU {}", md.iou);

    // Shifted feature mask (2 mm in X): IoU follows the analytic two-circle lens.
    *r.feature_masks
        .iter_mut()
        .find(|f| f.name == "ear")
        .unwrap() = FeatureMask {
        name: "ear".to_string(),
        mask: disc(9.5, 3.45),
    };
    let ms = region_mask_metrics(&g, &r, "ear", 1).unwrap();
    let (rr, d) = (3.45f32, 2.0f32);
    let lens = 2.0 * rr * rr * (d / (2.0 * rr)).acos() - 0.5 * d * (4.0 * rr * rr - d * d).sqrt();
    let iou_exact = lens / (2.0 * std::f32::consts::PI * rr * rr - lens);
    assert!(
        (ms.iou - iou_exact).abs() < 0.06,
        "shifted mask IoU {} vs analytic {iou_exact}",
        ms.iou
    );
    println!(
        "model ear iou {} chamfer {}; shifted iou {} (analytic {iou_exact}); body iou {}",
        m.iou, m.chamfer_mm, ms.iou, mb.iou
    );
}

#[test]
fn projected_colour_samples_rgb_inside_mask() {
    // 60x60 front view (0.5 mm/px); RGB pixels encode their own coordinates.
    let mut r = ref_image(1, "front", front_rect(), Mask::filled(60, 60, true));
    let mut rgb = vec![0u8; 60 * 60 * 3];
    for py in 0..60 {
        for px in 0..60 {
            let i = (py * 60 + px) * 3;
            rgb[i] = (px * 4) as u8;
            rgb[i + 1] = (py * 4) as u8;
            rgb[i + 2] = 100;
        }
    }
    // World point at pixel (10, 20): (-15 + 10 * 0.5, 0, 15 - 20 * 0.5) = (-10, 0, 5).
    let p = Vec3::new(-10.0, 0.0, 5.0);
    assert!(
        projected_colour(&r, p).is_none(),
        "no RGB pixels stored yet"
    );
    r.rgb = Some(rgb);
    let c = projected_colour(&r, p).unwrap();
    // Bilinear sample between pixels (9, 19), (10, 19), (9, 20), (10, 20).
    assert!((34..=46).contains(&(c[0] as i32)), "red channel {}", c[0]);
    assert!((74..=86).contains(&(c[1] as i32)), "green channel {}", c[1]);
    assert_eq!(c[2], 100);
    // Outside the silhouette mask: no colour.
    r.mask.set(10, 20, false);
    assert!(projected_colour(&r, p).is_none());
    // Outside the image: no colour.
    r.mask.set(10, 20, true);
    assert!(projected_colour(&r, Vec3::new(100.0, 0.0, 0.0)).is_none());
}

#[test]
fn shading_report_grid_and_gradient() {
    // 24x16 image, all pixels selected, horizontal luminance ramp 20 -> 220.
    let (w, h) = (24usize, 16usize);
    let mut r = ref_image(1, "front", front_rect(), Mask::filled(w, h, true));
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let v = (20.0 + 200.0 * x as f32 / (w - 1) as f32).round() as u8;
            let i = (y * w + x) * 3;
            rgb[i] = v;
            rgb[i + 1] = v;
            rgb[i + 2] = v;
        }
    }
    let full = r.mask.clone();
    // No RGB pixels stored -> None.
    assert!(shading_report(&r, &full, 8).is_none());
    r.rgb = Some(rgb);
    let rep = shading_report(&r, &full, 8).unwrap();
    assert_eq!((rep.cols, rep.rows), (8, 5)); // rows = round(16 * 8 / 24) = 5
    assert_eq!(rep.roi_px, [0, 0, 24, 16]);
    assert_eq!(rep.pixels, 24 * 16);
    let mid = rep.grid[2].as_bytes().to_vec();
    assert_eq!(mid.len(), 8);
    for i in 1..8 {
        assert!(
            mid[i] > mid[i - 1],
            "row must brighten left to right: {}",
            rep.grid[2]
        );
    }
    assert_eq!(mid[0], b'0');
    assert_eq!(mid[7], b'9');
    assert!(rep.contrast > 0.6, "contrast {}", rep.contrast);
    assert!(rep.grad_mean > 3.0, "grad {}", rep.grad_mean);
    // Brightness grows towards +x (image right): direction ~ 0 degrees.
    assert!(
        rep.bright_dir_deg < 5.0 || rep.bright_dir_deg > 355.0,
        "dir {}",
        rep.bright_dir_deg
    );

    // Left half only: darker, smaller ROI, half the pixels.
    let mut left = Mask::filled(w, h, false);
    for y in 0..h {
        for x in 0..w / 2 {
            left.set(x, y, true);
        }
    }
    let rl = shading_report(&r, &left, 8).unwrap();
    assert_eq!(rl.roi_px, [0, 0, 12, 16]);
    assert_eq!(rl.pixels, 12 * 16);
    assert!(rl.luma_max < 130.0, "left half max {}", rl.luma_max);
    // Empty selection -> None.
    assert!(shading_report(&r, &Mask::filled(w, h, false), 8).is_none());
}
