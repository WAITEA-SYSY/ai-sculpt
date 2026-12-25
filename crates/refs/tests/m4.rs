//! M4 tests: mask extraction, silhouettes, landmarks and 3D targets.

use glam::Vec3;
use sculpt_refs::{
    Mask, RefImage, RefStore, WorldRect, decode_png, landmark_errors, landmark_target, load_mask,
    mask_to_reference_png, model_mask, p95, silhouette_metrics, write_png,
};
use sculpt_sdf::{Grid, Primitive};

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
    store.set_landmark(front_id, "probe", fp).unwrap();
    store.set_landmark(side_id, "probe", sp).unwrap();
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
        .set_landmark(front_id, "front_only", [30.0, 50.0])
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
