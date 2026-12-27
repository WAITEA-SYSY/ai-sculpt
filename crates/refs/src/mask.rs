//! Silhouette masks: extraction from reference images, PNG output, IoU and
//! contour chamfer distance.

use std::path::Path;

use crate::RefError;

/// Binary mask, row-major, `true` = foreground (object).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<bool>,
}

impl Mask {
    pub fn new(width: usize, height: usize, data: Vec<bool>) -> Self {
        assert_eq!(data.len(), width * height, "mask size mismatch");
        Self {
            width,
            height,
            data,
        }
    }

    pub fn filled(width: usize, height: usize, value: bool) -> Self {
        Self {
            width,
            height,
            data: vec![value; width * height],
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[x + y * self.width]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: bool) {
        self.data[x + y * self.width] = v;
    }

    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&b| b).count()
    }

    /// Inclusive pixel bounding box `[x0, y0, x1, y1]` of foreground pixels.
    pub fn bbox(&self) -> Option<[usize; 4]> {
        let mut x0 = usize::MAX;
        let mut y0 = usize::MAX;
        let mut x1 = 0usize;
        let mut y1 = 0usize;
        let mut any = false;
        for y in 0..self.height {
            for x in 0..self.width {
                if self.get(x, y) {
                    any = true;
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        if any { Some([x0, y0, x1, y1]) } else { None }
    }
}

/// Statistics of a reference silhouette.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskStats {
    pub width: usize,
    pub height: usize,
    pub foreground_frac: f32,
    pub bbox_px: Option<[usize; 4]>,
}

impl MaskStats {
    pub fn of(mask: &Mask) -> Self {
        let n = (mask.width * mask.height).max(1);
        Self {
            width: mask.width,
            height: mask.height,
            foreground_frac: mask.count() as f32 / n as f32,
            bbox_px: mask.bbox(),
        }
    }
}

fn luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
}

/// Extracts the foreground silhouette from a decoded image.
///
/// * If the image has transparency (some alpha < 128 and some >= 128), the
///   alpha channel is the mask.
/// * Otherwise the background is estimated as the median luminance of the
///   border pixels and every pixel that differs from it by more than 7% of the
///   full range is foreground (works for clay on white, black on white,
///   white on black, ...).
pub fn extract_mask_from_image(img: &image::DynamicImage) -> Result<Mask, RefError> {
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    if w == 0 || h == 0 {
        return Err(RefError::EmptyMask("изображение пустое".into()));
    }
    let has_alpha = rgba.pixels().any(|p| p[3] < 128) && rgba.pixels().any(|p| p[3] >= 128);
    let mut data = vec![false; w * h];
    if has_alpha {
        for (i, p) in rgba.pixels().enumerate() {
            data[i] = p[3] >= 128;
        }
    } else {
        // Background = median luminance of the 2-pixel border ring.
        let mut border: Vec<f32> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let ring = x < 2 || y < 2 || x + 2 >= w || y + 2 >= h;
                if ring {
                    let p = rgba.get_pixel(x as u32, y as u32);
                    border.push(luma(p[0], p[1], p[2]));
                }
            }
        }
        border.sort_by(f32::total_cmp);
        let bg = border[border.len() / 2];
        let thr = 0.07 * 255.0;
        for (i, p) in rgba.pixels().enumerate() {
            data[i] = (luma(p[0], p[1], p[2]) - bg).abs() > thr;
        }
    }
    let mask = Mask::new(w, h, data);
    let n = mask.count();
    if n == 0 {
        return Err(RefError::EmptyMask(
            "силуэт не найден: объект и фон не различаются".into(),
        ));
    }
    if n == w * h {
        return Err(RefError::EmptyMask(
            "силуэт занимает весь кадр: фон не найден".into(),
        ));
    }
    Ok(mask)
}

/// Decodes PNG/JPEG/BMP bytes (EXIF orientation applied) and downscales the
/// image so its longer side is at most `max_side` pixels (`0` = keep the
/// original size). Returns RGB8 pixels `(width, height, rgb)` and the
/// silhouette mask when the object separates from the background (`None` when
/// extraction fails, e.g. a busy photo background).
pub fn image_from_bytes(
    bytes: &[u8],
    max_side: usize,
) -> Result<(usize, usize, Vec<u8>, Option<Mask>), RefError> {
    use image::ImageDecoder as _;
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| RefError::Image(e.to_string()))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| RefError::Image(e.to_string()))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img =
        image::DynamicImage::from_decoder(decoder).map_err(|e| RefError::Image(e.to_string()))?;
    img.apply_orientation(orientation);
    if max_side > 0 && (img.width() as usize > max_side || img.height() as usize > max_side) {
        img = img.thumbnail(max_side as u32, max_side as u32);
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return Err(RefError::Image("изображение пустое".into()));
    }
    let mask = extract_mask_from_image(&img).ok();
    let rgb = img.to_rgb8().into_raw();
    Ok((w, h, rgb, mask))
}

/// Loads an image file (PNG/JPEG/BMP) and extracts its silhouette mask.
pub fn load_mask(path: &Path) -> Result<Mask, RefError> {
    let img = image::open(path)
        .map_err(|e| RefError::Image(format!("не удалось открыть {}: {e}", path.display())))?;
    extract_mask_from_image(&img)
}

/// Loads an image file as RGB8 pixels and its size `(width, height, rgb)`
/// for the textured render (projected reference colours).
pub fn load_rgb(path: &Path) -> Result<(usize, usize, Vec<u8>), RefError> {
    let img = image::open(path)
        .map_err(|e| RefError::Image(format!("не удалось открыть {}: {e}", path.display())))?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    Ok((w, h, rgb.into_raw()))
}

/// Encodes RGB8 pixels (`w * h * 3` bytes) as a PNG file.
pub fn encode_rgb_png(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut bytes, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(rgb).expect("png data");
    }
    bytes
}

/// Renders a mask as a preview PNG: clay foreground on a dark background.
pub fn mask_to_png(mask: &Mask) -> Vec<u8> {
    let mut rgb = vec![0u8; mask.width * mask.height * 3];
    for (i, &inside) in mask.data.iter().enumerate() {
        let col: [u8; 3] = if inside {
            [206, 196, 180]
        } else {
            [26, 28, 32]
        };
        rgb[i * 3..i * 3 + 3].copy_from_slice(&col);
    }
    encode_rgb_png(&rgb, mask.width, mask.height)
}

/// Renders a mask as a high-contrast reference image: black shape on white.
/// Used to synthesise reference images for tests.
pub fn mask_to_reference_png(mask: &Mask) -> Vec<u8> {
    let mut rgb = vec![0u8; mask.width * mask.height * 3];
    for (i, &inside) in mask.data.iter().enumerate() {
        let v = if inside { 0u8 } else { 255u8 };
        rgb[i * 3..i * 3 + 3].copy_from_slice(&[v, v, v]);
    }
    encode_rgb_png(&rgb, mask.width, mask.height)
}

/// Writes PNG bytes to a file.
pub fn write_png(path: &Path, bytes: &[u8]) -> Result<(), RefError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| RefError::Io(format!("каталог {}: {e}", parent.display())))?;
    }
    std::fs::write(path, bytes).map_err(|e| RefError::Io(format!("{}: {e}", path.display())))
}

/// Decodes PNG bytes back into an image (for tests).
pub fn decode_png(bytes: &[u8]) -> Result<image::RgbaImage, RefError> {
    image::load_from_memory(bytes)
        .map(|d| d.to_rgba8())
        .map_err(|e| RefError::Image(e.to_string()))
}

/// Intersection over union of two masks of the same size.
pub fn iou_masks(a: &Mask, b: &Mask) -> f32 {
    assert!(
        a.width == b.width && a.height == b.height,
        "mask size mismatch: {}x{} vs {}x{}",
        a.width,
        a.height,
        b.width,
        b.height
    );
    let mut inter = 0u64;
    let mut uni = 0u64;
    for (x, y) in a.data.iter().zip(b.data.iter()) {
        inter += (*x && *y) as u64;
        uni += (*x || *y) as u64;
    }
    if uni == 0 {
        1.0
    } else {
        inter as f32 / uni as f32
    }
}

/// Downsamples a mask by an integer `step`: a coarse pixel is foreground when
/// at least half of its `step × step` block is foreground.
pub fn downsample_mask(mask: &Mask, step: usize) -> Mask {
    if step <= 1 {
        return mask.clone();
    }
    let cw = mask.width.div_ceil(step);
    let ch = mask.height.div_ceil(step);
    let mut data = vec![false; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let mut n = 0usize;
            let mut on = 0usize;
            for y in cy * step..((cy + 1) * step).min(mask.height) {
                for x in cx * step..((cx + 1) * step).min(mask.width) {
                    n += 1;
                    on += mask.get(x, y) as usize;
                }
            }
            data[cx + cy * cw] = on * 2 >= n;
        }
    }
    Mask::new(cw, ch, data)
}

/// Boundary pixels of a mask (foreground pixels with a background 4-neighbour
/// or an image border neighbour).
pub fn boundary_pixels(mask: &Mask) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for y in 0..mask.height {
        for x in 0..mask.width {
            if !mask.get(x, y) {
                continue;
            }
            let edge = x == 0
                || y == 0
                || x + 1 == mask.width
                || y + 1 == mask.height
                || !mask.get(x - 1, y)
                || !mask.get(x + 1, y)
                || !mask.get(x, y - 1)
                || !mask.get(x, y + 1);
            if edge {
                out.push((x, y));
            }
        }
    }
    out
}

/// Symmetric mean contour distance in mm between the boundaries of two masks
/// (brute force over boundary pixels; masks are small).
pub fn chamfer_mm(a: &Mask, b: &Mask, px_mm_u: f32, px_mm_v: f32) -> f32 {
    let ba = boundary_pixels(a);
    let bb = boundary_pixels(b);
    if ba.is_empty() || bb.is_empty() {
        return 0.0;
    }
    let mean_dir = |from: &[(usize, usize)], to: &[(usize, usize)]| -> f64 {
        let mut sum = 0.0f64;
        for &(x, y) in from {
            let mut best = f64::INFINITY;
            for &(tx, ty) in to {
                let dx = (x as f64 - tx as f64) * px_mm_u as f64;
                let dy = (y as f64 - ty as f64) * px_mm_v as f64;
                let d2 = dx * dx + dy * dy;
                if d2 < best {
                    best = d2;
                }
            }
            sum += best.sqrt();
        }
        sum / from.len() as f64
    };
    let ab = mean_dir(&ba, &bb);
    let ba_ = mean_dir(&bb, &ba);
    (0.5 * (ab + ba_)) as f32
}

/// Decodes PNG bytes back into an image (same as [`decode_png`], kept for callers
/// that already hold encoded bytes).
pub fn png_from_bytes(bytes: &[u8]) -> Result<image::RgbaImage, RefError> {
    decode_png(bytes)
}
