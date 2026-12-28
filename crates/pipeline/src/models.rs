//! Model manifest: the weight files the pipeline needs, where they live and whether they are present.
//!
//! The manifest is read from `<models_dir>/manifest.json` when it exists and falls back to the
//! built-in description of the Hunyuan3D models used by the worker.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Default portable root with the Python runtime and the HuggingFace hub cache.
pub const DEFAULT_PORT_ROOT: &str = r"D:\3D\HY3D2\Hunyuan3D2_WinPortable";
/// HuggingFace snapshot of Hunyuan3D-2.1 weights on the reference machine.
const HY3D_21_SNAPSHOT: &str =
    "models--tencent--Hunyuan3D-2.1/snapshots/0b94677654c57bb9a6b6845cd7b704ccf551d327";
/// HuggingFace snapshot of the DINOv2-giant image encoder on the reference machine.
const DINOV2_SNAPSHOT: &str =
    "models--facebook--dinov2-giant/snapshots/611a9d42f2335e0f921f1e313ad3c1b7178d206d";

fn default_true() -> bool {
    true
}

/// One weight file of a model entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelFile {
    /// Path relative to the models directory, forward slashes.
    pub path: String,
    /// Expected size in bytes (0 = not checked).
    #[serde(default)]
    pub size_bytes: u64,
    /// Optional SHA-256 hex digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// One model the pipeline can use (a group of weight files).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    /// Pipeline stage the model belongs to: `shape`, `texture`, ...
    pub stage: String,
    pub license: String,
    #[serde(default)]
    pub min_vram_mb: u32,
    /// True when the pipeline cannot run without this model.
    #[serde(default = "default_true")]
    pub required: bool,
    pub files: Vec<ModelFile>,
}

/// The manifest file (`manifest.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    #[serde(default)]
    pub models: Vec<ModelEntry>,
}

fn file(path: &str, size_bytes: u64) -> ModelFile {
    ModelFile {
        path: path.to_string(),
        size_bytes,
        sha256: None,
    }
}

fn snapshot_path(snapshot: &str, sub: &str) -> String {
    format!("{snapshot}/{sub}")
}

/// Built-in manifest: Hunyuan3D-2mv (shape, required) and Hunyuan3D-2.1 paintpbr (texture, optional).
pub fn default_manifest() -> Manifest {
    let mut paint_files = vec![
        file(
            &snapshot_path(
                HY3D_21_SNAPSHOT,
                "hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin",
            ),
            3_925_293_863,
        ),
        file(
            &snapshot_path(
                HY3D_21_SNAPSHOT,
                "hunyuan3d-paintpbr-v2-1/text_encoder/pytorch_model.bin",
            ),
            1_361_671_895,
        ),
        file(
            &snapshot_path(
                HY3D_21_SNAPSHOT,
                "hunyuan3d-paintpbr-v2-1/image_encoder/model.safetensors",
            ),
            1_264_217_240,
        ),
        file(
            &snapshot_path(
                HY3D_21_SNAPSHOT,
                "hunyuan3d-paintpbr-v2-1/vae/diffusion_pytorch_model.bin",
            ),
            334_707_217,
        ),
        file(
            &snapshot_path(HY3D_21_SNAPSHOT, "hunyuan3d-vae-v2-1/model.fp16.ckpt"),
            655_648_152,
        ),
    ];
    paint_files.push(file(
        &snapshot_path(DINOV2_SNAPSHOT, "model.safetensors"),
        4_546_005_432,
    ));
    Manifest {
        models: vec![
            ModelEntry {
                id: "hunyuan3d-2mv".into(),
                name: "Hunyuan3D-2mv (shape, 4 views)".into(),
                stage: "shape".into(),
                license: "Tencent Hunyuan3D 2.0 Community License".into(),
                min_vram_mb: 8192,
                required: true,
                files: vec![
                    file(
                        "tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv/config.yaml",
                        1_608,
                    ),
                    file(
                        "tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv/model.fp16.ckpt",
                        4_928_618_068,
                    ),
                ],
            },
            ModelEntry {
                id: "hunyuan3d-2.1-paintpbr".into(),
                name: "Hunyuan3D-2.1 paintpbr (texture)".into(),
                stage: "texture".into(),
                license: "Tencent Hunyuan3D 2.1 Community License".into(),
                min_vram_mb: 10240,
                required: false,
                files: paint_files,
            },
        ],
    }
}

/// HuggingFace cache directory: `SCULPT_MODELS_DIR` or `<hy3d_root>/HuggingFaceHub`.
pub fn models_dir(hy3d_root: &Path) -> PathBuf {
    match std::env::var_os("SCULPT_MODELS_DIR") {
        Some(v) => PathBuf::from(v),
        None => hy3d_root.join("HuggingFaceHub"),
    }
}

/// Reads `<models_dir>/manifest.json` when valid, otherwise returns the built-in manifest.
pub fn load_manifest(models_dir: &Path) -> Manifest {
    let p = models_dir.join("manifest.json");
    if let Ok(s) = fs::read_to_string(&p)
        && let Ok(m) = serde_json::from_str::<Manifest>(&s)
        && !m.models.is_empty()
    {
        return m;
    }
    default_manifest()
}

/// Status of one weight file on disk.
#[derive(Clone, Debug, Serialize)]
pub struct FileStatus {
    pub path: String,
    pub exists: bool,
    pub size_bytes: u64,
    pub expected_bytes: u64,
    pub size_ok: bool,
}

/// Status of one model on disk.
#[derive(Clone, Debug, Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub name: String,
    pub stage: String,
    pub license: String,
    pub min_vram_mb: u32,
    pub required: bool,
    /// All files present with the expected size.
    pub present: bool,
    pub bytes: u64,
    pub total_bytes: u64,
    pub missing: Vec<String>,
    pub files: Vec<FileStatus>,
}

/// Checks every manifest entry against the files under `models_dir`.
pub fn status(models_dir: &Path) -> Vec<ModelStatus> {
    let manifest = load_manifest(models_dir);
    manifest
        .models
        .iter()
        .map(|m| {
            let mut files = Vec::new();
            let mut bytes = 0u64;
            let mut total = 0u64;
            let mut missing = Vec::new();
            let mut all_ok = true;
            for f in &m.files {
                let p = models_dir.join(&f.path);
                let meta = fs::metadata(&p).ok();
                let exists = meta.as_ref().is_some_and(|x| x.is_file());
                let size = meta.map(|x| x.len()).unwrap_or(0);
                let size_ok = exists && (f.size_bytes == 0 || size == f.size_bytes);
                if exists {
                    bytes += size;
                } else {
                    missing.push(f.path.clone());
                }
                all_ok &= size_ok;
                total += f.size_bytes.max(size);
                files.push(FileStatus {
                    path: f.path.clone(),
                    exists,
                    size_bytes: size,
                    expected_bytes: f.size_bytes,
                    size_ok,
                });
            }
            ModelStatus {
                id: m.id.clone(),
                name: m.name.clone(),
                stage: m.stage.clone(),
                license: m.license.clone(),
                min_vram_mb: m.min_vram_mb,
                required: m.required,
                present: all_ok,
                bytes,
                total_bytes: total,
                missing,
                files,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_manifest_has_the_shape_model_and_paint_model() {
        let m = default_manifest();
        let shape = m
            .models
            .iter()
            .find(|x| x.id == "hunyuan3d-2mv")
            .expect("shape model");
        assert!(shape.required);
        assert_eq!(shape.stage, "shape");
        assert!(
            shape
                .files
                .iter()
                .any(|f| f.path.ends_with("model.fp16.ckpt"))
        );
        let paint = m
            .models
            .iter()
            .find(|x| x.id == "hunyuan3d-2.1-paintpbr")
            .expect("paint model");
        assert!(!paint.required);
    }

    #[test]
    fn status_reports_missing_files_in_an_empty_directory() {
        let dir =
            std::env::temp_dir().join(format!("sculpt_pipeline_models_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let st = status(&dir);
        assert_eq!(st.len(), default_manifest().models.len());
        assert!(st.iter().all(|m| !m.present));
        let shape = st.iter().find(|m| m.id == "hunyuan3d-2mv").unwrap();
        assert_eq!(shape.missing.len(), 2);
        assert_eq!(shape.bytes, 0);
        assert!(shape.total_bytes >= shape.files.iter().map(|f| f.expected_bytes).sum::<u64>());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_override_is_read_from_json() {
        let dir =
            std::env::temp_dir().join(format!("sculpt_pipeline_manifest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("data.bin"), b"12345678").unwrap();
        let manifest = Manifest {
            models: vec![ModelEntry {
                id: "toy".into(),
                name: "Toy".into(),
                stage: "shape".into(),
                license: "MIT".into(),
                min_vram_mb: 0,
                required: true,
                files: vec![ModelFile {
                    path: "data.bin".into(),
                    size_bytes: 8,
                    sha256: None,
                }],
            }],
        };
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        let st = status(&dir);
        assert_eq!(st.len(), 1);
        assert!(st[0].present);
        assert_eq!(st[0].bytes, 8);
        // wrong expected size -> not present
        fs::write(dir.join("data.bin"), b"1234").unwrap();
        let st = status(&dir);
        assert!(!st[0].present);
        assert!(!st[0].files[0].size_ok);
        let _ = fs::remove_dir_all(&dir);
    }
}
