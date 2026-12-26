//! Versioned Model Catalog & Local Disk Cache with SHA-256 verification for HarmoChrono Studio Desktop.
//!
//! Includes both:
//!   - Native low-latency 10 ms (`B1`) models (50.0 ms @ 16 kHz, 52.67 ms @ 48 kHz) — ideal for live Mic -> Virtual Mic
//!   - Studio `B4` / `B8` models (exact SHA-256 catalog parity with `chrome_extension/models/model_registry.js`)
//!   - `CAM++` 16 kHz 192-dim speaker encoder for Voice Lock

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::io::AsyncWriteExt;

pub const HF_REPO: &str = "VoVanPhuc/HarmoChrono";
pub const HF_REVISION: &str = "56cf885996d29225df2b32ec8c1c0933cf729915";
pub const HF_BASE: &str =
    "https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/56cf885996d29225df2b32ec8c1c0933cf729915";

pub const CAMPP_ENCODER_ID: &str = "campp_192";
pub const CAMPP_ENCODER_NAME: &str = "3D-Speaker CAM++ 16k Encoder (Apache-2.0)";
pub const CAMPP_ENCODER_URL: &str = "https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/56cf885996d29225df2b32ec8c1c0933cf729915/speakers/campp_192.onnx";
pub const CAMPP_ENCODER_SHA256: &str =
    "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b";
pub const CAMPP_ENCODER_SIZE_MB: f64 = 27.0;

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("Unknown model ID: {0}")]
    UnknownModel(String),
    #[error("No download URL available for model {0} ({1})")]
    NoDownloadUrl(String, String),
    #[error("HTTP download failed with status {0}")]
    HttpStatus(u16),
    #[error("Network error: {0}")]
    Network(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SHA-256 checksum mismatch for {id}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        id: String,
        expected: String,
        actual: String,
    },
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VariantSpec {
    pub precision: String, // "int8" | "fp16" | "fp32" | "block64_fp16"
    pub file_name: String,
    pub url: String,
    pub approx_size_mb: f64,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCatalogEntry {
    pub id: String,
    pub mode: String, // "voice_clean" | "music_sep" | "voice_lock"
    pub name: String,
    pub short_name: String,
    pub kind: String, // "se" | "sep" | "tse"
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    pub n_bands: usize,
    pub lookahead_frames: usize,
    pub block_frames: usize,
    pub algorithmic_delay_ms: f64,
    pub recommended: bool,
    pub requires_speaker_encoder: bool,
    pub variants: HashMap<String, VariantSpec>,
}

impl ModelCatalogEntry {
    /// Pick the fastest compatible variant for a given backend preference.
    /// Per `harmochrono/runtime.py:173-175`, CPU runs fastest with INT8 SIMD,
    /// whereas GPU (DirectML/CUDA) runs fastest with FP16/FP32.
    pub fn pick_variant(&self, prefer_gpu: bool, prefer_fp16: bool) -> Option<&VariantSpec> {
        if !prefer_gpu {
            if let Some(v) = self.variants.get("int8") {
                return Some(v);
            }
        }
        if prefer_fp16 {
            if let Some(v) = self.variants.get("fp16") {
                return Some(v);
            }
        }
        self.variants
            .get("fp32")
            .or_else(|| self.variants.get("fp16"))
            .or_else(|| self.variants.get("int8"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CachedModelRecord {
    pub id: String,
    pub file_name: String,
    pub local_path: String,
    pub precision: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub saved_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub model_id: String,
    pub loaded: u64,
    pub total: u64,
    pub pct: u8,
}

fn variant(
    precision: &str,
    rel_path: &str,
    approx_size_mb: f64,
    sha256: Option<&str>,
) -> (String, VariantSpec) {
    let file_name = rel_path
        .rsplit('/')
        .next()
        .unwrap_or(rel_path)
        .to_string();
    (
        precision.to_string(),
        VariantSpec {
            precision: precision.to_string(),
            file_name,
            url: format!("{HF_BASE}/{rel_path}"),
            approx_size_mb,
            sha256: sha256.map(|s| s.to_string()),
        },
    )
}

/// Complete desktop model catalog: Native Low-Latency 10ms B1 models + Studio B4/B8 models.
pub fn model_catalog() -> Vec<ModelCatalogEntry> {
    vec![
        // --- Voice Clean: Native 10ms B1 (Lowest Latency for Live Mic -> Virtual Mic) ---
        ModelCatalogEntry {
            id: "se_base_16k_b1".into(),
            mode: "voice_clean".into(),
            name: "Voice Clean 16k Native (10ms Low-Latency · B1)".into(),
            short_name: "Base 16k · 10ms".into(),
            kind: "se".into(),
            sample_rate: 16_000,
            n_fft: 640,
            hop: 160,
            n_bands: 30,
            lookahead_frames: 2,
            block_frames: 1,
            algorithmic_delay_ms: 50.0,
            recommended: true,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant("int8", "base_16k/model_int8.onnx", 13.2, None),
                variant("fp16", "base_16k/model_fp16.onnx", 23.0, None),
                variant("fp32", "base_16k/model.onnx", 45.8, None),
            ]),
        },
        ModelCatalogEntry {
            id: "se_base_48k_b1".into(),
            mode: "voice_clean".into(),
            name: "Heavy SE 48k Studio Native (10ms · B1)".into(),
            short_name: "SE Base 48k · 10ms".into(),
            kind: "se".into(),
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_bands: 46,
            lookahead_frames: 2,
            block_frames: 1,
            algorithmic_delay_ms: 52.67,
            recommended: false,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant("int8", "se_base_48k/model_int8.onnx", 15.6, None),
                variant("fp16", "se_base_48k/model_fp16.onnx", 25.5, None),
                variant("fp32", "se_base_48k/model.onnx", 50.8, None),
            ]),
        },
        ModelCatalogEntry {
            id: "pro_48k_b1".into(),
            mode: "voice_clean".into(),
            name: "Voice Clean Pro 48k Native (10ms · B1)".into(),
            short_name: "Pro 48k · 10ms".into(),
            kind: "se".into(),
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_bands: 46,
            lookahead_frames: 2,
            block_frames: 1,
            algorithmic_delay_ms: 52.67,
            recommended: false,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant("int8", "pro/model_int8.onnx", 27.6, None),
                variant("fp16", "pro/model_fp16.onnx", 45.8, None),
                variant("fp32", "pro/model.onnx", 91.5, None),
            ]),
        },
        ModelCatalogEntry {
            id: "se_pro_48k_b1".into(),
            mode: "voice_clean".into(),
            name: "Heavy SE Pro 48k Native (10ms · B1)".into(),
            short_name: "SE Pro 48k · 10ms".into(),
            kind: "se".into(),
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_bands: 46,
            lookahead_frames: 2,
            block_frames: 1,
            algorithmic_delay_ms: 52.67,
            recommended: false,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant("int8", "se_pro_48k/model_int8.onnx", 27.6, None),
                variant("fp16", "se_pro_48k/model_fp16.onnx", 45.8, None),
                variant("fp32", "se_pro_48k/model.onnx", 91.5, None),
            ]),
        },
        // --- Voice Clean: Studio B4/B8 GPU Graphs (with exact SHA-256) ---
        ModelCatalogEntry {
            id: "se_base_16k_b4".into(),
            mode: "voice_clean".into(),
            name: "Voice Clean 16k GPU Batch (B4)".into(),
            short_name: "Base 16k · B4".into(),
            kind: "se".into(),
            sample_rate: 16_000,
            n_fft: 640,
            hop: 160,
            n_bands: 30,
            lookahead_frames: 2,
            block_frames: 4,
            algorithmic_delay_ms: 80.0,
            recommended: false,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant(
                    "fp16",
                    "base_16k/model_wgpu_b4_fp16.onnx",
                    23.1,
                    Some("e1383eb899c4dafbaf34567171934e5ac1b7ef8c9d554105500bde61b7e8c68a"),
                ),
                variant(
                    "fp32",
                    "base_16k/model_wgpu_b4_fp32.onnx",
                    44.3,
                    Some("d71d901dfc1505bedad963767b4cf2cc738a0cd6dc6473c60812f31724111330"),
                ),
            ]),
        },
        ModelCatalogEntry {
            id: "se_base_48k_b8".into(),
            mode: "voice_clean".into(),
            name: "Heavy SE 48k GPU Batch (B8)".into(),
            short_name: "SE Base 48k · B8".into(),
            kind: "se".into(),
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_bands: 46,
            lookahead_frames: 2,
            block_frames: 8,
            algorithmic_delay_ms: 122.67,
            recommended: false,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant(
                    "fp16",
                    "se_base_48k/model_wgpu_b8_fp16.onnx",
                    25.6,
                    Some("b6b27fbbe4c9bfcc2aedcfa0840cfe9fc9007b0e9bd1117ba65338f15ef5b6f0"),
                ),
                variant(
                    "fp32",
                    "se_base_48k/model_wgpu_b8_fp32.onnx",
                    48.5,
                    Some("a6177cc68a33163807e4ead3868f423fa536c9874589fee989aef69845f836bc"),
                ),
            ]),
        },
        // --- Music Splitter (48 kHz Stereo Mid/Side) ---
        ModelCatalogEntry {
            id: "sep_base_48k_b1".into(),
            mode: "music_sep".into(),
            name: "Music Sep 48k Stereo Native (10ms · B1)".into(),
            short_name: "Sep Base 48k · 10ms".into(),
            kind: "sep".into(),
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_bands: 46,
            lookahead_frames: 2,
            block_frames: 1,
            algorithmic_delay_ms: 52.67,
            recommended: true,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant("int8", "sep_base_48k/model_int8.onnx", 17.5, None),
                variant("fp16", "sep_base_48k/model_fp16.onnx", 28.0, None),
                variant("fp32", "sep_base_48k/model.onnx", 56.0, None),
            ]),
        },
        ModelCatalogEntry {
            id: "sep_base_48k_b8".into(),
            mode: "music_sep".into(),
            name: "Music Sep 48k Stereo GPU Batch (B8)".into(),
            short_name: "Sep Base 48k · B8".into(),
            kind: "sep".into(),
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_bands: 46,
            lookahead_frames: 2,
            block_frames: 8,
            algorithmic_delay_ms: 122.67,
            recommended: false,
            requires_speaker_encoder: false,
            variants: HashMap::from([
                variant(
                    "fp16",
                    "sep_base_48k/model_wgpu_b8_fp16.onnx",
                    27.9,
                    Some("1eb3a1f21b803b8e6d76f9d6a3c671047397e1f890007bb00ba69a7b7582b49c"),
                ),
                variant(
                    "fp32",
                    "sep_base_48k/model_wgpu_b8_fp32.onnx",
                    55.1,
                    Some("fe3d8f9eaead47fc47e2f7af4ddc03564390646b2b4273e13fb9e2a14295b84f"),
                ),
            ]),
        },
        // --- Voice Lock (16 kHz Target Speaker Extraction + CAM++) ---
        ModelCatalogEntry {
            id: "tse_base_16k_b1".into(),
            mode: "voice_lock".into(),
            name: "Voice Lock 16k TSE Native (10ms · B1 + CAM++)".into(),
            short_name: "TSE 16k · 10ms".into(),
            kind: "tse".into(),
            sample_rate: 16_000,
            n_fft: 640,
            hop: 160,
            n_bands: 30,
            lookahead_frames: 2,
            block_frames: 1,
            algorithmic_delay_ms: 50.0,
            recommended: true,
            requires_speaker_encoder: true,
            variants: HashMap::from([
                variant("int8", "tse_16k/model_int8.onnx", 16.5, None),
                variant("fp16", "tse_16k/model_fp16.onnx", 30.7, None),
                variant("fp32", "tse_16k/model.onnx", 55.0, None),
            ]),
        },
        ModelCatalogEntry {
            id: "tse_base_16k_b8".into(),
            mode: "voice_lock".into(),
            name: "Voice Lock 16k TSE GPU Batch (B8 + CAM++)".into(),
            short_name: "TSE 16k · B8".into(),
            kind: "tse".into(),
            sample_rate: 16_000,
            n_fft: 640,
            hop: 160,
            n_bands: 30,
            lookahead_frames: 2,
            block_frames: 8,
            algorithmic_delay_ms: 120.0,
            recommended: false,
            requires_speaker_encoder: true,
            variants: HashMap::from([
                variant(
                    "fp16",
                    "tse_16k/model_wgpu_b8_fp16.onnx",
                    30.7,
                    Some("ffcd8ef028d77708b111d0c157fe9205f657e1506e7a87741d6b093321c5e932"),
                ),
                variant(
                    "fp32",
                    "tse_16k/model_wgpu_b8_fp32.onnx",
                    53.2,
                    Some("b9d958517ab6005c19fc6b26b755e4de569ac67e8701701bbebf7267443b2400"),
                ),
            ]),
        },
    ]
}

pub fn get_model_entry(id: &str) -> Option<ModelCatalogEntry> {
    model_catalog().into_iter().find(|m| m.id == id)
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CacheIndex {
    records: HashMap<String, CachedModelRecord>,
}

/// Manages downloaded and imported ONNX weights on local disk (`%LOCALAPPDATA%/HarmoChrono/models`).
pub struct ModelCache {
    root: PathBuf,
    http: reqwest::Client,
}

impl ModelCache {
    pub fn default_dir() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("HarmoChrono")
            .join("models")
    }

    pub fn new(root: PathBuf) -> Result<Self, CatalogError> {
        std::fs::create_dir_all(&root)?;
        let http = reqwest::Client::builder()
            .user_agent(format!("HarmoChrono-Studio-Desktop/{}", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self { root, http })
    }

    pub fn open_default() -> Result<Self, CatalogError> {
        Self::new(Self::default_dir())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("metadata.json")
    }

    fn load_index(&self) -> CacheIndex {
        let p = self.index_path();
        let Ok(raw) = std::fs::read_to_string(&p) else {
            return CacheIndex::default();
        };
        let mut idx: CacheIndex = serde_json::from_str(&raw).unwrap_or_default();
        // Prune records whose underlying .onnx file was removed externally
        idx.records.retain(|_, rec| Path::new(&rec.local_path).is_file());
        idx
    }

    fn save_index(&self, idx: &CacheIndex) -> Result<(), CatalogError> {
        let tmp = self.root.join("metadata.json.tmp");
        let data = serde_json::to_vec_pretty(idx)?;
        std::fs::write(&tmp, data)?;
        std::fs::rename(&tmp, self.index_path())?;
        Ok(())
    }

    pub fn list_cached(&self) -> Vec<CachedModelRecord> {
        let mut out: Vec<_> = self.load_index().records.into_values().collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub fn get_cached(&self, id: &str) -> Option<CachedModelRecord> {
        self.load_index().records.get(id).cloned()
    }

    pub fn delete_cached(&self, id: &str) -> Result<(), CatalogError> {
        let mut idx = self.load_index();
        if let Some(rec) = idx.records.remove(id) {
            let _ = std::fs::remove_file(&rec.local_path);
            self.save_index(&idx)?;
        }
        Ok(())
    }

    pub fn clear_all(&self) -> Result<(), CatalogError> {
        let idx = self.load_index();
        for rec in idx.records.values() {
            let _ = std::fs::remove_file(&rec.local_path);
        }
        self.save_index(&CacheIndex::default())
    }

    /// Import a local `.onnx` file into the managed cache with SHA-256 hashing.
    pub fn import_local_file(
        &self,
        id: &str,
        src_path: &Path,
        precision: Option<&str>,
    ) -> Result<CachedModelRecord, CatalogError> {
        let bytes = std::fs::read(src_path)?;
        let file_name = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.onnx");
        let inferred_prec = precision.unwrap_or_else(|| {
            let lower = file_name.to_ascii_lowercase();
            if lower.contains("fp16") {
                "fp16"
            } else if lower.contains("int8") {
                "int8"
            } else {
                "fp32"
            }
        });
        self.put_bytes(id, &bytes, file_name, inferred_prec, None)
    }

    /// Store raw ONNX bytes in disk cache with optional SHA-256 verification.
    pub fn put_bytes(
        &self,
        id: &str,
        bytes: &[u8],
        file_name: &str,
        precision: &str,
        expected_sha256: Option<&str>,
    ) -> Result<CachedModelRecord, CatalogError> {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let digest = hex::encode(hasher.finalize());
        if let Some(exp) = expected_sha256 {
            if digest != exp.to_ascii_lowercase() {
                return Err(CatalogError::ChecksumMismatch {
                    id: id.to_string(),
                    expected: exp.to_string(),
                    actual: digest,
                });
            }
        }
        let safe_name = format!("{id}__{precision}.onnx");
        let dest = self.root.join(&safe_name);
        let part = self.root.join(format!("{safe_name}.part"));
        std::fs::write(&part, bytes)?;
        std::fs::rename(&part, &dest)?;

        let rec = CachedModelRecord {
            id: id.to_string(),
            file_name: file_name.to_string(),
            local_path: dest.to_string_lossy().into_owned(),
            precision: precision.to_string(),
            size_bytes: bytes.len() as u64,
            sha256: digest,
            saved_at_ms: now_ms(),
        };
        let mut idx = self.load_index();
        idx.records.insert(id.to_string(), rec.clone());
        self.save_index(&idx)?;
        Ok(rec)
    }

    /// Download a model (and CAM++ speaker encoder if required) with streaming SHA-256 verification.
    pub async fn download_model<F>(
        &self,
        id: &str,
        prefer_gpu: bool,
        prefer_fp16: bool,
        mut on_progress: F,
    ) -> Result<CachedModelRecord, CatalogError>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        if id == CAMPP_ENCODER_ID {
            return self
                .download_url(
                    CAMPP_ENCODER_ID,
                    CAMPP_ENCODER_URL,
                    "campp_192.onnx",
                    "fp32",
                    Some(CAMPP_ENCODER_SHA256),
                    &mut on_progress,
                )
                .await;
        }

        let entry = get_model_entry(id).ok_or_else(|| CatalogError::UnknownModel(id.into()))?;
        let spec = entry
            .pick_variant(prefer_gpu, prefer_fp16)
            .ok_or_else(|| CatalogError::NoDownloadUrl(id.into(), "auto".into()))?;

        let rec = self
            .download_url(
                &entry.id,
                &spec.url,
                &spec.file_name,
                &spec.precision,
                spec.sha256.as_deref(),
                &mut on_progress,
            )
            .await?;

        if entry.requires_speaker_encoder && self.get_cached(CAMPP_ENCODER_ID).is_none() {
            self.download_url(
                CAMPP_ENCODER_ID,
                CAMPP_ENCODER_URL,
                "campp_192.onnx",
                "fp32",
                Some(CAMPP_ENCODER_SHA256),
                &mut on_progress,
            )
            .await?;
        }

        Ok(rec)
    }

    async fn download_url<F>(
        &self,
        id: &str,
        url: &str,
        file_name: &str,
        precision: &str,
        expected_sha256: Option<&str>,
        on_progress: &mut F,
    ) -> Result<CachedModelRecord, CatalogError>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        let resp = self.http.get(url).send().await?;
        if !resp.status().is_success() {
            return Err(CatalogError::HttpStatus(resp.status().as_u16()));
        }
        let total = resp.content_length().unwrap_or(0);
        let safe_name = format!("{id}__{precision}.onnx");
        let dest = self.root.join(&safe_name);
        let part = self.root.join(format!("{safe_name}.part"));

        let mut file = tokio::fs::File::create(&part).await?;
        let mut hasher = Sha256::new();
        let mut loaded: u64 = 0;
        let mut last_pct: u8 = 255;

        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let data = chunk?;
            file.write_all(&data).await?;
            hasher.update(&data);
            loaded += data.len() as u64;
            let pct = if total > 0 {
                ((loaded.saturating_mul(100)) / total).min(100) as u8
            } else {
                0
            };
            if pct != last_pct || loaded == total {
                last_pct = pct;
                on_progress(DownloadProgress {
                    model_id: id.to_string(),
                    loaded,
                    total,
                    pct,
                });
            }
        }
        file.flush().await?;
        drop(file);

        let digest = hex::encode(hasher.finalize());
        if let Some(exp) = expected_sha256 {
            if digest != exp.to_ascii_lowercase() {
                let _ = tokio::fs::remove_file(&part).await;
                return Err(CatalogError::ChecksumMismatch {
                    id: id.to_string(),
                    expected: exp.to_string(),
                    actual: digest,
                });
            }
        }

        tokio::fs::rename(&part, &dest).await?;
        let rec = CachedModelRecord {
            id: id.to_string(),
            file_name: file_name.to_string(),
            local_path: dest.to_string_lossy().into_owned(),
            precision: precision.to_string(),
            size_bytes: loaded,
            sha256: digest,
            saved_at_ms: now_ms(),
        };
        let mut idx = self.load_index();
        idx.records.insert(id.to_string(), rec.clone());
        self.save_index(&idx)?;
        Ok(rec)
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_catalog_selection_and_disk_cache_roundtrip() {
        let se = get_model_entry("se_base_16k_b1").unwrap();
        assert_eq!(se.pick_variant(false, true).unwrap().precision, "int8");
        assert_eq!(se.pick_variant(true, true).unwrap().precision, "fp16");
        assert_eq!(se.pick_variant(true, false).unwrap().precision, "fp32");

        let tmp = std::env::temp_dir().join(format!("hc_cache_test_{}", now_ms()));
        let cache = ModelCache::new(tmp.clone()).unwrap();
        let rec = cache
            .put_bytes("se_base_16k_b1", b"fake-onnx-bytes", "model_int8.onnx", "int8", None)
            .unwrap();
        assert_eq!(rec.size_bytes, 15);
        assert_eq!(cache.list_cached().len(), 1);
        assert!(cache.get_cached("se_base_16k_b1").is_some());

        // Mismatched checksum must fail
        let err = cache.put_bytes(
            "se_base_16k_b1",
            b"bad",
            "model.onnx",
            "fp32",
            Some("0000000000000000000000000000000000000000000000000000000000000000"),
        );
        assert!(matches!(err, Err(CatalogError::ChecksumMismatch { .. })));

        cache.clear_all().unwrap();
        assert!(cache.list_cached().is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
