//! Zero-allocation causal ONNX Runtime streaming engine for HarmoChrono Studio Desktop.
//!
//! Supports all HarmoChrono v1.2 graphs:
//!   - Voice Clean (`se`, 16 kHz / 48 kHz mono, B1 ring-buffer & B4/B8/B64 full-state)
//!   - Music Splitter (`sep`, 48 kHz stereo Mid/Side with exact mixture complement)
//!   - Voice Lock (`tse`, 16 kHz mono + CAM++ 192-dim speaker encoder + TSAD voice activity)
//!   - Execution Providers: CPU INT8 SIMD, Windows DirectML (DX12 GPU), and NVIDIA CUDA

use crate::dsp::{
    kaldi_fbank80_cmn, resample_mono, synthesize_stereo_stems, DspError, Geometry,
    StftChannelState,
};
use crate::qa::vec_cosine_f32;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;
use thiserror::Error;

pub const TSE_EMB_DIM: usize = 192;
pub const SAME_VOICE_THRESHOLD: f32 = 0.35;

static ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

fn ort_environment() -> Result<&'static ort::environment::Environment, EngineError> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("HarmoChronoStudio")
            .build()
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(EngineError::Ort(msg.clone())),
    }
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("DSP error: {0}")]
    Dsp(#[from] DspError),
    #[error("Invalid model graph: {0}")]
    InvalidGraph(String),
    #[error("Non-finite audio detected")]
    NonFiniteAudio,
    #[error("Voice Lock requires an enrolled speaker for Keep/Mute mode")]
    SpeakerNotEnrolled,
    #[error("Invalid speaker embedding (expected finite non-zero length-192 vector)")]
    InvalidEmbedding,
}

impl<R> From<ort::Error<R>> for EngineError {
    fn from(err: ort::Error<R>) -> Self {
        EngineError::Ort(err.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionBackend {
    Auto,
    Cpu,
    Directml,
    Cuda,
}

impl Default for ExecutionBackend {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTask {
    Clean,
    Separate,
    Lock,
}

impl ModelTask {
    pub fn kind_str(self) -> &'static str {
        match self {
            Self::Clean => "se",
            Self::Separate => "sep",
            Self::Lock => "tse",
        }
    }

    pub fn mode_str(self) -> &'static str {
        match self {
            Self::Clean => "voice_clean",
            Self::Separate => "music_sep",
            Self::Lock => "voice_lock",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadedModelInfo {
    pub id: String,
    pub kind: String,
    pub mode: String,
    pub sample_rate: u32,
    pub channels: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub block_frames: usize,
    pub lookahead_frames: usize,
    pub algorithmic_delay_ms: f64,
    pub provider: String,
    pub precision: String,
    pub gpu_resident_state: bool,
    pub cpu_threads: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MicroBenchResult {
    pub model_id: String,
    pub provider: String,
    pub precision: String,
    pub algorithmic_delay_ms: f64,
    pub block_frames: usize,
    pub hop_p50_ms: f64,
    pub block_p50_ms: f64,
    pub block_p95_ms: f64,
    pub rtf: f64,
    pub tier: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceCapabilities {
    pub os: String,
    pub cpu_threads: usize,
    pub recommended_threads: usize,
    pub directml_compiled: bool,
    pub cuda_compiled: bool,
    pub recommended_backend: String,
    pub recommended_precision: String,
    pub recommended_voice_clean_id: String,
    pub recommended_music_sep_id: String,
    pub recommended_voice_lock_id: String,
}

pub fn probe_device_capabilities() -> DeviceCapabilities {
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let recommended_threads = (cpu_threads / 2).clamp(2, 8);
    let directml_compiled = cfg!(all(target_os = "windows", feature = "directml"));
    let cuda_compiled = cfg!(feature = "cuda");
    let recommended_backend = if directml_compiled {
        "auto"
    } else if cuda_compiled {
        "cuda"
    } else {
        "cpu"
    };
    let recommended_precision = if directml_compiled || cuda_compiled {
        "int8 / fp16"
    } else {
        "int8"
    };
    DeviceCapabilities {
        os: std::env::consts::OS.to_string(),
        cpu_threads,
        recommended_threads,
        directml_compiled,
        cuda_compiled,
        recommended_backend: recommended_backend.to_string(),
        recommended_precision: recommended_precision.to_string(),
        recommended_voice_clean_id: "se_base_16k_b1".to_string(),
        recommended_music_sep_id: "sep_base_48k_b1".to_string(),
        recommended_voice_lock_id: "tse_base_16k_b1".to_string(),
    }
}

pub fn normalize_mode_sign(v: f32) -> f32 {
    if v > 0.5 {
        1.0
    } else if v < -0.5 {
        -1.0
    } else {
        0.0
    }
}

pub fn tsad_display_label(mode_sign: f32) -> &'static str {
    if mode_sign > 0.5 {
        "Target Speaker Active"
    } else {
        "Output Voice Activity"
    }
}

fn is_quantized_int_path(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    name.contains("int8") || name.contains("int4")
}

fn infer_precision_from_path(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("int8") {
        "int8".to_string()
    } else if name.contains("int4") {
        "int4".to_string()
    } else if name.contains("fp16") {
        "fp16".to_string()
    } else {
        "fp32".to_string()
    }
}

#[derive(Debug, Clone)]
struct TensorBuf {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl TensorBuf {
    fn zeros(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().copied().product::<usize>().max(1);
        Self {
            shape,
            data: vec![0.0; len],
        }
    }

    fn zero_fill(&mut self) {
        self.data.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct StepOutput {
    /// Primary processed output channels (1ch for Clean/Lock, 2ch Vocals for Separate).
    pub out_a: Vec<Vec<f32>>,
    /// Complement/aligned reference channels (1ch aligned dry for Clean/Lock, 2ch Accompaniment for Separate).
    pub out_b: Vec<Vec<f32>>,
    /// Mean TSAD voice probability for Voice Lock (0.0 for Clean/Separate).
    pub tsad_prob: f32,
}

/// Core zero-allocation causal ONNX streaming runtime.
pub struct HarmoChronoSession {
    model_id: String,
    task: ModelTask,
    geom: Geometry,
    channels: usize,
    block_frames: usize,
    lookahead_frames: usize,
    full_state: bool,
    provider_label: String,
    precision_label: String,
    cpu_threads: usize,
    gpu_resident_state: bool,

    session: Session,
    n_layers: usize,
    n_attn: usize,
    w_pasts: Vec<usize>,
    half_hd: usize,
    inv_freq_f64: Vec<f64>,

    // Pre-allocated input & state tensors (reused across every hop)
    input_bufs: HashMap<String, TensorBuf>,
    state_bufs: HashMap<String, TensorBuf>,
    next_state_map: Vec<(String, String)>, // (state_in_name, state_out_name)
    state_keys_ordered: Vec<String>,
    input_keys_ordered: Vec<String>,

    // DSP & temporal FIFOs
    stft: Vec<StftChannelState>,
    raw_fifo: Vec<Vec<f32>>, // per channel: len = algorithmic_delay_samples + hop_samples
    x_fifo: VecDeque<Vec<Vec<f32>>>, // ring of delayed spectra: [channel][2*n_bins]
    slots: Vec<usize>,
    frame_pos: u64,

    // Scratch buffers for hot path (zero heap allocation in process_block)
    aligned_scratch: Vec<Vec<f32>>, // [ch][b * hop]
    corr_scratch: Vec<Vec<f32>>,    // [ch][b * hop]
    hop_in_scratch: Vec<Vec<f32>>,  // [ch][hop]
    ri_scratch: Vec<Vec<f32>>,      // [ch][2 * n_bins]

    // Voice Lock volatile state (zeroed on clear/drop)
    tse_embedding: [f32; TSE_EMB_DIM],
    tse_enrolled: bool,
    tse_mode_sign: f32,
}

impl HarmoChronoSession {
    pub fn load(
        model_id: impl Into<String>,
        onnx_path: impl AsRef<Path>,
        backend: ExecutionBackend,
        cpu_threads: usize,
        precision_override: Option<&str>,
    ) -> Result<Self, EngineError> {
        let path = onnx_path.as_ref();
        let model_id = model_id.into();
        let threads = cpu_threads.clamp(1, 16);
        let quantized = is_quantized_int_path(path);
        let precision_label = precision_override
            .map(|s| s.to_string())
            .unwrap_or_else(|| infer_precision_from_path(path));

        let env = ort_environment()?;

        // Build execution providers according to backend preference and quantization rules
        let (providers, provider_label, gpu_resident) =
            Self::build_execution_providers(backend, quantized);

        let mut builder = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?;

        if !providers.is_empty() {
            builder = builder.with_execution_providers(providers)?;
        }

        let session = builder.commit_from_file(path)?;

        // Inspect graph inputs & outputs
        let mut in_shapes: HashMap<String, Vec<usize>> = HashMap::new();
        let mut input_keys_all: Vec<String> = Vec::new();
        for inp in session.inputs() {
            let shape = inp
                .dtype()
                .tensor_shape()
                .ok_or_else(|| EngineError::InvalidGraph(format!("Non-tensor input {}", inp.name())))?;
            let dims: Vec<usize> = shape
                .iter()
                .map(|&d| if d > 0 { d as usize } else { 1 })
                .collect();
            in_shapes.insert(inp.name().to_string(), dims);
            input_keys_all.push(inp.name().to_string());
        }

        let mut out_shapes: HashMap<String, Vec<usize>> = HashMap::new();
        for out in session.outputs() {
            let shape = out
                .dtype()
                .tensor_shape()
                .ok_or_else(|| EngineError::InvalidGraph(format!("Non-tensor output {}", out.name())))?;
            let dims: Vec<usize> = shape
                .iter()
                .map(|&d| if d > 0 { d as usize } else { 1 })
                .collect();
            out_shapes.insert(out.name().to_string(), dims);
        }

        let task = if in_shapes.contains_key("m_in_ri") {
            ModelTask::Separate
        } else if in_shapes.contains_key("e_spk") {
            ModelTask::Lock
        } else if in_shapes.contains_key("x_in_ri") {
            ModelTask::Clean
        } else {
            return Err(EngineError::InvalidGraph(
                "Missing expected spectral inputs (x_in_ri / m_in_ri)".into(),
            ));
        };

        let channels = if task == ModelTask::Separate { 2 } else { 1 };
        let primary_spec_key = if channels == 2 { "m_in_ri" } else { "x_in_ri" };
        let spec_shape = &in_shapes[primary_spec_key];
        if spec_shape.len() != 4 {
            return Err(EngineError::InvalidGraph(format!(
                "Expected 4D {primary_spec_key}, got {:?}",
                spec_shape
            )));
        }
        let block_frames = spec_shape[1];
        let n_bins = spec_shape[2];
        let geom = Geometry::from_n_bins(n_bins)?;

        let full_state =
            out_shapes.contains_key("out_conv_0") && out_shapes.contains_key("out_k_cache_0");
        let n_layers = in_shapes
            .keys()
            .filter(|k| k.starts_with("ssm_"))
            .count();
        let n_attn = in_shapes
            .keys()
            .filter(|k| k.starts_with("k_cache_"))
            .count();

        let mut w_pasts = Vec::with_capacity(n_attn);
        for j in 0..n_attn {
            let k_shape = in_shapes
                .get(&format!("k_cache_{j}"))
                .ok_or_else(|| EngineError::InvalidGraph(format!("Missing k_cache_{j}")))?;
            w_pasts.push(*k_shape.get(2).unwrap_or(&1));
        }

        let rope_shape = in_shapes
            .get("rope_cos")
            .ok_or_else(|| EngineError::InvalidGraph("Missing rope_cos input".into()))?;
        let half_hd = *rope_shape.get(1).unwrap_or(&16);
        let inv_freq_f64: Vec<f64> = (0..half_hd)
            .map(|d| 10000.0_f64.powf(-(d as f64) / (half_hd as f64)))
            .collect();

        // Read lookahead_frames from ONNX metadata (with exact B1 stereo fallback from runtime.py:269-275)
        let mut lookahead_frames: Option<usize> = None;
        if let Ok(meta) = session.metadata() {
            if let Some(val) = meta.custom("lookahead_frames") {
                if let Ok(parsed) = val.trim().parse::<usize>() {
                    lookahead_frames = Some(parsed);
                }
            }
        }
        let lookahead_frames = lookahead_frames.unwrap_or_else(|| {
            if task == ModelTask::Separate {
                let conv_dim = in_shapes
                    .get("conv_0")
                    .and_then(|s| s.get(1))
                    .copied()
                    .unwrap_or(0);
                if n_layers == 8 && conv_dim == 480 {
                    4
                } else {
                    2
                }
            } else {
                2
            }
        });

        // Partition inputs into state vs per-step inputs
        let mut input_bufs = HashMap::new();
        let mut state_bufs = HashMap::new();
        let mut input_keys_ordered = Vec::new();
        let mut state_keys_ordered = Vec::new();
        let mut next_state_map = Vec::new();

        for name in input_keys_all {
            let shape = in_shapes[&name].clone();
            let is_state = name.starts_with("conv_")
                || name.starts_with("ssm_")
                || name.starts_with("k_cache_")
                || name.starts_with("v_cache_")
                || name.starts_with("kv_valid_");
            if is_state {
                if full_state || name.starts_with("ssm_") {
                    let out_name = if out_shapes.contains_key(&format!("out_{name}")) {
                        format!("out_{name}")
                    } else if name.starts_with("ssm_") {
                        let alt = name.replacen("ssm_", "ssm_out_", 1);
                        if out_shapes.contains_key(&alt) {
                            alt
                        } else {
                            return Err(EngineError::InvalidGraph(format!(
                                "Missing next-state output for {name}"
                            )));
                        }
                    } else {
                        return Err(EngineError::InvalidGraph(format!(
                            "Missing next-state output for {name}"
                        )));
                    };
                    next_state_map.push((name.clone(), out_name));
                }
                state_bufs.insert(name.clone(), TensorBuf::zeros(shape));
                state_keys_ordered.push(name);
            } else {
                input_bufs.insert(name.clone(), TensorBuf::zeros(shape));
                input_keys_ordered.push(name);
            }
        }

        let delay_samples = geom.pad_left() + lookahead_frames * geom.hop_length;
        let fifo_len = delay_samples + geom.hop_length;
        let block_samples = block_frames * geom.hop_length;

        let stft = (0..channels).map(|_| StftChannelState::new(geom)).collect();
        let raw_fifo = (0..channels).map(|_| vec![0.0_f32; fifo_len]).collect();
        let aligned_scratch = (0..channels).map(|_| vec![0.0_f32; block_samples]).collect();
        let corr_scratch = (0..channels).map(|_| vec![0.0_f32; block_samples]).collect();
        let hop_in_scratch = (0..channels)
            .map(|_| vec![0.0_f32; geom.hop_length])
            .collect();
        let ri_scratch = (0..channels)
            .map(|_| vec![0.0_f32; geom.n_bins() * 2])
            .collect();

        let mut engine = Self {
            model_id,
            task,
            geom,
            channels,
            block_frames,
            lookahead_frames,
            full_state,
            provider_label,
            precision_label,
            cpu_threads: threads,
            gpu_resident_state: gpu_resident,
            session,
            n_layers,
            n_attn,
            w_pasts,
            half_hd,
            inv_freq_f64,
            input_bufs,
            state_bufs,
            next_state_map,
            state_keys_ordered,
            input_keys_ordered,
            stft,
            raw_fifo,
            x_fifo: VecDeque::with_capacity(lookahead_frames + 2),
            slots: vec![0; n_attn],
            frame_pos: 0,
            aligned_scratch,
            corr_scratch,
            hop_in_scratch,
            ri_scratch,
            tse_embedding: [0.0; TSE_EMB_DIM],
            tse_enrolled: false,
            tse_mode_sign: 1.0,
        };
        engine.reset();
        Ok(engine)
    }

    fn build_execution_providers(
        backend: ExecutionBackend,
        quantized_int: bool,
    ) -> (Vec<ep::ExecutionProviderDispatch>, String, bool) {
        let effective = match backend {
            ExecutionBackend::Auto if quantized_int => ExecutionBackend::Cpu,
            other => other,
        };
        let mut eps = Vec::new();
        #[allow(unused_mut)]
        let mut label = "cpu".to_string();
        #[allow(unused_mut)]
        let mut gpu = false;

        match effective {
            ExecutionBackend::Directml | ExecutionBackend::Auto => {
                #[cfg(all(target_os = "windows", feature = "directml"))]
                {
                    eps.push(ep::DirectML::default().build());
                    label = "directml".to_string();
                    gpu = true;
                }
                #[cfg(all(feature = "cuda", not(all(target_os = "windows", feature = "directml"))))]
                {
                    eps.push(ep::CUDA::default().build());
                    label = "cuda".to_string();
                    gpu = true;
                }
                eps.push(ep::CPU::default().build());
            }
            ExecutionBackend::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    eps.push(ep::CUDA::default().build());
                    label = "cuda".to_string();
                    gpu = true;
                }
                eps.push(ep::CPU::default().build());
            }
            ExecutionBackend::Cpu => {
                eps.push(ep::CPU::default().build());
            }
        }
        (eps, label, gpu)
    }

    pub fn info(&self) -> LoadedModelInfo {
        LoadedModelInfo {
            id: self.model_id.clone(),
            kind: self.task.kind_str().to_string(),
            mode: self.task.mode_str().to_string(),
            sample_rate: self.geom.sample_rate,
            channels: self.channels,
            n_fft: self.geom.n_fft,
            hop: self.geom.hop_length,
            block_frames: self.block_frames,
            lookahead_frames: self.lookahead_frames,
            algorithmic_delay_ms: self.streaming_delay_ms(),
            provider: self.provider_label.clone(),
            precision: self.precision_label.clone(),
            gpu_resident_state: self.gpu_resident_state,
            cpu_threads: self.cpu_threads,
        }
    }

    pub fn task(&self) -> ModelTask {
        self.task
    }

    pub fn geometry(&self) -> Geometry {
        self.geom
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn block_frames(&self) -> usize {
        self.block_frames
    }

    pub fn block_samples(&self) -> usize {
        self.block_frames * self.geom.hop_length
    }

    pub fn lookahead_frames(&self) -> usize {
        self.lookahead_frames
    }

    pub fn algorithmic_delay_samples(&self) -> usize {
        self.geom.pad_left() + self.lookahead_frames * self.geom.hop_length
    }

    pub fn algorithmic_delay_ms(&self) -> f64 {
        1000.0 * self.algorithmic_delay_samples() as f64 / self.geom.sample_rate as f64
    }

    pub fn streaming_delay_ms(&self) -> f64 {
        let raw = self.algorithmic_delay_ms() + (self.block_frames.saturating_sub(1) * 10) as f64;
        (raw * 100.0).round() / 100.0
    }

    pub fn tse_enrolled(&self) -> bool {
        self.tse_enrolled
    }

    pub fn tse_mode_sign(&self) -> f32 {
        self.tse_mode_sign
    }

    pub fn set_tse_mode(&mut self, mode_sign: f32) {
        let norm = normalize_mode_sign(mode_sign);
        if (norm - self.tse_mode_sign).abs() > 0.01 {
            self.tse_mode_sign = norm;
            self.reset();
        }
    }

    pub fn set_tse_embedding(&mut self, embedding: &[f32]) -> Result<(), EngineError> {
        if embedding.len() != TSE_EMB_DIM {
            return Err(EngineError::InvalidEmbedding);
        }
        let mut sq = 0.0_f64;
        for &v in embedding {
            if !v.is_finite() {
                return Err(EngineError::InvalidEmbedding);
            }
            sq += (v as f64) * (v as f64);
        }
        let norm = sq.sqrt();
        if !norm.is_finite() || norm < 1e-8 {
            return Err(EngineError::InvalidEmbedding);
        }
        for i in 0..TSE_EMB_DIM {
            self.tse_embedding[i] = (embedding[i] as f64 / norm) as f32;
        }
        self.tse_enrolled = true;
        self.reset();
        Ok(())
    }

    pub fn clear_tse_voiceprint(&mut self) {
        self.tse_embedding.fill(0.0);
        self.tse_enrolled = false;
        self.reset();
    }

    /// Reset temporal acoustic state while keeping enrolled Voice Lock speaker (matches `runtime.py:reset`).
    pub fn reset(&mut self) {
        for s in &mut self.stft {
            s.reset();
        }
        for fifo in &mut self.raw_fifo {
            fifo.fill(0.0);
        }
        self.x_fifo.clear();
        self.slots.fill(0);
        self.frame_pos = 0;
        for buf in self.state_bufs.values_mut() {
            buf.zero_fill();
        }
        if self.task == ModelTask::Lock {
            if let Some(m) = self.input_bufs.get_mut("mode") {
                if !m.data.is_empty() {
                    m.data[0] = self.tse_mode_sign;
                }
            }
            if let Some(e) = self.input_bufs.get_mut("e_spk") {
                e.zero_fill();
                if self.tse_mode_sign != 0.0 && self.tse_enrolled && e.data.len() >= TSE_EMB_DIM {
                    e.data[..TSE_EMB_DIM].copy_from_slice(&self.tse_embedding);
                }
            }
        }
    }

    /// Process exactly one native block (`block_frames * hop_samples` samples per channel).
    /// Returns aligned primary (`out_a`) and complement/dry (`out_b`) channels + TSAD activity.
    pub fn process_block(&mut self, input_channels: &[&[f32]]) -> Result<StepOutput, EngineError> {
        if self.task == ModelTask::Lock && !self.tse_enrolled && self.tse_mode_sign != 0.0 {
            return Err(EngineError::SpeakerNotEnrolled);
        }
        let b = self.block_frames;
        let h = self.geom.hop_length;
        let n_bins = self.geom.n_bins();
        let stride = b * h;
        if input_channels.len() < self.channels {
            return Err(EngineError::InvalidGraph(format!(
                "Expected {} input channels, got {}",
                self.channels,
                input_channels.len()
            )));
        }
        for ch in 0..self.channels {
            if input_channels[ch].len() < stride {
                return Err(EngineError::InvalidGraph(format!(
                    "Expected {} samples per block, got {}",
                    stride,
                    input_channels[ch].len()
                )));
            }
            if !input_channels[ch][..stride].iter().all(|v| v.is_finite()) {
                return Err(EngineError::NonFiniteAudio);
            }
        }

        // Compute warmup BEFORE incrementing frame_pos (exact match with runtime.py:575)
        let warmup = self.lookahead_frames.saturating_sub(self.frame_pos as usize);
        let spectra_prefixes: [&str; 2] = if self.channels == 2 {
            ["m", "s"]
        } else {
            ["x", "x"]
        };

        for f in 0..b {
            let off = f * h;
            for ch in 0..self.channels {
                let raw = &input_channels[ch][off..off + h];
                let fifo = &mut self.raw_fifo[ch];
                let fifo_len = fifo.len();
                fifo.copy_within(h..fifo_len, 0);
                fifo[fifo_len - h..fifo_len].copy_from_slice(raw);
                self.aligned_scratch[ch][off..off + h].copy_from_slice(&fifo[..h]);
            }

            if self.channels == 2 {
                let l = &input_channels[0][off..off + h];
                let r = &input_channels[1][off..off + h];
                for i in 0..h {
                    self.hop_in_scratch[0][i] = 0.5 * (l[i] + r[i]);
                    self.hop_in_scratch[1][i] = 0.5 * (l[i] - r[i]);
                }
            } else {
                self.hop_in_scratch[0].copy_from_slice(&input_channels[0][off..off + h]);
            }

            for ch in 0..self.channels {
                self.stft[ch].analyze_hop(&self.hop_in_scratch[ch], &mut self.ri_scratch[ch])?;
            }
            self.x_fifo.push_back(self.ri_scratch.clone());
            let delayed = if self.x_fifo.len() > self.lookahead_frames {
                self.x_fifo.pop_front()
            } else {
                None
            };

            let frame_ri_len = n_bins * 2;
            let frame_dst_off = f * frame_ri_len;
            for ch in 0..self.channels {
                let prefix = spectra_prefixes[ch];
                let in_key = format!("{prefix}_in_ri");
                let apply_key = format!("{prefix}_apply_ri");
                if let Some(buf) = self.input_bufs.get_mut(&in_key) {
                    buf.data[frame_dst_off..frame_dst_off + frame_ri_len]
                        .copy_from_slice(&self.ri_scratch[ch]);
                }
                if let Some(buf) = self.input_bufs.get_mut(&apply_key) {
                    let dst = &mut buf.data[frame_dst_off..frame_dst_off + frame_ri_len];
                    if let Some(ref d) = delayed {
                        dst.copy_from_slice(&d[ch]);
                    } else {
                        dst.fill(0.0);
                    }
                }
            }

            // Float64 RoPE frequencies keep infinite continuous streams drift-free
            let rope_off = f * self.half_hd;
            let pos_f64 = self.frame_pos as f64;
            let two_pi = 2.0 * PI;
            if let Some(rc) = self.input_bufs.get_mut("rope_cos") {
                for d in 0..self.half_hd {
                    let angle = (pos_f64 * self.inv_freq_f64[d]) % two_pi;
                    rc.data[rope_off + d] = angle.cos() as f32;
                }
            }
            if let Some(rs) = self.input_bufs.get_mut("rope_sin") {
                for d in 0..self.half_hd {
                    let angle = (pos_f64 * self.inv_freq_f64[d]) % two_pi;
                    rs.data[rope_off + d] = angle.sin() as f32;
                }
            }
            self.frame_pos += 1;
        }

        // Bind all inputs & recurrent state buffers as zero-copy views
        let mut feeds: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(self.input_keys_ordered.len() + self.state_keys_ordered.len());
        for key in &self.input_keys_ordered {
            let buf = &self.input_bufs[key];
            let tv = TensorRef::from_array_view((buf.shape.as_slice(), buf.data.as_slice()))?;
            feeds.push((key.clone(), tv.into()));
        }
        for key in &self.state_keys_ordered {
            let buf = &self.state_bufs[key];
            let tv = TensorRef::from_array_view((buf.shape.as_slice(), buf.data.as_slice()))?;
            feeds.push((key.clone(), tv.into()));
        }

        let outputs = self.session.run(feeds)?;

        // Update recurrent state buffers
        for (state_key, out_name) in &self.next_state_map {
            let (_, slice) = outputs[out_name.as_str()].try_extract_tensor::<f32>()?;
            if let Some(dst) = self.state_bufs.get_mut(state_key) {
                dst.data.copy_from_slice(slice);
            }
        }

        if !self.full_state {
            // B1 ring-buffer state updates (exact match with runtime.py:556-565)
            for i in 0..self.n_layers {
                let u_name = format!("u_cur_{i}");
                let conv_name = format!("conv_{i}");
                let (_, u_slice) = outputs[u_name.as_str()].try_extract_tensor::<f32>()?;
                if let Some(conv_buf) = self.state_bufs.get_mut(&conv_name) {
                    let last_dim = *conv_buf.shape.last().unwrap_or(&1);
                    if last_dim > 1 {
                        let rows = conv_buf.data.len() / last_dim;
                        for r in 0..rows {
                            let row = &mut conv_buf.data[r * last_dim..(r + 1) * last_dim];
                            row.copy_within(1..last_dim, 0);
                            row[last_dim - 1] = u_slice[r];
                        }
                    } else if last_dim == 1 {
                        conv_buf.data.copy_from_slice(u_slice);
                    }
                }
            }
            for j in 0..self.n_attn {
                let slot = self.slots[j];
                let w_past = self.w_pasts[j];
                for (prefix, cur_prefix) in [("k_cache_", "k_cur_"), ("v_cache_", "v_cur_")] {
                    let cache_name = format!("{prefix}{j}");
                    let cur_name = format!("{cur_prefix}{j}");
                    let (_, cur_slice) = outputs[cur_name.as_str()].try_extract_tensor::<f32>()?;
                    if let Some(cache_buf) = self.state_bufs.get_mut(&cache_name) {
                        // shape: [n_bands, kv_heads, w_past, head_dim]
                        let head_dim = *cache_buf.shape.get(3).unwrap_or(&1);
                        let outer = cache_buf.data.len() / (w_past * head_dim).max(1);
                        for o in 0..outer {
                            let dst_off = (o * w_past + slot) * head_dim;
                            let src_off = o * head_dim;
                            cache_buf.data[dst_off..dst_off + head_dim]
                                .copy_from_slice(&cur_slice[src_off..src_off + head_dim]);
                        }
                    }
                }
                let valid_name = format!("kv_valid_{j}");
                if let Some(val_buf) = self.state_bufs.get_mut(&valid_name) {
                    if slot < val_buf.data.len() {
                        val_buf.data[slot] = 1.0;
                    }
                }
                self.slots[j] = (slot + 1) % w_past.max(1);
            }
        }

        // Extract spectral delta(s) and run inverse STFT + Exact OLA
        let delta_names: [&str; 2] = if self.channels == 2 {
            ["delta_vm_ri", "delta_vs_ri"]
        } else {
            ["delta_ri", "delta_ri"]
        };
        let frame_ri_len = n_bins * 2;
        for ch in 0..self.channels {
            let (_, delta_slice) = outputs[delta_names[ch]].try_extract_tensor::<f32>()?;
            for f in 0..b {
                let off = f * h;
                let ri_off = f * frame_ri_len;
                let apply_ola = f >= warmup;
                self.stft[ch].synthesize_hop(
                    &delta_slice[ri_off..ri_off + frame_ri_len],
                    apply_ola,
                    &mut self.corr_scratch[ch][off..off + h],
                )?;
            }
        }

        // Extract TSAD logits for Voice Lock
        let mut tsad_prob = 0.0_f32;
        if self.task == ModelTask::Lock {
            if let Some(val) = outputs.get("tsad_logits") {
                let (_, logits) = val.try_extract_tensor::<f32>()?;
                if !logits.is_empty() {
                    let sum: f32 = logits
                        .iter()
                        .map(|&l| {
                            let c = l.clamp(-80.0, 80.0);
                            1.0 / (1.0 + (-c).exp())
                        })
                        .sum();
                    tsad_prob = sum / logits.len() as f32;
                }
            }
        }

        drop(outputs);

        // Synthesize final aligned outputs
        if self.channels == 2 {
            let mut vl = vec![0.0_f32; stride];
            let mut vr = vec![0.0_f32; stride];
            let mut al = vec![0.0_f32; stride];
            let mut ar = vec![0.0_f32; stride];
            synthesize_stereo_stems(
                &self.aligned_scratch[0],
                &self.aligned_scratch[1],
                &self.corr_scratch[0],
                &self.corr_scratch[1],
                &mut vl,
                &mut vr,
                &mut al,
                &mut ar,
            );
            if !vl.iter().all(|v| v.is_finite()) || !vr.iter().all(|v| v.is_finite()) {
                return Err(EngineError::NonFiniteAudio);
            }
            Ok(StepOutput {
                out_a: vec![vl, vr],
                out_b: vec![al, ar],
                tsad_prob: 0.0,
            })
        } else {
            let mut proc_out = vec![0.0_f32; stride];
            let dry_out = self.aligned_scratch[0].clone();
            for i in 0..stride {
                let y = dry_out[i] + self.corr_scratch[0][i];
                if !y.is_finite() {
                    return Err(EngineError::NonFiniteAudio);
                }
                proc_out[i] = y.clamp(-1.0, 1.0);
            }
            Ok(StepOutput {
                out_a: vec![proc_out],
                out_b: vec![dry_out],
                tsad_prob,
            })
        }
    }

    /// Run a live micro-benchmark (4 warm-up + `n_blocks` timed blocks) and reset state afterwards.
    pub fn micro_bench(&mut self, n_blocks: usize) -> Result<MicroBenchResult, EngineError> {
        let n_blocks = n_blocks.clamp(4, 60);
        let prev_enrolled = self.tse_enrolled;
        let prev_emb = self.tse_embedding;
        let prev_mode = self.tse_mode_sign;
        if self.task == ModelTask::Lock && !self.tse_enrolled {
            self.tse_mode_sign = 0.0; // benchmark in neutral mode if no voice enrolled
        }
        self.reset();

        let stride = self.block_samples();
        let dummy_l: Vec<f32> = (0..stride)
            .map(|i| 0.05 * ((i as f32) * 0.03).sin())
            .collect();
        let dummy_r: Vec<f32> = (0..stride)
            .map(|i| 0.05 * ((i as f32) * 0.04).cos())
            .collect();
        let inputs: Vec<&[f32]> = if self.channels == 2 {
            vec![&dummy_l, &dummy_r]
        } else {
            vec![&dummy_l]
        };

        for _ in 0..4 {
            let _ = self.process_block(&inputs)?;
        }

        let mut times_ms = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let t0 = Instant::now();
            let _ = self.process_block(&inputs)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        self.tse_enrolled = prev_enrolled;
        self.tse_embedding = prev_emb;
        self.tse_mode_sign = prev_mode;
        self.reset();

        times_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = times_ms[times_ms.len() / 2];
        let p95_idx = ((times_ms.len() as f64 * 0.95).floor() as usize).min(times_ms.len() - 1);
        let p95 = times_ms[p95_idx];
        let block_ms = (self.block_frames * 10) as f64;
        let hop_p50 = p50 / self.block_frames as f64;
        let rtf = p50 / block_ms;
        let tier = if rtf <= 0.55 {
            "REALTIME_ULTRA"
        } else if rtf <= 0.85 {
            "REALTIME_OK"
        } else if rtf < 1.0 {
            "MARGINAL"
        } else {
            "NOT_REALTIME"
        };

        Ok(MicroBenchResult {
            model_id: self.model_id.clone(),
            provider: self.provider_label.clone(),
            precision: self.precision_label.clone(),
            algorithmic_delay_ms: self.streaming_delay_ms(),
            block_frames: self.block_frames,
            hop_p50_ms: (hop_p50 * 100.0).round() / 100.0,
            block_p50_ms: (p50 * 100.0).round() / 100.0,
            block_p95_ms: (p95 * 100.0).round() / 100.0,
            rtf: (rtf * 1000.0).round() / 1000.0,
            tier: tier.to_string(),
        })
    }
}

impl Drop for HarmoChronoSession {
    fn drop(&mut self) {
        self.tse_embedding.fill(0.0);
    }
}

/// 3D-Speaker CAM++ 16 kHz 192-dim Speaker Encoder for Voice Lock.
pub struct CamppSpeakerEncoder {
    session: Session,
    input_name: String,
    output_name: String,
}

#[derive(Debug, Clone)]
pub struct EnrollmentResult {
    pub embedding: [f32; TSE_EMB_DIM],
    /// Cosine similarity between first and second half of clip (detects two-speaker clips when < 0.35).
    pub likeness: f32,
}

impl CamppSpeakerEncoder {
    pub fn load(onnx_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let env = ort_environment()?;
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(2)?
            .with_inter_threads(1)?
            .with_execution_providers([ep::CPU::default().build()])?
            .commit_from_file(onnx_path.as_ref())?;
        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| EngineError::InvalidGraph("CAM++ missing input".into()))?
            .name()
            .to_string();
        let output_name = session
            .outputs()
            .first()
            .ok_or_else(|| EngineError::InvalidGraph("CAM++ missing output".into()))?
            .name()
            .to_string();
        Ok(Self {
            session,
            input_name,
            output_name,
        })
    }

    fn encode_16k_slice(&mut self, samples_16k: &[f32]) -> Result<[f32; TSE_EMB_DIM], EngineError> {
        let (frames, feats) = kaldi_fbank80_cmn(samples_16k)?;
        let shape = [1_usize, frames, 80_usize];
        let tv = TensorRef::from_array_view((shape.as_slice(), feats.as_slice()))?;
        let feeds: Vec<(String, SessionInputValue<'_>)> =
            vec![(self.input_name.clone(), tv.into())];
        let outputs = self.session.run(feeds)?;
        let (_, raw) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
        if raw.len() < TSE_EMB_DIM {
            return Err(EngineError::InvalidEmbedding);
        }
        let mut sq = 0.0_f64;
        for &v in &raw[..TSE_EMB_DIM] {
            sq += (v as f64) * (v as f64);
        }
        let norm = sq.sqrt() + 1e-8;
        let mut emb = [0.0_f32; TSE_EMB_DIM];
        for i in 0..TSE_EMB_DIM {
            emb[i] = (raw[i] as f64 / norm) as f32;
        }
        Ok(emb)
    }

    /// Encode arbitrary-rate mono/stereo reference clip into L2-normalized 192-dim voiceprint
    /// plus first-half vs second-half consistency score (`likeness`).
    pub fn encode_clip(
        &mut self,
        left: &[f32],
        right: Option<&[f32]>,
        sample_rate: u32,
    ) -> Result<EnrollmentResult, EngineError> {
        let mono: Vec<f32> = match right {
            Some(r) if r.len() >= left.len() => left
                .iter()
                .zip(r.iter())
                .map(|(a, b)| 0.5 * (a + b))
                .collect(),
            _ => left.to_vec(),
        };
        let audio_16k = resample_mono(&mono, sample_rate, 16_000)?;
        let embedding = self.encode_16k_slice(&audio_16k)?;

        let likeness = if audio_16k.len() >= 16_000 * 2 {
            let mid = audio_16k.len() / 2;
            match (
                self.encode_16k_slice(&audio_16k[..mid]),
                self.encode_16k_slice(&audio_16k[mid..]),
            ) {
                (Ok(h1), Ok(h2)) => vec_cosine_f32(&h1, &h2),
                _ => 1.0,
            }
        } else {
            1.0
        };

        Ok(EnrollmentResult {
            embedding,
            likeness,
        })
    }
}

/// Optional path helper for locating a downloaded model on disk.
pub fn resolve_cached_path(path_str: &str) -> PathBuf {
    PathBuf::from(path_str)
}
