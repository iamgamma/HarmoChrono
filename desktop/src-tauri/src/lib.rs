//! HarmoChrono Studio Desktop — Tauri v2 Shell & Native Rust IPC Bridge.

use hc_engine::audio_io::{
    list_audio_devices, AudioDeviceInventory, LiveAudioSession, LiveParams, LiveTelemetry,
    OneShotPlayback, RoutingSelection,
};
use hc_engine::catalog::{
    get_model_entry, model_catalog, CachedModelRecord, DownloadProgress, ModelCache,
    ModelCatalogEntry, CAMPP_ENCODER_ID,
};
use hc_engine::file_proc::{
    decode_audio_file, pack_pcm16_base64, process_decoded_audio, unpack_pcm16_base64,
    write_wav_pcm16, ChunkedFileSession, ChunkedPushResult, DecodedAudio, ProcessedFileBuffers,
    ProcessedFileSummary, MAX_DESKTOP_FILE_SECONDS,
};
use hc_engine::onnx_stream::{
    normalize_mode_sign, probe_device_capabilities, tsad_display_label, CamppSpeakerEncoder,
    DeviceCapabilities, ExecutionBackend, HarmoChronoSession, LoadedModelInfo, MicroBenchResult,
    ModelTask, SAME_VOICE_THRESHOLD,
};
use hc_engine::qa::{evaluate_enrollment_clip, EnrollmentQaResult};
use hc_engine::ring::{ReplaySnapshot, VOICE_SAMPLE_SECONDS};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, State, WindowEvent};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TseUiState {
    pub mode_sign: f32,
    pub tsad_label: String,
    pub clip_ready: bool,
    pub clip_source: String,
    pub clip_seconds: f64,
    pub qa: Option<EnrollmentQaResult>,
    pub enrolled: bool,
    pub tsad_prob: f32,
    pub tsad_active: bool,
    pub model_loaded: bool,
}

impl Default for TseUiState {
    fn default() -> Self {
        Self {
            mode_sign: 1.0,
            tsad_label: "Target Speaker Active".to_string(),
            clip_ready: false,
            clip_source: String::new(),
            clip_seconds: 0.0,
            qa: None,
            enrolled: false,
            tsad_prob: 0.0,
            tsad_active: false,
            model_loaded: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioState {
    pub capturing: bool,
    pub tab_title: String,
    pub output_is_virtual_mic: bool,
    pub linux_virtual_mic_active: bool,
    pub enabled: bool,
    pub mode: String,
    pub model_id: String,
    pub model_loaded: Option<LoadedModelInfo>,
    pub loading_model: bool,
    pub wet: f32,
    pub vocal_gain: f32,
    pub music_gain: f32,
    pub sep_preset: String,
    pub compare_original: bool,
    pub replaying: Option<String>,
    pub fail_safe: bool,
    pub last_error: Option<String>,
    pub device_info: DeviceCapabilities,
    pub devices: AudioDeviceInventory,
    pub selected_mic_id: Option<String>,
    pub selected_output_id: Option<String>,
    pub selected_monitor_id: Option<String>,
    pub monitor_enabled: bool,
    pub preferred_backend: ExecutionBackend,
    pub cpu_threads: usize,
    pub tse: TseUiState,
    pub telemetry: LiveTelemetry,
}

struct VolatileEnrollClip {
    left: Vec<f32>,
    right: Vec<f32>,
    sample_rate: u32,
}

impl Drop for VolatileEnrollClip {
    fn drop(&mut self) {
        self.left.fill(0.0);
        self.right.fill(0.0);
    }
}

pub struct StudioManager {
    cache: ModelCache,
    engine: Arc<Mutex<Option<HarmoChronoSession>>>,
    params: Arc<RwLock<LiveParams>>,
    live_session: Mutex<Option<LiveAudioSession>>,
    replay_player: Mutex<Option<OneShotPlayback>>,
    enroll_clip: Mutex<Option<VolatileEnrollClip>>,
    native_input: Mutex<Option<DecodedAudio>>,
    native_result: Mutex<Option<ProcessedFileBuffers>>,
    chunk_job: Mutex<Option<ChunkedFileSession>>,
    file_cancel: Arc<AtomicBool>,
    state: RwLock<StudioState>,
    quitting: AtomicBool,
}

impl StudioManager {
    fn new() -> Result<Self, String> {
        let cache = ModelCache::open_default().map_err(|e| e.to_string())?;
        let device_info = probe_device_capabilities();
        let devices = list_audio_devices();
        let selected_mic_id = devices.default_input_id.clone();
        let selected_output_id = devices
            .recommended_virtual_mic_id
            .clone()
            .or_else(|| devices.default_monitor_id.clone());
        let selected_monitor_id = devices.default_monitor_id.clone();
        let cpu_threads = device_info.recommended_threads;

        let linux_virtual_mic_active = devices
            .outputs
            .iter()
            .any(|d| d.id == hc_engine::linux_audio::VIRTUAL_SINK_ID);

        let state = StudioState {
            capturing: false,
            tab_title: String::new(),
            output_is_virtual_mic: devices.virtual_mic_detected,
            linux_virtual_mic_active,
            enabled: false,
            mode: "voice_clean".to_string(),
            model_id: "se_base_16k_b1".to_string(),
            model_loaded: None,
            loading_model: false,
            wet: 1.0,
            vocal_gain: 0.0,
            music_gain: 1.0,
            sep_preset: "karaoke".to_string(),
            compare_original: false,
            replaying: None,
            fail_safe: false,
            last_error: None,
            device_info,
            devices,
            selected_mic_id,
            selected_output_id,
            selected_monitor_id,
            monitor_enabled: false,
            preferred_backend: ExecutionBackend::Auto,
            cpu_threads,
            tse: TseUiState::default(),
            telemetry: LiveTelemetry {
                provider: "-".to_string(),
                precision: "-".to_string(),
                ..Default::default()
            },
        };

        Ok(Self {
            cache,
            engine: Arc::new(Mutex::new(None)),
            params: Arc::new(RwLock::new(LiveParams::default())),
            live_session: Mutex::new(None),
            replay_player: Mutex::new(None),
            enroll_clip: Mutex::new(None),
            native_input: Mutex::new(None),
            native_result: Mutex::new(None),
            chunk_job: Mutex::new(None),
            file_cancel: Arc::new(AtomicBool::new(false)),
            state: RwLock::new(state),
            quitting: AtomicBool::new(false),
        })
    }

    fn snapshot_state(&self) -> StudioState {
        let mut st = self.state.read().clone();
        if let Some(ref live) = *self.live_session.lock() {
            let tel = live.telemetry();
            st.fail_safe = tel.fail_safe;
            st.tse.tsad_prob = tel.tsad_prob;
            st.tse.tsad_active = tel.tsad_active;
            st.telemetry = tel;
        }
        st
    }

    fn emit_state(&self, app: &AppHandle) {
        let st = self.snapshot_state();
        let _ = app.emit("engine_state", &st);
    }

    fn sync_params(&self) {
        let st = self.state.read();
        let mut p = self.params.write();
        let tse_blocked = st
            .model_loaded
            .as_ref()
            .is_some_and(|m| m.kind == "tse")
            && st.tse.mode_sign != 0.0
            && !st.tse.enrolled;
        p.enabled = st.enabled && st.model_loaded.is_some() && !tse_blocked;
        p.mode = st.mode.clone();
        p.wet = st.wet;
        p.vocal_gain = st.vocal_gain;
        p.music_gain = st.music_gain;
        p.compare_original = st.compare_original;
        p.monitor_enabled = st.monitor_enabled;
    }

    fn stop_replay(&self) {
        if let Some(player) = self.replay_player.lock().take() {
            player.stop();
        }
        self.state.write().replaying = None;
    }

    fn stop_capture_internal(&self) {
        self.stop_replay();
        if let Some(live) = self.live_session.lock().take() {
            live.stop();
        }
        // Clear volatile voiceprint & clip on stop (strict privacy parity with Studio)
        *self.enroll_clip.lock() = None;
        if let Some(ref mut eng) = *self.engine.lock() {
            eng.clear_tse_voiceprint();
        }
        let mut st = self.state.write();
        st.capturing = false;
        st.tab_title.clear();
        st.enabled = false;
        st.compare_original = false;
        st.replaying = None;
        st.fail_safe = false;
        st.tse.clip_ready = false;
        st.tse.clip_source.clear();
        st.tse.clip_seconds = 0.0;
        st.tse.qa = None;
        st.tse.enrolled = false;
        st.tse.tsad_prob = 0.0;
        st.tse.tsad_active = false;
        st.telemetry = LiveTelemetry {
            provider: st
                .model_loaded
                .as_ref()
                .map(|m| m.provider.clone())
                .unwrap_or_else(|| "-".to_string()),
            precision: st
                .model_loaded
                .as_ref()
                .map(|m| m.precision.clone())
                .unwrap_or_else(|| "-".to_string()),
            algorithmic_delay_ms: st
                .model_loaded
                .as_ref()
                .map(|m| m.algorithmic_delay_ms)
                .unwrap_or(0.0),
            ..Default::default()
        };
        drop(st);
        self.sync_params();
    }
}

// --- Tauri IPC Commands ---

#[tauri::command]
fn get_state(mgr: State<'_, Arc<StudioManager>>) -> StudioState {
    mgr.snapshot_state()
}

#[tauri::command]
fn get_catalog() -> Vec<ModelCatalogEntry> {
    model_catalog()
}

#[tauri::command]
fn list_cached_models(mgr: State<'_, Arc<StudioManager>>) -> Vec<CachedModelRecord> {
    mgr.cache.list_cached()
}

#[tauri::command]
fn list_audio_devices_cmd(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> AudioDeviceInventory {
    let inv = list_audio_devices();
    {
        let mut st = mgr.state.write();
        if st
            .selected_mic_id
            .as_ref()
            .is_none_or(|id| !inv.inputs.iter().any(|d| &d.id == id))
        {
            st.selected_mic_id = inv.default_input_id.clone();
        }
        if st
            .selected_output_id
            .as_ref()
            .is_none_or(|id| !inv.outputs.iter().any(|d| &d.id == id))
        {
            st.selected_output_id = inv
                .recommended_virtual_mic_id
                .clone()
                .or_else(|| inv.default_monitor_id.clone());
        }
        if st
            .selected_monitor_id
            .as_ref()
            .is_none_or(|id| !inv.outputs.iter().any(|d| &d.id == id))
        {
            st.selected_monitor_id = inv.default_monitor_id.clone();
        }
        st.output_is_virtual_mic = st
            .selected_output_id
            .as_ref()
            .and_then(|id| inv.outputs.iter().find(|d| &d.id == id))
            .is_some_and(|d| d.is_virtual_mic);
        st.linux_virtual_mic_active = inv
            .outputs
            .iter()
            .any(|d| d.id == hc_engine::linux_audio::VIRTUAL_SINK_ID);
        st.devices = inv.clone();
    }
    mgr.emit_state(&app);
    inv
}

#[tauri::command]
fn create_virtual_mic(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<StudioState, String> {
    #[cfg(target_os = "linux")]
    {
        let status = hc_engine::linux_audio::create_linux_virtual_mic()
            .map_err(|e| e.to_string())?;
        let inv = list_audio_devices();
        {
            let mut st = mgr.state.write();
            st.selected_output_id = Some(status.sink_id.clone());
            st.output_is_virtual_mic = true;
            st.linux_virtual_mic_active = true;
            if st
                .selected_monitor_id
                .as_deref()
                .is_none_or(|id| id == status.sink_id)
            {
                st.selected_monitor_id = inv.default_monitor_id.clone();
            }
            st.devices = inv;
        }
        let st = mgr.snapshot_state();
        mgr.emit_state(&app);
        Ok(st)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (app, mgr);
        Err("1-click virtual mic creation is native to Linux (PipeWire/PulseAudio). On Windows, install VB-Cable.".to_string())
    }
}

#[tauri::command]
fn remove_virtual_mic(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<StudioState, String> {
    #[cfg(target_os = "linux")]
    {
        let using_vmic = mgr.state.read().capturing
            && mgr.state.read().selected_output_id.as_deref()
                == Some(hc_engine::linux_audio::VIRTUAL_SINK_ID);
        if using_vmic {
            mgr.stop_capture_internal();
        }
        hc_engine::linux_audio::remove_linux_virtual_mic().map_err(|e| e.to_string())?;
        let inv = list_audio_devices();
        {
            let mut st = mgr.state.write();
            st.linux_virtual_mic_active = false;
            if st.selected_output_id.as_deref() == Some(hc_engine::linux_audio::VIRTUAL_SINK_ID) {
                st.selected_output_id = inv
                    .recommended_virtual_mic_id
                    .clone()
                    .or_else(|| inv.default_monitor_id.clone());
            }
            st.output_is_virtual_mic = st
                .selected_output_id
                .as_ref()
                .and_then(|id| inv.outputs.iter().find(|d| &d.id == id))
                .is_some_and(|d| d.is_virtual_mic);
            st.devices = inv;
        }
        let st = mgr.snapshot_state();
        mgr.emit_state(&app);
        Ok(st)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (app, mgr);
        Err("Virtual mic removal is supported on Linux (PipeWire/PulseAudio).".to_string())
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RoutingUpdate {
    mic_id: Option<String>,
    output_id: Option<String>,
    monitor_id: Option<String>,
    monitor_enabled: Option<bool>,
}

#[tauri::command]
fn set_audio_routing(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    routing: RoutingUpdate,
) -> StudioState {
    {
        let mut st = mgr.state.write();
        if let Some(mic) = routing.mic_id {
            st.selected_mic_id = if mic.is_empty() { None } else { Some(mic) };
        }
        if let Some(out) = routing.output_id {
            st.output_is_virtual_mic = st
                .devices
                .outputs
                .iter()
                .find(|d| d.id == out)
                .is_some_and(|d| d.is_virtual_mic);
            st.selected_output_id = if out.is_empty() { None } else { Some(out) };
        }
        if let Some(mon) = routing.monitor_id {
            st.selected_monitor_id = if mon.is_empty() { None } else { Some(mon) };
        }
        if let Some(m_en) = routing.monitor_enabled {
            st.monitor_enabled = m_en;
        }
    }
    mgr.sync_params();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

#[tauri::command]
fn set_backend_prefs(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    backend: ExecutionBackend,
    cpu_threads: usize,
) -> StudioState {
    {
        let mut st = mgr.state.write();
        st.preferred_backend = backend;
        st.cpu_threads = cpu_threads.clamp(1, 16);
    }
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

#[tauri::command]
fn start_capture(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<StudioState, String> {
    if mgr.live_session.lock().is_some() {
        mgr.stop_capture_internal();
    }
    let routing = {
        let st = mgr.state.read();
        RoutingSelection {
            input_device_id: st.selected_mic_id.clone(),
            output_device_id: st.selected_output_id.clone(),
            monitor_device_id: st.selected_monitor_id.clone(),
            monitor_enabled: st.monitor_enabled,
        }
    };
    let session = LiveAudioSession::start(&routing, mgr.params.clone(), mgr.engine.clone())
        .map_err(|e| e.to_string())?;
    let title = format!("{} → {}", session.input_name, session.output_name);
    let is_vmic = session.output_is_virtual_mic;
    *mgr.live_session.lock() = Some(session);

    {
        let mut st = mgr.state.write();
        st.capturing = true;
        st.tab_title = title;
        st.output_is_virtual_mic = is_vmic;
        st.last_error = None;
        st.fail_safe = false;
        // Auto-enable processing when a model is already loaded (and Voice Lock is ready)
        let tse_needs_voice = st
            .model_loaded
            .as_ref()
            .is_some_and(|m| m.kind == "tse")
            && st.tse.mode_sign != 0.0
            && !st.tse.enrolled;
        if st.model_loaded.is_some() && !tse_needs_voice {
            st.enabled = true;
        }
    }
    mgr.sync_params();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    Ok(st)
}

#[tauri::command]
fn stop_capture(app: AppHandle, mgr: State<'_, Arc<StudioManager>>) -> StudioState {
    mgr.stop_capture_internal();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ParamsPatch {
    enabled: Option<bool>,
    mode: Option<String>,
    model_id: Option<String>,
    wet: Option<f32>,
    vocal_gain: Option<f32>,
    music_gain: Option<f32>,
    sep_preset: Option<String>,
    compare_original: Option<bool>,
    reset_fail_safe: Option<bool>,
}

#[tauri::command]
fn set_params(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    patch: ParamsPatch,
) -> StudioState {
    {
        let mut st = mgr.state.write();
        if let Some(v) = patch.enabled {
            st.enabled = v;
        }
        if let Some(v) = patch.mode {
            st.mode = v;
        }
        if let Some(v) = patch.model_id {
            st.model_id = v;
        }
        if let Some(v) = patch.wet {
            st.wet = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.vocal_gain {
            st.vocal_gain = v.clamp(0.0, 1.5);
        }
        if let Some(v) = patch.music_gain {
            st.music_gain = v.clamp(0.0, 1.5);
        }
        if let Some(v) = patch.sep_preset {
            st.sep_preset = v;
        }
        if let Some(v) = patch.compare_original {
            st.compare_original = v;
        }
        if patch.reset_fail_safe.unwrap_or(false) {
            st.fail_safe = false;
            st.last_error = None;
            if let Some(ref live) = *mgr.live_session.lock() {
                live.request_reset(false);
            }
        }
    }
    mgr.sync_params();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

#[tauri::command]
fn reset_stream(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    clear_replay: bool,
) -> StudioState {
    if let Some(ref live) = *mgr.live_session.lock() {
        live.request_reset(clear_replay);
    } else if let Some(ref mut eng) = *mgr.engine.lock() {
        eng.reset();
    }
    {
        let mut st = mgr.state.write();
        st.fail_safe = false;
        st.last_error = None;
    }
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

#[tauri::command]
async fn download_model(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    model_id: String,
) -> Result<CachedModelRecord, String> {
    let (prefer_gpu, prefer_fp16) = {
        let st = mgr.state.read();
        let gpu = matches!(
            st.preferred_backend,
            ExecutionBackend::Directml | ExecutionBackend::Cuda
        );
        (gpu, true)
    };
    let app_clone = app.clone();
    mgr.cache
        .download_model(&model_id, prefer_gpu, prefer_fp16, move |prog: DownloadProgress| {
            let _ = app_clone.emit("download_progress", &prog);
        })
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn import_model_file(
    mgr: State<'_, Arc<StudioManager>>,
    model_id: String,
) -> Result<Option<CachedModelRecord>, String> {
    let picked = rfd::AsyncFileDialog::new()
        .add_filter("ONNX Model", &["onnx"])
        .set_title("Import ONNX model")
        .pick_file()
        .await;
    let Some(handle) = picked else {
        return Ok(None);
    };
    let path = handle.path().to_path_buf();
    let rec = mgr
        .cache
        .import_local_file(&model_id, &path, None)
        .map_err(|e| e.to_string())?;
    Ok(Some(rec))
}

#[tauri::command]
fn delete_cached_model(
    mgr: State<'_, Arc<StudioManager>>,
    model_id: String,
) -> Result<(), String> {
    mgr.cache.delete_cached(&model_id).map_err(|e| e.to_string())
}

#[tauri::command]
fn clear_cached_models(mgr: State<'_, Arc<StudioManager>>) -> Result<(), String> {
    mgr.cache.clear_all().map_err(|e| e.to_string())
}

#[tauri::command]
async fn load_model(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    model_id: String,
) -> Result<StudioState, String> {
    let rec = mgr
        .cache
        .get_cached(&model_id)
        .ok_or_else(|| "Model is not downloaded yet. Download or import it first.".to_string())?;
    let (backend, threads) = {
        let mut st = mgr.state.write();
        st.loading_model = true;
        st.enabled = false;
        st.compare_original = false;
        st.last_error = None;
        st.fail_safe = false;
        (st.preferred_backend, st.cpu_threads)
    };
    mgr.sync_params();
    mgr.emit_state(&app);

    let path = PathBuf::from(&rec.local_path);
    let mid = model_id.clone();
    let prec = rec.precision.clone();
    let load_res = tokio::task::spawn_blocking(move || {
        HarmoChronoSession::load(mid, &path, backend, threads, Some(&prec))
    })
    .await
    .map_err(|e| e.to_string())?;

    match load_res {
        Ok(session) => {
            let info = session.info();
            let entry_mode = get_model_entry(&model_id)
                .map(|e| e.mode)
                .unwrap_or_else(|| info.mode.clone());
            *mgr.engine.lock() = Some(session);
            {
                let mut st = mgr.state.write();
                st.loading_model = false;
                st.model_id = model_id;
                st.mode = entry_mode;
                st.tse.model_loaded = info.kind == "tse";
                st.telemetry.algorithmic_delay_ms = info.algorithmic_delay_ms;
                st.telemetry.provider = info.provider.clone();
                st.telemetry.precision = info.precision.clone();
                st.telemetry.gpu_resident_state = info.gpu_resident_state;
                st.model_loaded = Some(info);
            }
            if let Some(ref live) = *mgr.live_session.lock() {
                live.request_reset(false);
            }
            mgr.sync_params();
            let st = mgr.snapshot_state();
            mgr.emit_state(&app);
            Ok(st)
        }
        Err(err) => {
            {
                let mut st = mgr.state.write();
                st.loading_model = false;
                st.last_error = Some(err.to_string());
            }
            mgr.emit_state(&app);
            Err(err.to_string())
        }
    }
}

#[tauri::command]
async fn micro_bench(
    mgr: State<'_, Arc<StudioManager>>,
    n_blocks: Option<usize>,
) -> Result<MicroBenchResult, String> {
    let engine_arc = mgr.engine.clone();
    let n = n_blocks.unwrap_or(14);
    tokio::task::spawn_blocking(move || {
        let mut guard = engine_arc.lock();
        let eng = guard
            .as_mut()
            .ok_or_else(|| "Load a model first to run benchmark.".to_string())?;
        eng.micro_bench(n).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn replay_last(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    which: String,
) -> Result<StudioState, String> {
    let snap = {
        let guard = mgr.live_session.lock();
        let live = guard
            .as_ref()
            .ok_or_else(|| "Capture is not running.".to_string())?;
        live.snapshot_replay(&which, 5.0)
    };
    if snap.left.is_empty() {
        return Err("Nothing recorded yet.".to_string());
    }
    play_monitor_snapshot(&app, &mgr, &which, &snap)?;
    Ok(mgr.snapshot_state())
}

#[tauri::command]
fn back_to_live(app: AppHandle, mgr: State<'_, Arc<StudioManager>>) -> StudioState {
    mgr.stop_replay();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

fn play_monitor_snapshot(
    app: &AppHandle,
    mgr: &Arc<StudioManager>,
    tag: &str,
    snap: &ReplaySnapshot,
) -> Result<(), String> {
    mgr.stop_replay();
    let monitor_id = mgr.state.read().selected_monitor_id.clone();
    let mgr_c = mgr.clone();
    let app_c = app.clone();
    let player = OneShotPlayback::play(monitor_id.as_deref(), snap, move || {
        mgr_c.state.write().replaying = None;
        mgr_c.emit_state(&app_c);
    })
    .map_err(|e| e.to_string())?;
    *mgr.replay_player.lock() = Some(player);
    mgr.state.write().replaying = Some(tag.to_string());
    mgr.emit_state(app);
    Ok(())
}

// --- Voice Lock (TSE) Commands ---

#[tauri::command]
fn tse_grab_sample(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<StudioState, String> {
    let snap = {
        let guard = mgr.live_session.lock();
        let live = guard
            .as_ref()
            .ok_or_else(|| "Start microphone capture first, then grab the sample.".to_string())?;
        live.snapshot_replay("orig", VOICE_SAMPLE_SECONDS)
    };
    if snap.left.is_empty() {
        return Err("Nothing recorded yet. Speak for a few seconds first.".to_string());
    }
    set_enroll_clip_internal(&app, &mgr, snap.left, snap.right, snap.sample_rate, String::new());
    Ok(mgr.snapshot_state())
}

#[tauri::command]
async fn tse_pick_clip_file(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<Option<StudioState>, String> {
    let picked = rfd::AsyncFileDialog::new()
        .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a", "aac", "mp4"])
        .set_title("Open speaker voice clip")
        .pick_file()
        .await;
    let Some(handle) = picked else {
        return Ok(None);
    };
    let path = handle.path().to_path_buf();
    let dec = tokio::task::spawn_blocking(move || decode_audio_file(&path, VOICE_SAMPLE_SECONDS))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let right = dec.right.unwrap_or_else(|| dec.left.clone());
    set_enroll_clip_internal(&app, &mgr, dec.left, right, dec.sample_rate, dec.name);
    Ok(Some(mgr.snapshot_state()))
}

#[tauri::command]
fn tse_set_clip(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    sample_rate: u32,
    source: String,
    left_b64: String,
    right_b64: Option<String>,
) -> Result<StudioState, String> {
    let left = unpack_pcm16_base64(&left_b64).map_err(|e| e.to_string())?;
    let right = match right_b64 {
        Some(rb) => unpack_pcm16_base64(&rb).map_err(|e| e.to_string())?,
        None => left.clone(),
    };
    set_enroll_clip_internal(&app, &mgr, left, right, sample_rate, source);
    Ok(mgr.snapshot_state())
}

fn set_enroll_clip_internal(
    app: &AppHandle,
    mgr: &Arc<StudioManager>,
    left: Vec<f32>,
    right: Vec<f32>,
    sample_rate: u32,
    source: String,
) {
    mgr.stop_replay();
    if let Some(ref mut eng) = *mgr.engine.lock() {
        eng.clear_tse_voiceprint();
    }
    let qa = evaluate_enrollment_clip(&left, Some(&right), sample_rate, None);
    let secs = ((left.len() as f64 / sample_rate.max(1) as f64) * 100.0).round() / 100.0;
    *mgr.enroll_clip.lock() = Some(VolatileEnrollClip {
        left,
        right,
        sample_rate,
    });
    {
        let mut st = mgr.state.write();
        st.tse.clip_ready = true;
        st.tse.clip_source = source;
        st.tse.clip_seconds = secs;
        st.tse.qa = Some(qa);
        st.tse.enrolled = false;
    }
    mgr.sync_params();
    mgr.emit_state(app);
}

#[tauri::command]
fn tse_audition_clip(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<StudioState, String> {
    let snap = {
        let guard = mgr.enroll_clip.lock();
        let clip = guard
            .as_ref()
            .ok_or_else(|| "Grab or open a voice sample first.".to_string())?;
        ReplaySnapshot {
            sample_rate: clip.sample_rate,
            left: clip.left.clone(),
            right: clip.right.clone(),
        }
    };
    play_monitor_snapshot(&app, &mgr, "enroll", &snap)?;
    Ok(mgr.snapshot_state())
}

#[tauri::command]
async fn tse_lock_voice(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    mode_sign: f32,
) -> Result<StudioState, String> {
    let mode_norm = normalize_mode_sign(mode_sign);
    let (left, right, sr) = {
        let st = mgr.state.read();
        if st.tse.qa.as_ref().is_some_and(|q| q.status == "fail") {
            return Err("This voice sample cannot be used. Take a clearer one.".to_string());
        }
        let guard = mgr.enroll_clip.lock();
        let clip = guard
            .as_ref()
            .ok_or_else(|| "Grab or open a voice sample first.".to_string())?;
        (clip.left.clone(), clip.right.clone(), clip.sample_rate)
    };

    let enc_rec = mgr
        .cache
        .get_cached(CAMPP_ENCODER_ID)
        .ok_or_else(|| "Speaker encoder (CAM++) missing. Download Voice Lock first.".to_string())?;
    let enc_path = PathBuf::from(&enc_rec.local_path);

    let enroll = tokio::task::spawn_blocking(move || {
        let mut encoder = CamppSpeakerEncoder::load(&enc_path).map_err(|e| e.to_string())?;
        encoder
            .encode_clip(&left, Some(&right), sr)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    {
        let mut guard = mgr.engine.lock();
        if let Some(ref mut eng) = *guard {
            if eng.task() == ModelTask::Lock {
                eng.set_tse_mode(mode_norm);
                eng.set_tse_embedding(&enroll.embedding)
                    .map_err(|e| e.to_string())?;
            }
        }
    }

    {
        let mut st = mgr.state.write();
        st.tse.mode_sign = mode_norm;
        st.tse.tsad_label = tsad_display_label(mode_norm).to_string();
        st.tse.enrolled = true;
        if enroll.likeness < SAME_VOICE_THRESHOLD {
            if let Some(ref mut qa) = st.tse.qa {
                qa.status = "warn".to_string();
                qa.badge = "TWO_VOICES".to_string();
                qa.badges = vec!["TWO_VOICES".to_string()];
                qa.message = vec!["qaTwoVoices".to_string()];
            }
        }
    }
    mgr.sync_params();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    Ok(st)
}

#[tauri::command]
fn tse_set_mode(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
    mode_sign: f32,
) -> StudioState {
    let norm = normalize_mode_sign(mode_sign);
    if let Some(ref mut eng) = *mgr.engine.lock() {
        if eng.task() == ModelTask::Lock {
            eng.set_tse_mode(norm);
        }
    }
    {
        let mut st = mgr.state.write();
        st.tse.mode_sign = norm;
        st.tse.tsad_label = tsad_display_label(norm).to_string();
    }
    mgr.sync_params();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

#[tauri::command]
fn tse_clear_voiceprint(app: AppHandle, mgr: State<'_, Arc<StudioManager>>) -> StudioState {
    mgr.stop_replay();
    *mgr.enroll_clip.lock() = None;
    if let Some(ref mut eng) = *mgr.engine.lock() {
        eng.clear_tse_voiceprint();
    }
    {
        let mut st = mgr.state.write();
        st.tse.clip_ready = false;
        st.tse.clip_source.clear();
        st.tse.clip_seconds = 0.0;
        st.tse.qa = None;
        st.tse.enrolled = false;
        st.tse.tsad_prob = 0.0;
        st.tse.tsad_active = false;
    }
    mgr.sync_params();
    let st = mgr.snapshot_state();
    mgr.emit_state(&app);
    st
}

// --- Native High-Speed File Processing & Export Commands ---

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PickedFileInfo {
    name: String,
    path: String,
    sample_rate: u32,
    channels: usize,
    duration_sec: f64,
    truncated: bool,
    preview_peaks: Vec<f32>,
}

fn compute_peaks(left: &[f32], bins: usize) -> Vec<f32> {
    if left.is_empty() || bins == 0 {
        return vec![0.0; bins];
    }
    let mut out = vec![0.0_f32; bins];
    let stride = (left.len() / bins / 2000).max(1);
    for (i, slot) in out.iter_mut().enumerate() {
        let st = (i * left.len()) / bins;
        let en = ((i + 1) * left.len()) / bins;
        let mut p = 0.0_f32;
        let mut j = st;
        while j < en {
            p = p.max(left[j].abs());
            j += stride;
        }
        *slot = p;
    }
    out
}

#[tauri::command]
async fn pick_sandbox_file(
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<Option<PickedFileInfo>, String> {
    let picked = rfd::AsyncFileDialog::new()
        .add_filter(
            "Audio / Video",
            &["wav", "mp3", "flac", "ogg", "m4a", "aac", "mp4", "mov", "webm"],
        )
        .set_title("Choose an audio file to process")
        .pick_file()
        .await;
    let Some(handle) = picked else {
        return Ok(None);
    };
    let path = handle.path().to_path_buf();
    let dec = tokio::task::spawn_blocking(move || decode_audio_file(&path, MAX_DESKTOP_FILE_SECONDS))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let peaks = compute_peaks(&dec.left, 120);
    let info = PickedFileInfo {
        name: dec.name.clone(),
        path: dec.path.clone().unwrap_or_default(),
        sample_rate: dec.sample_rate,
        channels: dec.channels,
        duration_sec: dec.duration_sec,
        truncated: dec.truncated,
        preview_peaks: peaks,
    };
    *mgr.native_input.lock() = Some(dec);
    *mgr.native_result.lock() = None;
    Ok(Some(info))
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct FileProgressEvent {
    done_sec: f64,
    total_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct NativeProcessResponse {
    summary: ProcessedFileSummary,
    peaks_a: Vec<f32>,
    peaks_b: Vec<f32>,
    /// Optional PCM16 base64 preview for files <= 120 seconds (instant WebAudio A/B playback)
    a_l_b64: Option<String>,
    a_r_b64: Option<String>,
    b_l_b64: Option<String>,
    b_r_b64: Option<String>,
}

#[tauri::command]
async fn process_native_file(
    app: AppHandle,
    mgr: State<'_, Arc<StudioManager>>,
) -> Result<NativeProcessResponse, String> {
    let decoded = mgr
        .native_input
        .lock()
        .clone()
        .ok_or_else(|| "Select a local audio file first.".to_string())?;
    mgr.file_cancel.store(false, Ordering::Release);
    mgr.params.write().sandbox_busy = true;

    let engine_arc = mgr.engine.clone();
    let cancel = mgr.file_cancel.clone();
    let app_c = app.clone();

    let res = tokio::task::spawn_blocking(move || {
        let mut guard = engine_arc.lock();
        let eng = guard
            .as_mut()
            .ok_or_else(|| "Load a model before processing a file.".to_string())?;
        process_decoded_audio(eng, &decoded, &cancel, |done_sec, total_sec| {
            let _ = app_c.emit(
                "file_progress",
                &FileProgressEvent {
                    done_sec,
                    total_sec,
                },
            );
        })
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?;

    mgr.params.write().sandbox_busy = false;
    let bufs = res?;

    let peaks_a = compute_peaks(&bufs.a_left, 120);
    let peaks_b = compute_peaks(&bufs.b_left, 120);

    // Send browser preview audio directly for clips <= 3 minutes (otherwise playback via native monitor)
    let inline_preview = bufs.summary.duration_sec <= 180.0;
    let resp = NativeProcessResponse {
        summary: bufs.summary.clone(),
        peaks_a,
        peaks_b,
        a_l_b64: inline_preview.then(|| pack_pcm16_base64(&bufs.a_left)),
        a_r_b64: inline_preview
            .then(|| bufs.a_right.as_ref().map(|r| pack_pcm16_base64(r)))
            .flatten(),
        b_l_b64: inline_preview.then(|| pack_pcm16_base64(&bufs.b_left)),
        b_r_b64: inline_preview
            .then(|| bufs.b_right.as_ref().map(|r| pack_pcm16_base64(r)))
            .flatten(),
    };

    *mgr.native_result.lock() = Some(bufs);
    Ok(resp)
}

#[tauri::command]
fn cancel_native_file(mgr: State<'_, Arc<StudioManager>>) {
    mgr.file_cancel.store(true, Ordering::Release);
}

#[tauri::command]
async fn export_native_wav(
    mgr: State<'_, Arc<StudioManager>>,
    which: String,
    vocal_gain: f32,
    music_gain: f32,
    suggested_name: String,
) -> Result<Option<String>, String> {
    let picked = rfd::AsyncFileDialog::new()
        .add_filter("WAV Audio", &["wav"])
        .set_file_name(&suggested_name)
        .set_title("Save processed WAV")
        .save_file()
        .await;
    let Some(handle) = picked else {
        return Ok(None);
    };
    let dest = handle.path().to_path_buf();
    let bufs = mgr
        .native_result
        .lock()
        .clone()
        .ok_or_else(|| "Process a file before exporting.".to_string())?;
    let dest_str = dest.to_string_lossy().into_owned();

    tokio::task::spawn_blocking(move || {
        let sr = bufs.summary.sample_rate;
        match which.as_str() {
            "clean" | "vocals" => write_wav_pcm16(&dest, &bufs.a_left, bufs.a_right.as_deref(), sr),
            "accomp" => write_wav_pcm16(&dest, &bufs.b_left, bufs.b_right.as_deref(), sr),
            "mix" => {
                let n = bufs.a_left.len().min(bufs.b_left.len());
                let mut ml = vec![0.0_f32; n];
                for i in 0..n {
                    ml[i] = (vocal_gain * bufs.a_left[i] + music_gain * bufs.b_left[i])
                        .clamp(-0.995, 0.995);
                }
                let mr = match (&bufs.a_right, &bufs.b_right) {
                    (Some(ar), Some(br)) => {
                        let mut v = vec![0.0_f32; n];
                        for i in 0..n {
                            v[i] = (vocal_gain * ar[i] + music_gain * br[i]).clamp(-0.995, 0.995);
                        }
                        Some(v)
                    }
                    _ => None,
                };
                write_wav_pcm16(&dest, &ml, mr.as_deref(), sr)
            }
            _ => write_wav_pcm16(&dest, &bufs.a_left, bufs.a_right.as_deref(), sr),
        }
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    Ok(Some(dest_str))
}

// --- Chunked Drag-and-Drop File Commands (WebView File API Fallback) ---

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FileBeginInfo {
    kind: String,
    model_id: String,
    sample_rate: u32,
    provider: String,
    precision: String,
}

#[tauri::command]
fn file_begin(
    mgr: State<'_, Arc<StudioManager>>,
    sample_rate: u32,
) -> Result<FileBeginInfo, String> {
    let mut guard = mgr.engine.lock();
    let eng = guard
        .as_mut()
        .ok_or_else(|| "Load a model before processing a file.".to_string())?;
    let info = eng.info();
    let job = ChunkedFileSession::begin(eng, sample_rate).map_err(|e| e.to_string())?;
    *mgr.chunk_job.lock() = Some(job);
    mgr.params.write().sandbox_busy = true;
    Ok(FileBeginInfo {
        kind: info.kind,
        model_id: info.id,
        sample_rate: info.sample_rate,
        provider: info.provider,
        precision: info.precision,
    })
}

#[tauri::command]
fn file_push(
    mgr: State<'_, Arc<StudioManager>>,
    left_b64: String,
    right_b64: Option<String>,
    last: bool,
) -> Result<ChunkedPushResult, String> {
    let left = unpack_pcm16_base64(&left_b64).map_err(|e| e.to_string())?;
    let right = match right_b64 {
        Some(rb) => Some(unpack_pcm16_base64(&rb).map_err(|e| e.to_string())?),
        None => None,
    };
    let mut eng_guard = mgr.engine.lock();
    let eng = eng_guard
        .as_mut()
        .ok_or_else(|| "Model unloaded during file processing.".to_string())?;
    let mut job_guard = mgr.chunk_job.lock();
    let job = job_guard
        .as_mut()
        .ok_or_else(|| "File job was interrupted.".to_string())?;
    let res = job
        .push(eng, &left, right.as_deref(), last)
        .map_err(|e| e.to_string());
    if last || res.is_err() {
        *job_guard = None;
        mgr.params.write().sandbox_busy = false;
    }
    res
}

#[tauri::command]
fn file_cancel(mgr: State<'_, Arc<StudioManager>>) {
    *mgr.chunk_job.lock() = None;
    mgr.params.write().sandbox_busy = false;
    if let Some(ref mut eng) = *mgr.engine.lock() {
        eng.reset();
    }
}

pub fn run() {
    let manager = Arc::new(StudioManager::new().expect("failed to initialize StudioManager"));
    let mgr_for_setup = manager.clone();
    let mgr_for_window = manager.clone();

    tauri::Builder::default()
        .manage(manager)
        .setup(move |app| {
            // Setup System Tray for silent background Mic -> Virtual Mic filtering
            let show_item =
                MenuItem::with_id(app, "show", "Open HarmoChrono Studio", true, None::<&str>)?;
            let toggle_item =
                MenuItem::with_id(app, "toggle", "Toggle Mic Processing", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_item, &toggle_item, &quit_item])?;

            let mgr_tray = mgr_for_setup.clone();
            let mut tray_builder = TrayIconBuilder::with_id("main-tray")
                .menu(&menu)
                .tooltip("HarmoChrono Studio")
                .on_menu_event(move |app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                    "toggle" => {
                        {
                            let mut st = mgr_tray.state.write();
                            if st.capturing && st.model_loaded.is_some() {
                                st.enabled = !st.enabled;
                            }
                        }
                        mgr_tray.sync_params();
                        mgr_tray.emit_state(app);
                    }
                    "quit" => {
                        mgr_tray.quitting.store(true, Ordering::Release);
                        mgr_tray.stop_capture_internal();
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        if let Some(win) = tray.app_handle().get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _ = tray_builder.build(app);

            // Spawn ~20 Hz live telemetry broadcaster while capturing
            let app_handle = app.handle().clone();
            let mgr_tick = mgr_for_setup.clone();
            tauri::async_runtime::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_millis(50));
                loop {
                    interval.tick().await;
                    if mgr_tick.quitting.load(Ordering::Relaxed) {
                        break;
                    }
                    if mgr_tick.state.read().capturing {
                        mgr_tick.emit_state(&app_handle);
                    }
                }
            });

            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let is_live = mgr_for_window.state.read().capturing;
                if is_live && !mgr_for_window.quitting.load(Ordering::Relaxed) {
                    // Keep filtering Mic -> Virtual Mic silently in background tray!
                    api.prevent_close();
                    let _ = window.hide();
                } else {
                    mgr_for_window.quitting.store(true, Ordering::Release);
                    mgr_for_window.stop_capture_internal();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_state,
            get_catalog,
            list_cached_models,
            list_audio_devices_cmd,
            create_virtual_mic,
            remove_virtual_mic,
            set_audio_routing,
            set_backend_prefs,
            start_capture,
            stop_capture,
            set_params,
            reset_stream,
            download_model,
            import_model_file,
            delete_cached_model,
            clear_cached_models,
            load_model,
            micro_bench,
            replay_last,
            back_to_live,
            tse_grab_sample,
            tse_pick_clip_file,
            tse_set_clip,
            tse_audition_clip,
            tse_lock_voice,
            tse_set_mode,
            tse_clear_voiceprint,
            pick_sandbox_file,
            process_native_file,
            cancel_native_file,
            export_native_wav,
            file_begin,
            file_push,
            file_cancel,
        ])
        .run(tauri::generate_context!())
        .expect("error while running HarmoChrono Studio");
}
