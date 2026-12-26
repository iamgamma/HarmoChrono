//! Native low-latency audio I/O (`cpal` WASAPI on Windows, ALSA/PipeWire on Linux),
//! automatic Virtual Microphone detection (VB-Cable, VoiceMeeter, Virtual Audio Cable, etc.),
//! lock-free real-time Mic -> Virtual Mic (+ optional Headphone Monitor) streaming pipeline,
//! and Windows MMCSS `"Pro Audio"` real-time thread priority boost.

use crate::dsp::{StereoPeakLimiter, StreamingResampler};
use crate::onnx_stream::{HarmoChronoSession, ModelTask};
use crate::ring::{
    create_stereo_spsc, ReplaySnapshot, StereoDelayLine, StereoSpscConsumer, StereoSpscProducer,
    VolatileReplayBuffer, VOICE_SAMPLE_SECONDS,
};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioIoError {
    #[error("Audio host error: {0}")]
    Host(String),
    #[error("Audio device not found: {0}")]
    DeviceNotFound(String),
    #[error("Stream build error: {0}")]
    StreamBuild(String),
    #[error("Stream play error: {0}")]
    StreamPlay(String),
    #[error("No live capture is active")]
    NotCapturing,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_input: bool,
    pub is_default: bool,
    pub is_virtual_mic: bool,
    pub default_sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInventory {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
    pub default_input_id: Option<String>,
    pub recommended_virtual_mic_id: Option<String>,
    pub default_monitor_id: Option<String>,
    pub virtual_mic_detected: bool,
}

/// Detect known Windows/macOS/Linux Virtual Microphone / Virtual Audio Cable playback endpoints.
pub fn is_virtual_mic_device(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "cable input",
        "vb-audio",
        "virtual audio cable",
        "voicemeeter",
        "hi-fi cable",
        "virtual cable",
        "vac ",
        "steam streaming microphone",
        "virtual mic",
        "virtual sink",
        "harmochrono_virtual",
        "harmochrono virtual",
        "null-sink",
        "easyeffects_sink",
        "noisetorch",
        "blackhole",
        "soundflower",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Pure selection logic given enumerated input/output device lists (100% unit-testable without hardware).
pub fn build_device_inventory(
    inputs: Vec<AudioDeviceInfo>,
    outputs: Vec<AudioDeviceInfo>,
) -> AudioDeviceInventory {
    let default_input_id = inputs
        .iter()
        .find(|d| d.is_default)
        .or_else(|| inputs.first())
        .map(|d| d.id.clone());

    let recommended_virtual_mic_id = outputs
        .iter()
        .find(|d| d.is_virtual_mic)
        .map(|d| d.id.clone());

    // Choose a physical speakers/headphones monitor device that is NOT the Virtual Mic cable
    let default_monitor_id = outputs
        .iter()
        .find(|d| d.is_default && !d.is_virtual_mic)
        .or_else(|| outputs.iter().find(|d| !d.is_virtual_mic))
        .or_else(|| outputs.first())
        .map(|d| d.id.clone());

    let virtual_mic_detected = recommended_virtual_mic_id.is_some();

    AudioDeviceInventory {
        inputs,
        outputs,
        default_input_id,
        recommended_virtual_mic_id,
        default_monitor_id,
        virtual_mic_detected,
    }
}

/// Enumerate all available input (Microphone) and output (Virtual Mic / Speakers / Headphones) devices.
pub fn list_audio_devices() -> AudioDeviceInventory {
    #[cfg(target_os = "linux")]
    {
        if let Some((inputs, outputs)) = crate::linux_audio::list_pulse_devices() {
            return build_device_inventory(inputs, outputs);
        }
    }

    let host = cpal::default_host();

    let default_in_name = host
        .default_input_device()
        .and_then(|d| d.name().ok());
    let default_out_name = host
        .default_output_device()
        .and_then(|d| d.name().ok());

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let cfg = dev.default_input_config().ok();
                let sr = cfg.as_ref().map(|c| c.sample_rate().0).unwrap_or(48_000);
                let ch = cfg.as_ref().map(|c| c.channels()).unwrap_or(1);
                let is_default = default_in_name.as_deref() == Some(name.as_str());
                inputs.push(AudioDeviceInfo {
                    id: name.clone(),
                    name,
                    is_input: true,
                    is_default,
                    is_virtual_mic: false,
                    default_sample_rate: sr,
                    channels: ch,
                });
            }
        }
    }

    let mut outputs = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let cfg = dev.default_output_config().ok();
                let sr = cfg.as_ref().map(|c| c.sample_rate().0).unwrap_or(48_000);
                let ch = cfg.as_ref().map(|c| c.channels()).unwrap_or(2);
                let is_default = default_out_name.as_deref() == Some(name.as_str());
                let is_virtual_mic = is_virtual_mic_device(&name);
                outputs.push(AudioDeviceInfo {
                    id: name.clone(),
                    name,
                    is_input: false,
                    is_default,
                    is_virtual_mic,
                    default_sample_rate: sr,
                    channels: ch,
                });
            }
        }
    }

    build_device_inventory(inputs, outputs)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveParams {
    pub enabled: bool,
    pub mode: String,
    pub wet: f32,
    pub vocal_gain: f32,
    pub music_gain: f32,
    pub compare_original: bool,
    pub monitor_enabled: bool,
    pub sandbox_busy: bool,
}

impl Default for LiveParams {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: "voice_clean".to_string(),
            wet: 1.0,
            vocal_gain: 0.0,
            music_gain: 1.0,
            compare_original: false,
            monitor_enabled: false,
            sandbox_busy: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveTelemetry {
    pub algorithmic_delay_ms: f64,
    pub hop_p50_ms: f64,
    pub hop_p95_ms: f64,
    pub block_p50_ms: f64,
    pub session_p95: f64,
    pub session_p99: f64,
    pub session_rtf: f64,
    pub blocks_processed: u64,
    pub dropped_blocks: u64,
    pub buffer_ms: f64,
    pub path_ms: Option<u64>,
    pub rtf: f64,
    pub underruns: u64,
    pub rms_in: f32,
    pub rms_out: f32,
    pub peak_in: f32,
    pub peak_out: f32,
    pub lim_db: f32,
    pub provider: String,
    pub precision: String,
    pub gpu_resident_state: bool,
    pub overload_warning: bool,
    pub fail_safe: bool,
    pub tsad_prob: f32,
    pub tsad_active: bool,
}

#[derive(Debug, Clone)]
pub struct RoutingSelection {
    pub input_device_id: Option<String>,
    pub output_device_id: Option<String>,
    pub monitor_device_id: Option<String>,
    pub monitor_enabled: bool,
}

fn find_input_device(id: Option<&str>) -> Result<Device, AudioIoError> {
    let host = cpal::default_host();
    if let Some(target) = id {
        if let Ok(devs) = host.input_devices() {
            for d in devs {
                if d.name().ok().as_deref() == Some(target) {
                    return Ok(d);
                }
            }
        }
    }
    host.default_input_device()
        .ok_or_else(|| AudioIoError::DeviceNotFound(id.unwrap_or("default input").to_string()))
}

fn find_output_device(id: Option<&str>) -> Result<Device, AudioIoError> {
    let host = cpal::default_host();
    if let Some(target) = id {
        if let Ok(devs) = host.output_devices() {
            for d in devs {
                if d.name().ok().as_deref() == Some(target) {
                    return Ok(d);
                }
            }
        }
    }
    host.default_output_device()
        .ok_or_else(|| AudioIoError::DeviceNotFound(id.unwrap_or("default output").to_string()))
}

fn build_input_stream(
    dev: &Device,
    mut prod: StereoSpscProducer,
) -> Result<(Stream, u32), AudioIoError> {
    let supported = dev
        .default_input_config()
        .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;
    let sr = supported.sample_rate().0;
    let ch = supported.channels() as usize;
    let fmt = supported.sample_format();
    let cfg: StreamConfig = supported.into();

    let err_fn = |err| eprintln!("[HarmoChrono AudioIn] stream error: {err}");

    let stream = match fmt {
        SampleFormat::F32 => dev.build_input_stream(
            &cfg,
            move |data: &[f32], _| {
                push_captured_samples(data, ch, &mut prod, |s| s);
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => dev.build_input_stream(
            &cfg,
            move |data: &[i16], _| {
                push_captured_samples(data, ch, &mut prod, |s| s as f32 / 32768.0);
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => dev.build_input_stream(
            &cfg,
            move |data: &[u16], _| {
                push_captured_samples(data, ch, &mut prod, |s| (s as f32 - 32768.0) / 32768.0);
            },
            err_fn,
            None,
        ),
        other => {
            return Err(AudioIoError::StreamBuild(format!(
                "Unsupported input sample format: {other:?}"
            )));
        }
    }
    .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

    stream
        .play()
        .map_err(|e| AudioIoError::StreamPlay(e.to_string()))?;
    Ok((stream, sr))
}

#[inline]
fn push_captured_samples<T: Copy, F: Fn(T) -> f32>(
    data: &[T],
    channels: usize,
    prod: &mut StereoSpscProducer,
    conv: F,
) {
    let mut stack_buf = [0.0_f32; 512]; // 256 stereo frames on stack (zero heap alloc!)
    let mut idx = 0;
    for frame in data.chunks_exact(channels.max(1)) {
        let l = conv(frame[0]);
        let r = if channels >= 2 { conv(frame[1]) } else { l };
        stack_buf[idx] = l;
        stack_buf[idx + 1] = r;
        idx += 2;
        if idx == stack_buf.len() {
            let _ = prod.push_interleaved(&stack_buf[..idx]);
            idx = 0;
        }
    }
    if idx > 0 {
        let _ = prod.push_interleaved(&stack_buf[..idx]);
    }
}

fn build_output_stream(
    dev: &Device,
    mut cons: StereoSpscConsumer,
    underrun_counter: Arc<std::sync::atomic::AtomicU64>,
    max_ring_frames: usize,
) -> Result<(Stream, u32), AudioIoError> {
    let supported = dev
        .default_output_config()
        .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;
    let sr = supported.sample_rate().0;
    let ch = supported.channels() as usize;
    let fmt = supported.sample_format();
    let cfg: StreamConfig = supported.into();

    let err_fn = |err| eprintln!("[HarmoChrono AudioOut] stream error: {err}");

    let stream = match fmt {
        SampleFormat::F32 => dev.build_output_stream(
            &cfg,
            move |data: &mut [f32], _| {
                pop_output_samples(
                    data,
                    ch,
                    &mut cons,
                    &underrun_counter,
                    max_ring_frames,
                    |s| s,
                );
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => dev.build_output_stream(
            &cfg,
            move |data: &mut [i16], _| {
                pop_output_samples(
                    data,
                    ch,
                    &mut cons,
                    &underrun_counter,
                    max_ring_frames,
                    |s| (s.clamp(-1.0, 1.0) * 32767.0) as i16,
                );
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => dev.build_output_stream(
            &cfg,
            move |data: &mut [u16], _| {
                pop_output_samples(
                    data,
                    ch,
                    &mut cons,
                    &underrun_counter,
                    max_ring_frames,
                    |s| ((s.clamp(-1.0, 1.0) * 32767.0) + 32768.0) as u16,
                );
            },
            err_fn,
            None,
        ),
        other => {
            return Err(AudioIoError::StreamBuild(format!(
                "Unsupported output sample format: {other:?}"
            )));
        }
    }
    .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

    stream
        .play()
        .map_err(|e| AudioIoError::StreamPlay(e.to_string()))?;
    Ok((stream, sr))
}

#[inline]
fn pop_output_samples<T: Copy, F: Fn(f32) -> T>(
    data: &mut [T],
    channels: usize,
    cons: &mut StereoSpscConsumer,
    underruns: &std::sync::atomic::AtomicU64,
    max_ring_frames: usize,
    conv: F,
) {
    let ch = channels.max(1);
    let needed_frames = data.len() / ch;
    let avail = cons.available_frames();
    if avail > max_ring_frames {
        let excess = avail - (max_ring_frames / 2).max(needed_frames);
        let _ = cons.discard_frames(excess);
    }

    let mut stack_buf = [0.0_f32; 512];
    let mut written_frames = 0;
    let mut had_underrun = false;

    while written_frames < needed_frames {
        let chunk_frames = (needed_frames - written_frames).min(256);
        let popped = cons.pop_interleaved(&mut stack_buf[..chunk_frames * 2]);
        if popped < chunk_frames {
            had_underrun = true;
            stack_buf[popped * 2..chunk_frames * 2].fill(0.0);
        }
        for i in 0..chunk_frames {
            let l = stack_buf[2 * i];
            let r = stack_buf[2 * i + 1];
            let base = (written_frames + i) * ch;
            if ch == 1 {
                data[base] = conv(0.5 * (l + r));
            } else {
                data[base] = conv(l);
                data[base + 1] = conv(r);
                for extra in 2..ch {
                    data[base + extra] = conv(0.0);
                }
            }
        }
        written_frames += chunk_frames;
    }

    if had_underrun && avail > 0 {
        underruns.fetch_add(1, Ordering::Relaxed);
    }
}

/// Active live Microphone -> ONNX Engine -> Virtual Mic (+ optional Monitor) session.
///
/// All `cpal::Stream` handles are created, owned, and dropped exclusively on the dedicated
/// real-time worker thread (required for Windows WASAPI COM STA safety & makes `LiveAudioSession: Send + Sync`).
pub struct LiveAudioSession {
    stop_flag: Arc<AtomicBool>,
    reset_flag: Arc<AtomicBool>,
    replay_buf: Arc<Mutex<VolatileReplayBuffer>>,
    telemetry: Arc<RwLock<LiveTelemetry>>,
    worker: Option<JoinHandle<()>>,
    pub input_name: String,
    pub output_name: String,
    pub output_is_virtual_mic: bool,
    pub input_rate: u32,
    pub output_rate: u32,
}

impl LiveAudioSession {
    pub fn start(
        routing: &RoutingSelection,
        params: Arc<RwLock<LiveParams>>,
        engine_slot: Arc<Mutex<Option<HarmoChronoSession>>>,
    ) -> Result<Self, AudioIoError> {
        let routing_owned = routing.clone();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let reset_flag = Arc::new(AtomicBool::new(false));
        let replay_buf = Arc::new(Mutex::new(VolatileReplayBuffer::new(
            48_000,
            VOICE_SAMPLE_SECONDS,
        )));
        let telemetry = Arc::new(RwLock::new(LiveTelemetry::default()));

        let stop_c = stop_flag.clone();
        let reset_c = reset_flag.clone();
        let replay_c = replay_buf.clone();
        let tel_c = telemetry.clone();

        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(String, String, bool, u32, u32), AudioIoError>>(1);

        let worker = thread::Builder::new()
            .name("hc-realtime-infer".to_string())
            .spawn(move || {
                #[cfg(target_os = "windows")]
                let mmcss_guard = WindowsMmcssGuard::enter_pro_audio();

                #[cfg(target_os = "linux")]
                let use_pulse = {
                    let in_pulse = routing_owned
                        .input_device_id
                        .as_deref()
                        .is_some_and(|id| id.starts_with(crate::linux_audio::PULSE_ID_PREFIX));
                    let out_pulse = routing_owned
                        .output_device_id
                        .as_deref()
                        .is_some_and(|id| id.starts_with(crate::linux_audio::PULSE_ID_PREFIX));
                    (in_pulse || out_pulse || (routing_owned.input_device_id.is_none() && routing_owned.output_device_id.is_none()))
                        && crate::linux_audio::is_pulse_available()
                };

                #[cfg(target_os = "linux")]
                if use_pulse {
                    let pulse_init = (|| -> Result<_, AudioIoError> {
                        let in_dev_name = crate::linux_audio::strip_pulse_prefix(
                            routing_owned.input_device_id.as_deref(),
                        );
                        let out_dev_name = crate::linux_audio::strip_pulse_prefix(
                            routing_owned.output_device_id.as_deref(),
                        );
                        let mon_dev_name = crate::linux_audio::strip_pulse_prefix(
                            routing_owned.monitor_device_id.as_deref(),
                        );

                        let in_rate = 48_000_u32;
                        let out_rate = 48_000_u32;
                        let max_out_frames = ((out_rate as f64) * 0.16) as usize;

                        let (in_prod, in_cons) = create_stereo_spsc(48_000);
                        let (out_prod, out_cons) = create_stereo_spsc(48_000);
                        let underruns = Arc::new(std::sync::atomic::AtomicU64::new(0));

                        let cap_handle = crate::linux_audio::spawn_pulse_capture(
                            in_dev_name,
                            in_rate,
                            in_prod,
                            stop_c.clone(),
                        )?;
                        let out_handle = crate::linux_audio::spawn_pulse_playback(
                            out_dev_name,
                            "Processed Output",
                            out_rate,
                            out_cons,
                            underruns.clone(),
                            max_out_frames,
                            stop_c.clone(),
                        )?;

                        let mut mon_prod_opt: Option<(StereoSpscProducer, u32)> = None;
                        let mut mon_handle_opt: Option<JoinHandle<()>> = None;
                        if let Some(mon_name) = mon_dev_name {
                            if Some(mon_name) != out_dev_name {
                                let (mp, mc) = create_stereo_spsc(48_000);
                                let mon_u = Arc::new(std::sync::atomic::AtomicU64::new(0));
                                if let Ok(mh) = crate::linux_audio::spawn_pulse_playback(
                                    Some(mon_name),
                                    "Headphone Monitor",
                                    out_rate,
                                    mc,
                                    mon_u,
                                    max_out_frames,
                                    stop_c.clone(),
                                ) {
                                    mon_prod_opt = Some((mp, out_rate));
                                    mon_handle_opt = Some(mh);
                                }
                            }
                        }

                        let input_name = in_dev_name.unwrap_or("Default Microphone").to_string();
                        let output_name = out_dev_name.unwrap_or("Default Output").to_string();
                        let output_is_virtual_mic = is_virtual_mic_device(&output_name);
                        *replay_c.lock() =
                            VolatileReplayBuffer::new(out_rate, VOICE_SAMPLE_SECONDS);
                        Ok((
                            input_name,
                            output_name,
                            output_is_virtual_mic,
                            in_rate,
                            out_rate,
                            cap_handle,
                            out_handle,
                            mon_handle_opt,
                            in_cons,
                            out_prod,
                            mon_prod_opt,
                            underruns,
                        ))
                    })();

                    match pulse_init {
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                        }
                        Ok((
                            input_name,
                            output_name,
                            output_is_virtual_mic,
                            in_rate,
                            out_rate,
                            cap_handle,
                            out_handle,
                            mon_handle_opt,
                            mut in_cons,
                            mut out_prod,
                            mut mon_prod_opt,
                            underruns,
                        )) => {
                            let _ = ready_tx.send(Ok((
                                input_name,
                                output_name,
                                output_is_virtual_mic,
                                in_rate,
                                out_rate,
                            )));
                            run_realtime_loop(
                                in_rate,
                                out_rate,
                                &mut in_cons,
                                &mut out_prod,
                                &mut mon_prod_opt,
                                &stop_c,
                                &reset_c,
                                &params,
                                &engine_slot,
                                &replay_c,
                                &tel_c,
                                &underruns,
                            );
                            let _ = cap_handle.join();
                            let _ = out_handle.join();
                            if let Some(mh) = mon_handle_opt {
                                let _ = mh.join();
                            }
                        }
                    }
                    return;
                }

                let init = (|| -> Result<_, AudioIoError> {
                    let in_dev = find_input_device(routing_owned.input_device_id.as_deref())?;
                    let out_dev = find_output_device(routing_owned.output_device_id.as_deref())?;
                    let input_name = in_dev.name().unwrap_or_else(|_| "Microphone".to_string());
                    let output_name = out_dev.name().unwrap_or_else(|_| "Audio Output".to_string());
                    let output_is_virtual_mic = is_virtual_mic_device(&output_name);

                    let (in_prod, in_cons) = create_stereo_spsc(48_000);
                    let (out_prod, out_cons) = create_stereo_spsc(48_000);
                    let underruns = Arc::new(std::sync::atomic::AtomicU64::new(0));

                    let (in_stream, in_rate) = build_input_stream(&in_dev, in_prod)?;
                    let max_out_frames = ((in_rate as f64) * 0.16) as usize;
                    let (out_stream, out_rate) =
                        build_output_stream(&out_dev, out_cons, underruns.clone(), max_out_frames)?;

                    let mut mon_prod_opt: Option<(StereoSpscProducer, u32)> = None;
                    let mut mon_stream_opt: Option<Stream> = None;
                    if let Some(ref mon_id) = routing_owned.monitor_device_id {
                        if mon_id != &output_name {
                            if let Ok(mon_dev) = find_output_device(Some(mon_id)) {
                                let (mp, mc) = create_stereo_spsc(48_000);
                                let mon_underruns = Arc::new(std::sync::atomic::AtomicU64::new(0));
                                if let Ok((ms, msr)) =
                                    build_output_stream(&mon_dev, mc, mon_underruns, max_out_frames)
                                {
                                    mon_prod_opt = Some((mp, msr));
                                    mon_stream_opt = Some(ms);
                                }
                            }
                        }
                    }

                    *replay_c.lock() = VolatileReplayBuffer::new(out_rate, VOICE_SAMPLE_SECONDS);
                    Ok((
                        input_name,
                        output_name,
                        output_is_virtual_mic,
                        in_rate,
                        out_rate,
                        in_stream,
                        out_stream,
                        mon_stream_opt,
                        in_cons,
                        out_prod,
                        mon_prod_opt,
                        underruns,
                    ))
                })();

                match init {
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                    Ok((
                        input_name,
                        output_name,
                        output_is_virtual_mic,
                        in_rate,
                        out_rate,
                        _in_stream,
                        _out_stream,
                        _mon_stream,
                        mut in_cons,
                        mut out_prod,
                        mut mon_prod_opt,
                        underruns,
                    )) => {
                        let _ = ready_tx.send(Ok((
                            input_name,
                            output_name,
                            output_is_virtual_mic,
                            in_rate,
                            out_rate,
                        )));
                        run_realtime_loop(
                            in_rate,
                            out_rate,
                            &mut in_cons,
                            &mut out_prod,
                            &mut mon_prod_opt,
                            &stop_c,
                            &reset_c,
                            &params,
                            &engine_slot,
                            &replay_c,
                            &tel_c,
                            &underruns,
                        );
                    }
                }

                #[cfg(target_os = "windows")]
                drop(mmcss_guard);
            })
            .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

        let (input_name, output_name, output_is_virtual_mic, input_rate, output_rate) = ready_rx
            .recv()
            .map_err(|_| AudioIoError::StreamBuild("Audio thread exited before initialization".into()))??;

        Ok(Self {
            stop_flag,
            reset_flag,
            replay_buf,
            telemetry,
            worker: Some(worker),
            input_name,
            output_name,
            output_is_virtual_mic,
            input_rate,
            output_rate,
        })
    }

    pub fn telemetry(&self) -> LiveTelemetry {
        self.telemetry.read().clone()
    }

    pub fn request_reset(&self, clear_replay: bool) {
        self.reset_flag.store(true, Ordering::Release);
        if clear_replay {
            self.replay_buf.lock().clear();
        }
    }

    pub fn snapshot_replay(&self, which: &str, seconds: f64) -> ReplaySnapshot {
        self.replay_buf.lock().snapshot(which, seconds)
    }

    pub fn stop(mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.replay_buf.lock().clear();
    }
}

impl Drop for LiveAudioSession {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.replay_buf.lock().clear();
    }
}

/// Play a short volatile snapshot (5s Replay or Voice Lock Audition) on the chosen Monitor device
/// without interrupting the live Virtual Mic stream! Owns its `cpal::Stream` on a dedicated thread
/// so `OneShotPlayback: Send + Sync`.
pub struct OneShotPlayback {
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl OneShotPlayback {
    pub fn play(
        device_id: Option<&str>,
        snapshot: &ReplaySnapshot,
        on_done: impl FnOnce() + Send + 'static,
    ) -> Result<Self, AudioIoError> {
        #[cfg(target_os = "linux")]
        {
            let use_pulse = device_id
                .is_none_or(|id| id.starts_with(crate::linux_audio::PULSE_ID_PREFIX))
                && crate::linux_audio::is_pulse_available();
            if use_pulse {
                let stop_flag = Arc::new(AtomicBool::new(false));
                let dev_name = crate::linux_audio::strip_pulse_prefix(device_id);
                let worker = crate::linux_audio::spawn_pulse_oneshot(
                    dev_name,
                    snapshot,
                    stop_flag.clone(),
                    on_done,
                )?;
                return Ok(Self {
                    stop_flag,
                    worker: Some(worker),
                });
            }
        }

        let dev_id = device_id.map(|s| s.to_string());
        let snap = snapshot.clone();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_c = stop_flag.clone();
        let finished = Arc::new(AtomicBool::new(false));
        let finished_c = finished.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), AudioIoError>>(1);

        let worker = thread::Builder::new()
            .name("hc-monitor-replay".to_string())
            .spawn(move || {
                let build_res = (|| -> Result<Stream, AudioIoError> {
                    let dev = find_output_device(dev_id.as_deref())?;
                    let supported = dev
                        .default_output_config()
                        .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;
                    let out_sr = supported.sample_rate().0;
                    let ch = supported.channels() as usize;
                    let fmt = supported.sample_format();
                    let cfg: StreamConfig = supported.into();

                    let left = crate::dsp::resample_mono(&snap.left, snap.sample_rate, out_sr)
                        .unwrap_or_else(|_| snap.left.clone());
                    let right = crate::dsp::resample_mono(&snap.right, snap.sample_rate, out_sr)
                        .unwrap_or_else(|_| snap.right.clone());
                    let total = left.len().min(right.len());

                    let mut pos = 0_usize;
                    let fin_inner = finished_c.clone();
                    let mut done_cb = Some(move || {
                        fin_inner.store(true, Ordering::Release);
                        on_done();
                    });
                    let stop_inner = stop_c.clone();
                    let err_fn = |err| eprintln!("[HarmoChrono Replay] stream error: {err}");

                    let stream = match fmt {
                        SampleFormat::F32 => dev.build_output_stream(
                            &cfg,
                            move |data: &mut [f32], _| {
                                fill_oneshot(data, ch, &left, &right, total, &mut pos, &stop_inner, &mut done_cb, |s| s);
                            },
                            err_fn,
                            None,
                        ),
                        SampleFormat::I16 => dev.build_output_stream(
                            &cfg,
                            move |data: &mut [i16], _| {
                                fill_oneshot(data, ch, &left, &right, total, &mut pos, &stop_inner, &mut done_cb, |s| {
                                    (s.clamp(-1.0, 1.0) * 32767.0) as i16
                                });
                            },
                            err_fn,
                            None,
                        ),
                        SampleFormat::U16 => dev.build_output_stream(
                            &cfg,
                            move |data: &mut [u16], _| {
                                fill_oneshot(data, ch, &left, &right, total, &mut pos, &stop_inner, &mut done_cb, |s| {
                                    ((s.clamp(-1.0, 1.0) * 32767.0) + 32768.0) as u16
                                });
                            },
                            err_fn,
                            None,
                        ),
                        other => {
                            return Err(AudioIoError::StreamBuild(format!(
                                "Unsupported monitor format: {other:?}"
                            )));
                        }
                    }
                    .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

                    stream
                        .play()
                        .map_err(|e| AudioIoError::StreamPlay(e.to_string()))?;
                    Ok(stream)
                })();

                match build_res {
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                    Ok(_stream) => {
                        let _ = ready_tx.send(Ok(()));
                        while !stop_c.load(Ordering::Relaxed) && !finished_c.load(Ordering::Relaxed)
                        {
                            thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

        ready_rx
            .recv()
            .map_err(|_| AudioIoError::StreamBuild("Monitor playback thread failed".into()))??;

        Ok(Self {
            stop_flag,
            worker: Some(worker),
        })
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Release);
    }
}

impl Drop for OneShotPlayback {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn fill_oneshot<T: Copy, F: Fn(f32) -> T, C: FnOnce()>(
    data: &mut [T],
    channels: usize,
    left: &[f32],
    right: &[f32],
    total: usize,
    pos: &mut usize,
    stop: &AtomicBool,
    done_cb: &mut Option<C>,
    conv: F,
) {
    let ch = channels.max(1);
    let frames = data.len() / ch;
    for i in 0..frames {
        let (l, r) = if !stop.load(Ordering::Relaxed) && *pos < total {
            let p = *pos;
            *pos += 1;
            (left[p], right[p])
        } else {
            if let Some(cb) = done_cb.take() {
                cb();
            }
            (0.0, 0.0)
        };
        let base = i * ch;
        if ch == 1 {
            data[base] = conv(0.5 * (l + r));
        } else {
            data[base] = conv(l);
            data[base + 1] = conv(r);
            for k in 2..ch {
                data[base + k] = conv(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_realtime_loop(
    in_rate: u32,
    out_rate: u32,
    in_cons: &mut StereoSpscConsumer,
    out_prod: &mut StereoSpscProducer,
    mon_prod_opt: &mut Option<(StereoSpscProducer, u32)>,
    stop_flag: &AtomicBool,
    reset_flag: &AtomicBool,
    params_lock: &RwLock<LiveParams>,
    engine_slot: &Mutex<Option<HarmoChronoSession>>,
    replay_buf: &Mutex<VolatileReplayBuffer>,
    telemetry_lock: &RwLock<LiveTelemetry>,
    underruns: &std::sync::atomic::AtomicU64,
) {
    let mut active_model_rate = 0_u32;
    let mut in_res_l = StreamingResampler::new(in_rate, in_rate).unwrap();
    let mut in_res_r = StreamingResampler::new(in_rate, in_rate).unwrap();
    let mut out_res_l = StreamingResampler::new(in_rate, out_rate).unwrap();
    let mut out_res_r = StreamingResampler::new(in_rate, out_rate).unwrap();
    let mut dry_res_l = StreamingResampler::new(in_rate, out_rate).unwrap();
    let mut dry_res_r = StreamingResampler::new(in_rate, out_rate).unwrap();
    let mut mon_res_l = mon_prod_opt
        .as_ref()
        .map(|(_, sr)| StreamingResampler::new(out_rate, *sr).unwrap());
    let mut mon_res_r = mon_prod_opt
        .as_ref()
        .map(|(_, sr)| StreamingResampler::new(out_rate, *sr).unwrap());

    let mut limiter = StereoPeakLimiter::studio_default(out_rate);
    let mut passthrough_delay = StereoDelayLine::new(0);

    // Pre-allocated staging & scratch buffers
    let mut pop_l = vec![0.0_f32; 512];
    let mut pop_r = vec![0.0_f32; 512];
    let mut res_tmp_l = Vec::with_capacity(1024);
    let mut res_tmp_r = Vec::with_capacity(1024);
    let mut stage_l = Vec::with_capacity(8192);
    let mut stage_r = Vec::with_capacity(8192);
    let mut out_tmp_l = Vec::with_capacity(4096);
    let mut out_tmp_r = Vec::with_capacity(4096);
    let mut dry_tmp_l = Vec::with_capacity(4096);
    let mut dry_tmp_r = Vec::with_capacity(4096);
    let mut mon_tmp_l = Vec::with_capacity(4096);
    let mut mon_tmp_r = Vec::with_capacity(4096);

    let mut recent_hop_ms: Vec<f64> = Vec::with_capacity(32);
    let mut service_bins = vec![0_u32; 2001]; // 0.05 ms buckets for live session P99
    let mut blocks_processed = 0_u64;
    let mut dropped_blocks = 0_u64;
    let mut total_service_ms = 0.0_f64;
    let mut overload_streak = 0_u32;
    let mut fail_safe = false;
    let mut last_tel_emit = Instant::now();
    let mut acc_in_sq = 0.0_f64;
    let mut acc_out_sq = 0.0_f64;
    let mut acc_peak_in = 0.0_f32;
    let mut acc_peak_out = 0.0_f32;
    let mut acc_samples = 0_usize;

    while !stop_flag.load(Ordering::Relaxed) {
        if reset_flag.swap(false, Ordering::AcqRel) {
            stage_l.clear();
            stage_r.clear();
            limiter.reset();
            passthrough_delay.reset();
            in_res_l.reset();
            in_res_r.reset();
            out_res_l.reset();
            out_res_r.reset();
            dry_res_l.reset();
            dry_res_r.reset();
            recent_hop_ms.clear();
            service_bins.fill(0);
            blocks_processed = 0;
            dropped_blocks = 0;
            total_service_ms = 0.0;
            overload_streak = 0;
            fail_safe = false;
            if let Some(ref mut eng) = *engine_slot.lock() {
                eng.reset();
            }
        }

        // Bound input backlog so clock drift or CPU spikes never cause unbounded latency
        let max_in_frames = (in_rate as usize) / 6; // ~166 ms cap
        if in_cons.available_frames() > max_in_frames {
            let drop_n = in_cons.available_frames() - (in_rate as usize / 20);
            let _ = in_cons.discard_frames(drop_n);
            dropped_blocks += 1;
        }

        let got = in_cons.pop_planar(&mut pop_l, &mut pop_r);
        if got == 0 {
            thread::sleep(Duration::from_millis(2));
            continue;
        }

        // Track raw input levels
        for i in 0..got {
            let s = 0.5 * (pop_l[i] + pop_r[i]);
            acc_in_sq += (s as f64) * (s as f64);
            acc_peak_in = acc_peak_in.max(pop_l[i].abs().max(pop_r[i].abs()));
        }

        let p = params_lock.read().clone();
        let mut guard = engine_slot.lock();
        let has_engine = guard.is_some();
        let should_process = p.enabled && !p.sandbox_busy && !fail_safe && has_engine;

        let target_rate = if let Some(ref eng) = *guard {
            eng.geometry().sample_rate
        } else {
            out_rate
        };

        if target_rate != active_model_rate {
            active_model_rate = target_rate;
            in_res_l = StreamingResampler::new(in_rate, active_model_rate).unwrap();
            in_res_r = StreamingResampler::new(in_rate, active_model_rate).unwrap();
            out_res_l = StreamingResampler::new(active_model_rate, out_rate).unwrap();
            out_res_r = StreamingResampler::new(active_model_rate, out_rate).unwrap();
            dry_res_l = StreamingResampler::new(active_model_rate, out_rate).unwrap();
            dry_res_r = StreamingResampler::new(active_model_rate, out_rate).unwrap();
            stage_l.clear();
            stage_r.clear();
        }

        let _ = in_res_l.push_into(&pop_l[..got], false, &mut res_tmp_l);
        let _ = in_res_r.push_into(&pop_r[..got], false, &mut res_tmp_r);
        stage_l.extend_from_slice(&res_tmp_l);
        stage_r.extend_from_slice(&res_tmp_r);

        let stride = if let Some(ref eng) = *guard {
            eng.block_samples()
        } else {
            (active_model_rate as usize / 100).max(160) // 10 ms passthrough chunk
        };

        let mut last_tsad = 0.0_f32;
        let mut last_provider = "-".to_string();
        let mut last_precision = "-".to_string();
        let mut last_gpu = false;
        let mut last_delay_ms = 0.0_f64;
        let mut last_block_frames = 1_usize;

        while stage_l.len() >= stride && stage_r.len() >= stride {
            let (proc_l, proc_r, dry_l, dry_r): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) =
                if should_process {
                    if let Some(ref mut eng) = *guard {
                        let info = eng.info();
                        last_provider = info.provider;
                        last_precision = info.precision;
                        last_gpu = info.gpu_resident_state;
                        last_delay_ms = info.algorithmic_delay_ms;
                        last_block_frames = info.block_frames;

                        let t0 = Instant::now();
                        let res = if eng.task() == ModelTask::Separate {
                            eng.process_block(&[&stage_l[..stride], &stage_r[..stride]])
                        } else {
                            let mono: Vec<f32> = (0..stride)
                                .map(|i| 0.5 * (stage_l[i] + stage_r[i]))
                                .collect();
                            eng.process_block(&[&mono])
                        };
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let hop_ms = elapsed_ms / last_block_frames as f64;
                        blocks_processed += 1;
                        total_service_ms += elapsed_ms;
                        let bucket = ((hop_ms * 20.0).round() as usize).min(service_bins.len() - 1);
                        service_bins[bucket] = service_bins[bucket].saturating_add(1);
                        if recent_hop_ms.len() >= 30 {
                            recent_hop_ms.remove(0);
                        }
                        recent_hop_ms.push(hop_ms);

                        let rolling_rtf = recent_hop_ms.iter().sum::<f64>()
                            / (recent_hop_ms.len() as f64 * 10.0);
                        if rolling_rtf > 1.15 {
                            overload_streak += 1;
                            if overload_streak >= 15 {
                                fail_safe = true;
                            }
                        } else {
                            overload_streak = 0;
                        }

                        match res {
                            Ok(step) => {
                                last_tsad = step.tsad_prob;
                                if eng.task() == ModelTask::Separate {
                                    let vl = &step.out_a[0];
                                    let vr = &step.out_a[1];
                                    let al = &step.out_b[0];
                                    let ar = &step.out_b[1];
                                    let mut ml = vec![0.0_f32; stride];
                                    let mut mr = vec![0.0_f32; stride];
                                    let mut orig_l = vec![0.0_f32; stride];
                                    let mut orig_r = vec![0.0_f32; stride];
                                    for i in 0..stride {
                                        orig_l[i] = vl[i] + al[i];
                                        orig_r[i] = vr[i] + ar[i];
                                        if p.compare_original {
                                            ml[i] = orig_l[i];
                                            mr[i] = orig_r[i];
                                        } else {
                                            ml[i] = p.vocal_gain * vl[i] + p.music_gain * al[i];
                                            mr[i] = p.vocal_gain * vr[i] + p.music_gain * ar[i];
                                        }
                                    }
                                    (ml, mr, orig_l, orig_r)
                                } else {
                                    let pr = &step.out_a[0];
                                    let dr = &step.out_b[0];
                                    let mut mixed = vec![0.0_f32; stride];
                                    for i in 0..stride {
                                        mixed[i] = if p.compare_original {
                                            dr[i]
                                        } else {
                                            dr[i] + p.wet * (pr[i] - dr[i])
                                        };
                                    }
                                    (mixed.clone(), mixed, dr.clone(), dr.clone())
                                }
                            }
                            Err(_) => {
                                fail_safe = true;
                                (
                                    stage_l[..stride].to_vec(),
                                    stage_r[..stride].to_vec(),
                                    stage_l[..stride].to_vec(),
                                    stage_r[..stride].to_vec(),
                                )
                            }
                        }
                    } else {
                        (
                            stage_l[..stride].to_vec(),
                            stage_r[..stride].to_vec(),
                            stage_l[..stride].to_vec(),
                            stage_r[..stride].to_vec(),
                        )
                    }
                } else {
                    if let Some(ref eng) = *guard {
                        let info = eng.info();
                        last_provider = info.provider;
                        last_precision = info.precision;
                        last_gpu = info.gpu_resident_state;
                        last_delay_ms = info.algorithmic_delay_ms;
                        last_block_frames = info.block_frames;
                    }
                    (
                        stage_l[..stride].to_vec(),
                        stage_r[..stride].to_vec(),
                        stage_l[..stride].to_vec(),
                        stage_r[..stride].to_vec(),
                    )
                };

            stage_l.drain(0..stride);
            stage_r.drain(0..stride);

            // Resample processed & aligned dry back to primary output (Virtual Mic) sample rate
            let _ = out_res_l.push_into(&proc_l, false, &mut out_tmp_l);
            let _ = out_res_r.push_into(&proc_r, false, &mut out_tmp_r);
            let _ = dry_res_l.push_into(&dry_l, false, &mut dry_tmp_l);
            let _ = dry_res_r.push_into(&dry_r, false, &mut dry_tmp_r);

            let n_out = out_tmp_l.len().min(out_tmp_r.len());
            if n_out > 0 {
                limiter.process_in_place(&mut out_tmp_l[..n_out], &mut out_tmp_r[..n_out]);
                for i in 0..n_out {
                    let s = 0.5 * (out_tmp_l[i] + out_tmp_r[i]);
                    acc_out_sq += (s as f64) * (s as f64);
                    acc_peak_out = acc_peak_out.max(out_tmp_l[i].abs().max(out_tmp_r[i].abs()));
                }
                acc_samples += n_out;

                // Record 10-second volatile A/B Replay & Voice Lock buffer
                let n_dry = dry_tmp_l.len().min(dry_tmp_r.len()).min(n_out);
                if n_dry > 0 {
                    replay_buf.lock().append(
                        &dry_tmp_l[..n_dry],
                        &dry_tmp_r[..n_dry],
                        &out_tmp_l[..n_dry],
                        &out_tmp_r[..n_dry],
                    );
                }

                // Feed primary output (Virtual Mic!) continuously
                let _ = out_prod.push_planar(&out_tmp_l[..n_out], &out_tmp_r[..n_out]);

                // Optionally mirror to independent Headphone Monitor when enabled
                if p.monitor_enabled {
                    if let Some((ref mut mp, _)) = mon_prod_opt {
                        if let (Some(ref mut ml), Some(ref mut mr)) = (&mut mon_res_l, &mut mon_res_r)
                        {
                            let _ = ml.push_into(&out_tmp_l[..n_out], false, &mut mon_tmp_l);
                            let _ = mr.push_into(&out_tmp_r[..n_out], false, &mut mon_tmp_r);
                            let nm = mon_tmp_l.len().min(mon_tmp_r.len());
                            if nm > 0 {
                                let _ = mp.push_planar(&mon_tmp_l[..nm], &mon_tmp_r[..nm]);
                            }
                        }
                    }
                }
            }
        }
        drop(guard);

        // Update telemetry at ~20 Hz (50 ms)
        if last_tel_emit.elapsed() >= Duration::from_millis(50) {
            last_tel_emit = Instant::now();
            let n = acc_samples.max(1) as f64;
            let rms_in = (acc_in_sq / n).sqrt() as f32;
            let rms_out = (acc_out_sq / n).sqrt() as f32;
            let mut sorted = recent_hop_ms.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let hop_p50 = if sorted.is_empty() {
                0.0
            } else {
                sorted[sorted.len() / 2]
            };
            let hop_p95 = if sorted.is_empty() {
                0.0
            } else {
                sorted[((sorted.len() as f64 * 0.95).floor() as usize).min(sorted.len() - 1)]
            };
            let rtf = if sorted.is_empty() {
                0.0
            } else {
                sorted.iter().sum::<f64>() / (sorted.len() as f64 * 10.0)
            };
            let session_p99 = histogram_percentile(&service_bins, blocks_processed, 0.99);
            let session_p95 = histogram_percentile(&service_bins, blocks_processed, 0.95);
            let session_rtf = if blocks_processed > 0 {
                total_service_ms / (blocks_processed as f64 * last_block_frames as f64 * 10.0)
            } else {
                0.0
            };
            let buf_frames = out_prod.available_frames();
            let ring_filled_est = (48_000_usize).saturating_sub(buf_frames);
            let buffer_ms = (ring_filled_est as f64 * 1000.0) / out_rate.max(1) as f64;
            let path_ms = if should_process {
                Some((last_delay_ms + buffer_ms.min(60.0)).round() as u64)
            } else {
                None
            };

            let mut t = telemetry_lock.write();
            t.algorithmic_delay_ms = last_delay_ms;
            t.hop_p50_ms = hop_p50;
            t.hop_p95_ms = hop_p95;
            t.block_p50_ms = hop_p50 * last_block_frames as f64;
            t.session_p95 = session_p95;
            t.session_p99 = session_p99;
            t.session_rtf = session_rtf;
            t.blocks_processed = blocks_processed;
            t.dropped_blocks = dropped_blocks;
            t.buffer_ms = buffer_ms.min(200.0);
            t.path_ms = path_ms;
            t.rtf = rtf;
            t.underruns = underruns.load(Ordering::Relaxed);
            t.rms_in = rms_in;
            t.rms_out = rms_out;
            t.peak_in = acc_peak_in;
            t.peak_out = acc_peak_out;
            t.lim_db = limiter.last_reduction_db();
            t.provider = last_provider;
            t.precision = last_precision;
            t.gpu_resident_state = last_gpu;
            t.overload_warning = rtf > 0.85;
            t.fail_safe = fail_safe;
            t.tsad_prob = last_tsad;
            t.tsad_active = last_tsad >= 0.5;

            acc_in_sq = 0.0;
            acc_out_sq = 0.0;
            acc_peak_in = 0.0;
            acc_peak_out = 0.0;
            acc_samples = 0;
        }
    }
}

fn histogram_percentile(bins: &[u32], total: u64, q: f64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mut rank = ((total as f64) * q).ceil() as i64;
    for (i, &cnt) in bins.iter().enumerate() {
        rank -= cnt as i64;
        if rank <= 0 {
            return i as f64 / 20.0;
        }
    }
    0.0
}

#[cfg(target_os = "windows")]
struct WindowsMmcssGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(target_os = "windows")]
impl WindowsMmcssGuard {
    fn enter_pro_audio() -> Self {
        use windows_sys::Win32::System::Threading::AvSetMmThreadCharacteristicsW;
        let task_name: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
        let mut task_index: u32 = 0;
        let handle = unsafe { AvSetMmThreadCharacteristicsW(task_name.as_ptr(), &mut task_index) };
        Self { handle }
    }
}

#[cfg(target_os = "windows")]
impl Drop for WindowsMmcssGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                windows_sys::Win32::System::Threading::AvRevertMmThreadCharacteristics(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_virtual_mic_detection_and_routing() {
        assert!(is_virtual_mic_device("CABLE Input (VB-Audio Virtual Cable)"));
        assert!(is_virtual_mic_device("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)"));
        assert!(is_virtual_mic_device("Line 1 (Virtual Audio Cable)"));
        assert!(is_virtual_mic_device("Hi-Fi Cable Input (VB-Audio Hi-Fi Cable)"));
        assert!(!is_virtual_mic_device("Speakers (Realtek(R) Audio)"));
        assert!(!is_virtual_mic_device("Headphones (WH-1000XM5)"));
        assert!(!is_virtual_mic_device("Microphone (HyperX QuadCast)"));

        let inputs = vec![AudioDeviceInfo {
            id: "Microphone (HyperX QuadCast)".into(),
            name: "Microphone (HyperX QuadCast)".into(),
            is_input: true,
            is_default: true,
            is_virtual_mic: false,
            default_sample_rate: 48_000,
            channels: 1,
        }];
        let outputs = vec![
            AudioDeviceInfo {
                id: "Speakers (Realtek(R) Audio)".into(),
                name: "Speakers (Realtek(R) Audio)".into(),
                is_input: false,
                is_default: true,
                is_virtual_mic: false,
                default_sample_rate: 48_000,
                channels: 2,
            },
            AudioDeviceInfo {
                id: "CABLE Input (VB-Audio Virtual Cable)".into(),
                name: "CABLE Input (VB-Audio Virtual Cable)".into(),
                is_input: false,
                is_default: false,
                is_virtual_mic: true,
                default_sample_rate: 48_000,
                channels: 2,
            },
        ];

        let inv = build_device_inventory(inputs, outputs);
        assert!(inv.virtual_mic_detected);
        assert_eq!(
            inv.default_input_id.as_deref(),
            Some("Microphone (HyperX QuadCast)")
        );
        assert_eq!(
            inv.recommended_virtual_mic_id.as_deref(),
            Some("CABLE Input (VB-Audio Virtual Cable)")
        );
        assert_eq!(
            inv.default_monitor_id.as_deref(),
            Some("Speakers (Realtek(R) Audio)")
        );
    }
}
