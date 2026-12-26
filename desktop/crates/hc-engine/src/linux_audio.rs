//! Native Linux PipeWire / PulseAudio device discovery, 1-click Virtual Microphone creation
//! (no root / no external drivers required), and direct low-latency `libpulse-simple.so.0`
//! audio transport with automatic fallback to ALSA (`cpal`).

use crate::audio_io::{is_virtual_mic_device, AudioDeviceInfo};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const VIRTUAL_SINK_NAME: &str = "harmochrono_virtual_sink";
pub const VIRTUAL_MIC_SOURCE_NAME: &str = "harmochrono_virtual_mic";
pub const PULSE_ID_PREFIX: &str = "pulse:";
pub const VIRTUAL_SINK_ID: &str = "pulse:harmochrono_virtual_sink";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LinuxVirtualMicStatus {
    pub sink_id: String,
    pub mic_source_name: String,
    pub display_name: String,
}

fn parse_sample_spec(spec: &str) -> (u32, u16) {
    let mut rate = 48_000_u32;
    let mut channels = 2_u16;
    for tok in spec.split_whitespace() {
        let lower = tok.to_ascii_lowercase();
        if let Some(hz) = lower.strip_suffix("hz") {
            if let Ok(r) = hz.parse::<u32>() {
                if r >= 8_000 {
                    rate = r;
                }
            }
        } else if let Some(ch) = lower.strip_suffix("ch") {
            if let Ok(c) = ch.parse::<u16>() {
                if c >= 1 {
                    channels = c;
                }
            }
        }
    }
    (rate, channels)
}

fn extract_description(obj: &Value, fallback_name: &str) -> String {
    if let Some(desc) = obj.get("description").and_then(|v| v.as_str()) {
        if !desc.trim().is_empty() && desc != "(null)" {
            return desc.to_string();
        }
    }
    if let Some(desc) = obj
        .get("properties")
        .and_then(|p| p.get("device.description"))
        .and_then(|v| v.as_str())
    {
        if !desc.trim().is_empty() {
            return desc.to_string();
        }
    }
    fallback_name.to_string()
}

/// Pure parser for `pactl -f json list sources` and `pactl -f json list sinks`.
///
/// Filters out `.monitor` loopback sources and HarmoChrono's own `harmochrono_virtual_mic`
/// from Microphone `inputs` to prevent accidental self-feedback loops.
pub fn parse_pactl_devices_json(
    sources_json: &str,
    sinks_json: &str,
    default_source: Option<&str>,
    default_sink: Option<&str>,
) -> Result<(Vec<AudioDeviceInfo>, Vec<AudioDeviceInfo>), String> {
    let sources_val: Value =
        serde_json::from_str(sources_json).map_err(|e| format!("Invalid pactl sources JSON: {e}"))?;
    let sinks_val: Value =
        serde_json::from_str(sinks_json).map_err(|e| format!("Invalid pactl sinks JSON: {e}"))?;

    let default_src_trim = default_source.map(str::trim).filter(|s| !s.is_empty());
    let default_snk_trim = default_sink.map(str::trim).filter(|s| !s.is_empty());

    let mut inputs = Vec::new();
    if let Some(arr) = sources_val.as_array() {
        for item in arr {
            let Some(raw_name) = item.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            // Never expose monitor loopbacks or our own Virtual Mic output as a Microphone input!
            if raw_name.ends_with(".monitor") || raw_name == VIRTUAL_MIC_SOURCE_NAME {
                continue;
            }
            let desc = extract_description(item, raw_name);
            let spec = item
                .get("sample_specification")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let (sr, ch) = parse_sample_spec(spec);
            inputs.push(AudioDeviceInfo {
                id: format!("{PULSE_ID_PREFIX}{raw_name}"),
                name: desc,
                is_input: true,
                is_default: default_src_trim == Some(raw_name),
                is_virtual_mic: false,
                default_sample_rate: sr,
                channels: ch,
            });
        }
    }

    let mut outputs = Vec::new();
    if let Some(arr) = sinks_val.as_array() {
        for item in arr {
            let Some(raw_name) = item.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let desc = extract_description(item, raw_name);
            let driver = item.get("driver").and_then(|v| v.as_str()).unwrap_or("");
            let spec = item
                .get("sample_specification")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let (sr, ch) = parse_sample_spec(spec);
            let is_vmic = raw_name == VIRTUAL_SINK_NAME
                || is_virtual_mic_device(raw_name)
                || is_virtual_mic_device(&desc)
                || driver.to_ascii_lowercase().contains("null-sink");
            outputs.push(AudioDeviceInfo {
                id: format!("{PULSE_ID_PREFIX}{raw_name}"),
                name: desc,
                is_input: false,
                is_default: default_snk_trim == Some(raw_name),
                is_virtual_mic: is_vmic,
                default_sample_rate: sr,
                channels: ch,
            });
        }
    }

    Ok((inputs, outputs))
}

/// Extract PipeWire/PulseAudio module IDs to unload cleanly (`harmochrono_virtual_mic` BEFORE `harmochrono_virtual_sink`).
pub fn parse_pactl_short_modules_for_cleanup(short_modules_tsv: &str) -> Vec<u32> {
    let mut mic_ids = Vec::new();
    let mut sink_ids = Vec::new();
    for line in short_modules_tsv.lines() {
        let mut parts = line.split('\t');
        let Some(id_str) = parts.next() else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<u32>() else {
            continue;
        };
        if line.contains(VIRTUAL_MIC_SOURCE_NAME) {
            mic_ids.push(id);
        } else if line.contains(VIRTUAL_SINK_NAME) {
            sink_ids.push(id);
        }
    }
    mic_ids.extend(sink_ids);
    mic_ids
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use crate::audio_io::AudioIoError;
    use crate::dsp::resample_mono;
    use crate::ring::{ReplaySnapshot, StereoSpscConsumer, StereoSpscProducer};
    use libloading::{Library, Symbol};
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::process::Command;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::thread::{self, JoinHandle};

    const PA_STREAM_PLAYBACK: c_int = 1;
    const PA_STREAM_RECORD: c_int = 2;
    #[cfg(target_endian = "little")]
    const PA_SAMPLE_FLOAT32NE: c_int = 5;
    #[cfg(target_endian = "big")]
    const PA_SAMPLE_FLOAT32NE: c_int = 6;

    #[repr(C)]
    struct PaSampleSpec {
        format: c_int,
        rate: u32,
        channels: u8,
    }

    #[repr(C)]
    struct PaBufferAttr {
        maxlength: u32,
        tlength: u32,
        prebuf: u32,
        minreq: u32,
        fragsize: u32,
    }

    type PaSimpleNewFn = unsafe extern "C" fn(
        server: *const c_char,
        name: *const c_char,
        dir: c_int,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const PaBufferAttr,
        error: *mut c_int,
    ) -> *mut c_void;

    type PaSimpleReadFn = unsafe extern "C" fn(
        s: *mut c_void,
        data: *mut c_void,
        bytes: usize,
        error: *mut c_int,
    ) -> c_int;

    type PaSimpleWriteFn = unsafe extern "C" fn(
        s: *mut c_void,
        data: *const c_void,
        bytes: usize,
        error: *mut c_int,
    ) -> c_int;

    type PaSimpleDrainFn = unsafe extern "C" fn(s: *mut c_void, error: *mut c_int) -> c_int;
    type PaSimpleFreeFn = unsafe extern "C" fn(s: *mut c_void);

    struct PulseSimpleApi {
        _lib: Library,
        pa_simple_new: PaSimpleNewFn,
        pa_simple_read: PaSimpleReadFn,
        pa_simple_write: PaSimpleWriteFn,
        pa_simple_drain: PaSimpleDrainFn,
        pa_simple_free: PaSimpleFreeFn,
    }

    // SAFETY: loaded dynamic library symbols are immutable process-wide function pointers.
    unsafe impl Send for PulseSimpleApi {}
    unsafe impl Sync for PulseSimpleApi {}

    static PULSE_API: OnceLock<Result<PulseSimpleApi, String>> = OnceLock::new();

    fn pulse_api() -> Result<&'static PulseSimpleApi, AudioIoError> {
        let res = PULSE_API.get_or_init(|| unsafe {
            let lib = Library::new("libpulse-simple.so.0")
                .or_else(|_| Library::new("libpulse-simple.so"))
                .map_err(|e| format!("Failed to load libpulse-simple.so.0: {e}"))?;
            let pa_simple_new: Symbol<PaSimpleNewFn> = lib
                .get(b"pa_simple_new\0")
                .map_err(|e| format!("Missing pa_simple_new: {e}"))?;
            let pa_simple_read: Symbol<PaSimpleReadFn> = lib
                .get(b"pa_simple_read\0")
                .map_err(|e| format!("Missing pa_simple_read: {e}"))?;
            let pa_simple_write: Symbol<PaSimpleWriteFn> = lib
                .get(b"pa_simple_write\0")
                .map_err(|e| format!("Missing pa_simple_write: {e}"))?;
            let pa_simple_drain: Symbol<PaSimpleDrainFn> = lib
                .get(b"pa_simple_drain\0")
                .map_err(|e| format!("Missing pa_simple_drain: {e}"))?;
            let pa_simple_free: Symbol<PaSimpleFreeFn> = lib
                .get(b"pa_simple_free\0")
                .map_err(|e| format!("Missing pa_simple_free: {e}"))?;
            let api = PulseSimpleApi {
                pa_simple_new: *pa_simple_new,
                pa_simple_read: *pa_simple_read,
                pa_simple_write: *pa_simple_write,
                pa_simple_drain: *pa_simple_drain,
                pa_simple_free: *pa_simple_free,
                _lib: lib,
            };
            Ok(api)
        });
        match res {
            Ok(api) => Ok(api),
            Err(e) => Err(AudioIoError::Host(e.clone())),
        }
    }

    pub fn is_pulse_available() -> bool {
        pulse_api().is_ok()
    }

    fn run_pactl(args: &[&str]) -> Result<String, AudioIoError> {
        let out = Command::new("pactl")
            .args(args)
            .output()
            .map_err(|e| AudioIoError::Host(format!("pactl failed to run: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(AudioIoError::Host(format!(
                "pactl {} failed: {}",
                args.join(" "),
                stderr
            )));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// List Linux PipeWire / PulseAudio devices via `pactl -f json`.
    /// Returns `None` if `pactl` or the PipeWire/Pulse daemon is unavailable (caller falls back to ALSA).
    pub fn list_pulse_devices() -> Option<(Vec<AudioDeviceInfo>, Vec<AudioDeviceInfo>)> {
        if !is_pulse_available() {
            return None;
        }
        let sources_json = run_pactl(&["-f", "json", "list", "sources"]).ok()?;
        let sinks_json = run_pactl(&["-f", "json", "list", "sinks"]).ok()?;
        let default_source = run_pactl(&["get-default-source"]).ok();
        let default_sink = run_pactl(&["get-default-sink"]).ok();

        let (inputs, outputs) = parse_pactl_devices_json(
            &sources_json,
            &sinks_json,
            default_source.as_deref(),
            default_sink.as_deref(),
        )
        .ok()?;

        if inputs.is_empty() && outputs.is_empty() {
            None
        } else {
            Some((inputs, outputs))
        }
    }

    /// Create HarmoChrono's native PipeWire / PulseAudio Virtual Microphone (no root required).
    pub fn create_linux_virtual_mic() -> Result<LinuxVirtualMicStatus, AudioIoError> {
        let sinks_short = run_pactl(&["list", "short", "sinks"])?;
        if !sinks_short.contains(VIRTUAL_SINK_NAME) {
            run_pactl(&[
                "load-module",
                "module-null-sink",
                &format!("sink_name={VIRTUAL_SINK_NAME}"),
                "rate=48000",
                "channels=2",
                "sink_properties=device.description=HarmoChrono_Virtual_Sink",
            ])?;
        }

        let sources_short = run_pactl(&["list", "short", "sources"])?;
        if !sources_short.contains(VIRTUAL_MIC_SOURCE_NAME) {
            run_pactl(&[
                "load-module",
                "module-remap-source",
                &format!("master={VIRTUAL_SINK_NAME}.monitor"),
                &format!("source_name={VIRTUAL_MIC_SOURCE_NAME}"),
                "rate=48000",
                "channels=1",
                "remix=yes",
                "source_properties=device.description=HarmoChrono_Virtual_Mic",
            ])?;
        }

        Ok(LinuxVirtualMicStatus {
            sink_id: VIRTUAL_SINK_ID.to_string(),
            mic_source_name: VIRTUAL_MIC_SOURCE_NAME.to_string(),
            display_name: "HarmoChrono_Virtual_Mic".to_string(),
        })
    }

    /// Remove HarmoChrono's PipeWire / PulseAudio Virtual Microphone modules cleanly.
    pub fn remove_linux_virtual_mic() -> Result<usize, AudioIoError> {
        let modules_short = run_pactl(&["list", "short", "modules"])?;
        let ids = parse_pactl_short_modules_for_cleanup(&modules_short);
        let mut unloaded = 0;
        for id in ids {
            let id_str = id.to_string();
            if run_pactl(&["unload-module", &id_str]).is_ok() {
                unloaded += 1;
            }
        }
        Ok(unloaded)
    }

    pub fn strip_pulse_prefix(id: Option<&str>) -> Option<&str> {
        id.and_then(|s| s.strip_prefix(PULSE_ID_PREFIX))
    }

    pub fn spawn_pulse_capture(
        dev_name: Option<&str>,
        sample_rate: u32,
        mut prod: StereoSpscProducer,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<JoinHandle<()>, AudioIoError> {
        let api = pulse_api()?;
        let dev_owned = dev_name.map(|s| s.to_string());
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), AudioIoError>>(1);

        let handle = thread::Builder::new()
            .name("hc-pulse-capture".to_string())
            .spawn(move || {
                let app_name = CString::new("HarmoChrono Studio").unwrap();
                let stream_name = CString::new("Microphone Capture").unwrap();
                let dev_c = dev_owned.as_deref().and_then(|s| CString::new(s).ok());
                let ss = PaSampleSpec {
                    format: PA_SAMPLE_FLOAT32NE,
                    rate: sample_rate,
                    channels: 2,
                };
                let chunk_frames = (sample_rate as usize / 100).max(160); // 10 ms
                let chunk_bytes = (chunk_frames * 2 * std::mem::size_of::<f32>()) as u32;
                let attr = PaBufferAttr {
                    maxlength: chunk_bytes * 8,
                    tlength: u32::MAX,
                    prebuf: u32::MAX,
                    minreq: u32::MAX,
                    fragsize: chunk_bytes,
                };
                let mut err: c_int = 0;
                let pa = unsafe {
                    (api.pa_simple_new)(
                        ptr::null(),
                        app_name.as_ptr(),
                        PA_STREAM_RECORD,
                        dev_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                        stream_name.as_ptr(),
                        &ss,
                        ptr::null(),
                        &attr,
                        &mut err,
                    )
                };
                if pa.is_null() {
                    let _ = ready_tx.send(Err(AudioIoError::StreamBuild(format!(
                        "pa_simple_new capture failed (err={err})"
                    ))));
                    return;
                }
                let _ = ready_tx.send(Ok(()));

                let mut buf = vec![0.0_f32; chunk_frames * 2];
                let byte_len = buf.len() * std::mem::size_of::<f32>();
                while !stop_flag.load(Ordering::Relaxed) {
                    let rc = unsafe {
                        (api.pa_simple_read)(pa, buf.as_mut_ptr().cast(), byte_len, &mut err)
                    };
                    if rc < 0 {
                        break;
                    }
                    let _ = prod.push_interleaved(&buf);
                }

                unsafe {
                    (api.pa_simple_free)(pa);
                }
            })
            .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

        ready_rx
            .recv()
            .map_err(|_| AudioIoError::StreamBuild("Pulse capture thread exited early".into()))??;
        Ok(handle)
    }

    pub fn spawn_pulse_playback(
        dev_name: Option<&str>,
        stream_label: &str,
        sample_rate: u32,
        mut cons: StereoSpscConsumer,
        underruns: Arc<AtomicU64>,
        max_ring_frames: usize,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<JoinHandle<()>, AudioIoError> {
        let api = pulse_api()?;
        let dev_owned = dev_name.map(|s| s.to_string());
        let label_owned = stream_label.to_string();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), AudioIoError>>(1);

        let handle = thread::Builder::new()
            .name("hc-pulse-playback".to_string())
            .spawn(move || {
                let app_name = CString::new("HarmoChrono Studio").unwrap();
                let stream_name =
                    CString::new(label_owned).unwrap_or_else(|_| CString::new("Audio Out").unwrap());
                let dev_c = dev_owned.as_deref().and_then(|s| CString::new(s).ok());
                let ss = PaSampleSpec {
                    format: PA_SAMPLE_FLOAT32NE,
                    rate: sample_rate,
                    channels: 2,
                };
                let chunk_frames = (sample_rate as usize / 100).max(160); // 10 ms
                let chunk_bytes = (chunk_frames * 2 * std::mem::size_of::<f32>()) as u32;
                let attr = PaBufferAttr {
                    maxlength: chunk_bytes * 8,
                    tlength: chunk_bytes * 2,
                    prebuf: u32::MAX,
                    minreq: chunk_bytes,
                    fragsize: u32::MAX,
                };
                let mut err: c_int = 0;
                let pa = unsafe {
                    (api.pa_simple_new)(
                        ptr::null(),
                        app_name.as_ptr(),
                        PA_STREAM_PLAYBACK,
                        dev_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                        stream_name.as_ptr(),
                        &ss,
                        ptr::null(),
                        &attr,
                        &mut err,
                    )
                };
                if pa.is_null() {
                    let _ = ready_tx.send(Err(AudioIoError::StreamBuild(format!(
                        "pa_simple_new playback failed (err={err})"
                    ))));
                    return;
                }
                let _ = ready_tx.send(Ok(()));

                let mut buf = vec![0.0_f32; chunk_frames * 2];
                let byte_len = buf.len() * std::mem::size_of::<f32>();
                let mut primed = false;

                while !stop_flag.load(Ordering::Relaxed) {
                    let avail = cons.available_frames();
                    if avail > max_ring_frames {
                        let excess = avail - (max_ring_frames / 2).max(chunk_frames);
                        let _ = cons.discard_frames(excess);
                    }
                    let popped = cons.pop_interleaved(&mut buf);
                    if popped > 0 {
                        primed = true;
                    }
                    if popped < chunk_frames {
                        if primed {
                            underruns.fetch_add(1, Ordering::Relaxed);
                        }
                        buf[popped * 2..].fill(0.0);
                    }
                    let rc = unsafe {
                        (api.pa_simple_write)(pa, buf.as_ptr().cast(), byte_len, &mut err)
                    };
                    if rc < 0 {
                        break;
                    }
                }

                unsafe {
                    (api.pa_simple_free)(pa);
                }
            })
            .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

        ready_rx
            .recv()
            .map_err(|_| AudioIoError::StreamBuild("Pulse playback thread exited early".into()))??;
        Ok(handle)
    }

    pub fn spawn_pulse_oneshot(
        dev_name: Option<&str>,
        snapshot: &ReplaySnapshot,
        stop_flag: Arc<AtomicBool>,
        on_done: impl FnOnce() + Send + 'static,
    ) -> Result<JoinHandle<()>, AudioIoError> {
        let api = pulse_api()?;
        let dev_owned = dev_name.map(|s| s.to_string());
        let snap = snapshot.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), AudioIoError>>(1);

        let handle = thread::Builder::new()
            .name("hc-pulse-replay".to_string())
            .spawn(move || {
                let rate = 48_000_u32;
                let left = resample_mono(&snap.left, snap.sample_rate, rate)
                    .unwrap_or_else(|_| snap.left.clone());
                let right = resample_mono(&snap.right, snap.sample_rate, rate)
                    .unwrap_or_else(|_| snap.right.clone());
                let total = left.len().min(right.len());

                let app_name = CString::new("HarmoChrono Studio").unwrap();
                let stream_name = CString::new("Replay Monitor").unwrap();
                let dev_c = dev_owned.as_deref().and_then(|s| CString::new(s).ok());
                let ss = PaSampleSpec {
                    format: PA_SAMPLE_FLOAT32NE,
                    rate,
                    channels: 2,
                };
                let mut err: c_int = 0;
                let pa = unsafe {
                    (api.pa_simple_new)(
                        ptr::null(),
                        app_name.as_ptr(),
                        PA_STREAM_PLAYBACK,
                        dev_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                        stream_name.as_ptr(),
                        &ss,
                        ptr::null(),
                        ptr::null(),
                        &mut err,
                    )
                };
                if pa.is_null() {
                    let _ = ready_tx.send(Err(AudioIoError::StreamBuild(format!(
                        "pa_simple_new replay failed (err={err})"
                    ))));
                    on_done();
                    return;
                }
                let _ = ready_tx.send(Ok(()));

                let chunk_frames = 960; // 20 ms
                let mut buf = vec![0.0_f32; chunk_frames * 2];
                let mut pos = 0;
                while pos < total && !stop_flag.load(Ordering::Relaxed) {
                    let n = (total - pos).min(chunk_frames);
                    for i in 0..n {
                        buf[2 * i] = left[pos + i];
                        buf[2 * i + 1] = right[pos + i];
                    }
                    let bytes = n * 2 * std::mem::size_of::<f32>();
                    let rc = unsafe { (api.pa_simple_write)(pa, buf.as_ptr().cast(), bytes, &mut err) };
                    if rc < 0 {
                        break;
                    }
                    pos += n;
                }
                if !stop_flag.load(Ordering::Relaxed) {
                    unsafe {
                        let _ = (api.pa_simple_drain)(pa, &mut err);
                    }
                }
                unsafe {
                    (api.pa_simple_free)(pa);
                }
                on_done();
            })
            .map_err(|e| AudioIoError::StreamBuild(e.to_string()))?;

        ready_rx
            .recv()
            .map_err(|_| AudioIoError::StreamBuild("Pulse replay thread exited early".into()))??;
        Ok(handle)
    }
}

#[cfg(target_os = "linux")]
pub use platform::{
    create_linux_virtual_mic, is_pulse_available, list_pulse_devices, remove_linux_virtual_mic,
    spawn_pulse_capture, spawn_pulse_oneshot, spawn_pulse_playback, strip_pulse_prefix,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_io::build_device_inventory;

    #[test]
    fn test_parse_pactl_json_filters_monitors_and_detects_virtual_mic() {
        let sources_json = r#"[
          {
            "name": "alsa_input.pci-0000_05_00.6.analog-stereo",
            "description": "Built-in Audio Analog Stereo",
            "sample_specification": "s16le 2ch 48000Hz"
          },
          {
            "name": "alsa_output.pci-0000_05_00.6.analog-stereo.monitor",
            "description": "Monitor of Built-in Audio Analog Stereo",
            "sample_specification": "float32le 2ch 48000Hz"
          },
          {
            "name": "harmochrono_virtual_sink.monitor",
            "description": "Monitor of HarmoChrono_Virtual_Sink",
            "sample_specification": "float32le 2ch 48000Hz"
          },
          {
            "name": "harmochrono_virtual_mic",
            "description": "HarmoChrono_Virtual_Mic",
            "sample_specification": "float32le 1ch 48000Hz"
          }
        ]"#;

        let sinks_json = r#"[
          {
            "name": "alsa_output.pci-0000_05_00.6.analog-stereo",
            "description": "Built-in Audio Analog Stereo",
            "driver": "PipeWire",
            "sample_specification": "float32le 2ch 48000Hz"
          },
          {
            "name": "harmochrono_virtual_sink",
            "description": "HarmoChrono_Virtual_Sink",
            "driver": "module-null-sink",
            "sample_specification": "float32le 2ch 48000Hz"
          }
        ]"#;

        let (inputs, outputs) = parse_pactl_devices_json(
            sources_json,
            sinks_json,
            Some("alsa_input.pci-0000_05_00.6.analog-stereo"),
            Some("alsa_output.pci-0000_05_00.6.analog-stereo"),
        )
        .unwrap();

        // Only the physical mic should remain in inputs (no .monitor, no harmochrono_virtual_mic)
        assert_eq!(inputs.len(), 1);
        assert_eq!(inputs[0].id, "pulse:alsa_input.pci-0000_05_00.6.analog-stereo");
        assert!(inputs[0].is_default);

        let inv = build_device_inventory(inputs, outputs);
        assert!(inv.virtual_mic_detected);
        assert_eq!(
            inv.recommended_virtual_mic_id.as_deref(),
            Some("pulse:harmochrono_virtual_sink")
        );
        assert_eq!(
            inv.default_monitor_id.as_deref(),
            Some("pulse:alsa_output.pci-0000_05_00.6.analog-stereo")
        );
    }

    #[test]
    fn test_parse_pactl_short_modules_cleanup_order() {
        let tsv = "12\tmodule-alsa-card\tdevice_id=0\n\
                   536870912\tmodule-null-sink\tsink_name=harmochrono_virtual_sink rate=48000\n\
                   536870913\tmodule-remap-source\tmaster=harmochrono_virtual_sink.monitor source_name=harmochrono_virtual_mic\n";
        let ids = parse_pactl_short_modules_for_cleanup(tsv);
        // remap-source MUST unload before null-sink
        assert_eq!(ids, vec![536870913, 536870912]);
    }
}
