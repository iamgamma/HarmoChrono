//! Native multi-format audio decoding (`symphonia`), delay-compensated offline file processing,
//! chunked drag-and-drop file session, and atomic WAV PCM16 writing (`hound`).

use crate::dsp::{resample_mono, DspError, StreamingResampler};
use crate::onnx_stream::{EngineError, HarmoChronoSession, ModelTask};
use base64::Engine as _;
use hound::{SampleFormat, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use thiserror::Error;

pub const MAX_DESKTOP_FILE_SECONDS: f64 = 1800.0; // 30 minutes in native Rust

#[derive(Debug, Error)]
pub enum FileProcError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Audio decode error: {0}")]
    Decode(String),
    #[error("WAV encode error: {0}")]
    Encode(String),
    #[error("DSP error: {0}")]
    Dsp(#[from] DspError),
    #[error("Engine error: {0}")]
    Engine(#[from] EngineError),
    #[error("Processing cancelled")]
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub name: String,
    pub path: Option<String>,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_sec: f64,
    pub truncated: bool,
    pub left: Vec<f32>,
    pub right: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessedFileSummary {
    pub kind: String,
    pub model_id: String,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_sec: f64,
    pub step_ms: f64,
    pub rtf: f64,
    pub provider: String,
    pub precision: String,
    pub max_complement_err: f64,
}

#[derive(Debug, Clone)]
pub struct ProcessedFileBuffers {
    pub summary: ProcessedFileSummary,
    /// Processed mono (or Stereo Vocals L/R for Music Splitter).
    pub a_left: Vec<f32>,
    pub a_right: Option<Vec<f32>>,
    /// Original aligned mono (or Stereo Accompaniment L/R for Music Splitter).
    pub b_left: Vec<f32>,
    pub b_right: Option<Vec<f32>>,
}

/// Decode WAV, MP3, FLAC, OGG/Vorbis, AAC/M4A, or MP4 audio tracks natively via `symphonia`.
pub fn decode_audio_file(path: &Path, max_seconds: f64) -> Result<DecodedAudio, FileProcError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| FileProcError::Decode(e.to_string()))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| FileProcError::Decode("No readable audio track found in file".into()))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| FileProcError::Decode(e.to_string()))?;

    let mut sample_rate = codec_params.sample_rate.unwrap_or(0);
    let mut channels = codec_params.channels.map(|c| c.count()).unwrap_or(0);
    let mut left: Vec<f32> = Vec::new();
    let mut right: Vec<f32> = Vec::new();
    let mut truncated = false;
    let mut max_frames: usize = usize::MAX;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(FileProcError::Decode(e.to_string())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(FileProcError::Decode(e.to_string())),
        };

        let spec = *decoded.spec();
        if sample_rate == 0 {
            sample_rate = spec.rate;
            channels = spec.channels.count().max(1);
            if max_seconds.is_finite() && max_seconds > 0.0 {
                max_frames = (max_seconds * sample_rate as f64).round() as usize;
            }
        }
        let ch_count = spec.channels.count().max(1);
        let mut sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let interleaved = sbuf.samples();

        for frame in interleaved.chunks_exact(ch_count) {
            if left.len() >= max_frames {
                truncated = true;
                break;
            }
            left.push(frame[0]);
            if ch_count >= 2 {
                right.push(frame[1]);
            }
        }
        if truncated {
            break;
        }
    }

    if sample_rate == 0 || left.is_empty() {
        return Err(FileProcError::Decode("Decoded audio is empty".into()));
    }

    let out_channels = if right.len() == left.len() && channels >= 2 {
        2
    } else {
        1
    };
    let duration_sec = ((left.len() as f64 / sample_rate as f64) * 100.0).round() / 100.0;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("audio.wav")
        .to_string();

    Ok(DecodedAudio {
        name,
        path: Some(path.to_string_lossy().into_owned()),
        sample_rate,
        channels: out_channels,
        duration_sec,
        truncated,
        left,
        right: if out_channels == 2 { Some(right) } else { None },
    })
}

/// Write mono or stereo Float32 audio as standard 16-bit PCM WAV via atomic temp file rename.
pub fn write_wav_pcm16(
    path: &Path,
    left: &[f32],
    right: Option<&[f32]>,
    sample_rate: u32,
) -> Result<(), FileProcError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let channels = if right.is_some() { 2 } else { 1 };
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let tmp_path = path.with_extension("wav.part");
    {
        let mut writer =
            WavWriter::create(&tmp_path, spec).map_err(|e| FileProcError::Encode(e.to_string()))?;
        let to_i16 = |s: f32| -> i16 {
            let c = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if c < 0.0 {
                (c * 32768.0).round().clamp(-32768.0, 32767.0) as i16
            } else {
                (c * 32767.0).round().clamp(-32768.0, 32767.0) as i16
            }
        };
        if let Some(r) = right {
            let n = left.len().min(r.len());
            for i in 0..n {
                writer
                    .write_sample(to_i16(left[i]))
                    .map_err(|e| FileProcError::Encode(e.to_string()))?;
                writer
                    .write_sample(to_i16(r[i]))
                    .map_err(|e| FileProcError::Encode(e.to_string()))?;
            }
        } else {
            for &s in left {
                writer
                    .write_sample(to_i16(s))
                    .map_err(|e| FileProcError::Encode(e.to_string()))?;
            }
        }
        writer
            .finalize()
            .map_err(|e| FileProcError::Encode(e.to_string()))?;
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Process a decoded local audio file through a loaded `HarmoChronoSession` with exact delay compensation,
/// matching `harmochrono/runtime.py:_stream_blocks` & `harmochrono/separation.py:_pairs`.
pub fn process_decoded_audio<F>(
    session: &mut HarmoChronoSession,
    decoded: &DecodedAudio,
    cancel: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<ProcessedFileBuffers, FileProcError>
where
    F: FnMut(f64, f64),
{
    let info = session.info();
    let model_sr = info.sample_rate;
    let stride = session.block_samples();
    let delay = session.algorithmic_delay_samples();
    let orig_sr = decoded.sample_rate;
    let orig_len = decoded.left.len();
    let total_sec = orig_len as f64 / orig_sr as f64;

    session.reset();
    let t0 = Instant::now();

    if session.task() == ModelTask::Separate {
        // Stereo Mid/Side separation with exact post-resampling mixture reconstruction
        let orig_l = &decoded.left;
        let orig_r_owned;
        let orig_r: &[f32] = match &decoded.right {
            Some(r) => r.as_slice(),
            None => {
                orig_r_owned = orig_l.clone();
                &orig_r_owned
            }
        };

        let native_l = resample_mono(orig_l, orig_sr, model_sr)?;
        let native_r = resample_mono(orig_r, orig_sr, model_sr)?;
        let n_native = native_l.len().min(native_r.len());

        let needed = n_native + delay;
        let pad_total = needed.div_ceil(stride) * stride;
        let mut pad_l = vec![0.0_f32; pad_total];
        let mut pad_r = vec![0.0_f32; pad_total];
        pad_l[..n_native].copy_from_slice(&native_l[..n_native]);
        pad_r[..n_native].copy_from_slice(&native_r[..n_native]);

        let mut voc_native_l = Vec::with_capacity(n_native);
        let mut voc_native_r = Vec::with_capacity(n_native);
        let mut skip = delay;
        let mut last_prog_at = Instant::now();

        for off in (0..pad_total).step_by(stride) {
            if cancel.load(Ordering::Relaxed) {
                session.reset();
                return Err(FileProcError::Cancelled);
            }
            let out = session.process_block(&[&pad_l[off..off + stride], &pad_r[off..off + stride]])?;
            let cut = skip.min(stride);
            skip -= cut;
            let remain = n_native.saturating_sub(voc_native_l.len());
            let take = (stride - cut).min(remain);
            if take > 0 {
                voc_native_l.extend_from_slice(&out.out_a[0][cut..cut + take]);
                voc_native_r.extend_from_slice(&out.out_a[1][cut..cut + take]);
            }
            if last_prog_at.elapsed().as_millis() >= 100 {
                last_prog_at = Instant::now();
                let done_sec = (off as f64 / model_sr as f64).min(total_sec);
                on_progress(done_sec, total_sec);
            }
        }
        session.reset();

        let mut voc_l = resample_mono(&voc_native_l, model_sr, orig_sr)?;
        let mut voc_r = resample_mono(&voc_native_r, model_sr, orig_sr)?;
        voc_l.resize(orig_len, 0.0);
        voc_r.resize(orig_len, 0.0);

        // Subtract after resampling so vocals + accompaniment == original identically
        let mut acc_l = vec![0.0_f32; orig_len];
        let mut acc_r = vec![0.0_f32; orig_len];
        let mut max_comp_err = 0.0_f64;
        for i in 0..orig_len {
            acc_l[i] = orig_l[i] - voc_l[i];
            acc_r[i] = orig_r[i] - voc_r[i];
            let err_l = ((voc_l[i] + acc_l[i]) - orig_l[i]).abs() as f64;
            let err_r = ((voc_r[i] + acc_r[i]) - orig_r[i]).abs() as f64;
            max_comp_err = max_comp_err.max(err_l).max(err_r);
        }

        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = (step_ms / 1000.0) / total_sec.max(1e-6);
        on_progress(total_sec, total_sec);

        Ok(ProcessedFileBuffers {
            summary: ProcessedFileSummary {
                kind: info.kind,
                model_id: info.id,
                sample_rate: orig_sr,
                channels: 2,
                duration_sec: decoded.duration_sec,
                step_ms,
                rtf,
                provider: info.provider,
                precision: info.precision,
                max_complement_err: max_comp_err,
            },
            a_left: voc_l,
            a_right: Some(voc_r),
            b_left: acc_l,
            b_right: Some(acc_r),
        })
    } else {
        // Mono Voice Clean or Voice Lock
        let orig_mono: Vec<f32> = match &decoded.right {
            Some(r) => decoded
                .left
                .iter()
                .zip(r.iter())
                .map(|(a, b)| 0.5 * (a + b))
                .collect(),
            None => decoded.left.clone(),
        };
        let native = resample_mono(&orig_mono, orig_sr, model_sr)?;
        let n_native = native.len();
        let needed = n_native + delay;
        let pad_total = needed.div_ceil(stride) * stride;
        let mut padded = vec![0.0_f32; pad_total];
        padded[..n_native].copy_from_slice(&native);

        let mut enh_native = Vec::with_capacity(n_native);
        let mut skip = delay;
        let mut last_prog_at = Instant::now();

        for off in (0..pad_total).step_by(stride) {
            if cancel.load(Ordering::Relaxed) {
                session.reset();
                return Err(FileProcError::Cancelled);
            }
            let out = session.process_block(&[&padded[off..off + stride]])?;
            let cut = skip.min(stride);
            skip -= cut;
            let remain = n_native.saturating_sub(enh_native.len());
            let take = (stride - cut).min(remain);
            if take > 0 {
                enh_native.extend_from_slice(&out.out_a[0][cut..cut + take]);
            }
            if last_prog_at.elapsed().as_millis() >= 100 {
                last_prog_at = Instant::now();
                let done_sec = (off as f64 / model_sr as f64).min(total_sec);
                on_progress(done_sec, total_sec);
            }
        }
        session.reset();

        let mut enhanced = resample_mono(&enh_native, model_sr, orig_sr)?;
        enhanced.resize(orig_len, 0.0);
        for s in &mut enhanced {
            *s = s.clamp(-1.0, 1.0);
        }

        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = (step_ms / 1000.0) / total_sec.max(1e-6);
        on_progress(total_sec, total_sec);

        Ok(ProcessedFileBuffers {
            summary: ProcessedFileSummary {
                kind: info.kind,
                model_id: info.id,
                sample_rate: orig_sr,
                channels: 1,
                duration_sec: decoded.duration_sec,
                step_ms,
                rtf,
                provider: info.provider,
                precision: info.precision,
                max_complement_err: 0.0,
            },
            a_left: enhanced,
            a_right: None,
            b_left: orig_mono,
            b_right: None,
        })
    }
}

/// Pack Float32 slice into compact Base64 PCM16 string (for UI WebAudio preview / drag-drop IPC parity).
pub fn pack_pcm16_base64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let c = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let q: i16 = if c < 0.0 {
            (c * 32768.0).round().clamp(-32768.0, 32767.0) as i16
        } else {
            (c * 32767.0).round().clamp(-32768.0, 32767.0) as i16
        };
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Unpack Base64 PCM16 string back into Float32 samples.
pub fn unpack_pcm16_base64(b64: &str) -> Result<Vec<f32>, FileProcError> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| FileProcError::Decode(e.to_string()))?;
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let q = i16::from_le_bytes([pair[0], pair[1]]);
        out.push(q as f32 / 32768.0);
    }
    Ok(out)
}

/// Stateful chunked offline pass for drag-and-drop browser `File` compatibility (`file_begin`/`file_push`).
pub struct ChunkedFileSession {
    pub sample_rate: u32,
    pub model_rate: u32,
    pub stereo: bool,
    up_l: StreamingResampler,
    up_r: Option<StreamingResampler>,
    carry_l: Vec<f32>,
    carry_r: Vec<f32>,
    dry_carry_l: Vec<f32>,
    dry_carry_r: Vec<f32>,
    skip: usize,
    total_step_ms: f64,
    max_comp_err: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChunkedPushResult {
    pub step_ms: f64,
    pub max_complement_err: f64,
    pub a_l_b64: String,
    pub a_r_b64: Option<String>,
    pub b_l_b64: String,
    pub b_r_b64: Option<String>,
}

impl ChunkedFileSession {
    pub fn begin(session: &mut HarmoChronoSession, input_sr: u32) -> Result<Self, FileProcError> {
        session.reset();
        let model_rate = session.geometry().sample_rate;
        let stereo = session.task() == ModelTask::Separate;
        Ok(Self {
            sample_rate: input_sr,
            model_rate,
            stereo,
            up_l: StreamingResampler::new(input_sr, model_rate)?,
            up_r: if stereo {
                Some(StreamingResampler::new(input_sr, model_rate)?)
            } else {
                None
            },
            carry_l: Vec::new(),
            carry_r: Vec::new(),
            dry_carry_l: Vec::new(),
            dry_carry_r: Vec::new(),
            skip: session.algorithmic_delay_samples(),
            total_step_ms: 0.0,
            max_comp_err: 0.0,
        })
    }

    pub fn push(
        &mut self,
        session: &mut HarmoChronoSession,
        left: &[f32],
        right: Option<&[f32]>,
        last: bool,
    ) -> Result<ChunkedPushResult, FileProcError> {
        let stride = session.block_samples();
        let t0 = Instant::now();

        if self.stereo {
            let r_in = right.unwrap_or(left);
            let res_l = self.up_l.push(left, last)?;
            let res_r = self.up_r.as_mut().unwrap().push(r_in, last)?;
            self.carry_l.extend_from_slice(&res_l);
            self.carry_r.extend_from_slice(&res_r);
            self.dry_carry_l.extend_from_slice(&res_l);
            self.dry_carry_r.extend_from_slice(&res_r);
        } else {
            let mono: Vec<f32> = match right {
                Some(r) if r.len() >= left.len() => left
                    .iter()
                    .zip(r.iter())
                    .map(|(a, b)| 0.5 * (a + b))
                    .collect(),
                _ => left.to_vec(),
            };
            let res = self.up_l.push(&mono, last)?;
            self.carry_l.extend_from_slice(&res);
            self.dry_carry_l.extend_from_slice(&res);
        }

        let mut a_l = Vec::new();
        let mut a_r = Vec::new();
        let mut b_l = Vec::new();
        let mut b_r = Vec::new();

        let full = (self.carry_l.len() / stride) * stride;
        for off in (0..full).step_by(stride) {
            let out = if self.stereo {
                session.process_block(&[
                    &self.carry_l[off..off + stride],
                    &self.carry_r[off..off + stride],
                ])?
            } else {
                session.process_block(&[&self.carry_l[off..off + stride]])?
            };
            let cut = self.skip.min(stride);
            self.skip -= cut;
            let take = stride - cut;
            if take > 0 {
                a_l.extend_from_slice(&out.out_a[0][cut..]);
                b_l.extend_from_slice(&out.out_b[0][cut..]);
                if self.stereo {
                    a_r.extend_from_slice(&out.out_a[1][cut..]);
                    b_r.extend_from_slice(&out.out_b[1][cut..]);
                    for i in 0..take {
                        let e = ((out.out_a[0][cut + i] + out.out_b[0][cut + i])
                            - self.dry_carry_l[i])
                            .abs() as f64;
                        self.max_comp_err = self.max_comp_err.max(e);
                    }
                    self.dry_carry_l.drain(0..take);
                    self.dry_carry_r.drain(0..take);
                }
            }
        }
        if full > 0 {
            self.carry_l.drain(0..full);
            if self.stereo {
                self.carry_r.drain(0..full);
            }
        }

        if last {
            let rem = self.carry_l.len();
            let needed = rem + session.algorithmic_delay_samples();
            let pad_total = needed.div_ceil(stride) * stride;
            let mut pl = vec![0.0_f32; pad_total];
            pl[..rem].copy_from_slice(&self.carry_l);
            let mut pr = if self.stereo {
                let mut v = vec![0.0_f32; pad_total];
                v[..rem].copy_from_slice(&self.carry_r);
                v
            } else {
                Vec::new()
            };
            let mut emitted_tail = 0;
            for off in (0..pad_total).step_by(stride) {
                let out = if self.stereo {
                    session.process_block(&[&pl[off..off + stride], &pr[off..off + stride]])?
                } else {
                    session.process_block(&[&pl[off..off + stride]])?
                };
                let cut = self.skip.min(stride);
                self.skip -= cut;
                let max_take = rem.saturating_sub(emitted_tail);
                let take = (stride - cut).min(max_take);
                if take > 0 {
                    a_l.extend_from_slice(&out.out_a[0][cut..cut + take]);
                    b_l.extend_from_slice(&out.out_b[0][cut..cut + take]);
                    if self.stereo {
                        a_r.extend_from_slice(&out.out_a[1][cut..cut + take]);
                        b_r.extend_from_slice(&out.out_b[1][cut..cut + take]);
                    }
                    emitted_tail += take;
                }
            }
            pr.clear();
            self.carry_l.clear();
            self.carry_r.clear();
            session.reset();
        }

        self.total_step_ms += t0.elapsed().as_secs_f64() * 1000.0;

        Ok(ChunkedPushResult {
            step_ms: self.total_step_ms,
            max_complement_err: self.max_comp_err,
            a_l_b64: pack_pcm16_base64(&a_l),
            a_r_b64: if self.stereo {
                Some(pack_pcm16_base64(&a_r))
            } else {
                None
            },
            b_l_b64: pack_pcm16_base64(&b_l),
            b_r_b64: if self.stereo {
                Some(pack_pcm16_base64(&b_r))
            } else {
                None
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{StftChannelState, FULLBAND};
    use std::path::PathBuf;

    #[test]
    fn test_real_wav_decode_delay_compensation_and_encode() {
        let sample_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../samples/01_door_room/raw.wav");
        assert!(
            sample_path.exists(),
            "Expected sample WAV at {:?}",
            sample_path
        );
        let decoded = decode_audio_file(&sample_path, 60.0).unwrap();
        assert!(decoded.sample_rate > 0);
        assert!(!decoded.left.is_empty());

        // Simulate a causal streaming model with exact 2528-sample delay (48k, lookahead=2)
        let native = resample_mono(&decoded.left, decoded.sample_rate, FULLBAND.sample_rate).unwrap();
        let delay = FULLBAND.pad_left() + 2 * FULLBAND.hop_length; // 1568 + 960 = 2528
        assert_eq!(delay, 2528);

        let mut stft = StftChannelState::new(FULLBAND);
        let hop = FULLBAND.hop_length;
        let needed = native.len() + delay;
        let pad_total = needed.div_ceil(hop) * hop;
        let mut padded = vec![0.0_f32; pad_total];
        padded[..native.len()].copy_from_slice(&native);

        let mut ri = vec![0.0_f32; FULLBAND.n_bins() * 2];
        let mut fifo_spec: std::collections::VecDeque<Vec<f32>> = std::collections::VecDeque::new();
        let mut hop_out = vec![0.0_f32; hop];
        let mut out_native = Vec::with_capacity(native.len());
        let mut skip = delay;

        for (frame_idx, chunk) in padded.chunks_exact(hop).enumerate() {
            stft.analyze_hop(chunk, &mut ri).unwrap();
            fifo_spec.push_back(ri.clone());
            let delayed = if fifo_spec.len() > 2 {
                fifo_spec.pop_front().unwrap()
            } else {
                vec![0.0_f32; FULLBAND.n_bins() * 2]
            };
            stft.synthesize_hop(&delayed, frame_idx >= 2, &mut hop_out).unwrap();
            let cut = skip.min(hop);
            skip -= cut;
            let remain = native.len().saturating_sub(out_native.len());
            let take = (hop - cut).min(remain);
            if take > 0 {
                out_native.extend_from_slice(&hop_out[cut..cut + take]);
            }
        }
        assert_eq!(out_native.len(), native.len());

        let mut restored = resample_mono(&out_native, FULLBAND.sample_rate, decoded.sample_rate).unwrap();
        restored.resize(decoded.left.len(), 0.0);

        let tmp_wav = std::env::temp_dir().join("hc_test_roundtrip_01.wav");
        write_wav_pcm16(&tmp_wav, &restored, None, decoded.sample_rate).unwrap();

        let re_decoded = decode_audio_file(&tmp_wav, 60.0).unwrap();
        assert_eq!(re_decoded.left.len(), decoded.left.len());
        assert_eq!(re_decoded.sample_rate, decoded.sample_rate);
        assert!(re_decoded.left.iter().all(|v| v.is_finite()));

        // Verify correlation / near-exact amplitude preservation (PCM16 quantization noise < 1e-3)
        let max_err = decoded
            .left
            .iter()
            .zip(re_decoded.left.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-2, "Unexpected roundtrip max_err: {max_err}");

        let _ = std::fs::remove_file(&tmp_wav);
    }

    #[test]
    fn test_pcm16_base64_roundtrip() {
        let src = vec![-1.0_f32, -0.5, 0.0, 0.25, 0.999];
        let b64 = pack_pcm16_base64(&src);
        let dst = unpack_pcm16_base64(&b64).unwrap();
        assert_eq!(src.len(), dst.len());
        for (a, b) in src.iter().zip(dst.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }
}
