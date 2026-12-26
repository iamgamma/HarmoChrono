//! Core HarmoChrono DSP primitives with exact numerical parity to `harmochrono/audio.py`,
//! `harmochrono/runtime.py`, `harmochrono/voice_lock.py`, and `chrome_extension/audio/limiter.js`.
//!
//! Designed for zero per-hop heap allocations on the real-time audio / inference path.

use realfft::{num_complex::Complex32, ComplexToReal, RealFftPlanner, RealToComplex};
use std::f64::consts::PI;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DspError {
    #[error("Unsupported model sample rate {0}")]
    UnsupportedSampleRate(u32),
    #[error("FFT processing error: {0}")]
    Fft(String),
    #[error("Sample rates must be positive")]
    InvalidSampleRate,
    #[error("Resampler stream has already been flushed")]
    ResamplerClosed,
    #[error("Audio too short for Kaldi fbank (need at least 400 samples, got {0})")]
    AudioTooShortForFbank(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_bands: usize,
}

pub const FULLBAND: Geometry = Geometry {
    sample_rate: 48_000,
    n_fft: 2048,
    hop_length: 480,
    n_bands: 46,
};

pub const WIDEBAND: Geometry = Geometry {
    sample_rate: 16_000,
    n_fft: 640,
    hop_length: 160,
    n_bands: 30,
};

impl Geometry {
    pub fn from_sample_rate(sr: u32) -> Result<Self, DspError> {
        match sr {
            48_000 => Ok(FULLBAND),
            16_000 => Ok(WIDEBAND),
            _ => Err(DspError::UnsupportedSampleRate(sr)),
        }
    }

    pub fn from_n_bins(n_bins: usize) -> Result<Self, DspError> {
        match n_bins {
            1025 => Ok(FULLBAND),
            321 => Ok(WIDEBAND),
            _ => Err(DspError::UnsupportedSampleRate(0)),
        }
    }

    #[inline]
    pub const fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    #[inline]
    pub const fn pad_left(&self) -> usize {
        self.n_fft - self.hop_length
    }

    #[inline]
    pub const fn flush_frames(&self) -> usize {
        self.pad_left().div_ceil(self.hop_length)
    }

    /// Periodic Hann window (denominator `n_fft`, matching `harmochrono/audio.py:Geometry.hann`).
    pub fn hann(&self) -> Vec<f32> {
        let n_f = self.n_fft as f64;
        (0..self.n_fft)
            .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / n_f).cos()) as f32)
            .collect()
    }

    /// Exact OLA inverse envelope over one hop (matching `harmochrono/audio.py:Geometry.inverse_envelope`).
    pub fn inverse_envelope(&self) -> Vec<f32> {
        let w = self.hann();
        let mut env = vec![0.0_f64; self.hop_length];
        let mut i = 0;
        while i < self.n_fft {
            let piece_len = (self.n_fft - i).min(self.hop_length);
            for k in 0..piece_len {
                let wk = w[i + k] as f64;
                env[k] += wk * wk;
            }
            i += self.hop_length;
        }
        env.into_iter().map(|e| (1.0 / e) as f32).collect()
    }
}

/// Pre-allocated single-channel causal STFT/iSTFT + Exact OLA processor.
/// Zero heap allocations in `analyze_hop` / `synthesize_hop`.
pub struct StftChannelState {
    geom: Geometry,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    fwd_scratch: Vec<Complex32>,
    inv_scratch: Vec<Complex32>,
    win: Vec<f32>,
    synth_win: Vec<f32>, // win[i] / n_fft (folds realfft 1/N normalization)
    inv_env: Vec<f32>,
    c_hist: Vec<f32>,    // len = pad_left
    ola_delta: Vec<f32>, // len = n_fft
    time_buf: Vec<f32>,  // len = n_fft
    spec_buf: Vec<Complex32>,
}

impl StftChannelState {
    pub fn new(geom: Geometry) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(geom.n_fft);
        let c2r = planner.plan_fft_inverse(geom.n_fft);
        let fwd_scratch = r2c.make_scratch_vec();
        let inv_scratch = c2r.make_scratch_vec();
        let win = geom.hann();
        let inv_n = 1.0_f32 / (geom.n_fft as f32);
        let synth_win: Vec<f32> = win.iter().map(|&w| w * inv_n).collect();
        let inv_env = geom.inverse_envelope();
        Self {
            geom,
            r2c,
            c2r,
            fwd_scratch,
            inv_scratch,
            win,
            synth_win,
            inv_env,
            c_hist: vec![0.0; geom.pad_left()],
            ola_delta: vec![0.0; geom.n_fft],
            time_buf: vec![0.0; geom.n_fft],
            spec_buf: vec![Complex32::new(0.0, 0.0); geom.n_bins()],
        }
    }

    pub fn reset(&mut self) {
        self.c_hist.fill(0.0);
        self.ola_delta.fill(0.0);
    }

    /// Analyze one hop (`hop_length` samples) and write `2 * n_bins` interleaved `(re, im)` floats.
    pub fn analyze_hop(&mut self, hop_in: &[f32], out_ri: &mut [f32]) -> Result<(), DspError> {
        let pad_left = self.geom.pad_left();
        let hop = self.geom.hop_length;
        let n_fft = self.geom.n_fft;
        let n_bins = self.geom.n_bins();
        debug_assert_eq!(hop_in.len(), hop);
        debug_assert_eq!(out_ri.len(), n_bins * 2);

        self.time_buf[..pad_left].copy_from_slice(&self.c_hist);
        self.time_buf[pad_left..n_fft].copy_from_slice(hop_in);
        self.c_hist.copy_from_slice(&self.time_buf[hop..n_fft]);

        for i in 0..n_fft {
            self.time_buf[i] *= self.win[i];
        }

        self.r2c
            .process_with_scratch(&mut self.time_buf, &mut self.spec_buf, &mut self.fwd_scratch)
            .map_err(|e| DspError::Fft(e.to_string()))?;

        for k in 0..n_bins {
            let c = self.spec_buf[k];
            out_ri[2 * k] = c.re;
            out_ri[2 * k + 1] = c.im;
        }
        Ok(())
    }

    /// Inverse RFFT + Exact OLA for one hop.
    /// When `apply_ola == false` (during initial `lookahead_frames` warmup), outputs zeros and skips OLA.
    pub fn synthesize_hop(
        &mut self,
        delta_ri: &[f32],
        apply_ola: bool,
        out_hop: &mut [f32],
    ) -> Result<(), DspError> {
        let hop = self.geom.hop_length;
        let n_fft = self.geom.n_fft;
        let n_bins = self.geom.n_bins();
        debug_assert_eq!(delta_ri.len(), n_bins * 2);
        debug_assert_eq!(out_hop.len(), hop);

        if !apply_ola {
            out_hop.fill(0.0);
            return Ok(());
        }

        for k in 0..n_bins {
            self.spec_buf[k] = Complex32::new(delta_ri[2 * k], delta_ri[2 * k + 1]);
        }
        // CRITICAL: realfft requires DC & Nyquist imaginary parts to be strictly 0.0
        self.spec_buf[0].im = 0.0;
        self.spec_buf[n_bins - 1].im = 0.0;

        self.c2r
            .process_with_scratch(&mut self.spec_buf, &mut self.time_buf, &mut self.inv_scratch)
            .map_err(|e| DspError::Fft(e.to_string()))?;

        for i in 0..n_fft {
            self.ola_delta[i] += self.time_buf[i] * self.synth_win[i];
        }
        for k in 0..hop {
            out_hop[k] = self.ola_delta[k] * self.inv_env[k];
        }
        self.ola_delta.copy_within(hop..n_fft, 0);
        self.ola_delta[n_fft - hop..n_fft].fill(0.0);
        Ok(())
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Modified Bessel function of the first kind I_0(x) for Kaiser window.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..=40 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term <= 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Exact port of `harmochrono/audio.py:StreamingResampler` (centered Kaiser FIR beta=5.0).
/// Phase-continuous across arbitrary chunk sizes; exact native-rate pass-through when `src == dst`.
#[derive(Debug, Clone)]
pub struct StreamingResampler {
    source_rate: u32,
    target_rate: u32,
    up: i64,
    down: i64,
    half: i64,
    radius: i64,
    kernel: Vec<f32>,
    total: i64,
    sent: i64,
    start: i64,
    buffer: Vec<f32>,
    closed: bool,
}

impl StreamingResampler {
    pub fn new(source_rate: u32, target_rate: u32) -> Result<Self, DspError> {
        if source_rate == 0 || target_rate == 0 {
            return Err(DspError::InvalidSampleRate);
        }
        let g = gcd_u64(source_rate as u64, target_rate as u64);
        let up = (target_rate as u64 / g) as i64;
        let down = (source_rate as u64 / g) as i64;

        let (half, radius, kernel) = if up != down {
            let width = up.max(down);
            let half = 10 * width;
            let radius = (half + up - 1) / up;
            let n = (2 * half + 1) as usize;
            let denom_i0 = bessel_i0(5.0);
            let mut k64 = Vec::with_capacity(n);
            let mut sum = 0.0_f64;
            for idx in 0..n {
                let m = idx as i64 - half;
                let x = m as f64 / width as f64;
                let sinc = if m == 0 {
                    1.0
                } else {
                    let px = PI * x;
                    px.sin() / px
                };
                // numpy.kaiser(M, 5.0): arg = 2*idx/(M-1) - 1
                let u = if n > 1 {
                    (2.0 * idx as f64) / ((n - 1) as f64) - 1.0
                } else {
                    0.0
                };
                let arg = (1.0 - u * u).max(0.0).sqrt();
                let kaiser = bessel_i0(5.0 * arg) / denom_i0;
                let val = sinc * kaiser;
                k64.push(val);
                sum += val;
            }
            let scale = up as f64 / sum;
            let kernel: Vec<f32> = k64.into_iter().map(|v| (v * scale) as f32).collect();
            (half, radius, kernel)
        } else {
            (0, 0, Vec::new())
        };

        Ok(Self {
            source_rate,
            target_rate,
            up,
            down,
            half,
            radius,
            kernel,
            total: 0,
            sent: 0,
            start: 0,
            buffer: Vec::new(),
            closed: false,
        })
    }

    pub fn source_rate(&self) -> u32 {
        self.source_rate
    }

    pub fn target_rate(&self) -> u32 {
        self.target_rate
    }

    pub fn reset(&mut self) {
        self.total = 0;
        self.sent = 0;
        self.start = 0;
        self.buffer.clear();
        self.closed = false;
    }

    pub fn push(&mut self, samples: &[f32], final_chunk: bool) -> Result<Vec<f32>, DspError> {
        let mut out = Vec::new();
        self.push_into(samples, final_chunk, &mut out)?;
        Ok(out)
    }

    /// Resample into `out` (clears `out` first, reusing allocation).
    pub fn push_into(
        &mut self,
        samples: &[f32],
        final_chunk: bool,
        out: &mut Vec<f32>,
    ) -> Result<(), DspError> {
        if self.closed {
            return Err(DspError::ResamplerClosed);
        }
        self.closed = final_chunk;
        out.clear();

        if self.up == self.down {
            out.extend_from_slice(samples);
            return Ok(());
        }

        self.total += samples.len() as i64;
        self.buffer.extend_from_slice(samples);
        let x_len = self.buffer.len() as i64;
        let k_len = self.kernel.len() as i64;

        let end = if final_chunk {
            self.total
        } else {
            (self.total - self.radius).max(0)
        };
        let stop = (end * self.up + self.down - 1) / self.down;
        if stop > self.sent {
            let count = (stop - self.sent) as usize;
            out.reserve(count);
            for out_idx in self.sent..stop {
                let tick = out_idx * self.down;
                let center = tick / self.up;
                let phase = tick % self.up;
                let mut acc = 0.0_f32;
                let mut offset = -self.radius;
                while offset <= self.radius {
                    let i = center - self.start + offset;
                    let j = self.half + phase - offset * self.up;
                    if i >= 0 && i < x_len && j >= 0 && j < k_len {
                        acc += self.buffer[i as usize] * self.kernel[j as usize];
                    }
                    offset += 1;
                }
                out.push(acc);
            }
        }
        self.sent = stop;

        if final_chunk {
            self.buffer.clear();
            self.start = (stop * self.down / self.up - self.radius).max(0);
        } else {
            let keep = (stop * self.down / self.up - self.radius).max(0);
            let drop = (keep - self.start).max(0) as usize;
            if drop > 0 {
                if drop >= self.buffer.len() {
                    self.buffer.clear();
                } else {
                    self.buffer.drain(0..drop);
                }
            }
            self.start = keep;
        }
        Ok(())
    }
}

/// Resample a complete mono waveform in one shot.
pub fn resample_mono(samples: &[f32], src_sr: u32, dst_sr: u32) -> Result<Vec<f32>, DspError> {
    if src_sr == dst_sr {
        return Ok(samples.to_vec());
    }
    let mut r = StreamingResampler::new(src_sr, dst_sr)?;
    r.push(samples, true)
}

/// Compute Kaldi 80-Mel log-power Fbank + utterance CMN on 16 kHz mono audio,
/// matching `harmochrono/voice_lock.py:_fbank80` (400-sample window, 160-sample shift,
/// DC removal, 0.97 pre-emphasis, symmetric Povey window, 512-pt RFFT, 80 Mel bins 20..8000 Hz).
pub fn kaldi_fbank80_cmn(samples_16k: &[f32]) -> Result<(usize, Vec<f32>), DspError> {
    const WIN_LEN: usize = 400;
    const HOP: usize = 160;
    const N_FFT: usize = 512;
    const N_BINS: usize = N_FFT / 2 + 1; // 257
    const NUM_MELS: usize = 80;
    const SR: f64 = 16_000.0;

    if samples_16k.len() < WIN_LEN {
        return Err(DspError::AudioTooShortForFbank(samples_16k.len()));
    }
    let num_frames = (samples_16k.len() - WIN_LEN) / HOP + 1;

    // Symmetric Hanning^0.85 Povey window (denominator WIN_LEN - 1)
    let mut povey = [0.0_f32; WIN_LEN];
    for (i, slot) in povey.iter_mut().enumerate() {
        let h = 0.5 - 0.5 * (2.0 * PI * i as f64 / (WIN_LEN - 1) as f64).cos();
        *slot = h.max(0.0).powf(0.85) as f32;
    }

    let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
    let mel_low = mel(20.0);
    let mel_high = mel(8000.0);
    let mel_delta = (mel_high - mel_low) / (NUM_MELS + 1) as f64;
    let bin_hz = SR / N_FFT as f64;

    // Precompute sparse triangular filterbank weights per Mel bin
    let mut filters: Vec<Vec<(usize, f32)>> = Vec::with_capacity(NUM_MELS);
    for m in 0..NUM_MELS {
        let center = mel_low + (m + 1) as f64 * mel_delta;
        let mut weights = Vec::new();
        for k in 0..N_BINS {
            let f_mel = mel(k as f64 * bin_hz);
            let w = (1.0 - (f_mel - center).abs() / mel_delta).max(0.0);
            if w > 0.0 {
                weights.push((k, w as f32));
            }
        }
        filters.push(weights);
    }

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let mut fft_in = vec![0.0_f32; N_FFT];
    let mut fft_out = r2c.make_output_vec();
    let mut fft_scratch = r2c.make_scratch_vec();
    let mut power = [0.0_f32; N_BINS];

    let mut features = vec![0.0_f32; num_frames * NUM_MELS];
    let mut band_sum = [0.0_f64; NUM_MELS];

    for f in 0..num_frames {
        let st = f * HOP;
        let slice = &samples_16k[st..st + WIN_LEN];
        let mean: f32 = slice.iter().copied().sum::<f32>() / WIN_LEN as f32;

        fft_in.fill(0.0);
        for i in 0..WIN_LEN {
            fft_in[i] = slice[i] - mean;
        }
        // Pre-emphasis 0.97 (matching voice_lock.py:17-18)
        for i in (1..WIN_LEN).rev() {
            fft_in[i] -= 0.97 * fft_in[i - 1];
        }
        fft_in[0] *= 0.03;

        for i in 0..WIN_LEN {
            fft_in[i] *= povey[i];
        }

        r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut fft_scratch)
            .map_err(|e| DspError::Fft(e.to_string()))?;

        for k in 0..N_BINS {
            let c = fft_out[k];
            power[k] = c.re * c.re + c.im * c.im;
        }

        let row = &mut features[f * NUM_MELS..(f + 1) * NUM_MELS];
        for m in 0..NUM_MELS {
            let mut e = 0.0_f32;
            for &(k, w) in &filters[m] {
                e += power[k] * w;
            }
            let val = e.max(f32::EPSILON).ln();
            row[m] = val;
            band_sum[m] += val as f64;
        }
    }

    // Per-utterance Cepstral Mean Normalization (CMN)
    let inv_f = 1.0 / num_frames as f64;
    let mut band_mean = [0.0_f32; NUM_MELS];
    for m in 0..NUM_MELS {
        band_mean[m] = (band_sum[m] * inv_f) as f32;
    }
    for f in 0..num_frames {
        let row = &mut features[f * NUM_MELS..(f + 1) * NUM_MELS];
        for m in 0..NUM_MELS {
            row[m] -= band_mean[m];
        }
    }

    Ok((num_frames, features))
}

/// Transparent stereo soft-knee peak limiter (ported from `chrome_extension/audio/limiter.js`).
#[derive(Debug, Clone)]
pub struct StereoPeakLimiter {
    ceiling: f32,
    threshold: f32,
    release_coeff: f32,
    env: f32,
    last_gain: f32,
}

impl StereoPeakLimiter {
    pub fn new(sample_rate: u32, ceiling: f32, threshold: f32, release_ms: f32) -> Self {
        let release_coeff =
            (-1.0_f64 / (release_ms.max(1.0) as f64 * 0.001 * sample_rate.max(1) as f64)).exp()
                as f32;
        Self {
            ceiling,
            threshold,
            release_coeff,
            env: 0.0,
            last_gain: 1.0,
        }
    }

    pub fn studio_default(sample_rate: u32) -> Self {
        Self::new(sample_rate, 0.96, 0.82, 80.0)
    }

    pub fn reset(&mut self) {
        self.env = 0.0;
        self.last_gain = 1.0;
    }

    pub fn last_gain(&self) -> f32 {
        self.last_gain
    }

    pub fn last_reduction_db(&self) -> f32 {
        if self.last_gain >= 0.9999 {
            0.0
        } else {
            20.0 * self.last_gain.max(1e-6).log10()
        }
    }

    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) -> f32 {
        let n = left.len().min(right.len());
        let thr = self.threshold;
        let ceil = self.ceiling;
        let rel = self.release_coeff;
        let knee_room = (ceil - thr).max(1e-6);
        let mut env = self.env;
        let mut min_gain = 1.0_f32;

        for i in 0..n {
            let peak = left[i].abs().max(right[i].abs());
            if peak > env {
                env = peak;
            } else {
                env = env * rel + peak * (1.0 - rel);
            }
            let gain = if env > thr {
                let over = env - thr;
                let target = thr + knee_room * (over / knee_room).tanh();
                target / env
            } else {
                1.0
            };
            left[i] = (left[i] * gain).clamp(-0.995, 0.995);
            right[i] = (right[i] * gain).clamp(-0.995, 0.995);
            if gain < min_gain {
                min_gain = gain;
            }
        }
        self.env = env;
        self.last_gain = min_gain;
        min_gain
    }
}

/// Stereo Mid/Side synthesis helper with exact mixture complement (`vocals + accomp == aligned`).
pub fn synthesize_stereo_stems(
    aligned_l: &[f32],
    aligned_r: &[f32],
    mid_corr: &[f32],
    side_corr: &[f32],
    vocals_l: &mut [f32],
    vocals_r: &mut [f32],
    accomp_l: &mut [f32],
    accomp_r: &mut [f32],
) {
    let n = aligned_l
        .len()
        .min(aligned_r.len())
        .min(mid_corr.len())
        .min(side_corr.len());
    for i in 0..n {
        let vl = aligned_l[i] + (mid_corr[i] + side_corr[i]);
        let vr = aligned_r[i] + (mid_corr[i] - side_corr[i]);
        vocals_l[i] = vl;
        vocals_r[i] = vr;
        accomp_l[i] = aligned_l[i] - vl;
        accomp_r[i] = aligned_r[i] - vr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_noise(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
                u * 0.25
            })
            .collect()
    }

    #[test]
    fn test_exact_ola_reconstruction_48k_and_16k() {
        for geom in [FULLBAND, WIDEBAND] {
            let x = lcg_noise(geom.sample_rate as usize, 42);
            let mut stft = StftChannelState::new(geom);
            let hop = geom.hop_length;
            let pad_left = geom.pad_left();
            let flush = geom.flush_frames();

            let mut padded = x.clone();
            padded.resize(x.len() + flush * hop, 0.0);

            let mut ri = vec![0.0_f32; geom.n_bins() * 2];
            let mut hop_out = vec![0.0_f32; hop];
            let mut all_out = Vec::with_capacity(padded.len());

            for chunk in padded.chunks_exact(hop) {
                stft.analyze_hop(chunk, &mut ri).unwrap();
                stft.synthesize_hop(&ri, true, &mut hop_out).unwrap();
                all_out.extend_from_slice(&hop_out);
            }

            let y = &all_out[pad_left..pad_left + x.len()];
            let max_err = x
                .iter()
                .zip(y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-6,
                "OLA reconstruction error too high at {} Hz: {}",
                geom.sample_rate,
                max_err
            );
        }
    }

    #[test]
    fn test_streaming_resampler_chunk_invariance() {
        for (src, dst) in [(44_100, 48_000), (48_000, 16_000), (16_000, 48_000)] {
            let x = lcg_noise(src as usize / 2, 1337);
            let single = resample_mono(&x, src, dst).unwrap();

            let mut stream = StreamingResampler::new(src, dst).unwrap();
            let mut chunked = Vec::new();
            let mut pos = 0;
            let sizes = [113, 480, 1024, 37, 2048, 511];
            let mut si = 0;
            while pos < x.len() {
                let end = (pos + sizes[si % sizes.len()]).min(x.len());
                si += 1;
                let y = stream.push(&x[pos..end], false).unwrap();
                chunked.extend_from_slice(&y);
                pos = end;
            }
            chunked.extend_from_slice(&stream.push(&[], true).unwrap());

            assert_eq!(single.len(), chunked.len(), "length mismatch {src}->{dst}");
            let max_err = single
                .iter()
                .zip(chunked.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-6,
                "resampler chunk invariance error too high {src}->{dst}: {max_err}"
            );
        }
    }

    #[test]
    fn test_kaldi_fbank80_cmn() {
        let sr = 16_000;
        let samples: Vec<f32> = (0..sr)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let (frames, feats) = kaldi_fbank80_cmn(&samples).unwrap();
        assert_eq!(frames, (sr - 400) / 160 + 1);
        assert_eq!(feats.len(), frames * 80);
        assert!(feats.iter().all(|v| v.is_finite()));

        // Verify utterance CMN: every band's mean over time is ~0
        for m in 0..80 {
            let mean: f64 = (0..frames).map(|f| feats[f * 80 + m] as f64).sum::<f64>() / frames as f64;
            assert!(mean.abs() < 1e-5, "band {m} mean not zero after CMN: {mean}");
        }
    }

    #[test]
    fn test_mid_side_exact_complement_and_limiter() {
        let n = 480;
        let aligned_l = lcg_noise(n, 1);
        let aligned_r = lcg_noise(n, 2);
        let mid_c = lcg_noise(n, 3);
        let side_c = lcg_noise(n, 4);
        let mut vl = vec![0.0; n];
        let mut vr = vec![0.0; n];
        let mut al = vec![0.0; n];
        let mut ar = vec![0.0; n];
        synthesize_stereo_stems(
            &aligned_l,
            &aligned_r,
            &mid_c,
            &side_c,
            &mut vl,
            &mut vr,
            &mut al,
            &mut ar,
        );
        for i in 0..n {
            assert!(((vl[i] + al[i]) - aligned_l[i]).abs() < 1e-7);
            assert!(((vr[i] + ar[i]) - aligned_r[i]).abs() < 1e-7);
        }

        // Limiter bounds 150% boosted stereo signal strictly within [-0.995, 0.995]
        let mut limiter = StereoPeakLimiter::studio_default(48_000);
        let mut l: Vec<f32> = (0..1024).map(|i| 1.5 * (i as f32 * 0.1).sin()).collect();
        let mut r: Vec<f32> = (0..1024).map(|i| 1.5 * (i as f32 * 0.13).cos()).collect();
        let min_gain = limiter.process_in_place(&mut l, &mut r);
        assert!(min_gain < 0.75);
        assert!(l.iter().all(|&v| v.abs() <= 0.995 + 1e-6));
        assert!(r.iter().all(|&v| v.abs() <= 0.995 + 1e-6));
    }
}
