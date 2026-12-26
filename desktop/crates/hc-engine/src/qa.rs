//! Voice Lock Enrollment Quality Assurance (ported from `chrome_extension/audio/enrollment_qa.js`).
//!
//! Evaluates a speaker reference clip for speech duration, RMS/SNR floor, clipping,
//! and multi-window spectral stability (`GOOD`, `TOO_SHORT`, `TOO_QUIET`, `CLIPPING`,
//! `HIGH_NOISE_OR_OVERLAP`, `TWO_VOICES`).

use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnrollmentQaMetrics {
    pub total_sec: f64,
    pub active_sec: f64,
    pub rms_db: f64,
    pub active_rms_db: f64,
    pub noise_floor_db: f64,
    pub snr_db: f64,
    pub peak: f64,
    pub clip_pct: f64,
    pub stability_score: f64,
    pub spectral_flatness: f64,
    pub half_cosine: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnrollmentQaResult {
    pub status: String, // "pass" | "warn" | "fail"
    pub badge: String,
    pub badges: Vec<String>,
    pub message: Vec<String>, // [localeKey, arg1, ...]
    pub metrics: EnrollmentQaMetrics,
}

fn round_digits(v: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (v * scale).round() / scale
}

fn percentile(sorted: &[f32], p: f64) -> f64 {
    if sorted.is_empty() {
        return -100.0;
    }
    let idx = ((p / 100.0) * sorted.len() as f64).floor() as isize;
    let idx = idx.clamp(0, (sorted.len() - 1) as isize) as usize;
    sorted[idx] as f64
}

pub fn vec_cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / ((na * nb).sqrt() + 1e-9)
}

pub fn vec_cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        let av = a[i] as f64;
        let bv = b[i] as f64;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    (dot / ((na * nb).sqrt() + 1e-8)) as f32
}

/// Evaluate enrollment audio clip quality with the exact same thresholds and badges as Studio.
pub fn evaluate_enrollment_clip(
    left: &[f32],
    right: Option<&[f32]>,
    sample_rate: u32,
    half_embeddings: Option<(&[f32], &[f32])>,
) -> EnrollmentQaResult {
    let n = left.len();
    let mono: Vec<f32> = match right {
        Some(r) if r.len() >= n => (0..n).map(|i| 0.5 * (left[i] + r[i])).collect(),
        _ => left.to_vec(),
    };

    let sr = sample_rate.max(8000) as f64;
    let total_sec = n as f64 / sr;

    if n == 0 || total_sec < 0.25 {
        return EnrollmentQaResult {
            status: "fail".to_string(),
            badge: "TOO_SHORT".to_string(),
            badges: vec!["TOO_SHORT".to_string()],
            message: vec!["qaShort".to_string(), format!("{total_sec:.1}")],
            metrics: EnrollmentQaMetrics {
                total_sec: round_digits(total_sec, 2),
                active_sec: 0.0,
                rms_db: -100.0,
                active_rms_db: -100.0,
                noise_floor_db: -100.0,
                snr_db: 0.0,
                peak: 0.0,
                clip_pct: 0.0,
                stability_score: 0.0,
                spectral_flatness: 1.0,
                half_cosine: None,
            },
        };
    }

    // 1. Overall RMS, peak, clipping ratio
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut clipped_count = 0_usize;
    for &sample in &mono {
        let s = if sample.is_finite() { sample as f64 } else { 0.0 };
        let a = s.abs();
        sum_sq += s * s;
        if a > peak {
            peak = a;
        }
        if a >= 0.985 {
            clipped_count += 1;
        }
    }
    let rms = (sum_sq / n as f64).sqrt();
    let rms_db = 20.0 * (rms + 1e-10).log10();
    let clip_ratio = clipped_count as f64 / n as f64;

    // 2. Frame-wise energy (25 ms window, 10 ms hop)
    let win_len = (0.025 * sr).round().max(160.0) as usize;
    let hop = (0.010 * sr).round().max(80.0) as usize;
    let num_frames = if n >= win_len {
        (n - win_len) / hop + 1
    } else {
        1
    };
    let mut frame_db = vec![-100.0_f32; num_frames];
    let mut frame_rms = vec![0.0_f32; num_frames];

    for f in 0..num_frames {
        let st = f * hop;
        let end = (st + win_len).min(n);
        let len = (end - st).max(1);
        let mut e = 0.0_f64;
        for &s in &mono[st..end] {
            let v = if s.is_finite() { s as f64 } else { 0.0 };
            e += v * v;
        }
        let fr = (e / len as f64).sqrt();
        frame_rms[f] = fr as f32;
        frame_db[f] = (20.0 * (fr + 1e-10).log10()) as f32;
    }

    let mut sorted_db = frame_db.clone();
    sorted_db.sort_by(|a, b| a.total_cmp(b));
    let noise_floor_db = percentile(&sorted_db, 15.0);
    let speech_ref_db = percentile(&sorted_db, 85.0);
    let snr_db = (speech_ref_db - noise_floor_db).max(0.0);

    // Adaptive speech activity mask with 2-frame hangover smoothing
    let act_thresh = (-44.0_f64).max(
        (speech_ref_db - 18.0).min((noise_floor_db + 6.0).max(speech_ref_db - 24.0)),
    );
    let mut active_mask = vec![0_u8; num_frames];
    let mut hang = 0_u8;
    for f in 0..num_frames {
        let raw_active = (frame_db[f] as f64) >= act_thresh && (frame_db[f] as f64) >= -44.0;
        if raw_active {
            active_mask[f] = 1;
            hang = 2;
        } else if hang > 0 {
            active_mask[f] = 1;
            hang -= 1;
        }
    }

    let mut active_frames = 0_usize;
    let mut active_sq_sum = 0.0_f64;
    let mut active_indices = Vec::new();
    for f in 0..num_frames {
        if active_mask[f] != 0 {
            active_frames += 1;
            let fr = frame_rms[f] as f64;
            active_sq_sum += fr * fr;
            active_indices.push(f);
        }
    }
    let active_sec = active_frames as f64 * 0.010;
    let active_rms_db = if active_frames > 0 {
        20.0 * ((active_sq_sum / active_frames as f64).sqrt() + 1e-10).log10()
    } else {
        -100.0
    };

    // 3. Multi-window spectral stability across 16 log-spaced speech bands (120 Hz .. min(6800, 0.45*sr))
    let n_fft = win_len.next_power_of_two();
    let n_bins = n_fft / 2 + 1;
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let mut fft_in = vec![0.0_f64; n_fft];
    let mut fft_out = r2c.make_output_vec();
    let mut fft_scratch = r2c.make_scratch_vec();

    // Symmetric Hann window matching enrollment_qa.js (denominator win_len - 1)
    let hann: Vec<f64> = (0..win_len)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (win_len.saturating_sub(1).max(1)) as f64).cos())
        .collect();

    const N_BANDS: usize = 16;
    let f_min = 120.0_f64;
    let f_max = 6800.0_f64.min(sr * 0.45);
    let mut band_edges = [0_usize; N_BANDS + 1];
    for b in 0..=N_BANDS {
        let hz = f_min * (f_max / f_min).powf(b as f64 / N_BANDS as f64);
        let bin = ((hz * n_fft as f64) / sr).round() as isize;
        band_edges[b] = bin.clamp(1, (n_bins - 1) as isize) as usize;
    }

    let mut first_half_spec = [0.0_f64; N_BANDS];
    let mut second_half_spec = [0.0_f64; N_BANDS];
    let mut q_specs = [[0.0_f64; N_BANDS]; 4];
    let mut q_counts = [0_usize; 4];
    let mut n_h1 = 0_usize;
    let mut n_h2 = 0_usize;
    let mut flat_sum = 0.0_f64;

    let stride = (active_indices.len() / 120).max(1);
    let half_cut = active_indices.len() / 2;
    let mut spec_count = 0_usize;

    for idx in (0..active_indices.len()).step_by(stride) {
        let f = active_indices[idx];
        let st = f * hop;
        if st + win_len > n {
            continue;
        }
        fft_in.fill(0.0);
        for i in 0..win_len {
            let s = mono[st + i];
            fft_in[i] = (if s.is_finite() { s as f64 } else { 0.0 }) * hann[i];
        }
        let _ = r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut fft_scratch);

        let mut band_vec = [0.0_f64; N_BANDS];
        let mut geom_log_sum = 0.0_f64;
        let mut arith_sum = 0.0_f64;
        for b in 0..N_BANDS {
            let k0 = band_edges[b];
            let k1 = band_edges[b + 1].max(k0 + 1).min(n_bins);
            let mut p_sum = 0.0_f64;
            for c in &fft_out[k0..k1] {
                p_sum += c.re * c.re + c.im * c.im;
            }
            let p_mean = p_sum / (k1 - k0).max(1) as f64 + 1e-12;
            band_vec[b] = (p_mean + 1e-10).log10() + 10.0;
            geom_log_sum += p_mean.ln();
            arith_sum += p_mean;
        }
        let flatness = (geom_log_sum / N_BANDS as f64).exp() / (arith_sum / N_BANDS as f64 + 1e-12);
        flat_sum += flatness;
        spec_count += 1;

        if idx < half_cut {
            for b in 0..N_BANDS {
                first_half_spec[b] += band_vec[b];
            }
            n_h1 += 1;
        } else {
            for b in 0..N_BANDS {
                second_half_spec[b] += band_vec[b];
            }
            n_h2 += 1;
        }
        let q = ((idx * 4) / active_indices.len().max(1)).min(3);
        for b in 0..N_BANDS {
            q_specs[q][b] += band_vec[b];
        }
        q_counts[q] += 1;
    }

    let mut stability_score = 0.0_f64;
    let mean_flatness = if spec_count > 0 {
        flat_sum / spec_count as f64
    } else {
        1.0
    };

    if n_h1 > 0 && n_h2 > 0 {
        let center = |arr: &[f64; N_BANDS], cnt: usize| -> [f64; N_BANDS] {
            let mut out = [0.0_f64; N_BANDS];
            let mut m = 0.0;
            for b in 0..N_BANDS {
                out[b] = arr[b] / cnt as f64;
                m += out[b];
            }
            m /= N_BANDS as f64;
            for v in &mut out {
                *v -= m;
            }
            out
        };
        let h1 = center(&first_half_spec, n_h1);
        let h2 = center(&second_half_spec, n_h2);
        let half_spec_cos = vec_cosine_f64(&h1, &h2).max(0.0);

        let mut valid_q = Vec::new();
        for q in 0..4 {
            if q_counts[q] >= 2 {
                valid_q.push(center(&q_specs[q], q_counts[q]));
            }
        }
        if valid_q.len() >= 3 {
            let mut q_sum = 0.0;
            let mut q_pairs = 0_usize;
            for i in 0..valid_q.len() {
                for j in (i + 1)..valid_q.len() {
                    let c = vec_cosine_f64(&valid_q[i], &valid_q[j]).max(0.0);
                    q_sum += c;
                    q_pairs += 1;
                }
            }
            let q_mean = if q_pairs > 0 {
                q_sum / q_pairs as f64
            } else {
                half_spec_cos
            };
            stability_score = 0.55 * half_spec_cos + 0.45 * q_mean;
        } else {
            stability_score = half_spec_cos;
        }

        if mean_flatness > 0.45 {
            let penalty = ((mean_flatness - 0.45) * 1.1).min(0.45);
            stability_score = (stability_score - penalty).max(0.0);
        }
    }

    let half_cosine = half_embeddings.map(|(a, b)| round_digits(vec_cosine_f32(a, b) as f64, 3));

    // 4. Structured decision rules
    let mut badges: Vec<String> = Vec::new();
    let mut status = "pass".to_string();
    let mut message = vec![if total_sec < 6.0 {
        "qaGoodShort".to_string()
    } else {
        "qaGood".to_string()
    }];

    if total_sec < 1.2 {
        badges.push("TOO_SHORT".to_string());
        status = "fail".to_string();
        message = vec!["qaShort".to_string(), format!("{total_sec:.1}")];
    } else if rms_db < -42.0 && peak < 0.025 {
        badges.push("TOO_QUIET".to_string());
        status = "fail".to_string();
        message = vec!["qaQuiet".to_string(), format!("{rms_db:.1}")];
    } else if active_sec < 1.0 {
        badges.push("TOO_SHORT".to_string());
        status = "fail".to_string();
        message = vec!["qaLittleSpeech".to_string(), format!("{active_sec:.1}")];
    } else if active_rms_db < -36.0 {
        badges.push("TOO_QUIET".to_string());
        status = "fail".to_string();
        message = vec!["qaQuiet".to_string(), format!("{active_rms_db:.1}")];
    }

    if peak >= 0.985 && clip_ratio >= 0.003 {
        badges.push("CLIPPING".to_string());
        if status == "pass" {
            status = if clip_ratio >= 0.02 { "fail" } else { "warn" }.to_string();
            message = vec![
                "qaClipping".to_string(),
                format!("{:.1}", clip_ratio * 100.0),
            ];
        }
    }

    let low_snr = snr_db < 8.0 && mean_flatness > 0.25;
    let very_high_noise = mean_flatness > 0.55;
    let low_stability = stability_score < 0.72;
    let low_half_emb = half_cosine.is_some_and(|c| c < 0.65);

    if status != "fail" && (low_snr || very_high_noise || low_stability || low_half_emb) {
        badges.push("HIGH_NOISE_OR_OVERLAP".to_string());
        if status == "pass" {
            status = if half_cosine.is_some_and(|c| c < 0.50) || very_high_noise {
                "fail"
            } else {
                "warn"
            }
            .to_string();
            message = if low_half_emb {
                vec!["qaTwoVoices".to_string()]
            } else if low_stability {
                vec!["qaUnstable".to_string()]
            } else {
                vec!["qaNoisy".to_string(), format!("{snr_db:.1}")]
            };
        }
    }

    if badges.is_empty() {
        badges.push("GOOD".to_string());
    }
    let primary_badge = badges[0].clone();

    EnrollmentQaResult {
        status,
        badge: primary_badge,
        badges,
        message,
        metrics: EnrollmentQaMetrics {
            total_sec: round_digits(total_sec, 2),
            active_sec: round_digits(active_sec, 2),
            rms_db: round_digits(rms_db, 1),
            active_rms_db: round_digits(active_rms_db, 1),
            noise_floor_db: round_digits(noise_floor_db, 1),
            snr_db: round_digits(snr_db, 1),
            peak: round_digits(peak, 3),
            clip_pct: round_digits(clip_ratio * 100.0, 2),
            stability_score: round_digits(stability_score, 3),
            spectral_flatness: round_digits(mean_flatness, 3),
            half_cosine,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enrollment_qa_badges() {
        let sr = 16000;

        // 1. TOO_SHORT
        let short = vec![0.1_f32; sr / 2]; // 0.5s
        let qa_short = evaluate_enrollment_clip(&short, None, sr as u32, None);
        assert_eq!(qa_short.badge, "TOO_SHORT");
        assert_eq!(qa_short.status, "fail");

        // 2. TOO_QUIET
        let quiet = vec![0.0005_f32; sr * 3];
        let qa_quiet = evaluate_enrollment_clip(&quiet, None, sr as u32, None);
        assert_eq!(qa_quiet.badge, "TOO_QUIET");
        assert_eq!(qa_quiet.status, "fail");

        // 3. CLIPPING
        let mut clipped = Vec::with_capacity(sr * 3);
        for i in 0..(sr * 3) {
            let t = i as f32 / sr as f32;
            let s = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 2.5;
            clipped.push(s.clamp(-1.0, 1.0));
        }
        let qa_clip = evaluate_enrollment_clip(&clipped, None, sr as u32, None);
        assert_eq!(qa_clip.badge, "CLIPPING");
        assert!(qa_clip.status == "fail" || qa_clip.status == "warn");

        // 4. GOOD (stable speech-like harmonic formants with natural pauses)
        let mut good = Vec::with_capacity(sr * 4);
        for i in 0..(sr * 4) {
            let t = i as f32 / sr as f32;
            let env = if (t % 1.0) < 0.8 { 0.18 } else { 0.001 };
            let sig = env
                * (0.6 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 540.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 1260.0 * t).sin());
            good.push(sig);
        }
        let qa_good = evaluate_enrollment_clip(&good, None, sr as u32, None);
        assert_eq!(qa_good.badge, "GOOD", "unexpected QA: {:?}", qa_good);
        assert_eq!(qa_good.status, "pass");
    }
}
