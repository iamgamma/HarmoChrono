//! Lock-free real-time SPSC stereo ring buffers, exact delay-aligned bypass FIFO,
//! and 10-second volatile replay buffer (strictly RAM-only, zeroed on clear/drop).

use rtrb::{Consumer, Producer, RingBuffer};

pub const VOICE_SAMPLE_SECONDS: f64 = 10.0;

/// Exact fixed-sample circular delay line for delay-aligned Wet/Dry & Hold-to-Compare bypass
/// (prevents comb-filtering / echo when mixing original vs processed audio).
#[derive(Debug, Clone)]
pub struct StereoDelayLine {
    delay_samples: usize,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    pos: usize,
}

impl StereoDelayLine {
    pub fn new(delay_samples: usize) -> Self {
        let cap = delay_samples.max(1);
        Self {
            delay_samples,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            pos: 0,
        }
    }

    pub fn set_delay(&mut self, delay_samples: usize) {
        self.delay_samples = delay_samples;
        let cap = delay_samples.max(1);
        self.buf_l.resize(cap, 0.0);
        self.buf_r.resize(cap, 0.0);
        self.reset();
    }

    pub fn delay_samples(&self) -> usize {
        self.delay_samples
    }

    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.pos = 0;
    }

    pub fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let len = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        let d = self.delay_samples;
        if d == 0 {
            out_l[..len].copy_from_slice(&in_l[..len]);
            out_r[..len].copy_from_slice(&in_r[..len]);
            return;
        }
        let mut p = self.pos;
        for i in 0..len {
            let dl = self.buf_l[p];
            let dr = self.buf_r[p];
            self.buf_l[p] = in_l[i];
            self.buf_r[p] = in_r[i];
            out_l[i] = dl;
            out_r[i] = dr;
            p += 1;
            if p >= d {
                p = 0;
            }
        }
        self.pos = p;
    }
}

/// Volatile rolling 10-second A/B Replay & Voice Lock Grab buffer.
/// Strictly RAM-only; zeroed on `clear()` and `Drop`.
#[derive(Debug)]
pub struct VolatileReplayBuffer {
    sample_rate: u32,
    capacity: usize,
    orig_l: Vec<f32>,
    orig_r: Vec<f32>,
    proc_l: Vec<f32>,
    proc_r: Vec<f32>,
    write_pos: usize,
    filled: usize,
}

#[derive(Debug, Clone)]
pub struct ReplaySnapshot {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl VolatileReplayBuffer {
    pub fn new(sample_rate: u32, seconds: f64) -> Self {
        let cap = ((sample_rate as f64) * seconds).round().max(1.0) as usize;
        Self {
            sample_rate,
            capacity: cap,
            orig_l: vec![0.0; cap],
            orig_r: vec![0.0; cap],
            proc_l: vec![0.0; cap],
            proc_r: vec![0.0; cap],
            write_pos: 0,
            filled: 0,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn clear(&mut self) {
        self.orig_l.fill(0.0);
        self.orig_r.fill(0.0);
        self.proc_l.fill(0.0);
        self.proc_r.fill(0.0);
        self.write_pos = 0;
        self.filled = 0;
    }

    pub fn append(&mut self, orig_l: &[f32], orig_r: &[f32], proc_l: &[f32], proc_r: &[f32]) {
        let len = orig_l
            .len()
            .min(orig_r.len())
            .min(proc_l.len())
            .min(proc_r.len());
        let cap = self.capacity;
        let mut wp = self.write_pos;
        for i in 0..len {
            self.orig_l[wp] = orig_l[i];
            self.orig_r[wp] = orig_r[i];
            self.proc_l[wp] = proc_l[i];
            self.proc_r[wp] = proc_r[i];
            wp += 1;
            if wp >= cap {
                wp = 0;
            }
        }
        self.write_pos = wp;
        self.filled = cap.min(self.filled + len);
    }

    /// Snapshot chronological audio for the last `max_seconds` ("orig" or "proc").
    pub fn snapshot(&self, which: &str, max_seconds: f64) -> ReplaySnapshot {
        let requested = (max_seconds * self.sample_rate as f64).round().max(0.0) as usize;
        let n = self.filled.min(requested);
        if n == 0 {
            return ReplaySnapshot {
                sample_rate: self.sample_rate,
                left: Vec::new(),
                right: Vec::new(),
            };
        }
        let (src_l, src_r) = if which == "orig" {
            (&self.orig_l, &self.orig_r)
        } else {
            (&self.proc_l, &self.proc_r)
        };
        let mut out_l = vec![0.0_f32; n];
        let mut out_r = vec![0.0_f32; n];
        let cap = self.capacity;
        let start = (self.write_pos + cap - n) % cap;
        let first = n.min(cap - start);
        out_l[..first].copy_from_slice(&src_l[start..start + first]);
        out_r[..first].copy_from_slice(&src_r[start..start + first]);
        if first < n {
            out_l[first..].copy_from_slice(&src_l[..n - first]);
            out_r[first..].copy_from_slice(&src_r[..n - first]);
        }
        ReplaySnapshot {
            sample_rate: self.sample_rate,
            left: out_l,
            right: out_r,
        }
    }
}

impl Drop for VolatileReplayBuffer {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Wait-free SPSC interleaved stereo audio ring buffer (powered by `rtrb`).
/// Safe to split across a real-time OS audio callback thread and the inference worker thread.
pub struct StereoSpscProducer {
    prod: Producer<f32>,
}

pub struct StereoSpscConsumer {
    cons: Consumer<f32>,
}

pub fn create_stereo_spsc(capacity_frames: usize) -> (StereoSpscProducer, StereoSpscConsumer) {
    let (prod, cons) = RingBuffer::<f32>::new(capacity_frames.max(256) * 2);
    (StereoSpscProducer { prod }, StereoSpscConsumer { cons })
}

impl StereoSpscProducer {
    #[inline]
    pub fn available_frames(&self) -> usize {
        self.prod.slots() / 2
    }

    /// Push planar stereo frames as interleaved `[L, R]` pairs.
    /// Returns number of frames actually pushed (never blocks or allocates).
    pub fn push_planar(&mut self, left: &[f32], right: &[f32]) -> usize {
        let frames = left.len().min(right.len());
        let avail_frames = self.prod.slots() / 2;
        let to_write = frames.min(avail_frames);
        if to_write == 0 {
            return 0;
        }
        if let Ok(mut chunk) = self.prod.write_chunk_uninit(to_write * 2) {
            let (s1, s2) = chunk.as_mut_slices();
            let mut f = 0;
            for pair in s1.chunks_exact_mut(2) {
                pair[0].write(left[f]);
                pair[1].write(right[f]);
                f += 1;
            }
            for pair in s2.chunks_exact_mut(2) {
                pair[0].write(left[f]);
                pair[1].write(right[f]);
                f += 1;
            }
            // SAFETY: every element in s1 and s2 (total 2 * to_write, even length) was initialized.
            unsafe {
                chunk.commit_all();
            }
            return f;
        }
        0
    }

    /// Push interleaved stereo `[L, R, ...]` samples directly from a real-time audio callback.
    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> usize {
        let frames = interleaved.len() / 2;
        let to_write = frames.min(self.prod.slots() / 2);
        if to_write == 0 {
            return 0;
        }
        let samples = to_write * 2;
        if let Ok(mut chunk) = self.prod.write_chunk_uninit(samples) {
            let (s1, s2) = chunk.as_mut_slices();
            let n1 = s1.len();
            for (dst, &src) in s1.iter_mut().zip(&interleaved[..n1]) {
                dst.write(src);
            }
            for (dst, &src) in s2.iter_mut().zip(&interleaved[n1..samples]) {
                dst.write(src);
            }
            unsafe {
                chunk.commit_all();
            }
            return to_write;
        }
        0
    }
}

impl StereoSpscConsumer {
    #[inline]
    pub fn available_frames(&self) -> usize {
        self.cons.slots() / 2
    }

    /// Drop `frames` oldest frames (for bounded clock-drift recovery).
    pub fn discard_frames(&mut self, frames: usize) -> usize {
        let to_drop = frames.min(self.cons.slots() / 2);
        if to_drop == 0 {
            return 0;
        }
        if let Ok(chunk) = self.cons.read_chunk(to_drop * 2) {
            chunk.commit_all();
            return to_drop;
        }
        0
    }

    /// Pop up to `out_l.len()` frames into planar buffers. Returns frames popped.
    pub fn pop_planar(&mut self, out_l: &mut [f32], out_r: &mut [f32]) -> usize {
        let max_frames = out_l.len().min(out_r.len());
        let to_read = max_frames.min(self.cons.slots() / 2);
        if to_read == 0 {
            return 0;
        }
        if let Ok(chunk) = self.cons.read_chunk(to_read * 2) {
            let (s1, s2) = chunk.as_slices();
            let mut f = 0;
            for pair in s1.chunks_exact(2) {
                out_l[f] = pair[0];
                out_r[f] = pair[1];
                f += 1;
            }
            for pair in s2.chunks_exact(2) {
                out_l[f] = pair[0];
                out_r[f] = pair[1];
                f += 1;
            }
            chunk.commit_all();
            return f;
        }
        0
    }

    /// Pop interleaved stereo `[L, R, ...]` frames directly into a real-time playback callback buffer.
    pub fn pop_interleaved(&mut self, dst: &mut [f32]) -> usize {
        let max_frames = dst.len() / 2;
        let to_read = max_frames.min(self.cons.slots() / 2);
        if to_read == 0 {
            return 0;
        }
        let samples = to_read * 2;
        if let Ok(chunk) = self.cons.read_chunk(samples) {
            let (s1, s2) = chunk.as_slices();
            let n1 = s1.len();
            dst[..n1].copy_from_slice(s1);
            dst[n1..samples].copy_from_slice(s2);
            chunk.commit_all();
            return to_read;
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spsc_and_volatile_replay_zeroize() {
        // 1. StereoDelayLine exact sample delay
        let mut dl = StereoDelayLine::new(5);
        let in_l: Vec<f32> = (1..=10).map(|i| i as f32).collect();
        let in_r: Vec<f32> = (1..=10).map(|i| -(i as f32)).collect();
        let mut out_l = vec![0.0_f32; 10];
        let mut out_r = vec![0.0_f32; 10];
        dl.process(&in_l, &in_r, &mut out_l, &mut out_r);
        assert_eq!(&out_l[..5], &[0.0; 5]);
        assert_eq!(&out_l[5..], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(&out_r[5..], &[-1.0, -2.0, -3.0, -4.0, -5.0]);

        // 2. VolatileReplayBuffer wrap-around & zeroing
        let mut rep = VolatileReplayBuffer::new(100, 1.0); // 100 samples capacity
        let a: Vec<f32> = (0..70).map(|i| i as f32).collect();
        let b: Vec<f32> = (70..140).map(|i| i as f32).collect();
        rep.append(&a, &a, &a, &a);
        rep.append(&b, &b, &b, &b);
        let snap = rep.snapshot("orig", 0.5); // last 50 samples = 90..140
        assert_eq!(snap.left.len(), 50);
        assert_eq!(snap.left[0], 90.0);
        assert_eq!(snap.left[49], 139.0);
        rep.clear();
        assert_eq!(rep.snapshot("orig", 1.0).left.len(), 0);
        assert!(rep.orig_l.iter().all(|&x| x == 0.0));

        // 3. Wait-free SPSC ring buffer push/pop & discard
        let (mut prod, mut cons) = create_stereo_spsc(512);
        let src_l: Vec<f32> = (0..128).map(|i| i as f32 * 0.01).collect();
        let src_r: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.01).collect();
        assert_eq!(prod.push_planar(&src_l, &src_r), 128);
        assert_eq!(cons.available_frames(), 128);
        assert_eq!(cons.discard_frames(28), 28);
        let mut dst_l = vec![0.0_f32; 100];
        let mut dst_r = vec![0.0_f32; 100];
        assert_eq!(cons.pop_planar(&mut dst_l, &mut dst_r), 100);
        assert!((dst_l[0] - 0.28).abs() < 1e-6);
        assert!((dst_r[99] + 1.27).abs() < 1e-6);
    }
}
