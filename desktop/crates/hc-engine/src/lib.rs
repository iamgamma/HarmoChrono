//! HarmoChrono native Rust audio & ONNX streaming engine.

pub mod audio_io;
pub mod catalog;
pub mod dsp;
pub mod file_proc;
pub mod linux_audio;
pub mod onnx_stream;
pub mod qa;
pub mod ring;

pub fn engine_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
