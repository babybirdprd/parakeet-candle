//! parakeet-candle: A fast, standalone Rust implementation of NVIDIA's Parakeet-TDT ASR models
//! using the Candle ML framework and ONNX. Supports Int8 quantization and long-form audio
//! via chunked inference.

pub mod audio;
pub mod chunking;
pub mod model;
mod onnx;
pub mod timestamps;
pub mod token;

pub use audio::load_and_resample_wav;
pub use chunking::{transcribe_chunked, ChunkConfig};
pub use model::ParakeetModel;
pub use model::{ModelConfig, TimedToken, TranscriptionResult};
pub use onnx::simple_eval;
pub use timestamps::TimestampMode;
