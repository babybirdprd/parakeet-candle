use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;
use std::path::Path;

use crate::audio::FeatureExtractor;
use crate::onnx::simple_eval;
use crate::token::Tokenizer;

/// A token with timing information
#[derive(Debug, Clone)]
pub struct TimedToken {
    pub text: String,
    pub start: f32,
    pub end: f32,
}

/// Result of transcription with optional timestamps
#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub text: String,
    pub tokens: Vec<TimedToken>,
}

#[derive(Clone)]
pub struct ModelConfig {
    pub encoder_path: std::path::PathBuf,
    pub decoder_path: std::path::PathBuf,
    pub vocab_path: std::path::PathBuf,
    pub device: Device,
    pub use_fp8: bool,
}

pub struct ParakeetModel {
    encoder: candle_onnx::onnx::ModelProto,
    decoder: candle_onnx::onnx::ModelProto,
    tokenizer: Tokenizer,
    feature_extractor: FeatureExtractor,
    device: Device,
    model_dir: std::path::PathBuf,

    #[allow(dead_code)]
    config: ModelConfig,
}

impl ParakeetModel {
    pub fn load(config: ModelConfig) -> Result<Self> {
        let encoder =
            candle_onnx::read_file(&config.encoder_path).context("Failed to load encoder")?;
        let decoder =
            candle_onnx::read_file(&config.decoder_path).context("Failed to load decoder")?;
        let tokenizer = Tokenizer::load(&config.vocab_path).context("Failed to load vocab")?;
        let feature_extractor =
            FeatureExtractor::new().context("Failed to create feature extractor")?;

        let model_dir = config.encoder_path.parent().unwrap().to_path_buf();

        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            feature_extractor,
            device: config.device.clone(),
            model_dir,
            config,
        })
    }

    pub fn transcribe(
        &self,
        audio_path: &Path,
        mode: crate::timestamps::TimestampMode,
    ) -> Result<TranscriptionResult> {
        // 1. Load Audio
        let mut reader = hound::WavReader::open(audio_path).context("Failed to open wav file")?;
        let spec = reader.spec();
        let source_sr = spec.sample_rate as usize;
        let target_sr = 16000;

        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect();

        let samples = if source_sr != target_sr {
            let ratio = source_sr as f32 / target_sr as f32;
            let target_len = (samples.len() as f32 / ratio).ceil() as usize;
            let mut resampled = Vec::with_capacity(target_len);

            if source_sr % target_sr == 0 {
                // Integer ratio (e.g. 48000 -> 16000), use averaging
                let step = source_sr / target_sr;
                for i in 0..target_len {
                    let start = i * step;
                    let end = (start + step).min(samples.len());
                    let sum: f32 = samples[start..end].iter().sum();
                    let count = (end - start) as f32;
                    if count > 0.0 {
                        resampled.push(sum / count);
                    } else {
                        resampled.push(0.0);
                    }
                }
            } else {
                // Linear interpolation for non-integer ratios
                for i in 0..target_len {
                    let src_idx = i as f32 * ratio;
                    let idx0 = src_idx.floor() as usize;
                    let idx1 = (idx0 + 1).min(samples.len() - 1);
                    let t = src_idx - idx0 as f32;

                    let s0 = samples.get(idx0).copied().unwrap_or(0.0);
                    let s1 = samples.get(idx1).copied().unwrap_or(0.0);

                    resampled.push(s0 * (1.0 - t) + s1 * t);
                }
            }
            resampled
        } else {
            samples
        };

        // 2. Extract Features
        let features = self.feature_extractor.extract(&samples)?; // [1, T, 128]
                                                                  // Permute to [1, 128, T] for encoder
        let features = features.permute((0, 2, 1))?;

        // Instance Normalization (Standardize per feature channel)
        let mean = features.mean_keepdim(2)?;
        let diff = features.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(2)?;
        let std = (var + 1e-5)?.sqrt()?;
        let features = diff.broadcast_div(&std)?;

        println!("Features Shape: {:?}", features.dims());

        let length_val = features.dim(2)? as i64;
        let length = Tensor::from_vec(vec![length_val], (1,), &self.device)?;

        // 3. Run Encoder
        let mut enc_inputs = HashMap::new();
        enc_inputs.insert("audio_signal".to_string(), features);
        enc_inputs.insert("length".to_string(), length);

        let enc_outputs_map = simple_eval(&self.encoder, enc_inputs, Some(&self.model_dir))?;
        let encoded = enc_outputs_map
            .get("outputs")
            .context("Missing encoder output")?;

        // 4. TDT Greedy Decode (corrected algorithm)
        let t_enc = encoded.dim(2)?;
        let mut t = 0;
        let mut collected_tokens = Vec::new();
        let mut frame_indices = Vec::new();

        // Initial states: [2, 1, 640]
        let mut state_1 = Tensor::zeros((2, 1, 640), DType::F32, &self.device)?;
        let mut state_2 = Tensor::zeros((2, 1, 640), DType::F32, &self.device)?;

        // TDT uses blank_id = vocab_size - 1
        let vocab_size = self.tokenizer.vocab_size();
        let blank_id = (vocab_size - 1) as i64;
        let max_tokens_per_step = 10;

        // Start with blank as last token
        let mut last_token = blank_id;
        let mut emitted_tokens = 0usize;

        while t < t_enc {
            // Slice encoder output at t: [1, 1024, 1]
            let enc_t = encoded.narrow(2, t, 1)?;

            // Prepare decoder inputs (use i64 for targets)
            let targets = Tensor::from_vec(vec![last_token], (1, 1), &self.device)?;
            let target_length = Tensor::from_vec(vec![1i64], (1,), &self.device)?;

            let mut dec_inputs = HashMap::new();
            dec_inputs.insert("encoder_outputs".to_string(), enc_t);
            dec_inputs.insert("targets".to_string(), targets);
            dec_inputs.insert("target_length".to_string(), target_length);
            dec_inputs.insert("input_states_1".to_string(), state_1.clone());
            dec_inputs.insert("input_states_2".to_string(), state_2.clone());

            let dec_outputs = simple_eval(&self.decoder, dec_inputs, Some(&self.model_dir))?;

            let logits = dec_outputs
                .get("outputs")
                .context("Missing decoder output")?;
            let next_state_1 = dec_outputs
                .get("output_states_1")
                .context("Missing state 1")?;
            let next_state_2 = dec_outputs
                .get("output_states_2")
                .context("Missing state 2")?;

            // Squeeze to [vocab + 5 durations]
            let logits_sq = logits.squeeze(0)?.squeeze(0)?.squeeze(0)?;

            // Split: 0..vocab (tokens), vocab..vocab+5 (durations)
            let token_logits = logits_sq.narrow(0, 0, vocab_size)?;
            let duration_logits = logits_sq.narrow(0, vocab_size, 5)?;

            let token_id = token_logits.argmax(0)?.to_scalar::<u32>()? as i64;
            let duration_idx = duration_logits.argmax(0)?.to_scalar::<u32>()? as usize;

            if token_id != blank_id {
                // Emit token - DON'T advance frame yet
                println!("  -> Emitting token: {} at frame {}", token_id, t);
                collected_tokens.push(token_id);
                frame_indices.push(t);
                last_token = token_id;

                // Update states only when emitting a token
                state_1 = next_state_1.clone();
                state_2 = next_state_2.clone();

                emitted_tokens += 1;
            } else {
                // Blank token - advance frame pointer
                // Duration prediction applies when moving to next frame
                if duration_idx > 0 && emitted_tokens > 0 {
                    t += duration_idx;
                } else {
                    t += 1;
                }
                emitted_tokens = 0;
            }

            // Safety: if too many tokens from same frame, force advance
            if emitted_tokens >= max_tokens_per_step {
                t += 1;
                emitted_tokens = 0;
            }
        }

        println!(
            "Decoding complete. Collected {} tokens.",
            collected_tokens.len()
        );
        println!("Tokens: {:?}", collected_tokens);

        // Build timestamped tokens
        // TDT encoder does 8x subsampling, hop_length = 160 samples at 16kHz
        let encoder_stride = 8;
        let hop_length = 160;
        let sample_rate = 16000;

        let mut timed_tokens = Vec::new();
        let mut full_text = String::new();

        for (i, &token_id) in collected_tokens.iter().enumerate() {
            if let Some(token_text) = self.tokenizer.get_token(token_id) {
                let frame = frame_indices[i];
                let start = (frame * encoder_stride * hop_length) as f32 / sample_rate as f32;
                let end = if i + 1 < frame_indices.len() {
                    (frame_indices[i + 1] * encoder_stride * hop_length) as f32 / sample_rate as f32
                } else {
                    start + 0.05 // Default 50ms for last token
                };

                // Handle SentencePiece format
                let display_text = token_text.replace('▁', " ");

                // Skip special tokens
                if !(token_text.starts_with('<') && token_text.ends_with('>')) {
                    full_text.push_str(&display_text);
                    timed_tokens.push(TimedToken {
                        text: display_text,
                        start,
                        end,
                    });
                }
            }
        }

        let timed_tokens = crate::timestamps::process_timestamps(&timed_tokens, mode);

        Ok(TranscriptionResult {
            text: full_text.trim().to_string(),
            tokens: timed_tokens,
        })
    }
}
