use anyhow::Result;
use crate::model::{ParakeetModel, TimedToken, TranscriptionResult};
use crate::timestamps::TimestampMode;

pub struct ChunkConfig {
    pub chunk_size_sec: f32,
    pub overlap_sec: f32,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            chunk_size_sec: 20.0,
            overlap_sec: 5.0,
        }
    }
}

pub fn transcribe_chunked(
    model: &ParakeetModel,
    samples: &[f32],
    mode: TimestampMode,
    config: ChunkConfig,
) -> Result<TranscriptionResult> {
    let sample_rate = 16000;
    let chunk_samples = (config.chunk_size_sec * sample_rate as f32) as usize;
    let overlap_samples = (config.overlap_sec * sample_rate as f32) as usize;
    let step_samples = chunk_samples - overlap_samples;

    let mut all_tokens: Vec<TimedToken> = Vec::new();
    let mut full_text = String::new();

    let mut offset = 0;
    while offset < samples.len() {
        let end = (offset + chunk_samples).min(samples.len());
        let chunk = &samples[offset..end];

        let result = model.transcribe(chunk, mode)?;

        // Adjust timestamps for tokens by adding the offset
        let time_offset = offset as f32 / sample_rate as f32;
        
        for mut token in result.tokens {
            token.start += time_offset;
            token.end += time_offset;

            // Simple merging strategy: only add tokens if they are in the "active" part of the chunk
            // For the first chunk, we take everything from 0 to chunk_size - overlap/2
            // For middle chunks, we take from overlap/2 to chunk_size - overlap/2
            // For the last chunk, we take from overlap/2 to end
            
            let relative_start = token.start - time_offset;
            let is_first = offset == 0;
            let is_last = offset + chunk_samples >= samples.len();

            let keep = if is_first {
                relative_start < (config.chunk_size_sec - config.overlap_sec / 2.0)
            } else if is_last {
                relative_start >= config.overlap_sec / 2.0
            } else {
                relative_start >= config.overlap_sec / 2.0 && 
                relative_start < (config.chunk_size_sec - config.overlap_sec / 2.0)
            };

            if keep {
                all_tokens.push(token.clone());
                full_text.push_str(&token.text);
            }
        }

        if end == samples.len() {
            break;
        }
        offset += step_samples;
    }

    Ok(TranscriptionResult {
        text: full_text.trim().to_string(),
        tokens: all_tokens,
    })
}
