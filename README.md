# Parakeet-Candle

A Rust implementation of NVIDIA's Parakeet TDT 0.6B speech-to-text model using [candle](https://github.com/huggingface/candle) as the ONNX backend.

## Features

- **High-Quality Transcription**: Correctly implements TDT greedy decoding with multiple tokens per frame.
- **Word-Level Timestamps**: Provides start and end times for every token/word in the transcription.
- **Fast Inference**: Uses `candle` for efficient CPU (and potentially GPU) execution.
- **Easy Setup**: Automatically downloads models from HuggingFace Hub or uses local files.

## Quick Start

```bash
# Build
cargo build --release

# Transcribe an audio file
cargo run --release --bin transcribe -- path/to/audio.wav

# Or directly:
./target/release/transcribe.exe path/to/audio.wav
```

The first run will download model files from HuggingFace Hub (~2.4GB for encoder).

## Project Structure

```text
src/
├── main.rs          # Initial entry point
├── lib.rs           # Library exports (ParakeetModel, TranscriptionResult)
├── model.rs         # ParakeetModel - encoder + decoder pipeline with TDT logic
├── onnx.rs          # Custom ONNX evaluator (simple_eval) with op implementations
├── audio.rs         # Feature extraction (mel spectrograms)
├── token.rs         # Vocabulary/tokenization
└── bin/
    └── transcribe.rs      # Primary CLI transcription tool
```

## Model Files

Uses `istupakov/parakeet-tdt-0.6b-v2-onnx` from HuggingFace:
- `encoder-model.onnx` + `.data` (~2.4GB) - Audio encoder
- `decoder_joint-model.onnx` - Token decoder
- `vocab.txt` - Token vocabulary

Files are cached by `hf-hub` or can be placed in a local `model/` directory.

## Dependencies

- `candle-core`, `candle-onnx`, `candle-nn` - Tensor ops and ONNX loading
- `hf-hub` - Model downloads
- `hound` - WAV file reading
- `rustfft` - FFT for mel spectrogram extraction

## Key Technical Details

### TDT Greedy Decoding
Unlike standard CTC, the Token-and-Duration Transducer (TDT) allows emitting multiple tokens from a single encoder frame. This implementation stays on the same frame until a blank token is detected, at which point it advances using the predicted duration.

### Word-Level Timestamps
Timestamps are calculated using the 8x encoder subsampling and the 160-sample hop length (10ms at 16kHz). The start time of a token is derived from the encoder frame index where it was emitted.

## License

This project is licensed under the MIT License.
