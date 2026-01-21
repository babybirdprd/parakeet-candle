# Parakeet-Candle

A Rust implementation of NVIDIA's Parakeet TDT 0.6B speech-to-text model using [candle](https://github.com/huggingface/candle) as the ONNX backend.

## Features

- **Multilingual Transcription**: Supports 25+ European languages via the Parakeet TDT v3 model.
- **High-Quality Transcription**: Implements the Token-and-Duration Transducer (TDT) greedy decoding algorithm, allowing multiple tokens per frame.
- **Advanced Timestamp Modes**:
  - **Tokens**: Raw token-level timestamps (most detailed).
  - **Words**: Groups subword tokens into logical words.
  - **Sentences**: Groups words into sentences based on punctuation (., !, ?).
- **Fast Execution**: Pure Rust implementation leveraging `candle` for efficient inference.
- **Zero Configuration**: Automatically handles model downloads from HuggingFace Hub.

## Quick Start

```bash
# Build
cargo build --release

# Transcribe with default v3 multilingual model (Sentences mode)
cargo run --release --bin transcribe -- path/to/audio.wav

# Switch between v2 (English) and v3 (Multilingual)
cargo run --release --bin transcribe -- path/to/audio.wav --model v2
cargo run --release --bin transcribe -- path/to/audio.wav --model v3

# Transcribe with specific timestamp mode
cargo run --release --bin transcribe -- path/to/audio.wav --mode words
```

## Project Structure

```text
src/
├── lib.rs           # Library entry point
├── model.rs         # TDT model & decoding logic
├── timestamps.rs    # Timestamp grouping (Tokens, Words, Sentences)
├── audio.rs         # Feature extraction (Spectrograms)
├── onnx.rs          # Custom ONNX operator implementations
├── token.rs         # Tokenizer & Vocab
└── bin/
    └── transcribe.rs      # Main CLI tool
```

## How it Works

### TDT Decoding
The Parakeet TDT model predicts both a token and a duration (number of frames to skip). This implementation correctly handles the "stay" behavior, where multiple tokens can be emitted from the same encoder frame before advancing.

### Timing Calculation
Timestamps are derived from:
- **Encoder Stride**: 8x subsampling.
- **Hop Length**: 160 samples (10ms at 16kHz).
- **Sample Rate**: 16,000 Hz.

## Hardware Support
Currently optimized for CPU. Metal/CUDA support can be enabled via `candle` features in `Cargo.toml`.

## License
MIT
