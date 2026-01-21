use anyhow::{Context, Result};
use parakeet_candle::{ParakeetModel, TimestampMode};
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <audio_file.wav> [--mode tokens|words|sentences]",
            args[0]
        );
        std::process::exit(1);
    }
    let audio_path = PathBuf::from(&args[1]);

    let mut mode = TimestampMode::Sentences;
    if args.len() > 3 && args[2] == "--mode" {
        mode = match args[3].to_lowercase().as_str() {
            "tokens" => TimestampMode::Tokens,
            "words" => TimestampMode::Words,
            "sentences" => TimestampMode::Sentences,
            _ => {
                eprintln!("Unknown mode: {}. Using sentences.", args[3]);
                TimestampMode::Sentences
            }
        };
    }

    let model_dir = if std::path::Path::new("model")
        .join("encoder-model.onnx")
        .exists()
    {
        println!("Using local 'model' directory.");
        PathBuf::from("model")
    } else {
        println!("Locating model files via HF Hub...");
        let api = hf_hub::api::sync::Api::new()?;
        let repo = api.model("istupakov/parakeet-tdt-0.6b-v2-onnx".to_string());

        // Ensure all files are present
        let encoder_path = repo.get("encoder-model.onnx")?;
        let _encoder_data_path = repo.get("encoder-model.onnx.data")?;
        let _decoder_path = repo.get("decoder_joint-model.onnx")?;
        let _vocab_path = repo.get("vocab.txt")?;

        encoder_path
            .parent()
            .context("Failed to get model directory")?
            .to_path_buf()
    };

    println!("Loading model from {:?}...", model_dir);
    let model = ParakeetModel::load(&model_dir)?;

    println!("Transcribing {:?} (mode: {:?})...", audio_path, mode);
    let start = std::time::Instant::now();
    let result = model.transcribe(&audio_path, mode)?;
    let duration = start.elapsed();

    println!("\nTranscription ({:.2?}):", duration);
    println!("{}\n", result.text);

    println!("Timestamps ({:?}):", mode);
    for token in &result.tokens {
        println!(
            "  [{:.3}s - {:.3}s] {}",
            token.start,
            token.end,
            token.text.trim()
        );
    }

    Ok(())
}
