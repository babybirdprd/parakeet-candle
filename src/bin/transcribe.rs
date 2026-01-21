use anyhow::{Context, Result};
use parakeet_candle::{ParakeetModel, TimestampMode};
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <audio_file.wav> [--mode tokens|words|sentences] [--model slug_or_version]",
            args[0]
        );
        std::process::exit(1);
    }
    let audio_path = PathBuf::from(&args[1]);

    let mut mode = TimestampMode::Sentences;
    let mut model_slug = "istupakov/parakeet-tdt-0.6b-v3-onnx".to_string();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                if i + 1 < args.len() {
                    mode = match args[i + 1].to_lowercase().as_str() {
                        "tokens" => TimestampMode::Tokens,
                        "words" => TimestampMode::Words,
                        "sentences" => TimestampMode::Sentences,
                        _ => {
                            eprintln!("Unknown mode: {}. Using sentences.", args[i + 1]);
                            TimestampMode::Sentences
                        }
                    };
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--model" => {
                if i + 1 < args.len() {
                    let val = &args[i + 1];
                    model_slug = match val.as_str() {
                        "v2" => "istupakov/parakeet-tdt-0.6b-v2-onnx".to_string(),
                        "v3" => "istupakov/parakeet-tdt-0.6b-v3-onnx".to_string(),
                        _ => val.to_string(),
                    };
                    i += 2;
                } else {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }

    let model_dir = if std::path::Path::new("model")
        .join("encoder-model.onnx")
        .exists()
    {
        println!("Using local 'model' directory.");
        PathBuf::from("model")
    } else {
        println!("Locating model files via HF Hub ({model_slug})...");
        let api = hf_hub::api::sync::ApiBuilder::new()
            .with_progress(true)
            .build()?;
        let repo = api.model(model_slug);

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
