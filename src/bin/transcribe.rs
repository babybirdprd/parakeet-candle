use anyhow::{Context, Result};
use candle_core::Device;
use parakeet_candle::{ModelConfig, ParakeetModel, TimestampMode};
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <audio_file.wav> [--mode tokens|words|sentences] [--model slug_or_version] [--cuda] [--int8]",
            args[0]
        );
        std::process::exit(1);
    }
    let audio_path = PathBuf::from(&args[1]);

    let mut mode = TimestampMode::Sentences;
    let mut model_slug = "istupakov/parakeet-tdt-0.6b-v3-onnx".to_string();
    let mut use_cuda = false;
    let mut use_int8 = false;
    let mut use_chunked = false;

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
            "--cuda" => {
                use_cuda = true;
                i += 1;
            }
            "--int8" => {
                use_int8 = true;
                i += 1;
            }
            "--chunked" => {
                use_chunked = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    // Check for local folders first (v2, v3, model)
    let model_dir = if model_slug.contains("v2") && std::path::Path::new("v2").exists() {
        println!("Using local 'v2' directory.");
        PathBuf::from("v2")
    } else if model_slug.contains("v3") && std::path::Path::new("v3").exists() {
        println!("Using local 'v3' directory.");
        PathBuf::from("v3")
    } else if std::path::Path::new("model")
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

        // Download standard files (we will select specific ones later if needed)
        // If int8 is requested, we might need to fetch them if not local?
        // But parakeet-tdt-0.6b-v3-onnx repo has them.
        let enc_name = if use_int8 {
            "encoder-model.int8.onnx"
        } else {
            "encoder-model.onnx"
        };
        let _dec_name = if use_int8 {
            "decoder_joint-model.int8.onnx"
        } else {
            "decoder_joint-model.onnx"
        };

        let encoder_path = repo.get(enc_name)?;
        // repo.get(dec_name)?; // Fetch decoder
        // repo.get("vocab.txt")?;

        encoder_path
            .parent()
            .context("Failed to get model directory")?
            .to_path_buf()
    };

    println!("Model Directory: {:?}", model_dir);

    // Resolve filenames
    let encoder_filename = if use_int8 {
        "encoder-model.int8.onnx"
    } else {
        "encoder-model.onnx"
    };
    let decoder_filename = if use_int8 {
        "decoder_joint-model.int8.onnx"
    } else {
        "decoder_joint-model.onnx"
    };

    let encoder_path = model_dir.join(encoder_filename);
    let decoder_path = model_dir.join(decoder_filename);
    let vocab_path = model_dir.join("vocab.txt");

    if !encoder_path.exists() {
        anyhow::bail!("Encoder model not found at {:?}", encoder_path);
    }
    if !decoder_path.exists() {
        anyhow::bail!("Decoder model not found at {:?}", decoder_path);
    }

    let device = if use_cuda {
        Device::new_cuda(0)?
    } else {
        Device::Cpu
    };

    println!("Loading config...");
    let config = ModelConfig {
        encoder_path,
        decoder_path,
        vocab_path,
        device: device.clone(),
        use_fp8: false, // Not exposed yet in CLI
    };

    println!("Loading model on {:?}...", device);
    let model = ParakeetModel::load(config)?;

    println!("Transcribing {:?} (mode: {:?})...", audio_path, mode);
    let start = std::time::Instant::now();
    let result = if use_chunked {
        model.transcribe_chunked(
            &parakeet_candle::load_and_resample_wav(&audio_path)?,
            mode,
            parakeet_candle::ChunkConfig::default(),
        )?
    } else {
        model.transcribe_wav(&audio_path, mode)?
    };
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
