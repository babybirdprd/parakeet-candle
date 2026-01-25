use anyhow::Result;
use candle_core::Device;
use parakeet_candle::{ModelConfig, ParakeetModel, TimestampMode};
use std::path::{Path, PathBuf};
use std::time::Instant;
use sysinfo::{ProcessesToUpdate, System};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let use_int8 = args.contains(&"--int8".to_string());
    let _model_slug = "v2"; // Default for local test

    let model_dir = if Path::new("v2").exists() {
        PathBuf::from("v2")
    } else if std::path::Path::new("model").exists() {
        PathBuf::from("model")
    } else {
        anyhow::bail!("No model directory found");
    };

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

    let config = ModelConfig {
        encoder_path: model_dir.join(encoder_filename),
        decoder_path: model_dir.join(decoder_filename),
        vocab_path: model_dir.join("vocab.txt"),
        device: Device::Cpu,
        use_fp8: false,
    };

    println!(
        "Loading model ({}) on CPU...",
        if use_int8 { "Int8" } else { "Float" }
    );
    let model = ParakeetModel::load(config)?;

    let mut sys = System::new_all();
    let pid = sysinfo::get_current_pid().unwrap();

    let durations = [10, 30, 60, 120];

    println!("Duration(s) | Peak RSS (MB) | Transcription Time (s)");
    println!("------------|---------------|-----------------------");

    for &sec in &durations {
        let temp_wav = format!("temp_{}s.wav", sec);
        create_silent_wav(&temp_wav, sec as u32)?;

        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
        let _start_rss = sys.process(pid).unwrap().memory() / 1024 / 1024; // Bytes -> MB

        let start_time = Instant::now();
        let _ = model.transcribe_wav(Path::new(&temp_wav), TimestampMode::Sentences)?;
        let elapsed = start_time.elapsed().as_secs_f32();

        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
        let end_rss = sys.process(pid).unwrap().memory() / 1024 / 1024;

        println!("{:>11} | {:>13} | {:>22.2}", sec, end_rss, elapsed);

        std::fs::remove_file(temp_wav)?;
    }

    Ok(())
}

fn create_silent_wav(path: &str, duration_sec: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for _ in 0..16000 * duration_sec {
        writer.write_sample(0i16)?;
    }
    writer.finalize()?;
    Ok(())
}
