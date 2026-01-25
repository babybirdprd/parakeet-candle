use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use hound::WavReader;
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::PI;

pub struct FeatureExtractor {
    _sample_rate: usize,
    window_size: usize,
    window_stride: usize,
    n_mels: usize,
    preemph: f32,
    window: Vec<f32>,
    mel_filters: Vec<Vec<f32>>,
}

impl FeatureExtractor {
    pub fn new() -> Result<Self> {
        let sample_rate = 16000;
        let window_size = 400; // 25ms
        let window_stride = 160; // 10ms
        let n_mels = 128;
        let preemph = 0.97;
        let n_fft = 512; // Next power of 2 >= 400

        let window = Self::make_hann_window(window_size);
        let mel_filters = Self::make_mel_filters(sample_rate, n_fft, n_mels);

        Ok(Self {
            _sample_rate: sample_rate,
            window_size,
            window_stride,
            n_mels,
            preemph,
            window,
            mel_filters,
        })
    }

    fn make_hann_window(size: usize) -> Vec<f32> {
        // Hann window periodic: 0.5 - 0.5 * cos(2pi * n / N)
        (0..size)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / size as f32).cos())
            .collect()
    }

    fn hz_to_mel(hz: f32) -> f32 {
        1127.0 * (1.0 + hz / 700.0).ln()
    }

    fn mel_to_hz(mel: f32) -> f32 {
        700.0 * ((mel / 1127.0).exp() - 1.0)
    }

    fn make_mel_filters(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
        let n_freqs = n_fft / 2 + 1;
        let max_mel = Self::hz_to_mel(sample_rate as f32 / 2.0);
        let min_mel = 0.0;

        let mel_points: Vec<f32> = (0..=n_mels + 1)
            .map(|i| {
                Self::mel_to_hz(min_mel + (max_mel - min_mel) * i as f32 / (n_mels as f32 + 1.0))
            })
            .collect();

        let mut filters = vec![vec![0.0; n_freqs]; n_mels];

        for i in 0..n_mels {
            let left = mel_points[i];
            let center = mel_points[i + 1];
            let right = mel_points[i + 2];

            // Slaney normalization: 2.0 / (right_hz - left_hz)
            let enorm = 1.0;

            for j in 0..n_freqs {
                let freq = j as f32 * sample_rate as f32 / n_fft as f32;
                if freq > left && freq < right {
                    let weight = if freq <= center {
                        (freq - left) / (center - left)
                    } else {
                        (right - freq) / (right - center)
                    };
                    filters[i][j] = weight * enorm;
                }
            }
        }
        filters
    }

    pub fn extract(&self, samples: &[f32]) -> Result<Tensor> {
        // 1. Pre-emphasis
        let mut pre_emphasized = Vec::with_capacity(samples.len());

        // Add tiny dither to avoid log(0) and match NeMo
        let mut dithered = samples.to_vec();
        for s in dithered.iter_mut() {
            *s += (rand::random::<f32>() - 0.5) * 1e-5;
        }
        let samples = &dithered;

        pre_emphasized.push(samples[0] * (1.0 - self.preemph));
        for i in 1..samples.len() {
            pre_emphasized.push(samples[i] - self.preemph * samples[i - 1]);
        }

        // 2. Framing
        let n_frames = (pre_emphasized.len() - self.window_size) / self.window_stride + 1;
        let n_fft = 512;
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(n_fft);

        let mut features = Vec::with_capacity(n_frames * self.n_mels);

        for i in 0..n_frames {
            let start = i * self.window_stride;
            let mut frame = vec![Complex::new(0.0, 0.0); n_fft];

            // Windowing
            for j in 0..self.window_size {
                frame[j] = Complex::new(pre_emphasized[start + j] * self.window[j], 0.0);
            }

            // FFT
            fft.process(&mut frame);

            // Power Spectrum
            let power_spec: Vec<f32> = frame[0..n_fft / 2 + 1]
                .iter()
                .map(|c| c.norm_sqr())
                .collect();

            // Mel Filterbank
            for m in 0..self.n_mels {
                let mut energy = 0.0;
                for (f, &p) in power_spec.iter().enumerate() {
                    energy += p * self.mel_filters[m][f];
                }
                // Log compression (log(x + 2^-24))
                features.push((energy + 1e-9).ln());
            }
        }

        // 3. To Tensor
        // Shape: [1, n_frames, n_mels] for batch size 1
        Ok(Tensor::from_vec(
            features,
            (1, n_frames, self.n_mels),
            &Device::Cpu,
        )?)
    }
}
pub fn load_and_resample_wav<P: AsRef<std::path::Path>>(path: P) -> Result<Vec<f32>> {
    let mut reader = WavReader::open(path).context("Failed to open wav file")?;
    let spec = reader.spec();
    let source_sr = spec.sample_rate as usize;
    let target_sr = 16000;

    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect();

    if source_sr != target_sr {
        let ratio = source_sr as f32 / target_sr as f32;
        let target_len = (samples.len() as f32 / ratio).ceil() as usize;
        let mut resampled = Vec::with_capacity(target_len);

        if source_sr % target_sr == 0 {
            let step = source_sr / target_sr;
            for i in 0..target_len {
                let start = i * step;
                let end = (start + step).min(samples.len());
                let sum: f32 = samples[start..end].iter().sum();
                let count = (end - start) as f32;
                resampled.push(if count > 0.0 { sum / count } else { 0.0 });
            }
        } else {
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
        Ok(resampled)
    } else {
        Ok(samples)
    }
}
