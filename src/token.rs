use anyhow::{Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub struct Tokenizer {
    id_to_token: HashMap<i64, String>,
    max_id: i64,
}

impl Tokenizer {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path).context("Failed to open vocab file")?;
        let reader = BufReader::new(file);

        let mut id_to_token = HashMap::new();

        let mut max_id = 0;

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }

            // Format: token id
            // But token might contain spaces?
            // Usually just split by last space.
            if let Some(idx) = line.rfind(' ') {
                let token = &line[0..idx];
                let id_str = &line[idx + 1..];
                if let Ok(id) = id_str.parse::<i64>() {
                    id_to_token.insert(id, token.to_string());
                    if id > max_id {
                        max_id = id;
                    }
                }
            }
        }

        Ok(Self {
            id_to_token,
            max_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        (self.max_id + 1) as usize
    }

    pub fn decode(&self, tokens: &[i64]) -> String {
        let mut text = String::new();
        for &t in tokens {
            if let Some(s) = self.id_to_token.get(&t) {
                if s == "<blk>" || s == "<unk>" {
                    continue;
                }
                // Replace ▁ with space
                let s_clean = s.replace("▁", " ");
                text.push_str(&s_clean);
            }
        }
        text.trim().to_string()
    }

    pub fn get_token(&self, id: i64) -> Option<&String> {
        self.id_to_token.get(&id)
    }
}
