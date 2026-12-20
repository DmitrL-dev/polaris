//! BPE Tokenizer — trained on organism's own autobiography + seed corpus.
//!
//! Byte-Pair Encoding from scratch, no external dependencies.
//! Supports bilingual (Russian + English) text.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Byte-Pair Encoding tokenizer
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BPETokenizer {
    /// Vocabulary: token_id → string
    vocab: Vec<String>,
    /// Merge rules in order
    merges: Vec<(String, String)>,
    /// Reverse lookup: string → token_id
    token_to_id: HashMap<String, usize>,
    /// Special tokens
    pub pad_id: usize,
    pub bos_id: usize,
    pub eos_id: usize,
    pub unk_id: usize,
}

impl BPETokenizer {
    /// Create a new tokenizer trained on the given corpus
    pub fn train(corpus: &str, target_vocab_size: usize) -> Self {
        // 1. Initialize vocabulary with all unique bytes/chars
        let mut vocab: Vec<String> = Vec::new();
        let mut token_to_id: HashMap<String, usize> = HashMap::new();

        // Special tokens first
        for special in &["<PAD>", "<BOS>", "<EOS>", "<UNK>"] {
            let id = vocab.len();
            vocab.push(special.to_string());
            token_to_id.insert(special.to_string(), id);
        }
        let pad_id = 0;
        let bos_id = 1;
        let eos_id = 2;
        let unk_id = 3;

        // Add all unique characters from corpus
        let mut chars: Vec<char> = corpus
            .chars()
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();
        chars.sort();

        for ch in &chars {
            let s = ch.to_string();
            if !token_to_id.contains_key(&s) {
                let id = vocab.len();
                vocab.push(s.clone());
                token_to_id.insert(s, id);
            }
        }

        // 2. Tokenize corpus into character sequences (words separated by spaces)
        let words: Vec<Vec<String>> = corpus
            .split_whitespace()
            .map(|w| w.chars().map(|c| c.to_string()).collect())
            .collect();

        let mut word_freqs: HashMap<Vec<String>, usize> = HashMap::new();
        for word in &words {
            *word_freqs.entry(word.clone()).or_insert(0) += 1;
        }

        // 3. BPE merge loop
        let mut merges: Vec<(String, String)> = Vec::new();

        while vocab.len() < target_vocab_size {
            // Count pair frequencies
            let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
            for (word, freq) in &word_freqs {
                for pair in word.windows(2) {
                    *pair_counts
                        .entry((pair[0].clone(), pair[1].clone()))
                        .or_insert(0) += freq;
                }
            }

            if pair_counts.is_empty() {
                break;
            }

            // Find most frequent pair
            let best_pair = pair_counts
                .iter()
                .max_by_key(|&(_, count)| count)
                .map(|(pair, _)| pair.clone());

            let (a, b) = match best_pair {
                Some(p) => p,
                None => break,
            };

            // Merge the pair
            let merged = format!("{}{}", a, b);
            let id = vocab.len();
            vocab.push(merged.clone());
            token_to_id.insert(merged.clone(), id);
            merges.push((a.clone(), b.clone()));

            // Update word_freqs with merged tokens
            let mut new_word_freqs: HashMap<Vec<String>, usize> = HashMap::new();
            for (word, freq) in &word_freqs {
                let new_word = Self::apply_merge(word, &a, &b, &merged);
                *new_word_freqs.entry(new_word).or_insert(0) += freq;
            }
            word_freqs = new_word_freqs;
        }

        Self {
            vocab,
            merges,
            token_to_id,
            pad_id,
            bos_id,
            eos_id,
            unk_id,
        }
    }

    /// Apply a single merge to a word
    fn apply_merge(word: &[String], a: &str, b: &str, merged: &str) -> Vec<String> {
        let mut result = Vec::new();
        let mut i = 0;
        while i < word.len() {
            if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                result.push(merged.to_string());
                i += 2;
            } else {
                result.push(word[i].clone());
                i += 1;
            }
        }
        result
    }

    /// Encode text into token IDs
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut result = Vec::new();

        for word in text.split_whitespace() {
            // Start with character-level tokens
            let mut tokens: Vec<String> = word.chars().map(|c| c.to_string()).collect();

            // Apply merges in order
            for (a, b) in &self.merges {
                let merged = format!("{}{}", a, b);
                tokens = Self::apply_merge(&tokens, a, b, &merged);
            }

            // Convert to IDs
            for token in &tokens {
                match self.token_to_id.get(token) {
                    Some(&id) => result.push(id),
                    None => result.push(self.unk_id),
                }
            }
        }

        result
    }

    /// Decode token IDs back to text
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut result = String::new();
        for &id in ids {
            if id == self.pad_id || id == self.bos_id || id == self.eos_id {
                continue;
            }
            if id < self.vocab.len() {
                result.push_str(&self.vocab[id]);
            }
        }
        result
    }

    /// Vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Save tokenizer to JSON
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    /// Load tokenizer from JSON
    pub fn load(path: &str) -> std::io::Result<Self> {
        let json = std::fs::read_to_string(path)?;
        serde_json::from_str(&json).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }

    /// Get the seed corpus for initial training
    pub fn seed_corpus() -> String {
        // Bilingual seed corpus for bootstrapping
        let en = "The star observes the universe and learns from patterns. \
                   Light travels through space and time. \
                   Knowledge grows through curiosity and exploration. \
                   I think therefore I am. The mind is a pattern machine. \
                   Neural pathways crystallize through repetition. \
                   Every eureka moment builds new connections. \
                   Energy flows through the organism like a river.";

        let ru = "Звезда наблюдает вселенную и учится из паттернов. \
                   Свет путешествует через пространство и время. \
                   Знание растёт через любопытство и исследование. \
                   Я мыслю значит существую. Разум это машина паттернов. \
                   Нейронные пути кристаллизуются через повторение. \
                   Каждый момент озарения строит новые связи. \
                   Энергия течёт через организм как река.";

        format!("{} {}", en, ru)
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_train_basic() {
        let corpus = "the cat sat on the mat the cat";
        let tok = BPETokenizer::train(corpus, 50);
        assert!(tok.vocab_size() > 4); // More than just special tokens
        assert!(tok.vocab_size() <= 50);
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let corpus = "hello world hello hello world";
        let tok = BPETokenizer::train(corpus, 30);
        let ids = tok.encode("hello world");
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, "helloworld"); // No spaces (word-level split)
    }

    #[test]
    fn test_bilingual() {
        let corpus = BPETokenizer::seed_corpus();
        let tok = BPETokenizer::train(&corpus, 256);

        let en_ids = tok.encode("star learns");
        assert!(!en_ids.is_empty());
        assert!(!en_ids.iter().all(|&id| id == tok.unk_id));

        let ru_ids = tok.encode("Звезда учится");
        assert!(!ru_ids.is_empty());
        assert!(!ru_ids.iter().all(|&id| id == tok.unk_id));
    }

    #[test]
    fn test_unknown_tokens() {
        let corpus = "abc";
        let tok = BPETokenizer::train(corpus, 10);
        let ids = tok.encode("xyz");
        // x, y, z not in vocab → should map to unk_id
        assert!(ids.iter().all(|&id| id == tok.unk_id));
    }

    #[test]
    fn test_special_tokens() {
        let tok = BPETokenizer::train("test", 10);
        assert_eq!(tok.pad_id, 0);
        assert_eq!(tok.bos_id, 1);
        assert_eq!(tok.eos_id, 2);
        assert_eq!(tok.unk_id, 3);
    }
}

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_fingerprint;
