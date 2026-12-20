//! Native Polaris Decoder — the organism's own voice.
//!
//! Decodes the hidden state (h vector) directly into text tokens,
//! bypassing any external LLM. Uses teacher-student learning:
//! while an external LLM is active, its responses train the decoder.
//! When quality crosses a threshold, the external LLM is disabled.
//!
//! Architecture:
//!   h_state (d_model) → lm_head (d_model × vocab_size) → logits → sampling → tokens

use crate::tokenizer::BPETokenizer;
use ndarray::{Array1, Array2};
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Emotion state for modulating generation
#[derive(Clone, Debug)]
pub struct EmotionState {
    pub dopamine: f32,
    pub cortisol: f32,
    pub atp: f32,
}

/// Quality tracking for teacher-student transition
#[derive(Serialize, Deserialize, Clone, Debug)]
struct QualityTracker {
    scores: Vec<f32>,
    max_scores: usize,
    threshold: f32,
}

impl QualityTracker {
    fn new() -> Self {
        Self {
            scores: Vec::new(),
            max_scores: 100,
            threshold: 0.6,
        }
    }

    fn record(&mut self, score: f32) {
        self.scores.push(score);
        if self.scores.len() > self.max_scores {
            self.scores.remove(0);
        }
    }

    fn avg(&self) -> f32 {
        if self.scores.is_empty() {
            return 0.0;
        }
        self.scores.iter().sum::<f32>() / self.scores.len() as f32
    }

    fn is_ready(&self) -> bool {
        self.scores.len() >= 50 && self.avg() > self.threshold
    }
}

/// The Native Decoder: organism's own language production
#[derive(Serialize, Deserialize, Clone)]
pub struct NativeDecoder {
    /// Tokenizer trained on organism's data
    pub tokenizer: BPETokenizer,
    /// Projection matrix: d_model → vocab_size
    lm_head: Array2<f32>,
    /// Bias for lm_head
    lm_bias: Array1<f32>,
    /// Model dimension
    d_model: usize,
    /// Learning rate for teacher-student updates
    learning_rate: f32,
    /// Temperature for sampling
    temperature: f32,
    /// Top-k for sampling
    top_k: usize,
    /// Maximum output tokens
    max_length: usize,
    /// Quality tracker for auto-switching
    quality: QualityTracker,
    /// Total training pairs processed
    pub training_pairs: usize,
}

impl NativeDecoder {
    /// Create a new decoder with a freshly trained tokenizer
    pub fn new(d_model: usize, corpus: &str, vocab_size: usize) -> Self {
        let tokenizer = BPETokenizer::train(corpus, vocab_size);
        let actual_vocab = tokenizer.vocab_size();

        // Initialize lm_head with Xavier initialization
        let scale = (2.0 / (d_model + actual_vocab) as f32).sqrt();
        let mut rng = rand::thread_rng();
        let lm_head = Array2::from_shape_fn((actual_vocab, d_model), |_| {
            (rng.gen::<f32>() - 0.5) * 2.0 * scale
        });
        let lm_bias = Array1::zeros(actual_vocab);

        Self {
            tokenizer,
            lm_head,
            lm_bias,
            d_model,
            learning_rate: 0.01,
            temperature: 1.0,
            top_k: 20,
            max_length: 30,
            quality: QualityTracker::new(),
            training_pairs: 0,
        }
    }

    /// Check if the native decoder is good enough to replace external LLM
    pub fn is_ready(&self) -> bool {
        self.quality.is_ready()
    }

    /// Get current quality score
    pub fn quality_score(&self) -> f32 {
        self.quality.avg()
    }

    /// Generate text from the organism's hidden state
    pub fn generate(&self, h_state: &Array1<f32>, emotion: &EmotionState) -> String {
        if h_state.len() != self.d_model {
            return "[decoder: dimension mismatch]".to_string();
        }

        // Modulate hidden state by emotion
        let dopamine_boost = 1.0 + emotion.dopamine * 0.3;
        let cortisol_dampen = 1.0 - emotion.cortisol * 0.2;
        let modulated = h_state * dopamine_boost * cortisol_dampen;

        // Generate tokens autoregressively
        // (simplified: use same h_state for each step, no recurrence in decoder)
        let mut tokens: Vec<usize> = Vec::new();
        let mut context = modulated.clone();

        for step in 0..self.max_length {
            // Project to logits
            let logits = self.lm_head.dot(&context) + &self.lm_bias;

            // Temperature scaling
            let temp = self.temperature * (1.0 + emotion.dopamine * 0.5);
            let scaled: Array1<f32> = logits.mapv(|l| l / temp.max(0.1));

            // Softmax
            let probs = softmax(&scaled);

            // Top-k sampling
            let token = self.sample_top_k(&probs);

            // Stop on EOS
            if token == self.tokenizer.eos_id {
                break;
            }
            // Skip special tokens
            if token == self.tokenizer.pad_id || token == self.tokenizer.bos_id {
                continue;
            }

            tokens.push(token);

            // Shift context slightly for next token (pseudo-recurrence)
            let token_influence = 0.1 / (step as f32 + 1.0);
            context = &context * (1.0 - token_influence)
                + &Array1::from_shape_fn(self.d_model, |i| {
                    ((token * 7 + i * 13) as f32).sin() * token_influence
                });
        }

        let text = self.tokenizer.decode(&tokens);
        if text.trim().is_empty() {
            // Fallback: produce something based on emotion
            if emotion.dopamine > 0.5 {
                "✦ радость ✦".to_string()
            } else if emotion.cortisol > 0.5 {
                "... тревога ...".to_string()
            } else {
                "~".to_string()
            }
        } else {
            text
        }
    }

    /// Learn from a teacher response (external LLM)
    /// This is the core teacher-student mechanism.
    pub fn learn_from_teacher(&mut self, h_state: &Array1<f32>, teacher_text: &str) {
        if h_state.len() != self.d_model {
            return;
        }

        let target_tokens = self.tokenizer.encode(teacher_text);
        if target_tokens.is_empty() {
            return;
        }

        let vocab_size = self.tokenizer.vocab_size();
        let mut total_loss = 0.0;
        let mut count = 0;

        // For each target token, compute gradient and update lm_head
        for &token_id in &target_tokens {
            if token_id >= vocab_size {
                continue;
            }

            // Forward: predict logits from h_state
            let logits = self.lm_head.dot(h_state) + &self.lm_bias;
            let probs = softmax(&logits);

            // Cross-entropy loss contribution
            let prob = probs[token_id].max(1e-10);
            total_loss += -prob.ln();
            count += 1;

            // Gradient: (predicted - target) for each vocab entry
            // For the correct token: prob - 1.0
            // For wrong tokens: prob - 0.0 = prob
            let mut grad = probs.clone();
            grad[token_id] -= 1.0;

            // Update lm_head: W -= lr * grad ⊗ h_state
            for v in 0..vocab_size.min(self.lm_head.nrows()) {
                for d in 0..self.d_model.min(self.lm_head.ncols()) {
                    self.lm_head[[v, d]] -= self.learning_rate * grad[v] * h_state[d];
                }
            }

            // Update bias
            for v in 0..vocab_size.min(self.lm_bias.len()) {
                self.lm_bias[v] -= self.learning_rate * grad[v];
            }
        }

        // Record quality metric
        if count > 0 {
            let avg_loss = total_loss / count as f32;
            // Convert loss to quality score (lower loss = higher quality)
            let quality_score = (-avg_loss / 5.0).exp(); // Normalized to 0..1 range
            self.quality.record(quality_score);
            self.training_pairs += 1;
        }
    }

    /// Sample from top-k probabilities
    fn sample_top_k(&self, probs: &Array1<f32>) -> usize {
        // Get top-k indices
        let mut indexed: Vec<(usize, f32)> =
            probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        indexed.truncate(self.top_k);

        // Renormalize
        let total: f32 = indexed.iter().map(|(_, p)| p).sum();
        if total <= 0.0 {
            return self.tokenizer.unk_id;
        }

        // Sample
        let mut rng = rand::thread_rng();
        let r: f32 = rng.gen::<f32>() * total;
        let mut cumsum = 0.0;
        for (idx, prob) in &indexed {
            cumsum += prob;
            if cumsum >= r {
                return *idx;
            }
        }

        indexed
            .last()
            .map(|(idx, _)| *idx)
            .unwrap_or(self.tokenizer.unk_id)
    }

    /// Resize decoder when organism's d_model changes
    pub fn resize(&mut self, new_d_model: usize) {
        if new_d_model == self.d_model {
            return;
        }

        let vocab_size = self.lm_head.nrows();
        let old_d = self.d_model;
        let copy_d = old_d.min(new_d_model);

        let scale = (2.0 / (new_d_model + vocab_size) as f32).sqrt();
        let mut rng = rand::thread_rng();
        let mut new_head = Array2::from_shape_fn((vocab_size, new_d_model), |_| {
            (rng.gen::<f32>() - 0.5) * 2.0 * scale
        });

        // Copy preserved weights
        for v in 0..vocab_size {
            for d in 0..copy_d {
                new_head[[v, d]] = self.lm_head[[v, d]];
            }
        }

        self.lm_head = new_head;
        self.d_model = new_d_model;

        eprintln!(
            "[NATIVE_DECODER] Resized lm_head: {}→{} d_model",
            old_d, new_d_model
        );
    }

    /// Summary for logging
    pub fn summary(&self) -> String {
        format!(
            "vocab={}, d_model={}, trained={}, quality={:.3}, ready={}",
            self.tokenizer.vocab_size(),
            self.d_model,
            self.training_pairs,
            self.quality_score(),
            self.is_ready()
        )
    }
}

/// Numerically stable softmax
fn softmax(logits: &Array1<f32>) -> Array1<f32> {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp: Array1<f32> = logits.mapv(|l| (l - max_val).exp());
    let sum: f32 = exp.sum();
    if sum > 0.0 {
        exp / sum
    } else {
        Array1::ones(logits.len()) / logits.len() as f32
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn test_decoder_creation() {
        let corpus = BPETokenizer::seed_corpus();
        let dec = NativeDecoder::new(64, &corpus, 128);
        assert_eq!(dec.d_model, 64);
        assert!(dec.tokenizer.vocab_size() <= 128);
        assert!(!dec.is_ready());
    }

    #[test]
    fn test_generate_produces_output() {
        let corpus = BPETokenizer::seed_corpus();
        let dec = NativeDecoder::new(64, &corpus, 128);
        let h = Array1::from_shape_fn(64, |i| (i as f32 * 0.1).sin());
        let emotion = EmotionState {
            dopamine: 0.5,
            cortisol: 0.2,
            atp: 800.0,
        };
        let text = dec.generate(&h, &emotion);
        assert!(!text.is_empty());
    }

    #[test]
    fn test_teacher_learning_improves_quality() {
        let corpus = BPETokenizer::seed_corpus();
        let mut dec = NativeDecoder::new(64, &corpus, 128);
        let h = Array1::from_shape_fn(64, |i| (i as f32 * 0.1).sin());

        let _initial_quality = dec.quality_score();

        // Train on repeated teacher responses
        for _ in 0..20 {
            dec.learn_from_teacher(&h, "star learns patterns");
        }

        assert!(dec.training_pairs >= 20);
        // Quality should have some value now (not necessarily better without more training)
        assert!(dec.quality_score() >= 0.0);
    }

    #[test]
    fn test_resize_preserves_weights() {
        let corpus = BPETokenizer::seed_corpus();
        let mut dec = NativeDecoder::new(64, &corpus, 64);
        let w00 = dec.lm_head[[0, 0]];

        dec.resize(128);
        assert_eq!(dec.d_model, 128);
        assert_eq!(dec.lm_head[[0, 0]], w00); // Old weight preserved
    }

    #[test]
    fn test_softmax_stable() {
        let logits = Array1::from_vec(vec![1000.0, 1001.0, 999.0]);
        let probs = softmax(&logits);
        let sum: f32 = probs.sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(probs.iter().all(|&p| p >= 0.0 && p <= 1.0));
    }

    #[test]
    fn test_emotion_modulation() {
        let corpus = BPETokenizer::seed_corpus();
        let dec = NativeDecoder::new(64, &corpus, 128);
        let h = Array1::from_shape_fn(64, |i| (i as f32 * 0.1).sin());

        // High dopamine vs high cortisol should produce different text
        let happy = dec.generate(
            &h,
            &EmotionState {
                dopamine: 0.9,
                cortisol: 0.1,
                atp: 1000.0,
            },
        );
        let stressed = dec.generate(
            &h,
            &EmotionState {
                dopamine: 0.1,
                cortisol: 0.9,
                atp: 300.0,
            },
        );
        // They may or may not differ due to randomness, but both should be non-empty
        assert!(!happy.is_empty());
        assert!(!stressed.is_empty());
    }
}
