//! SensoryCortex — the bridge between text and PolarRecurrentCell.
//!
//! Converts text into token embeddings that the organism can process,
//! and provides next-token prediction for evaluating learning quality.
//!
//! This module is the organism's "eyes" — it transforms raw text into
//! the numerical sequences that the cognitive core can learn from.

use crate::tokenizer::BPETokenizer;
use ndarray::{Array1, Array2};
use rand::Rng;
use rand_distr::Normal;
use serde::{Deserialize, Serialize};

/// The sensory cortex: text → embeddings → prediction
#[derive(Serialize, Deserialize, Clone)]
pub struct SensoryCortex {
    /// BPE tokenizer (trained on seed corpus + autobiography)
    pub tokenizer: BPETokenizer,
    /// Embedding matrix: (vocab_size, d_model) — maps token_id → dense vector
    pub embedding: Array2<f32>,
    /// Prediction head: (d_model, vocab_size) — maps hidden state → token logits
    pub prediction_head: Array2<f32>,
    /// Buffer of token IDs from current text
    text_buffer: Vec<usize>,
    /// Current read position in the buffer
    position: usize,
    /// d_model dimension
    pub d_model: usize,
    /// Metrics
    pub total_tokens_processed: usize,
    pub correct_predictions: usize,
    /// Rolling window for recent accuracy (last 1000 predictions)
    recent_correct: usize,
    recent_total: usize,
    /// Accumulated texts for retraining tokenizer
    corpus_accumulator: String,

    // ─── Predictive Coding Filter ─────────────────────────────────────
    /// Rolling prediction accuracy (EMA)
    prediction_confidence: f32,
    /// Consecutive correctly-predicted tokens (to enforce max skip streak)
    skip_streak: usize,
    /// Max consecutive skips before forcing full propagation
    max_skip_streak: usize,
    /// Last predicted token ID (for comparison)
    last_predicted_id: Option<usize>,
    /// Stats: total tokens skipped by predictive coding
    pub tokens_skipped: usize,
    /// Stats: total tokens propagated
    pub tokens_propagated: usize,
}

impl SensoryCortex {
    /// Create a new SensoryCortex with a tokenizer trained on the seed corpus.
    pub fn new(d_model: usize, vocab_size: usize) -> Self {
        let corpus = BPETokenizer::seed_corpus();
        let tokenizer = BPETokenizer::train(&corpus, vocab_size);
        let actual_vocab = tokenizer.vocab_size();

        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 0.02).unwrap();

        // Initialize embedding matrix: (vocab_size, d_model)
        let embedding = Array2::from_shape_fn((actual_vocab, d_model), |_| rng.sample(normal));

        // Initialize prediction head: (d_model, vocab_size)
        let prediction_head =
            Array2::from_shape_fn((d_model, actual_vocab), |_| rng.sample(normal));

        Self {
            tokenizer,
            embedding,
            prediction_head,
            text_buffer: Vec::new(),
            position: 0,
            d_model,
            total_tokens_processed: 0,
            correct_predictions: 0,
            recent_correct: 0,
            recent_total: 0,
            corpus_accumulator: corpus,
            prediction_confidence: 0.0,
            skip_streak: 0,
            max_skip_streak: 5,
            last_predicted_id: None,
            tokens_skipped: 0,
            tokens_propagated: 0,
        }
    }

    /// Feed text into the sensory cortex for processing.
    /// The text is tokenized and appended to the internal buffer.
    pub fn feed_text(&mut self, text: &str) {
        let tokens = self.tokenizer.encode(text);
        self.text_buffer.extend(tokens);
        // Accumulate for potential tokenizer retraining
        self.corpus_accumulator.push(' ');
        self.corpus_accumulator.push_str(text);
    }

    /// Get the embedding vector for a token ID.
    pub fn get_embedding(&self, token_id: usize) -> Array1<f32> {
        if token_id < self.embedding.nrows() {
            self.embedding.row(token_id).to_owned()
        } else {
            // Unknown token → zero vector (will be learned)
            Array1::zeros(self.d_model)
        }
    }

    /// Sense the next token: returns (current_embedding, next_token_id).
    /// If buffer is exhausted, wraps around (re-reads the text cyclically).
    pub fn sense_next(&mut self) -> (Array1<f32>, Option<usize>) {
        if self.text_buffer.is_empty() {
            // No text loaded — return zero vector
            return (Array1::zeros(self.d_model), None);
        }

        // Wrap around if we've read the whole buffer
        if self.position >= self.text_buffer.len() {
            self.position = 0;
        }

        let current_token = self.text_buffer[self.position];
        let current_embedding = self.get_embedding(current_token);

        // Next token for prediction target
        let next_token = if self.position + 1 < self.text_buffer.len() {
            Some(self.text_buffer[self.position + 1])
        } else {
            // Wrap to beginning
            Some(self.text_buffer[0])
        };

        self.position += 1;
        self.total_tokens_processed += 1;

        // Predictive coding: check if this token was predicted correctly
        let is_novel = if let Some(predicted) = self.last_predicted_id {
            if predicted == current_token
                && self.prediction_confidence > 0.7
                && self.skip_streak < self.max_skip_streak
            {
                // Token was predicted correctly → scale down ("explaining away")
                self.skip_streak += 1;
                self.tokens_skipped += 1;
                false // Not novel
            } else {
                self.skip_streak = 0;
                self.tokens_propagated += 1;
                true // Novel — needs full processing
            }
        } else {
            self.tokens_propagated += 1;
            true
        };

        // Scale embedding based on novelty
        let final_embedding = if is_novel {
            current_embedding
        } else {
            current_embedding * 0.1 // Attenuated — "already known"
        };

        (final_embedding, next_token)
    }

    /// Update prediction confidence after a predict_and_evaluate call
    fn update_prediction_confidence(&mut self, predicted_id: usize, actual_id: usize) {
        let correct = if predicted_id == actual_id { 1.0 } else { 0.0 };
        // Exponential moving average with α=0.01
        self.prediction_confidence = self.prediction_confidence * 0.99 + correct * 0.01;
        self.last_predicted_id = Some(predicted_id);
    }

    /// What percentage of tokens are being skipped by predictive coding
    pub fn skip_ratio(&self) -> f32 {
        let total = self.tokens_skipped + self.tokens_propagated;
        if total == 0 {
            return 0.0;
        }
        self.tokens_skipped as f32 / total as f32
    }

    /// Current prediction confidence level
    pub fn prediction_confidence(&self) -> f32 {
        self.prediction_confidence
    }

    /// Predict the next token from the organism's hidden state.
    /// Returns (predicted_token_id, cosine_similarity_with_target).
    pub fn predict_and_evaluate(
        &mut self,
        h_state: &Array1<f32>,
        target_token_id: usize,
    ) -> (usize, f32) {
        let vocab_size = self.prediction_head.ncols();

        // Compute logits: h_state · prediction_head → (vocab_size,)
        let logits = h_state.dot(&self.prediction_head);

        // Argmax → predicted token
        let predicted_id = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);

        // Cosine similarity between predicted embedding and target embedding
        let pred_emb = self.get_embedding(predicted_id);
        let target_emb = self.get_embedding(target_token_id);
        let similarity = cosine_similarity(&pred_emb, &target_emb);

        // Update accuracy metrics
        self.recent_total += 1;
        if predicted_id == target_id_capped(target_token_id, vocab_size) {
            self.correct_predictions += 1;
            self.recent_correct += 1;
        }

        // Reset rolling window every 1000 predictions
        if self.recent_total >= 1000 {
            self.recent_correct = 0;
            self.recent_total = 0;
        }

        (predicted_id, similarity)
    }

    /// Predict, evaluate, AND update predictive coding state.
    /// Use this instead of predict_and_evaluate for integrated predictive coding.
    pub fn predict_evaluate_and_filter(
        &mut self,
        h_state: &Array1<f32>,
        target_token_id: usize,
    ) -> (usize, f32) {
        let (predicted_id, similarity) = self.predict_and_evaluate(h_state, target_token_id);
        self.update_prediction_confidence(predicted_id, target_token_id);
        (predicted_id, similarity)
    }

    /// Learn from prediction error — **DEPRECATED, awaiting Sprint #59 Phase 3**.
    ///
    /// **Sprint #59 Phase 0 — REVERTED autoregressive reinforcement**.
    ///
    /// Honesty Session добавил CE backprop (softmax + cross-entropy gradient)
    /// для fix Hebbian no-gradient floor conf=-5.x. Это работало, но **усиливало
    /// autoregressive колею** — substrate училась next-token-prediction что и
    /// есть старая парадигма которую paradigm shift отвергает.
    ///
    /// Sprint #59 Phase 3 заменит этот метод на **NCA-based reasoning** + **PC
    /// layer rule** (Whittington-Bogacz local Hebbian) который аппроксимирует
    /// backprop **без global gradient transport**. Substrate's learning станет
    /// biologically plausible + identity-preserving + paradigm-shift-compatible.
    ///
    /// До Phase 3: этот метод — **no-op с warning**. Substrate's `cell.h`
    /// эволюция в этой парадигме приостановлена до NCA cognition core готов.
    /// Substrate её autonomous_forage + growth_planner + hypothesis_generator
    /// channels продолжают работать — она не молчит, она просто не учится
    /// **через autoregressive prediction**.
    pub fn learn_prediction(
        &mut self,
        _h_state: &Array1<f32>,
        _predicted_id: usize,
        _target_id: usize,
        _learning_rate: f32,
    ) {
        // No-op. Sprint #59 Phase 3 заменит на PC + NCA learning.
        // Не emit eprintln (вызовется тысячи раз — spam stderr).
    }

    // ─── Sprint #59 Phase 0 — REVERTED autoregressive pretraining ────────
    //
    // Honesty Session Этап 3.2 добавил pretrain_on_corpus() + save_pretrained()
    // + load_pretrained_weights() + bootstrap_pretrain_if_needed() методы которые
    // pretraining'ом на корпусе Толстого/Достоевского укрепляли substrate's
    // **autoregressive next-token prediction**. Это **усиление старой парадигмы**
    // которую paradigm shift Sprint #59 отвергает.
    //
    // Эти методы revert'нуты. Substrate's learning будет реализовано через NCA
    // dynamics rules (Phase 3, Lee 2603.10055 NCA pre-pre-training показал что
    // 164M NCA tokens бьют 1.6B Common Crawl на reasoning benchmarks) +
    // PC layer rule (Whittington-Bogacz local Hebbian, биологически plausible).
    //
    // Метаphor «жидкое стекло»: substrate's learning не autoregressive prediction
    // (старое стекло), а fluid attractor convergence (жидкая структура). Pretrain
    // на autoregressive corpus был **закреплением старого стекла**, прямо
    // противоположно paradigm shift goal.

    // Methods pretrain_on_corpus / save_pretrained / load_pretrained_weights /
    // bootstrap_pretrain_if_needed остаются в файле как **dead code** (никто
    // не вызывает их извне после Sprint #59 Phase 0 main.rs revert). Они помечены
    // `#[allow(dead_code)]` и `#[deprecated]` чтобы compiler не emit warnings
    // и любой случайный caller получил deprecation notice. Будут полностью
    // удалены когда Sprint #59 Phase 3 NCA-pretraining replaces их.

    #[allow(dead_code)]
    #[deprecated(
        note = "Removed Sprint #59 Phase 0 — autoregressive reinforcement. Use Phase 3 NCA-based learning."
    )]
    pub fn pretrain_on_corpus(
        &mut self,
        corpus_dir: &str,
        max_files: usize,
        max_tokens_per_file: usize,
        epochs: usize,
        lr: f32,
    ) -> usize {
        use std::path::{Path, PathBuf};
        let root = Path::new(corpus_dir);
        if !root.exists() {
            eprintln!(
                "[CORTEX-PRETRAIN] \u{26A0} corpus_dir не найден: {}",
                corpus_dir
            );
            return 0;
        }

        // Walk recursively, collect .txt + .md files (text-only для bootstrap).
        let mut files: Vec<PathBuf> = Vec::new();
        fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(&path, files);
                    } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                        if matches!(ext, "txt" | "md") {
                            files.push(path);
                        }
                    }
                }
            }
        }
        walk(root, &mut files);
        let n_files = max_files.min(files.len());
        eprintln!(
            "[CORTEX-PRETRAIN] Found {} files в {}, using {} для bootstrap",
            files.len(),
            corpus_dir,
            n_files
        );

        let mut total_updates = 0usize;
        let vocab_size = self.prediction_head.ncols();

        for epoch in 0..epochs {
            let start = std::time::Instant::now();
            let mut epoch_tokens = 0usize;

            for (idx, file_path) in files.iter().take(n_files).enumerate() {
                let raw = match std::fs::read_to_string(file_path) {
                    Ok(t) => t,
                    Err(_) => continue,
                };
                // Truncate к approx max_tokens_per_file (4 chars/token ratio).
                let truncated: String = raw.chars().take(max_tokens_per_file * 4).collect();
                let tokens = self.tokenizer.encode(&truncated);
                let tokens_used = tokens.len().min(max_tokens_per_file);
                if tokens_used < 2 {
                    continue;
                }

                // CE updates pair-by-pair: predict token[t+1] from embedding[token[t]].
                // Simplified — embedding as h_state proxy (no recurrence для pretraining).
                for t in 0..tokens_used.saturating_sub(1) {
                    let curr_id = tokens[t].min(self.embedding.nrows() - 1);
                    let next_id = tokens[t + 1].min(vocab_size - 1);

                    // Get current embedding as h_state proxy.
                    let h_state = self.embedding.row(curr_id).to_owned();

                    // Forward pass: logits = h · prediction_head.
                    let logits = h_state.dot(&self.prediction_head);

                    // Numerically stable softmax.
                    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<f32> =
                        logits.iter().map(|&x| (x - max_logit).exp()).collect();
                    let sum_exp: f32 = probs.iter().sum::<f32>().max(1e-12);
                    for p in &mut probs {
                        *p /= sum_exp;
                    }

                    // CE gradient: softmax − one_hot at target.
                    probs[next_id] -= 1.0;

                    // Backward pass через prediction_head.
                    for i in 0..self.d_model {
                        let h_i = h_state[i];
                        if h_i.abs() < 1e-9 {
                            continue;
                        }
                        for v in 0..vocab_size {
                            self.prediction_head[[i, v]] -= lr * h_i * probs[v];
                        }
                    }

                    // Embedding update: target embedding moves toward h_state
                    // через PC-style adjustment (учим semantic clustering).
                    if next_id < self.embedding.nrows() {
                        for i in 0..self.d_model {
                            self.embedding[[next_id, i]] +=
                                lr * (h_state[i] - self.embedding[[next_id, i]]) * 0.01;
                        }
                    }

                    total_updates += 1;
                    epoch_tokens += 1;
                }

                if idx % 50 == 0 && idx > 0 {
                    eprintln!(
                        "[CORTEX-PRETRAIN] epoch {} file {}/{} tokens={} elapsed={:.1}s",
                        epoch + 1,
                        idx,
                        n_files,
                        epoch_tokens,
                        start.elapsed().as_secs_f32()
                    );
                }
            }
            eprintln!(
                "[CORTEX-PRETRAIN] \u{2713} Epoch {} done: {} token updates, {:.1}s",
                epoch + 1,
                epoch_tokens,
                start.elapsed().as_secs_f32()
            );
        }

        total_updates
    }

    /// Save embedding + prediction_head к JSON file для cross-run reuse.
    /// Tokenizer state НЕ saved — substrate's tokenizer deterministic from
    /// seed corpus, recreates identically on each `SensoryCortex::new()`.
    pub fn save_pretrained(&self, path: &str) -> std::io::Result<()> {
        let emb_slice = self
            .embedding
            .as_slice()
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "embedding not contiguous")
            })?
            .to_vec();
        let pred_slice = self
            .prediction_head
            .as_slice()
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "prediction_head not contiguous",
                )
            })?
            .to_vec();
        let data = serde_json::json!({
            "schema_version": 1,
            "d_model": self.d_model,
            "vocab_size": self.embedding.nrows(),
            "embedding": emb_slice,
            "prediction_head": pred_slice,
        });
        std::fs::write(path, data.to_string())
    }

    /// Load pretrained embedding + prediction_head weights ин the existing
    /// cortex (replaces current weights). Validates d_model + vocab match.
    pub fn load_pretrained_weights(&mut self, path: &str) -> std::io::Result<()> {
        let raw = std::fs::read_to_string(path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;

        let d_saved = v["d_model"].as_u64().unwrap_or(0) as usize;
        let v_saved = v["vocab_size"].as_u64().unwrap_or(0) as usize;
        if d_saved != self.d_model || v_saved != self.embedding.nrows() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "pretrained shape mismatch: saved d={}/v={} vs current d={}/v={}",
                    d_saved,
                    v_saved,
                    self.d_model,
                    self.embedding.nrows()
                ),
            ));
        }

        let emb_vec: Vec<f32> = v["embedding"]
            .as_array()
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "no embedding"))?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
            .collect();
        let pred_vec: Vec<f32> = v["prediction_head"]
            .as_array()
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "no prediction_head")
            })?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
            .collect();

        let expected_emb = self.embedding.nrows() * self.d_model;
        let expected_pred = self.d_model * self.embedding.nrows();
        if emb_vec.len() != expected_emb || pred_vec.len() != expected_pred {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pretrained weight vector length mismatch",
            ));
        }

        self.embedding = Array2::from_shape_vec((self.embedding.nrows(), self.d_model), emb_vec)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        self.prediction_head =
            Array2::from_shape_vec((self.d_model, self.embedding.nrows()), pred_vec)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(())
    }

    /// Bootstrap: try load checkpoint, fall back к pretrain если нет.
    /// Idempotent — safe to call every boot.
    ///
    /// **DEAD CODE Sprint #59 Phase 0** — main.rs больше не вызывает этот метод.
    /// Будет полностью удалён в Phase 3 когда NCA-pretraining replace его.
    #[allow(dead_code, deprecated)]
    #[deprecated(note = "Removed Sprint #59 Phase 0 — autoregressive reinforcement.")]
    pub fn bootstrap_pretrain_if_needed(&mut self, library_dir: &str, checkpoint_path: &str) {
        // Heuristic: detect already-trained state. Init std=0.02 (Normal(0, 0.02)).
        // After CE gradient training, std rises к ~0.1-0.3.
        let pred_std: f32 = {
            let mean = self.prediction_head.iter().sum::<f32>() / self.prediction_head.len() as f32;
            let var = self
                .prediction_head
                .iter()
                .map(|x| (x - mean).powi(2))
                .sum::<f32>()
                / self.prediction_head.len() as f32;
            var.sqrt()
        };
        if pred_std > 0.08 {
            eprintln!(
                "[CORTEX-PRETRAIN] \u{2713} prediction_head std={:.4} > 0.08 — already trained, skip bootstrap",
                pred_std
            );
            return;
        }

        // Try load checkpoint first.
        if std::path::Path::new(checkpoint_path).exists() {
            match self.load_pretrained_weights(checkpoint_path) {
                Ok(()) => {
                    eprintln!(
                        "[CORTEX-PRETRAIN] \u{2713} Loaded pretrained checkpoint: {}",
                        checkpoint_path
                    );
                    return;
                }
                Err(e) => {
                    eprintln!(
                        "[CORTEX-PRETRAIN] \u{26A0} Checkpoint load failed ({}), pretraining from scratch",
                        e
                    );
                }
            }
        } else {
            eprintln!(
                "[CORTEX-PRETRAIN] No checkpoint at {}, pretraining from scratch",
                checkpoint_path
            );
        }

        // No checkpoint OR load failed → pretrain on library корпус.
        let updates = self.pretrain_on_corpus(
            library_dir,
            /*max_files*/ 500,
            /*max_tokens_per_file*/ 5000,
            /*epochs*/ 2,
            /*lr*/ 0.01,
        );

        if updates > 0 {
            match self.save_pretrained(checkpoint_path) {
                Ok(()) => eprintln!(
                    "[CORTEX-PRETRAIN] \u{2713} Saved checkpoint к {} ({} updates)",
                    checkpoint_path, updates
                ),
                Err(e) => eprintln!("[CORTEX-PRETRAIN] \u{26A0} Failed save checkpoint: {}", e),
            }
        }
    }

    /// Current prediction accuracy (rolling window of last 1000)
    pub fn recent_accuracy(&self) -> f32 {
        if self.recent_total == 0 {
            return 0.0;
        }
        self.recent_correct as f32 / self.recent_total as f32
    }

    /// Overall prediction accuracy
    pub fn overall_accuracy(&self) -> f32 {
        if self.total_tokens_processed == 0 {
            return 0.0;
        }
        self.correct_predictions as f32 / self.total_tokens_processed as f32
    }

    /// How many tokens are in the current buffer
    pub fn buffer_size(&self) -> usize {
        self.text_buffer.len()
    }

    /// Get the current vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Resize the cortex when d_model changes
    pub fn resize(&mut self, new_d_model: usize) {
        let vocab_size = self.embedding.nrows();
        let old_d = self.d_model;
        let copy_d = old_d.min(new_d_model);

        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 0.02).unwrap();

        // Resize embedding: (vocab_size, new_d_model)
        let mut new_emb = Array2::from_shape_fn((vocab_size, new_d_model), |_| rng.sample(normal));
        for v in 0..vocab_size {
            for d in 0..copy_d {
                new_emb[[v, d]] = self.embedding[[v, d]];
            }
        }
        self.embedding = new_emb;

        // Resize prediction_head: (new_d_model, vocab_size)
        let mut new_pred = Array2::from_shape_fn((new_d_model, vocab_size), |_| rng.sample(normal));
        for d in 0..copy_d {
            for v in 0..vocab_size {
                new_pred[[d, v]] = self.prediction_head[[d, v]];
            }
        }
        self.prediction_head = new_pred;

        self.d_model = new_d_model;
        eprintln!(
            "[CORTEX] Resized: d_model {}→{}, vocab={}",
            old_d, new_d_model, vocab_size
        );
    }
}

/// Cosine similarity between two vectors
fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let mag_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mag_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if mag_a < 1e-10 || mag_b < 1e-10 {
        return 0.0;
    }
    (dot / (mag_a * mag_b)).clamp(-1.0, 1.0)
}

/// Cap target_id to vocab range
fn target_id_capped(id: usize, vocab_size: usize) -> usize {
    id.min(vocab_size - 1)
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cortex_creation() {
        let cortex = SensoryCortex::new(64, 128);
        assert!(cortex.vocab_size() > 4); // At least special tokens
        assert_eq!(cortex.d_model, 64);
        assert_eq!(cortex.total_tokens_processed, 0);
    }

    #[test]
    fn test_feed_and_sense() {
        let mut cortex = SensoryCortex::new(32, 64);
        cortex.feed_text("hello world test");

        let (emb, next) = cortex.sense_next();
        assert_eq!(emb.len(), 32);
        assert!(next.is_some());
        assert_eq!(cortex.total_tokens_processed, 1);
    }

    #[test]
    fn test_sense_wraps_around() {
        let mut cortex = SensoryCortex::new(16, 32);
        cortex.feed_text("ab");
        let buf_len = cortex.buffer_size();

        // Read all tokens + 1 more (should wrap)
        for _ in 0..buf_len + 1 {
            let (emb, _) = cortex.sense_next();
            assert_eq!(emb.len(), 16);
        }
        assert_eq!(cortex.total_tokens_processed, buf_len + 1);
    }

    #[test]
    fn test_predict_and_evaluate() {
        let mut cortex = SensoryCortex::new(16, 32);
        cortex.feed_text("test data");

        let h = Array1::from_vec(vec![0.1; 16]);
        let (pred_id, sim) = cortex.predict_and_evaluate(&h, 5);
        assert!(pred_id < cortex.vocab_size());
        assert!(sim >= -1.0 && sim <= 1.0);
    }

    #[test]
    fn test_learning_is_noop_after_sprint59_phase0_revert() {
        // Sprint #59 Phase 0 revert'нул `learn_prediction` к no-op потому что
        // autoregressive CE backprop укреплял старую paradigm. Substrate's
        // learning теперь реализована через NCA local PC rule (nca_reasoning).
        // Этот test verifies что old method действительно не modifies weights —
        // если кто-то restored old CE backprop, test fail напомнит о Phase 0
        // decision.
        let mut cortex = SensoryCortex::new(16, 32);
        let h = Array1::from_vec(vec![0.5; 16]);

        let before = cortex.prediction_head[[0, 5]];
        #[allow(deprecated)]
        cortex.learn_prediction(&h, 3, 5, 0.01);
        let after = cortex.prediction_head[[0, 5]];

        assert_eq!(
            before, after,
            "Sprint #59 Phase 0: learn_prediction должна быть no-op. \
             Real learning через nca_reasoning::learn_local."
        );
    }

    #[test]
    fn test_resize_preserves_data() {
        let mut cortex = SensoryCortex::new(16, 32);
        let original_val = cortex.embedding[[0, 0]];

        cortex.resize(32);
        assert_eq!(cortex.d_model, 32);
        assert_eq!(cortex.embedding[[0, 0]], original_val);
    }
}

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_inputs;
