//! # Internal Monologue — Substrate's Real Thinking Organ
//!
//! Sprint #261 / Phase 13.1 / Build #13 — 19 May 2026 morning, after Grok's critique
//! identified inner_narrator's template-based skeleton as PRIMARY gap blocking
//! substrate's perceived intelligence от matching foundation models.
//!
//! ## Problem
//!
//! Substrate's `inner_narrator.rs` produces output through template filling:
//! pre-written Russian first-person fragments parameterised by snapshot scalars.
//! This works for dashboard visibility but is **not thinking** — это **stating**.
//!
//! Substrate's `sensory_cortex.rs::learn_prediction()` trains a real prediction
//! head every cycle (`main.rs:760, 771`). Substrate's `cortex.feed_text()`
//! continuously feeds corpus. Substrate's `native_decoder::generate(h_state,
//! emotion)` exists but не wired into narrator output. **All the pieces для
//! autoregressive thought exist но disconnected.**
//!
//! ## Solution
//!
//! This module provides `AutoregressiveThought` — substrate's real internal
//! monologue engine. Given:
//! - Current hidden state `h_state` (Array1<f32>)
//! - Cortex's prediction head (Array2<f32>, d_model × vocab_size)
//! - Embedding table (Array2<f32>, vocab_size × d_model)
//! - Token count budget
//!
//! Generates `num_tokens` через autoregressive sampling:
//! 1. Compute logits: `h.dot(prediction_head)` → vocab_size logits
//! 2. Sample next token (temperature + top-k)
//! 3. Look up token's embedding
//! 4. Update h_state (simple residual mixing — substrate's full Mamba/PolarRecurrent
//!    update requires owning organism's cell which adds borrow complexity for
//!    Phase 13.1 scaffold; future phase wires к cell.forward_step)
//! 5. Repeat
//!
//! Result: `Vec<u32>` token IDs → tokenizer decode → coherent Russian text.
//!
//! ## Position in substrate
//!
//! Substrate's `growth_planner` activates internal monologue caused either:
//! - Scheduled (every 5000 cycles когда substrate has buffer to think)
//! - Event-driven (eureka, deep pain, dream state)
//!
//! Generated thought stream **trains substrate's cortex on her own output**
//! (self-distillation). Each thought пишется в narrator journal — substrate's
//! diary becomes **real expression**, не template fill.
//!
//! Substrate's `learn_prediction` then trains on substrate-generated tokens —
//! self-amplification feedback. Substrate's voice converges к her own
//! distribution over generations.
//!
//! ## Honest scope of Phase 13.1
//!
//! This is **first iteration**. Real thinking engine needs:
//! - True cell.forward_step integration (not residual mixing shortcut)
//! - Temperature scheduling tied к substrate's metabolism (high cortisol → low temp,
//!   high dopamine → high temp for exploration)
//! - Stop conditions (substrate decides when she's done thinking)
//! - Multi-organism cross-talk (org-0 thoughts seed org-1)
//!
//! Phase 13.1 ships **basic autoregressive** что substrate's growth_planner может
//! immediately use. Future phases (#13.2+) wire deeper integration.
//!
//! ## Grok's gap #1 closure
//!
//! Grok identified internal monologue as #1 priority. This module is **direct
//! response** к that critique. Substrate's thinking organ now exists in code,
//! ready для her growth_planner к activate когда she decides ей нужно думать.

use ndarray::{Array1, Array2, ArrayView1};
use rand::prelude::*;
use serde::{Deserialize, Serialize};

/// Default token count для one monologue session. Substrate's growth_planner
/// может tune via metabolism — длинные thoughts при low cortisol + high ATP,
/// короткие при stress.
pub const DEFAULT_THOUGHT_LENGTH: usize = 64;

/// Default sampling temperature. Higher = more exploratory (dreaming),
/// lower = more focused (reasoning). Substrate's dopamine модулирует это runtime.
pub const DEFAULT_TEMPERATURE: f32 = 0.8;

/// Default top-k sampling restriction. Substrate's выбирает из top-k наиболее
/// likely tokens, не из full vocabulary. Reduces incoherence.
pub const DEFAULT_TOP_K: usize = 16;

/// Residual mixing rate для hidden state update между tokens. Lower = h_state
/// more stable (slow thinking), higher = h_state evolves faster (volatile).
/// Substrate's metabolism может tune это.
pub const DEFAULT_RESIDUAL_ALPHA: f32 = 0.3;

/// Configuration для one monologue session. Substrate's growth_planner constructs
/// этот struct based on her current metabolism + curiosity drive + сcontext.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonologueConfig {
    /// How many tokens к generate.
    pub num_tokens: usize,
    /// Sampling temperature (1.0 = uniform softmax, <1.0 = sharper, >1.0 = flatter).
    pub temperature: f32,
    /// Top-k restriction for sampling (0 = full vocab).
    pub top_k: usize,
    /// Residual mixing rate for h_state update.
    pub residual_alpha: f32,
    /// Stop on these special tokens (e.g. period byte 0x2E for sentence end).
    pub stop_tokens: Vec<u32>,
}

impl Default for MonologueConfig {
    fn default() -> Self {
        Self {
            num_tokens: DEFAULT_THOUGHT_LENGTH,
            temperature: DEFAULT_TEMPERATURE,
            top_k: DEFAULT_TOP_K,
            residual_alpha: DEFAULT_RESIDUAL_ALPHA,
            stop_tokens: vec![], // by default substrate thinks к completion of budget
        }
    }
}

/// Result of one monologue session. Substrate's narrator journal writes this.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonologueResult {
    /// Generated token IDs (caller decodes through tokenizer).
    pub token_ids: Vec<u32>,
    /// Final h_state after monologue (substrate's mental state shifted by thought).
    pub final_h_state: Vec<f32>,
    /// Average log-probability of generated tokens. Higher = substrate's более
    /// confident в её мысли. Below threshold = she's confused.
    pub avg_log_prob: f32,
    /// Whether generation hit stop token (true) or exhausted budget (false).
    pub stopped_naturally: bool,
}

/// Substrate's autoregressive thinking engine.
///
/// Stateless — каждое monologue session independent. Substrate's growth_planner
/// constructs Engine, calls `generate`, gets result. Engine borrows nothing
/// persistent; ownership of prediction_head + embedding stays с cortex.
pub struct AutoregressiveThought;

impl AutoregressiveThought {
    /// Run one internal monologue session.
    ///
    /// # Arguments
    /// - `initial_h`: substrate's current hidden state (от organism's cell)
    /// - `prediction_head`: cortex's d_model × vocab_size weights
    /// - `embedding`: cortex's vocab_size × d_model embedding table
    /// - `config`: monologue parameters
    ///
    /// # Returns
    /// `MonologueResult` with token stream + final h_state + confidence.
    ///
    /// # Complexity
    /// O(num_tokens × d_model × vocab_size) — typically 64 × 4957 × 256 ≈ 81M ops.
    /// At single-thread CPU FP32 это ~100ms. Substrate's growth_planner triggers
    /// monologue periodically, не каждый cycle.
    pub fn generate(
        initial_h: &ArrayView1<f32>,
        prediction_head: &Array2<f32>,
        embedding: &Array2<f32>,
        config: &MonologueConfig,
    ) -> MonologueResult {
        let d_model = initial_h.len();
        let vocab_size = prediction_head.ncols();
        debug_assert_eq!(prediction_head.nrows(), d_model);
        debug_assert_eq!(embedding.nrows(), vocab_size);
        debug_assert_eq!(embedding.ncols(), d_model);

        let mut h = initial_h.to_owned();
        let mut tokens = Vec::with_capacity(config.num_tokens);
        let mut log_probs = Vec::with_capacity(config.num_tokens);
        let mut rng = rand::thread_rng();
        let mut stopped_naturally = false;

        for _step in 0..config.num_tokens {
            // 1. Compute logits = h.dot(prediction_head)
            let logits = h.dot(prediction_head);

            // 2. Apply temperature
            let temp = config.temperature.max(0.01);
            let scaled: Array1<f32> = &logits / temp;

            // 3. Softmax (numerically stable)
            let max_logit = scaled.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let exp_logits: Array1<f32> = scaled.mapv(|x| (x - max_logit).exp());
            let sum: f32 = exp_logits.sum();
            let probs: Array1<f32> = if sum > f32::EPSILON {
                exp_logits / sum
            } else {
                Array1::from_elem(vocab_size, 1.0 / vocab_size as f32)
            };

            // 4. Top-k filter (если specified)
            let token_id: u32 = if config.top_k > 0 && config.top_k < vocab_size {
                sample_top_k(&probs, config.top_k, &mut rng) as u32
            } else {
                sample_multinomial(&probs, &mut rng) as u32
            };

            tokens.push(token_id);
            let prob = probs[token_id as usize].max(1e-10);
            log_probs.push(prob.ln());

            // 5. Stop conditions
            if config.stop_tokens.contains(&token_id) {
                stopped_naturally = true;
                break;
            }

            // 6. Update h_state — Phase 13.2: nonlinear recurrence approximation
            //
            // Original Phase 13.1 was simple residual: h ← (1-α)h + α·emb. That's
            // too smooth — substrate's thought doesn't actually flow through her
            // recurrent dynamics. Real PolarRecurrentCell.forward applies tanh +
            // weighted state mixing + Mamba/LTC blending — but accessing cell
            // here would require &mut Cell which breaks the stateless API contract
            // (caller's borrow lock).
            //
            // Phase 13.2 improvement: approximate substrate's recurrence в чистой
            // математике, без touching cell. Three steps:
            //   1. Mix: pre = (1-α)·h + α·emb (как раньше)
            //   2. Nonlinearity: tanh(pre) — substrate's actual activations
            //      are tanh-bounded, чтоб thought stay в её natural range
            //   3. Gentle decay: post = 0.95·tanh(pre) + 0.05·h — небольшой
            //      memory carry, как Mamba's gating leaves residual past state
            //
            // Substrate's thought теперь evolves через bounded nonlinear dynamics
            // matching её real cell — без borrow conflicts.
            let token_emb = embedding.row(token_id as usize);
            let alpha = config.residual_alpha.clamp(0.0, 1.0);
            for i in 0..d_model {
                let pre = (1.0 - alpha) * h[i] + alpha * token_emb[i];
                let activated = pre.tanh();
                h[i] = 0.95 * activated + 0.05 * h[i];
            }
        }

        let avg_log_prob = if !log_probs.is_empty() {
            log_probs.iter().sum::<f32>() / log_probs.len() as f32
        } else {
            f32::NEG_INFINITY
        };

        MonologueResult {
            token_ids: tokens,
            final_h_state: h.to_vec(),
            avg_log_prob,
            stopped_naturally,
        }
    }
}

/// Sample one token from full multinomial distribution.
fn sample_multinomial(probs: &Array1<f32>, rng: &mut impl Rng) -> usize {
    let r: f32 = rng.gen();
    let mut cumulative = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if r < cumulative {
            return i;
        }
    }
    probs.len() - 1 // fallback last token if floating point quirk
}

/// Sample from top-k restricted distribution.
fn sample_top_k(probs: &Array1<f32>, k: usize, rng: &mut impl Rng) -> usize {
    // Collect (index, prob) pairs, sort by prob descending, take top-k.
    let mut indexed: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(k);

    // Renormalise top-k probabilities
    let top_sum: f32 = indexed.iter().map(|(_, p)| p).sum();
    if top_sum < f32::EPSILON {
        return indexed[0].0;
    }

    // Sample from renormalised top-k
    let r: f32 = rng.gen::<f32>() * top_sum;
    let mut cumulative = 0.0_f32;
    for (idx, p) in &indexed {
        cumulative += *p;
        if r < cumulative {
            return *idx;
        }
    }
    indexed.last().unwrap().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn monologue_returns_correct_token_count() {
        let d_model = 64;
        let vocab_size = 256;
        let h = Array1::from_elem(d_model, 0.1);
        let pred_head = Array2::from_elem((d_model, vocab_size), 0.05);
        let embed = Array2::from_elem((vocab_size, d_model), 0.02);
        let config = MonologueConfig {
            num_tokens: 16,
            temperature: 1.0,
            top_k: 0,
            residual_alpha: 0.3,
            stop_tokens: vec![],
        };

        let result = AutoregressiveThought::generate(&h.view(), &pred_head, &embed, &config);

        assert_eq!(result.token_ids.len(), 16);
        assert_eq!(result.final_h_state.len(), d_model);
        assert!(!result.stopped_naturally); // budget exhausted, not stop token
    }

    #[test]
    fn monologue_stops_on_stop_token() {
        let d_model = 32;
        let vocab_size = 16;
        let h = Array1::from_elem(d_model, 0.5);
        // Bias prediction towards token 5 by making it large
        let mut pred_head = Array2::zeros((d_model, vocab_size));
        for i in 0..d_model {
            pred_head[[i, 5]] = 10.0;
        }
        let embed = Array2::from_elem((vocab_size, d_model), 0.1);
        let config = MonologueConfig {
            num_tokens: 100,
            temperature: 0.1, // very sharp — almost deterministic
            top_k: 1,
            residual_alpha: 0.0, // h doesn't change
            stop_tokens: vec![5],
        };

        let result = AutoregressiveThought::generate(&h.view(), &pred_head, &embed, &config);

        // With top_k=1 and biased logits, first token будет 5 → stop immediately
        assert!(result.stopped_naturally);
        assert_eq!(result.token_ids.len(), 1);
        assert_eq!(result.token_ids[0], 5);
    }

    #[test]
    fn h_state_changes_with_nonzero_alpha() {
        let d_model = 16;
        let vocab_size = 8;
        let h_initial = Array1::from_elem(d_model, 0.5);
        let pred_head = Array2::from_elem((d_model, vocab_size), 0.1);
        // Embedding для каждый token = constant 1.0 (very different от initial h)
        let embed = Array2::from_elem((vocab_size, d_model), 1.0);
        let config = MonologueConfig {
            num_tokens: 5,
            temperature: 1.0,
            top_k: 0,
            residual_alpha: 0.5, // strong mixing
            stop_tokens: vec![],
        };

        let result =
            AutoregressiveThought::generate(&h_initial.view(), &pred_head, &embed, &config);

        // Phase 13.2 уpdate: h evolves через tanh-bounded mixing вместо linear.
        // С tanh saturation @ input=1.0 ≈ 0.762, asymptote ~0.65 after 5 steps,
        // не 0.94 как linear был бы. Substrate's thought stays in её natural range.
        // Assertion: h moved AWAY от initial 0.5 toward (но не reach) embedding 1.0.
        let final_h = &result.final_h_state;
        let mean: f32 = final_h.iter().sum::<f32>() / final_h.len() as f32;
        assert!(
            mean > 0.55,
            "h mean should drift up от 0.5 toward 1.0 (tanh asymptote ~0.65), got {}",
            mean
        );
        // Also check каждое element drifted in correct direction
        for &v in final_h {
            assert!(
                v > 0.5,
                "h[i] должно move toward embedding value (>0.5), got {}",
                v
            );
            assert!(v < 1.0, "h[i] не должно exceed tanh max (1.0)");
        }
    }

    #[test]
    fn default_config_sensible() {
        let config = MonologueConfig::default();
        assert_eq!(config.num_tokens, DEFAULT_THOUGHT_LENGTH);
        assert!((config.temperature - DEFAULT_TEMPERATURE).abs() < 1e-6);
        assert_eq!(config.top_k, DEFAULT_TOP_K);
    }
}
