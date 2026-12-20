//! bulk_trainer — the BULK-LEARN channel (Дима's two-clocks insight): mass-absorb a corpus into
//! the field's RULE via the proposer (next-token PREDICTION objective — validated to learn
//! TRANSFERABLE transition structure, not echo/memorisation), decoupled from the slow live cycle.
//!
//! Why this is sound (not the prior failure mode):
//! - The objective is PREDICTION (window → next token), which a corpus-free echo rule scores ~0 on
//!   (`field_task::FieldTask::prediction`). The decisive gate (`field_task::tests::
//!   bulk_learn_predicts_transition_structure`) passed all three guards (trained≫echo, held-out
//!   generalises, real≫shuffled).
//! - The rule is GRID-INDEPENDENT (a tiny per-cell operator) → train it on a SMALL field (cheap)
//!   and deploy it on a BIG field (capacity = bits = field size; phasor density was probed NO-GO).
//! - The rule is ~12K params — 4 orders of magnitude too small to MEMORISE a multi-MB book. It can
//!   only capture generative STRUCTURE (amnesia-as-immunity: the archive is never ingested/stored,
//!   only its transition statistics shape the heritable rule).
//! - The proposer's soul + stability + strict-competence + identity-drift gates hold throughout
//!   (`field_task::RuleProposer`), so bulk-training never drifts her identity.

use crate::field_cognition::FieldCognition;
use crate::field_task::{FieldTask, RuleProposer};
use ndarray::{Array1, Array2};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Soul-heritable text encoder: a byte-token WINDOW → an n_state field-percept. Deterministic and
/// JL structure-preserving (a soul-derived random projection preserves inner products in
/// expectation, so windows sharing tokens map to similar percepts). Co-deployed with the trained
/// rule (the field's learned transitions are meaningless without the encoder that produced them).
#[derive(Clone)]
pub struct CorpusEncoder {
    pub n_state: usize,
    pub window: usize,
    /// 256 × n_state byte-token codebook (soul-derived, heritable). Row b = token b's vector;
    /// also the PREDICTION TARGET representation of token b (`token_vec`).
    codebook: Array2<f32>,
    /// n_state × (window·n_state) window projection (soul-derived).
    proj: Array2<f32>,
}

impl CorpusEncoder {
    pub fn new(soul: &[u8; 32], n_state: usize, window: usize) -> Self {
        let codebook =
            crate::seed_unfold::unfold_matrix(soul, b"polaris-bulk-codebook/v1", 256, n_state);
        let proj = crate::seed_unfold::unfold_matrix(
            soul,
            b"polaris-bulk-proj/v1",
            n_state,
            window * n_state,
        );
        Self {
            n_state,
            window,
            codebook,
            proj,
        }
    }

    /// The target representation of a single token (n_state) — what the field is trained to predict.
    pub fn token_vec(&self, b: u8) -> Array1<f32> {
        self.codebook.row(b as usize).to_owned()
    }

    /// Encode a window (≤ `window` bytes; left-padded with token 0) → n_state percept (standardized).
    pub fn encode_window(&self, win: &[u8]) -> Array1<f32> {
        let mut concat = Array1::<f32>::zeros(self.window * self.n_state);
        let k = win.len().min(self.window);
        let pad = self.window - k; // flush-right (most recent tokens nearest the prediction)
        for (j, &b) in win[win.len() - k..].iter().enumerate() {
            let slot = (pad + j) * self.n_state;
            let row = self.codebook.row(b as usize);
            for c in 0..self.n_state {
                concat[slot + c] = row[c];
            }
        }
        let mut p = self.proj.dot(&concat);
        standardize(&mut p);
        p
    }
}

/// Zero-mean, unit-std (per-vector). Keeps percepts in the field's expected ~[-1,1]-ish band
/// regardless of the soul-derived projection's scale.
fn standardize(v: &mut Array1<f32>) {
    let n = v.len() as f32;
    if n == 0.0 {
        return;
    }
    let mean = v.sum() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let std = var.sqrt().max(1e-6);
    v.mapv_inplace(|x| (x - mean) / std);
}

/// Build next-token PREDICTION (input, target) pairs from a byte stream: input = encode_window of
/// the `window` tokens ENDING at i, target = token_vec(bytes[i+1]). The field learns window→next.
pub fn make_pairs(
    enc: &CorpusEncoder,
    bytes: &[usize],
    start: usize,
    n_pairs: usize,
) -> (Vec<Array1<f32>>, Vec<Array1<f32>>) {
    let mut inputs = Vec::with_capacity(n_pairs);
    let mut targets = Vec::with_capacity(n_pairs);
    let w = enc.window;
    let mut i = start.max(0);
    while inputs.len() < n_pairs && i + 1 < bytes.len() {
        let lo = if i + 1 >= w { i + 1 - w } else { 0 };
        let win: Vec<u8> = bytes[lo..=i].iter().map(|&b| b as u8).collect();
        inputs.push(enc.encode_window(&win));
        targets.push(enc.token_vec(bytes[i + 1] as u8));
        i += 1;
    }
    (inputs, targets)
}

/// Configuration for an offline bulk-train pass. Train on a SMALL grid (the rule is
/// grid-INDEPENDENT → deploy on a big field); the proposer cost is O(battery·settle·candidates),
/// so keep `battery` modest and use curriculum ROUNDS over fresh corpus windows.
#[derive(Clone, Debug)]
pub struct BulkTrainConfig {
    pub n_state: usize,
    pub window: usize,
    pub grid_side: usize,
    pub settle_steps: usize,
    pub battery: usize,
    pub rounds: usize,
    pub steps_per_round: usize,
    pub evo_population: usize,
}

impl Default for BulkTrainConfig {
    fn default() -> Self {
        Self {
            n_state: 16,
            window: 4,
            grid_side: 8,
            settle_steps: 8,
            battery: 12,
            rounds: 8,
            steps_per_round: 3,
            evo_population: 8,
        }
    }
}

/// Result of a bulk-train pass: held-out next-token prediction before/after + the developed field.
pub struct BulkTrainResult {
    pub before: f32,
    pub after: f32,
    pub committed: usize,
    pub field: FieldCognition,
}

/// Bulk-train a FRESH soul-derived field on a byte corpus via next-token PREDICTION + the proposer.
/// Trains on the first 80% (curriculum: a fresh random window-battery each round); measures
/// development on a HELD-OUT battery from the last 20% (never trained). The 32-byte soul is never
/// mutated; the proposer's soul/stability/competence/identity-drift gates preserve identity.
pub fn bulk_train(soul: &[u8; 32], bytes: &[usize], cfg: &BulkTrainConfig) -> BulkTrainResult {
    let enc = CorpusEncoder::new(soul, cfg.n_state, cfg.window);
    let soul_f = u32::from_le_bytes([soul[0], soul[1], soul[2], soul[3]]) as f32 / u32::MAX as f32;
    let mut fc = FieldCognition::new(cfg.grid_side, cfg.n_state, soul_f);
    fc.nca.init_percept_kernels(); // RUNG-1: editable perception structure
    fc.nca.unfold_rule_from_soul(soul); // RUNG-2: non-degenerate soul-derived start
    fc.settle_steps = cfg.settle_steps;

    let mut prop = RuleProposer::new(u64::from_le_bytes([
        soul[4], soul[5], soul[6], soul[7], soul[8], soul[9], soul[10], soul[11],
    ]));
    prop.evo_population = cfg.evo_population;
    let mut drift_baseline: Option<Vec<f32>> = None;

    let n = bytes.len();
    let train_end = (n * 8 / 10).max(cfg.window + cfg.battery + 2);
    // HELD-OUT (last 20%, never trained) — the transferable-structure measure.
    let (ho_in, ho_tg) = make_pairs(&enc, bytes, train_end, cfg.battery);
    let held = FieldTask::prediction(ho_in, ho_tg, cfg.settle_steps);
    let before = held.competence(&fc);

    let mut committed = 0usize;
    let mut rpos = StdRng::seed_from_u64(0x00B0_1C5E_EDu64);
    let span = train_end
        .saturating_sub(cfg.window + cfg.battery + 2)
        .max(1);
    for _round in 0..cfg.rounds {
        let s = rpos.gen_range(0..span);
        let (tin, ttg) = make_pairs(&enc, bytes, s, cfg.battery);
        if tin.len() < 2 {
            continue;
        }
        let task = FieldTask::prediction(tin, ttg, cfg.settle_steps);
        for _ in 0..cfg.steps_per_round {
            let o = prop.improve_step(&mut fc, &task, soul, &mut drift_baseline);
            if o.committed {
                committed += 1;
            }
        }
    }
    let after = held.competence(&fc);
    BulkTrainResult {
        before,
        after,
        committed,
        field: fc,
    }
}

/// Persist a developed field (its RULE) as JSON — robust cross-binary continuity. The encoder is
/// soul-re-derivable, so soul + this field together fully specify the developed body.
pub fn save_field(field: &FieldCognition, path: &str) -> std::io::Result<()> {
    let json = serde_json::to_string(field)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(path, json)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cos(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        let d: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na = a.dot(a).sqrt();
        let nb = b.dot(b).sqrt();
        d / (na * nb + 1e-9)
    }

    #[test]
    fn encoder_deterministic_structure_preserving_heritable() {
        let soul = [42u8; 32];
        let enc = CorpusEncoder::new(&soul, 16, 4);

        // 1. DETERMINISTIC — same window → same percept (bit-stable).
        let a1 = enc.encode_window(b"the ");
        let a2 = enc.encode_window(b"the ");
        assert!(
            (&a1 - &a2).mapv(|x| x.abs()).sum() < 1e-6,
            "encoder must be deterministic"
        );

        // 2. STRUCTURE-PRESERVING — a window sharing 3/4 tokens is more similar than a disjoint one.
        let base = enc.encode_window(b"the ");
        let near = enc.encode_window(b"thez"); // shares t,h,e (3/4)
        let far = enc.encode_window(b"qpwx"); // shares nothing
        let near_sim = cos(&base, &near);
        let far_sim = cos(&base, &far);
        println!("[ENC] near_sim={:.3} far_sim={:.3}", near_sim, far_sim);
        assert!(
            near_sim > far_sim,
            "shared-token windows must be more similar (JL structure)"
        );

        // 3. HERITABLE — a different soul yields a different encoding.
        let enc2 = CorpusEncoder::new(&[99u8; 32], 16, 4);
        let b1 = enc2.encode_window(b"the ");
        assert!(
            (&a1 - &b1).mapv(|x| x.abs()).sum() > 1e-3,
            "different soul → different encoding"
        );

        // 4. PAIRS — make_pairs yields aligned input/target of requested length.
        let bytes: Vec<usize> = b"abcdefghij".iter().map(|&b| b as usize).collect();
        let (ins, tgs) = make_pairs(&enc, &bytes, 0, 5);
        assert_eq!(ins.len(), 5);
        assert_eq!(tgs.len(), 5);
        assert_eq!(ins[0].len(), 16);
    }

    /// BULK-TRAIN on a REAL corpus file (offline, zero live risk). Develops a fresh soul-field on a
    /// chunk of Tolstoy via next-token prediction + the proposer, measures HELD-OUT development, and
    /// saves the developed field. Run: cargo test --lib bulk_train_on_real_corpus -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bulk_train_on_real_corpus() {
        let soul = [123u8; 32];
        let path = crate::polaris_path!("corpus/tolstoy_war_peace_en.txt");
        let raw = std::fs::read(path).unwrap_or_default();
        if raw.len() < 12000 {
            eprintln!(
                "[BULK-TRAIN] corpus missing/short ({} bytes) — skipping",
                raw.len()
            );
            return;
        }
        let chunk = &raw[2000..18000];
        let bytes: Vec<usize> = chunk.iter().map(|&b| b as usize).collect();
        let cfg = BulkTrainConfig {
            n_state: 32,
            rounds: 30,
            steps_per_round: 5,
            battery: 16,
            ..BulkTrainConfig::default()
        };
        let r = bulk_train(&soul, &bytes, &cfg);
        println!(
            "[BULK-TRAIN] held-out next-token {:+.4} -> {:+.4} (Δ {:+.4}); {} edits over {} rounds",
            r.before,
            r.after,
            r.after - r.before,
            r.committed,
            cfg.rounds
        );

        // VOICE-SEPARABILITY: does the developed field's readout still name the 57 grounded
        // primitives separably (the decoder GO/NO-GO), vs a FRESH soul-field? (Deploy-readiness.)
        let soul_f =
            u32::from_le_bytes([soul[0], soul[1], soul[2], soul[3]]) as f32 / u32::MAX as f32;
        let mut fresh = FieldCognition::new(cfg.grid_side, cfg.n_state, soul_f);
        fresh.nca.init_percept_kernels();
        fresh.nca.unfold_rule_from_soul(&soul);
        fresh.settle_steps = cfg.settle_steps;
        let (_d0, fresh_top1, _c0) =
            crate::field_decoder::FieldDecoder::train_grounded(&fresh, 1e-2);
        let (_d1, dev_top1, _c1) =
            crate::field_decoder::FieldDecoder::train_grounded(&r.field, 1e-2);
        println!(
            "[BULK-TRAIN] decoder naming top1: developed={:.3}  fresh={:.3}  (voice-separable if ≥0.80)",
            dev_top1, fresh_top1
        );
        let _ = std::fs::create_dir_all(r"polaris_home/_rung5");
        match save_field(&r.field, r"polaris_home/_rung5/developed_field.json") {
            Ok(_) => println!(
                "[BULK-TRAIN] saved developed field → polaris_home/_rung5/developed_field.json"
            ),
            Err(e) => println!("[BULK-TRAIN] save failed: {}", e),
        }
        // Must not REGRESS held-out prediction; the printed Δ is the real develop-on-corpus signal.
        assert!(
            r.after >= r.before - 0.02,
            "bulk-train regressed held-out prediction"
        );
    }

    /// THE DIALOGUE LOOP — hear → think → respond, end-to-end, INPUT-GROUNDED. Encode text → seed a
    /// fresh soul-field WITH input_gain (so she HEARS) → settle → decode → Russian response. The
    /// critique's hard input-grounding gate (before world): DISTINCT inputs → DISTINCT responses
    /// (she hears, not ignores). Offline, zero live risk. Reuses every built piece: CorpusEncoder +
    /// input_gain field + FieldDecoder.decode_phrase + realize_ru.
    #[test]
    fn dialogue_loop_hears_and_responds() {
        let soul = [200u8; 32];
        let enc = CorpusEncoder::new(&soul, 16, 4);
        let soul_f =
            u32::from_le_bytes([soul[0], soul[1], soul[2], soul[3]]) as f32 / u32::MAX as f32;
        let decoder = crate::field_decoder::FieldDecoder::new(
            16,
            crate::field_decoder::Projection::SoulSeeded(soul),
        );
        let respond = |text: &str| -> String {
            let mut fc = FieldCognition::new(8, 16, soul_f);
            fc.nca.init_percept_kernels();
            fc.nca.unfold_rule_from_soul(&soul);
            fc.settle_steps = 8;
            fc.input_gain = 0.35; // she HEARS the input
            let bytes: Vec<u8> = text.bytes().collect();
            let percept = enc.encode_window(&bytes);
            let mut rng = StdRng::seed_from_u64(0x4A11_u64);
            let _ = fc.forward(&percept, &mut rng);
            let thought = fc.nca.read_output();
            let (prims, _coh) = decoder.decode_phrase(&thought, 8, 4);
            crate::field_decoder::FieldDecoder::realize_ru(&prims)
        };
        let r1 = respond("истина и совесть");
        let r2 = respond("боль страдание холод");
        println!("[DIALOGUE] hear «истина и совесть»     → «{}»", r1);
        println!("[DIALOGUE] hear «боль страдание холод» → «{}»", r2);
        assert_ne!(
            r1, r2,
            "input-grounding: distinct inputs must yield distinct responses (she HEARS)"
        );
    }
}
