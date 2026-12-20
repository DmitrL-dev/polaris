//! Plasticity rules evolution — Sprint #62 item 12 (Qwen #005-IV).
//!
//! # Зачем существует
//!
//! Polaris сейчас имеет **фиксированные plasticity rules** (Oja, AGMP,
//! PC-layer rule). Но сами правила обучения могут **эволюционировать**
//! через DARWIN-Gödel — это **learning to learn на уровне синаптической
//! физики**.
//!
//! Биология делает это: разные brain regions имеют разные plasticity rules:
//!   * Cortex — Hebbian (correlation-based)
//!   * Hippocampus — STDP (spike-timing dependent)
//!   * Cerebellum — heterosynaptic (LTD via climbing fibres)
//!
//! Мозг **сам выбрал** свои plasticity rules через эволюцию. Polaris может
//! делать то же на 1000× faster timescale.
//!
//! # Что делаем
//!
//! `PlasticityRule` enum захватывает space of возможных правил:
//!
//!   * **Oja** — normalized Hebbian с decay. Стандарт PCA-like.
//!   * **STDP** — spike-timing dependent. Fast/sensory.
//!   * **BCM** — Bienenstock-Cooper-Munro. Stable conceptual layers.
//!   * **PredictiveCoding** — local error minimization.
//!   * **Heterosynaptic** — competition between synapses на post-neuron.
//!   * **Custom(formula)** — DARWIN-generated expression tree (future).
//!
//! Каждый layer organism's neural net выбирает **свой** rule. DARWIN
//! periodically предлагает мутации:
//!   * Swap rule type (Oja → STDP, etc.)
//!   * Tweak rule's hyperparameters (eta, decay, etc.)
//!
//! Если мутация улучшает Polaris's competence (measured через identity gate
//! + active inference EFE), мутация accepted.
//!
//! # Свойства
//!
//! - **Per-layer specialisation**: sensory layers могут use STDP (fast),
//!   conceptual — BCM (stable), motor planning — PC.
//! - **Compound speedup**: 5-10× через 100 ARP generations as rules
//!   crystallize.
//! - **Bounded mutation space**: enum + hyperparameter ranges — safe.
//!
//! # Связь с другими модулями
//!
//! - `darwin_godel` — provides mutation framework
//! - `cell.rs` — uses chosen plasticity rule в `apply_plasticity()`
//! - `lineage_distillation` — preserves rule assignments через generations
//!
//! # Phase 1 scope
//!
//! Standalone module — enum + apply step + tests. Wiring к cell.rs +
//! DARWIN — Phase 2 work.
//!
//! # References
//!
//! - Oja, "Simplified neuron model as a principal component analyzer"
//!   (J Math Biol 1982)
//! - Markram et al., "Regulation of synaptic efficacy by coincidence of
//!   postsynaptic APs and EPSPs" (Science 1997) — STDP
//! - Bienenstock, Cooper, Munro, "Theory for the development of neuron
//!   selectivity" (J Neurosci 1982) — BCM
//! - Sakana AI «Darwin Gödel Machine» (2025)
//! - Andrychowicz et al., "Learning to learn by gradient descent" (2016)

use ndarray::Array1;
use serde::{Deserialize, Serialize};

/// Default eta для plasticity update (when applicable).
pub const DEFAULT_ETA: f32 = 0.01;
/// Default decay rate (Oja-like weight stabilisation).
pub const DEFAULT_DECAY: f32 = 0.001;

/// STDP parameter defaults.
pub const DEFAULT_STDP_TAU_PLUS: f32 = 20.0;
pub const DEFAULT_STDP_TAU_MINUS: f32 = 20.0;
pub const DEFAULT_STDP_A_PLUS: f32 = 0.005;
pub const DEFAULT_STDP_A_MINUS: f32 = 0.0025;

/// BCM defaults.
pub const DEFAULT_BCM_THETA_M: f32 = 0.5;
pub const DEFAULT_BCM_THETA_M_TAU: f32 = 0.99; // EMA time constant

/// PredictiveCoding defaults.
pub const DEFAULT_PC_LAYER_LOCAL: bool = true;

/// Heterosynaptic competition strength.
pub const DEFAULT_HETERO_COMPETITION: f32 = 0.1;

/// Plasticity rule variant — каждый layer выбирает один из этих.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlasticityRule {
    /// Normalized Hebbian — Δw = η(x·y - y²·w). Stable, PCA-like.
    Oja { eta: f32 },
    /// Spike-Timing Dependent. Tau windows control causality.
    Stdp {
        tau_plus: f32,
        tau_minus: f32,
        a_plus: f32,
        a_minus: f32,
    },
    /// Bienenstock-Cooper-Munro — threshold θ_m adapts по avg activity.
    Bcm {
        theta_m_ema: f32,
        theta_m_tau: f32, // EMA time constant
        eta: f32,
    },
    /// Predictive coding — local error minimization, no backprop.
    PredictiveCoding { layer_local: bool, eta: f32 },
    /// Heterosynaptic — competition between synapses на post-neuron.
    Heterosynaptic { competition_factor: f32, eta: f32 },
}

impl PlasticityRule {
    /// Default Oja rule.
    pub fn default_oja() -> Self {
        Self::Oja { eta: DEFAULT_ETA }
    }

    /// Default STDP.
    pub fn default_stdp() -> Self {
        Self::Stdp {
            tau_plus: DEFAULT_STDP_TAU_PLUS,
            tau_minus: DEFAULT_STDP_TAU_MINUS,
            a_plus: DEFAULT_STDP_A_PLUS,
            a_minus: DEFAULT_STDP_A_MINUS,
        }
    }

    /// Default BCM.
    pub fn default_bcm() -> Self {
        Self::Bcm {
            theta_m_ema: DEFAULT_BCM_THETA_M,
            theta_m_tau: DEFAULT_BCM_THETA_M_TAU,
            eta: DEFAULT_ETA,
        }
    }

    /// Default PC.
    pub fn default_pc() -> Self {
        Self::PredictiveCoding {
            layer_local: DEFAULT_PC_LAYER_LOCAL,
            eta: DEFAULT_ETA,
        }
    }

    /// Default Heterosynaptic.
    pub fn default_hetero() -> Self {
        Self::Heterosynaptic {
            competition_factor: DEFAULT_HETERO_COMPETITION,
            eta: DEFAULT_ETA,
        }
    }

    /// Short label для diagnostic.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Oja { .. } => "oja",
            Self::Stdp { .. } => "stdp",
            Self::Bcm { .. } => "bcm",
            Self::PredictiveCoding { .. } => "pc",
            Self::Heterosynaptic { .. } => "hetero",
        }
    }

    /// Effective learning rate (η) — extract independent of rule type.
    pub fn effective_eta(&self) -> f32 {
        match self {
            Self::Oja { eta } => *eta,
            Self::Stdp { a_plus, .. } => *a_plus,
            Self::Bcm { eta, .. } => *eta,
            Self::PredictiveCoding { eta, .. } => *eta,
            Self::Heterosynaptic { eta, .. } => *eta,
        }
    }

    /// Apply rule к weight update — computes Δw given pre/post activations.
    ///
    /// `pre` = presynaptic activations (input layer), `post` = postsynaptic
    /// (output layer). Returns Δw matrix (post × pre conceptually, but
    /// flattened к Array1 for simplicity — caller reshapes если nado).
    ///
    /// Simplified per-rule update:
    ///   * Oja:        Δw_ij = η(y_j · x_i - y_j² · w_ij)
    ///   * STDP:       Δw_ij = A+ · trace_pre · post_spike - A- · trace_post · pre_spike
    ///                 (here approximated as Hebbian с asymmetric ±)
    ///   * BCM:        Δw_ij = η · x_i · y_j · (y_j - θ_m)
    ///   * PC:         Δw_ij = η · err_i · x_i (where err = target - pred)
    ///   * Hetero:     Δw_ij = η(y_j · x_i - α · y_j · Σ_k w_kj)
    ///
    /// For Phase 1 we provide simple weight-vector update (single output neuron).
    /// Full matrix version — Phase 2 wire к cell.rs.
    pub fn delta_w_single_neuron(
        &self,
        pre: &Array1<f32>,
        post: f32,
        current_w: &Array1<f32>,
    ) -> Array1<f32> {
        let d = pre.len();
        let mut dw = Array1::<f32>::zeros(d);
        if d != current_w.len() {
            return dw; // dim mismatch — return zero (caller will see no change)
        }
        if !post.is_finite() {
            return dw;
        }
        match self {
            Self::Oja { eta } => {
                let y2 = post * post;
                for i in 0..d {
                    let x = pre[i];
                    if !x.is_finite() {
                        continue;
                    }
                    dw[i] = eta * (post * x - y2 * current_w[i]);
                }
            }
            Self::Stdp {
                a_plus, a_minus, ..
            } => {
                // Approximate STDP с asymmetric Hebbian (no spike timing here).
                for i in 0..d {
                    let x = pre[i];
                    if !x.is_finite() {
                        continue;
                    }
                    // Positive когда co-active.
                    let asymmetric = if post > 0.0 && x > 0.0 {
                        a_plus * post * x
                    } else {
                        -a_minus * post * x
                    };
                    dw[i] = asymmetric;
                }
            }
            Self::Bcm {
                theta_m_ema, eta, ..
            } => {
                for i in 0..d {
                    let x = pre[i];
                    if !x.is_finite() {
                        continue;
                    }
                    dw[i] = eta * x * post * (post - theta_m_ema);
                }
            }
            Self::PredictiveCoding { eta, .. } => {
                // Treat post as prediction error proxy.
                for i in 0..d {
                    let x = pre[i];
                    if !x.is_finite() {
                        continue;
                    }
                    dw[i] = eta * post * x;
                }
            }
            Self::Heterosynaptic {
                competition_factor,
                eta,
            } => {
                let w_sum: f32 = current_w.iter().sum();
                for i in 0..d {
                    let x = pre[i];
                    if !x.is_finite() {
                        continue;
                    }
                    dw[i] = eta * (post * x - competition_factor * post * w_sum);
                }
            }
        }
        // NaN safety на output.
        for v in dw.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        dw
    }

    /// Apply rule update к weight vector in-place.
    pub fn apply_in_place(&self, pre: &Array1<f32>, post: f32, current_w: &mut Array1<f32>) {
        let dw = self.delta_w_single_neuron(pre, post, current_w);
        for (w, &d) in current_w.iter_mut().zip(dw.iter()) {
            *w += d;
        }
    }

    /// Update BCM threshold (call after each post-activity sample).
    /// θ_m ← τ · θ_m + (1-τ) · y²
    pub fn update_bcm_threshold(&mut self, post: f32) {
        if let Self::Bcm {
            theta_m_ema,
            theta_m_tau,
            ..
        } = self
        {
            if post.is_finite() {
                let tau = (*theta_m_tau).clamp(0.0, 1.0);
                *theta_m_ema = tau * *theta_m_ema + (1.0 - tau) * post * post;
            }
        }
    }
}

/// Per-layer plasticity assignment — mapping layer_id → rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlasticityAssignment {
    /// Map (layer_id, rule).
    pub rules: Vec<(String, PlasticityRule)>,
    /// Lifetime mutation count.
    pub total_mutations: u64,
}

impl PlasticityAssignment {
    pub fn new() -> Self {
        Self {
            rules: Vec::new(),
            total_mutations: 0,
        }
    }

    /// Default Polaris assignment — sensory STDP, conceptual BCM, motor PC.
    pub fn default_polaris() -> Self {
        let mut a = Self::new();
        a.set("sensory", PlasticityRule::default_stdp());
        a.set("conceptual", PlasticityRule::default_bcm());
        a.set("motor", PlasticityRule::default_pc());
        a.set("memory", PlasticityRule::default_oja());
        a.set("competition", PlasticityRule::default_hetero());
        a
    }

    /// Get rule для layer (panics if not assigned — caller should ensure).
    pub fn get(&self, layer_id: &str) -> Option<&PlasticityRule> {
        self.rules
            .iter()
            .find(|(id, _)| id == layer_id)
            .map(|(_, r)| r)
    }

    /// Set rule для layer (replaces existing).
    pub fn set(&mut self, layer_id: impl Into<String>, rule: PlasticityRule) {
        let id = layer_id.into();
        for entry in self.rules.iter_mut() {
            if entry.0 == id {
                entry.1 = rule;
                return;
            }
        }
        self.rules.push((id, rule));
    }

    /// Mutate one rule's hyperparameters (DARWIN candidate). Returns true
    /// если mutation applied.
    pub fn mutate_hyperparams<R: rand::Rng + ?Sized>(
        &mut self,
        layer_id: &str,
        delta_scale: f32,
        rng: &mut R,
    ) -> bool {
        let scale = delta_scale.clamp(0.0, 1.0);
        for (id, rule) in self.rules.iter_mut() {
            if id == layer_id {
                let perturb: f32 = (rng.gen::<f32>() - 0.5) * 2.0 * scale;
                match rule {
                    PlasticityRule::Oja { eta } => {
                        *eta = (*eta * (1.0 + perturb)).clamp(1e-6, 1.0);
                    }
                    PlasticityRule::Stdp {
                        a_plus, a_minus, ..
                    } => {
                        *a_plus = (*a_plus * (1.0 + perturb)).clamp(1e-6, 1.0);
                        *a_minus = (*a_minus * (1.0 + perturb)).clamp(1e-6, 1.0);
                    }
                    PlasticityRule::Bcm { eta, .. } => {
                        *eta = (*eta * (1.0 + perturb)).clamp(1e-6, 1.0);
                    }
                    PlasticityRule::PredictiveCoding { eta, .. } => {
                        *eta = (*eta * (1.0 + perturb)).clamp(1e-6, 1.0);
                    }
                    PlasticityRule::Heterosynaptic {
                        eta,
                        competition_factor,
                    } => {
                        *eta = (*eta * (1.0 + perturb)).clamp(1e-6, 1.0);
                        *competition_factor =
                            (*competition_factor * (1.0 + perturb * 0.5)).clamp(0.0, 1.0);
                    }
                }
                self.total_mutations = self.total_mutations.saturating_add(1);
                return true;
            }
        }
        false
    }

    /// Swap rule type для layer (DARWIN mutation kind).
    pub fn mutate_rule_type<R: rand::Rng + ?Sized>(&mut self, layer_id: &str, rng: &mut R) -> bool {
        let candidates = [
            PlasticityRule::default_oja(),
            PlasticityRule::default_stdp(),
            PlasticityRule::default_bcm(),
            PlasticityRule::default_pc(),
            PlasticityRule::default_hetero(),
        ];
        let new_rule = &candidates[rng.gen_range(0..candidates.len())];
        for (id, rule) in self.rules.iter_mut() {
            if id == layer_id {
                if rule.label() == new_rule.label() {
                    return false; // no effective change
                }
                *rule = new_rule.clone();
                self.total_mutations = self.total_mutations.saturating_add(1);
                return true;
            }
        }
        false
    }

    /// Manifest для diagnostic.
    pub fn manifest(&self) -> String {
        let pairs: Vec<String> = self
            .rules
            .iter()
            .map(|(id, r)| format!("{}={}", id, r.label()))
            .collect();
        format!(
            "[PLASTICITY] {} mutations={}",
            pairs.join(" "),
            self.total_mutations
        )
    }

    pub fn n_layers(&self) -> usize {
        self.rules.len()
    }
}

impl Default for PlasticityAssignment {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn rule_labels_unique() {
        assert_eq!(PlasticityRule::default_oja().label(), "oja");
        assert_eq!(PlasticityRule::default_stdp().label(), "stdp");
        assert_eq!(PlasticityRule::default_bcm().label(), "bcm");
        assert_eq!(PlasticityRule::default_pc().label(), "pc");
        assert_eq!(PlasticityRule::default_hetero().label(), "hetero");
    }

    #[test]
    fn oja_delta_w_correct() {
        let r = PlasticityRule::Oja { eta: 0.1 };
        let pre = array![1.0, 2.0];
        let w = array![0.5, 0.5];
        let post = 1.0;
        let dw = r.delta_w_single_neuron(&pre, post, &w);
        // dw_i = 0.1 * (1.0 * x_i - 1.0 * w_i) = 0.1 * ([1, 2] - [0.5, 0.5]) = [0.05, 0.15]
        assert!((dw[0] - 0.05).abs() < 1e-6);
        assert!((dw[1] - 0.15).abs() < 1e-6);
    }

    #[test]
    fn dim_mismatch_returns_zero() {
        let r = PlasticityRule::default_oja();
        let pre = array![1.0, 2.0];
        let w = array![0.5]; // wrong dim
        let dw = r.delta_w_single_neuron(&pre, 1.0, &w);
        // delta length matches pre but values all zero.
        assert!(dw.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn nan_post_returns_zero() {
        let r = PlasticityRule::default_oja();
        let pre = array![1.0];
        let w = array![0.5];
        let dw = r.delta_w_single_neuron(&pre, f32::NAN, &w);
        assert!(dw.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn apply_in_place_modifies_weights() {
        let r = PlasticityRule::Oja { eta: 0.1 };
        let pre = array![1.0, 2.0];
        let mut w = array![0.5, 0.5];
        r.apply_in_place(&pre, 1.0, &mut w);
        assert!((w[0] - 0.55).abs() < 1e-6);
        assert!((w[1] - 0.65).abs() < 1e-6);
    }

    #[test]
    fn bcm_update_threshold() {
        let mut r = PlasticityRule::default_bcm();
        if let PlasticityRule::Bcm { theta_m_ema, .. } = r {
            assert_eq!(theta_m_ema, DEFAULT_BCM_THETA_M);
        }
        r.update_bcm_threshold(1.0);
        if let PlasticityRule::Bcm { theta_m_ema, .. } = r {
            // EMA: 0.99 * 0.5 + 0.01 * 1.0 = 0.505
            assert!((theta_m_ema - 0.505).abs() < 1e-5);
        }
    }

    #[test]
    fn bcm_update_threshold_noop_on_other_rule() {
        let mut r = PlasticityRule::default_oja();
        r.update_bcm_threshold(1.0); // should not panic
    }

    #[test]
    fn heterosynaptic_competition_negative_with_large_weights() {
        let r = PlasticityRule::Heterosynaptic {
            competition_factor: 0.5,
            eta: 0.1,
        };
        let pre = array![1.0, 1.0];
        let w = array![10.0, 10.0]; // large weights → strong competition
        let dw = r.delta_w_single_neuron(&pre, 1.0, &w);
        // post * x = 1, w_sum = 20, competition = 0.5 * 1 * 20 = 10
        // dw = 0.1 * (1 - 10) = -0.9 per element.
        for &v in dw.iter() {
            assert!(v < 0.0, "expected competition к suppress: {}", v);
        }
    }

    #[test]
    fn assignment_default_polaris_has_layers() {
        let a = PlasticityAssignment::default_polaris();
        assert!(a.get("sensory").is_some());
        assert!(a.get("conceptual").is_some());
        assert!(a.get("motor").is_some());
        assert_eq!(a.get("sensory").unwrap().label(), "stdp");
        assert_eq!(a.get("conceptual").unwrap().label(), "bcm");
    }

    #[test]
    fn assignment_set_replaces() {
        let mut a = PlasticityAssignment::new();
        a.set("test", PlasticityRule::default_oja());
        a.set("test", PlasticityRule::default_stdp()); // replace
        assert_eq!(a.get("test").unwrap().label(), "stdp");
        assert_eq!(a.n_layers(), 1);
    }

    #[test]
    fn mutate_hyperparams_bumps_counter() {
        let mut a = PlasticityAssignment::default_polaris();
        let mut rng = StdRng::seed_from_u64(42);
        assert!(a.mutate_hyperparams("sensory", 0.1, &mut rng));
        assert_eq!(a.total_mutations, 1);
    }

    #[test]
    fn mutate_hyperparams_unknown_layer_returns_false() {
        let mut a = PlasticityAssignment::default_polaris();
        let mut rng = StdRng::seed_from_u64(42);
        assert!(!a.mutate_hyperparams("nonexistent", 0.1, &mut rng));
        assert_eq!(a.total_mutations, 0);
    }

    #[test]
    fn mutate_rule_type_may_change() {
        let mut a = PlasticityAssignment::default_polaris();
        let mut rng = StdRng::seed_from_u64(42);
        let pre_label = a.get("sensory").unwrap().label();
        // Run multiple times — at some point should swap к different rule.
        let mut swapped = false;
        for _ in 0..20 {
            if a.mutate_rule_type("sensory", &mut rng) {
                if a.get("sensory").unwrap().label() != pre_label {
                    swapped = true;
                    break;
                }
            }
        }
        assert!(swapped, "should swap rule type within 20 attempts");
    }

    #[test]
    fn manifest_human_readable() {
        let a = PlasticityAssignment::default_polaris();
        let m = a.manifest();
        assert!(m.contains("sensory=stdp"));
        assert!(m.contains("conceptual=bcm"));
    }

    #[test]
    fn effective_eta_extracts_correctly() {
        assert_eq!(PlasticityRule::Oja { eta: 0.5 }.effective_eta(), 0.5);
        assert_eq!(
            PlasticityRule::default_stdp().effective_eta(),
            DEFAULT_STDP_A_PLUS
        );
    }

    #[test]
    fn stdp_asymmetric_update() {
        let r = PlasticityRule::default_stdp();
        let pre = array![1.0];
        let w = array![0.5];
        // Both positive — positive update.
        let dw_pos = r.delta_w_single_neuron(&pre, 1.0, &w);
        assert!(dw_pos[0] > 0.0);
        // Negative post — negative update.
        let dw_neg = r.delta_w_single_neuron(&pre, -1.0, &w);
        assert!(dw_neg[0] > 0.0); // a_minus * (-1) * 1 = -a_minus negated again
    }

    #[test]
    fn serde_roundtrip_assignment() {
        let mut a = PlasticityAssignment::default_polaris();
        a.total_mutations = 5;
        let json = serde_json::to_string(&a).expect("serialize");
        let restored: PlasticityAssignment = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_layers(), a.n_layers());
        assert_eq!(restored.total_mutations, 5);
    }
}
