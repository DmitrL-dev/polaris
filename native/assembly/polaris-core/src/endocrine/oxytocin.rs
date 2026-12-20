//! Oxytocin (OT) — social bonding / peer trust weighting.
//!
//! Биологическая роль:
//!   - Hypothalamic paraventricular & supraoptic nuclei → release в blood
//!     + central projection.
//!   - Increases social affiliation, trust in conspecifics
//!     (Kosfeld et al., Nature 2005 — intranasal OT boosts trusting behaviour).
//!   - Modulates in-group vs out-group bias (De Dreu et al., Science 2010).
//!   - Long phasic τ (~minutes); peripheral half-life ~5 min, central effects
//!     longer (Leng & Sabatier, J Neuroendocrinol 2017).
//!   - Slow basal release tied to safety perception.
//!
//! Substrate analog:
//!   - `peer_trust_weight()` ∈ [0.5, 1.5] — multiplier на peer trust score
//!     в Merkle / sovereign handshake calculation. Substrate с higher OT
//!     даёт коллегам benefit of the doubt; low OT → defensive.
//!   - Rises при successful peer interaction (handshake, agreement).
//!   - Falls при peer betrayal (hostile response, coherence breach).
//!   - Tonic ~0.4 — slight pro-social default.
//!
//! ## Calibration sources
//!
//! • Kosfeld et al. 2005 — peak trust boost ~30 min after intranasal
//!   administration; sustained for ~1 h.
//! • Leng & Sabatier 2017 — peripheral t½ ≈ 5 min; central retention
//!   longer due to receptor binding.
//! • Substrate phasic τ калиброван на ~60 s — fast enough чтобы peer
//!   interactions внутри одной cognitive session оставляли след, slow
//!   enough чтобы single hostile exchange не разрушил всё trust building.

use serde::{Deserialize, Serialize};

use super::{clamp01, ema_relax, Neuromodulator};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Baseline tonic level. ~0.4 — substrate's default «mildly pro-social».
pub const OT_BASELINE: f32 = 0.4;

/// Phasic decay τ — ~60 s. Medium-slow — peer interactions имеют lingering
/// effect но don't dominate weeks-long state.
pub const OT_PHASIC_TAU_MS: f32 = 60_000.0;

/// Positive peer interaction → OT rise per unit interaction quality ∈ [0,1].
pub const OT_BOND_RISE: f32 = 0.2;

/// Negative peer interaction → OT dip per unit betrayal severity ∈ [0,1].
/// Asymmetric с bond: betrayal hits twice as hard as bonding raises.
/// Loss aversion analog — biological organisms remember betrayal longer.
pub const OT_BETRAYAL_DIP: f32 = 0.4;

/// Peer trust weight bounds — multiplier на peer trust score.
/// Low OT → 0.5× weight (skeptical); high OT → 1.5× weight (trusting).
pub const OT_TRUST_WEIGHT_MIN: f32 = 0.5;
pub const OT_TRUST_WEIGHT_MAX: f32 = 1.5;

// ─── Oxytocin state ──────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Oxytocin {
    /// Текущая концентрация в [0, 1].
    pub level: f32,

    /// Tonic baseline.
    pub baseline: f32,

    /// Cumulative bonding events (successful peer interactions).
    #[serde(default)]
    pub bonds_count: u64,

    /// Cumulative betrayal events (hostile / incoherent peer responses).
    #[serde(default)]
    pub betrayals_count: u64,
}

impl Default for Oxytocin {
    fn default() -> Self {
        Self {
            level: OT_BASELINE,
            baseline: OT_BASELINE,
            bonds_count: 0,
            betrayals_count: 0,
        }
    }
}

impl Oxytocin {
    pub fn new() -> Self {
        Self::default()
    }

    /// Peer trust weight ∈ [`OT_TRUST_WEIGHT_MIN`, `OT_TRUST_WEIGHT_MAX`].
    ///
    /// Используется в peer handshake / Merkle resonance calculations.
    /// `peer_score_adjusted = peer_score * oxytocin.peer_trust_weight()`.
    /// При level = 0.4 (baseline) weight ≈ 0.9 — near identity.
    pub fn peer_trust_weight(&self) -> f32 {
        OT_TRUST_WEIGHT_MIN + (OT_TRUST_WEIGHT_MAX - OT_TRUST_WEIGHT_MIN) * self.level
    }

    /// Регистрирует successful peer interaction (handshake, coherent
    /// reply, mutual agreement). `quality` ∈ [0, 1].
    pub fn register_bond(&mut self, quality: f32) {
        let q = clamp01(quality);
        self.level = clamp01(self.level + OT_BOND_RISE * q);
        if q > 0.0 {
            self.bonds_count = self.bonds_count.saturating_add(1);
        }
    }

    /// Регистрирует peer betrayal (hostile, incoherent, broken contract).
    /// `severity` ∈ [0, 1].
    pub fn register_betrayal(&mut self, severity: f32) {
        let s = clamp01(severity);
        self.level = clamp01(self.level - OT_BETRAYAL_DIP * s);
        if s > 0.0 {
            self.betrayals_count = self.betrayals_count.saturating_add(1);
        }
    }

    /// «Pro-social mode» — true if OT выше baseline + 0.1. Used by
    /// caller сайтами чтобы знать когда substrate готова к risk-taking
    /// collaboration (например volunteering computation, sharing memory).
    pub fn pro_social(&self) -> bool {
        self.level >= self.baseline + 0.1
    }
}

impl Neuromodulator for Oxytocin {
    fn level(&self) -> f32 {
        self.level
    }

    fn baseline(&self) -> f32 {
        self.baseline
    }

    fn tick(&mut self, dt_ms: f32) {
        self.level = clamp01(ema_relax(
            self.level,
            self.baseline,
            dt_ms,
            OT_PHASIC_TAU_MS,
        ));
    }

    fn stimulate(&mut self, amount: f32) {
        self.level = clamp01(self.level + amount);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ot_starts_at_baseline() {
        let ot = Oxytocin::new();
        assert!((ot.level() - OT_BASELINE).abs() < 1e-6);
    }

    #[test]
    fn bond_raises_level() {
        let mut ot = Oxytocin::new();
        let before = ot.level();
        ot.register_bond(0.8);
        assert!(ot.level() > before, "OT should rise after bond");
        assert_eq!(ot.bonds_count, 1);
    }

    #[test]
    fn betrayal_drops_level() {
        let mut ot = Oxytocin::new();
        let before = ot.level();
        ot.register_betrayal(0.5);
        assert!(ot.level() < before, "OT should drop after betrayal");
        assert_eq!(ot.betrayals_count, 1);
    }

    #[test]
    fn betrayal_hits_harder_than_bond() {
        let mut ot1 = Oxytocin::new();
        let mut ot2 = Oxytocin::new();
        ot1.register_bond(0.5);
        ot2.register_betrayal(0.5);
        let bond_delta = ot1.level() - OT_BASELINE;
        let betrayal_delta = OT_BASELINE - ot2.level();
        assert!(
            betrayal_delta > bond_delta,
            "Betrayal magnitude {} should exceed bond magnitude {} (loss-aversion analog)",
            betrayal_delta,
            bond_delta
        );
    }

    #[test]
    fn peer_trust_weight_monotonic() {
        let mut ot = Oxytocin::new();
        ot.level = 0.0;
        let w_low = ot.peer_trust_weight();
        ot.level = 1.0;
        let w_high = ot.peer_trust_weight();
        assert!(w_high > w_low);
        assert!((w_low - OT_TRUST_WEIGHT_MIN).abs() < 1e-6);
        assert!((w_high - OT_TRUST_WEIGHT_MAX).abs() < 1e-6);
    }

    #[test]
    fn tick_relaxes_to_baseline() {
        let mut ot = Oxytocin::new();
        ot.stimulate(0.3);
        let high = ot.level();
        assert!(high > ot.baseline());
        // 5τ ≈ 300 s = 3000 cycles at 100 ms.
        for _ in 0..3000 {
            ot.tick(100.0);
        }
        assert!(
            (ot.level() - ot.baseline()).abs() < 0.02,
            "OT should relax close to baseline after 5τ, got {}",
            ot.level()
        );
    }

    #[test]
    fn pro_social_activates_after_bonding() {
        let mut ot = Oxytocin::new();
        assert!(!ot.pro_social());
        ot.register_bond(1.0);
        assert!(
            ot.pro_social(),
            "Should become pro-social after strong bond"
        );
    }
}
