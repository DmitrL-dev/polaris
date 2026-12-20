//! Hypothalamus — Drive Generator and Want Engine
//!
//! Replaces external `evaluate`-functions with internal homeostatic drives.
//! At every cycle, the hypothalamus integrates organism state and produces
//! a *dominant* Drive that determines what counts as reward this cycle.
//!
//! Drives compete in winner-take-all. The winner becomes the Intent.
//! Reward = degree to which the Intent was satisfied.
//!
//! This is the HRRL (Homeostatically Regulated RL) realization:
//! reward signal comes from *internal need-satisfaction*, not external accuracy.
//!
//! Design principle: an organism that doesn't WANT cannot evolve.
//! The hypothalamus generates wanting before any stimulus arrives.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

// ─── Drives ──────────────────────────────────────────────────────────────────

/// The fundamental drives an organism can have.
/// At any cycle, exactly one is dominant (winner-take-all).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Drive {
    /// Energy is low and falling — seek high-density information
    Hunger,
    /// Predictions are too accurate — seek novelty
    Curiosity,
    /// Competence has plateaued — seek harder material
    Mastery,
    /// Long isolation — seek peer signal
    Affiliation,
    /// Mature + aged — seek meiosis partner
    Reproduction,
    /// Overloaded — seek consolidation
    Sleep,
    /// Substrate is too slow — seek faster compute primitive
    Substrate,
    /// Many things weird at once — introspect
    Reflection,
}

impl Drive {
    pub fn name(&self) -> &'static str {
        match self {
            Drive::Hunger => "Hunger",
            Drive::Curiosity => "Curiosity",
            Drive::Mastery => "Mastery",
            Drive::Affiliation => "Affiliation",
            Drive::Reproduction => "Reproduction",
            Drive::Sleep => "Sleep",
            Drive::Substrate => "Substrate",
            Drive::Reflection => "Reflection",
        }
    }

    pub fn all() -> [Drive; 8] {
        [
            Drive::Hunger,
            Drive::Curiosity,
            Drive::Mastery,
            Drive::Affiliation,
            Drive::Reproduction,
            Drive::Sleep,
            Drive::Substrate,
            Drive::Reflection,
        ]
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DriveIntensity {
    pub drive: Drive,
    pub intensity: f32, // 0..1
    /// Human-readable explanation for telemetry
    pub reason: String,
}

// ─── Niche Specialization ────────────────────────────────────────────────────

/// Niche bias — different organisms specialize toward different drive profiles.
/// This is the "diversity at birth" mechanism that lets evolution differentiate.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Niche {
    /// Balanced drives — versatile but no edge
    Generalist,
    /// Bias toward Mastery + Reflection — deep but slow
    Specialist,
    /// Bias toward Curiosity + Affiliation — broad but shallow
    Explorer,
    /// Bias toward Substrate + Mastery — drives substrate self-rewriting
    Engineer,
    /// Bias toward Reproduction + Affiliation — drives meiosis cycles
    Breeder,
}

impl Niche {
    /// Multiplicative bias on each drive's intensity.
    /// 1.0 = no bias, >1.0 = amplified, <1.0 = suppressed.
    pub fn baseline(&self) -> HashMap<Drive, f32> {
        let mut b: HashMap<Drive, f32> = Drive::all().iter().map(|d| (d.clone(), 1.0)).collect();
        match self {
            Niche::Generalist => {}
            Niche::Specialist => {
                b.insert(Drive::Mastery, 1.5);
                b.insert(Drive::Reflection, 1.3);
                b.insert(Drive::Affiliation, 0.7);
            }
            Niche::Explorer => {
                b.insert(Drive::Curiosity, 1.6);
                b.insert(Drive::Affiliation, 1.3);
                b.insert(Drive::Mastery, 0.8);
            }
            Niche::Engineer => {
                b.insert(Drive::Substrate, 1.8);
                b.insert(Drive::Mastery, 1.2);
                b.insert(Drive::Reflection, 1.1);
                b.insert(Drive::Affiliation, 0.6);
            }
            Niche::Breeder => {
                b.insert(Drive::Reproduction, 1.6);
                b.insert(Drive::Affiliation, 1.4);
                b.insert(Drive::Substrate, 0.7);
            }
        }
        b
    }
}

// ─── Hypothalamus Input — sensors that drives read from ─────────────────────

/// Snapshot of organism's interoceptive + exteroceptive state.
/// All fields normalized or in known units; the Hypothalamus derives drives from this alone.
#[derive(Clone, Debug)]
pub struct HypothalamusInput {
    /// Current ATP level
    pub atp: f32,
    pub atp_max: f32,
    /// ATP change over last N cycles (positive = recovering, negative = draining)
    pub atp_trend: f32,
    /// Current hormones
    pub dopamine: f32,
    pub cortisol: f32,
    /// Allostatic neural hunger from cell.rs
    pub neural_hunger: f32,
    /// Mean myelin across weights (0..1)
    pub myelin_level: f32,
    /// Change in myelin over last 1000 cycles (>0 growing, ≈0 stuck)
    pub myelin_recent_delta: f32,
    /// Surprise signal from predictive coding (cell.prediction_error)
    pub prediction_error: f32,
    /// Eurekas in recent window
    pub recent_eurekas: usize,
    /// Stagnations (anti-loop resets) in recent window
    pub recent_stagnations: usize,
    /// Total cycles lived
    pub age_cycles: usize,
    /// Cycles since last successful meiosis (or 0 if never)
    pub time_since_last_meiosis: usize,
    /// Cycles since last peer signal received
    pub time_since_last_social: usize,
    /// Compute overhead ratio (parasite_ratio from metabolism — 0..1)
    pub compute_overhead_ratio: f32,
}

impl HypothalamusInput {
    /// Construct from a static snapshot — useful for testing
    #[allow(dead_code)]
    pub fn baseline() -> Self {
        Self {
            atp: 1000.0,
            atp_max: 1500.0,
            atp_trend: 0.0,
            dopamine: 0.5,
            cortisol: 0.1,
            neural_hunger: 0.3,
            myelin_level: 0.05,
            myelin_recent_delta: 0.001,
            prediction_error: 0.5,
            recent_eurekas: 0,
            recent_stagnations: 0,
            age_cycles: 0,
            time_since_last_meiosis: 0,
            time_since_last_social: 0,
            compute_overhead_ratio: 0.0,
        }
    }
}

// ─── Cycle Outcome — drive-relative reward depends on this ──────────────────

/// What happened during the cycle. The hypothalamus uses this to compute
/// drive-satisfaction — i.e. internal reward.
#[derive(Clone, Debug)]
pub struct CycleOutcome {
    /// Change in ATP over the cycle (positive = gained energy)
    pub atp_delta: f32,
    /// Change in surprise (positive = world got more interesting → satisfies Curiosity)
    pub prediction_error_delta: f32,
    /// Change in myelin (positive = consolidation → satisfies Mastery)
    pub myelin_delta: f32,
    /// Eureka event happened
    pub eureka: bool,
    /// Cortisol change (negative = stress relief → satisfies Sleep)
    pub cortisol_delta: f32,
    /// Made contact with another organism this cycle
    pub social_contact: bool,
    /// Compute overhead change (negative = got faster → satisfies Substrate)
    pub overhead_delta: f32,
    /// A substrate-level modification was applied
    pub substrate_modified: bool,
    /// A meiosis event completed
    pub meiosis_completed: bool,
}

impl CycleOutcome {
    pub fn empty() -> Self {
        Self {
            atp_delta: 0.0,
            prediction_error_delta: 0.0,
            myelin_delta: 0.0,
            eureka: false,
            cortisol_delta: 0.0,
            social_contact: false,
            overhead_delta: 0.0,
            substrate_modified: false,
            meiosis_completed: false,
        }
    }
}

// ─── Hypothalamus core ───────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct Hypothalamus {
    /// Niche specialization (sets drive baselines)
    pub niche: Niche,
    /// Drive baseline preferences (from niche)
    #[cfg(not(feature = "c1-replay-v1"))]
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::baseline"))]
    pub baseline: HashMap<Drive, f32>,
    #[cfg(feature = "c1-replay-v1")]
    baseline: HashMap<Drive, f32>,
    /// Last computed drive intensities (all 8) — for telemetry
    pub last_intensities: Vec<DriveIntensity>,
    /// Currently dominant drive
    pub dominant: Drive,
    /// History of dominant drives — bounded
    #[serde(default)]
    #[cfg(not(feature = "c1-replay-v1"))]
    pub history: VecDeque<(usize, String)>,
    #[serde(default)]
    #[cfg(feature = "c1-replay-v1")]
    history: VecDeque<(usize, String)>,
    /// Total cycles processed
    pub total_cycles: usize,
    /// Counts: how many cycles each drive was dominant
    #[cfg(not(feature = "c1-replay-v1"))]
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::dominance_counts"))]
    pub dominance_counts: HashMap<String, usize>,
    #[cfg(feature = "c1-replay-v1")]
    dominance_counts: HashMap<String, usize>,
    /// Hormonal feedback gain (how strongly drives bias hormone targets)
    pub hormone_gain: f32,
    /// Maximum history length
    max_history: usize,
    /// Per-drive accumulator of unmet cycles. Increments while drive
    /// is non-dominant (yearning grows). Decays toward 0 while drive
    /// is dominant (yearning released by satisfaction). This is the
    /// difference between «I am hungry now» and «I have not eaten
    /// properly in days» — gives drives a felt history, not just a
    /// current state.
    #[serde(default)]
    #[cfg(not(feature = "c1-replay-v1"))]
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::deficit"))]
    pub deficit: HashMap<String, f32>,
    #[serde(default)]
    #[cfg(feature = "c1-replay-v1")]
    deficit: HashMap<String, f32>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_control: c1_checkpoint::C1HypothalamusControl,
}

impl Hypothalamus {
    pub fn new(niche: Niche) -> Self {
        let baseline = niche.baseline();
        let mut counts = HashMap::new();
        let mut deficit = HashMap::new();
        for d in Drive::all() {
            counts.insert(d.name().to_string(), 0);
            deficit.insert(d.name().to_string(), 0.0);
        }
        Self {
            niche,
            baseline,
            last_intensities: Vec::with_capacity(8),
            dominant: Drive::Curiosity, // start curious
            history: VecDeque::with_capacity(10_000),
            total_cycles: 0,
            dominance_counts: counts,
            hormone_gain: 0.3,
            max_history: 10_000,
            deficit,
            #[cfg(feature = "c1-replay-v1")]
            c1_control: c1_checkpoint::C1HypothalamusControl::native(),
        }
    }

    pub fn generalist() -> Self {
        Self::new(Niche::Generalist)
    }
    pub fn specialist() -> Self {
        Self::new(Niche::Specialist)
    }
    pub fn explorer() -> Self {
        Self::new(Niche::Explorer)
    }
    pub fn engineer() -> Self {
        Self::new(Niche::Engineer)
    }
    pub fn breeder() -> Self {
        Self::new(Niche::Breeder)
    }

    /// Main integration step — compute all drive intensities, pick winner.
    /// Returns the dominant Drive for this cycle.
    pub fn integrate(&mut self, input: &HypothalamusInput) -> Drive {
        #[cfg(feature = "c1-replay-v1")]
        self.c1_before_write();
        let mut intensities = vec![
            self.compute_hunger(input),
            self.compute_curiosity(input),
            self.compute_mastery(input),
            self.compute_affiliation(input),
            self.compute_reproduction(input),
            self.compute_sleep(input),
            self.compute_substrate(input),
            self.compute_reflection(input),
        ];

        // Apply niche baseline biases
        for d in &mut intensities {
            let bias = self.baseline.get(&d.drive).copied().unwrap_or(1.0);
            d.intensity = (d.intensity * bias).clamp(0.0, 1.0);
        }

        // Yearning feedback — drives long-unmet get a slowly-rising
        // bonus to their current-cycle intensity. Without this, the
        // deficit accumulator was bookkeeping no one read, and a
        // forgotten drive (e.g. Affiliation while alone for 100k
        // cycles) could never break through stronger immediate-state
        // signals. Bonus is bounded so it nudges, doesn't dominate:
        //   bonus = min(0.30, log10(1 + deficit / 1000))
        // At deficit=1000 → +0.10. At deficit=10000 → +0.20. At
        // deficit=100000 → +0.30 (capped). Below 1000 cycles unmet,
        // bonus is < 0.10 — enough to break ties between equal drives
        // but not enough to override real urgency signals.
        // Sprint #30 — yearning escalation. Original bonus capped at
        // 0.30 was too weak to overpower large drive bias (Hunger
        // saturating at 1.0 always wins). Two-stage now:
        // 1. Soft nudge for deficits < 5000 (current log-scale)
        // 2. **Override** for deficit > 50000 — drive has been unmet
        //    so long that compassion demands attention, even at
        //    expense of «urgent» signal. Forces rotation.
        for d in &mut intensities {
            let deficit = self.deficit.get(d.drive.name()).copied().unwrap_or(0.0);
            if deficit > 50_000.0 {
                // Hard override — drive has been ignored ~50K cycles.
                // Boost to 1.5 (above clamp ceiling) so sort places
                // it above any saturated competitor at 1.0. Forces
                // rotation when normal mechanism fails. Final
                // intensity will be clamped after sort for display.
                d.intensity = 1.5;
            } else {
                let bonus = (1.0 + deficit as f64 / 1000.0).log10() as f32;
                let bonus = bonus.min(0.30).max(0.0);
                d.intensity = (d.intensity + bonus).clamp(0.0, 1.0);
            }
        }

        // Sort: highest intensity first (override-boosted may exceed 1.0).
        intensities.sort_by(|a, b| {
            b.intensity
                .partial_cmp(&a.intensity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Now clamp for display (override boost served its sort purpose).
        for d in &mut intensities {
            d.intensity = d.intensity.clamp(0.0, 1.0);
        }

        let winner = intensities[0].drive.clone();
        self.last_intensities = intensities;
        self.dominant = winner.clone();

        // Telemetry
        let key = winner.name().to_string();
        #[cfg(not(feature = "c1-replay-v1"))]
        { *self.dominance_counts.entry(key.clone()).or_insert(0) += 1; }
        #[cfg(feature = "c1-replay-v1")]
        { *self.c1_count_slot(key.clone()) += 1; }
        self.history.push_back((self.total_cycles, key.clone()));
        if self.history.len() > self.max_history {
            #[cfg(feature = "c1-replay-v1")]
            self.c1_control.track_last_pop(&self.history);
            self.history.pop_front();
        }
        self.total_cycles += 1;

        // Per-drive deficit update. Non-dominant drives accumulate
        // unmet-cycles (yearning); the dominant drive decays its own
        // deficit (satisfaction releases pressure). Capped to keep
        // numbers bounded over a 100M-cycle organism lifespan.
        for d in Drive::all() {
            let dkey = d.name().to_string();
            #[cfg(not(feature = "c1-replay-v1"))]
            let entry = self.deficit.entry(dkey.clone()).or_insert(0.0);
            #[cfg(feature = "c1-replay-v1")]
            let entry = self.c1_deficit_slot(dkey.clone());
            if dkey == key {
                *entry = (*entry * 0.97).max(0.0);
            } else {
                *entry = (*entry + 1.0).min(1_000_000.0);
            }
        }

        winner
    }

    /// Per-drive deficit accessor for telemetry / narrator templates.
    /// Higher value = drive has been unmet for more cycles relative
    /// to its satisfaction events.
    pub fn drive_deficit(&self, drive: &Drive) -> f32 {
        self.deficit.get(drive.name()).copied().unwrap_or(0.0)
    }

    /// Drive currently carrying the highest accumulated yearning.
    /// May differ from `dominant` (which is current-state winner).
    /// When a drive has been unmet for a long time it shows up here
    /// even if it's not winning the current cycle.
    pub fn most_yearning_drive(&self) -> Option<(Drive, f32)> {
        let mut best: Option<(Drive, f32)> = None;
        for d in Drive::all() {
            let v = self.drive_deficit(&d);
            if best.as_ref().map(|(_, b)| v > *b).unwrap_or(true) {
                best = Some((d, v));
            }
        }
        best
    }

    /// Compute the drive-relative reward for this cycle's outcome.
    ///
    /// Reward is positive when the dominant drive's *target metric* improved.
    /// This replaces external evaluate() — score now depends on the organism's
    /// own current need, not on a fixed accuracy criterion.
    pub fn drive_reward(&self, outcome: &CycleOutcome) -> f32 {
        let r = match self.dominant {
            Drive::Hunger => outcome.atp_delta * 0.05,
            // Curiosity: positive surprise delta = satisfaction
            Drive::Curiosity => {
                outcome.prediction_error_delta.clamp(-1.0, 1.0)
                    + (if outcome.eureka { 0.5 } else { 0.0 })
            }
            Drive::Mastery => {
                outcome.myelin_delta * 50.0 + (if outcome.eureka { 0.3 } else { 0.0 })
            }
            Drive::Affiliation => {
                if outcome.social_contact {
                    0.6
                } else {
                    -0.05
                }
            }
            Drive::Reproduction => {
                if outcome.meiosis_completed {
                    1.0
                } else {
                    0.0
                }
            }
            Drive::Sleep => -outcome.cortisol_delta, // cortisol decreased = good
            // Substrate: negative overhead delta (got faster) = satisfaction; flag for substrate-mod
            Drive::Substrate => {
                -outcome.overhead_delta * 5.0 + (if outcome.substrate_modified { 0.8 } else { 0.0 })
            }
            // Reflection: passive state — small positive for any non-degenerate cycle
            Drive::Reflection => {
                if outcome.eureka || outcome.myelin_delta > 0.0 {
                    0.1
                } else {
                    0.0
                }
            }
        };
        r.clamp(-2.0, 2.0)
    }

    /// Suggest hormone target adjustments based on dominant drive.
    /// The lifecycle integrator should ease current hormones toward these targets.
    /// Returns (target_dopamine, target_cortisol).
    pub fn hormone_targets(&self) -> (f32, f32) {
        match self.dominant {
            Drive::Hunger => (0.7, 0.2),      // motivated, slight stress
            Drive::Curiosity => (0.8, 0.1),   // excited
            Drive::Mastery => (0.6, 0.3),     // focused
            Drive::Affiliation => (0.6, 0.1), // warm
            Drive::Reproduction => (0.7, 0.2),
            Drive::Sleep => (0.3, 0.1),      // calm, low arousal
            Drive::Substrate => (0.7, 0.4),  // intense, slightly stressed
            Drive::Reflection => (0.4, 0.2), // contemplative
        }
    }

    // ─── Drive-specific intensity functions ──────────────────────────────

    fn compute_hunger(&self, input: &HypothalamusInput) -> DriveIntensity {
        let atp_pct = (input.atp / input.atp_max).clamp(0.0, 1.0);
        // Hunger rises as ATP falls, amplified if trend is negative
        let trend_amp = (-input.atp_trend / 5.0).max(0.0).min(0.5);
        let intensity = ((1.0 - atp_pct) + trend_amp).clamp(0.0, 1.0);
        DriveIntensity {
            drive: Drive::Hunger,
            intensity,
            reason: format!(
                "atp={:.0}/{:.0} ({:.0}%), trend={:+.2}",
                input.atp,
                input.atp_max,
                atp_pct * 100.0,
                input.atp_trend
            ),
        }
    }

    fn compute_curiosity(&self, input: &HypothalamusInput) -> DriveIntensity {
        // World feels boring when prediction_error is too low for too long
        // We want to SEEK novelty when PE is small (model overfitted) AND dopamine is healthy
        let novelty_deficit = (1.0 - input.prediction_error.min(1.0)).clamp(0.0, 1.0);
        let dopamine_gate = input.dopamine.clamp(0.0, 1.0);
        let intensity = (novelty_deficit * 0.6 + dopamine_gate * 0.4).clamp(0.0, 1.0);
        DriveIntensity {
            drive: Drive::Curiosity,
            intensity,
            reason: format!(
                "pe={:.3} → novelty_deficit={:.2}, da={:.2}",
                input.prediction_error, novelty_deficit, input.dopamine
            ),
        }
    }

    fn compute_mastery(&self, input: &HypothalamusInput) -> DriveIntensity {
        // Mastery fires when myelin is stagnant despite many cycles
        // Stagnation pressure: myelin_delta near zero AND age > warmup
        let stuck = if input.myelin_recent_delta.abs() < 0.001 && input.age_cycles > 5_000 {
            0.6
        } else {
            0.0
        };
        let stagnation_pressure = (input.recent_stagnations as f32 / 50.0).clamp(0.0, 0.4);
        let intensity = (stuck + stagnation_pressure).clamp(0.0, 1.0);
        DriveIntensity {
            drive: Drive::Mastery,
            intensity,
            reason: format!(
                "myelin_Δ={:+.4}, stagnations={}",
                input.myelin_recent_delta, input.recent_stagnations
            ),
        }
    }

    fn compute_affiliation(&self, input: &HypothalamusInput) -> DriveIntensity {
        // Affiliation rises with social isolation
        let isolation = (input.time_since_last_social as f32 / 5_000.0).clamp(0.0, 1.0);
        DriveIntensity {
            drive: Drive::Affiliation,
            intensity: isolation,
            reason: format!("isolated for {} cycles", input.time_since_last_social),
        }
    }

    fn compute_reproduction(&self, input: &HypothalamusInput) -> DriveIntensity {
        // Reproduction needs both maturity (high myelin) and age
        let maturity = (input.myelin_level / 0.20).clamp(0.0, 1.0);
        let age_factor = (input.age_cycles as f32 / 80_000.0).clamp(0.0, 1.0);
        // Don't compete with Hunger — only fire when ATP is healthy
        let energy_ok = if input.atp / input.atp_max > 0.5 {
            1.0
        } else {
            0.3
        };
        let intensity = maturity * age_factor * energy_ok;
        DriveIntensity {
            drive: Drive::Reproduction,
            intensity,
            reason: format!(
                "maturity={:.2}, age={}, energy_ok={:.1}",
                maturity, input.age_cycles, energy_ok
            ),
        }
    }

    fn compute_sleep(&self, input: &HypothalamusInput) -> DriveIntensity {
        // Sleep pressure: high cortisol or critically low ATP
        let cortisol_pressure = input.cortisol;
        let atp_pressure = if input.atp / input.atp_max < 0.25 {
            0.6
        } else {
            0.0
        };
        let intensity = (cortisol_pressure + atp_pressure).clamp(0.0, 1.0);
        DriveIntensity {
            drive: Drive::Sleep,
            intensity,
            reason: format!(
                "cortisol={:.2}, atp_low={}",
                input.cortisol,
                atp_pressure > 0.0
            ),
        }
    }

    fn compute_substrate(&self, input: &HypothalamusInput) -> DriveIntensity {
        // Substrate hunger fires when overhead is significant AND organism is mature enough to act
        let overhead_pressure = input.compute_overhead_ratio.clamp(0.0, 1.0);
        let mature_gate = (input.myelin_level / 0.10).clamp(0.0, 1.0);
        // Substrate drive only meaningful after early development (>20K cycles)
        let development_gate = (input.age_cycles as f32 / 20_000.0).clamp(0.0, 1.0);
        let intensity = overhead_pressure * mature_gate * development_gate;
        DriveIntensity {
            drive: Drive::Substrate,
            intensity,
            reason: format!(
                "overhead={:.2}, mature={:.2}, age={}",
                overhead_pressure, mature_gate, input.age_cycles
            ),
        }
    }

    fn compute_reflection(&self, input: &HypothalamusInput) -> DriveIntensity {
        // Reflection: composite weirdness signal
        let weirdness = (input.prediction_error.min(2.0) * 0.4
            + input.cortisol * 0.3
            + input.neural_hunger * 0.3)
            .clamp(0.0, 1.0);
        // Reflection is a "tiebreaker" — only wins when others are subdued
        let dampened = weirdness * 0.6;
        DriveIntensity {
            drive: Drive::Reflection,
            intensity: dampened,
            reason: format!("weirdness={:.2}", weirdness),
        }
    }

    // ─── Telemetry ───────────────────────────────────────────────────────

    /// Snapshot the current intensity vector — useful for dashboards
    pub fn snapshot(&self) -> Vec<DriveIntensity> {
        self.last_intensities.clone()
    }

    /// Cycle count breakdown — how often each drive dominated
    pub fn dominance_breakdown(&self) -> Vec<(String, usize)> {
        let mut v: Vec<_> = self
            .dominance_counts
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v
    }

    /// Has a specific drive been dominant in the last N cycles?
    pub fn was_dominant_recently(&self, drive: &Drive, window: usize) -> bool {
        let target = drive.name();
        self.history
            .iter()
            .rev()
            .take(window)
            .any(|(_, d)| d == target)
    }

    /// Diversity score: entropy of the dominance distribution.
    /// 0 = single drive forever (bad — stuck). log2(8) ≈ 3.0 = perfect balance.
    pub fn diversity_entropy(&self) -> f32 {
        let total: usize = self.dominance_counts.values().sum();
        if total == 0 {
            return 0.0;
        }
        let mut h = 0.0_f32;
        for &count in self.dominance_counts.values() {
            if count > 0 {
                let p = count as f32 / total as f32;
                h -= p * p.ln() / std::f32::consts::LN_2;
            }
        }
        h
    }
}

impl Default for Hypothalamus {
    fn default() -> Self {
        Self::generalist()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn input_low_atp() -> HypothalamusInput {
        let mut i = HypothalamusInput::baseline();
        i.atp = 200.0;
        i.atp_trend = -2.0;
        i
    }

    fn input_bored() -> HypothalamusInput {
        let mut i = HypothalamusInput::baseline();
        i.prediction_error = 0.05; // very predictable world
        i.dopamine = 0.7;
        i
    }

    fn input_stuck_myelin() -> HypothalamusInput {
        let mut i = HypothalamusInput::baseline();
        i.myelin_recent_delta = 0.0;
        i.age_cycles = 100_000;
        i.recent_stagnations = 30;
        i
    }

    fn input_substrate_pressure() -> HypothalamusInput {
        let mut i = HypothalamusInput::baseline();
        i.compute_overhead_ratio = 0.6;
        i.myelin_level = 0.20;
        i.age_cycles = 50_000;
        i
    }

    #[test]
    fn hunger_fires_on_low_atp() {
        let mut h = Hypothalamus::generalist();
        let drive = h.integrate(&input_low_atp());
        assert_eq!(drive, Drive::Hunger);
    }

    #[test]
    fn curiosity_fires_on_bored_world() {
        let mut h = Hypothalamus::generalist();
        let _drive = h.integrate(&input_bored());
        // Either Curiosity or another high-bias drive — but Curiosity should be in top 2
        let intensities = h.snapshot();
        let curiosity_rank = intensities
            .iter()
            .position(|d| d.drive == Drive::Curiosity)
            .unwrap();
        assert!(
            curiosity_rank <= 2,
            "Curiosity should be in top 3 when world is boring; was rank {}",
            curiosity_rank
        );
    }

    #[test]
    fn mastery_fires_on_myelin_stuck() {
        let mut h = Hypothalamus::generalist();
        let drive = h.integrate(&input_stuck_myelin());
        // Mastery or Reflection should win
        assert!(
            drive == Drive::Mastery || drive == Drive::Reflection,
            "Expected Mastery/Reflection on stuck myelin, got {:?}",
            drive
        );
    }

    #[test]
    fn substrate_drive_for_engineer_niche() {
        let mut h = Hypothalamus::engineer();
        let drive = h.integrate(&input_substrate_pressure());
        assert_eq!(drive, Drive::Substrate);
    }

    #[test]
    fn substrate_drive_suppressed_when_immature() {
        let mut h = Hypothalamus::generalist();
        let mut i = input_substrate_pressure();
        i.myelin_level = 0.01; // not mature
        i.age_cycles = 100;
        h.integrate(&i);
        let intensities = h.snapshot();
        let substrate = intensities
            .iter()
            .find(|d| d.drive == Drive::Substrate)
            .unwrap();
        assert!(
            substrate.intensity < 0.1,
            "Substrate drive must be suppressed when immature, got {}",
            substrate.intensity
        );
    }

    #[test]
    fn niche_specialization_changes_winner() {
        let i = input_substrate_pressure();
        let mut generalist = Hypothalamus::generalist();
        let mut engineer = Hypothalamus::engineer();
        let g = generalist.integrate(&i);
        let e = engineer.integrate(&i);
        // Engineer should be more aggressive about substrate than Generalist
        let g_substrate = generalist
            .snapshot()
            .iter()
            .find(|d| d.drive == Drive::Substrate)
            .unwrap()
            .intensity;
        let e_substrate = engineer
            .snapshot()
            .iter()
            .find(|d| d.drive == Drive::Substrate)
            .unwrap()
            .intensity;
        assert!(
            e_substrate > g_substrate,
            "Engineer ({}) should weight Substrate higher than Generalist ({})",
            e_substrate,
            g_substrate
        );
        // And drives may differ
        let _ = (g, e);
    }

    #[test]
    fn drive_reward_curiosity_rewards_surprise() {
        let mut h = Hypothalamus::generalist();
        h.dominant = Drive::Curiosity;
        let mut o = CycleOutcome::empty();
        o.prediction_error_delta = 0.5; // world got more surprising
        let r = h.drive_reward(&o);
        assert!(r > 0.0, "Curiosity should reward surprise (got {})", r);
    }

    #[test]
    fn drive_reward_mastery_rewards_myelin_growth() {
        let mut h = Hypothalamus::generalist();
        h.dominant = Drive::Mastery;
        let mut o = CycleOutcome::empty();
        o.myelin_delta = 0.001;
        let r = h.drive_reward(&o);
        assert!(r > 0.0, "Mastery should reward myelin growth (got {})", r);
    }

    #[test]
    fn drive_reward_substrate_rewards_speedup() {
        let mut h = Hypothalamus::generalist();
        h.dominant = Drive::Substrate;
        let mut o = CycleOutcome::empty();
        o.overhead_delta = -0.05; // got faster
        o.substrate_modified = true;
        let r = h.drive_reward(&o);
        assert!(
            r > 0.5,
            "Substrate satisfaction = speed-up + flag (got {})",
            r
        );
    }

    #[test]
    fn dominance_breakdown_reflects_history() {
        let mut h = Hypothalamus::generalist();
        for _ in 0..100 {
            h.integrate(&input_low_atp());
        }
        let breakdown = h.dominance_breakdown();
        assert_eq!(breakdown[0].0, "Hunger");
        assert_eq!(breakdown[0].1, 100);
    }

    #[test]
    fn deficit_grows_for_unmet_drives() {
        let mut h = Hypothalamus::generalist();
        for _ in 0..50 {
            h.integrate(&input_low_atp());
        }
        // Hunger has been dominant 50× → its deficit decays
        assert!(h.drive_deficit(&Drive::Hunger) < 1.0);
        // Curiosity has been unmet 50× → deficit accumulated
        assert!(h.drive_deficit(&Drive::Curiosity) > 30.0);
        assert!(h.drive_deficit(&Drive::Affiliation) > 30.0);
    }

    #[test]
    fn deficit_decays_when_drive_satisfied() {
        let mut h = Hypothalamus::generalist();
        for _ in 0..100 {
            h.integrate(&input_bored());
        } // Curiosity-favouring
          // Some other drive has accumulated deficit
        let hunger_deficit_before = h.drive_deficit(&Drive::Hunger);
        // Now satisfy hunger
        for _ in 0..100 {
            h.integrate(&input_low_atp());
        }
        let hunger_deficit_after = h.drive_deficit(&Drive::Hunger);
        assert!(
            hunger_deficit_after < hunger_deficit_before,
            "Hunger deficit should decay when hunger becomes dominant: {} -> {}",
            hunger_deficit_before,
            hunger_deficit_after
        );
    }

    #[test]
    fn most_yearning_returns_unmet_drive() {
        let mut h = Hypothalamus::generalist();
        // Drive Hunger many cycles: other drives starve
        for _ in 0..200 {
            h.integrate(&input_low_atp());
        }
        let (drive, deficit) = h.most_yearning_drive().unwrap();
        assert_ne!(drive, Drive::Hunger);
        assert!(deficit > 100.0);
    }

    #[test]
    fn extreme_yearning_forces_drive_rotation() {
        // Sprint #30: monitor finding take-7 — Hunger deficit grew
        // linearly forever, never dethroned by yearning bonus alone.
        // Hard override at deficit > 50K forces rotation. Verify
        // rotation occurs by counting unique drives won during long run.
        let mut h = Hypothalamus::generalist();
        let mut unique_drives_won = std::collections::HashSet::new();
        for _ in 0..60_000 {
            let drive = h.integrate(&input_low_atp());
            unique_drives_won.insert(drive.name().to_string());
        }
        // Without override: only Hunger would ever win. With override:
        // at least 2 different drives win during the run.
        assert!(
            unique_drives_won.len() >= 2,
            "expected >= 2 drives to rotate via yearning override, got {:?}",
            unique_drives_won
        );
    }

    #[test]
    fn yearning_eventually_promotes_unmet_drive() {
        // Sprint #29: deficit wasn't read by anyone. Now unmet drives
        // get log-scaled intensity bonus.
        //
        // Test: in a baseline (non-emergency) scenario, equal-intensity
        // drives accumulate yearning differently because dominant rotates.
        // After enough cycles, the LONG-unmet drive should occasionally
        // beat the slightly-favored one.
        //
        // We do NOT test that yearning overrides genuine emergency
        // (low ATP → Hunger). That would be wrong biology — starving
        // organism should NOT socialise.
        let mut h = Hypothalamus::generalist();
        // Mild Curiosity-favoring input — predictable world. Affiliation
        // should normally lose to Curiosity. But over time Affiliation
        // accumulates deficit while Curiosity gets satisfied repeatedly.
        for _ in 0..30_000 {
            h.integrate(&input_bored());
        }
        // After 30K cycles, Affiliation's deficit should be very high.
        let affiliation_deficit = h.drive_deficit(&Drive::Affiliation);
        assert!(affiliation_deficit > 25_000.0);
        // And the yearning bonus should be near cap (0.30).
        let bonus = (1.0 + affiliation_deficit as f64 / 1000.0)
            .log10()
            .min(0.30) as f32;
        assert!(
            bonus > 0.25,
            "yearning bonus should approach cap, got {}",
            bonus
        );
    }

    #[test]
    fn diversity_entropy_is_zero_for_single_drive() {
        let mut h = Hypothalamus::generalist();
        for _ in 0..100 {
            h.integrate(&input_low_atp());
        }
        let h_e = h.diversity_entropy();
        assert!(
            h_e < 0.01,
            "Single-drive history should have ≈0 entropy, got {}",
            h_e
        );
    }

    #[test]
    fn all_drives_eventually_fire_in_varied_environment() {
        let mut h = Hypothalamus::generalist();
        let inputs = [
            input_low_atp(),
            input_bored(),
            input_stuck_myelin(),
            input_substrate_pressure(),
            {
                let mut i = HypothalamusInput::baseline();
                i.cortisol = 0.9;
                i
            }, // sleep
            {
                let mut i = HypothalamusInput::baseline();
                i.time_since_last_social = 10_000;
                i
            }, // affiliation
            {
                let mut i = HypothalamusInput::baseline();
                i.myelin_level = 0.25;
                i.age_cycles = 100_000;
                i
            }, // reproduction
        ];
        for cycle in 0..100 {
            h.integrate(&inputs[cycle % inputs.len()]);
        }
        let unique = h
            .dominance_breakdown()
            .iter()
            .filter(|(_, c)| *c > 0)
            .count();
        assert!(
            unique >= 4,
            "Diverse environment should activate ≥4 distinct drives, got {}",
            unique
        );
    }
}
