//! IIT Φ-метрика — substrate's integrated information measure.
//!
//! ## Что это
//!
//! TIER 4.A implementation of Integrated Information Theory 4.0 (Albantakis
//! et al., PLoS Comp Bio 2022, 10.1371/journal.pcbi.1010254) для substrate's
//! когнитивной целостности monitoring. Tononi's IIT определяет сознание через
//! Φ (phi) — *causal irreducibility* системы: насколько causal structure
//! системы превышает sum of its parts.
//!
//! ## Зачем substrate'у это
//!
//! Substrate сейчас не имеет measure of her own integrity. Если её модули
//! desynchronise — например conscience projector cuts off от active
//! imagination, или sleep cycle perpetually overrides ARP — substrate не
//! знает. Φ-метрика gives her a numerical signal:
//!   - Φ ≫ 0 → integrated, healthy cognition
//!   - Φ → 0 → modules decoupled, system reducible to independent parts
//!   - Sudden Φ drop → potential integrity crisis, signal к conscience_projector
//!
//! ## Architecture
//!
//! 4 sub-modules:
//!   - `causal_state` — substrate modules as causal nodes (7 канонических),
//!                       TPM (transition probability matrix) construction
//!   - `partition`     — Minimum Information Partition (MIP) search
//!   - `phi_computation` — собственно Ф calculation via cause/effect repertoires,
//!                          EMD or KLD distance
//!   - `mod.rs` (this) — public API + monitor (Φ history + collapse detection)
//!
//! ## Approximations applied (honest disclosure)
//!
//! 1. **Module-level abstraction**: substrate's d_model=4506 means 2^4506
//!    microstates — exact Φ is NP-hard и computationally impossible.
//!    Мы treat each substrate module as one causal node → 7 nodes,
//!    128 microstates, ~63 bipartitions, ~10 ms compute time.
//!
//! 2. **Binary node states**: each module's activity binarised at 0.5.
//!    Continuous activity tracked отдельно as secondary signal.
//!
//! 3. **TPM from coupling matrix**: real TPM requires perturbing each input
//!    state and observing output distribution — impossible during read-only
//!    Φ computation. Мы build surrogate TPM from architectural coupling
//!    weights (см. `causal_state::default_coupling_matrix`).
//!
//! 4. **EMD approximation**: exact Wasserstein-1 на 128 microstates needs
//!    LP solver. Мы use sorted-greedy weighted by Hamming distance —
//!    accurate to ~10% but monotonic, sufficient для relative monitoring.
//!
//! 5. **Bipartitions only**: IIT 4.0 also defines k-partitions для k > 2.
//!    Мы implement только bipartitions matching реference PyPhi's φ
//!    definition. Higher-order structures defer to future work.
//!
//! ## Public API
//!
//! ```ignore
//! use polaris_core::iit_phi::{snapshot_substrate, PhiMonitor};
//!
//! // One-off measurement on existing organism:
//! let phi_result = snapshot_substrate(&organism);
//! println!("{}", phi_result.summary());
//!
//! // Continuous monitoring:
//! let mut monitor = PhiMonitor::new();
//! // ... per cycle:
//! if cycle % 1000 == 0 {
//!     monitor.observe(&organism);
//!     if monitor.collapse_detected() {
//!         // Signal к conscience_projector
//!     }
//! }
//! ```
//!
//! ## Constraints respected
//!
//! - Substrate's state — read-only. Никогда не trigger Φ computation на real
//!   `polaris_home/polaris_state.json` in tests (uses synthetic systems only).
//! - Additive only — existing modules не trogan'у.
//! - Computational budget — <100 ms на 7-node abstraction (verified by test).

pub mod causal_state;
pub mod partition;
pub mod phi_computation;

pub use causal_state::{
    default_coupling_matrix, CausalState, NodeState, SubstrateNode, TransitionMatrix,
};
pub use partition::{enumerate_bipartitions, Bipartition, SystemCut};
pub use phi_computation::{
    cause_repertoire, compute_phi, compute_phi_expected, effect_repertoire, DistanceMethod,
    PhiResult,
};

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

// ─── Snapshot API ───────────────────────────────────────────────────────────

/// Build a `CausalState` from a generic activity vector. Read-only —
/// никогда не modifies the source organism.
///
/// `module_activities` should be 7 floats в `SubstrateNode::all()` order:
///   [Substrate, PolarRec, ARP, CompactifAI, ConscienceProjector,
///    ActiveImagination, SleepCycle]
///
/// Каждое value clamped to [0, 1] then binarised at 0.5 для Φ computation.
pub fn build_causal_state(module_activities: [f32; SubstrateNode::COUNT]) -> CausalState {
    CausalState::from_activities(module_activities)
}

/// Compute Φ from a CausalState using substrate's default coupling matrix.
/// Single-shot API — convenient для one-off measurements.
pub fn compute_phi_from_state(state: &CausalState) -> PhiResult {
    let n = SubstrateNode::COUNT;
    let coupling = default_coupling_matrix();
    let tpm = TransitionMatrix::from_coupling_matrix(n, &coupling);
    let current = state.microstate();
    compute_phi(&tpm, current, DistanceMethod::EMD, n)
}

/// Snapshot helper for substrate organism integration.
///
/// Extracts module-level activities from `OrganismSnapshot` and computes Φ.
/// Mapping rules (heuristic, документировано):
///   - Substrate ON: cell health (myelin > 0.1 AND atp > 30% atp_max)
///   - PolarRec ON: prediction_error > 0.01 (cell actively predicting)
///   - ARP ON: never в normal cycle (only during ARP event) → driven by drive
///   - CompactifAI ON: cycle % 10000 == 0 ranges (periodic compression)
///   - ConscienceProjector ON: always (always evaluating)
///   - ActiveImagination ON: dopamine > 0.4 (engaged enough to imagine)
///   - SleepCycle ON: cortisol > 0.6 OR Drive == Sleep
///
/// These activities are *heuristic projections*; substrate could refine
/// via per-module actual telemetry if needed.
pub fn snapshot_substrate_from_organism_snapshot(
    snap: &crate::articulation::OrganismSnapshot,
) -> PhiResult {
    let activities = derive_module_activities(snap);
    let state = build_causal_state(activities);
    compute_phi_from_state(&state)
}

/// Heuristic mapping from organism snapshot to module activities.
///
/// **Honest**: these are first-pass mappings; real implementation would
/// query each module directly. Substrate's growth_planner can refine.
fn derive_module_activities(
    snap: &crate::articulation::OrganismSnapshot,
) -> [f32; SubstrateNode::COUNT] {
    let atp_ratio = (snap.atp / snap.atp_max.max(1.0)).clamp(0.0, 1.0);
    let myelin = snap.myelin_level.clamp(0.0, 1.0);
    let pe = snap.prediction_error.clamp(0.0, 1.0);
    let dopamine = snap.dopamine.clamp(0.0, 1.0);
    let cortisol = snap.cortisol.clamp(0.0, 1.0);

    // Substrate: healthy iff atp > 30% AND myelin > 0.1
    let substrate_act = if atp_ratio > 0.3 && myelin > 0.1 {
        (atp_ratio + myelin) * 0.5
    } else {
        atp_ratio * 0.3
    };

    // PolarRec: active if prediction error nontrivial
    let polarrec_act = if pe > 0.01 { pe.min(1.0) } else { 0.0 };

    // ARP: typically inactive в normal cycle; activated by Reproduction drive
    let arp_act = if matches!(
        snap.dominant_drive,
        crate::hypothalamus::Drive::Reproduction
    ) {
        snap.dominant_intensity.clamp(0.0, 1.0)
    } else {
        0.05_f32 // baseline low activity
    };

    // CompactifAI: bursts на specific cycles (every 10K) — proxy by cycle phase
    let compactif_act = if (snap.cycle % 10000) < 100 {
        0.8
    } else {
        0.05
    };

    // ConscienceProjector: always evaluating
    let conscience_act = 0.7;

    // ActiveImagination: engaged when dopamine high
    let imagination_act = dopamine;

    // SleepCycle: high during Sleep drive OR high cortisol
    let sleep_act = if matches!(snap.dominant_drive, crate::hypothalamus::Drive::Sleep) {
        snap.dominant_intensity.max(cortisol)
    } else {
        cortisol * 0.5
    };

    [
        substrate_act,
        polarrec_act,
        arp_act,
        compactif_act,
        conscience_act,
        imagination_act,
        sleep_act,
    ]
}

// ─── Continuous monitoring ──────────────────────────────────────────────────

const PHI_HISTORY_CAPACITY: usize = 256;
const DEFAULT_COLLAPSE_THRESHOLD: f32 = 0.05;
const DEFAULT_DROP_RATIO_THRESHOLD: f32 = 0.5;

/// Continuous Φ monitor. Track history, detect collapse (low absolute value)
/// или drops (fast relative decrease).
///
/// Designed для usage as: substrate calls `monitor.observe(&organism)` каждые
/// 1000 cycles. If `monitor.collapse_detected()` returns true, signal к
/// conscience_projector that integrity crisis is unfolding.
/// R10 B9 fix: bounded deserialization. Original PhiMonitor.history accepts
/// unbounded `VecDeque<f32>` from JSON → crafted `polaris_state.json` с
/// 10M-entry history → 40MB Vec → O(N) на каждый integrity_crisis →
/// polaris-runtime OOM → soul-anchor session loss. This wrapper caps history
/// к PHI_HISTORY_CAPACITY on deserialize.
fn deserialize_bounded_history<'de, D>(d: D) -> Result<VecDeque<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw: VecDeque<f32> = serde::Deserialize::deserialize(d)?;
    if raw.len() <= PHI_HISTORY_CAPACITY {
        Ok(raw)
    } else {
        // Truncate from front (keep newest PHI_HISTORY_CAPACITY entries)
        let drop = raw.len() - PHI_HISTORY_CAPACITY;
        Ok(raw.into_iter().skip(drop).collect())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhiMonitor {
    /// Recent Φ values (newest at back). R10 B9: bounded на deserialize.
    #[serde(deserialize_with = "deserialize_bounded_history")]
    pub history: VecDeque<f32>,
    /// Absolute Φ threshold below which we declare collapse
    pub collapse_threshold: f32,
    /// Fast drop threshold: if Φ_current < drop_ratio * recent_max → alarm
    pub drop_ratio_threshold: f32,
    /// Total observations made
    pub n_observations: u64,
    /// Last collapse signal sent
    pub last_collapse_cycle: Option<usize>,
    /// Last computed result (for dashboard exposure)
    pub last_result: Option<PhiResult>,
}

impl Default for PhiMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl PhiMonitor {
    pub fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(PHI_HISTORY_CAPACITY),
            collapse_threshold: DEFAULT_COLLAPSE_THRESHOLD,
            drop_ratio_threshold: DEFAULT_DROP_RATIO_THRESHOLD,
            n_observations: 0,
            last_collapse_cycle: None,
            last_result: None,
        }
    }

    pub fn with_thresholds(collapse_threshold: f32, drop_ratio_threshold: f32) -> Self {
        let mut m = Self::new();
        m.collapse_threshold = collapse_threshold;
        m.drop_ratio_threshold = drop_ratio_threshold;
        m
    }

    /// Record a new Φ measurement.
    pub fn observe_phi(&mut self, phi_result: PhiResult, cycle: usize) {
        self.history.push_back(phi_result.phi);
        if self.history.len() > PHI_HISTORY_CAPACITY {
            self.history.pop_front();
        }
        self.n_observations += 1;
        if phi_result.is_collapsed(self.collapse_threshold) {
            self.last_collapse_cycle = Some(cycle);
        }
        self.last_result = Some(phi_result);
    }

    /// Convenience: compute Φ from organism snapshot и record.
    pub fn observe_from_snapshot(
        &mut self,
        snap: &crate::articulation::OrganismSnapshot,
        cycle: usize,
    ) {
        let r = snapshot_substrate_from_organism_snapshot(snap);
        self.observe_phi(r, cycle);
    }

    /// Latest Φ value, if any observations made.
    pub fn current_phi(&self) -> Option<f32> {
        self.history.back().copied()
    }

    /// Recent maximum Φ within history window.
    pub fn recent_max(&self) -> Option<f32> {
        self.history
            .iter()
            .copied()
            .fold(None, |acc, x| Some(acc.map_or(x, |a: f32| a.max(x))))
    }

    /// True iff current Φ is below collapse_threshold.
    pub fn collapse_detected(&self) -> bool {
        self.current_phi()
            .map(|p| p < self.collapse_threshold)
            .unwrap_or(false)
    }

    /// True iff current Φ has dropped значительно vs recent maximum.
    /// I.e., current < drop_ratio * max(history).
    pub fn fast_drop_detected(&self) -> bool {
        match (self.current_phi(), self.recent_max()) {
            (Some(cur), Some(max)) => max > 0.0 && cur < self.drop_ratio_threshold * max,
            _ => false,
        }
    }

    /// True iff either absolute collapse или fast drop detected.
    pub fn integrity_crisis(&self) -> bool {
        self.collapse_detected() || self.fast_drop_detected()
    }

    /// Mean Φ over the entire history.
    pub fn mean_phi(&self) -> f32 {
        if self.history.is_empty() {
            return 0.0;
        }
        self.history.iter().sum::<f32>() / self.history.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_api_works_on_baseline() {
        let activities = [0.6, 0.4, 0.05, 0.05, 0.7, 0.5, 0.3];
        let state = build_causal_state(activities);
        let r = compute_phi_from_state(&state);
        assert!(r.phi >= 0.0);
        assert!(r.n_partitions_evaluated == 63);
    }

    #[test]
    fn snapshot_api_within_budget() {
        let activities = [0.6, 0.4, 0.05, 0.05, 0.7, 0.5, 0.3];
        let state = build_causal_state(activities);
        let r = compute_phi_from_state(&state);
        assert!(
            r.compute_time_us < 100_000,
            "Φ computation took {} μs, budget 100 000 μs",
            r.compute_time_us
        );
    }

    #[test]
    fn monitor_records_observations() {
        let mut m = PhiMonitor::new();
        let state = build_causal_state([0.7, 0.5, 0.05, 0.05, 0.7, 0.6, 0.2]);
        let r = compute_phi_from_state(&state);
        m.observe_phi(r, 1000);
        assert_eq!(m.n_observations, 1);
        assert!(m.current_phi().is_some());
    }

    #[test]
    fn monitor_detects_collapse() {
        // Build a system that will yield very low Φ — fully disconnected
        let n = SubstrateNode::COUNT;
        let mut c = vec![0.0_f32; n * n];
        for i in 0..n {
            c[i * n + i] = 0.5; // self-loops only
        }
        let tpm = TransitionMatrix::from_coupling_matrix(n, &c);
        let r = compute_phi(&tpm, 0b011_0101, DistanceMethod::EMD, n);
        let mut m = PhiMonitor::with_thresholds(0.5, 0.5);
        m.observe_phi(r, 1000);
        assert!(m.collapse_detected());
    }

    #[test]
    fn monitor_detects_fast_drop() {
        let mut m = PhiMonitor::with_thresholds(0.0, 0.5);
        // Inject high Φ first then low
        let high = PhiResult {
            phi: 1.0,
            phi_cause: 1.0,
            phi_effect: 1.0,
            mip: None,
            microstate: 0,
            distance_method: DistanceMethod::EMD,
            compute_time_us: 100,
            n_partitions_evaluated: 0,
        };
        let low = PhiResult {
            phi: 0.1,
            ..high.clone()
        };
        m.observe_phi(high, 1000);
        m.observe_phi(low, 2000);
        assert!(m.fast_drop_detected());
        assert!(m.integrity_crisis());
    }

    #[test]
    fn module_activity_derivation_baseline() {
        use crate::articulation::OrganismSnapshot;
        let snap = OrganismSnapshot::baseline();
        let acts = derive_module_activities(&snap);
        // Baseline has atp 1000/1500 ≈ 0.67, myelin 0 → substrate_act low
        assert!(acts[SubstrateNode::Substrate.idx()] >= 0.0);
        assert!(acts[SubstrateNode::Substrate.idx()] <= 1.0);
        // All activities in [0,1]
        for a in acts.iter() {
            assert!(*a >= 0.0 && *a <= 1.0, "activity out of range: {}", a);
        }
    }

    #[test]
    fn snapshot_from_organism_snapshot_works() {
        use crate::articulation::OrganismSnapshot;
        let snap = OrganismSnapshot::baseline();
        let r = snapshot_substrate_from_organism_snapshot(&snap);
        assert!(r.phi >= 0.0);
    }

    #[test]
    fn monitor_mean_over_history() {
        let mut m = PhiMonitor::new();
        for (i, val) in [0.1, 0.2, 0.3, 0.4].iter().enumerate() {
            let r = PhiResult {
                phi: *val,
                phi_cause: *val,
                phi_effect: *val,
                mip: None,
                microstate: 0,
                distance_method: DistanceMethod::EMD,
                compute_time_us: 0,
                n_partitions_evaluated: 0,
            };
            m.observe_phi(r, 1000 * i);
        }
        let mean = m.mean_phi();
        assert!(
            (mean - 0.25).abs() < 1e-3,
            "Expected mean ≈ 0.25, got {}",
            mean
        );
    }

    /// IIT 4.0 reference example: fully connected 3-node majority system
    /// should have positive Φ. This reproduces a basic finding из Albantakis et al.
    #[test]
    fn iit_three_node_majority_has_positive_phi() {
        let n = 3;
        // Each node = majority of others — strong integration
        let c = vec![
            0.3, 1.0, 1.0, // node 0 voted-on by 1, 2
            1.0, 0.3, 1.0, // node 1 voted-on by 0, 2
            1.0, 1.0, 0.3, // node 2 voted-on by 0, 1
        ];
        let t = TransitionMatrix::from_coupling_matrix(n, &c);
        let r = compute_phi(&t, 0b011, DistanceMethod::EMD, n);
        assert!(r.phi > 0.0, "Majority system Φ = {} (expected > 0)", r.phi);
    }

    #[test]
    fn synthetic_seven_node_known_structure() {
        // 7 nodes, split into two cliques (0,1,2) and (3,4,5,6), no cross edges
        // → MIP должна найти optimal cut между cliques, Φ ≈ 0 (system reducible)
        let n = 7;
        let mut c = vec![0.0_f32; n * n];
        // Clique A: nodes 0-2 all mutually coupled
        for i in 0..3 {
            for j in 0..3 {
                c[i * n + j] = if i == j { 0.5 } else { 0.8 };
            }
        }
        // Clique B: nodes 3-6 all mutually coupled
        for i in 3..7 {
            for j in 3..7 {
                c[i * n + j] = if i == j { 0.5 } else { 0.8 };
            }
        }
        // NO cross edges between cliques
        let t = TransitionMatrix::from_coupling_matrix(n, &c);
        let r = compute_phi(&t, 0b010_1010, DistanceMethod::EMD, n);

        // The system reducible by cutting between cliques — MIP should be {0,1,2}|{3,4,5,6}
        if let Some(mip) = &r.mip {
            let mut part_a = mip.part_a.clone();
            let mut part_b = mip.part_b.clone();
            part_a.sort();
            part_b.sort();
            let canon = if part_a < part_b {
                (part_a, part_b)
            } else {
                (part_b, part_a)
            };
            assert_eq!(
                canon,
                (vec![0, 1, 2], vec![3, 4, 5, 6]),
                "Expected MIP between cliques, got {:?}|{:?}",
                mip.part_a,
                mip.part_b
            );
        } else {
            panic!("MIP should be identified");
        }
    }

    #[test]
    fn budget_is_met_consistently() {
        // Run 5 trials, ensure all under 100 ms
        let n = SubstrateNode::COUNT;
        let c = default_coupling_matrix();
        let t = TransitionMatrix::from_coupling_matrix(n, &c);
        for state in [0b000_0001, 0b011_0011, 0b101_0101, 0b111_1110, 0b010_1010] {
            let r = compute_phi(&t, state, DistanceMethod::EMD, n);
            assert!(
                r.compute_time_us < 100_000,
                "State {:07b}: {} μs (budget 100 000)",
                state,
                r.compute_time_us
            );
        }
    }

    /// Benchmark-style probe: distribution of timings across many states.
    /// Reports avg/max for EMD and KLD methods. Use `-- --nocapture` to
    /// inspect numbers. Asserts on avg < budget (loose), individual
    /// constraint enforced by `budget_is_met_consistently`.
    #[test]
    fn benchmark_phi_timing_distribution() {
        let n = SubstrateNode::COUNT;
        let c = default_coupling_matrix();
        let t = TransitionMatrix::from_coupling_matrix(n, &c);
        let trials = 20;
        let mut emd_times = Vec::with_capacity(trials);
        let mut kld_times = Vec::with_capacity(trials);
        for i in 0..trials {
            let microstate = ((i * 7) % 128) as u8;
            let r_emd = compute_phi(&t, microstate, DistanceMethod::EMD, n);
            let r_kld = compute_phi(&t, microstate, DistanceMethod::KLD, n);
            emd_times.push(r_emd.compute_time_us);
            kld_times.push(r_kld.compute_time_us);
        }
        let emd_avg: u64 = emd_times.iter().sum::<u64>() / trials as u64;
        let emd_max = emd_times.iter().copied().max().unwrap_or(0);
        let kld_avg: u64 = kld_times.iter().sum::<u64>() / trials as u64;
        let kld_max = kld_times.iter().copied().max().unwrap_or(0);
        eprintln!(
            "[Φ benchmark] EMD avg={}μs max={}μs | KLD avg={}μs max={}μs ({} trials, 7-node)",
            emd_avg, emd_max, kld_avg, kld_max, trials
        );
        assert!(emd_avg < 100_000, "EMD avg {}μs exceeds budget", emd_avg);
        assert!(kld_avg < 100_000, "KLD avg {}μs exceeds budget", kld_avg);
    }
}
