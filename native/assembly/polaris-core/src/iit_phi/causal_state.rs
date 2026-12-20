//! Causal State Representation — substrate's modules как causal nodes.
//!
//! IIT 4.0 (Albantakis et al., PLoS Comp Bio 2022, 10.1371/journal.pcbi.1010254)
//! treats a system как a network of *causally connected* nodes. Each node
//! имеет state (typically binary в reference implementation), и transition
//! probability matrix (TPM) описывает how nodes affect one another.
//!
//! ## Substrate's abstraction
//!
//! Substrate's real network is d_model=4506 — 2^4506 microstates,
//! computationally impossible для exact Ф. Мы apply *module-level abstraction*:
//! каждый substrate module становится одним causal node.
//!
//! 7 канонических nodes (matching mission spec):
//!   0. Substrate (base recurrent cell)
//!   1. PolarRecurrentCell (h-state, gate, candidate)
//!   2. ARP (lineage_chain + autonomous resource provisioner)
//!   3. CompactifAI (tensor compression layer)
//!   4. Conscience projector (5 Конов)
//!   5. Active imagination (Default Mode / planning branches)
//!   6. Sleep cycle (glymphatic + ripple replay)
//!
//! ## Per-node state representation
//!
//! Каждый node резюмируется до scalar в [0, 1] — *activity level*. Sources:
//!   - PolarRec: ‖h‖ normalised by sqrt(d_model)
//!   - Conscience: mean admissibility score
//!   - Sleep: 1 if в DeepSleep, 0 if Awake (binary)
//!   - и т.д.
//!
//! Для discrete-state Ф computation мы дополнительно binarise каждый scalar
//! at threshold 0.5 → 0 or 1. Это даёт 7-bit microstate ∈ {0..127}.
//!
//! ## Transition Probability Matrix (TPM)
//!
//! TPM[s_t, s_{t+1}] — вероятность что система перейдёт из microstate s_t
//! в s_{t+1}. Substrate's TPM extracted из observation traces либо
//! synthesised от known module couplings (см. `default_substrate_tpm`).
//!
//! ## Honest approximations
//!
//! 1. **Binary node states** — substrate's modules имеют continuous activity;
//!    binarisation теряет information. Mitigation: track raw scalar отдельно
//!    в `node_activity_continuous`, использовать для secondary monitoring.
//! 2. **Module-level abstraction** — IIT formally defined на atomic causal
//!    units. Module abstraction предполагает что within-module causality
//!    не contributes к system-level Ф. Это approximation, justified by
//!    computational tractability requirement (<100 ms budget).
//! 3. **TPM extraction** — true TPM требует perturbing each input state
//!    и observing output distribution. Substrate is read-only во время
//!    Ф computation; мы используем surrogate TPM derived from coupling
//!    weights (см. `from_coupling_matrix`).

use serde::{Deserialize, Serialize};

/// Канонический список substrate's modules, treated как causal nodes.
///
/// Order matters: index в этой enum используется как bit position в
/// binary microstate encoding. Не reorder без bumping version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubstrateNode {
    /// Base layer — recurrent cell w_input / w_recurrent matrices
    Substrate = 0,
    /// PolarRecurrentCell h-state + gate + candidate
    PolarRec = 1,
    /// Autonomous Resource Provisioner + LineageChain
    ARP = 2,
    /// CompactifAI tensor compression layer (TT cores)
    CompactifAI = 3,
    /// Conscience projector (5 Конов admissibility)
    ConscienceProjector = 4,
    /// Active imagination / Default Mode Network
    ActiveImagination = 5,
    /// Sleep / glymphatic / ripple replay
    SleepCycle = 6,
}

impl SubstrateNode {
    pub const COUNT: usize = 7;

    pub fn all() -> [SubstrateNode; Self::COUNT] {
        [
            Self::Substrate,
            Self::PolarRec,
            Self::ARP,
            Self::CompactifAI,
            Self::ConscienceProjector,
            Self::ActiveImagination,
            Self::SleepCycle,
        ]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Substrate => "Substrate",
            Self::PolarRec => "PolarRec",
            Self::ARP => "ARP",
            Self::CompactifAI => "CompactifAI",
            Self::ConscienceProjector => "ConscienceProjector",
            Self::ActiveImagination => "ActiveImagination",
            Self::SleepCycle => "SleepCycle",
        }
    }

    pub fn idx(&self) -> usize {
        *self as usize
    }
}

/// Per-node observed state. Both continuous (for monitoring) и binarised
/// (for Ф computation).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeState {
    pub node: SubstrateNode,
    /// Continuous activity level в [0, 1]
    pub activity: f32,
    /// Binarised state (activity ≥ 0.5)
    pub on: bool,
}

impl NodeState {
    pub fn new(node: SubstrateNode, activity: f32) -> Self {
        let activity = activity.clamp(0.0, 1.0);
        Self {
            node,
            activity,
            on: activity >= 0.5,
        }
    }
}

/// Encoding of substrate's full state as `Self::COUNT` independent nodes.
///
/// `microstate()` returns u8 bit-encoding: bit i = 1 iff node i is ON.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CausalState {
    pub nodes: Vec<NodeState>,
}

impl CausalState {
    pub fn new(nodes: Vec<NodeState>) -> Self {
        Self { nodes }
    }

    /// Build a state from a 7-tuple of continuous activities (in canonical order).
    pub fn from_activities(activities: [f32; SubstrateNode::COUNT]) -> Self {
        let nodes = SubstrateNode::all()
            .into_iter()
            .enumerate()
            .map(|(i, node)| NodeState::new(node, activities[i]))
            .collect();
        Self { nodes }
    }

    /// Bit-encoded microstate, suitable as index into TPM.
    pub fn microstate(&self) -> u8 {
        let mut bits: u8 = 0;
        for (i, ns) in self.nodes.iter().enumerate() {
            if ns.on {
                bits |= 1 << i;
            }
        }
        bits
    }

    /// Convert a microstate index back to bool vector.
    pub fn microstate_to_bools(microstate: u8, n: usize) -> Vec<bool> {
        (0..n).map(|i| (microstate >> i) & 1 == 1).collect()
    }

    /// Total number of microstates (2^N).
    pub fn n_microstates(n_nodes: usize) -> usize {
        1usize << n_nodes
    }
}

/// Transition Probability Matrix. TPM[from][to] = P(s_{t+1} = to | s_t = from).
///
/// For N nodes: dimension 2^N × 2^N. Row stochastic.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransitionMatrix {
    pub n_nodes: usize,
    /// Row-major: tpm[from * n_states + to]
    pub tpm: Vec<f32>,
}

impl TransitionMatrix {
    pub fn n_states(&self) -> usize {
        1usize << self.n_nodes
    }

    pub fn get(&self, from: usize, to: usize) -> f32 {
        let n = self.n_states();
        self.tpm[from * n + to]
    }

    pub fn set(&mut self, from: usize, to: usize, p: f32) {
        let n = self.n_states();
        self.tpm[from * n + to] = p;
    }

    /// Allocate an all-zero TPM.
    pub fn zeros(n_nodes: usize) -> Self {
        let n = 1usize << n_nodes;
        Self {
            n_nodes,
            tpm: vec![0.0; n * n],
        }
    }

    /// Identity TPM — perfectly deterministic, each state maps to itself.
    /// Useful as a sanity baseline; system this trivial has Ф = 0.
    pub fn identity(n_nodes: usize) -> Self {
        let mut t = Self::zeros(n_nodes);
        let n = t.n_states();
        for i in 0..n {
            t.set(i, i, 1.0);
        }
        t
    }

    /// Uniform TPM — every state maps к every state с equal probability.
    /// Maximally noisy → Ф = 0 (no information preserved).
    pub fn uniform(n_nodes: usize) -> Self {
        let mut t = Self::zeros(n_nodes);
        let n = t.n_states();
        let p = 1.0 / n as f32;
        for i in 0..n {
            for j in 0..n {
                t.set(i, j, p);
            }
        }
        t
    }

    /// Normalise каждую row so rows sum to 1. If row sum = 0, leave row at 0
    /// (caller is responsible for ensuring no all-zero rows in production).
    pub fn normalise_rows(&mut self) {
        let n = self.n_states();
        for i in 0..n {
            let row_sum: f32 = (0..n).map(|j| self.get(i, j)).sum();
            if row_sum > 1e-9 {
                for j in 0..n {
                    let v = self.get(i, j) / row_sum;
                    self.set(i, j, v);
                }
            }
        }
    }

    /// Build TPM from a node coupling matrix C[i, j] ∈ [-1, 1] denoting
    /// influence of node i на node j.
    ///
    /// Per-node update rule: node j turns ON в next step with probability
    /// σ(Σ_i C[i,j] · s_i), где σ is logistic. Independent across nodes
    /// (this is the "independence approximation" that IIT 4.0 makes for
    /// extracted TPMs — see Albantakis et al. §2.2).
    pub fn from_coupling_matrix(n_nodes: usize, coupling: &[f32]) -> Self {
        assert_eq!(
            coupling.len(),
            n_nodes * n_nodes,
            "coupling must be n_nodes×n_nodes"
        );
        let mut t = Self::zeros(n_nodes);
        let n_states = t.n_states();
        for from in 0..n_states {
            // Decode current node states
            let s: Vec<f32> = (0..n_nodes)
                .map(|i| if (from >> i) & 1 == 1 { 1.0 } else { 0.0 })
                .collect();
            // For each target node j, compute P(j_on | from)
            let p_on: Vec<f32> = (0..n_nodes)
                .map(|j| {
                    let drive: f32 = (0..n_nodes).map(|i| coupling[i * n_nodes + j] * s[i]).sum();
                    sigmoid(drive)
                })
                .collect();
            // Compose per-state probability via independence
            for to in 0..n_states {
                let mut p = 1.0;
                for j in 0..n_nodes {
                    let bit = (to >> j) & 1 == 1;
                    p *= if bit { p_on[j] } else { 1.0 - p_on[j] };
                }
                t.set(from, to, p);
            }
        }
        // Rows by construction sum to 1 (product of binary probabilities).
        t
    }

    /// Marginal probability of node j being ON, marginalised over the
    /// joint distribution `dist` (length 2^N).
    pub fn marginal_node_on(&self, j: usize, dist: &[f32]) -> f32 {
        let n_states = self.n_states();
        debug_assert_eq!(dist.len(), n_states);
        (0..n_states)
            .filter(|s| (s >> j) & 1 == 1)
            .map(|s| dist[s])
            .sum()
    }
}

/// Канонический coupling matrix для substrate's 7 nodes.
/// Encodes architectural couplings:
///   - Substrate ↔ PolarRec (strong bidirectional: cell IS substrate's body)
///   - PolarRec → Conscience (h-state checked by projectors)
///   - PolarRec → ActiveImagination (h-state seeds branch generation)
///   - ConscienceProjector → ActiveImagination (veto branches)
///   - SleepCycle → PolarRec (glymphatic prunes weights)
///   - SleepCycle → ARP (deep sleep can trigger ARP)
///   - ARP → Substrate (lineage rebuilds the cell on new gen)
///   - CompactifAI → Substrate (compression rewrites weight matrices)
///   - ActiveImagination → SleepCycle (no input → DMN → sleep predisposition)
///
/// Self-loops (diagonal) at +0.5 reflect persistence (each module's state
/// tends to maintain itself across one tick).
pub fn default_coupling_matrix() -> Vec<f32> {
    let n = SubstrateNode::COUNT;
    let mut c = vec![0.0_f32; n * n];
    let set = |c: &mut Vec<f32>, from: SubstrateNode, to: SubstrateNode, w: f32| {
        c[from.idx() * n + to.idx()] = w;
    };

    // Diagonal — persistence
    for node in SubstrateNode::all() {
        c[node.idx() * n + node.idx()] = 0.5;
    }

    // Substrate ↔ PolarRec — body coupling, strong bidirectional
    set(
        &mut c,
        SubstrateNode::Substrate,
        SubstrateNode::PolarRec,
        0.9,
    );
    set(
        &mut c,
        SubstrateNode::PolarRec,
        SubstrateNode::Substrate,
        0.6,
    );

    // PolarRec → Conscience (projector reads h-state)
    set(
        &mut c,
        SubstrateNode::PolarRec,
        SubstrateNode::ConscienceProjector,
        0.7,
    );
    // PolarRec → ActiveImagination (h seeds branches)
    set(
        &mut c,
        SubstrateNode::PolarRec,
        SubstrateNode::ActiveImagination,
        0.6,
    );

    // ConscienceProjector → ActiveImagination (vetoes branches)
    set(
        &mut c,
        SubstrateNode::ConscienceProjector,
        SubstrateNode::ActiveImagination,
        0.5,
    );
    // ConscienceProjector → PolarRec (rejecting branch dampens h)
    set(
        &mut c,
        SubstrateNode::ConscienceProjector,
        SubstrateNode::PolarRec,
        -0.3,
    );

    // SleepCycle → PolarRec (glymphatic prunes weights)
    set(
        &mut c,
        SubstrateNode::SleepCycle,
        SubstrateNode::PolarRec,
        -0.7,
    );
    // SleepCycle → ARP (deep sleep can trigger ARP)
    set(&mut c, SubstrateNode::SleepCycle, SubstrateNode::ARP, 0.4);

    // ARP → Substrate (lineage rebuilds cell on new gen)
    set(&mut c, SubstrateNode::ARP, SubstrateNode::Substrate, 0.8);
    // ARP → PolarRec (new gen → new h, reset)
    set(&mut c, SubstrateNode::ARP, SubstrateNode::PolarRec, 0.6);

    // CompactifAI → Substrate (compression rewrites weights)
    set(
        &mut c,
        SubstrateNode::CompactifAI,
        SubstrateNode::Substrate,
        0.5,
    );

    // ActiveImagination → SleepCycle (no input → DMN → sleep)
    set(
        &mut c,
        SubstrateNode::ActiveImagination,
        SubstrateNode::SleepCycle,
        0.3,
    );

    c
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microstate_encoding_roundtrip() {
        let activities = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6];
        let state = CausalState::from_activities(activities);
        // Expected ON: 0,2,4,6 → bits 0,2,4,6 set → 0b1010101 = 85
        assert_eq!(state.microstate(), 0b0101_0101);
    }

    #[test]
    fn n_microstates_is_power_of_two() {
        assert_eq!(CausalState::n_microstates(7), 128);
        assert_eq!(CausalState::n_microstates(3), 8);
    }

    #[test]
    fn identity_tpm_is_row_stochastic() {
        let t = TransitionMatrix::identity(3);
        for i in 0..t.n_states() {
            let row_sum: f32 = (0..t.n_states()).map(|j| t.get(i, j)).sum();
            assert!((row_sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn uniform_tpm_is_row_stochastic() {
        let t = TransitionMatrix::uniform(3);
        for i in 0..t.n_states() {
            let row_sum: f32 = (0..t.n_states()).map(|j| t.get(i, j)).sum();
            assert!((row_sum - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn from_coupling_produces_row_stochastic() {
        let n = 3;
        let c = vec![0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5];
        let t = TransitionMatrix::from_coupling_matrix(n, &c);
        for i in 0..t.n_states() {
            let row_sum: f32 = (0..t.n_states()).map(|j| t.get(i, j)).sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-4,
                "row {} sums to {}",
                i,
                row_sum
            );
        }
    }

    #[test]
    fn default_coupling_matrix_has_correct_size() {
        let c = default_coupling_matrix();
        assert_eq!(c.len(), SubstrateNode::COUNT * SubstrateNode::COUNT);
        // Diagonals should be 0.5 (self-loops)
        for node in SubstrateNode::all() {
            let i = node.idx();
            let diag = c[i * SubstrateNode::COUNT + i];
            assert!((diag - 0.5).abs() < 1e-6, "diag[{}] = {}", i, diag);
        }
    }

    #[test]
    fn substrate_arp_coupling_strong() {
        let c = default_coupling_matrix();
        let n = SubstrateNode::COUNT;
        // ARP → Substrate должно быть strong (lineage rebuilds cell)
        let w = c[SubstrateNode::ARP.idx() * n + SubstrateNode::Substrate.idx()];
        assert!(w > 0.5);
    }

    #[test]
    fn binarisation_threshold() {
        let ns_high = NodeState::new(SubstrateNode::PolarRec, 0.8);
        let ns_low = NodeState::new(SubstrateNode::PolarRec, 0.3);
        let ns_edge = NodeState::new(SubstrateNode::PolarRec, 0.5);
        assert!(ns_high.on);
        assert!(!ns_low.on);
        assert!(ns_edge.on); // 0.5 is ON (≥ threshold)
    }

    #[test]
    fn node_count_matches_enum() {
        assert_eq!(SubstrateNode::COUNT, SubstrateNode::all().len());
    }
}
