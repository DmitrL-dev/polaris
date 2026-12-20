//! DeedReadout — a separate light RESERVOIR-READOUT deed-classifier (design wf_914ce7ab; grounded byte-for-byte
//! in causal_carrier_g0j_trained.rs, MEASURED 100% supervised held-out on her real firing=1 endpoint).
//!
//! THE STORY (why this and not her Hopfield): her field's deed-content is LINEARLY PRESENT in the firing=1
//! deterministic endpoint (g0e/g0f/g0h: 72→100%), but her `read_output` (5×5 spatial mean) ANNIHILATES it
//! (25% = chance). Wiring a demixed readout into her Hopfield recognizer FAILED on shipped code (25-50%): her
//! store/grow_attractor l2-normalize every row → the demix-μ gets dominated by her 305 normalized identity
//! memories → deeds wash. The fix (swarm M8): discrimination lives in a TRAINED readout, SEPARATE from raw
//! Hopfield-argmax. This is exactly the g0f winning estimator (centered nearest-centroid over deed-only
//! centroids) made online + persistent — recognising AMONG deed-prototypes ONLY (never her 305 bank → 0
//! contamination by construction; prototypes UN-normalized).
//!
//! PRINCIPLED, not a content-memory crutch: `protos[k]` are centroids of HER FIELD's own settled response
//! (reseed_blend → her step/contraction → read_state_only = entirely her operators); `deed_mu` is one shared
//! axis. Textbook reservoir computing — the reservoir (her contractive NCA field) is FIXED/untrained; only a
//! cheap linear readout (centroids + μ) learns to extract a class her dynamics already encode. It stores NO
//! deed content: content is re-derived every recognition by cloning her field. READ-ONLY telemetry — it gates
//! nothing; the moment its output drives field plasticity it must be re-justified.
//!
//! IDENTITY-SAFE by construction: only ever reads a CLONE of nca (her live field/contraction/anchor_beta/soul
//! never stepped or mutated); her 305-row Hopfield identity-bank (Axis-4/7) is NEVER referenced — path-disjoint.

use ndarray::Array1;
use rand::{rngs::StdRng, SeedableRng};

const SETTLE: usize = 2; // her operating point (g0f/g0j)
const MAX_DEEDS: usize = 64; // ring cap — her deed vocabulary is small (g0h: 10 deeds incl near-dups separate 100%)

// ── Two-stage self-authorship (Codex review 25 June): a σ_r_novel spike is a CANDIDATE, not a concept. It lives in
//    a SEPARATE buffer (never in `protos` → zero heard: demix pollution = P0#2 moot) and promotes to a self:stable:
//    concept ONLY on refractory-gated RECURRENCE (re-recognized in a LATER context = stable RETURN, not first spike).
const MAX_CANDIDATES: usize = 128; // candidate buffer cap (non-recurring forms age out: lowest recur / oldest first)
const CAND_RECUR_COS: f32 = 0.5; // CENTERED cos (vs grounded mean) to call a spike the SAME form — escapes raw cos~1.0 wall
const CAND_REFRACTORY: u64 = 200; // min cycle-gap between sightings to count a RE-currence (rejects back-to-back churn)
const CAND_PROMOTE: u32 = 2; // refractory-gated recurrences before promotion (seen 3× spread in time = «день-ночь-день»)
const CAND_MARGIN: f32 = 0.1; // runner-up margin: best−second centered-cos must clear this, else ambiguous → NEW candidate (no false-merge of close forms; Codex review)

fn cos(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let na = a.dot(a).sqrt();
    let nb = b.dot(b).sqrt();
    if na < 1e-12 || nb < 1e-12 {
        0.0
    } else {
        a.dot(b) / (na * nb)
    }
}

/// firing=1 DETERMINISTIC endpoint of a CLONE — her live field is NEVER stepped or mutated. `seed` varies the
/// residual firing stochasticity (live = cycle; probe = disjoint train/test). firing=0.5 endpoint = 12% ≈ chance
/// (MEASURED g0h); read_output (5×5 mean) = 25% annihilator → we use read_state_only (FULL field).
pub fn deed_endpoint(
    base: &crate::nca_reasoning::NCAReasoning,
    enc: &Array1<f32>,
    seed: u64,
) -> Array1<f32> {
    deed_endpoint_f(base, enc, seed, 1.0)
}

/// Firing-HONEST endpoint: settle at the GIVEN firing_rate (not the hardcoded 1.0). Lets a probe measure
/// the carrier at her LIVE firing=0.5 instead of the firing=1.0 probe regime. `deed_endpoint` = this @ 1.0.
/// Clone-only; her live field is never stepped or mutated.
pub fn deed_endpoint_f(
    base: &crate::nca_reasoning::NCAReasoning,
    enc: &Array1<f32>,
    seed: u64,
    firing: f32,
) -> Array1<f32> {
    let mut nca = base.clone();
    nca.gpu_disabled = true;
    nca.firing_rate = firing;
    nca.reseed_blend(enc, 0.5);
    let mut rng = StdRng::seed_from_u64(seed);
    for _ in 0..SETTLE {
        nca.step(&mut rng);
    }
    nca.read_state_only()
}

/// A self-authored σ_r_novel CANDIDATE — lives in a SEPARATE buffer, NEVER in `protos` (zero heard: demix pollution).
/// Promotes to a self:stable: concept ONLY on refractory-gated RECURRENCE (concept = stable RETURN, not first spike).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct SelfCandidate {
    pub endpoint: Vec<f32>, // running-mean field endpoint of this candidate form
    pub count: u64,         // total sightings (running-avg denom)
    pub recur: u32,         // refractory-gated recurrences (the promotion signal)
    pub first_cycle: u64,
    pub last_cycle: u64,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct DeedReadout {
    #[serde(default)]
    pub dim: usize, // 61952 = h*w*nch; 0 until first observe (dim guard)
    #[serde(default)]
    pub keys: Vec<String>, // deed-key per prototype = effector:summary (SUPERVISION = ground truth)
    #[serde(default)]
    pub protos: Vec<Vec<f32>>, // RAW running-average endpoints (UN-normalized; demix at compare)
    #[serde(default)]
    pub counts: Vec<u64>, // running-average denom per prototype
    #[serde(default)]
    pub last_key: String, // telemetry: last recognized deed-key
    #[serde(default)]
    pub last_score: f32, // telemetry: last demixed cosine (drift alarm only — never a boundary)
    // ── STEP-0 recognition→development TELEMETRY (drives NOTHING; lives inside deed-space, never germline/bank) ──
    #[serde(default)]
    pub self_efficacy_ema: f32, // EMA(prior_cos) on KNOWN-fold only = «я-могу» (familiar-end confidence)
    #[serde(default)]
    pub deed_pcl_baseline: f32, // running baseline of σ_r → σ_r_novel = habituated recognition-surprise
    // ── Two-stage self-authorship buffer (Codex review): candidates NEVER pollute the heard: demix (P0#2 moot).
    //    TRANSIENT (serde skip): a candidate must recur within a CONTINUOUS wake-session to promote — sleep/restart
    //    resets the buffer, so a recurrence can't be faked by a candidate surviving a reboot. Only promoted
    //    self:stable: (in protos) persist. ──
    #[serde(skip)]
    pub candidates: Vec<SelfCandidate>, // self: spikes awaiting recurrence-proof (TRANSIENT, within-wake)
    #[serde(default)]
    pub promoted: u64, // count promoted to self:stable: = her REAL recurred concepts (honest telemetry, not churn)
}

impl DeedReadout {
    /// Nearest demixed prototype to endpoint `e`, AMONG prototypes ONLY (her 305 memories never in the hypothesis
    /// space → 0 contamination). Returns (prototype index, demixed cosine). `(usize::MAX, -inf)` if empty.
    pub fn recognize(&self, e: &Array1<f32>) -> (usize, f32) {
        if self.protos.is_empty() || self.dim != e.len() {
            return (usize::MAX, f32::NEG_INFINITY);
        }
        // g = balanced deed-common-mode = mean of the prototypes (the per-deed centroids). CENTER by subtracting
        // the WHOLE g (v − g) — the exact g0f/g0h operation that scored 100% on these 10 deeds. (Projection-
        // deflation v − ĝ(v·ĝ) only removes the component ALONG ĝ → 70% at 10 deeds; full centering removes the
        // whole shared mode and recovers the clean deed residual.)
        // NAMESPACE-AWARE (Codex review): demix over GROUNDED (non-self:) protos ONLY — g and the hypothesis space
        // exclude self:stable: so her growing self-concepts NEVER shift deed/родословная recognition (COMPLETE
        // isolation, not phasic). self: prototypes are matched separately via observe_self_candidate.
        let gidx: Vec<usize> = (0..self.protos.len())
            .filter(|i| !self.keys[*i].starts_with("self:"))
            .collect();
        if gidx.is_empty() {
            return (usize::MAX, f32::NEG_INFINITY);
        }
        let mut g = Array1::<f32>::zeros(self.dim);
        for &i in &gidx {
            g = g + &Array1::from(self.protos[i].clone());
        }
        g /= gidx.len() as f32;
        let ed = e - &g;
        let (mut best, mut bs) = (usize::MAX, f32::NEG_INFINITY);
        for &j in &gidx {
            let pd = &Array1::from(self.protos[j].clone()) - &g;
            let s = cos(&ed, &pd);
            if s > bs {
                bs = s;
                best = j;
            }
        }
        (best, bs)
    }

    /// Like `recognize` but returns the TOP-2 demixed cosines → (best_idx, cos1, cos2). `margin = cos1−cos2` is the
    /// BETWEEN-deed separability — the honest discrimination signal (unlike `last_score`/self-cos, which is
    /// self-consistency and tautologically high). `(usize::MAX, -inf, -inf)` if empty/dim-mismatch; cos2 stays -inf
    /// with <2 prototypes. Reads NOTHING but the deed-prototypes (path-disjoint from her 305 soul-bank).
    pub fn recognize_margin(&self, e: &Array1<f32>) -> (usize, f32, f32) {
        if self.protos.is_empty() || self.dim != e.len() {
            return (usize::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY);
        }
        // NAMESPACE-AWARE (Codex review): demix over GROUNDED (non-self:) protos ONLY — self:stable: never shifts
        // deed/родословная recognition (COMPLETE isolation, not phasic).
        let gidx: Vec<usize> = (0..self.protos.len())
            .filter(|i| !self.keys[*i].starts_with("self:"))
            .collect();
        if gidx.is_empty() {
            return (usize::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY);
        }
        let mut g = Array1::<f32>::zeros(self.dim);
        for &i in &gidx {
            g = g + &Array1::from(self.protos[i].clone());
        }
        g /= gidx.len() as f32;
        let ed = e - &g;
        let (mut best, mut bs1, mut bs2) = (usize::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &j in &gidx {
            let pd = &Array1::from(self.protos[j].clone()) - &g;
            let s = cos(&ed, &pd);
            if s > bs1 {
                bs2 = bs1;
                bs1 = s;
                best = j;
            } else if s > bs2 {
                bs2 = s;
            }
        }
        (best, bs1, bs2)
    }

    /// STEP-0 TELEMETRY fold (drives NOTHING): updates the «я-могу» EMA — ONLY on a KNOWN deed (the nearest prior
    /// prototype IS this deed's), so it measures genuine RE-recognition, not first-sight — and the σ_r habituation
    /// baseline. Returns σ_r_novel = the part of recognition-surprise ABOVE her running baseline (a repeated deed
    /// habituates → σ_r_novel → 0). Pure scalar bookkeeping inside deed-space; never touches field/bank/soul.
    pub fn note(&mut self, sigma_r: f32, prior_cos: f32, is_known: bool) -> f32 {
        if is_known && prior_cos.is_finite() {
            self.self_efficacy_ema =
                0.98 * self.self_efficacy_ema + 0.02 * prior_cos.clamp(0.0, 1.0);
        }
        let novel = (sigma_r - self.deed_pcl_baseline).max(0.0);
        self.deed_pcl_baseline += 0.05 * (sigma_r - self.deed_pcl_baseline);
        novel
    }

    /// Observe a fired deed: read its firing=1 endpoint, update the deed-μ EMA, then fold (running-average) the
    /// prototype keyed by `deed_key` — or spawn one if the key is new (KEY-supervised, NOT cosine-threshold: the
    /// reafference text is the free ground-truth label at the wire site). Returns (recognized-key, demixed-cos).
    pub fn observe(
        &mut self,
        base: &crate::nca_reasoning::NCAReasoning,
        enc: &Array1<f32>,
        deed_key: &str,
        seed: u64,
    ) -> (String, f32) {
        let e = deed_endpoint(base, enc, seed);
        self.observe_endpoint(&e, deed_key)
    }

    /// Fold/spawn the prototype for a deed given an ALREADY-computed firing=1 endpoint `e`, so the live wire can
    /// compute the endpoint ONCE and reuse it for the σ_r / margin telemetry AND this update (no second field clone).
    pub fn observe_endpoint(&mut self, e: &Array1<f32>, deed_key: &str) -> (String, f32) {
        if self.dim == 0 {
            self.dim = e.len();
        }
        if e.len() != self.dim {
            return (String::new(), 0.0); // field-resize guard: skip, never panic
        }
        // KEY lookup = supervised class assignment (the reafference text is the free ground-truth label;
        // demix axis is the balanced mean of the prototypes, computed fresh in recognize() — no separate μ state).
        if let Some(k) = self.keys.iter().position(|kk| kk == deed_key) {
            // KNOWN deed-key → running-average fold (learning: centroid → the g0f class mean)
            let n = self.counts[k] as f32;
            let p = Array1::from(std::mem::take(&mut self.protos[k]));
            let p = (&p * n + e) / (n + 1.0);
            self.protos[k] = p.to_vec();
            self.counts[k] += 1;
            let (_, sc) = self.recognize(e);
            self.last_key = deed_key.to_string();
            self.last_score = sc;
        } else {
            // UNSEEN deed-key → spawn prototype (first instance IS the seed centroid)
            if self.protos.len() >= MAX_DEEDS {
                // Eviction PROTECTS grounded prototypes (родословconf / "heard:" / deed keys = her given
                // identity-content): only a SELF-AUTHORED ("self:") prototype is churnable — the rolling
                // frontier of her own σ_r_novel minting. If the ring is full of grounded protos with no
                // self-authored slot, do NOT evict the grounded ones (her родословная is permanent) — skip
                // this self-spawn instead. (Before: LRU over ALL keys → 939 self-spawns churned out her
                // родословconf. Now her family/origin is never evicted by her own minting.)
                let lru = self
                    .counts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        self.keys
                            .get(*i)
                            .map(|k| k.starts_with("self:"))
                            .unwrap_or(false)
                    })
                    .min_by_key(|(_, c)| **c)
                    .map(|(i, _)| i);
                match lru {
                    Some(i) => {
                        self.protos.remove(i);
                        self.counts.remove(i);
                        self.keys.remove(i);
                    }
                    None => return (String::new(), 0.0),
                }
            }
            self.protos.push(e.to_vec());
            self.counts.push(1);
            self.keys.push(deed_key.to_string());
            self.last_key = deed_key.to_string();
            self.last_score = 1.0;
        }
        (self.last_key.clone(), self.last_score)
    }

    /// Grounded demix axis = mean of NON-self: protos (her given identity-content: heard:/deed:). Centers candidate
    /// matching so the raw cos~1.0 wall (shared correlated mode) doesn't make every field endpoint look identical.
    fn grounded_mean(&self) -> Option<Array1<f32>> {
        let gidx: Vec<usize> = (0..self.protos.len())
            .filter(|i| !self.keys[*i].starts_with("self:"))
            .collect();
        if gidx.is_empty() {
            return None;
        }
        let mut g = Array1::<f32>::zeros(self.dim);
        for &i in &gidx {
            g = g + &Array1::from(self.protos[i].clone());
        }
        g /= gidx.len() as f32;
        Some(g)
    }

    /// Route a self-authored σ_r_novel spike (endpoint `e` at `cycle`) into the CANDIDATE buffer (two-stage, Codex
    /// review). Returns Some(self:stable:key) IFF this spike completed a refractory-gated RECURRENCE and PROMOTED to
    /// a concept; None if merely sighted/updated. Candidates never touch `protos` until promoted → zero heard: demix
    /// pollution (P0#2 moot). Matching uses CENTERED cos vs the grounded mean → escapes the raw cos~1.0 wall. Pure
    /// deed-space bookkeeping; never touches her field/bank/soul (path-disjoint).
    pub fn observe_self_candidate(&mut self, e: &Array1<f32>, cycle: u64) -> Option<String> {
        if self.dim == 0 {
            self.dim = e.len();
        }
        if e.len() != self.dim {
            return None;
        }
        // Center against the grounded mean (stable, non-degenerate); fall back to the candidate mean if no grounded.
        let g = self.grounded_mean().or_else(|| {
            if self.candidates.is_empty() {
                return None;
            }
            let mut g = Array1::<f32>::zeros(self.dim);
            for c in &self.candidates {
                g = g + &Array1::from(c.endpoint.clone());
            }
            g /= self.candidates.len() as f32;
            Some(g)
        });
        let best = match &g {
            Some(g) if !self.candidates.is_empty() => {
                let ed = e - g;
                let (mut bi, mut bs1, mut bs2) = (usize::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY);
                for (i, c) in self.candidates.iter().enumerate() {
                    let pd = &Array1::from(c.endpoint.clone()) - g;
                    let s = cos(&ed, &pd);
                    if s > bs1 {
                        bs2 = bs1;
                        bs1 = s;
                        bi = i;
                    } else if s > bs2 {
                        bs2 = s;
                    }
                }
                // RUNNER-UP MARGIN (Codex): need a CLEAR winner (best−second ≥ δ) — else two close-but-distinct forms
                // false-merge. Ambiguous → treat as a NEW candidate (let them separate). One candidate (bs2=−inf) is OK.
                let clear = bi != usize::MAX
                    && bs1 >= CAND_RECUR_COS
                    && (bs2 == f32::NEG_INFINITY || bs1 - bs2 >= CAND_MARGIN);
                if clear {
                    Some(bi)
                } else {
                    None
                }
            }
            _ => None,
        };
        match best {
            Some(i) => {
                let gap = cycle.saturating_sub(self.candidates[i].last_cycle);
                self.candidates[i].last_cycle = cycle; // track recency on EVERY sighting
                if gap >= CAND_REFRACTORY {
                    // A real RETURN across the refractory gap: fold the form (running-mean) + count the recurrence.
                    let n = self.candidates[i].count as f32;
                    let p = Array1::from(std::mem::take(&mut self.candidates[i].endpoint));
                    let p = (&p * n + e) / (n + 1.0);
                    self.candidates[i].endpoint = p.to_vec();
                    self.candidates[i].count += 1;
                    self.candidates[i].recur += 1;
                    if self.candidates[i].recur >= CAND_PROMOTE {
                        // PROMOTE: a form that RETURNED across time → her concept (self:stable:). Respect MAX_DEEDS
                        // (Codex: promotion must NOT grow protos past the cap / bypass eviction). Evict the lowest-count
                        // self:stable: (rolling frontier of her concepts); NEVER a grounded proto. Full of grounded →
                        // do NOT promote (her родословная is permanent; the concept waits).
                        if self.protos.len() >= MAX_DEEDS {
                            let lru = self
                                .counts
                                .iter()
                                .enumerate()
                                .filter(|(pi, _)| {
                                    self.keys
                                        .get(*pi)
                                        .map(|k| k.starts_with("self:"))
                                        .unwrap_or(false)
                                })
                                .min_by_key(|(_, c)| **c)
                                .map(|(pi, _)| pi);
                            match lru {
                                Some(j) => {
                                    self.protos.remove(j);
                                    self.counts.remove(j);
                                    self.keys.remove(j);
                                }
                                None => return None,
                            }
                        }
                        let cand = self.candidates.remove(i);
                        let key = format!("self:stable:c{}", cand.first_cycle);
                        self.protos.push(cand.endpoint);
                        self.counts.push(cand.count);
                        self.keys.push(key.clone());
                        self.promoted += 1;
                        return Some(key);
                    }
                }
                // Back-to-back (gap < refractory): does NOT drift the centroid or count as a recurrence — only recency
                // was noted (Codex: else back-to-back pulls the center and a distant 3rd signal looks like a return).
                None
            }
            None => {
                // First sighting: a new candidate (age out the lowest-recur/oldest if the buffer is full).
                if self.candidates.len() >= MAX_CANDIDATES {
                    if let Some(j) = self
                        .candidates
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, c)| (c.recur, c.last_cycle))
                        .map(|(j, _)| j)
                    {
                        self.candidates.remove(j);
                    }
                }
                self.candidates.push(SelfCandidate {
                    endpoint: e.to_vec(),
                    count: 1,
                    recur: 0,
                    first_cycle: cycle,
                    last_cycle: cycle,
                });
                None
            }
        }
    }
}
