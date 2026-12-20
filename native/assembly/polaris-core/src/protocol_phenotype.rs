// protocol_phenotype.rs — Adaptive Protocol Evolution Module
//
// Genetic algorithm that evolves network traffic patterns to evade DPI.
// Each organism in the swarm tests a unique "phenotype" — a combination of:
// - Packet timing patterns (inter-arrival distribution)
// - Packet size distribution
// - Retransmission patterns
// - TLS fingerprint parameters (JA3/JA4 components)
//
// Successful phenotypes are propagated through meiosis.
// Failed phenotypes (blocked by DPI) trigger pain signal → immediate adaptation.
//
// Architecture:
//   ProtocolPhenotype ←→ FilterPredictor ←→ ImmuneSystem
//                    ↕
//               TrafficShaper (actual packet modification)

use rand::Rng;

/// Box-Muller gaussian sample (avoids rand_distr dependency)
fn gaussian(rng: &mut impl Rng, mean: f32, stddev: f32) -> f32 {
    let u1: f64 = rng.gen_range(0.0001..1.0);
    let u2: f64 = rng.gen_range(0.0..std::f64::consts::TAU);
    let z = (-2.0 * u1.ln()).sqrt() * u2.cos();
    mean + stddev * z as f32
}

/// A protocol phenotype — one candidate traffic pattern
#[derive(Clone, Debug)]
pub struct ProtocolPhenotype {
    /// Unique ID for this phenotype
    pub id: u64,
    /// Organism ID that owns this phenotype
    pub org_id: usize,

    // ─── Timing Genes ────────────────────────────────────────────────────
    /// Mean inter-packet delay (ms)
    pub timing_mean_ms: f32,
    /// Jitter stddev (ms) — variance in packet timing
    pub timing_jitter_ms: f32,
    /// Burst probability — chance of sending multiple packets rapidly
    pub burst_probability: f32,
    /// Burst size range [min, max]
    pub burst_size: (usize, usize),

    // ─── Size Genes ──────────────────────────────────────────────────────
    /// Target packet size distribution mean (bytes)
    pub size_mean: usize,
    /// Packet size variance
    pub size_variance: f32,
    /// Padding strategy: 0=none, 1=random, 2=pad-to-mtu, 3=mimic-https
    pub padding_strategy: u8,

    // ─── TLS Fingerprint Genes ───────────────────────────────────────────
    /// Cipher suite order (indices into standard list)
    pub cipher_order: Vec<u8>,
    /// Extensions order
    pub extension_order: Vec<u8>,
    /// Supported curves
    pub supported_curves: Vec<u8>,
    /// ALPN protocols
    pub alpn: Vec<String>,

    // ─── Fitness ─────────────────────────────────────────────────────────
    /// Success rate: packets that passed DPI / total packets
    pub fitness: f32,
    /// Total packets sent with this phenotype
    pub total_sent: u64,
    /// Packets that were blocked/RST'd
    pub blocked: u64,
    /// Pain signal: accumulated DPI detection events
    pub pain: f32,
    /// Generation number
    pub generation: u32,
}

impl Default for ProtocolPhenotype {
    fn default() -> Self {
        Self {
            id: 0,
            org_id: 0,
            // Chrome 133 baseline timing
            timing_mean_ms: 50.0,
            timing_jitter_ms: 15.0,
            burst_probability: 0.1,
            burst_size: (2, 5),
            // Standard HTTPS-like sizes
            size_mean: 1200,
            size_variance: 300.0,
            padding_strategy: 3, // mimic-https
            // Chrome 133 TLS fingerprint
            cipher_order: vec![0x13, 0x01, 0x13, 0x02, 0x13, 0x03],
            extension_order: vec![0x00, 0x17, 0x33, 0x2b],
            supported_curves: vec![0x1d, 0x17, 0x18],
            alpn: vec!["h2".into(), "http/1.1".into()],
            fitness: 1.0,
            total_sent: 0,
            blocked: 0,
            pain: 0.0,
            generation: 0,
        }
    }
}

impl ProtocolPhenotype {
    /// Create a new random phenotype seeded from Chrome 133 baseline
    pub fn new_random(org_id: usize, generation: u32) -> Self {
        let mut rng = rand::thread_rng();
        let mut p = Self::default();
        p.id = rng.gen();
        p.org_id = org_id;
        p.generation = generation;

        // Mutate timing genes ±20%
        p.timing_mean_ms *= 1.0 + rng.gen_range(-0.2..0.2);
        p.timing_jitter_ms *= 1.0 + rng.gen_range(-0.3..0.3);
        p.burst_probability = (p.burst_probability + rng.gen_range(-0.05..0.05)).clamp(0.0, 0.3);

        // Mutate size genes ±15%
        p.size_mean = ((p.size_mean as f32) * (1.0 + rng.gen_range(-0.15..0.15))) as usize;
        p.size_variance *= 1.0 + rng.gen_range(-0.2..0.2);

        // Randomly shuffle cipher/extension order (simulates different browser profiles)
        if rng.gen_bool(0.3) {
            p.cipher_order.swap(0, 1);
        }

        p
    }

    /// Sexual recombination: crossover two phenotypes (meiosis)
    pub fn crossover(parent_a: &Self, parent_b: &Self, generation: u32) -> Self {
        let mut rng = rand::thread_rng();
        let mut child = Self::default();
        child.id = rng.gen();
        child.org_id = parent_a.org_id;
        child.generation = generation;

        // Crossover: randomly pick genes from each parent
        child.timing_mean_ms = if rng.gen_bool(0.5) {
            parent_a.timing_mean_ms
        } else {
            parent_b.timing_mean_ms
        };
        child.timing_jitter_ms = if rng.gen_bool(0.5) {
            parent_a.timing_jitter_ms
        } else {
            parent_b.timing_jitter_ms
        };
        child.burst_probability = if rng.gen_bool(0.5) {
            parent_a.burst_probability
        } else {
            parent_b.burst_probability
        };
        child.size_mean = if rng.gen_bool(0.5) {
            parent_a.size_mean
        } else {
            parent_b.size_mean
        };
        child.padding_strategy = if rng.gen_bool(0.5) {
            parent_a.padding_strategy
        } else {
            parent_b.padding_strategy
        };
        child.cipher_order = if rng.gen_bool(0.5) {
            parent_a.cipher_order.clone()
        } else {
            parent_b.cipher_order.clone()
        };

        // Mutation (5% chance per gene)
        if rng.gen_bool(0.05) {
            child.timing_mean_ms *= 1.0 + rng.gen_range(-0.3..0.3);
        }
        if rng.gen_bool(0.05) {
            child.size_mean =
                ((child.size_mean as f32) * (1.0 + rng.gen_range(-0.2..0.2))) as usize;
        }

        child
    }

    /// Record a packet outcome
    pub fn record_outcome(&mut self, blocked: bool) {
        self.total_sent += 1;
        if blocked {
            self.blocked += 1;
            self.pain += 1.0;
        }
        // Update fitness as exponential moving average
        let outcome = if blocked { 0.0 } else { 1.0 };
        self.fitness = self.fitness * 0.99 + outcome * 0.01;
    }

    /// Get pain level (0.0 = no pain, 1.0+ = severe)
    pub fn pain_level(&self) -> f32 {
        if self.total_sent == 0 {
            return 0.0;
        }
        self.blocked as f32 / self.total_sent as f32
    }

    /// Check if this phenotype should be replaced (too much pain)
    pub fn should_evolve(&self) -> bool {
        self.total_sent > 100 && self.pain_level() > 0.1
    }

    /// Generate packet timing for next transmission (ms to wait)
    pub fn next_timing(&self) -> f32 {
        let mut rng = rand::thread_rng();
        let base = self.timing_mean_ms;
        let jitter = gaussian(&mut rng, 0.0, self.timing_jitter_ms);
        (base + jitter).max(1.0)
    }

    /// Generate packet size for next transmission
    pub fn next_size(&self) -> usize {
        let mut rng = rand::thread_rng();
        let jitter = gaussian(&mut rng, 0.0, self.size_variance);
        ((self.size_mean as f32 + jitter) as usize).clamp(64, 1460)
    }
}

/// Population manager for protocol phenotypes across the swarm
pub struct PhenotypePool {
    /// Active phenotypes (one per organism)
    pub active: Vec<ProtocolPhenotype>,
    /// Graveyard: failed phenotypes for analysis
    pub graveyard: Vec<ProtocolPhenotype>,
    /// Best phenotype ever seen
    pub champion: Option<ProtocolPhenotype>,
    /// Current generation
    pub generation: u32,
}

impl PhenotypePool {
    pub fn new(num_organisms: usize) -> Self {
        let active: Vec<_> = (0..num_organisms)
            .map(|i| ProtocolPhenotype::new_random(i, 0))
            .collect();
        Self {
            active,
            graveyard: Vec::new(),
            champion: None,
            generation: 0,
        }
    }

    /// Evolve: replace weak phenotypes with offspring of strong ones
    pub fn evolve(&mut self) {
        self.generation += 1;

        // Find best and worst
        let mut best_idx = 0;
        let mut worst_idx = 0;
        for (i, p) in self.active.iter().enumerate() {
            if p.fitness > self.active[best_idx].fitness {
                best_idx = i;
            }
            if p.fitness < self.active[worst_idx].fitness {
                worst_idx = i;
            }
        }

        // Update champion
        if self.champion.is_none()
            || self.active[best_idx].fitness > self.champion.as_ref().unwrap().fitness
        {
            self.champion = Some(self.active[best_idx].clone());
        }

        // Replace worst with crossover of best + random survivor
        if self.active[worst_idx].should_evolve() && self.active.len() > 1 {
            let other_idx = if best_idx == 0 { 1 } else { 0 };
            let child = ProtocolPhenotype::crossover(
                &self.active[best_idx],
                &self.active[other_idx],
                self.generation,
            );

            // Bury the dead
            self.graveyard.push(self.active[worst_idx].clone());
            if self.graveyard.len() > 100 {
                self.graveyard.remove(0);
            }

            self.active[worst_idx] = child;
            eprintln!(
                "[PHENOTYPE] Gen {} → replaced Org-{} (fitness={:.3}, pain={:.3})",
                self.generation,
                worst_idx,
                self.active[worst_idx].fitness,
                self.active[worst_idx].pain_level()
            );
        }
    }
}
