//! Fractal / scale-free memory topology — Sprint #62 item 3 (Qwen #005-V).
//!
//! # Зачем существует
//!
//! Биологическая память не однородна (West, Brown, Enquist 1997). Паттерны
//! на timescale секунд (working memory), минут (episodic), дней
//! (consolidated), месяцев (semantic), лет (core identity) связаны через
//! scale-free topology с power-law degree distribution P(k) ~ k^(-γ),
//! γ ≈ 2.5.
//!
//! Polaris сейчас имеет **линейную иерархию** памяти: working → episodic
//! → attractor → seed. O(N) retrieval через scan. WBE-laws говорят
//! оптимальная сеть памяти имеет:
//!
//!   * **Hub nodes** (high-degree) — central concepts что connected к many
//!     others. Аналог prefrontal cortex hubs.
//!   * **Leaf nodes** (low-degree) — specialised concepts. Аналог
//!     specialised sensory neurons.
//!   * **Small-world property** (Watts-Strogatz 1998): average path length
//!     O(log N) через high clustering + few long-range edges. Любые два
//!     concepts reachable за ~10 hops в 1M-node network.
//!
//! # Свойства fractal memory
//!
//! 1. **O(log N) retrieval** через short random walk от entry point к
//!    target concept. Не O(N) scan.
//!
//! 2. **Multi-timescale consolidation** — patterns на разных уровнях
//!    consolidate parallel (working memory feeds episodic feeds semantic
//!    одновременно, не sequentially).
//!
//! 3. **Graceful forgetting** — pruning хвоста degree distribution (leaf
//!    nodes) preserves hub structure. Catastrophic forgetting исключается
//!    топологически.
//!
//! 4. **Power-law preferred attachment** — новые concepts attach к existing
//!    nodes пропорционально degree (Barabási-Albert model). Это автоматически
//!    generates power-law degree distribution.
//!
//! # Связь с другими модулями
//!
//! Дополняет:
//!   * **Hopfield** — fixed-size attractor basins (small, identity-anchored)
//!   * **Hebbian DNC** — large-capacity associative memory (linear addressing)
//!   * **Fractal memory** — relational topology between concepts. Не storage,
//!     а **structure of connectivity**.
//!
//! Когда Polaris хочет «recall all concepts related к X»:
//!   * Hebbian DNC: содержит X's embedding
//!   * Fractal memory: возвращает X's neighbors (concepts most related)
//!   * Random walk от X: достигает semantically distant concepts за O(log N)
//!
//! # Реализация: CSR sparse adjacency
//!
//! Compressed Sparse Row format — стандартный для sparse graphs:
//!   * `row_offsets[i]` — index в `edges` где начинаются edges из node i
//!   * `edges[k]` — destination node id
//!   * `weights[k]` — edge weight (similarity, frequency, etc.)
//!
//! Для N=65K, avg degree 10 → 650K edges × (u32 + f32) = ~5 MB. Cheap.
//!
//! # References
//!
//! - West, Brown, Enquist, "A general model for the origin of allometric
//!   scaling laws in biology" (Science 1997)
//! - Watts, Strogatz, "Collective dynamics of small-world networks"
//!   (Nature 1998)
//! - Barabási, Albert, "Emergence of scaling in random networks"
//!   (Science 1999)
//! - Kozlov 2024 «Fractal memory in biological systems»

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Default expected gamma exponent для power-law P(k) ~ k^(-γ). Biological
/// brains: γ ≈ 2.5. Stochastic networks: 2 ≤ γ ≤ 3.
pub const DEFAULT_GAMMA: f32 = 2.5;

/// Default rewiring probability для Watts-Strogatz model. 0.05-0.1 даёт
/// strong small-world property (high clustering + low path length).
pub const DEFAULT_REWIRE_PROB: f32 = 0.10;

/// Maximum random walk steps per retrieval. O(log N) bound — для N=65536
/// log2(65536) = 16. Pad slightly для convergence.
pub const DEFAULT_WALK_STEPS: usize = 20;

/// Edge weight floor — edges с weight below this pruned during cleanup.
pub const EDGE_WEIGHT_FLOOR: f32 = 1e-4;

/// Sparse adjacency graph в CSR format. Each node has neighbors + weights.
/// Mutable (edges can be added/removed/updated) but optimised для read-heavy
/// workload (retrieval > storage).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FractalMemory {
    /// Number of nodes (concepts) в network.
    pub n_nodes: usize,
    /// Adjacency list представлена как `Vec<Vec<(neighbor, weight)>>` для
    /// dynamic add/remove flexibility. CSR conversion возможна для read-only
    /// snapshots.
    pub adjacency: Vec<Vec<(u32, f32)>>,
    /// Hyperparameters.
    pub gamma_target: f32,
    pub rewire_prob: f32,
    pub walk_steps_default: usize,
    /// Telemetry — lifetime counters.
    pub total_edges_added: u64,
    pub total_walks_executed: u64,
    pub total_pruned_edges: u64,
}

impl FractalMemory {
    /// Construct empty memory — N nodes, zero edges. Use `init_watts_strogatz`
    /// или `init_barabasi_albert` для structured initialisation.
    pub fn new(n_nodes: usize) -> Self {
        Self {
            n_nodes,
            adjacency: vec![Vec::new(); n_nodes],
            gamma_target: DEFAULT_GAMMA,
            rewire_prob: DEFAULT_REWIRE_PROB,
            walk_steps_default: DEFAULT_WALK_STEPS,
            total_edges_added: 0,
            total_walks_executed: 0,
            total_pruned_edges: 0,
        }
    }

    /// Number of edges total (counts directed; для undirected each shows 2×).
    pub fn n_edges(&self) -> usize {
        self.adjacency.iter().map(|n| n.len()).sum()
    }

    /// Degree of node i (number of neighbors).
    pub fn degree(&self, i: usize) -> usize {
        if i >= self.n_nodes {
            return 0;
        }
        self.adjacency[i].len()
    }

    /// Get neighbors of node i. Returns empty slice если out-of-range.
    pub fn neighbors(&self, i: usize) -> &[(u32, f32)] {
        if i >= self.n_nodes {
            return &[];
        }
        &self.adjacency[i]
    }

    /// Add directed edge (u, v, weight). Если edge already exists, update weight
    /// (add к existing weight). Idempotent для weight=0.
    pub fn add_edge(&mut self, u: usize, v: usize, weight: f32) {
        if u >= self.n_nodes || v >= self.n_nodes || u == v || !weight.is_finite() {
            return;
        }
        // Check existing edge для increment.
        for (n, w) in self.adjacency[u].iter_mut() {
            if *n as usize == v {
                *w += weight;
                return;
            }
        }
        // New edge.
        self.adjacency[u].push((v as u32, weight));
        self.total_edges_added = self.total_edges_added.saturating_add(1);
    }

    /// Add undirected edge — adds both (u,v) and (v,u).
    pub fn add_undirected_edge(&mut self, u: usize, v: usize, weight: f32) {
        self.add_edge(u, v, weight);
        self.add_edge(v, u, weight);
    }

    /// **Watts-Strogatz** small-world initialisation. Each node connected к
    /// k nearest neighbors на ring, then rewire each edge с probability p.
    /// Generates high clustering + short path length.
    pub fn init_watts_strogatz<R: Rng + ?Sized>(&mut self, k: usize, p: f32, rng: &mut R) {
        if self.n_nodes < 2 || k == 0 {
            return;
        }
        // Clear existing.
        for adj in self.adjacency.iter_mut() {
            adj.clear();
        }
        let n = self.n_nodes;
        let half_k = k / 2;
        // Ring lattice — each node connected к k/2 neighbors on each side.
        for i in 0..n {
            for offset in 1..=half_k {
                let neighbor = (i + offset) % n;
                self.add_undirected_edge(i, neighbor, 1.0);
            }
        }
        // Rewire with probability p.
        let p_clamped = p.clamp(0.0, 1.0);
        for i in 0..n {
            let edges_snapshot: Vec<(u32, f32)> = self.adjacency[i].clone();
            for (old_neighbor, w) in edges_snapshot {
                if rng.gen::<f32>() < p_clamped {
                    // Remove old edge (both directions).
                    self.remove_edge(i, old_neighbor as usize);
                    self.remove_edge(old_neighbor as usize, i);
                    // Add new random edge.
                    let new_neighbor = rng.gen_range(0..n);
                    if new_neighbor != i {
                        self.add_undirected_edge(i, new_neighbor, w);
                    }
                }
            }
        }
    }

    /// **Barabási-Albert preferential attachment** — generates power-law
    /// degree distribution. Start с small seed cluster (m nodes fully
    /// connected). Add nodes one-by-one; each new node connects к m existing
    /// nodes с probability proportional к existing degree.
    pub fn init_barabasi_albert<R: Rng + ?Sized>(&mut self, m: usize, rng: &mut R) {
        if self.n_nodes <= m || m == 0 {
            return;
        }
        // Clear.
        for adj in self.adjacency.iter_mut() {
            adj.clear();
        }
        // Seed: fully-connected initial clique of m nodes.
        for i in 0..m {
            for j in (i + 1)..m {
                self.add_undirected_edge(i, j, 1.0);
            }
        }
        // Add remaining nodes via preferential attachment.
        for new_node in m..self.n_nodes {
            // Compute degree-weighted distribution over existing nodes.
            let existing: Vec<usize> = (0..new_node).collect();
            let degrees: Vec<f32> = existing
                .iter()
                .map(|&i| self.degree(i).max(1) as f32)
                .collect();
            let total: f32 = degrees.iter().sum();
            // Sample m distinct neighbors weighted by degree.
            let mut connected: Vec<usize> = Vec::with_capacity(m);
            for _ in 0..m {
                if connected.len() >= existing.len() {
                    break;
                }
                let target = rng.gen::<f32>() * total;
                let mut acc = 0.0;
                for &candidate in existing.iter() {
                    if connected.contains(&candidate) {
                        continue;
                    }
                    acc += degrees[candidate];
                    if acc >= target {
                        connected.push(candidate);
                        break;
                    }
                }
            }
            for &c in connected.iter() {
                self.add_undirected_edge(new_node, c, 1.0);
            }
        }
    }

    /// Remove directed edge (u, v).
    pub fn remove_edge(&mut self, u: usize, v: usize) {
        if u >= self.n_nodes {
            return;
        }
        self.adjacency[u].retain(|(n, _)| *n as usize != v);
    }

    /// **Random walk retrieval** — start at `start_node`, walk `max_steps`
    /// hops favouring high-weight edges. Returns visited node ids в order
    /// (включая start).
    ///
    /// O(walk_steps × avg_degree) per retrieval. Для small-world network
    /// O(log N) steps достигают любой узел.
    pub fn random_walk<R: Rng + ?Sized>(
        &mut self,
        start_node: usize,
        max_steps: usize,
        rng: &mut R,
    ) -> Vec<usize> {
        if start_node >= self.n_nodes {
            return vec![];
        }
        self.total_walks_executed = self.total_walks_executed.saturating_add(1);
        let mut visited = vec![start_node];
        let mut current = start_node;
        for _ in 0..max_steps {
            let nb = &self.adjacency[current];
            if nb.is_empty() {
                break;
            }
            // Weighted sample.
            let total_w: f32 = nb.iter().map(|(_, w)| w.max(0.0)).sum();
            if total_w <= 1e-9 {
                break;
            }
            let target = rng.gen::<f32>() * total_w;
            let mut acc = 0.0;
            let mut next = nb[0].0 as usize;
            for (n, w) in nb.iter() {
                acc += w.max(0.0);
                if acc >= target {
                    next = *n as usize;
                    break;
                }
            }
            visited.push(next);
            current = next;
        }
        visited
    }

    /// **BFS-based retrieval** — find shortest path к target node, return
    /// path length. Returns None если unreachable.
    pub fn shortest_path_length(&self, source: usize, target: usize) -> Option<usize> {
        if source >= self.n_nodes || target >= self.n_nodes {
            return None;
        }
        if source == target {
            return Some(0);
        }
        let mut visited = vec![false; self.n_nodes];
        let mut queue = std::collections::VecDeque::new();
        queue.push_back((source, 0usize));
        visited[source] = true;
        while let Some((node, dist)) = queue.pop_front() {
            for (nb, _) in self.adjacency[node].iter() {
                let nb_idx = *nb as usize;
                if nb_idx == target {
                    return Some(dist + 1);
                }
                if !visited[nb_idx] {
                    visited[nb_idx] = true;
                    queue.push_back((nb_idx, dist + 1));
                }
            }
        }
        None
    }

    /// **Prune low-weight edges** — removes edges с weight < threshold.
    /// Preserves network connectivity at high-confidence связях, frees
    /// memory.
    pub fn prune_low_weight_edges(&mut self) -> usize {
        let mut count = 0;
        for adj in self.adjacency.iter_mut() {
            let pre = adj.len();
            adj.retain(|(_, w)| *w >= EDGE_WEIGHT_FLOOR);
            count += pre - adj.len();
        }
        self.total_pruned_edges = self.total_pruned_edges.saturating_add(count as u64);
        count
    }

    /// **Decay edge weights** per cycle (use sparingly — full O(E) scan).
    pub fn decay_all_edges(&mut self, decay: f32) {
        let d = decay.clamp(0.0, 1.0);
        for adj in self.adjacency.iter_mut() {
            for (_, w) in adj.iter_mut() {
                *w *= d;
            }
        }
    }

    /// **Degree distribution** — returns histogram of node degrees.
    /// Index `d` = number of nodes с degree `d`.
    pub fn degree_distribution(&self) -> Vec<usize> {
        let max_deg = self.adjacency.iter().map(|n| n.len()).max().unwrap_or(0);
        let mut hist = vec![0; max_deg + 1];
        for adj in self.adjacency.iter() {
            hist[adj.len()] += 1;
        }
        hist
    }

    /// **Power-law fit check** — estimate gamma exponent от degree distribution.
    /// Returns Some(gamma_estimate) если sufficient data, иначе None.
    /// Simple log-log linear regression: log(P(k)) = -γ · log(k) + const.
    pub fn estimate_power_law_gamma(&self) -> Option<f32> {
        let dist = self.degree_distribution();
        // Collect (log k, log count) pairs для k > 0 и count > 0.
        let points: Vec<(f32, f32)> = dist
            .iter()
            .enumerate()
            .filter_map(|(k, &c)| {
                if k > 0 && c > 0 {
                    Some(((k as f32).ln(), (c as f32).ln()))
                } else {
                    None
                }
            })
            .collect();
        if points.len() < 3 {
            return None;
        }
        // Least-squares slope.
        let n = points.len() as f32;
        let sum_x: f32 = points.iter().map(|(x, _)| *x).sum();
        let sum_y: f32 = points.iter().map(|(_, y)| *y).sum();
        let sum_xx: f32 = points.iter().map(|(x, _)| x * x).sum();
        let sum_xy: f32 = points.iter().map(|(x, y)| x * y).sum();
        let denom = n * sum_xx - sum_x * sum_x;
        if denom.abs() < 1e-9 {
            return None;
        }
        let slope = (n * sum_xy - sum_x * sum_y) / denom;
        // gamma = -slope (negative because P(k) decreases с k).
        Some(-slope)
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn empty_memory_zero_edges() {
        let m = FractalMemory::new(100);
        assert_eq!(m.n_nodes, 100);
        assert_eq!(m.n_edges(), 0);
        for i in 0..100 {
            assert_eq!(m.degree(i), 0);
        }
    }

    #[test]
    fn add_undirected_edge_creates_both_directions() {
        let mut m = FractalMemory::new(4);
        m.add_undirected_edge(0, 1, 0.5);
        assert_eq!(m.degree(0), 1);
        assert_eq!(m.degree(1), 1);
        assert_eq!(m.neighbors(0)[0], (1, 0.5));
        assert_eq!(m.neighbors(1)[0], (0, 0.5));
    }

    #[test]
    fn add_edge_self_loop_rejected() {
        let mut m = FractalMemory::new(4);
        m.add_edge(0, 0, 0.5);
        assert_eq!(m.degree(0), 0);
    }

    #[test]
    fn add_edge_duplicate_increments_weight() {
        let mut m = FractalMemory::new(4);
        m.add_edge(0, 1, 0.5);
        m.add_edge(0, 1, 0.3);
        assert_eq!(m.degree(0), 1);
        assert_eq!(m.neighbors(0)[0], (1, 0.8));
    }

    #[test]
    fn watts_strogatz_correct_edge_count() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut m = FractalMemory::new(100);
        m.init_watts_strogatz(6, 0.0, &mut rng); // p=0 → pure ring, no rewire
                                                 // N=100, k=6 → each node connected к 6 neighbors (3 each side).
                                                 // Total undirected edges = 100 * 6 / 2 = 300. Directed = 600.
        assert_eq!(m.n_edges(), 600);
        for i in 0..100 {
            assert_eq!(m.degree(i), 6);
        }
    }

    #[test]
    fn watts_strogatz_with_rewiring_maintains_node_count() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut m = FractalMemory::new(100);
        m.init_watts_strogatz(6, 0.5, &mut rng);
        // After rewiring degrees may vary, but nodes still 100.
        assert_eq!(m.n_nodes, 100);
        // Average degree approximately preserved (some variance from rewiring).
        let avg_deg = m.n_edges() as f32 / 100.0;
        assert!(
            avg_deg > 4.0 && avg_deg < 7.0,
            "avg degree {} drift",
            avg_deg
        );
    }

    #[test]
    fn barabasi_albert_generates_power_law() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut m = FractalMemory::new(500);
        m.init_barabasi_albert(3, &mut rng);
        // gamma estimate должен быть near 2-3.
        let gamma = m.estimate_power_law_gamma();
        assert!(gamma.is_some());
        let g = gamma.unwrap();
        assert!(g > 1.0 && g < 5.0, "BA gamma {} not in plausible range", g);
    }

    #[test]
    fn shortest_path_finds_direct_connection() {
        let mut m = FractalMemory::new(4);
        m.add_undirected_edge(0, 1, 1.0);
        m.add_undirected_edge(1, 2, 1.0);
        m.add_undirected_edge(2, 3, 1.0);
        assert_eq!(m.shortest_path_length(0, 1), Some(1));
        assert_eq!(m.shortest_path_length(0, 3), Some(3));
        assert_eq!(m.shortest_path_length(0, 0), Some(0));
    }

    #[test]
    fn shortest_path_unreachable_returns_none() {
        let mut m = FractalMemory::new(4);
        m.add_undirected_edge(0, 1, 1.0);
        // 2-3 unconnected к 0-1.
        m.add_undirected_edge(2, 3, 1.0);
        assert_eq!(m.shortest_path_length(0, 2), None);
    }

    #[test]
    fn small_world_log_path_length() {
        // Watts-Strogatz network с rewiring should have short avg path.
        let mut rng = StdRng::seed_from_u64(42);
        let mut m = FractalMemory::new(200);
        m.init_watts_strogatz(8, 0.2, &mut rng);
        // Sample 20 random pairs; average path length должна быть ~log(200) ≈ 5-8.
        let mut sum = 0;
        let mut count = 0;
        for _ in 0..20 {
            let a = rng.gen_range(0..200);
            let b = rng.gen_range(0..200);
            if let Some(d) = m.shortest_path_length(a, b) {
                sum += d;
                count += 1;
            }
        }
        if count > 0 {
            let avg = sum as f32 / count as f32;
            assert!(avg < 15.0, "small-world avg path length {} too high", avg);
        }
    }

    #[test]
    fn random_walk_returns_visited_path() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut m = FractalMemory::new(10);
        // Star graph: node 0 connected к all others.
        for i in 1..10 {
            m.add_undirected_edge(0, i, 1.0);
        }
        let path = m.random_walk(0, 5, &mut rng);
        assert_eq!(path[0], 0);
        assert!(path.len() <= 6); // 1 start + max 5 steps
                                  // All visited nodes must be neighbors (или starting node).
        for &n in path.iter() {
            assert!(n < 10);
        }
    }

    #[test]
    fn random_walk_isolated_node_stays() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut m = FractalMemory::new(5);
        // Node 0 has no edges.
        let path = m.random_walk(0, 5, &mut rng);
        assert_eq!(path, vec![0]);
    }

    #[test]
    fn prune_low_weight_removes_below_floor() {
        let mut m = FractalMemory::new(4);
        m.add_undirected_edge(0, 1, 1.0); // keep
        m.add_undirected_edge(0, 2, 1e-6); // prune
        m.add_undirected_edge(1, 3, 0.5); // keep
        let pre_count = m.n_edges();
        let pruned = m.prune_low_weight_edges();
        assert_eq!(pruned, 2, "edge below floor removed both directions");
        assert!(m.n_edges() < pre_count);
    }

    #[test]
    fn decay_reduces_all_weights() {
        let mut m = FractalMemory::new(4);
        m.add_undirected_edge(0, 1, 1.0);
        m.add_undirected_edge(1, 2, 1.0);
        m.decay_all_edges(0.5);
        for adj in m.adjacency.iter() {
            for (_, w) in adj {
                assert!((w - 0.5).abs() < 1e-6, "expected weight 0.5, got {}", w);
            }
        }
    }

    #[test]
    fn degree_distribution_correct() {
        let mut m = FractalMemory::new(4);
        m.add_undirected_edge(0, 1, 1.0);
        m.add_undirected_edge(0, 2, 1.0);
        m.add_undirected_edge(0, 3, 1.0);
        // Node 0: degree 3. Nodes 1, 2, 3: degree 1 each.
        let dist = m.degree_distribution();
        assert_eq!(dist[0], 0);
        assert_eq!(dist[1], 3);
        assert_eq!(dist[3], 1);
    }

    #[test]
    fn estimate_power_law_too_little_data_returns_none() {
        let m = FractalMemory::new(4);
        // No edges → all degrees 0 → no log-data → None.
        assert!(m.estimate_power_law_gamma().is_none());
    }

    #[test]
    fn out_of_range_operations_silent() {
        let mut m = FractalMemory::new(4);
        m.add_edge(10, 0, 1.0); // u out of range — no-op
        m.add_edge(0, 10, 1.0); // v out of range — no-op
        m.remove_edge(10, 5); // out of range — no-op
        assert_eq!(m.n_edges(), 0);
        assert_eq!(m.degree(10), 0);
        assert_eq!(m.neighbors(10), &[]);
    }

    #[test]
    fn nan_edge_weight_rejected() {
        let mut m = FractalMemory::new(4);
        m.add_edge(0, 1, f32::NAN);
        assert_eq!(m.degree(0), 0);
    }

    #[test]
    fn serde_roundtrip() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut m = FractalMemory::new(20);
        m.init_watts_strogatz(4, 0.2, &mut rng);
        let json = serde_json::to_string(&m).expect("serialize");
        let restored: FractalMemory = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_nodes, m.n_nodes);
        assert_eq!(restored.n_edges(), m.n_edges());
    }
}
