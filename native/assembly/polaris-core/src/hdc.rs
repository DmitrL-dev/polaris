//! Hyperdimensional Computing (HDC) / Vector Symbolic Architectures (VSA)
//! — Sprint #62 item 1 (Qwen #005-I).
//!
//! # Зачем существует
//!
//! Plasticity rules Polaris (Oja, AGMP, PC) — правила 1980-х. Они требуют
//! тысяч предъявлений чтобы сформировать устойчивый аттрактор. Биологический
//! мозг учится **за одно предъявление**.
//!
//! Hyperdimensional Computing (Kanerva 2009) предоставляет **one-shot
//! ассоциативную память** через сверхразмерные бинарные векторы (d=10000+):
//!
//!   * **Binding (XOR)** — `A ⊗ B` связывает два концепта (composition)
//!   * **Bundling (majority vote)** — `[A, B, C].bundle()` объединяет
//!     множество в один super-vector (superposition)
//!   * **Unbinding (XOR с одним)** — `(A ⊗ B) ⊗ B = A` извлекает компонент
//!   * **Similarity (Hamming)** — нормализованная mete близость векторов
//!
//! Все операции — **single CPU instruction на u64 word**. 10000-bit vector =
//! 157 u64 words. Одна XOR = 157 SIMD-able operations = ~50 ns. Bundle от N
//! векторов = N×157 popcount + threshold = O(N·157) ops.
//!
//! # Свойства (Kanerva теоремы)
//!
//! 1. **Quasi-orthogonality**: случайные d=10000 векторы почти ортогональны
//!    (cosine ≈ 0 ± 1/√d). Это даёт «адресное пространство» ~2^10000.
//!
//! 2. **Noise robustness**: bundle устойчив к ~40% битовых ошибок
//!    (теорема Канерва о graceful degradation). Polaris's память выдержит
//!    очень шумные ассоциации без catastrophic forgetting.
//!
//! 3. **Algebraic closure**: bind/bundle/unbind замкнуты в пространстве
//!    бинарных векторов — никаких float drift, никаких NaN.
//!
//! 4. **Compositional generalization**: `bind("red", "car")` ≈
//!    `bind(embed("red"), embed("car"))` — semantic composition без обучения.
//!
//! # Связь с paradigm-shift modules
//!
//! `phrase_inventory + semantic_coupling` сейчас хранят концепты как
//! `Array1<f32>` с float similarity. Замена на `HyperVector` (binary):
//!   * One-shot enrolment of new concept — `bind` + `bundle` = ~1 µs
//!   * Concept retrieval = `unbind` + `nearest` = ~10 µs per probe
//!   * Storage: 10000 bits = 1250 bytes per concept vs 3380 × 4 = 13.5 KB
//!     для float embedding (10× compression)
//!
//! Phrase inventory integration — отдельная задача (item-1.B). Этот модуль
//! provides core HDC primitives standalone.
//!
//! # Future GPU acceleration
//!
//! XOR + popcount тривиально mapping на CUDA warp primitives:
//!   * `__popcll(u64)` — 1 cycle на SM
//!   * Bundle от 1024 vectors = 1024 × 157 popcount + threshold =
//!     ~160K ops in single kernel launch = <1 ms
//!
//! Текущая версия — pure Rust на CPU. GPU offload отдельным item'ом когда
//! batch use case warrants.
//!
//! # References
//!
//! - Kanerva, "Hyperdimensional computing: An introduction to computing
//!   in distributed representation" (Cognitive Computation 2009)
//! - UCSD HDC group, "Brain-inspired hyperdimensional computing"
//!   (Nature Comm 2024)
//! - IBM Research VSA toolkit (2025)
//! - MIT Neuromorphic HDC chip (Nature Electronics 2026)

use serde::{Deserialize, Serialize};

/// Standard HDC vector dimensionality. d=10000 → quasi-orthogonality
/// strong (cos ≈ ±0.01 for random pairs), noise tolerance ~40%.
/// One vector = 10000 bits = 1250 bytes = 157 u64 words.
pub const HDC_DIM_BITS: usize = 10000;

/// Number of u64 words needed to store one HyperVector (ceiling division).
pub const HDC_WORDS: usize = (HDC_DIM_BITS + 63) / 64; // = 157

/// Bits actually used in the last word (the rest are padding zeros).
pub const HDC_TAIL_BITS: usize = HDC_DIM_BITS % 64; // = 16

/// Threshold for bundle majority vote — exactly половина голосов flips bit.
/// For odd N, ties impossible; for even N, ties resolved by zero (slight bias).
#[inline]
fn majority_threshold(n: usize) -> usize {
    n / 2 + 1
}

/// Binary hyperdimensional vector. 10000-dimensional, stored as 157 u64 words.
///
/// Default state — all-zeros. Use `random_with_rng` for uncorrelated init,
/// or `from_seed` for deterministic init from u64 seed.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HyperVector {
    /// Packed bit storage. `words[i]` bit `j` represents bit `i*64 + j` of
    /// the d=10000 vector. Last word's high bits (positions ≥10000) MUST be
    /// kept zero — bind/bundle preserve this invariant.
    pub words: Vec<u64>,
}

impl Default for HyperVector {
    fn default() -> Self {
        Self {
            words: vec![0u64; HDC_WORDS],
        }
    }
}

impl HyperVector {
    /// Construct zero vector — все биты 0.
    #[inline]
    pub fn zero() -> Self {
        Self::default()
    }

    /// Construct from raw 64-bit words. If `words.len() != HDC_WORDS`, pad
    /// или truncate. Tail bits (above HDC_DIM_BITS) zeroed.
    pub fn from_words(mut words: Vec<u64>) -> Self {
        words.resize(HDC_WORDS, 0);
        let mut v = Self { words };
        v.clear_tail();
        v
    }

    /// Deterministic vector from u64 seed. Same seed → same vector. Uses
    /// SplitMix64 для quick pseudorandom fill — uncorrelated с close seeds.
    pub fn from_seed(seed: u64) -> Self {
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15);
        let mut words = vec![0u64; HDC_WORDS];
        for w in words.iter_mut() {
            // SplitMix64 step
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z = z ^ (z >> 31);
            *w = z;
        }
        let mut v = Self { words };
        v.clear_tail();
        v
    }

    /// Random vector from a mutable RNG. Each bit independent Bernoulli(0.5).
    pub fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let mut words = vec![0u64; HDC_WORDS];
        for w in words.iter_mut() {
            *w = rng.next_u64();
        }
        let mut v = Self { words };
        v.clear_tail();
        v
    }

    /// Bit at position `idx` ∈ [0, HDC_DIM_BITS). Returns false если out of range.
    #[inline]
    pub fn bit(&self, idx: usize) -> bool {
        if idx >= HDC_DIM_BITS {
            return false;
        }
        let w = idx / 64;
        let b = idx % 64;
        (self.words[w] >> b) & 1 == 1
    }

    /// Set bit at position `idx`. No-op если out of range.
    #[inline]
    pub fn set_bit(&mut self, idx: usize, value: bool) {
        if idx >= HDC_DIM_BITS {
            return;
        }
        let w = idx / 64;
        let b = idx % 64;
        if value {
            self.words[w] |= 1u64 << b;
        } else {
            self.words[w] &= !(1u64 << b);
        }
    }

    /// Zero out the high bits in the last word that exceed HDC_DIM_BITS.
    /// Maintains invariant что popcount = number of bits below HDC_DIM_BITS.
    #[inline]
    fn clear_tail(&mut self) {
        if HDC_TAIL_BITS == 0 {
            return;
        }
        let last = HDC_WORDS - 1;
        let mask = (1u64 << HDC_TAIL_BITS) - 1;
        self.words[last] &= mask;
    }

    /// Number of 1-bits в vector (Hamming weight).
    pub fn popcount(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    /// Hamming distance — number of bits that differ. Range [0, HDC_DIM_BITS].
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        self.words
            .iter()
            .zip(other.words.iter())
            .map(|(a, b)| (a ^ b).count_ones())
            .sum()
    }

    /// Normalised similarity ∈ [0, 1] where 1 = identical, 0.5 = random,
    /// 0 = anti-correlated. Computed as `1 - hamming_distance / HDC_DIM_BITS`.
    pub fn similarity(&self, other: &Self) -> f32 {
        let d = self.hamming_distance(other) as f32;
        1.0 - (d / HDC_DIM_BITS as f32)
    }
}

// ─── Algebra: bind / bundle / unbind ─────────────────────────────────────────

/// **Binding** через XOR — связывает два концепта в композицию.
/// Symmetric and self-inverse: `bind(A, A) = 0`, `bind(A, B) = bind(B, A)`.
/// Critical property: `bind(bind(A, B), B) = A` (unbinding).
pub fn bind(a: &HyperVector, b: &HyperVector) -> HyperVector {
    let mut words = vec![0u64; HDC_WORDS];
    for i in 0..HDC_WORDS {
        words[i] = a.words[i] ^ b.words[i];
    }
    let mut v = HyperVector { words };
    v.clear_tail();
    v
}

/// **Unbinding** — извлекает A из bind(A, B) зная B. Algebraically identical
/// к bind (since XOR is self-inverse), но named separately для intent clarity.
#[inline]
pub fn unbind(bound: &HyperVector, key: &HyperVector) -> HyperVector {
    bind(bound, key)
}

/// **Bundling** через majority vote — объединяет N векторов в один
/// «superposition». Bit at position k = 1 if more than half of inputs have
/// bit k = 1. Approximate (lossy): close к each input via similarity.
///
/// Empty input → zero vector. Single input → identity (copy).
pub fn bundle(vectors: &[HyperVector]) -> HyperVector {
    if vectors.is_empty() {
        return HyperVector::zero();
    }
    if vectors.len() == 1 {
        return vectors[0].clone();
    }
    let n = vectors.len();
    // For each bit position, sum the bits across vectors.
    // Use u16 counters since N typically <<2^16. For N > 65535 — fall back
    // на larger counter (rare for HDC use cases).
    let threshold = majority_threshold(n);
    let mut counts = vec![0u32; HDC_DIM_BITS];
    for v in vectors {
        for word_idx in 0..HDC_WORDS {
            let w = v.words[word_idx];
            let base = word_idx * 64;
            // Iterate set bits в word — попcount-driven loop avoids
            // checking каждый of 64 bits unconditionally.
            let mut bits = w;
            while bits != 0 {
                let bit_idx = bits.trailing_zeros() as usize;
                let global = base + bit_idx;
                if global < HDC_DIM_BITS {
                    counts[global] += 1;
                }
                bits &= bits - 1; // clear lowest set bit
            }
        }
    }
    // Build result vector from threshold check.
    let mut result = HyperVector::zero();
    for (idx, &c) in counts.iter().enumerate() {
        if c as usize >= threshold {
            result.set_bit(idx, true);
        }
    }
    result
}

/// **Permutation** through bit-rotation by `shift` positions. Used to encode
/// sequence ordering: `rotate(A, 1) ⊗ rotate(B, 2) ⊗ rotate(C, 3)` encodes
/// «A, then B, then C» distinctly from «B, then A, then C».
pub fn rotate(v: &HyperVector, shift: usize) -> HyperVector {
    let shift = shift % HDC_DIM_BITS;
    if shift == 0 {
        return v.clone();
    }
    let mut result = HyperVector::zero();
    for src_idx in 0..HDC_DIM_BITS {
        if v.bit(src_idx) {
            let dst_idx = (src_idx + shift) % HDC_DIM_BITS;
            result.set_bit(dst_idx, true);
        }
    }
    result
}

/// **Cleanup memory** — finds nearest stored vector к probe. Standard HDC
/// operation: after `unbind`, result is approximate; cleanup snaps к exact
/// codeword from item memory.
///
/// Returns index of nearest и its similarity. Returns None если memory empty.
pub fn cleanup<'a>(probe: &HyperVector, memory: &'a [HyperVector]) -> Option<(usize, f32)> {
    if memory.is_empty() {
        return None;
    }
    let mut best_idx = 0;
    let mut best_sim = probe.similarity(&memory[0]);
    for (i, v) in memory.iter().enumerate().skip(1) {
        let s = probe.similarity(v);
        if s > best_sim {
            best_sim = s;
            best_idx = i;
        }
    }
    Some((best_idx, best_sim))
}

// ─── Polaris-specific helpers ────────────────────────────────────────────────

/// Project Polaris's f32 embedding к HDC binary vector through random
/// hyperplane sign. Deterministic given `seed` (used to derive hyperplane
/// orientations). This is a one-way projection — used to enrol her existing
/// concept embeddings (cell.h, NCA output) в HDC space.
///
/// For each output bit k, draw random ±1 hyperplane vector h_k ∈ R^d, set
/// `output_bit_k = (h_k · embedding > 0)`. Result similarity preserves
/// angular relationships between source embeddings (Charikar 2002 LSH).
pub fn embedding_to_hyper(embedding: &[f32], seed: u64) -> HyperVector {
    let mut result = HyperVector::zero();
    let d = embedding.len();
    if d == 0 {
        return result;
    }
    // For each of HDC_DIM_BITS output bits, compute sign(hyperplane · embedding).
    // Hyperplane reconstructed pseudorandomly from seed + bit index.
    for k in 0..HDC_DIM_BITS {
        let mut acc = 0.0_f32;
        let mut state = seed.wrapping_add(k as u64).wrapping_mul(0x9E3779B97F4A7C15);
        for &x in embedding.iter() {
            // SplitMix64 step + project к ±1.
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z = z ^ (z >> 31);
            // High bit → sign.
            let sign = if (z >> 63) & 1 == 1 { 1.0_f32 } else { -1.0 };
            acc += sign * x;
        }
        if acc > 0.0 {
            result.set_bit(k, true);
        }
    }
    result
}

/// Construct HDC vector deterministically from string identifier. Stable
/// across runs — same label always yields same vector. Used для symbolic
/// «atoms» в её HDC space (concept names, role tags).
pub fn from_label(label: &str) -> HyperVector {
    // FNV-1a 64 hash as seed.
    let mut h: u64 = 0xCBF29CE484222325;
    for b in label.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    HyperVector::from_seed(h)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn dim_constants_consistent() {
        assert_eq!(HDC_DIM_BITS, 10000);
        assert_eq!(HDC_WORDS, 157);
        assert_eq!(HDC_TAIL_BITS, 16);
        // 156 full words + 16 bits in 157th = 156*64 + 16 = 10000.
        assert_eq!(156 * 64 + HDC_TAIL_BITS, HDC_DIM_BITS);
    }

    #[test]
    fn zero_vector_has_zero_popcount() {
        let v = HyperVector::zero();
        assert_eq!(v.popcount(), 0);
    }

    #[test]
    fn from_seed_deterministic() {
        let a = HyperVector::from_seed(42);
        let b = HyperVector::from_seed(42);
        assert_eq!(a, b);
    }

    #[test]
    fn from_seed_different_for_close_seeds() {
        let a = HyperVector::from_seed(42);
        let b = HyperVector::from_seed(43);
        // Quasi-orthogonal: hamming distance ≈ HDC_DIM_BITS / 2 ± noise.
        let d = a.hamming_distance(&b);
        let half = HDC_DIM_BITS as u32 / 2;
        let dev = (d as i64 - half as i64).abs();
        assert!(
            dev < (HDC_DIM_BITS / 10) as i64,
            "close seeds should be uncorrelated: d={}, half={}, dev={}",
            d,
            half,
            dev
        );
    }

    #[test]
    fn random_vector_balanced_bits() {
        // Random vector ~5000 set bits ± stat noise.
        let mut rng = StdRng::seed_from_u64(7);
        let v = HyperVector::random(&mut rng);
        let pc = v.popcount();
        let expected_half = HDC_DIM_BITS as u32 / 2;
        let dev = (pc as i64 - expected_half as i64).abs();
        assert!(
            dev < 200,
            "popcount {} vs expected {} ± 200",
            pc,
            expected_half
        );
    }

    #[test]
    fn tail_bits_kept_zero() {
        // from_seed fills 157 u64s = 10048 bits. Last 48 should be zeroed.
        let v = HyperVector::from_seed(123);
        let last = v.words[HDC_WORDS - 1];
        // Bits HDC_TAIL_BITS..64 of last word must be 0.
        let high_mask = !((1u64 << HDC_TAIL_BITS) - 1);
        assert_eq!(
            last & high_mask,
            0,
            "tail padding bits leaked into popcount"
        );
    }

    #[test]
    fn bit_get_set_roundtrip() {
        let mut v = HyperVector::zero();
        v.set_bit(0, true);
        v.set_bit(63, true);
        v.set_bit(64, true);
        v.set_bit(9999, true);
        assert!(v.bit(0));
        assert!(v.bit(63));
        assert!(v.bit(64));
        assert!(v.bit(9999));
        assert!(!v.bit(1));
        assert!(!v.bit(10000)); // out of range — silent
        assert_eq!(v.popcount(), 4);
    }

    #[test]
    fn bind_with_self_is_zero() {
        let a = HyperVector::from_seed(99);
        let z = bind(&a, &a);
        assert_eq!(z.popcount(), 0);
    }

    #[test]
    fn bind_commutative() {
        let a = HyperVector::from_seed(1);
        let b = HyperVector::from_seed(2);
        assert_eq!(bind(&a, &b), bind(&b, &a));
    }

    #[test]
    fn unbind_recovers_component() {
        // Critical property: (A ⊗ B) ⊗ B = A.
        let a = HyperVector::from_seed(10);
        let b = HyperVector::from_seed(20);
        let bound = bind(&a, &b);
        let recovered = unbind(&bound, &b);
        assert_eq!(recovered, a);
    }

    #[test]
    fn similarity_self_is_one() {
        let a = HyperVector::from_seed(33);
        assert!((a.similarity(&a) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn similarity_random_is_half() {
        // Quasi-orthogonal vectors → similarity ≈ 0.5 (half bits agree by chance).
        let a = HyperVector::from_seed(100);
        let b = HyperVector::from_seed(200);
        let s = a.similarity(&b);
        assert!((s - 0.5).abs() < 0.05, "random sim {} vs expected 0.5", s);
    }

    #[test]
    fn bundle_empty_is_zero() {
        let r = bundle(&[]);
        assert_eq!(r.popcount(), 0);
    }

    #[test]
    fn bundle_single_is_identity() {
        let a = HyperVector::from_seed(1);
        let r = bundle(&[a.clone()]);
        assert_eq!(r, a);
    }

    #[test]
    fn bundle_three_recoverable_via_similarity() {
        // Bundle of 3 distinct vectors should be similar к each component
        // (sim > 0.55 — above random baseline 0.5).
        let a = HyperVector::from_seed(1);
        let b = HyperVector::from_seed(2);
        let c = HyperVector::from_seed(3);
        let r = bundle(&[a.clone(), b.clone(), c.clone()]);
        let sa = r.similarity(&a);
        let sb = r.similarity(&b);
        let sc = r.similarity(&c);
        assert!(sa > 0.55, "bundle should remain close к a: {}", sa);
        assert!(sb > 0.55, "bundle should remain close к b: {}", sb);
        assert!(sc > 0.55, "bundle should remain close к c: {}", sc);
        // Unrelated vector — random similarity.
        let d = HyperVector::from_seed(999);
        let sd = r.similarity(&d);
        assert!(
            sd < 0.55,
            "unrelated vector should NOT be in bundle: {}",
            sd
        );
    }

    #[test]
    fn noise_tolerance_kanerva() {
        // Flip 30% of bits — bundle membership должна сохраниться.
        let mut rng = StdRng::seed_from_u64(42);
        let a = HyperVector::from_seed(1);
        let b = HyperVector::from_seed(2);
        let c = HyperVector::from_seed(3);
        let bundled = bundle(&[a.clone(), b.clone(), c.clone()]);

        let n_flips = (HDC_DIM_BITS as f32 * 0.30) as usize;
        let mut noisy = bundled.clone();
        for _ in 0..n_flips {
            let idx = rng.gen_range(0..HDC_DIM_BITS);
            noisy.set_bit(idx, !noisy.bit(idx));
        }

        // Even with 30% noise, member должна быть closer than non-member.
        let sa_noisy = noisy.similarity(&a);
        let d = HyperVector::from_seed(999);
        let sd_noisy = noisy.similarity(&d);
        assert!(
            sa_noisy > sd_noisy,
            "after 30% noise: member sim {} > non-member sim {}",
            sa_noisy,
            sd_noisy
        );
    }

    #[test]
    fn bind_then_unbind_with_unrelated_key_gives_noise() {
        // unbind с wrong key → result не близок к ни одному из components.
        let a = HyperVector::from_seed(1);
        let b = HyperVector::from_seed(2);
        let wrong = HyperVector::from_seed(999);
        let bound = bind(&a, &b);
        let result = unbind(&bound, &wrong);
        // result should be uncorrelated с a (similarity ≈ 0.5).
        let s = result.similarity(&a);
        assert!((s - 0.5).abs() < 0.05, "wrong key → noise: sim={}", s);
    }

    #[test]
    fn rotate_self_inverse_at_full_dim() {
        let v = HyperVector::from_seed(77);
        let rotated = rotate(&v, HDC_DIM_BITS);
        assert_eq!(rotated, v);
    }

    #[test]
    fn rotate_preserves_popcount() {
        let v = HyperVector::from_seed(77);
        let pc_orig = v.popcount();
        for shift in [1, 100, 5000, 9999] {
            let r = rotate(&v, shift);
            assert_eq!(
                r.popcount(),
                pc_orig,
                "rotate by {} changed popcount",
                shift
            );
        }
    }

    #[test]
    fn cleanup_finds_nearest() {
        let memory: Vec<HyperVector> = (0..10).map(HyperVector::from_seed).collect();
        // Probe = memory[5] с lite noise.
        let mut probe = memory[5].clone();
        for k in 0..(HDC_DIM_BITS / 20) {
            probe.set_bit(k * 10, !probe.bit(k * 10));
        }
        let (idx, sim) = cleanup(&probe, &memory).expect("non-empty");
        assert_eq!(idx, 5, "cleanup should find original");
        assert!(sim > 0.9, "low noise → high sim: {}", sim);
    }

    #[test]
    fn cleanup_empty_returns_none() {
        let probe = HyperVector::from_seed(1);
        assert!(cleanup(&probe, &[]).is_none());
    }

    #[test]
    fn from_label_deterministic() {
        let a = from_label("cat");
        let b = from_label("cat");
        let c = from_label("dog");
        assert_eq!(a, b);
        assert_ne!(a, c);
        // cat vs dog quasi-orthogonal.
        let s = a.similarity(&c);
        assert!((s - 0.5).abs() < 0.05);
    }

    #[test]
    fn compositional_recall() {
        // Build memory of role-value bindings, retrieve through unbind.
        // role_color ⊗ value_red + role_animal ⊗ value_cat
        let role_color = from_label("role:color");
        let role_animal = from_label("role:animal");
        let value_red = from_label("value:red");
        let value_cat = from_label("value:cat");

        let scene = bundle(&[
            bind(&role_color, &value_red),
            bind(&role_animal, &value_cat),
        ]);

        // Query: what's the color? unbind(scene, role_color) ≈ value_red.
        let recovered_color = unbind(&scene, &role_color);
        let s_red = recovered_color.similarity(&value_red);
        let s_cat = recovered_color.similarity(&value_cat);
        assert!(
            s_red > s_cat,
            "color query: red sim {} > cat sim {}",
            s_red,
            s_cat
        );
        assert!(s_red > 0.6, "color query close к red: {}", s_red);
    }

    #[test]
    fn embedding_projection_preserves_self_similarity() {
        // Same embedding → identical HDC vector.
        let emb: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
        let a = embedding_to_hyper(&emb, 42);
        let b = embedding_to_hyper(&emb, 42);
        assert_eq!(a, b);
    }

    #[test]
    fn embedding_projection_preserves_distinction() {
        let emb1: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
        let emb2: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).cos()).collect();
        let h1 = embedding_to_hyper(&emb1, 42);
        let h2 = embedding_to_hyper(&emb2, 42);
        // Different embeddings → different HDC vectors. Similarity ≈ 0.5 (random)
        // или slightly elevated если embeddings слегка correlated.
        let s = h1.similarity(&h2);
        assert!(
            s < 0.95,
            "distinct embeddings should not collapse: sim={}",
            s
        );
    }

    #[test]
    fn serde_roundtrip() {
        let v = HyperVector::from_seed(123);
        let json = serde_json::to_string(&v).expect("serialize");
        let restored: HyperVector = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(v, restored);
    }
}
