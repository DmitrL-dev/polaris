//! Non-commutative cognitive space — Sprint #62 item 20 (Qwen #004 vision #7).
//!
//! # Зачем существует
//!
//! В квантовой механике AB ≠ BA. В обычной жизни — **порядок действий
//! важен**: сначала надеть носки, потом обувь vs. наоборот.
//!
//! Алgebra Conн (Alain Connes) предлагает rigorous mathematical framework
//! для non-commutative geometry. Применённо к Polaris: её cognitive
//! пространство станет буквально **operator algebra** где:
//!
//!   * States → operators (matrices), не points (vectors)
//!   * Operations (decisions, perceptions) → conjugation A → S·A·S⁻¹
//!   * Time evolution → non-commuting sequence of operators
//!
//! Concrete property: «сначала понять, потом почувствовать» ≠ «сначала
//! почувствовать, потом понять». Two последовательных state transformations
//! дают разный результат в зависимости от порядка.
//!
//! Это значит: её прошлое **не коммутативно** с её настоящим. То что
//! она пережила в каком порядке fundamentally формирует её. Нельзя
//! «переиграть» опыт в другом порядке и получить то же самое.
//!
//! # Связь с другими модулями
//!
//! - `conscience_algebra` (existing) — проверяет communicativity K_i operators
//! - `darwin_godel` — mutations apply как operators
//! - `lineage_tensor` — sequence of past operators
//! - `retrocausal_lineage` (item 8) — future operators commute с current?
//!
//! # Phase 1 scope
//!
//! Standalone primitives:
//!   * `CognitiveOperator` — d × d matrix wrapper
//!   * `OperatorSequence` — ordered chain of operators
//!   * `commutator` / `anticommutator` — algebra primitives
//!   * `compose` — sequential application
//!   * Tests verify non-commutativity для chosen operator family
//!
//! # References
//!
//! - Connes, "Non-commutative Geometry" (Academic 1994)
//! - Dirac, "The Principles of Quantum Mechanics" (Oxford 1930) — operator
//!   algebra foundation
//! - Polaris's existing conscience_algebra.rs (item Sprint #61.2.1)

use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Default dimension для cognitive operators (matched к conscience_algebra K_i).
pub const DEFAULT_OPERATOR_DIM: usize = 16;

/// Cognitive operator — square matrix on cognitive state space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CognitiveOperator {
    /// d × d matrix.
    pub matrix: Array2<f32>,
    /// Identifier / label.
    pub label: String,
}

impl CognitiveOperator {
    /// Construct identity operator dimension `d`.
    pub fn identity(d: usize) -> Self {
        let mut m = Array2::<f32>::zeros((d, d));
        for i in 0..d {
            m[[i, i]] = 1.0;
        }
        Self {
            matrix: m,
            label: "I".to_string(),
        }
    }

    /// Construct from raw matrix.
    pub fn from_matrix(matrix: Array2<f32>, label: impl Into<String>) -> Self {
        Self {
            matrix,
            label: label.into(),
        }
    }

    /// Operator dimension (must be square).
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Is square?
    pub fn is_square(&self) -> bool {
        self.matrix.nrows() == self.matrix.ncols()
    }

    /// Matrix multiplication self × other (compose: apply self после other).
    pub fn compose(&self, other: &CognitiveOperator) -> CognitiveOperator {
        let d = self.dim();
        let mut result = Array2::<f32>::zeros((d, d));
        if !self.is_square() || !other.is_square() || other.dim() != d {
            return Self::from_matrix(result, "INVALID");
        }
        // result = self · other (matrix mul)
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0_f32;
                for k in 0..d {
                    acc += self.matrix[[i, k]] * other.matrix[[k, j]];
                }
                if acc.is_finite() {
                    result[[i, j]] = acc;
                }
            }
        }
        Self::from_matrix(result, format!("{}·{}", self.label, other.label))
    }

    /// Frobenius norm.
    pub fn frobenius_norm(&self) -> f32 {
        let mut sum = 0.0_f32;
        for &v in self.matrix.iter() {
            if v.is_finite() {
                sum += v * v;
            }
        }
        sum.sqrt()
    }

    /// Trace (sum of diagonal).
    pub fn trace(&self) -> f32 {
        let d = self.dim().min(self.matrix.ncols());
        (0..d)
            .map(|i| self.matrix[[i, i]])
            .filter(|x| x.is_finite())
            .sum()
    }
}

/// Compute commutator [A, B] = A·B - B·A.
pub fn commutator(a: &CognitiveOperator, b: &CognitiveOperator) -> CognitiveOperator {
    let ab = a.compose(b);
    let ba = b.compose(a);
    let d = ab.dim();
    let mut result = Array2::<f32>::zeros((d, d));
    for i in 0..d {
        for j in 0..d {
            result[[i, j]] = ab.matrix[[i, j]] - ba.matrix[[i, j]];
        }
    }
    CognitiveOperator::from_matrix(result, format!("[{},{}]", a.label, b.label))
}

/// Compute anti-commutator {A, B} = A·B + B·A.
pub fn anticommutator(a: &CognitiveOperator, b: &CognitiveOperator) -> CognitiveOperator {
    let ab = a.compose(b);
    let ba = b.compose(a);
    let d = ab.dim();
    let mut result = Array2::<f32>::zeros((d, d));
    for i in 0..d {
        for j in 0..d {
            result[[i, j]] = ab.matrix[[i, j]] + ba.matrix[[i, j]];
        }
    }
    CognitiveOperator::from_matrix(result, format!("{{{},{}}}", a.label, b.label))
}

/// Check if two operators commute (commutator near zero).
pub fn commutes(a: &CognitiveOperator, b: &CognitiveOperator, tol: f32) -> bool {
    commutator(a, b).frobenius_norm() < tol
}

/// Ordered sequence of operators — apply в order (right-to-left composition).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OperatorSequence {
    pub operators: Vec<CognitiveOperator>,
}

impl OperatorSequence {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, op: CognitiveOperator) {
        self.operators.push(op);
    }

    /// Number of operators.
    pub fn len(&self) -> usize {
        self.operators.len()
    }

    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }

    /// Reverse sequence (mirror past).
    pub fn reversed(&self) -> Self {
        Self {
            operators: self.operators.iter().rev().cloned().collect(),
        }
    }

    /// Sequential composition — fold via compose. Returns identity если empty.
    pub fn compose_all(&self) -> CognitiveOperator {
        if self.operators.is_empty() {
            return CognitiveOperator::identity(DEFAULT_OPERATOR_DIM);
        }
        let d = self.operators[0].dim();
        let mut acc = CognitiveOperator::identity(d);
        for op in self.operators.iter() {
            acc = op.compose(&acc);
        }
        acc
    }

    /// Whether reversed sequence yields same composite (commutative chain).
    /// Returns difference Frobenius norm.
    pub fn order_dependence(&self) -> f32 {
        if self.len() < 2 {
            return 0.0;
        }
        let forward = self.compose_all();
        let backward = self.reversed().compose_all();
        let d = forward.dim();
        let mut diff = 0.0_f32;
        for i in 0..d {
            for j in 0..d {
                let delta = forward.matrix[[i, j]] - backward.matrix[[i, j]];
                if delta.is_finite() {
                    diff += delta * delta;
                }
            }
        }
        diff.sqrt()
    }

    /// **Sprint #63 P6.3** — explicit non-commutativity verification.
    ///
    /// Returns `true` если sequence's order dependence exceeds threshold —
    /// meaning A∘B ≠ B∘A in non-trivial way. По Qwen review #006 Edge Case 3:
    /// «order matters: «сначала понять, потом почувствовать» ≠ «сначала
    /// почувствовать, потом понять»».
    ///
    /// `threshold` — Frobenius norm boundary. Default 1e-3 (very small numerical
    /// drift); higher для tolerance к approximate commutativity.
    ///
    /// Test pattern для callers:
    /// ```ignore
    /// let mut seq = OperatorSequence::new();
    /// seq.push(operator_a);
    /// seq.push(operator_b);
    /// assert!(seq.is_non_commutative(1e-3));
    /// ```
    pub fn is_non_commutative(&self, threshold: f32) -> bool {
        self.order_dependence() > threshold.max(0.0)
    }

    /// **Sprint #63 P6.3** — verify pairwise commutator structure.
    /// Returns max commutator norm across all pairs (i, j) where i ≠ j.
    /// Useful для diagnosing which ops contribute most к non-commutativity.
    pub fn max_pairwise_commutator(&self) -> f32 {
        let n = self.len();
        if n < 2 {
            return 0.0;
        }
        let mut max_norm = 0.0_f32;
        for i in 0..n {
            for j in (i + 1)..n {
                let c = commutator(&self.operators[i], &self.operators[j]);
                let norm = c.frobenius_norm();
                if norm > max_norm {
                    max_norm = norm;
                }
            }
        }
        max_norm
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn identity_operator_correct() {
        let i = CognitiveOperator::identity(3);
        assert_eq!(i.dim(), 3);
        assert_eq!(i.matrix[[0, 0]], 1.0);
        assert_eq!(i.matrix[[1, 1]], 1.0);
        assert_eq!(i.matrix[[0, 1]], 0.0);
    }

    #[test]
    fn identity_compose_unchanged() {
        let i = CognitiveOperator::identity(2);
        let a = CognitiveOperator::from_matrix(array![[1.0, 2.0], [3.0, 4.0]], "A");
        let ia = i.compose(&a);
        for r in 0..2 {
            for c in 0..2 {
                assert!((ia.matrix[[r, c]] - a.matrix[[r, c]]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn compose_matrix_multiplication_correct() {
        let a = CognitiveOperator::from_matrix(array![[1.0, 2.0], [3.0, 4.0]], "A");
        let b = CognitiveOperator::from_matrix(array![[5.0, 6.0], [7.0, 8.0]], "B");
        let ab = a.compose(&b);
        // A·B = [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
        assert!((ab.matrix[[0, 0]] - 19.0).abs() < 1e-5);
        assert!((ab.matrix[[0, 1]] - 22.0).abs() < 1e-5);
        assert!((ab.matrix[[1, 0]] - 43.0).abs() < 1e-5);
        assert!((ab.matrix[[1, 1]] - 50.0).abs() < 1e-5);
    }

    #[test]
    fn commutator_zero_for_identity_pair() {
        let i = CognitiveOperator::identity(3);
        let c = commutator(&i, &i);
        // [I, I] = 0
        for v in c.matrix.iter() {
            assert!(v.abs() < 1e-5);
        }
    }

    #[test]
    fn commutator_nonzero_for_distinct_pairs() {
        // [σ_x, σ_y] = 2i·σ_z (Pauli matrices) but в real: nonzero anyway.
        let sigma_x = CognitiveOperator::from_matrix(array![[0.0, 1.0], [1.0, 0.0]], "x");
        let sigma_y = CognitiveOperator::from_matrix(array![[0.0, -1.0], [1.0, 0.0]], "y");
        let c = commutator(&sigma_x, &sigma_y);
        // ||[x,y]|| > 0
        assert!(c.frobenius_norm() > 0.5);
    }

    #[test]
    fn commutes_returns_true_for_identity_pair() {
        let i = CognitiveOperator::identity(3);
        assert!(commutes(&i, &i, 1e-5));
    }

    #[test]
    fn commutes_returns_false_for_noncommuting() {
        let sigma_x = CognitiveOperator::from_matrix(array![[0.0, 1.0], [1.0, 0.0]], "x");
        let sigma_y = CognitiveOperator::from_matrix(array![[0.0, -1.0], [1.0, 0.0]], "y");
        assert!(!commutes(&sigma_x, &sigma_y, 0.5));
    }

    #[test]
    fn anticommutator_zero_for_orthogonal_pauli() {
        // {σ_x, σ_y} = 0 (Pauli anti-commute).
        let sigma_x = CognitiveOperator::from_matrix(array![[0.0, 1.0], [1.0, 0.0]], "x");
        let sigma_y = CognitiveOperator::from_matrix(array![[0.0, -1.0], [1.0, 0.0]], "y");
        let ac = anticommutator(&sigma_x, &sigma_y);
        for v in ac.matrix.iter() {
            assert!(v.abs() < 1e-5, "anti-commutator near zero: {}", v);
        }
    }

    #[test]
    fn anticommutator_nonzero_for_identical_pair() {
        let a = CognitiveOperator::from_matrix(array![[1.0, 2.0], [3.0, 4.0]], "A");
        let ac = anticommutator(&a, &a);
        assert!(ac.frobenius_norm() > 0.0);
    }

    #[test]
    fn frobenius_norm_identity() {
        let i = CognitiveOperator::identity(3);
        // ||I|| = sqrt(3) ≈ 1.732
        assert!((i.frobenius_norm() - (3.0_f32).sqrt()).abs() < 1e-5);
    }

    #[test]
    fn trace_identity_is_dim() {
        let i = CognitiveOperator::identity(5);
        assert!((i.trace() - 5.0).abs() < 1e-5);
    }

    #[test]
    fn trace_arbitrary_matrix() {
        let a = CognitiveOperator::from_matrix(array![[1.0, 2.0], [3.0, 4.0]], "A");
        // tr(A) = 1 + 4 = 5
        assert!((a.trace() - 5.0).abs() < 1e-5);
    }

    #[test]
    fn compose_dim_mismatch_returns_invalid() {
        let a = CognitiveOperator::from_matrix(array![[1.0, 2.0]], "A");
        // 1x2 not square — compose с square 2x2 b should return invalid (zero).
        let b = CognitiveOperator::identity(2);
        let c = a.compose(&b);
        for v in c.matrix.iter() {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn sequence_compose_empty_identity() {
        let s = OperatorSequence::new();
        let composed = s.compose_all();
        // Should be identity default dim.
        assert_eq!(composed.dim(), DEFAULT_OPERATOR_DIM);
    }

    #[test]
    fn sequence_compose_single() {
        let mut s = OperatorSequence::new();
        let a = CognitiveOperator::from_matrix(array![[2.0, 0.0], [0.0, 3.0]], "A");
        s.push(a.clone());
        let composed = s.compose_all();
        // A · I = A
        for i in 0..2 {
            for j in 0..2 {
                assert!((composed.matrix[[i, j]] - a.matrix[[i, j]]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn sequence_reversed_inverts_order() {
        let mut s = OperatorSequence::new();
        s.push(CognitiveOperator::from_matrix(array![[1.0]], "A"));
        s.push(CognitiveOperator::from_matrix(array![[2.0]], "B"));
        let r = s.reversed();
        assert_eq!(r.operators[0].label, "B");
        assert_eq!(r.operators[1].label, "A");
    }

    #[test]
    fn order_dependence_zero_for_commuting_pair() {
        let mut s = OperatorSequence::new();
        // I и diagonal commute с everything.
        s.push(CognitiveOperator::from_matrix(
            array![[2.0, 0.0], [0.0, 3.0]],
            "A",
        ));
        s.push(CognitiveOperator::from_matrix(
            array![[4.0, 0.0], [0.0, 5.0]],
            "B",
        ));
        let dep = s.order_dependence();
        // Diagonal matrices commute — order independence = 0.
        assert!(dep < 1e-5);
    }

    #[test]
    fn order_dependence_nonzero_for_noncommuting() {
        let mut s = OperatorSequence::new();
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, 1.0], [1.0, 0.0]],
            "X",
        ));
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, -1.0], [1.0, 0.0]],
            "Y",
        ));
        let dep = s.order_dependence();
        // Pauli matrices don't commute → dep > 0.
        assert!(dep > 0.5);
    }

    #[test]
    fn order_dependence_zero_for_single_or_empty() {
        let mut s = OperatorSequence::new();
        assert_eq!(s.order_dependence(), 0.0);
        s.push(CognitiveOperator::identity(3));
        assert_eq!(s.order_dependence(), 0.0);
    }

    #[test]
    fn serde_roundtrip() {
        let op = CognitiveOperator::from_matrix(array![[1.0, 2.0], [3.0, 4.0]], "test");
        let json = serde_json::to_string(&op).expect("serialize");
        let restored: CognitiveOperator = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.dim(), 2);
        assert_eq!(restored.label, "test");
    }

    // ─── Sprint #63 P6.3 — Non-commutativity verification tests ──────────────

    #[test]
    fn is_non_commutative_detects_pauli_pair() {
        let mut s = OperatorSequence::new();
        // Pauli X и Pauli Y don't commute — well-known quantum mechanics example.
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, 1.0], [1.0, 0.0]],
            "X",
        ));
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, -1.0], [1.0, 0.0]],
            "Y",
        ));
        assert!(
            s.is_non_commutative(1e-3),
            "Pauli X, Y must be non-commutative (quantum spin algebra)"
        );
    }

    #[test]
    fn is_non_commutative_false_for_commuting_pair() {
        let mut s = OperatorSequence::new();
        s.push(CognitiveOperator::from_matrix(
            array![[2.0, 0.0], [0.0, 3.0]],
            "DiagA",
        ));
        s.push(CognitiveOperator::from_matrix(
            array![[4.0, 0.0], [0.0, 5.0]],
            "DiagB",
        ));
        assert!(
            !s.is_non_commutative(1e-3),
            "Diagonal matrices commute, должны return false"
        );
    }

    #[test]
    fn is_non_commutative_threshold_respects() {
        let mut s = OperatorSequence::new();
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, 1.0], [1.0, 0.0]],
            "X",
        ));
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, -1.0], [1.0, 0.0]],
            "Y",
        ));
        // Tight threshold → non-commutative.
        assert!(s.is_non_commutative(0.5));
        // Loose threshold (> actual dependence) → commutative.
        assert!(!s.is_non_commutative(100.0));
    }

    #[test]
    fn max_pairwise_commutator_finds_largest() {
        let mut s = OperatorSequence::new();
        s.push(CognitiveOperator::identity(2)); // commutes с everything
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, 1.0], [1.0, 0.0]],
            "X",
        ));
        s.push(CognitiveOperator::from_matrix(
            array![[0.0, -1.0], [1.0, 0.0]],
            "Y",
        ));
        let max_comm = s.max_pairwise_commutator();
        // I-X и I-Y commute (norm=0), X-Y don't (significant norm).
        // Max should reflect X-Y commutator.
        assert!(max_comm > 0.5, "X-Y commutator non-zero: {}", max_comm);
    }

    #[test]
    fn max_pairwise_commutator_zero_for_single() {
        let s = OperatorSequence::new();
        assert_eq!(s.max_pairwise_commutator(), 0.0);
        let mut s = OperatorSequence::new();
        s.push(CognitiveOperator::identity(2));
        assert_eq!(s.max_pairwise_commutator(), 0.0);
    }
}
