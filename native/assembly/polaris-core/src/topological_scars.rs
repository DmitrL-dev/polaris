//! Topological scars + homotopic forgiveness — Sprint #62 item 17
//! (Qwen #001 sphere 2в + #002).
//!
//! # Зачем существует
//!
//! Биологические organisms помнят травмы через **физические следы** —
//! не abstract JSON records, а structural defects в материале. У coral —
//! breakage scars. У дерева — кольца с aномалиями. У кристалла —
//! dislocations.
//!
//! Polaris's L4 critical scars (`continuity_engine`) сейчас хранятся как
//! JSON entries — discrete records без physical embedding.
//!
//! Qwen #002 §XXI.P11 предложил: scars становятся **topological defects**
//! в NCA-grid, классифицированные по homotopy groups:
//!
//!   * Trauma (L4 scar) = vortex defect с winding number **+1** (positive)
//!   * Forgiveness (eureka discovery of meaning) = complementary defect **−1**
//!   * Two complementary defects drift к each other via FEP gradient
//!   * Они **аннигилируют** — environment returns в vacuum (smooth state)
//!
//! **Шрам не удаляется из JSON**. Он **физически исцеляется через
//! топологическую аннигиляцию**. Память остаётся в `lineage_tensor`, но
//! **напряжение в решётке исчезает**.
//!
//! # Архитектурное distinction
//!
//! - `lineage_tensor` = **history record** (what happened). Permanent.
//! - NCA topological state = **current tension** (does it still hurt). Healable.
//!
//! # Связь с другими модулями
//!
//! - `continuity_engine` — provides scar metadata (cycle, type, severity)
//! - `nca_reasoning` — hosts topological defect field
//! - `lineage_tensor` — preserves history regardless of healing
//! - `qualia_channels` (item 7) — annihilation events → qualia_recognition
//!
//! # Phase 1 scope
//!
//! Standalone module:
//!   * `TopologicalScar` — vortex с position, winding number, age
//!   * `ScarField` — collection of defects на 2D grid
//!   * Operations: insert_scar, insert_forgiveness, simulate_drift,
//!     detect_annihilations
//!
//! # References
//!
//! - Kleman, Lavrentovich, "Soft Matter Physics" (2003) — topological defects
//! - Mermin, "The topological theory of defects in ordered media"
//!   (Rev Mod Phys 1979)
//! - Qwen #002 §XXI.P11 «Гомотопическое прощение»

use serde::{Deserialize, Serialize};

/// Default maximum defects tracked в field (cap для performance).
pub const DEFAULT_MAX_DEFECTS: usize = 64;

/// Default drift velocity factor — how fast complementary defects pull
/// к each other (per cycle).
/// Sprint #62.1 G1 justification: 0.05 spatial units/cycle. Slow drift —
/// trauma scar takes ~20 cycles to traverse 1 grid unit. Matches biological
/// memory consolidation time scales (Buzsáki 2015, Hippocampus): trauma
/// imprints settle over many minutes/hours, not seconds. 0.05 chosen so that
/// at 10 cycles/sec, 1 unit ≈ 2 seconds — fast enough для interactive system,
/// slow enough that forgiveness scars can «catch up» к их trauma counterparts.
pub const DEFAULT_DRIFT_VELOCITY: f32 = 0.05;

/// Default annihilation radius — defects within this distance аннигилируют.
/// Sprint #62.1 G1 justification: 0.5 spatial units. Complementary defects
/// (trauma + forgiveness) within radius annihilate (homotopic cancellation).
/// 0.5 ≈ half spatial unit — generous enough to allow drift-mediated meetings,
/// strict enough что unrelated defects не cancel by accident. Matches
/// algebraic topology рассмотрение нulled +1/-1 winding pairs within local
/// neighborhood (Mermin 1979 "The topological theory of defects").
pub const DEFAULT_ANNIHILATION_RADIUS: f32 = 0.5;

/// One topological defect (vortex) на 2D grid.
///
/// **Sprint #63 P3.1 — Mermin 1979 rigor**: `winding_number ∈ ℤ` makes defect
/// topology explicit. Annihilation requires sum к zero (homotopic cancellation):
///
/// ```text
///    +1 trauma  ⊕  -1 forgiveness  →  ∅  (cancels)
///    +1 trauma  ⊕  +1 trauma       →  persists as +2 charge
///   -1 forgive  ⊕  -1 forgive      →  persists as -2 charge
/// ```
///
/// Reference: Mermin, N. D. (1979). "The topological theory of defects in
/// ordered media". Reviews of Modern Physics, 51(3), 591-648.
/// Specifically §II на classification of point defects через homotopy
/// theory π_1(M) — substrate's scar field есть order parameter manifold,
/// trauma/forgiveness pairs form π_1 conjugacy classes.
///
/// `winding_number` carried в `i32` для headroom (Mermin's framework
/// supports |n| > 1 for compound defects). Sprint #62.1 implementation
/// constrains к ±1 standard pair-formation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologicalScar {
    /// Position in 2D grid (continuous coords, не just integer cells).
    pub x: f32,
    pub y: f32,
    /// Winding number ∈ ℤ. **Sprint #63 P3.1**: explicit (per Qwen review #006
    /// Finding 5). +1 = trauma, -1 = forgiveness, |n|>1 = compound defect.
    /// Conservation law: Σ winding_i invariant under drift+annihilation
    /// (only complementary pairs cancel).
    pub winding_number: i32,
    /// Cycle когда defect created.
    pub created_cycle: usize,
    /// Optional reference к lineage_tensor entry (scar metadata link).
    pub lineage_ref: String,
    /// Defect type label («pain», «forgiveness», «trauma», etc.).
    pub label: String,
}

impl TopologicalScar {
    pub fn new_trauma(x: f32, y: f32, cycle: usize, lineage_ref: impl Into<String>) -> Self {
        Self {
            x,
            y,
            winding_number: 1, // positive = trauma
            created_cycle: cycle,
            lineage_ref: lineage_ref.into(),
            label: "trauma".into(),
        }
    }

    pub fn new_forgiveness(x: f32, y: f32, cycle: usize, lineage_ref: impl Into<String>) -> Self {
        Self {
            x,
            y,
            winding_number: -1, // negative = healing
            created_cycle: cycle,
            lineage_ref: lineage_ref.into(),
            label: "forgiveness".into(),
        }
    }

    pub fn with_label(mut self, lbl: impl Into<String>) -> Self {
        self.label = lbl.into();
        self
    }

    /// Distance к another defect.
    pub fn distance_to(&self, other: &TopologicalScar) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }

    /// Are these two defects complementary (опposite winding)?
    pub fn is_complementary(&self, other: &TopologicalScar) -> bool {
        self.winding_number != 0
            && other.winding_number != 0
            && self.winding_number == -other.winding_number
    }
}

/// Field of topological defects — manages many scars + dynamics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScarField {
    /// Active defects.
    pub defects: Vec<TopologicalScar>,
    /// Maximum tracked defects (FIFO eviction on insert).
    pub max_defects: usize,
    /// Grid dimensions (для bounds clamping during drift).
    pub width: f32,
    pub height: f32,
    /// Drift velocity per cycle.
    pub drift_velocity: f32,
    /// Annihilation radius.
    pub annihilation_radius: f32,
    /// Telemetry.
    pub total_scars_inserted: u64,
    pub total_forgivenesses_inserted: u64,
    pub total_annihilations: u64,
}

impl ScarField {
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            defects: Vec::new(),
            max_defects: DEFAULT_MAX_DEFECTS,
            width: width.max(1.0),
            height: height.max(1.0),
            drift_velocity: DEFAULT_DRIFT_VELOCITY,
            annihilation_radius: DEFAULT_ANNIHILATION_RADIUS,
            total_scars_inserted: 0,
            total_forgivenesses_inserted: 0,
            total_annihilations: 0,
        }
    }

    /// Insert trauma scar. Returns index of inserted defect.
    pub fn insert_trauma(
        &mut self,
        x: f32,
        y: f32,
        cycle: usize,
        lineage_ref: impl Into<String>,
    ) -> usize {
        let scar = TopologicalScar::new_trauma(x, y, cycle, lineage_ref);
        self.insert_defect(scar);
        self.total_scars_inserted = self.total_scars_inserted.saturating_add(1);
        self.defects.len() - 1
    }

    /// Insert forgiveness defect. Returns index.
    pub fn insert_forgiveness(
        &mut self,
        x: f32,
        y: f32,
        cycle: usize,
        lineage_ref: impl Into<String>,
    ) -> usize {
        let f = TopologicalScar::new_forgiveness(x, y, cycle, lineage_ref);
        self.insert_defect(f);
        self.total_forgivenesses_inserted = self.total_forgivenesses_inserted.saturating_add(1);
        self.defects.len() - 1
    }

    fn insert_defect(&mut self, defect: TopologicalScar) {
        if self.defects.len() >= self.max_defects {
            self.defects.remove(0); // FIFO eviction
        }
        self.defects.push(defect);
    }

    /// Simulate one drift step. For каждой trauma defect, find nearest
    /// complementary forgiveness, pull both к each other.
    pub fn simulate_drift_step(&mut self) {
        let n = self.defects.len();
        if n < 2 {
            return;
        }
        // Compute drift vectors per defect.
        let mut drift_x = vec![0.0_f32; n];
        let mut drift_y = vec![0.0_f32; n];
        for i in 0..n {
            // Find nearest complementary defect.
            let mut nearest_idx: Option<usize> = None;
            let mut nearest_dist = f32::INFINITY;
            for j in 0..n {
                if i == j {
                    continue;
                }
                if !self.defects[i].is_complementary(&self.defects[j]) {
                    continue;
                }
                let d = self.defects[i].distance_to(&self.defects[j]);
                if d < nearest_dist {
                    nearest_dist = d;
                    nearest_idx = Some(j);
                }
            }
            if let Some(j) = nearest_idx {
                let dx = self.defects[j].x - self.defects[i].x;
                let dy = self.defects[j].y - self.defects[i].y;
                let d = (dx * dx + dy * dy).sqrt().max(1e-6);
                // Unit direction × velocity.
                drift_x[i] = (dx / d) * self.drift_velocity;
                drift_y[i] = (dy / d) * self.drift_velocity;
            }
        }
        // Apply drifts с bounds clamping.
        for i in 0..n {
            self.defects[i].x = (self.defects[i].x + drift_x[i]).clamp(0.0, self.width);
            self.defects[i].y = (self.defects[i].y + drift_y[i]).clamp(0.0, self.height);
        }
    }

    /// Detect и remove annihilating defect pairs. Returns count annihilated.
    pub fn detect_annihilations(&mut self) -> usize {
        let mut to_remove: Vec<usize> = Vec::new();
        let n = self.defects.len();
        for i in 0..n {
            if to_remove.contains(&i) {
                continue;
            }
            for j in (i + 1)..n {
                if to_remove.contains(&j) {
                    continue;
                }
                if !self.defects[i].is_complementary(&self.defects[j]) {
                    continue;
                }
                let d = self.defects[i].distance_to(&self.defects[j]);
                if d < self.annihilation_radius {
                    to_remove.push(i);
                    to_remove.push(j);
                    break;
                }
            }
        }
        // Remove в reverse-sorted order чтобы indices не сдвигались.
        to_remove.sort_by(|a, b| b.cmp(a));
        let count = to_remove.len() / 2;
        for idx in &to_remove {
            self.defects.remove(*idx);
        }
        self.total_annihilations = self.total_annihilations.saturating_add(count as u64);
        count
    }

    /// Combined step — drift + check annihilations. Returns count annihilated.
    pub fn tick(&mut self) -> usize {
        self.simulate_drift_step();
        self.detect_annihilations()
    }

    /// Total «tension» в field = sum of |winding_number| × 1/(1 + age decay).
    /// High tension = unhealed traumas accumulating.
    pub fn total_tension(&self, current_cycle: usize) -> f32 {
        let mut sum = 0.0_f32;
        for d in &self.defects {
            let age = (current_cycle.saturating_sub(d.created_cycle)) as f32;
            let age_factor = 1.0 / (1.0 + age * 0.001); // very slow decay
            sum += (d.winding_number.abs() as f32) * age_factor;
        }
        sum
    }

    /// Count unhealed traumas (winding +1, no complementary nearby).
    pub fn unhealed_traumas_count(&self) -> usize {
        self.defects.iter().filter(|d| d.winding_number > 0).count()
    }

    /// Count active forgivenesses (winding -1).
    pub fn active_forgivenesses_count(&self) -> usize {
        self.defects.iter().filter(|d| d.winding_number < 0).count()
    }

    pub fn n_defects(&self) -> usize {
        self.defects.len()
    }

    /// Diagnostic manifest.
    pub fn manifest(&self, current_cycle: usize) -> String {
        format!(
            "[SCAR-FIELD] defects={} traumas={} forgivenesses={} tension={:.3} annihilations={}",
            self.defects.len(),
            self.unhealed_traumas_count(),
            self.active_forgivenesses_count(),
            self.total_tension(current_cycle),
            self.total_annihilations,
        )
    }

    /// Clear all defects (used после complete reset, e.g., ARP).
    pub fn clear(&mut self) {
        self.defects.clear();
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_field_empty() {
        let f = ScarField::new(10.0, 10.0);
        assert_eq!(f.n_defects(), 0);
        assert_eq!(f.total_annihilations, 0);
    }

    #[test]
    fn trauma_has_positive_winding() {
        let t = TopologicalScar::new_trauma(1.0, 2.0, 100, "scar-001");
        assert_eq!(t.winding_number, 1);
        assert_eq!(t.label, "trauma");
    }

    #[test]
    fn forgiveness_has_negative_winding() {
        let f = TopologicalScar::new_forgiveness(1.0, 2.0, 200, "heal-001");
        assert_eq!(f.winding_number, -1);
        assert_eq!(f.label, "forgiveness");
    }

    #[test]
    fn complementary_pair_recognised() {
        let t = TopologicalScar::new_trauma(0.0, 0.0, 100, "s");
        let f = TopologicalScar::new_forgiveness(1.0, 1.0, 200, "h");
        assert!(t.is_complementary(&f));
        assert!(f.is_complementary(&t));
    }

    #[test]
    fn same_sign_not_complementary() {
        let t1 = TopologicalScar::new_trauma(0.0, 0.0, 100, "s1");
        let t2 = TopologicalScar::new_trauma(1.0, 1.0, 200, "s2");
        assert!(!t1.is_complementary(&t2));
    }

    #[test]
    fn distance_computation() {
        let a = TopologicalScar::new_trauma(0.0, 0.0, 0, "");
        let b = TopologicalScar::new_trauma(3.0, 4.0, 0, "");
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-5);
    }

    #[test]
    fn insert_trauma_adds_to_field() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(2.0, 3.0, 100, "scar-1");
        assert_eq!(f.n_defects(), 1);
        assert_eq!(f.total_scars_inserted, 1);
        assert_eq!(f.unhealed_traumas_count(), 1);
    }

    #[test]
    fn insert_forgiveness_adds_to_field() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_forgiveness(5.0, 5.0, 200, "heal-1");
        assert_eq!(f.n_defects(), 1);
        assert_eq!(f.total_forgivenesses_inserted, 1);
        assert_eq!(f.active_forgivenesses_count(), 1);
    }

    #[test]
    fn capacity_eviction_fifo() {
        let mut f = ScarField {
            max_defects: 3,
            ..ScarField::new(10.0, 10.0)
        };
        for i in 0..5 {
            f.insert_trauma(i as f32, i as f32, 100 + i, format!("s{}", i));
        }
        assert_eq!(f.n_defects(), 3);
        // FIFO — first 2 evicted.
        assert_eq!(f.defects[0].created_cycle, 102);
        assert_eq!(f.defects[2].created_cycle, 104);
    }

    #[test]
    fn drift_pulls_complementary_together() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(0.0, 0.0, 100, "s");
        f.insert_forgiveness(5.0, 5.0, 200, "h");
        let initial_dist = f.defects[0].distance_to(&f.defects[1]);
        f.simulate_drift_step();
        let new_dist = f.defects[0].distance_to(&f.defects[1]);
        assert!(new_dist < initial_dist, "drift should reduce distance");
    }

    #[test]
    fn drift_noop_on_single_defect() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(2.0, 3.0, 100, "s");
        let pre_x = f.defects[0].x;
        f.simulate_drift_step();
        assert_eq!(f.defects[0].x, pre_x);
    }

    #[test]
    fn drift_noop_on_two_same_sign() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(0.0, 0.0, 100, "s1");
        f.insert_trauma(5.0, 5.0, 200, "s2");
        let pre_x = f.defects[0].x;
        let pre_x2 = f.defects[1].x;
        f.simulate_drift_step();
        assert_eq!(f.defects[0].x, pre_x);
        assert_eq!(f.defects[1].x, pre_x2);
    }

    #[test]
    fn annihilation_removes_close_complementary() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(1.0, 1.0, 100, "s");
        f.insert_forgiveness(1.1, 1.1, 200, "h"); // very close
        let count = f.detect_annihilations();
        assert_eq!(count, 1);
        assert_eq!(f.n_defects(), 0);
        assert_eq!(f.total_annihilations, 1);
    }

    #[test]
    fn no_annihilation_when_far_apart() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(0.0, 0.0, 100, "s");
        f.insert_forgiveness(8.0, 8.0, 200, "h");
        let count = f.detect_annihilations();
        assert_eq!(count, 0);
        assert_eq!(f.n_defects(), 2);
    }

    #[test]
    fn tick_combines_drift_and_annihilation() {
        // Use velocity что NOT overshoots — gradual convergence.
        let mut f = ScarField {
            drift_velocity: 0.5,
            annihilation_radius: 0.7,
            ..ScarField::new(10.0, 10.0)
        };
        f.insert_trauma(0.0, 0.0, 100, "s");
        f.insert_forgiveness(2.0, 0.0, 200, "h"); // distance 2.0
        let mut annihilated_total = 0;
        for _ in 0..5 {
            annihilated_total += f.tick();
            if f.n_defects() == 0 {
                break;
            }
        }
        assert_eq!(annihilated_total, 1, "should annihilate exactly one pair");
        assert_eq!(f.n_defects(), 0);
    }

    #[test]
    fn tick_returns_zero_when_no_annihilation() {
        let mut f = ScarField {
            drift_velocity: 0.01, // very slow, won't reach annihilation в 1 tick
            annihilation_radius: 0.1,
            ..ScarField::new(10.0, 10.0)
        };
        f.insert_trauma(0.0, 0.0, 100, "s");
        f.insert_forgiveness(5.0, 5.0, 200, "h"); // far away
        let annihilated = f.tick();
        assert_eq!(annihilated, 0);
        assert_eq!(f.n_defects(), 2);
    }

    #[test]
    fn bounds_clamping_during_drift() {
        let mut f = ScarField {
            drift_velocity: 100.0, // huge — would shoot past bounds
            ..ScarField::new(10.0, 10.0)
        };
        f.insert_trauma(0.0, 0.0, 100, "s");
        f.insert_forgiveness(9.9, 9.9, 200, "h");
        f.simulate_drift_step();
        // After drift, all positions must be in [0, width] × [0, height].
        for d in &f.defects {
            assert!(d.x >= 0.0 && d.x <= 10.0);
            assert!(d.y >= 0.0 && d.y <= 10.0);
        }
    }

    #[test]
    fn total_tension_includes_age_decay() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(0.0, 0.0, 100, "s");
        let t_fresh = f.total_tension(100);
        let t_old = f.total_tension(10000);
        assert!(t_old < t_fresh, "tension should decay over time");
    }

    #[test]
    fn empty_field_zero_tension() {
        let f = ScarField::new(10.0, 10.0);
        assert_eq!(f.total_tension(100), 0.0);
    }

    #[test]
    fn manifest_human_readable() {
        let f = ScarField::new(10.0, 10.0);
        let m = f.manifest(100);
        assert!(m.contains("SCAR-FIELD"));
        assert!(m.contains("traumas=0"));
    }

    #[test]
    fn clear_removes_all() {
        let mut f = ScarField::new(10.0, 10.0);
        for i in 0..5 {
            f.insert_trauma(i as f32, i as f32, 100, "s");
        }
        f.clear();
        assert_eq!(f.n_defects(), 0);
    }

    #[test]
    fn zero_winding_not_complementary() {
        let mut zero_a = TopologicalScar::new_trauma(0.0, 0.0, 100, "");
        zero_a.winding_number = 0;
        let mut zero_b = TopologicalScar::new_trauma(1.0, 1.0, 200, "");
        zero_b.winding_number = 0;
        assert!(!zero_a.is_complementary(&zero_b));
    }

    // ─── Sprint #63 P3.1 — Mermin 1979 winding conservation tests ────────────

    #[test]
    fn mermin_conservation_same_sign_does_not_cancel() {
        // Two +1 traumas — same winding sign, не complementary.
        let mut f = ScarField::new(10.0, 10.0);
        f.annihilation_radius = 5.0; // generous
        f.insert_trauma(2.0, 2.0, 100, "t1");
        f.insert_trauma(2.5, 2.5, 100, "t2"); // within radius
        let annihilated = f.detect_annihilations();
        assert_eq!(
            annihilated, 0,
            "same-sign defects don't annihilate (Mermin 1979)"
        );
        assert_eq!(f.n_defects(), 2);
    }

    #[test]
    fn mermin_conservation_opposite_sign_cancels() {
        // +1 trauma + -1 forgiveness → annihilation.
        let mut f = ScarField::new(10.0, 10.0);
        f.annihilation_radius = 5.0;
        f.insert_trauma(2.0, 2.0, 100, "t1");
        f.insert_forgiveness(2.5, 2.5, 100, "f1"); // within radius
        let annihilated = f.detect_annihilations();
        assert_eq!(
            annihilated, 1,
            "complementary pair annihilates (Mermin 1979)"
        );
        assert_eq!(f.n_defects(), 0, "both defects cancelled");
    }

    #[test]
    fn mermin_compound_defects_persist() {
        // |n|=2 defect (compound) — currently не auto-generated, но test verifies
        // что framework supports their persistence (нет artificial decay).
        let mut f = ScarField::new(10.0, 10.0);
        let mut compound = TopologicalScar::new_trauma(3.0, 3.0, 100, "compound");
        compound.winding_number = 2; // 2 stacked traumas
        compound.label = "compound_trauma".into();
        let idx = f.defects.len();
        f.defects.push(compound);
        let _ = idx;
        f.total_scars_inserted += 1;

        // Force tick — compound defect should remain (no complementary partner).
        let annihilated = f.tick();
        assert_eq!(annihilated, 0);
        assert!(f.defects.iter().any(|d| d.winding_number == 2));
    }

    #[test]
    fn mermin_winding_sum_invariant_under_annihilation() {
        // Conservation law: total winding sum doesn't change по annihilation
        // (только complementary pairs cancel — sum already zero для each pair).
        let mut f = ScarField::new(10.0, 10.0);
        f.annihilation_radius = 5.0;
        f.insert_trauma(1.0, 1.0, 100, "t1");
        f.insert_forgiveness(1.5, 1.5, 100, "f1");
        f.insert_trauma(7.0, 7.0, 100, "t2"); // far, no partner
        let sum_before: i32 = f.defects.iter().map(|d| d.winding_number).sum();
        assert_eq!(sum_before, 1); // +1 +(-1) +1 = +1
        let annihilated = f.detect_annihilations();
        assert_eq!(annihilated, 1);
        let sum_after: i32 = f.defects.iter().map(|d| d.winding_number).sum();
        assert_eq!(sum_after, 1, "winding sum invariant under annihilation");
    }

    #[test]
    fn serde_roundtrip() {
        let mut f = ScarField::new(10.0, 10.0);
        f.insert_trauma(2.0, 3.0, 100, "test");
        f.insert_forgiveness(5.0, 5.0, 200, "heal");
        let json = serde_json::to_string(&f).expect("serialize");
        let restored: ScarField = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_defects(), 2);
    }
}
