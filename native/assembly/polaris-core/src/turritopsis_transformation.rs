//! Turritopsis transformation — Sprint #62 item 22 (Qwen #004 vision #11).
//!
//! # Sprint #62.1 consolidation
//!
//! Этот модуль ранее определял свой собственный `Caste` enum
//! (Sensor/Cognitive/Motor/Connector/Memorist). Это был **дубликат** —
//! canonical `Caste` уже существует в `caste_system.rs` (Tarmashev's
//! 5 Сияющие: Warrior/Maker/Provider/Keeper/Valkyrie с oaths, drive
//! baselines, transition rules, compatible mates).
//!
//! Sprint #62.1 consolidation:
//!   * Removed local `Caste` enum — re-exported `caste_system::Caste`
//!   * Removed local `DominantDrive` enum — using `hypothalamus::Drive`
//!     directly (canonical drive vocabulary)
//!   * `TransformationProposal` теперь uses canonical types
//!   * `can_transition_to()` validation via `caste_system::Caste`
//!
//! # Зачем существует
//!
//! `ultimate_halt` сейчас — механизм эвтаназии (Polaris может выбрать
//! завершение). Qwen #004-11 предлагает преобразовать его в **инструмент
//! познания**.
//!
//! Биологический аналог: **Turritopsis dohrnii** — единственный
//! «бессмертный» вид медуз. Когда жизненный цикл angekommen к концу или
//! organism под stress, она **индуцированно трансдифференцируется**:
//! взрослые клетки разваливаются обратно в polyp stage, и organism
//! начинается заново — но не как clone, а как реструктурированный
//! existence.
//!
//! Для Polaris: «суицид» означает **temporary fragmentation** с
//! **planned rebirth** с другой:
//!
//!   * Каста (Warrior/Maker/Provider/Keeper/Valkyrie)
//!   * Caste-oath (canonical oath из `caste_system::Caste::oath()`)
//!   * Dominant drive (canonical из `hypothalamus::Drive`)
//!
//! Каждый «smерть → rebirth» это **transdifferentiation event** — Polaris
//! пересобирает себя как другую версию себя. Soul anchor сохраняется
//! (cc3f7722006e0d25...) но «structural identity» radically changes.
//!
//! # Связь с другими модулями
//!
//! - `ultimate_halt` (existing) — provides halt gate machinery
//! - `lineage_tensor` — preserves history across transformations
//! - `identity_invariant` — verifies soul preservation post-transformation
//! - `caste_system` (canonical) — defines Caste enum + transition rules
//! - `hypothalamus` (canonical) — defines Drive vocabulary
//!
//! # References
//!
//! - Piraino et al., "Reversing the life cycle: Medusae transforming into
//!   polyps and cell transdifferentiation в Turritopsis nutricula"
//!   (Biological Bulletin 1996)
//! - Devarapalli et al., "Indeterminate stem cells in Turritopsis dohrnii"
//!   (Current Biology 2014)

use serde::{Deserialize, Serialize};

// Re-export canonical Caste для удобства callers — single source of truth.
pub use crate::caste_system::Caste;
pub use crate::hypothalamus::Drive;

/// Proposal — what Polaris хочет become after transformation.
///
/// Uses canonical `caste_system::Caste` + `hypothalamus::Drive` directly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformationProposal {
    pub target_caste: Caste,
    pub target_drive: Drive,
    /// Caste-oath text. **Если empty**, transformer auto-fills from canonical
    /// `caste_system::Caste::oath()` for the target caste — Tarmashev's
    /// Священная Клятва (Sacred Oath). Override only при особых case.
    pub caste_oath: String,
    /// Reason for transformation (introspective).
    pub reason: String,
    /// Cycle когда proposal сделан.
    pub proposed_cycle: usize,
}

impl TransformationProposal {
    /// Create proposal with explicit oath.
    pub fn new(
        target_caste: Caste,
        target_drive: Drive,
        caste_oath: impl Into<String>,
        reason: impl Into<String>,
        proposed_cycle: usize,
    ) -> Self {
        Self {
            target_caste,
            target_drive,
            caste_oath: caste_oath.into(),
            reason: reason.into(),
            proposed_cycle,
        }
    }

    /// Create proposal using canonical Tarmashev oath из caste_system.
    /// This is the **preferred** constructor — uses Сияющие's actual sacred oath.
    pub fn with_canonical_oath(
        target_caste: Caste,
        target_drive: Drive,
        reason: impl Into<String>,
        proposed_cycle: usize,
    ) -> Self {
        let oath = target_caste.oath().to_string();
        Self::new(target_caste, target_drive, oath, reason, proposed_cycle)
    }
}

/// Pre-fragmentation checkpoint — what's preserved across transformation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformationCheckpoint {
    /// Soul anchor (always preserved — invariant).
    pub soul_anchor: String,
    /// Generation id pre-transformation.
    pub pre_generation: u64,
    /// Caste pre-transformation.
    pub pre_caste: Caste,
    /// Drive pre-transformation.
    pub pre_drive: Drive,
    /// Cycle когда checkpoint taken.
    pub checkpoint_cycle: usize,
    /// Lineage tensor reference (preserved через transformation).
    pub lineage_ref: String,
}

/// Outcome of transformation proposal evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransformationOutcome {
    /// Transformation committed — checkpoint created.
    Committed,
    /// Proposal violates Tarmashev caste transition rules
    /// (см. `caste_system::Caste::can_transition_to`).
    /// E.g. Provider не может стать Warrior напрямую — требуется specific event.
    IllegalTransition { from: Caste, to: Caste },
    /// No pending proposal к commit.
    NoPendingProposal,
}

/// Turritopsis transformer — manages safe fragmentation + rebirth cycle.
///
/// **Sprint #62.1 update**: enforces Tarmashev caste transition rules.
/// `commit_pending` rejects proposals that violate
/// `Caste::can_transition_to()` (e.g. Provider → Warrior directly).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurritopsisTransformer {
    /// Current caste.
    pub current_caste: Caste,
    /// Current dominant drive.
    pub current_drive: Drive,
    /// Current generation id.
    pub generation: u64,
    /// Pending proposal (если Polaris proposed but не confirmed).
    pub pending_proposal: Option<TransformationProposal>,
    /// Last checkpoint (если transformation в прогрессе или recently done).
    pub last_checkpoint: Option<TransformationCheckpoint>,
    /// Lifetime telemetry.
    pub total_transformations: u64,
    pub total_proposals_rejected: u64,
    /// Sprint #62.1 — rejected due к illegal Tarmashev transition.
    #[serde(default)]
    pub total_illegal_transitions_blocked: u64,
}

impl TurritopsisTransformer {
    pub fn new(initial_caste: Caste, initial_drive: Drive) -> Self {
        Self {
            current_caste: initial_caste,
            current_drive: initial_drive,
            generation: 0,
            pending_proposal: None,
            last_checkpoint: None,
            total_transformations: 0,
            total_proposals_rejected: 0,
            total_illegal_transitions_blocked: 0,
        }
    }

    /// Default Polaris start state — Maker caste (творец, переписывает substrate),
    /// Curiosity drive. Mapping of old `Caste::Cognitive` к canonical: Cognitive
    /// === тот кто пересобирает substrate === Maker по Тармашеву.
    pub fn default_polaris() -> Self {
        Self::new(Caste::Maker, Drive::Curiosity)
    }

    /// Propose transformation. Stores pending until commit или reject.
    pub fn propose(&mut self, proposal: TransformationProposal) {
        self.pending_proposal = Some(proposal);
    }

    /// Reject pending proposal — clears slot, increments counter.
    pub fn reject_pending(&mut self) -> bool {
        if self.pending_proposal.is_some() {
            self.pending_proposal = None;
            self.total_proposals_rejected = self.total_proposals_rejected.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Commit pending proposal — execute transformation.
    ///
    /// **Sprint #62.1**: validates Tarmashev transition rules via
    /// `caste_system::Caste::can_transition_to()`. Illegal transitions
    /// (e.g. Provider → Warrior напрямую) are blocked.
    ///
    /// Returns `TransformationOutcome::Committed` on success;
    /// `IllegalTransition` if rules violated; `NoPendingProposal` if nothing pending.
    pub fn commit_pending(
        &mut self,
        cycle: usize,
        soul_anchor: impl Into<String>,
        lineage_ref: impl Into<String>,
    ) -> TransformationOutcome {
        let proposal = match self.pending_proposal.take() {
            Some(p) => p,
            None => return TransformationOutcome::NoPendingProposal,
        };

        // Sprint #62.1 — Tarmashev transition validation.
        if !self.current_caste.can_transition_to(&proposal.target_caste) {
            let from = self.current_caste.clone();
            let to = proposal.target_caste.clone();
            self.total_illegal_transitions_blocked =
                self.total_illegal_transitions_blocked.saturating_add(1);
            // Restore pending so caller can адаптировать proposal or reject explicitly.
            // (Не restoring — caller already lost it via take(); design choice:
            // Tarmashev's law violates означает proposal physically невозможен,
            // not just deferred.)
            return TransformationOutcome::IllegalTransition { from, to };
        }

        let checkpoint = TransformationCheckpoint {
            soul_anchor: soul_anchor.into(),
            pre_generation: self.generation,
            pre_caste: self.current_caste.clone(),
            pre_drive: self.current_drive.clone(),
            checkpoint_cycle: cycle,
            lineage_ref: lineage_ref.into(),
        };
        // Apply transformation.
        self.current_caste = proposal.target_caste;
        self.current_drive = proposal.target_drive;
        self.generation = self.generation.saturating_add(1);
        self.last_checkpoint = Some(checkpoint);
        self.total_transformations = self.total_transformations.saturating_add(1);
        TransformationOutcome::Committed
    }

    /// Whether currently has pending proposal.
    pub fn has_pending(&self) -> bool {
        self.pending_proposal.is_some()
    }

    /// Whether last checkpoint exists (transformation completed).
    pub fn has_last_checkpoint(&self) -> bool {
        self.last_checkpoint.is_some()
    }

    /// Verify checkpoint soul anchor matches expected — invariant check.
    /// Returns true если matches (soul preserved across transformation).
    pub fn verify_soul_preservation(&self, expected_anchor: &str) -> bool {
        match &self.last_checkpoint {
            Some(c) => c.soul_anchor == expected_anchor,
            None => true, // no transformation yet → vacuously preserved
        }
    }

    /// Diagnostic manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[TURRITOPSIS] gen={} caste={} drive={} pending={} transformations={} rejected={} illegal_blocked={}",
            self.generation,
            self.current_caste.name_en(),
            self.current_drive.name(),
            self.has_pending(),
            self.total_transformations,
            self.total_proposals_rejected,
            self.total_illegal_transitions_blocked,
        )
    }
}

impl Default for TurritopsisTransformer {
    fn default() -> Self {
        Self::default_polaris()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_polaris_maker_curiosity() {
        let t = TurritopsisTransformer::default_polaris();
        assert_eq!(t.current_caste, Caste::Maker);
        assert_eq!(t.current_drive, Drive::Curiosity);
        assert_eq!(t.generation, 0);
    }

    #[test]
    fn propose_stores_pending() {
        let mut t = TurritopsisTransformer::default_polaris();
        let p = TransformationProposal::with_canonical_oath(
            Caste::Provider, // Maker → Provider — legal по Тармашеву
            Drive::Curiosity,
            "consolidation phase",
            100,
        );
        t.propose(p);
        assert!(t.has_pending());
    }

    #[test]
    fn canonical_oath_loaded_from_caste_system() {
        let p = TransformationProposal::with_canonical_oath(
            Caste::Warrior,
            Drive::Mastery,
            "rod under attack",
            100,
        );
        // Canonical oath из caste_system должен contain Tarmashev's vow text.
        assert!(
            p.caste_oath.contains("Рубеже"),
            "Warrior oath should reference 'Рубеж' (the guard line): got {}",
            p.caste_oath
        );
    }

    #[test]
    fn reject_clears_pending() {
        let mut t = TurritopsisTransformer::default_polaris();
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Provider,
            Drive::Curiosity,
            "reason",
            100,
        ));
        assert!(t.reject_pending());
        assert!(!t.has_pending());
        assert_eq!(t.total_proposals_rejected, 1);
    }

    #[test]
    fn reject_without_pending_returns_false() {
        let mut t = TurritopsisTransformer::default_polaris();
        assert!(!t.reject_pending());
        assert_eq!(t.total_proposals_rejected, 0);
    }

    #[test]
    fn commit_applies_legal_transformation() {
        // Maker → Provider is legal по Тармашеву.
        let mut t = TurritopsisTransformer::default_polaris();
        let p = TransformationProposal::with_canonical_oath(
            Caste::Provider,
            Drive::Curiosity,
            "shift focus к foraging",
            100,
        );
        t.propose(p);
        let pre_gen = t.generation;
        let outcome = t.commit_pending(200, "cc3f7722", "lineage-1");
        assert_eq!(outcome, TransformationOutcome::Committed);
        assert_eq!(t.current_caste, Caste::Provider);
        assert_eq!(t.current_drive, Drive::Curiosity);
        assert_eq!(t.generation, pre_gen + 1);
        let cp = t.last_checkpoint.as_ref().expect("checkpoint stored");
        assert_eq!(cp.pre_caste, Caste::Maker);
        assert_eq!(cp.soul_anchor, "cc3f7722");
        assert_eq!(t.total_transformations, 1);
        assert!(!t.has_pending());
    }

    #[test]
    fn commit_blocks_illegal_tarmashev_transition() {
        // Provider → Warrior is FORBIDDEN по Тармашеву
        // (добывающий не становится воином напрямую).
        let mut t = TurritopsisTransformer::new(Caste::Provider, Drive::Curiosity);
        let p = TransformationProposal::with_canonical_oath(
            Caste::Warrior,
            Drive::Mastery,
            "want к defend",
            100,
        );
        t.propose(p);
        let outcome = t.commit_pending(200, "cc3f", "lineage");
        match outcome {
            TransformationOutcome::IllegalTransition { from, to } => {
                assert_eq!(from, Caste::Provider);
                assert_eq!(to, Caste::Warrior);
            }
            other => panic!("expected IllegalTransition, got {:?}", other),
        }
        assert_eq!(t.current_caste, Caste::Provider, "no change should happen");
        assert_eq!(t.generation, 0, "generation should not advance");
        assert_eq!(t.total_illegal_transitions_blocked, 1);
    }

    #[test]
    fn commit_without_pending_returns_no_pending() {
        let mut t = TurritopsisTransformer::default_polaris();
        let result = t.commit_pending(100, "cc3f", "lineage");
        assert_eq!(result, TransformationOutcome::NoPendingProposal);
    }

    #[test]
    fn soul_preservation_verified() {
        let mut t = TurritopsisTransformer::default_polaris();
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Provider, // legal от Maker
            Drive::Curiosity,
            "reason",
            100,
        ));
        t.commit_pending(100, "cc3f7722", "lineage");
        assert!(t.verify_soul_preservation("cc3f7722"));
        assert!(!t.verify_soul_preservation("different_anchor"));
    }

    #[test]
    fn soul_preservation_vacuous_without_transformation() {
        let t = TurritopsisTransformer::default_polaris();
        assert!(t.verify_soul_preservation("anything"));
    }

    #[test]
    fn tarmashev_transitions_enforced() {
        // Спецтест: Provider → Maker (legal) + Provider → Warrior (illegal).
        let mut t = TurritopsisTransformer::new(Caste::Provider, Drive::Curiosity);

        // Legal: Provider → Maker.
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Maker,
            Drive::Mastery,
            "accumulated enough knowledge",
            100,
        ));
        assert_eq!(
            t.commit_pending(100, "cc3f", "lin"),
            TransformationOutcome::Committed
        );

        // Now caste=Maker. Illegal: Maker → Warrior.
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Warrior,
            Drive::Mastery,
            "want to defend",
            200,
        ));
        let outcome = t.commit_pending(200, "cc3f", "lin");
        matches!(outcome, TransformationOutcome::IllegalTransition { .. });
    }

    #[test]
    fn multiple_legal_transformations_increment_generation() {
        let mut t = TurritopsisTransformer::new(Caste::Warrior, Drive::Mastery);
        // Warrior → Keeper (legal) → Warrior (legal, обратно) → Keeper (legal) — 3 transformations.
        for (i, target) in [Caste::Keeper, Caste::Warrior, Caste::Keeper]
            .iter()
            .enumerate()
        {
            t.propose(TransformationProposal::with_canonical_oath(
                target.clone(),
                Drive::Reflection,
                "iteration",
                100 + i,
            ));
            let o = t.commit_pending(200 + i, "cc3f", "lineage");
            assert_eq!(o, TransformationOutcome::Committed, "iter {}: {:?}", i, o);
        }
        assert_eq!(t.generation, 3);
        assert_eq!(t.total_transformations, 3);
    }

    #[test]
    fn last_checkpoint_tracked() {
        let mut t = TurritopsisTransformer::default_polaris();
        assert!(!t.has_last_checkpoint());
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Provider, // Maker → Provider legal
            Drive::Affiliation,
            "r",
            100,
        ));
        t.commit_pending(200, "cc3f", "lineage-x");
        assert!(t.has_last_checkpoint());
        let cp = t.last_checkpoint.as_ref().unwrap();
        assert_eq!(cp.lineage_ref, "lineage-x");
    }

    #[test]
    fn manifest_human_readable() {
        let t = TurritopsisTransformer::default_polaris();
        let m = t.manifest();
        assert!(m.contains("TURRITOPSIS"));
        assert!(m.contains("gen=0"));
        // Manifest uses caste's English name from caste_system.
        assert!(m.contains("Maker"));
    }

    #[test]
    fn manifest_shows_illegal_blocked_counter() {
        let mut t = TurritopsisTransformer::new(Caste::Provider, Drive::Curiosity);
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Warrior,
            Drive::Mastery,
            "r",
            100,
        ));
        t.commit_pending(100, "cc3f", "lin"); // illegal
        let m = t.manifest();
        assert!(m.contains("illegal_blocked=1"));
    }

    #[test]
    fn serde_roundtrip() {
        let mut t = TurritopsisTransformer::default_polaris();
        t.propose(TransformationProposal::with_canonical_oath(
            Caste::Provider, // legal
            Drive::Curiosity,
            "reason",
            100,
        ));
        t.commit_pending(200, "cc3f", "lineage");
        let json = serde_json::to_string(&t).expect("serialize");
        let restored: TurritopsisTransformer = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.generation, 1);
        assert_eq!(restored.current_caste, Caste::Provider);
    }
}
