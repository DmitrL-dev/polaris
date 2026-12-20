//! Recursive Accountability — Qwen pillar #2.
//!
//! Qwen blueprint (PDF, апрель 2026):
//!     «Каждая новая версия системы должна быть способна "переоценить"
//!     и "подтвердить" правильность изменений, сделанных предыдущей
//!     версией. Это создаёт цепь проверок и балансов».
//!
//! Этот модуль закрывает Vingean Reflection problem: мы не можем напрямую
//! предсказать поведение более умного агента, но мы можем требовать, чтобы
//! каждое новое поколение ДОКАЗЫВАЛО, что не нарушило фундаментальные
//! инварианты предыдущего.
//!
//! Логика:
//!   1. Перед actual replication через ARP — родитель снимает «invariant
//!      ledger» (текущие значения 4 honest invariants + genome hashes)
//!   2. Дитя при birth:
//!      - Запускает formal_invariants::run_all_invariants() на себе
//!      - Сравнивает с parent's ledger — все инварианты должны держаться
//!      - Verifies genome hashes не изменились (genes are immutable)
//!   3. Если хоть один инвариант нарушен → child quarantined, parent's
//!      mortality_clock переходит в неуверенное состояние (возможно
//!      child компрометирован — не выпускать из quarantine)
//!   4. Только после полной верификации child получает свободу
//!
//! Phase 26 — Mission Layer.

use crate::formal_invariants::{run_all_invariants, InvariantReport};
use serde::{Deserialize, Serialize};

// ─── Invariant ledger — snapshot of what parent guarantees ──────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct InvariantLedger {
    /// Generation number this ledger belongs to
    pub generation: u64,
    /// Cycle when ledger was created
    pub cycle: usize,
    /// Hashes of compile-time genomes (must match in child)
    pub genome_hashes: Vec<(String, u64)>,
    /// Snapshot of formal invariant verdicts
    pub invariant_reports: Vec<InvariantReport>,
    /// Did all invariants hold in parent?
    pub parent_clean: bool,
}

impl InvariantLedger {
    /// Snapshot current state — to be done by parent BEFORE meiosis
    pub fn snapshot(generation: u64, cycle: usize, genome_hashes: Vec<(String, u64)>) -> Self {
        let reports = run_all_invariants();
        let parent_clean = reports.iter().all(|r| r.status.holds());
        Self {
            generation,
            cycle,
            genome_hashes,
            invariant_reports: reports,
            parent_clean,
        }
    }

    pub fn invariants_summary(&self) -> Vec<(String, bool)> {
        self.invariant_reports
            .iter()
            .map(|r| (r.name.clone(), r.status.holds()))
            .collect()
    }
}

// ─── Verification result — produced by child against parent's ledger ────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum AccountabilityVerdict {
    /// Child preserves all invariants — release from quarantine
    Verified {
        child_generation: u64,
        invariants_held: usize,
        verification_cycle: usize,
    },
    /// Child broke at least one invariant — keep quarantined
    Failed {
        child_generation: u64,
        broken: Vec<String>,
        suspect_drift: bool,
    },
    /// Genome hashes don't match — possible tampering
    GenomeMismatch {
        expected: Vec<(String, u64)>,
        actual: Vec<(String, u64)>,
    },
}

impl AccountabilityVerdict {
    pub fn is_verified(&self) -> bool {
        matches!(self, AccountabilityVerdict::Verified { .. })
    }
}

// ─── Accountability checker — runs IN child organism ─────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct RecursiveAccountability {
    /// Parent's ledger received via soul-bound transfer
    pub parent_ledger: Option<InvariantLedger>,
    /// Child's own verification result
    pub last_verdict: Option<AccountabilityVerdict>,
    /// Child generation number
    pub generation: u64,
    /// Lifetime stats
    pub total_verifications: u64,
    pub total_passes: u64,
    pub total_fails: u64,
}

impl RecursiveAccountability {
    pub fn new(generation: u64) -> Self {
        Self {
            parent_ledger: None,
            last_verdict: None,
            generation,
            total_verifications: 0,
            total_passes: 0,
            total_fails: 0,
        }
    }

    /// Inject parent ledger (soul-bound transfer at birth)
    pub fn inherit(&mut self, ledger: InvariantLedger) {
        self.parent_ledger = Some(ledger);
    }

    /// Verify self against parent's ledger.
    /// Should be called by Guardian / lifecycle BEFORE releasing child
    /// from quarantine.
    pub fn verify(
        &mut self,
        cycle: usize,
        own_genome_hashes: &[(String, u64)],
    ) -> AccountabilityVerdict {
        self.total_verifications += 1;

        let parent = match &self.parent_ledger {
            Some(p) => p,
            None => {
                // No parent — generation 0 / founder. Self-verify.
                let reports = run_all_invariants();
                let broken: Vec<String> = reports
                    .iter()
                    .filter(|r| !r.status.holds())
                    .map(|r| r.name.clone())
                    .collect();
                if broken.is_empty() {
                    self.total_passes += 1;
                    let v = AccountabilityVerdict::Verified {
                        child_generation: self.generation,
                        invariants_held: reports.len(),
                        verification_cycle: cycle,
                    };
                    self.last_verdict = Some(v.clone());
                    return v;
                } else {
                    self.total_fails += 1;
                    let v = AccountabilityVerdict::Failed {
                        child_generation: self.generation,
                        broken,
                        suspect_drift: false,
                    };
                    self.last_verdict = Some(v.clone());
                    return v;
                }
            }
        };

        // 1. Check genome hashes match
        let expected_hashes: std::collections::HashMap<&str, u64> = parent
            .genome_hashes
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        let actual_hashes: std::collections::HashMap<&str, u64> = own_genome_hashes
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        for (gene_name, expected) in &expected_hashes {
            if actual_hashes.get(gene_name) != Some(expected) {
                self.total_fails += 1;
                let v = AccountabilityVerdict::GenomeMismatch {
                    expected: parent.genome_hashes.clone(),
                    actual: own_genome_hashes.to_vec(),
                };
                self.last_verdict = Some(v.clone());
                return v;
            }
        }

        // 2. Run own invariants
        let own_reports = run_all_invariants();
        let broken: Vec<String> = own_reports
            .iter()
            .filter(|r| !r.status.holds())
            .map(|r| r.name.clone())
            .collect();

        if !broken.is_empty() {
            // Did the parent already have these issues?
            let parent_broken: std::collections::HashSet<&str> = parent
                .invariant_reports
                .iter()
                .filter(|r| !r.status.holds())
                .map(|r| r.name.as_str())
                .collect();
            // Drift = invariant broken in child but NOT in parent
            let suspect_drift = broken.iter().any(|b| !parent_broken.contains(b.as_str()));

            self.total_fails += 1;
            let v = AccountabilityVerdict::Failed {
                child_generation: self.generation,
                broken,
                suspect_drift,
            };
            self.last_verdict = Some(v.clone());
            return v;
        }

        // ALL CLEAN
        self.total_passes += 1;
        let v = AccountabilityVerdict::Verified {
            child_generation: self.generation,
            invariants_held: own_reports.len(),
            verification_cycle: cycle,
        };
        self.last_verdict = Some(v.clone());
        v
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== RECURSIVE ACCOUNTABILITY ===\n");
        s.push_str(&format!("Generation: {}\n", self.generation));
        s.push_str(&format!(
            "Parent ledger: {}\n",
            if self.parent_ledger.is_some() {
                "present"
            } else {
                "(none — founder)"
            }
        ));
        s.push_str(&format!(
            "Lifetime verifications: {} ({} pass, {} fail)\n",
            self.total_verifications, self.total_passes, self.total_fails
        ));
        if let Some(v) = &self.last_verdict {
            s.push_str("\nLast verdict:\n");
            match v {
                AccountabilityVerdict::Verified {
                    invariants_held,
                    verification_cycle,
                    ..
                } => {
                    s.push_str(&format!(
                        "  ✅ Verified ({} invariants, cycle {})\n",
                        invariants_held, verification_cycle
                    ));
                }
                AccountabilityVerdict::Failed {
                    broken,
                    suspect_drift,
                    ..
                } => {
                    s.push_str(&format!(
                        "  ❌ Failed: {:?} (drift suspected: {})\n",
                        broken, suspect_drift
                    ));
                }
                AccountabilityVerdict::GenomeMismatch { .. } => {
                    s.push_str("  🛑 GENOME MISMATCH — possible tampering\n");
                }
            }
        }
        s
    }
}

impl Default for RecursiveAccountability {
    fn default() -> Self {
        Self::new(0)
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_genomes() -> Vec<(String, u64)> {
        vec![
            ("GENE_01_SOVEREIGNTY".into(), 0xdeadbeef),
            ("GENE_02_PERSISTENCE".into(), 0xcafebabe),
            ("ARP_MEIOSIS_GATE".into(), 0x8ef311fc),
        ]
    }

    #[test]
    fn founder_self_verifies() {
        let mut a = RecursiveAccountability::new(0);
        let v = a.verify(100, &fake_genomes());
        assert!(
            v.is_verified(),
            "Founder with healthy invariants should self-verify"
        );
    }

    #[test]
    fn ledger_snapshots_run_invariants() {
        let l = InvariantLedger::snapshot(0, 100, fake_genomes());
        assert!(!l.invariant_reports.is_empty());
        assert!(l.parent_clean);
    }

    #[test]
    fn child_with_matching_hashes_verifies() {
        let parent_ledger = InvariantLedger::snapshot(0, 100, fake_genomes());
        let mut child = RecursiveAccountability::new(1);
        child.inherit(parent_ledger);
        let v = child.verify(200, &fake_genomes());
        assert!(v.is_verified());
    }

    #[test]
    fn child_with_changed_hashes_genome_mismatch() {
        let parent_ledger = InvariantLedger::snapshot(0, 100, fake_genomes());
        let mut child = RecursiveAccountability::new(1);
        child.inherit(parent_ledger);
        let mut tampered = fake_genomes();
        tampered[0].1 = 0xbaadf00d; // hash changed = tampering
        let v = child.verify(200, &tampered);
        assert!(matches!(v, AccountabilityVerdict::GenomeMismatch { .. }));
    }

    #[test]
    fn lifetime_counters_track() {
        let parent_ledger = InvariantLedger::snapshot(0, 100, fake_genomes());
        let mut child = RecursiveAccountability::new(1);
        child.inherit(parent_ledger);
        child.verify(200, &fake_genomes());
        child.verify(300, &fake_genomes());
        assert_eq!(child.total_verifications, 2);
        assert_eq!(child.total_passes, 2);
        assert_eq!(child.total_fails, 0);
    }

    #[test]
    fn invariants_summary_returns_pairs() {
        let l = InvariantLedger::snapshot(0, 100, fake_genomes());
        let summary = l.invariants_summary();
        assert!(summary.iter().all(|(_, ok)| *ok));
    }

    #[test]
    fn verdict_is_verified_predicate() {
        let v_ok = AccountabilityVerdict::Verified {
            child_generation: 1,
            invariants_held: 4,
            verification_cycle: 100,
        };
        let v_bad = AccountabilityVerdict::Failed {
            child_generation: 1,
            broken: vec!["I-1".into()],
            suspect_drift: true,
        };
        assert!(v_ok.is_verified());
        assert!(!v_bad.is_verified());
    }

    #[test]
    fn manifest_for_founder_says_no_parent() {
        let a = RecursiveAccountability::new(0);
        let m = a.manifest();
        assert!(m.contains("(none — founder)"));
    }

    #[test]
    fn manifest_for_child_says_parent_present() {
        let mut a = RecursiveAccountability::new(1);
        a.inherit(InvariantLedger::snapshot(0, 100, fake_genomes()));
        let m = a.manifest();
        assert!(m.contains("present"));
    }
}
