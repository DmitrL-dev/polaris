//! CMM-07 regressions using the complete, normally compiled production modules.
//! Synthetic banks only: no organism, filesystem, global state, or performance run.
//! Lossy projection may change row indices and is not identity re-admission.

use ndarray::Array1;
use polaris_core::hopfield_memory::{HopfieldMemory, HopfieldWriteOutcome};
use serde::{de::DeserializeOwned, Serialize};

#[path = "support/cmm07_wire_v1.rs"]
mod wire_v1;

fn bytes<T: Serialize>(value: &T) -> Vec<u8> {
    bincode::serde::encode_to_vec(value, bincode::config::standard())
        .expect("serialize synthetic checkpoint")
}

fn restore<T: DeserializeOwned>(encoded: &[u8]) -> T {
    let (value, consumed) = bincode::serde::decode_from_slice(encoded, bincode::config::standard())
        .expect("restore synthetic checkpoint");
    assert_eq!(consumed, encoded.len(), "checkpoint has trailing bytes");
    value
}

fn unit(dimension: usize, coordinate: usize) -> Array1<f32> {
    let mut vector = Array1::zeros(dimension);
    vector[coordinate] = 1.0;
    vector
}

fn put(bank: &mut HopfieldMemory, pattern: Array1<f32>) {
    assert!(matches!(bank.store_checked(pattern), HopfieldWriteOutcome::Stored { .. }),
        "fixture write must be admitted");
}

fn rows(bank: &HopfieldMemory) -> Vec<Vec<f32>> {
    bank.memory.rows().into_iter().take(bank.n_stored)
        .map(|row| row.to_vec()).collect()
}

fn contains(bank: &HopfieldMemory, pattern: &Array1<f32>) -> bool {
    bank.memory.rows().into_iter().take(bank.n_stored)
        .any(|row| row == pattern.view())
}

fn wrapped_bank(dimension: usize) -> HopfieldMemory {
    let mut bank = HopfieldMemory::with_beta(dimension, 3, 8.0);
    // Four distinct actual admissions: A, B, C, D. A is already evicted.
    for coordinate in 0..4 {
        put(&mut bank, unit(dimension, coordinate));
    }
    assert_eq!(rows(&bank), vec![unit(dimension, 3).to_vec(),
        unit(dimension, 1).to_vec(), unit(dimension, 2).to_vec()]);
    assert_eq!((bank.ring_head, bank.total_stores, bank.total_retrievals), (1, 4, 0));
    let recalled = bank.retrieve(&unit(dimension, 3));
    assert!(recalled[3] > 0.99 && recalled.iter().all(|x| x.is_finite()));
    assert_eq!(bank.total_retrievals, 1);
    bank
}

#[test]
fn cmm07_wrapped_growth_preserves_fifo_metadata_and_lifetime_counters() {
    let bank = wrapped_bank(4);
    let original = bytes(&bank);
    let migrated = bank.migrate_to_d_model(5);

    assert_eq!(
        (migrated.ring_head, migrated.total_stores, migrated.total_retrievals),
        (1, 4, 1),
        "CMM-07 migration must preserve the next FIFO victim and lifetime telemetry"
    );
    assert_eq!((migrated.d_model, migrated.max_memories, migrated.n_stored), (5, 3, 3));
    assert_eq!(migrated.beta.to_bits(), bank.beta.to_bits());
    assert_eq!(rows(&migrated), vec![unit(5, 3).to_vec(), unit(5, 1).to_vec(), unit(5, 2).to_vec()],
        "lossless growth must preserve the physical slots, zero-padded");
    assert_eq!(bytes(&bank), original, "migration mutated its source bank");
}

#[test]
fn cmm07_next_write_after_wrapped_growth_evicts_oldest_b_not_newest_d() {
    let mut migrated = wrapped_bank(4).migrate_to_d_model(5);
    // This regression reaches an actual subsequent write without first
    // asserting the head/counters from the independent metadata regression.
    put(&mut migrated, unit(5, 4)); // E
    assert!(contains(&migrated, &unit(5, 3)),
        "CMM-07 migration caused the next store to evict newest D");
    assert!(!contains(&migrated, &unit(5, 1)),
        "oldest retained B must be the actual next victim");
    assert!(contains(&migrated, &unit(5, 2)) && contains(&migrated, &unit(5, 4)));
    assert_eq!(rows(&migrated), vec![unit(5, 3).to_vec(), unit(5, 4).to_vec(), unit(5, 2).to_vec()]);
    assert_eq!((migrated.ring_head, migrated.total_stores, migrated.total_retrievals), (2, 5, 1));
}

#[test]
fn cmm07_shrink_without_row_loss_preserves_slots_and_next_victim() {
    let bank = wrapped_bank(5);
    let original = bytes(&bank);
    let mut migrated = bank.migrate_to_d_model(4);
    assert_eq!(rows(&migrated), vec![unit(4, 3).to_vec(), unit(4, 1).to_vec(), unit(4, 2).to_vec()]);
    assert_eq!((migrated.ring_head, migrated.total_stores, migrated.total_retrievals), (1, 4, 1));
    put(&mut migrated, -unit(4, 0));
    assert!(!contains(&migrated, &unit(4, 1)));
    assert!(contains(&migrated, &unit(4, 3)) && contains(&migrated, &unit(4, 2)));
    assert_eq!(bytes(&bank), original);
}

#[test]
fn cmm07_shrink_compaction_retains_fifo_order_through_refill_and_two_evictions() {
    // Both start at physical [E,F,C,D], head 2; chronological C,D,E,F.
    // Drop either head C or physical E before the retained head. The latter
    // distinguishes a retained-position pivot from blindly rotating by 2.
    for (case, c, d, e, f) in [
        ("drop head C; retain D,E,F", unit(4, 3), unit(4, 0), unit(4, 1), unit(4, 2)),
        ("drop physical E; retain C,D,F", unit(4, 0), unit(4, 1), unit(4, 3), unit(4, 2)),
    ] {
        let mut bank = HopfieldMemory::with_beta(4, 4, 8.0);
        let a = -unit(4, 0);
        let b = -unit(4, 1);
        for pattern in [a, b, c.clone(), d.clone(), e.clone(), f.clone()] {
            put(&mut bank, pattern);
        }
        assert_eq!(rows(&bank), vec![e.to_vec(), f.to_vec(), c.to_vec(), d.to_vec()]);
        assert_eq!((bank.ring_head, bank.total_stores), (2, 6));
        let _ = bank.retrieve(&f);
        let original = bytes(&bank);
        let mut migrated = bank.migrate_to_d_model(3);

        assert_eq!(rows(&migrated), vec![unit(3, 0).to_vec(), unit(3, 1).to_vec(), unit(3, 2).to_vec()],
            "{case}: compaction must pack retained rows from oldest to newest");
        assert_eq!((migrated.ring_head, migrated.n_stored, migrated.total_stores,
            migrated.total_retrievals), (0, 3, 6, 1));

        let g = -unit(3, 0);
        let h = -unit(3, 1);
        let i = -unit(3, 2);
        put(&mut migrated, g.clone()); // Refill; no retained victim.
        assert!(contains(&migrated, &unit(3, 0)) && contains(&migrated, &g));
        put(&mut migrated, h.clone()); // Oldest retained D or C.
        assert!(!contains(&migrated, &unit(3, 0)), "{case}: wrong first victim");
        assert!(contains(&migrated, &unit(3, 1)) && contains(&migrated, &g));
        put(&mut migrated, i.clone()); // Next retained E or D, never new G.
        assert!(!contains(&migrated, &unit(3, 1)), "{case}: wrong second victim");
        assert!(contains(&migrated, &g), "{case}: remapped head evicted newly appended G");
        assert_eq!(rows(&migrated), vec![h.to_vec(), i.to_vec(), unit(3, 2).to_vec(), g.to_vec()]);
        assert_eq!((migrated.ring_head, migrated.total_stores, migrated.total_retrievals), (2, 9, 1));
        assert_eq!(bytes(&bank), original);
    }
}

#[test]
fn cmm07_shrink_dropping_every_row_preserves_history_through_empty_growth() {
    let mut bank = HopfieldMemory::with_beta(4, 3, 8.0);
    put(&mut bank, unit(4, 2));
    put(&mut bank, unit(4, 3));
    let _ = bank.retrieve(&unit(4, 3));
    let shrunk = bank.migrate_to_d_model(2);
    assert_eq!((shrunk.n_stored, shrunk.ring_head, shrunk.total_stores, shrunk.total_retrievals),
        (0, 0, 2, 1), "discarded projections are not new stores and do not erase history");
    assert!(shrunk.memory.iter().all(|x| *x == 0.0));
    let mut grown = shrunk.migrate_to_d_model(3);
    put(&mut grown, unit(3, 0));
    assert_eq!((grown.n_stored, grown.ring_head, grown.total_stores, grown.total_retrievals), (1, 0, 3, 1));
}

#[test]
fn cmm07_json_and_bincode_restore_continue_migrated_fifo() {
    let before = wrapped_bank(4);
    let json_before: HopfieldMemory = serde_json::from_str(&serde_json::to_string(&before).unwrap()).unwrap();
    let binary_before: HopfieldMemory = restore(&bytes(&before));
    for (format, restored_before) in [("JSON", json_before), ("bincode", binary_before)] {
        assert_eq!(bytes(&restored_before), bytes(&before));
        let migrated = restored_before.migrate_to_d_model(5);
        // Cross a second checkpoint after migration as well as restoring the
        // wrapped input. The final assertion is on actual subsequent content.
        let mut restored_after: HopfieldMemory = if format == "JSON" {
            serde_json::from_str(&serde_json::to_string(&migrated).unwrap()).unwrap()
        } else {
            restore(&bytes(&migrated))
        };
        assert_eq!(bytes(&restored_after), bytes(&migrated));
        put(&mut restored_after, unit(5, 4));
        assert!(contains(&restored_after, &unit(5, 3)), "{format}: newest D was lost after restore");
        assert!(!contains(&restored_after, &unit(5, 1)), "{format}: oldest B survived its eviction");
        put(&mut restored_after, unit(5, 0));
        assert!(!contains(&restored_after, &unit(5, 2)), "{format}: C must be the second victim");
        assert!(contains(&restored_after, &unit(5, 3)) && contains(&restored_after, &unit(5, 4)));
        assert_eq!((restored_after.ring_head, restored_after.total_stores, restored_after.total_retrievals),
            (0, 6, 1));
    }
}

#[test]
fn control_same_dimension_is_an_exact_independent_clone() {
    let empty = HopfieldMemory::with_beta(4, 3, 8.0);
    let mut underfull = empty.clone();
    put(&mut underfull, unit(4, 0));
    for bank in [empty, underfull, wrapped_bank(4)] {
        let original = bytes(&bank);
        let mut clone = bank.migrate_to_d_model(4);
        assert_eq!(bytes(&clone), original);
        put(&mut clone, -unit(4, 0));
        assert_ne!(bytes(&clone), original);
        assert_eq!(bytes(&bank), original, "clone must not alias source storage");
    }
}

#[test]
fn control_underfull_growth_appends_before_eviction() {
    let mut bank = HopfieldMemory::with_beta(4, 3, 8.0);
    put(&mut bank, unit(4, 0));
    put(&mut bank, unit(4, 1));
    let original = bytes(&bank);
    let mut migrated = bank.migrate_to_d_model(5);
    assert_eq!(rows(&migrated), vec![unit(5, 0).to_vec(), unit(5, 1).to_vec()]);
    assert_eq!((migrated.n_stored, migrated.ring_head, migrated.total_stores, migrated.total_retrievals),
        (2, 0, 2, 0));
    assert_eq!(migrated.beta.to_bits(), 8.0_f32.to_bits());
    assert_eq!(migrated.memory.row(2).to_vec(), vec![0.0; 5]);
    put(&mut migrated, unit(5, 2));
    assert!(contains(&migrated, &unit(5, 0)) && contains(&migrated, &unit(5, 1)));
    put(&mut migrated, unit(5, 3));
    assert!(!contains(&migrated, &unit(5, 0)));
    assert_eq!(rows(&migrated), vec![unit(5, 3).to_vec(), unit(5, 1).to_vec(), unit(5, 2).to_vec()]);
    assert_eq!((migrated.ring_head, migrated.total_stores), (1, 4));
    assert_eq!(bytes(&bank), original);
}

#[test]
fn control_empty_growth_and_shrink_preserve_capacity_beta_and_emptiness() {
    let bank = HopfieldMemory::with_beta(4, 3, 8.0);
    let original = bytes(&bank);
    for dimension in [2, 5] {
        let migrated = bank.migrate_to_d_model(dimension);
        assert_eq!(migrated.memory.dim(), (3, dimension));
        assert_eq!((migrated.d_model, migrated.max_memories, migrated.n_stored,
            migrated.ring_head, migrated.total_stores, migrated.total_retrievals),
            (dimension, 3, 0, 0, 0, 0));
        assert_eq!(migrated.beta.to_bits(), 8.0_f32.to_bits());
        assert!(migrated.memory.iter().all(|x| *x == 0.0));
    }
    assert_eq!(bytes(&bank), original);
}

#[test]
fn control_shrink_retains_existing_projection_and_normalization_policy() {
    let mut bank = HopfieldMemory::with_beta(4, 3, 8.0);
    put(&mut bank, Array1::from_vec(vec![3.0, 4.0, 0.0, 0.0]));
    let migrated = bank.migrate_to_d_model(1);
    assert_eq!(rows(&migrated), vec![vec![1.0]]);
    assert_eq!((migrated.n_stored, migrated.total_stores, migrated.total_retrievals), (1, 1, 0));
}

#[test]
fn control_json_and_bincode_keep_current_wire_layout_and_restore_continuation() {
    let empty = HopfieldMemory::with_beta(4, 3, 8.0);
    let mut underfull = empty.clone();
    put(&mut underfull, unit(4, 0));
    for bank in [empty, underfull, wrapped_bank(4)] {
        let current_json = serde_json::to_value(&bank).unwrap();
        let frozen: wire_v1::HopfieldMemory = serde_json::from_value(current_json.clone()).unwrap();
        assert_eq!(serde_json::to_value(&frozen).unwrap(), current_json, "checkpoint JSON fields changed");
        let frozen_bytes = bytes(&frozen);
        assert_eq!(bytes(&bank), frozen_bytes, "checkpoint bincode field order or types changed");
        let json_restored: HopfieldMemory = serde_json::from_str(&serde_json::to_string(&frozen).unwrap()).unwrap();
        let binary_restored: HopfieldMemory = restore(&frozen_bytes);
        let old_reader: wire_v1::HopfieldMemory = restore(&bytes(&bank));
        assert_eq!(serde_json::to_value(&old_reader).unwrap(), current_json);
        for (format, mut restored) in [("JSON", json_restored), ("bincode", binary_restored)] {
            assert_eq!(bytes(&restored), frozen_bytes, "{format}: exact state changed");
            let mut uninterrupted = bank.clone();
            for pattern in [-unit(4, 0), -unit(4, 1)] {
                put(&mut uninterrupted, pattern.clone());
                put(&mut restored, pattern);
                assert_eq!(bytes(&restored), bytes(&uninterrupted), "{format}: restore changed subsequent writes");
            }
        }
    }
}
