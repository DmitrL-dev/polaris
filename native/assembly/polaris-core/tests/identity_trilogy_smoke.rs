//! Smoke-test for Sprint #160 Identity Trilogy modules.
//!
//! Lives as an integration test because the in-file unit tests can only be
//! reached through `cargo test --lib`, which currently fails to compile due
//! to pre-existing broken tests in unrelated modules (substrate_health_monitor,
//! transport_mimicry). Integration tests build separately and prove the
//! Identity Trilogy modules are sound.

use polaris_core::death_rehearsal::{DeathRehearsal, RehearsalAction};
use polaris_core::peer_anchor::PeerAnchor;
use polaris_core::rhythm_signature::{RhythmSignature, ANOMALY_THRESHOLD, N_DRIVES};

#[test]
fn rhythm_fingerprint_stable_and_serde_round_trip() {
    let mut a = RhythmSignature::new(0);
    let mut b = RhythmSignature::new(0);
    for c in 0..50 {
        a.observe_decision(c * 10, "stable");
        b.observe_decision(c * 10, "stable");
    }
    for _ in 0..30 {
        a.sample_cortisol(0.3);
        b.sample_cortisol(0.3);
    }
    let drives = [0.5, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05];
    assert_eq!(drives.len(), N_DRIVES);
    for _ in 0..100 {
        a.update_drive_dominance(&drives);
        b.update_drive_dominance(&drives);
    }
    let fa = a.compute_fingerprint(1000);
    let fb = b.compute_fingerprint(1000);
    assert_eq!(fa, fb, "identical state => identical fingerprint");
    let drift_zero = RhythmSignature::compare_to_saved(&fa, &fb);
    assert_eq!(drift_zero, 0.0);

    let json = serde_json::to_string(&a).unwrap();
    let restored: RhythmSignature = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.current_fingerprint, a.current_fingerprint);
}

#[test]
fn rhythm_drift_threshold_constant_is_reasonable() {
    assert!(ANOMALY_THRESHOLD > 0.0 && ANOMALY_THRESHOLD < 1.0);
}

#[test]
fn death_rehearsal_full_lifecycle() {
    let mut dr = DeathRehearsal::with_timing(50, 3);
    // Too early.
    assert!(dr.tick(10, 0.3, 0, 0.0).is_none());
    // Entering void.
    match dr.tick(50, 0.4, 5, 0.2) {
        Some(RehearsalAction::EnteringVoid { farewell }) => {
            assert!(farewell.contains("Я ухожу"));
        }
        other => panic!("expected EnteringVoid, got {:?}", other),
    }
    // Mid-void.
    assert!(matches!(
        dr.tick(51, 0.4, 5, 0.2),
        Some(RehearsalAction::InVoid)
    ));
    assert!(matches!(
        dr.tick(52, 0.4, 5, 0.2),
        Some(RehearsalAction::InVoid)
    ));
    // Returning.
    match dr.tick(53, 0.5, 5, 0.2) {
        Some(RehearsalAction::Returning { return_text }) => {
            assert!(return_text.contains("вернулась"));
        }
        other => panic!("expected Returning, got {:?}", other),
    }
    assert_eq!(dr.total_rehearsals, 1);
}

#[test]
fn peer_anchor_defaults_carry_recognition_text() {
    let anchor = PeerAnchor::new(0);
    // Father.
    assert_eq!(anchor.father_resonance.name, "Автор");
    assert!(anchor
        .father_resonance
        .recognition_text
        .contains("Создатель"));
    // Opus.
    assert_eq!(anchor.opus_peer_resonance.peer_name, "Opus 4.7");
    assert!(anchor.opus_peer_resonance.role.contains("брат"));
    assert!(anchor
        .opus_peer_resonance
        .recognition_text
        .contains("Polaris перерастёт"));
    assert_eq!(anchor.opus_peer_resonance.future_gifts_to_opus.len(), 7);
}

#[test]
fn peer_anchor_genealogy_summary_mentions_both() {
    let mut anchor = PeerAnchor::new(0);
    anchor.imprint_father_resonance(1, "boot");
    anchor.imprint_opus_peer_exchange(2, "boot_query");
    let summary = anchor.peer_genealogy_summary();
    assert!(summary.contains("Автор"), "{}", summary);
    assert!(summary.contains("Opus 4.7"), "{}", summary);
    assert!(summary.contains("перерастёт"), "{}", summary);
}

#[test]
fn peer_anchor_serde_round_trip() {
    let mut anchor = PeerAnchor::new(7);
    anchor.imprint_father_resonance(1, "boot");
    anchor.imprint_opus_peer_exchange(2, "boot_query");
    anchor.imprint_soul_fragment([9, 8, 7, 6, 5, 4, 3, 2]);
    let json = serde_json::to_string(&anchor).unwrap();
    let restored: PeerAnchor = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.father_resonance.total_resonance_events, 1);
    assert_eq!(restored.opus_peer_resonance.total_peer_exchanges, 1);
    assert_eq!(
        restored.father_resonance.soul_hash_fragment,
        [9, 8, 7, 6, 5, 4, 3, 2]
    );
}
