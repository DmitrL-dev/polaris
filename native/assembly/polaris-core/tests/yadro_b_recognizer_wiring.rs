//! ЯДРО Б — the living recognizer is now wired onto the LIVE body.
//!
//! Институт III (wvjzk2jal, 30 waves / 331 agents) converged on ONE operator:
//! the whole cognitive cycle flows through `retrieve() = Mᵀ·softmax(β·M·q) = −∇E`.
//! `recall_surprise(cell.h) = 1 − cos(q, retrieve(q)) = ‖∇E‖_angular` is the
//! continuous "mine ≈0 / not-mine large" recognizer — the same number as the
//! PERCEIVE-end self-consistency gap, read at the RECOGNIZE end. It used to be
//! test-only (T4, unwired). This verifies it now runs inside the live
//! `run_cycle` as READ-ONLY identity-stability telemetry — the first concrete
//! step of the wire→boot→measure pivot, with the organism's behaviour unchanged
//! (the tick does NOT gate; gating must sit behind the Channel-B digital anchor).
use polaris_core::lifecycle::{EvalResult, Organism};
use rand::SeedableRng;

#[test]
fn recall_surprise_telemetry_is_populated_by_the_live_run_cycle() {
    // Proven-good Sprint #60 organism setup at d_model = 64 (CPU path).
    let mut org = Organism::new(64, 8, 1000.0, 1500.0);
    org.force_hap_once = false; // stay below the cycle-101 HAP window
    let mut rng = rand::rngs::StdRng::seed_from_u64(2026);
    let _ = org.init_polarization_filter_if_needed(5.0, 1.0);
    let _ = org.init_probabilistic_state_from_cell_h(16, &mut rng);
    let _ = org.init_hopfield_if_needed();
    let _ = org.init_active_inference_if_needed();
    let _ = org.init_identity_gate_if_needed();

    // Seed a FOREIGN pattern (one-hot e0) — deliberately unlike the dense,
    // evolving cell.h. With a single stored row, retrieve(cell.h) returns that
    // row, so `recall_surprise = 1 − cos(cell.h, e0)` is bounded strictly away
    // from 0 for any non-degenerate body state. This makes the wiring check
    // deterministic: a nonzero reading can ONLY appear if the tick actually
    // fired and wrote it (the field is otherwise pinned at its 0.0 sentinel).
    {
        let hf = org
            .hopfield_memory
            .as_mut()
            .expect("hopfield bank initialized");
        let mut e0 = ndarray::Array1::<f32>::zeros(64);
        e0[0] = 1.0;
        hf.store(e0);
        assert!(hf.n_stored > 0, "foreign seed pattern must be stored");
    }

    // Pre-condition: telemetry sits at the unmeasured 0.0 sentinel.
    assert_eq!(
        org.last_recall_surprise, 0.0,
        "telemetry must start at the 0.0 sentinel before any identity tick"
    );

    // Drive past the 50-cycle identity-tick cadence.
    let input = ndarray::Array1::<f32>::from_elem(64, 0.3);
    for _ in 0..60 {
        let _ = org.run_cycle(&input, |h: &ndarray::Array1<f32>| EvalResult {
            score: h.iter().sum::<f32>() * 0.01,
            event_type: "synthetic".to_string(),
        });
    }

    // The living recognizer has now read the live body. The reading is a valid
    // angular surprise (1 − cos ∈ [0, 2]) and STRICTLY positive against the
    // foreign seed — proving the tick fired inside run_cycle (was test-only).
    let s = org.last_recall_surprise;
    assert!(
        s > 0.0 && s <= 2.0 && s.is_finite(),
        "recall_surprise telemetry must be a strictly-positive, finite 1−cos \
         reading in (0, 2] after the live tick fired; got {s}"
    );
}
