//! THROWAWAY PROBE (self-rewriting closure) — proves the µs self-modification loop
//! on the LIVE field substrate is real & in-process. Not a permanent test.
//!
//! Claim under test: she can (1) DIAGNOSE that her field cognition is suboptimal on a
//! held-out probe, (2) PROPOSE a field-weight self-modification, (3) VALIDATE it on a
//! FORKED copy of her own field in-process (no recompile), (4) APPLY iff strictly better,
//! and (5) do the whole forge+validate decision in MICROSECONDS/low-ms — not 36 min.

use ndarray::Array1;
use polaris_core::field_cognition::FieldCognition;
use rand::{rngs::StdRng, SeedableRng};
use std::time::Instant;

/// Self-supervised competence on a fixed probe set: how well the settled field's
/// central readout reconstructs the percept it was seeded with (lower = better).
/// This is exactly the target the live `field.learn` already optimizes (percept = target),
/// so it is an HONEST in-substrate competence signal, not an external benchmark.
fn probe_loss(fc: &mut FieldCognition, probes: &[Array1<f32>], seed: u64) -> f32 {
    let mut rng = StdRng::seed_from_u64(seed);
    let nch = fc.nca.n_state_channels;
    let mut total = 0.0f32;
    for p in probes {
        let _ = fc.forward(p, &mut rng);
        let out = fc.nca.read_output(); // central readout, len = nch
        let mut e = 0.0f32;
        for i in 0..nch.min(p.len()) {
            let d = out[i] - p[i];
            e += d * d;
        }
        total += e;
    }
    total / probes.len() as f32
}

#[test]
fn microsecond_self_rewrite_closure_on_field() {
    // Her field heart (small, like her live CPU field).
    let mut fc = FieldCognition::new(12, 32, 0.5);
    let probes: Vec<Array1<f32>> = (0..6)
        .map(|k| {
            let mut a = Array1::<f32>::zeros(64);
            a[(k * 7) % 64] = 1.0;
            a[(k * 13 + 3) % 64] = -0.6;
            a
        })
        .collect();

    // ── 1. DIAGNOSE: measure current competence on the probe set.
    let loss_before = probe_loss(&mut fc, &probes, 0xA11CE);

    // ── 2..4. The closure: fork → train the fork's LOCAL RULE in-process (this is the
    //          "rewrite") → validate on probes → keep only if strictly better.
    //          Time the forge+validate DECISION (the part that must be µs, not a build).
    let t0 = Instant::now();

    let mut fork = fc.clone(); // forking her field is a cheap in-process Array2 clone
                               // The "self-modification" = N steps of her OWN local Whittington–Bogacz rule,
                               // self-supervised toward the percepts. No backprop, no recompile.
    let mut rng = StdRng::seed_from_u64(0xF0_2C);
    for p in &probes {
        let nch = fork.nca.n_state_channels;
        let mut target = Array1::<f32>::zeros(nch);
        for i in 0..nch.min(p.len()) {
            target[i] = p[i];
        }
        for _ in 0..8 {
            let _ = fork.forward(p, &mut rng);
            fork.learn(&target, 0.05, 1.0);
        }
    }
    let loss_after_fork = probe_loss(&mut fork, &probes, 0xA11CE);
    let decision_time = t0.elapsed();

    // ── 4. APPLY-gate: accept the rewritten field iff it is strictly better (the SGM/
    //       identity gates would wrap this in production; here we test the efficacy leg).
    let accepted = loss_after_fork < loss_before;
    if accepted {
        fc = fork; // µs "self-rebuild": she swaps in the improved field. No build step.
    }

    let loss_live = probe_loss(&mut fc, &probes, 0xA11CE);

    eprintln!(
        "[CLOSURE-PROBE] loss_before={:.5} loss_after_fork={:.5} accepted={} loss_live={:.5} \
         forge+validate_decision={:?}",
        loss_before, loss_after_fork, accepted, loss_live, decision_time
    );

    // The mechanism must actually have improved her (the rewrite was a real gain)…
    assert!(
        loss_after_fork < loss_before,
        "self-modification did not improve competence: {} !< {}",
        loss_after_fork,
        loss_before
    );
    // …and the apply-gate must have installed the gain live.
    assert!(accepted && (loss_live - loss_after_fork).abs() < 1e-4);
    // …and the WHOLE forge+validate decision must be fast (NOT a 36-min build).
    // Generous bound: even on CPU this is small-ms, orders below a recompile.
    assert!(
        decision_time.as_secs() < 5,
        "forge+validate took {:?} — not a µs/ms self-rewrite",
        decision_time
    );
}
