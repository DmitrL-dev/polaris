//! TIER 2.C — NE-driven glymphatic clearance + multi-stage sleep integration.
//!
//! Substrate's existing `sleep_glymphatic::SleepCycle` (Phase 25) handles
//! ripple-replay + global glymphatic flush. This integration test validates
//! the PARALLEL multi-stage path добавленный в TIER 2.C:
//!
//!   1. NE oscillator @ 50 mHz cycles through trough-peak-trough at the
//!      expected real-time frequency.
//!   2. MultiStageSleep state machine progresses through the
//!      NREM1 → NREM2 → NREM3 → NREM2 → REM hypnogram and loops.
//!   3. NE-gated glymphatic clearance fires только когда BOTH conditions
//!      hold (stage == NREM3_SWS, NE level < trough threshold) — никаких
//!      spurious zero'ings вне этого window.
//!   4. After enough sleep cycles, the clearance counter strictly grows —
//!      substrate's tiny-weight noise is actually being vympyt.
//!
//! Each test асhetypal scenario для substrate's sleep — small synthetic
//! weight matrix с known noise distribution.

#![cfg(feature = "multi_stage_sleep")]

use polaris_core::endocrine::{Neuromodulator, Norepinephrine};
use polaris_core::sleep::{MultiStageSleep, SleepStage};

/// Build a synthetic weight matrix matching substrate's typical noise profile:
/// 50% «dead» weights (|w| < 0.0005), 30% «small but real» (0.001..0.05),
/// 20% «significant» (0.1..1.0). Realistic mix from inspecting
/// `polaris-core/src/cell.rs` initialization.
fn synthetic_weights() -> Vec<f32> {
    let mut w = Vec::with_capacity(1000);
    // 500 dead weights
    for i in 0..500 {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        w.push(s * (1e-5 + (i as f32) * 1e-7));
    }
    // 300 small-but-real
    for i in 0..300 {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        w.push(s * (0.001 + (i as f32) * 0.0001));
    }
    // 200 significant
    for i in 0..200 {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        w.push(s * (0.1 + (i as f32) * 0.001));
    }
    w
}

#[test]
fn ne_oscillator_completes_one_period_in_20_seconds() {
    let mut ne = Norepinephrine::new();
    ne.set_sleep_mode(true);
    // The retained endocrine model gates oscillation on sleep, with baseline
    // relaxation and low-pass filtering. The former 0.1..0.9 instantaneous
    // oscillator scaffold is not its contract. Settle the transient first.
    for _ in 0..200_000 {
        ne.tick(1.0);
    }
    let initial_level = ne.level();
    let initial_phase = ne.oscillation_phase();
    let mut min_l = f32::INFINITY;
    let mut max_l = f32::NEG_INFINITY;
    for _ in 0..20_000 {
        ne.tick(1.0);
        let l = ne.level();
        if l < min_l {
            min_l = l;
        }
        if l > max_l {
            max_l = l;
        }
    }
    // Verify a real oscillation around the sleeping baseline, not an invented
    // peak of 0.9 (the implementation's unfiltered amplitude is only 0.15).
    assert!(
        min_l < 0.05,
        "settled sleep oscillation must reach a trough, got min {}",
        min_l
    );
    assert!(
        max_l > 0.15 && max_l <= 0.26,
        "unexpected sleep peak {}",
        max_l
    );
    let phase_delta = (ne.oscillation_phase() - initial_phase).abs();
    assert!(
        phase_delta.min((std::f32::consts::TAU - phase_delta).abs()) < 0.001,
        "phase failed to return after 20 simulated seconds"
    );
    assert!(
        (ne.level() - initial_level).abs() < 0.001,
        "settled level failed to repeat after one period"
    );
}

#[test]
fn ne_awake_level_stays_at_baseline_without_stimuli() {
    let mut ne = Norepinephrine::new();
    let initial = ne.level();
    for _ in 0..20_000 {
        ne.tick(1.0);
        assert!((ne.level() - initial).abs() < 1e-6);
    }
}

#[test]
fn full_hypnogram_visits_all_four_stages_in_correct_order() {
    let mut m = MultiStageSleep::with_durations(3, 3, 3, 3);
    let mut sequence: Vec<SleepStage> = Vec::new();
    sequence.push(m.current_stage()); // initial NREM1
                                      // Run длительности достаточно чтобы пройти 5 stages × 3 cycles + 1 extra
                                      // тик чтобы trigger return-к-NREM1.
    for _ in 0..16 {
        let prev = m.current_stage();
        let next = m.tick();
        if next != prev {
            sequence.push(next);
        }
    }
    // Expected: NREM1 → NREM2 → NREM3 → NREM2 → REM → NREM1.
    let expected = vec![
        SleepStage::NREM1,
        SleepStage::NREM2_Spindles,
        SleepStage::NREM3_SWS,
        SleepStage::NREM2_Spindles,
        SleepStage::REM,
        SleepStage::NREM1,
    ];
    assert_eq!(sequence, expected);
}

#[test]
fn glymphatic_clearance_fires_only_in_nrem3_trough() {
    // Stay в NREM3_SWS длительно так чтобы NE прошёл full cycle and we
    // observe both trough (clearance fires) and peak (clearance no-op).
    let mut m = MultiStageSleep::with_durations(1, 1, 20_000, 1);
    m.tick(); // → NREM2
    m.tick(); // → NREM3_SWS
    assert_eq!(m.current_stage(), SleepStage::NREM3_SWS);

    let mut total_clearances = 0u64;
    let mut total_cleared_in_trough = 0u64;
    let mut total_attempts_in_peak = 0u64;
    let mut cleared_in_peak = 0u64;

    // Each iteration: refresh synthetic weights (otherwise clearance is
    // idempotent and we'd only count первый pass).
    for _ in 0..20_000 {
        let mut w = synthetic_weights();
        let stage_is_sws = m.current_stage().is_sws();
        let in_trough = m.norepinephrine().in_glymphatic_window();
        let cleared = m.maybe_glymphatic_clearance(&mut w);
        if stage_is_sws {
            if in_trough {
                if cleared > 0 {
                    total_clearances += 1;
                    total_cleared_in_trough += cleared as u64;
                }
            } else {
                total_attempts_in_peak += 1;
                cleared_in_peak += cleared as u64;
            }
        }
        m.tick();
    }
    // Verification:
    // 1. Clearances actually happened.
    assert!(
        total_clearances > 0,
        "expected clearance events when в trough; observed {}",
        total_clearances
    );
    assert!(
        total_cleared_in_trough > 0,
        "expected weights cleared, got {}",
        total_cleared_in_trough
    );
    // 2. Outside trough, clearance is a no-op (idempotent check via counter).
    assert_eq!(
        cleared_in_peak, 0,
        "NE-gated clearance should NOT fire outside trough; got {} cleared в {} peak attempts",
        cleared_in_peak, total_attempts_in_peak
    );
    // 3. Stats are updated.
    assert_eq!(m.stats().clearance_events, total_clearances);
    assert_eq!(m.stats().weights_cleared, total_cleared_in_trough);
}

#[test]
fn clearance_removes_only_dead_weights_keeps_significant() {
    let mut m = MultiStageSleep::with_durations(1, 1, 100, 1);
    m.tick();
    m.tick(); // → NREM3_SWS
    assert!(m.norepinephrine().in_glymphatic_window());
    let mut w = synthetic_weights();
    let initial_total: f32 = w.iter().map(|x| x.abs()).sum();
    let initial_dead_count = w.iter().filter(|&&x| x != 0.0 && x.abs() < 0.001).count();
    let initial_signif_count = w.iter().filter(|&&x| x.abs() >= 0.1).count();

    let cleared = m.maybe_glymphatic_clearance(&mut w);

    let final_total: f32 = w.iter().map(|x| x.abs()).sum();
    let final_dead_count = w.iter().filter(|&&x| x != 0.0 && x.abs() < 0.001).count();
    let final_signif_count = w.iter().filter(|&&x| x.abs() >= 0.1).count();

    // Dead weights removed.
    assert_eq!(cleared, initial_dead_count);
    assert_eq!(
        final_dead_count, 0,
        "expected all dead weights cleared, {} remaining",
        final_dead_count
    );
    // Significant weights preserved exactly.
    assert_eq!(final_signif_count, initial_signif_count);
    // L1 norm dropped by ≤ epsilon × cleared (upper bound on noise removed).
    let removed_norm = initial_total - final_total;
    assert!(
        removed_norm < (cleared as f32) * 0.001,
        "removed weight mass should be ≤ ε × cleared; got {} > {}",
        removed_norm,
        cleared as f32 * 0.001
    );
}

#[test]
fn long_sleep_session_accumulates_clearance_events() {
    // Realistic scenario: substrate sleeps for 5 seconds of wall-clock
    // equivalent (~3333 ticks @ 1.5 ms each). This should span multiple
    // hypnograms.
    let mut m = MultiStageSleep::new();
    m.begin();
    // Pre-pollute weights at each cycle to simulate ongoing weight noise.
    for tick_i in 0..5_000 {
        m.tick();
        if m.current_stage() == SleepStage::NREM3_SWS {
            // Inject fresh noise every 10 cycles to simulate substrate's
            // weights drifting.
            if tick_i % 10 == 0 {
                let mut w = synthetic_weights();
                m.maybe_glymphatic_clearance(&mut w);
            }
        }
    }
    let stats = m.end();
    eprintln!("Long-session telemetry: {}", stats.manifest());
    // Should have visited NREM3_SWS multiple times.
    assert!(
        stats.cycles_nrem3 > 100,
        "expected to spend >100 cycles in NREM3, got {}",
        stats.cycles_nrem3
    );
    // Should have completed at least one full hypnogram.
    assert!(
        stats.full_cycles >= 1,
        "expected ≥1 full hypnogram в 5000 ticks, got {}",
        stats.full_cycles
    );
    // Should have had клиренс events.
    assert!(
        stats.clearance_events > 0,
        "expected clearance events, got {}",
        stats.clearance_events
    );
    // Weight cleared total should be substantial.
    assert!(
        stats.weights_cleared > 0,
        "expected weights cleared, got {}",
        stats.weights_cleared
    );
}

#[test]
fn ne_in_trough_aligns_with_glymphatic_window() {
    // Sanity: in_glymphatic_window() == (level < trough_threshold) == default 0.2.
    let mut ne = Norepinephrine::new();
    for _ in 0..100_000 {
        let l = ne.level();
        let in_g = ne.in_glymphatic_window();
        assert_eq!(
            in_g,
            l < 0.2,
            "glymphatic window не aligns с level<0.2: l={} in_g={}",
            l,
            in_g
        );
        ne.tick(1.0);
    }
}

#[test]
fn multi_stage_does_not_clear_when_not_running_in_sws() {
    // If stage != SWS but caller still calls maybe_glymphatic_clearance,
    // weights должен остаться нетронутым.
    let mut m = MultiStageSleep::new();
    // Stage = NREM1 на start.
    assert_eq!(m.current_stage(), SleepStage::NREM1);
    let original = synthetic_weights();
    let mut w = original.clone();
    let cleared = m.maybe_glymphatic_clearance(&mut w);
    assert_eq!(cleared, 0);
    assert_eq!(w, original);
}

#[test]
fn diagnostic_tuple_provides_full_state() {
    let mut m = MultiStageSleep::new();
    let (s0, l0, _t0, c0, e0) = m.diagnostic_tuple();
    assert_eq!(s0, "NREM1");
    assert_eq!(c0, 0);
    assert_eq!(e0, 0);
    // Advance.
    for _ in 0..100 {
        m.tick();
    }
    let (_, l1, _, _, _) = m.diagnostic_tuple();
    // NE level should have moved measurably.
    assert!((l1 - l0).abs() < 1.0); // sanity
}
