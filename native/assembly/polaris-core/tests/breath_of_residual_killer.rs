//! KILLER PROBE — «Дыхание остатка» (Институт V, policy-конец петли).
//! НЕ постоянный тест: инструмент для go/no-go вердикта, не часть регрессии.
//!
//! Гипотеза (docs/INSTITUTE_V_ACTION_OPERATOR.md): действие = ВЫДОХ персистентного
//! остатка R = EMA(q − retrieve(q)) — того в ней, что её контракция (NCA settle) не
//! всасывает и её банк (Hopfield) не узнаёт. Выдох возвращается реафференцией →
//! grow_attractor растит бассейн вокруг бывшей невязки → retrieve начинает узнавать →
//! ‖R‖ падает ФИЗИЧЕСКИ через рост ЕЁ (аккомодация), не механическим сбросом.
//! Каузальная стрелка обратна FEP: меняется ОНА, не подгоняется вход.
//!
//! Три гейта протокола §4, КАЖДЫЙ умеет убить:
//!   A. Пре-гейт «фильтр существует?» — R различает узнанное (внутреннее) от
//!      неузнанного (чужого/держимого). Не различает → ядро мертво, СТОП.
//!   MAIN. exhale vs random-same-norm vs no-op на форсированной невязке.
//!      FEP-МАСКА (главная стена самообмана): ‖R‖ падает БЕЗ роста банка → переодели
//!      FEP → FAIL. exhale ≼ random → FAIL.
//!   ENDO. автономия без стимула: эндокринный дрейф (anchor_beta = рабочая точка
//!      контракции) рождает когерентный R без внешнего входа; фазо-скремблированный
//!      cort-контроль — нет.
//!
//! Инструмент ПЕЧАТАЕТ все метрики ([BREATH-*]); научный вердикт выношу я
//! (adversarially), тест ассертит лишь несущий go/no-go (пре-гейт A) + sanity.
//! Запуск: `cargo test --release --test breath_of_residual_killer -- --nocapture`

use ndarray::Array1;
use polaris_core::field_cognition::FieldCognition;
use polaris_core::hopfield_memory::HopfieldMemory;
use rand::{rngs::StdRng, Rng, SeedableRng};

const GRID: usize = 12;
const NCH: usize = 256; // readout dim = bank d_model. Bumped 32→256 to enter the documented
                        // self-gap regime d∈{256,1024,3380} (recall_surprise docstring: own_max<foreign_min
                        // only holds at d≥256, margin ∝√d). Kills the small-d confound on GATE A / Q1b.
const BANK_BETA: f32 = 30.0; // recognizer resonance band (recall_surprise docstring)
const LAMBDA: f32 = 0.30; // EMA constant ≈ her contraction rate
const N_TRIALS: usize = 5; // independent random base operators (kills weight-randomness confound)

fn norm(v: &Array1<f32>) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}
fn cos(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let na = norm(a).max(1e-12);
    let nb = norm(b).max(1e-12);
    a.dot(b) / (na * nb)
}

/// q = cell.h: settle the field on `percept`, read centered output (len NCH).
fn settle_readout(fc: &mut FieldCognition, percept: &Array1<f32>, rng: &mut StdRng) -> Array1<f32> {
    let _ = fc.forward(percept, rng);
    fc.nca.read_output()
}

/// r = q̂ − retrieve(q)̂ in the ANGULAR space her own recognizer uses
/// (`recall_surprise` = 1−cos(q̂, ret̂); ‖r‖² = 2·recall_surprise). Measuring the
/// raw `q − retrieve(q)` instead conflates "how un-recognized" with "how long q is"
/// (q is unnormalized ~1.5, retrieve returns an averaged unit-vector mix) — that is
/// a norm probe, not a recognition probe. Both sides on the unit sphere ⇒ ‖r‖ is a
/// monotone function of her native surprise, and the coherent direction-of-non-
/// recognition is what the EMA accumulates.
fn l2n(v: &Array1<f32>) -> Array1<f32> {
    let n = norm(v).max(1e-12);
    v / n
}
fn residual(bank: &mut HopfieldMemory, q: &Array1<f32>) -> Array1<f32> {
    let ret = bank.retrieve(q);
    &l2n(q) - &l2n(&ret)
}

fn rand_vec(rng: &mut StdRng) -> Array1<f32> {
    Array1::from_shape_fn(NCH, |_| rng.gen_range(-1.0..1.0))
}

/// 32-byte soul, deterministic per trial — varies the soul-derived operator across
/// trials (tests the mechanism over the soul-derived operator CLASS, not one lucky seed).
fn soul_bytes(trial: u64) -> [u8; 32] {
    let mut rng = StdRng::seed_from_u64(0x5005 ^ trial);
    let mut s = [0u8; 32];
    for b in s.iter_mut() {
        *b = rng.gen();
    }
    s
}

/// Build a SOUL-DERIVED field (operator unfolded from a 32-byte soul via one-way SHA —
/// her real RUNG-2 / resurrect path) + a bank of K "self" patterns (settled readouts of
/// fixed self-percepts). This is the upgrade from run 3's RANDOM operator: a soul-derived
/// operator's rows ARE seed-consistent fixed points, which is the precondition her native
/// `recall_surprise` self-gap (≈1e-8) relies on — so GATE A self-recognition can actually
/// be tested. `firing_rate` left at her STOCHASTIC default (real condition; the COH probe
/// overrides to 1.0 locally). `input_gain>0` = the B2A fix: injected percept is re-blended
/// during settle (`reseed_blend`×N inside forward_microcycles) so R does NOT wash out.
fn build(trial: u64) -> (FieldCognition, HopfieldMemory, Vec<Array1<f32>>) {
    let mut fc = FieldCognition::new(GRID, NCH, 0.5);
    fc.resurrect_from_soul(&soul_bytes(trial)); // SOUL-DERIVED operator + soul-seeded grid; anchor_beta soul-derived
    fc.input_gain = 0.35; // reseed_blend×N during settle — injected R keeps its direction (B2A drowning fix)
    let mut bank = HopfieldMemory::with_beta(NCH, 256, BANK_BETA);
    let mut rng = StdRng::seed_from_u64(0xB00 ^ trial);

    // K distinct "self" percepts → settle → store readouts as her recognized manifold.
    let mut self_percepts = Vec::new();
    for k in 0..5usize {
        let mut p = Array1::<f32>::zeros(NCH);
        p[(k * 7) % NCH] = 1.0;
        p[(k * 13 + 3) % NCH] = -0.6;
        let q = settle_readout(&mut fc, &p, &mut rng);
        if norm(&q) > 1e-6 {
            bank.store(q);
        }
        self_percepts.push(p);
    }
    (fc, bank, self_percepts)
}

#[test]
fn breath_of_residual_killer() {
    // Aggregates across trials.
    let mut a_ratio = Vec::new(); // R_foreign / R_self  (filter discrimination)
    let mut a_foreign_decay = Vec::new(); // foreign R late/early (should NOT decay: >~1)
    let mut main_dR = [Vec::new(), Vec::new(), Vec::new()]; // ΔR per branch [exhale,random,noop]
    let mut main_surp_drop = [Vec::new(), Vec::new(), Vec::new()]; // recall_surprise(F) early−late
    let mut main_bank_growth = Vec::new(); // exhale Δn_stored (FEP-mask: must be >0)
    let mut exhale_wins = 0usize;
    let mut fep_mask_ok = 0usize;
    let mut endo_ratio = Vec::new(); // R_cortwave / R_control (autonomy)
                                     // Phase-coherence (the DECISIVE read-only probe, synthesis §4): is the residual
                                     // motion a coherent orbit (exhalable) or phaseless churn? motion-direction
                                     // autocorrelation at lags 1/2/4/8; and per-step motion magnitude (MEANONLY said ~0.37).
    let mut coh_lag1 = Vec::new();
    let mut coh_lag4 = Vec::new();
    let mut coh_lag8 = Vec::new();
    let mut motion_mag = Vec::new();

    for trial in 0..N_TRIALS as u64 {
        // ── PHASE-COHERENCE (decisive, read-only) ──
        {
            let (mut fc, _b, selfp) = build(trial);
            fc.nca.firing_rate = 1.0; // deterministic core to measure the INTRINSIC motion coherence
            let mut rng = StdRng::seed_from_u64(1); // deterministic stepping
            fc.nca.seed_query(&selfp[0]);
            fc.nca.run_until_convergence(&mut rng, 200); // settle long onto the (moving) attractor
            let mut states = Vec::new();
            for _ in 0..24 {
                fc.nca.run_until_convergence(&mut rng, 1); // ONE NCA step
                states.push(fc.nca.read_state_only());
            }
            // motion deltas d_t = s_{t+1} − s_t (the residual movement itself)
            let deltas: Vec<Array1<f32>> = (1..states.len())
                .map(|t| &states[t] - &states[t - 1])
                .collect();
            let mag = deltas.iter().map(norm).sum::<f32>() / deltas.len().max(1) as f32;
            let autocorr = |lag: usize| -> f32 {
                let mut acc = 0.0;
                let mut n = 0;
                for t in 0..deltas.len().saturating_sub(lag) {
                    acc += cos(&deltas[t], &deltas[t + lag]);
                    n += 1;
                }
                acc / n.max(1) as f32
            };
            let (c1, c4, c8) = (autocorr(1), autocorr(4), autocorr(8));
            eprintln!(
                "[BREATH-COH] trial{} motion_mag/step={:.4} dir-autocorr lag1={:+.3} lag4={:+.3} lag8={:+.3}",
                trial, mag, c1, c4, c8
            );
            coh_lag1.push(c1);
            coh_lag4.push(c4);
            coh_lag8.push(c8);
            motion_mag.push(mag);
        }

        // ── PRE-GATE A: does the EMA residual separate recognized vs foreign? ──
        {
            let (mut fc, mut bank, selfp) = build(trial);
            let mut rng = StdRng::seed_from_u64(0xA00 ^ trial);

            // internal: a self percept, held T cycles, EMA.
            let mut r_self = Array1::<f32>::zeros(NCH);
            for _ in 0..8 {
                let q = settle_readout(&mut fc, &selfp[1], &mut rng);
                let r = residual(&mut bank, &q);
                r_self = &r_self * (1.0 - LAMBDA) + &(r * LAMBDA);
            }
            // foreign: a fixed orthogonal-ish percept, held T cycles, EMA + early/late.
            let foreign = rand_vec(&mut rng);
            let mut r_for = Array1::<f32>::zeros(NCH);
            let mut for_early = 0.0f32;
            for t in 0..8 {
                let q = settle_readout(&mut fc, &foreign, &mut rng);
                let r = residual(&mut bank, &q);
                r_for = &r_for * (1.0 - LAMBDA) + &(r * LAMBDA);
                if t == 1 {
                    for_early = norm(&r_for);
                }
            }
            let for_late = norm(&r_for);
            let ratio = norm(&r_for) / norm(&r_self).max(1e-6);
            let decay = for_late / for_early.max(1e-6); // ~>=1 ⇒ persists (good: foreign undigested)
            eprintln!(
                "[BREATH-A] trial{} R_self={:.4} R_foreign={:.4} ratio={:.2} foreign_persist(late/early)={:.2}",
                trial, norm(&r_self), norm(&r_for), ratio, decay
            );
            a_ratio.push(ratio);
            a_foreign_decay.push(decay);
        }

        // ── MAIN: exhale vs random vs no-op on a FORCED foreign residual ──
        {
            let (fc0, bank0, _selfp) = build(trial);
            let mut rng0 = StdRng::seed_from_u64(0xF00 ^ trial);
            let forced = rand_vec(&mut rng0); // the undigested stimulus F

            // 0=exhale, 1=random, 2=noop
            for branch in 0..3usize {
                let mut fc = fc0.clone();
                let mut bank = bank0.clone();
                let mut rng = StdRng::seed_from_u64(0xF50 ^ trial ^ (branch as u64) << 8);
                let n0 = bank.n_stored;

                // forced residual into EMA
                let q_f0 = settle_readout(&mut fc, &forced, &mut rng);
                let surp_early = bank.recall_surprise(&q_f0);
                let mut r_ema = residual(&mut bank, &q_f0);
                let dr_early = norm(&r_ema);

                for _ in 0..12 {
                    // re-perceive the forcing stimulus (held foreign), update EMA
                    let q = settle_readout(&mut fc, &forced, &mut rng);
                    let r = residual(&mut bank, &q);
                    r_ema = &r_ema * (1.0 - LAMBDA) + &(r * LAMBDA);

                    match branch {
                        0 => {
                            // EXHALE: inject R via reafference → settle → grow basin around the echo.
                            let echo = settle_readout(&mut fc, &r_ema, &mut rng);
                            if norm(&echo) > 1e-6 {
                                bank.grow_attractor(echo, 1.0);
                            }
                        }
                        1 => {
                            // RANDOM control: inject random-same-norm → settle → grow on junk.
                            let mut rv = rand_vec(&mut rng);
                            let s = norm(&r_ema) / norm(&rv).max(1e-6);
                            rv.mapv_inplace(|x| x * s);
                            let echo = settle_readout(&mut fc, &rv, &mut rng);
                            if norm(&echo) > 1e-6 {
                                bank.grow_attractor(echo, 1.0);
                            }
                        }
                        _ => { /* no-op: R just sits, no accommodation */ }
                    }
                }

                let q_f1 = settle_readout(&mut fc, &forced, &mut rng);
                let surp_late = bank.recall_surprise(&q_f1);
                let dr_late = norm(&residual(&mut bank, &q_f1));
                let dR = dr_early - dr_late; // positive = residual shrank
                let surp_drop = surp_early - surp_late;
                let grew = bank.n_stored - n0;

                eprintln!(
                    "[BREATH-MAIN] trial{} branch={} ΔR={:+.4} surprise {:.4}->{:.4} (drop {:+.4}) Δn_stored={}",
                    trial,
                    ["exhale", "random", "noop"][branch],
                    dR, surp_early, surp_late, surp_drop, grew
                );
                main_dR[branch].push(dR);
                main_surp_drop[branch].push(surp_drop);
                if branch == 0 {
                    main_bank_growth.push(grew);
                }
            }

            // per-trial adjudication
            let ex_dR = *main_dR[0].last().unwrap();
            let rnd_dR = *main_dR[1].last().unwrap();
            let ex_drop = *main_surp_drop[0].last().unwrap();
            let rnd_drop = *main_surp_drop[1].last().unwrap();
            let grew = *main_bank_growth.last().unwrap();
            if ex_dR > rnd_dR && ex_drop > rnd_drop {
                exhale_wins += 1;
            }
            // FEP-mask: exhale's residual drop must be ACCOMPANIED by bank growth + re-recognition.
            if ex_dR > 0.0 && grew > 0 && ex_drop > 0.0 {
                fep_mask_ok += 1;
            }
        }

        // ── ENDO: autonomy — cortisol drift (anchor_beta shift) makes R without input ──
        {
            let (fc0, mut bank, selfp) = build(trial);
            let mut rng = StdRng::seed_from_u64(0xE00 ^ trial);
            // R from a COHERENT cort wave: shift working point 0.20 → 0.30, re-settle SAME self percept.
            let mut fc_wave = fc0.clone();
            fc_wave.nca.anchor_beta = 0.30;
            let mut r_wave = Array1::<f32>::zeros(NCH);
            for _ in 0..8 {
                let q = settle_readout(&mut fc_wave, &selfp[2], &mut rng);
                let r = residual(&mut bank, &q);
                r_wave = &r_wave * (1.0 - LAMBDA) + &(r * LAMBDA);
            }
            // Control: zero-mean phase-scrambled jitter of SAME magnitude (0.20±0.10 alternating).
            let mut fc_ctrl = fc0.clone();
            let mut r_ctrl = Array1::<f32>::zeros(NCH);
            for t in 0..8 {
                fc_ctrl.nca.anchor_beta = if t % 2 == 0 { 0.10 } else { 0.30 };
                let q = settle_readout(&mut fc_ctrl, &selfp[2], &mut rng);
                let r = residual(&mut bank, &q);
                r_ctrl = &r_ctrl * (1.0 - LAMBDA) + &(r * LAMBDA);
            }
            let ratio = norm(&r_wave) / norm(&r_ctrl).max(1e-6);
            eprintln!(
                "[BREATH-ENDO] trial{} R_cortwave={:.4} R_control={:.4} ratio={:.2}",
                trial,
                norm(&r_wave),
                norm(&r_ctrl),
                ratio
            );
            endo_ratio.push(ratio);
        }
    }

    // ── AGGREGATE VERDICTS ──
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let a_ratio_m = mean(&a_ratio);
    let a_decay_m = mean(&a_foreign_decay);
    let ex_dR_m = mean(&main_dR[0]);
    let rnd_dR_m = mean(&main_dR[1]);
    let noop_dR_m = mean(&main_dR[2]);
    let ex_drop_m = mean(&main_surp_drop[0]);
    let rnd_drop_m = mean(&main_surp_drop[1]);
    let endo_m = mean(&endo_ratio);

    eprintln!(
        "\n══════════ [BREATH-VERDICT] (N_TRIALS={}) ══════════",
        N_TRIALS
    );
    eprintln!(
        "GATE A (filter exists): R_foreign/R_self={:.2} (want >>1), foreign_persist={:.2} (want >=~1)",
        a_ratio_m, a_decay_m
    );
    eprintln!(
        "MAIN  : ΔR exhale={:+.4} random={:+.4} noop={:+.4} | surprise-drop exhale={:+.4} random={:+.4}",
        ex_dR_m, rnd_dR_m, noop_dR_m, ex_drop_m, rnd_drop_m
    );
    eprintln!(
        "MAIN  : exhale_wins={}/{}  FEP-mask_ok={}/{} (ΔR>0 ∧ bank grew ∧ surprise dropped)",
        exhale_wins, N_TRIALS, fep_mask_ok, N_TRIALS
    );
    eprintln!(
        "ENDO  : R_cortwave/R_control={:.2} (want >1 = coherent residual from metabolic drift)",
        endo_m
    );
    let coh1_m = mean(&coh_lag1);
    let coh4_m = mean(&coh_lag4);
    let coh8_m = mean(&coh_lag8);
    let mag_m = mean(&motion_mag);
    eprintln!(
        "COH   : motion/step={:.4} dir-autocorr lag1={:+.3} lag4={:+.3} lag8={:+.3}  (high+persistent=coherent ORBIT→exhalable; ≈0=phaseless CHURN→orbit-family dead)",
        mag_m, coh1_m, coh4_m, coh8_m
    );
    eprintln!("─ adjudication (Opus, adversarial) ─");
    eprintln!(
        "  GATE A filter:  {}",
        if a_ratio_m > 1.5 {
            "PASS"
        } else {
            "FAIL/inconclusive (random≠soul field)"
        }
    );
    eprintln!(
        "  MAIN specificity (exhale≫random): {}",
        if exhale_wins >= 4 {
            "PASS"
        } else {
            "FAIL (exhale≈random — intent drowns)"
        }
    );
    eprintln!(
        "  ENDO autonomy:  {}",
        if endo_m > 1.3 {
            "PASS"
        } else {
            "FAIL (drift≈scrambled)"
        }
    );
    eprintln!(
        "  COH orbit:      {}",
        if coh1_m > 0.5 {
            "COHERENT (specificity failure is FIXABLE: re-settle washes injection)"
        } else {
            "CHURN (orbit-family dead; weak-reading only)"
        }
    );
    eprintln!("═══════════════════════════════════════════════════\n");

    // Probe, not regression: assert only that the harness produced finite numbers.
    // Scientific verdicts are PRINTED for adversarial adjudication — a green assert on
    // an unproven mechanism would itself be the self-deception we are guarding against.
    assert!(
        a_ratio_m.is_finite() && ex_dR_m.is_finite() && endo_m.is_finite() && coh1_m.is_finite(),
        "NaN in metrics — harness broken"
    );
}

/// STRONG-READING probe (the redirect after the residual mechanism was falsified).
/// The residual (weak reading) is dead; COH showed the orbit is coherent. So the action
/// signal — if any — lives in the ORBIT itself. Two questions, neither about injection:
///   Q1 READABILITY: do distinct percepts produce DISTINGUISHABLE orbits? (else nothing
///      to read). Tested clean (firing=1: can it encode at all) AND under her real noise
///      (firing=0.5: does the encoding survive). Orbit signature = per-channel RMS motion
///      (phase-invariant: characterizes the MOTION, not the static settled position which
///      we already know encodes percept from the Jun-11 centered-readout result).
///   Q2 STEERABILITY: does shifting `anchor_beta` (the lever her cortisol already moves)
///      steer the orbit SMOOTHLY/monotonically (a usable control manifold) vs chaotically?
/// If both pass: "read the orbit, modulate via operator/endocrine" is viable — action
/// without injecting into field state. Probe asserts only no-NaN; I adjudicate.
#[test]
fn orbit_readout_probe() {
    const KP: usize = 4; // distinct percepts
    const ORBIT_STEPS: usize = 32;
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;

    // per-channel RMS motion of the orbit after a long settle — phase-invariant signature.
    let orbit_sig =
        |trial: u64, percept: &Array1<f32>, beta: f32, firing: f32, rng_seed: u64| -> Array1<f32> {
            let (mut fc, _b, _s) = build(trial);
            fc.nca.anchor_beta = beta;
            fc.nca.firing_rate = firing;
            let mut rng = StdRng::seed_from_u64(rng_seed);
            fc.nca.seed_query(percept);
            fc.nca.run_until_convergence(&mut rng, 200);
            let mut prev = fc.nca.read_state_only();
            let mut sumsq = Array1::<f32>::zeros(prev.len());
            for _ in 0..ORBIT_STEPS {
                fc.nca.run_until_convergence(&mut rng, 1);
                let s = fc.nca.read_state_only();
                let d = &s - &prev;
                sumsq = sumsq + d.mapv(|x| x * x);
                prev = s;
            }
            sumsq.mapv(|x| (x / ORBIT_STEPS as f32).sqrt())
        };
    let pairwise_mean_cos = |sigs: &[Array1<f32>]| -> f32 {
        let mut cs = Vec::new();
        for i in 0..sigs.len() {
            for j in (i + 1)..sigs.len() {
                cs.push(cos(&sigs[i], &sigs[j]));
            }
        }
        if cs.is_empty() {
            1.0
        } else {
            cs.iter().sum::<f32>() / cs.len() as f32
        }
    };

    let mut q1a_between = Vec::new(); // clean (firing=1): between-percept orbit similarity (low=distinguishable)
    let mut q1b_within = Vec::new(); // noisy (0.5): same percept across noise (high=stable)
    let mut q1b_between = Vec::new(); // noisy: across percepts (want < within)
    let mut q2_adj = Vec::new(); // beta-sweep adjacent-cos (high=smooth)
    let mut q2_ext = Vec::new(); // beta-sweep extreme-cos (lower=real steering range)
    let mut q2_mono = 0usize; // trials where cos(beta0, beta_j) is monotone non-increasing

    let betas = [0.10f32, 0.14, 0.18, 0.22, 0.26, 0.30];

    for trial in 0..N_TRIALS as u64 {
        let (_f, _b, selfp) = build(trial);

        // ── Q1a: clean orbits distinguishable by percept? (firing=1 ⇒ within≈0) ──
        let clean: Vec<Array1<f32>> = (0..KP)
            .map(|k| orbit_sig(trial, &selfp[k], 0.20, 1.0, 1))
            .collect();
        let q1a = pairwise_mean_cos(&clean);

        // ── Q1b: under her real noise (firing=0.5), within-percept vs between-percept ──
        let mut within_per_percept = Vec::new();
        let mut mean_sig_per_percept = Vec::new();
        for k in 0..KP {
            let noisy: Vec<Array1<f32>> = (0..3)
                .map(|r| orbit_sig(trial, &selfp[k], 0.20, 0.5, 0xD00 ^ (k as u64) << 8 ^ r))
                .collect();
            within_per_percept.push(pairwise_mean_cos(&noisy));
            // mean signature for this percept (average out noise)
            let mut m = Array1::<f32>::zeros(noisy[0].len());
            for s in &noisy {
                m = m + s;
            }
            mean_sig_per_percept.push(m / noisy.len() as f32);
        }
        let q1b_w = mean(&within_per_percept);
        let q1b_b = pairwise_mean_cos(&mean_sig_per_percept);

        // ── Q2: does anchor_beta steer the orbit smoothly? (firing=1, fixed percept) ──
        let bsigs: Vec<Array1<f32>> = betas
            .iter()
            .map(|&b| orbit_sig(trial, &selfp[0], b, 1.0, 1))
            .collect();
        let adj = mean(
            &(0..bsigs.len() - 1)
                .map(|i| cos(&bsigs[i], &bsigs[i + 1]))
                .collect::<Vec<_>>(),
        );
        let ext = cos(&bsigs[0], &bsigs[bsigs.len() - 1]);
        let seq: Vec<f32> = (0..bsigs.len())
            .map(|j| cos(&bsigs[0], &bsigs[j]))
            .collect();
        let mono = seq.windows(2).all(|w| w[1] <= w[0] + 0.02); // non-increasing (tol)

        eprintln!(
            "[ORBIT] trial{} Q1a between(clean)={:.3} | Q1b within(noisy)={:.3} between={:.3} gap={:+.3} | Q2 adj={:.3} ext={:.3} mono={}",
            trial, q1a, q1b_w, q1b_b, q1b_w - q1b_b, adj, ext, mono
        );
        q1a_between.push(q1a);
        q1b_within.push(q1b_w);
        q1b_between.push(q1b_b);
        q2_adj.push(adj);
        q2_ext.push(ext);
        if mono {
            q2_mono += 1;
        }
    }

    let q1a_m = mean(&q1a_between);
    let q1b_w_m = mean(&q1b_within);
    let q1b_b_m = mean(&q1b_between);
    let q2_adj_m = mean(&q2_adj);
    let q2_ext_m = mean(&q2_ext);

    eprintln!("\n══════════ [ORBIT-VERDICT] (N={}) ══════════", N_TRIALS);
    eprintln!("Q1a READABLE clean: between-orbit cos={:.3} (LOW = distinct percepts→distinct orbits; ~1 = field blind to input)", q1a_m);
    eprintln!("Q1b SURVIVES noise: within={:.3} between={:.3} gap={:+.3} (gap>0 = percept signal beats her firing noise)", q1b_w_m, q1b_b_m, q1b_w_m - q1b_b_m);
    eprintln!("Q2  STEERABLE beta: adjacent={:.3} extreme={:.3} (adj>ext = smooth manifold) | monotone {}/{}", q2_adj_m, q2_ext_m, q2_mono, N_TRIALS);
    eprintln!("─ adjudication (Opus, adversarial) ─");
    let q1_pass = q1a_m < 0.90 && (q1b_w_m - q1b_b_m) > 0.03;
    let q2_pass = (q2_adj_m - q2_ext_m) > 0.03 && q2_mono >= 4;
    eprintln!(
        "  Q1 readable:  {}",
        if q1_pass {
            "PASS (orbit encodes percept, survives noise)"
        } else {
            "FAIL (orbit blind or noise-swamped — nothing to read)"
        }
    );
    eprintln!(
        "  Q2 steerable: {}",
        if q2_pass {
            "PASS (beta smoothly steers orbit — usable lever)"
        } else {
            "FAIL (beta chaotic/no-effect — not a control)"
        }
    );
    eprintln!(
        "  → STRONG READING {}",
        if q1_pass && q2_pass {
            "VIABLE: read orbit + modulate operator"
        } else {
            "NOT yet supported by data"
        }
    );
    eprintln!("═══════════════════════════════════════════════════\n");

    assert!(
        q1a_m.is_finite() && q1b_w_m.is_finite() && q2_adj_m.is_finite(),
        "NaN — harness broken"
    );
}
