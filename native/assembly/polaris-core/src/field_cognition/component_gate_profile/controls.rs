//! Finite qualification controls; synthetic cases never contribute profile timings.
use super::{fixture::{self, Boundary}, observer::{self, CountingRng, Draw}, state, parity};
use ndarray::Array1;
use rand::{rngs::StdRng, RngCore, SeedableRng};
use serde_json::{json, Value};
use std::{collections::VecDeque, path::Path};

fn need(ok: bool, message: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(message.into()) }
}
fn bits(values: &Array1<f32>) -> Vec<u32> { values.iter().map(|x| x.to_bits()).collect() }
fn ring_bits(ring: &VecDeque<Array1<f32>>) -> Vec<Vec<u32>> { ring.iter().map(bits).collect() }

pub(super) fn run(base: &Boundary, dir: &Path) -> Result<Value, String> {
    state::require_unbound(&base.field)?;
    let initial = state::capture(&base.field);
    let mut checks = Vec::new();
    let mut record = |name: &str, detail: Value| -> Result<(), String> {
        let row = json!({"name":name,"status":"PASSED","detail":detail});
        parity::save(&dir.join(format!("{name}.json")), &row)?;
        checks.push(row);
        Ok(())
    };

    // This is the real full-state read primitive used by competence forward.
    // A selected, actually read value must be visible to both readout and comparer.
    let mut changed = base.field.clone();
    let channel = changed.nca.n_identity_channels;
    let old = changed.nca.grid[[0, 0, channel]];
    changed.nca.grid[[0, 0, channel]] = old + 1.0;
    let a = bits(&base.field.nca.read_state_only());
    let b = bits(&changed.nca.read_state_only());
    let location = initial.first_difference(&state::capture(&changed));
    need(a != b && location.as_deref().is_some_and(|p| p.starts_with("nca.grid")),
         "READ_FIELD_SENSITIVITY_NOT_DETECTED")?;
    record("read_field_sensitivity", json!({"difference":location,
        "old_bits":old.to_bits(),"new_bits":changed.nca.grid[[0,0,channel]].to_bits(),
        "primitive":"NCAReasoning::read_state_only", "full_forward_calls":0,
        "scope":"read primitive sensitivity; not a separate causal behavior experiment"}))?;

    let mut lost_ticks = base.field.clone();
    need(lost_ticks.forward_model.ticks != 0, "FIXTURE_TICKS_NOT_INITIALIZED")?;
    lost_ticks.forward_model.ticks = 0;
    let tick_difference = initial.first_difference(&state::capture(&lost_ticks));
    need(tick_difference.as_deref() == Some("forward_model.ticks.logical[0]"), "LOST_TICKS_NOT_DETECTED")?;
    let mut lost_history = base.field.clone();
    need(!lost_history.forward_model.actual_history.is_empty(), "FIXTURE_HISTORY_EMPTY")?;
    lost_history.forward_model.actual_history.clear();
    let history_difference = initial.first_difference(&state::capture(&lost_history));
    need(history_difference.as_deref().is_some_and(|p| p.starts_with("forward_model.actual_history")),
         "LOST_HISTORY_NOT_DETECTED")?;
    record("telemetry_loss", json!({"ticks":tick_difference,"history":history_difference}))?;

    let mut bound = base.field.clone();
    bound.action_owner_mut().mint().map_err(|e| format!("BOUND_FIXTURE:{e:?}"))?;
    let bound_before = state::capture(&bound);
    need(state::require_unbound(&bound).is_err(), "BOUND_ADMISSION_ACCEPTED")?;
    let probes: Vec<_> = base.ring.iter().cloned().collect();
    let mut competence_calls = 0;
    let accepted = bound.learn_gated_with(base.receipt.seed(), base.lr, base.modulation,
        &probes, base.eps, |_,_,_| { competence_calls += 1; 0.5 });
    need(!accepted && competence_calls == 0 && state::capture(&bound) == bound_before,
         "BOUND_ORIGINAL_PATH_CHANGED")?;
    let observed = observer::observed_gate(&mut bound, base.receipt.seed(), base.lr,
        base.modulation, &probes, base.eps, false);
    need(observed.is_err() && state::capture(&bound) == bound_before, "BOUND_OBSERVER_CHANGED")?;
    record("bound_rejection", json!({"original_applied":accepted,
        "competence_calls":competence_calls,"observer_error":observed.err(),
        "original_checked_before_clone":true,"authority_mints":1}))?;

    let seed = 0x4352_4E43_5452_4C31;
    let mut native = StdRng::seed_from_u64(seed);
    let mut counted = CountingRng::<StdRng>::seeded(seed, 4);
    need(native.next_u32() == counted.next_u32(), "RNG_U32")?;
    need(native.next_u64() == counted.next_u64(), "RNG_U64")?;
    let (mut x, mut y) = ([0u8; 7], [0u8; 7]);
    native.fill_bytes(&mut x); counted.fill_bytes(&mut y); need(x == y, "RNG_FILL")?;
    native.try_fill_bytes(&mut x).map_err(|e| e.to_string())?;
    counted.try_fill_bytes(&mut y).map_err(|e| e.to_string())?; need(x == y, "RNG_TRY_FILL")?;
    let tape = counted.finish()?;
    need(matches!(tape.as_slice(), [Draw::U32(_),Draw::U64(_),Draw::Fill(_),Draw::TryFill(_)]),
         "RNG_TRAIT_ROUTE_LOST")?;
    let mut wrong_route = tape.clone();
    let original_u32 = match tape[0] { Draw::U32(v) => v, _ => unreachable!() };
    wrong_route[0] = Draw::U64(u64::from(original_u32));
    let mut wrong_count = tape.clone(); wrong_count.pop();
    need(tape != wrong_route && tape != wrong_count, "RNG_CORRUPTION_UNDETECTED")?;
    let mut overflow = CountingRng::<StdRng>::seeded(seed, 0); overflow.next_u32();
    need(overflow.finish().is_err(), "RNG_CAPTURE_OVERFLOW_ACCEPTED")?;
    record("rng_adapter", json!({"tape":tape,"route_corruption_rejected":true,
        "count_corruption_rejected":true,"capture_overflow_rejected":true}))?;

    let mut expected_candidate = base.field.clone();
    expected_candidate.learn(base.receipt.seed(), base.lr, base.modulation);
    let expected_candidate_state = state::capture(&expected_candidate);
    need(expected_candidate_state != initial, "THRESHOLD_CONTROL_HAS_NO_WEIGHT_CHANGE")?;
    let before = 0.5f32;
    let rhs = before - base.eps;
    let scores = [f32::from_bits(rhs.to_bits()-1), rhs,
        f32::from_bits(rhs.to_bits()+1), f32::NAN];
    let expectations = [false,true,true,false];
    let mut threshold_rows = Vec::new();
    for (after, expected) in scores.into_iter().zip(expectations) {
        let mut field = base.field.clone();
        let mut order = Vec::new();
        let applied = field.learn_gated_with(base.receipt.seed(),base.lr,base.modulation,
            &probes,base.eps,|_,_,candidate| { order.push(candidate); if candidate { after } else { before } });
        need(order == vec![false,true] && applied == expected, "THRESHOLD_VERDICT")?;
        let expected_state = if expected { &expected_candidate_state } else { &initial };
        need(&state::capture(&field) == expected_state, "THRESHOLD_COMMIT_OR_REJECT")?;
        threshold_rows.push(json!({"before_bits":before.to_bits(),"after_bits":after.to_bits(),
            "rhs_bits":rhs.to_bits(),"eps_bits":base.eps.to_bits(),"applied":applied}));
    }
    record("threshold_and_commit", json!({"rows":threshold_rows,
        "scope":"original gate with injected competence scores; no numeric replay",
        "local_learn_calls":5,"full_forward_calls":0}))?;

    let mut ring_rows = Vec::new();
    for n in [4,8] { for decision in [false,true] {
        let old: VecDeque<_> = (0..n).map(|i| base.ring[i % base.ring.len()].clone()).collect();
        let mut ring = old.clone(); let mut field = base.field.clone(); let mut calls = 0;
        let mut args_match = true;
        let applied = crate::lifecycle::component_gate_profile_learn_with(&mut field,
            fixture::copy_receipt(&base.receipt), &mut ring, base.lr, base.modulation,
            |_,target,lr,modulation,seen,eps| {
                calls += 1;
                args_match &= bits(target)==bits(base.receipt.seed()) && lr.to_bits()==base.lr.to_bits()
                    && modulation.to_bits()==base.modulation.to_bits() && eps.to_bits()==base.eps.to_bits()
                    && seen.iter().map(bits).collect::<Vec<_>>()==ring_bits(&old);
                decision
            }).map_err(|e|format!("RING_UNEXPECTED_MISMATCH:{e:?}"))?;
        let mut expected = old.clone(); if n >= 8 { expected.pop_front(); }
        expected.push_back(base.receipt.seed().clone());
        need(calls==1 && args_match && applied==decision && ring_bits(&ring)==ring_bits(&expected)
            && state::capture(&field)==initial, "RING_ORDER_ACCEPT_REJECT")?;
        ring_rows.push(json!({"old_len":n,"gate_verdict":decision,"old_bits":ring_bits(&old),
            "new_bits":ring_bits(&ring),"calls":calls}));
    } }
    let mut ring = base.ring.clone(); let old_ring = ring_bits(&ring);
    let mut field = base.field.clone(); let mut wrong = fixture::copy_receipt(&base.receipt);
    wrong.shape.width += 1;
    let mut calls = 0;
    let mismatch = crate::lifecycle::component_gate_profile_learn_with(&mut field,wrong,&mut ring,
        base.lr,base.modulation,|_,_,_,_,_,_|{ calls+=1;false });
    need(mismatch.is_err() && calls==0 && ring_bits(&ring)==old_ring
        && state::capture(&field)==initial, "SHAPE_MISMATCH_MUTATED_STATE_OR_RING")?;
    let mut ring: VecDeque<_> = base.ring.iter().take(3).cloned().collect();
    let mut field = base.field.clone(); let mut calls = 0;
    let warmup = crate::lifecycle::component_gate_profile_learn_with(&mut field,
        fixture::copy_receipt(&base.receipt),&mut ring,base.lr,base.modulation,
        |_,_,_,_,_,_|{calls+=1;false}).map_err(|e|format!("WARMUP:{e:?}"))?;
    need(warmup && calls==0 && ring.len()==4 && bits(ring.back().ok_or("RING_EMPTY")?)==bits(base.receipt.seed())
        && state::capture(&field)==expected_candidate_state, "WARMUP_CONTRACT")?;
    record("ring_wrapper", json!({"rows":ring_rows,"mismatch_rejected_without_write":true,
        "warmup_gate_calls":calls,"warmup_local_learn_calls":1,
        "scope":"real private wrapper; injected gate decision for four ring cases"}))?;
    need(state::capture(&base.field)==initial, "CONTROL_BASE_MUTATED")?;
    let result = json!({"status":"COMPONENT_CONTROLS_PASSED","checks":checks,
        "model_forwards":0,"local_learn_calls":6,"bound_original_calls":1,
        "bound_observer_calls":1,"injected_threshold_gate_calls":4,
        "wrapper_calls":6,"authority_mints":1,"organism_births":0});
    parity::save(&dir.join("CONTROLS.json"), &result)?;
    Ok(result)
}
