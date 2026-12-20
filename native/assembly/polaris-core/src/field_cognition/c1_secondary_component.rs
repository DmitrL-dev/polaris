//! Prepared, ignored component qualification. NOT_RUN; no Organism is created.
//! Execution requires a separately approved frozen build and external supervisor.
use super::*;
use crate::c1_replay_rng::native::{C1NativeError, C1PrimaryForward, FireRecord};
use crate::c1_replay_rng::secondary::SecondaryFault;
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

mod oracle;
mod primary;
mod steps;
mod trace;

type Check<T> = Result<T, String>;
const MAX_EVENTS: usize = 26_064;

fn must<T>(value: Check<T>) -> T {
    value.unwrap_or_else(|reason| std::panic::panic_any(reason))
}

fn panic_text(reason: Box<dyn Any + Send>) -> String {
    if let Some(fault) = reason.downcast_ref::<SecondaryFault>() {
        format!("INCONCLUSIVE: secondary panic {fault:?}")
    } else if let Some(message) = reason.downcast_ref::<String>() {
        message.clone()
    } else if let Some(message) = reason.downcast_ref::<&str>() {
        (*message).to_owned()
    } else {
        "INCONCLUSIVE: unclassified native panic".into()
    }
}

fn shape() -> FieldPerceptShape {
    FieldPerceptShape { height: 8, width: 8, state_channels: 16 }
}

fn equal(label: &str, expected: &[u8], actual: &[u8]) -> Check<()> {
    if expected == actual { return Ok(()); }
    let offset = expected.iter().zip(actual).position(|(a, b)| a != b)
        .unwrap_or(expected.len().min(actual.len()));
    Err(format!("MISMATCH: {label} at byte {offset}; lengths {}/{}", expected.len(), actual.len()))
}

fn profile() -> Check<PathBuf> {
    if cfg!(any(feature = "gpu", feature = "cuda-kernels")) {
        return Err("INCONCLUSIVE_SETUP: unsupported compiled profile".into());
    }
    let exact = [
        ("POLARIS_C1_COMPONENT_RUN", "c1-secondary-component-v1"),
        ("POLARIS_RESEARCH_CRN_COMPETENCE", "1"),
        ("POLARIS_RESEARCH_GATE_FROM_START", "1"),
        ("POLARIS_RESEARCH_FIELD_STEP_CAP", "0.01"),
        ("POLARIS_FORWARD_MODEL", "1"),
        ("POLARIS_FORWARD_MODEL_STEPS", "1"),
        ("POLARIS_FORWARD_MODEL_INTERVAL", "200"),
        ("POLARIS_FORWARD_SHUFFLE_DEPTH", "8"),
        ("RAYON_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"), ("NUMEXPR_NUM_THREADS", "1"),
    ];
    for (name, expected) in exact {
        if std::env::var(name).ok().as_deref() != Some(expected) {
            return Err(format!("INCONCLUSIVE_SETUP: expected environment {name}={expected}"));
        }
    }
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy();
        if name.starts_with("POLARIS_") && name != "POLARIS_C1_COMPONENT_OUT"
            && !exact.iter().any(|(allowed, _)| *allowed == name.as_ref()) {
            return Err(format!("INCONCLUSIVE_SETUP: additional selector {name}"));
        }
    }
    // Observe cached selectors, not only the environment strings above.
    if !research_crn_competence_enabled() || !research_gate_from_start_enabled()
        || research_field_step_cap().map(f32::to_bits) != Some(0.01_f32.to_bits())
        || !forward_model_enabled() || !forward_model_explicit_on()
        || forward_model_steps() != 1 || forward_model_interval() != 200
        || forward_shuffle_depth() != 8 || rayon::current_num_threads() != 1 {
        return Err("INCONCLUSIVE_SETUP: effective cached selectors or pool".into());
    }
    std::env::var_os("POLARIS_C1_COMPONENT_OUT").map(PathBuf::from)
        .ok_or_else(|| "INCONCLUSIVE_SETUP: missing output path".into())
}

fn probes() -> VecDeque<Array1<f32>> {
    let mut values = VecDeque::with_capacity(8);
    for i in 0..8 {
        let mut p = Array1::zeros(16);
        p[i] = 1.0; p[(3 * i + 1) % 16] = -0.5;
        values.push_back(p);
    }
    values
}

fn condition(base: &FieldCognition, gain: f32, ticks: usize) -> FieldCognition {
    let mut field = base.clone();
    field.input_gain = gain;
    field.forward_model.ticks = ticks;
    field
}

struct SavedStep {
    bytes: Vec<u8>,
    primary: Option<Vec<u8>>,
    secondary: Option<Vec<u8>>,
    context: Option<trace::Context>,
    events: usize,
}

fn context_bytes(c: &trace::Context) -> Check<Vec<u8>> {
    serde_json::to_vec_pretty(&serde_json::json!({
        "cycle": c.cycle, "gain_bits": c.gain_bits, "ticks": c.ticks,
        "shadow_seed": c.shadow_seed, "before_bits": c.before_bits,
        "after_bits": c.after_bits, "applied": c.applied,
        "budget": c.budget, "event_storage_bytes": c.event_storage_bytes,
        "origin": "actual pre-primary field controls and actual learning observations"
    })).map_err(|e| e.to_string())
}

fn run_arm(files: &mut oracle::Files, id: usize, arm: &str, start: &FieldCognition,
    initial_ring: &VecDeque<Array1<f32>>, expected: Option<&[SavedStep]>) -> Check<Vec<SavedStep>>
{
    let registered = arm.starts_with("Registered");
    let mut field = start.clone();
    let mut ring = initial_ring.clone();
    let initial = oracle::snapshot(start, initial_ring)?;
    equal("arm initial state", &initial, &oracle::snapshot(&field, &ring)?)?;
    files.write(&format!("condition{id}.{arm}.initial.bin"), &initial)?;
    let mut saved = Vec::with_capacity(2);
    for (position, cycle) in [94_u64, 95].into_iter().enumerate() {
        let prefix = format!("condition{id}.{arm}.c{cycle}");
        let input = initial_ring.get(if position == 0 { 0 } else { 2 })
            .ok_or("INCONCLUSIVE_SETUP: initial probe input")?;
        let current = if registered {
            let attempt = steps::registered(&mut field, &mut ring, input, cycle, MAX_EVENTS)?;
            files.write(&format!("{prefix}.primary.bin"), &attempt.primary)?;
            files.write(&format!("{prefix}.secondary.bin"), &attempt.secondary)?;
            files.write(&format!("{prefix}.terminal.bin"), &attempt.terminal_field)?;
            files.write(&format!("{prefix}.context.json"), &context_bytes(&attempt.context)?)?;
            let step = attempt.outcome?;
            files.write(&format!("{prefix}.step.bin"), &step.bytes)?;
            let primary = files.read(&format!("{prefix}.primary.bin"))?;
            let secondary = files.read(&format!("{prefix}.secondary.bin"))?;
            equal("primary file readback", &attempt.primary, &primary)?;
            equal("secondary file readback", &attempt.secondary, &secondary)?;
            let events = trace::verify(&secondary, &primary, &attempt.context)?;
            SavedStep { bytes: step.bytes, primary: Some(primary), secondary: Some(secondary),
                context: Some(attempt.context), events }
        } else {
            let attempted = catch_unwind(AssertUnwindSafe(|| steps::native(&mut field, &mut ring, input, cycle)));
            files.write(&format!("{prefix}.terminal.bin"), &oracle::snapshot(&field, &ring)?)?;
            let step = match attempted { Ok(value) => value?, Err(reason) => return Err(panic_text(reason)) };
            files.write(&format!("{prefix}.step.bin"), &step.bytes)?;
            SavedStep { bytes: step.bytes, primary: None, secondary: None, context: None, events: 0 }
        };
        equal("step file readback", &current.bytes, &files.read(&format!("{prefix}.step.bin"))?)?;
        if let Some(expected) = expected {
            let other = expected.get(position).ok_or("INCONCLUSIVE: missing comparison step")?;
            equal(&format!("{prefix} state/receipt/probes/learning/ring"), &other.bytes, &current.bytes)?;
            if let (Some(a), Some(b)) = (&other.secondary, &current.secondary) {
                equal(&format!("{prefix} ordered secondary trace"), a, b)?;
                equal(&format!("{prefix} primary words"), other.primary.as_ref().ok_or("INCONCLUSIVE: missing primary")?,
                    current.primary.as_ref().ok_or("INCONCLUSIVE: missing primary")?)?;
            }
        }
        // Any mismatch above returns before the next cycle or arm starts.
        saved.push(current);
    }
    Ok(saved)
}

fn primary_image(route: &C1PrimaryForward) -> Check<Vec<u8>> {
    let size = route.raw_readback_bytes().map_err(|e| format!("INCONCLUSIVE: primary size {e:?}"))?;
    if size > 100_000 { return Err("INCONCLUSIVE: unexpected missing-route image size".into()); }
    let mut bytes = vec![0; size];
    route.raw_readback(&mut bytes).map_err(|e| format!("INCONCLUSIVE: primary image {e:?}"))?;
    Ok(bytes)
}

fn missing_route(files: &mut oracle::Files, start: &FieldCognition, ring: &VecDeque<Array1<f32>>) -> Check<()> {
    let before_field = oracle::snapshot(start, ring)?;
    let mut route = C1PrimaryForward::new(94, shape(), primary::MAX_WORDS * std::mem::size_of::<FireRecord>())
        .map_err(|e| format!("INCONCLUSIVE: control primary creation {e:?}"))?;
    let before = primary_image(&route)?;
    let refused = route.admit_registered_cycle(94, shape());
    let after = primary_image(&route)?;
    files.write("control.missing_route.before.bin", &before)?;
    files.write("control.missing_route.after.bin", &after)?;
    if refused != Err(C1NativeError::MissingSecondary) || before.len() != 99 || after.len() != 99
        || before.get(48) != Some(&0) || after.get(48) != Some(&4)
        || before[..48] != after[..48] || before[49..] != after[49..] {
        return Err("MISMATCH: missing secondary did not refuse before forward".into());
    }
    equal("missing-route field/ring untouched", &before_field, &oracle::snapshot(start, ring)?)?;
    files.write("control.missing_route.json", b"{\"status\":\"EXPECTED_REFUSAL\",\"forward_calls\":0,\"next_cycle_started\":false}")
}

fn state_sensitivity(files: &mut oracle::Files, start: &FieldCognition, ring: &VecDeque<Array1<f32>>) -> Check<()> {
    let original = oracle::snapshot(start, ring)?;
    let mut changed = start.clone();
    equal("sensitivity clone before mutation", &original, &oracle::snapshot(&changed, ring)?)?;
    if changed.settle_steps != 24 { return Err("INCONCLUSIVE_SETUP: sensitivity baseline steps".into()); }
    // forward_with_settler reads this field into config and the very next
    // settle schedule before seeding. Mutate only this field, before any data.
    changed.settle_steps = 23;
    let perturbed = oracle::snapshot(&changed, ring)?;
    files.write("control.state_sensitivity.original.bin", &original)?;
    files.write("control.state_sensitivity.perturbed.bin", &perturbed)?;
    if equal("intentional settle_steps mutation", &original, &perturbed).is_ok() {
        return Err("MISMATCH: state comparator missed a next-step control field".into());
    }
    files.write("control.state_sensitivity.json", b"{\"status\":\"EXPECTED_MISMATCH\",\"field\":\"FieldCognition.settle_steps\",\"before\":24,\"after\":23,\"extra_forwards\":0,\"scope\":\"pre-step state-comparison sensitivity, not behavioral sensitivity\"}")
}

fn negative_controls(files: &mut oracle::Files, start: &FieldCognition,
    ring: &VecDeque<Array1<f32>>, successful: &SavedStep) -> Check<()>
{
    missing_route(files, start, ring)?;
    state_sensitivity(files, start, ring)?;
    let events = successful.events.checked_sub(1).ok_or("INCONCLUSIVE: no complete trace for budget control")?;
    let mut field = start.clone(); let mut battery = ring.clone();
    let initial = oracle::snapshot(start, ring)?;
    equal("budget control initial state", &initial, &oracle::snapshot(&field, &battery)?)?;
    let attempt = steps::registered(&mut field, &mut battery, ring.front().ok_or("INCONCLUSIVE: empty battery")?, 94, events)?;
    files.write("control.budget.primary.bin", &attempt.primary)?;
    files.write("control.budget.secondary.bin", &attempt.secondary)?;
    files.write("control.budget.terminal.bin", &attempt.terminal_field)?;
    let frame = files.read("control.budget.secondary.bin")?;
    let length = frame.get(95..103).and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes).ok_or("INCONCLUSIVE: truncated failed trace")?;
    if attempt.outcome.is_ok() || frame.get(48..51) != Some(&[0, 9, 5][..])
        || length != events as u64 || frame.len() != 111 + 105 * events {
        return Err("MISMATCH: budget control did not stop at the declared exhausted journal".into());
    }
    // No cycle95 call exists on this failure path.
    files.write("control.budget.json", b"{\"status\":\"EXPECTED_TRACE_BUDGET_REFUSAL\",\"next_cycle_started\":false}")?;
    let secondary = successful.secondary.as_ref().ok_or("INCONCLUSIVE: no complete secondary")?;
    let primary = successful.primary.as_ref().ok_or("INCONCLUSIVE: no complete primary")?;
    let context = successful.context.as_ref().ok_or("INCONCLUSIVE: no complete context")?;
    for (name, corrupted) in trace::corruptions(secondary)? {
        let filename = format!("control.corrupt.{name}.bin");
        files.write(&filename, &corrupted)?;
        let saved = files.read(&filename)?;
        if trace::verify(&saved, primary, context).is_ok() {
            return Err(format!("MISMATCH: trace checker accepted {name}"));
        }
        files.write(&format!("control.corrupt.{name}.json"), b"{\"status\":\"EXPECTED_REJECTION\"}")?;
    }
    Ok(())
}

fn experiment(files: &mut oracle::Files) -> Check<()> {
    files.write("INITIALIZE.json", b"{\"constructors\":1,\"grid_side\":8,\"state_channels\":16,\"soul_seed\":0.5,\"unfold_byte\":55,\"organism_births\":0}")?;
    let mut base = FieldCognition::new(8, 16, 0.5);
    base.nca.unfold_rule_from_soul(&[55_u8; 32]);
    if base.settle_steps != 24 || base.nca.frozen_fire_rolls.is_some() || base.action_owner.is_bound() {
        return Err("INCONCLUSIVE_SETUP: actual constructor profile".into());
    }
    let ring = probes();
    files.write("actual_constructor_image.bin", &oracle::snapshot(&base, &ring)?)?;
    let mut first_success = None;
    for (gain_index, gain) in [0.0_f32, 0.35_f32].into_iter().enumerate() {
        for (tick_index, ticks) in [93_usize, 198, 199].into_iter().enumerate() {
            let id = gain_index * 3 + tick_index;
            let start = condition(&base, gain, ticks);
            let native0 = run_arm(files, id, "Native0", &start, &ring, None)?;
            let registered0 = run_arm(files, id, "Registered0", &start, &ring, Some(&native0))?;
            run_arm(files, id, "Registered1", &start, &ring, Some(&registered0))?;
            run_arm(files, id, "Native1", &start, &ring, Some(&native0))?;
            if id == 0 { first_success = registered0.into_iter().next(); }
        }
    }
    // Controls require every primary sham above; a failing sham returns early.
    let start = condition(&base, 0.0, 93);
    negative_controls(files, &start, &ring, first_success.as_ref().ok_or("INCONCLUSIVE: absent positive trace")?)
}

#[test]
#[ignore = "NOT_AUTHORIZED: requires a frozen approved build and prospective supervisor"]
fn native_registered_secondary_parity() -> Check<()> {
    let output = profile()?;
    let mut files = oracle::Files::create(&output)?;
    let result = match catch_unwind(AssertUnwindSafe(|| experiment(&mut files))) {
        Ok(result) => result, Err(reason) => Err(panic_text(reason)),
    };
    let verdict = match &result {
        Ok(()) => "QUALIFIED_FOR_THIS_COMPONENT",
        Err(reason) if reason.starts_with("MISMATCH:") => "MISMATCH",
        Err(_) => "INCONCLUSIVE",
    };
    let record = serde_json::to_vec_pretty(&serde_json::json!({
        "verdict": verdict, "reason": result.as_ref().err(),
        "scope": "one actual component image; six fixed conditions; four arms; two steps",
        "full_c1_qualified": false, "causal_memory_use_proven": false,
        "cpu_wall_rss_and_manifest": "external prospective supervisor required"
    })).map_err(|e| e.to_string())?;
    files.write("NATIVE_OUTCOME.json", &record)?;
    result
}
