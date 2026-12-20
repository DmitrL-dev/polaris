//! Three declared, separately restored component calls; no new Organism.
use super::{fixture::Boundary, observer, state};
use serde::Serialize;
use std::{fs::OpenOptions, io::Write, path::Path};

pub(super) fn save<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let mut out = OpenOptions::new().write(true).create_new(true).open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut out, value).map_err(|e| e.to_string())?;
    out.write_all(b"\n").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    out.sync_data().map_err(|e| e.to_string())
}

fn unchanged(base: &Boundary, expected: &state::StateSnapshot) -> Result<(), String> {
    if let Some(section) = expected.first_difference(&state::capture(&base.field)) {
        Err(format!("BASE_BOUNDARY_MUTATED:{section}"))
    } else { Ok(()) }
}

/// Existing empty case directory required. Failures preserve their prefix.
/// Ring is immutable here; wrapper mutations require separate admitted controls.
pub(super) fn qualify(base: &Boundary, dir: &Path) -> Result<serde_json::Value, String> {
    state::require_unbound(&base.field)?;
    let initial = state::capture(&base.field);
    let probes: Vec<_> = base.ring.iter().cloned().collect();
    save(&dir.join("BOUNDARY.json"), &serde_json::json!({
        "provenance": &base.provenance, "actual_boundary": &initial,
        "ring_bits": probes.iter().map(|p| p.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "target_bits": base.receipt.seed().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "lr_bits": base.lr.to_bits(), "modulation_bits": base.modulation.to_bits(),
        "eps_bits": base.eps.to_bits(), "planned_gate_calls": 3,
        "restore_policy": "each branch clones the same verified unbound boundary",
    }))?;
    let mut q = base.field.clone();
    if state::capture(&q) != initial { return Err("Q_RESTORE_MISMATCH".into()); }
    save(&dir.join("Q_START.json"), &serde_json::json!({"gate_call":1,"branch":"Q_original"}))?;
    let q_applied = q.learn_gated(base.receipt.seed(), base.lr, base.modulation, &probes, base.eps);
    let q_final = state::capture(&q);
    save(&dir.join("Q.json"), &serde_json::json!({"applied":q_applied,"final_state":&q_final}))?;
    unchanged(base, &initial)?;

    let mut r = base.field.clone();
    if state::capture(&r) != initial { return Err("R_RESTORE_MISMATCH".into()); }
    save(&dir.join("R_START.json"), &serde_json::json!({"gate_call":2,"branch":"R_observed_no_timers"}))?;
    let reference = observer::observed_gate(&mut r, base.receipt.seed(), base.lr,
        base.modulation, &probes, base.eps, false)?;
    save(&dir.join("R.json"), &reference)?;
    if reference.timing.is_some() { return Err("R_TIMERS_PRESENT".into()); }
    if reference.numeric.applied != q_applied { return Err("Q_R_VERDICT_MISMATCH".into()); }
    if let Some(section) = q_final.first_difference(&reference.numeric.final_state) {
        return Err(format!("Q_R_STATE_MISMATCH:{section}"));
    }
    if state::capture(&r) != reference.numeric.final_state { return Err("R_RECORDED_STATE_MISMATCH".into()); }
    unchanged(base, &initial)?;

    let mut p = base.field.clone();
    if state::capture(&p) != initial { return Err("P_RESTORE_MISMATCH".into()); }
    save(&dir.join("P_START.json"), &serde_json::json!({"gate_call":3,"branch":"P_observed_with_timers"}))?;
    let profile = observer::observed_gate(&mut p, base.receipt.seed(), base.lr,
        base.modulation, &probes, base.eps, true)?;
    save(&dir.join("P.json"), &profile)?;
    if profile.timing.is_none() { return Err("P_TIMERS_MISSING".into()); }
    if profile.numeric != reference.numeric { return Err("R_P_NUMERIC_EVIDENCE_MISMATCH".into()); }
    if state::capture(&p) != profile.numeric.final_state { return Err("P_RECORDED_STATE_MISMATCH".into()); }
    unchanged(base, &initial)?;
    let result = serde_json::json!({
        "status":"Q_R_P_COMPONENT_PARITY_PASSED", "gate_calls_completed":3,
        "q_r_scope":"final logical state and verdict only",
        "r_p_scope":"full declared numeric evidence; durations excluded",
        "gate_verdict":q_applied, "probe_count":probes.len(),
        "scientific_interpretation":"detached fixture equality, not learning usefulness",
        "profile_interpretation_requires_remaining_controls":true,
    });
    save(&dir.join("PARITY.json"), &result)?;
    Ok(result)
}
