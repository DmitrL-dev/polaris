//! NOT_RUN: source-only component snapshot qualification, no owner or keys.
//! Include as a child test module of the separate extended mechanics module.

use super::*;

fn fixture() -> (Metabolism, InternalResourceV1) {
    let mut metabolism = Metabolism::new(100.0, 1500.0);
    metabolism.cycle = 8;
    let world = InternalResourceV1::new(&metabolism).unwrap();
    (metabolism, world)
}

#[cfg_attr(test, test)]
fn checkpoint_exact_roundtrip_keeps_spent_reserve_and_duplicate_slot() {
    let (mut m, mut world) = fixture();
    world.apply(&mut m, FixedRequest {
        expected_revision: 0, cycle: 8, action: Action::RequestLocalAbsorption,
    }, TransferCondition::Available).unwrap();
    assert_eq!(m.atp, 109.0);
    assert_eq!(world.reserve_ticks(), 10 * TICKS_PER_ENERGY);
    let snapshot = world.checkpoint(&m);
    let bytes = serde_json::to_vec(&snapshot).unwrap();
    let decoded: WorldCheckpoint = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded, snapshot);
    drop(world);
    let mut restored = InternalResourceV1::restore_component(decoded, &m).unwrap();
    assert_eq!(restored.checkpoint(&m), snapshot);
    assert_eq!(restored.apply(&mut m, FixedRequest {
        expected_revision: 1, cycle: 8, action: Action::RequestLocalAbsorption,
    }, TransferCondition::Available), Err(Error::DuplicateOrOlderCycle));
    assert_eq!(m.atp, 109.0);
    m.cycle = 9; // Fixture metadata only; no physiology or warmup.
    restored.apply(&mut m, FixedRequest {
        expected_revision: 1, cycle: 9, action: Action::RequestLocalAbsorption,
    }, TransferCondition::Available).unwrap();
    assert_eq!(m.atp, 118.0);
    assert_eq!(restored.reserve_ticks(), 0);
    assert_eq!(restored.dissipated_ticks(), 2 * TICKS_PER_ENERGY);
    let exhausted = restored.checkpoint(&m);
    drop(restored);
    let exhausted_restored = InternalResourceV1::restore_component(exhausted.clone(), &m).unwrap();
    assert_eq!(exhausted_restored.checkpoint(&m), exhausted);
    assert_eq!(exhausted_restored.reserve_ticks(), 0); // Never a fresh 20-unit world.
}

#[cfg_attr(test, test)]
fn checkpoint_refuses_changed_metabolism_bits_or_cycle_without_mutation() {
    let (m, world) = fixture();
    let snapshot = world.checkpoint(&m);
    for (atp, cap, cycle) in [(101.0, 1500.0, 8), (100.0, 1501.0, 8), (100.0, 1500.0, 9)] {
        let mut changed = Metabolism::new(atp, cap);
        changed.cycle = cycle;
        let before = (changed.atp.to_bits(), changed.atp_max.to_bits(), changed.cycle);
        assert!(matches!(InternalResourceV1::restore_component(snapshot.clone(), &changed),
            Err(Error::CheckpointMetabolismMismatch)));
        assert_eq!((changed.atp.to_bits(), changed.atp_max.to_bits(), changed.cycle), before);
    }
}

#[cfg_attr(test, test)]
fn checkpoint_requires_every_field_including_explicit_optional_nulls() {
    let (m, world) = fixture();
    let value = serde_json::to_value(world.checkpoint(&m)).unwrap();
    assert!(value["last_cycle"].is_null());
    assert!(value["poison"].is_null());
    assert!(serde_json::from_value::<WorldCheckpoint>(value.clone()).is_ok());
    for field in ["schema_version", "reserve_ticks", "dissipated_ticks", "revision",
        "first_cycle", "last_cycle", "poison", "metabolism_atp_bits",
        "metabolism_capacity_bits", "metabolism_cycle"] {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<WorldCheckpoint>(missing).is_err(), "{field}");
    }
    let mut extra = value;
    extra.as_object_mut().unwrap().insert("unexpected".into(), serde_json::Value::Bool(true));
    assert!(serde_json::from_value::<WorldCheckpoint>(extra).is_err());
}

#[cfg_attr(test, test)]
fn checkpoint_rejects_impossible_revision_slots_and_ledger_without_defaults() {
    let (m, world) = fixture();
    let base = world.checkpoint(&m);
    let mut variants = Vec::new();
    let mut bad = base.clone(); bad.schema_version = 2; variants.push(bad);
    let mut bad = base.clone(); bad.reserve_ticks += 1; variants.push(bad);
    let mut bad = base.clone(); bad.reserve_ticks -= 1; variants.push(bad);
    let mut bad = base.clone(); bad.dissipated_ticks = 1; variants.push(bad);
    let mut bad = base.clone(); bad.revision = 1; variants.push(bad);
    let mut bad = base.clone(); bad.last_cycle = Some(8); variants.push(bad);
    let mut bad = base.clone(); bad.first_cycle = 9; variants.push(bad);
    let mut bad = base.clone(); bad.revision = 2; bad.last_cycle = Some(8); variants.push(bad);
    let mut bad = base.clone(); bad.revision = 1; bad.last_cycle = Some(9); variants.push(bad);
    let mut bad = base.clone(); bad.revision = 1; bad.last_cycle = Some(7); variants.push(bad);
    let mut bad = base.clone(); bad.revision = 1; bad.last_cycle = Some(8);
    bad.dissipated_ticks = 2 * TICKS_PER_ENERGY; variants.push(bad);
    let mut bad = base.clone(); bad.revision = 1; bad.last_cycle = Some(8);
    bad.dissipated_ticks = TICKS_PER_ENERGY; bad.reserve_ticks = 0; variants.push(bad);
    for snapshot in variants {
        assert!(matches!(InternalResourceV1::restore_component(snapshot, &m),
            Err(Error::InvalidCheckpoint)));
    }
    assert_eq!(world.checkpoint(&m), base);
    assert_eq!(m.atp, 100.0);
}

#[cfg_attr(test, test)]
fn checkpoint_exports_poison_evidence_and_never_resumes_it() {
    let (mut m, mut world) = fixture();
    m.drain(2.0); // Simulated unexpected effect on this component fixture only.
    world.mark_poison(CommitStage::Drain, 100.0_f32.to_bits(), 99.0, m.atp,
        INITIAL_RESERVE_TICKS, 0);
    let snapshot = world.checkpoint(&m);
    assert_eq!(snapshot.poison.unwrap().observed_atp_bits, 98.0_f32.to_bits());
    let decoded: WorldCheckpoint = serde_json::from_slice(
        &serde_json::to_vec(&snapshot).unwrap()).unwrap();
    assert_eq!(decoded, snapshot);
    assert!(matches!(InternalResourceV1::restore_component(decoded, &m), Err(Error::Poisoned)));
    assert_eq!(m.atp, 98.0);
    assert_eq!(world.checkpoint(&m), snapshot);
}
