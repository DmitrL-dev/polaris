//! Prepared synthetic observer transitions only; NOT_RUN. The manually
//! installed observer does not qualify c1_freeze, C93 or native integration.
use super::*;
use super::super::{C1FrozenSensor, C1SensorEvent, CostContext};
use std::sync::atomic::AtomicU8;

fn synthetic(events: usize) -> SubstrateSensor {
    let mut sensor = SubstrateSensor::new();
    let storage = Vec::with_capacity(events);
    let allocated_bytes = storage.capacity() * std::mem::size_of::<C1SensorEvent>();
    sensor.c1_observer = Some(C1FrozenSensor {
        witness: witness::functional_values(&sensor), events: storage,
        event_limit: events, allocated_bytes, phase: Phase::Between(0),
        fault: AtomicU8::new(0),
    });
    sensor
}

fn simulated_cycle(sensor: &mut SubstrateSensor, ns: u64) {
    let observer = sensor.c1_observer.as_mut().unwrap();
    observer.accept(C1SensorEvent::BeginCycle(CostContext::default())).unwrap();
    observer.accept(C1SensorEvent::EndCycleWithWall {
        wall_ns: ns, exit_context: CostContext::default(),
    }).unwrap();
}

#[test]
fn first_entry_begins_once_and_duplicate_is_terminal() {
    let mut sensor = synthetic(8);
    assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93), Ok(()));
    assert_eq!(sensor.c1_observer.as_ref().unwrap().events.len(), 1);
    assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93), Err(C1SensorFault::BranchOrder));
    assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 1), Err(C1SensorFault::BranchOrder));
    assert_eq!(sensor.c1_observer.as_ref().unwrap().events.len(), 1);
}

#[test]
fn repeated_boundaries_and_second_entry_preserve_phase_allocation_and_cost() {
    let mut sensor = synthetic(8);
    sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93).unwrap();
    simulated_cycle(&mut sensor, 101);
    let witness_before = witness::functional_values(&sensor);
    let observer = sensor.c1_observer.as_ref().unwrap();
    let ptr = observer.events.as_ptr();
    let capacity = observer.events.capacity();
    let allocated = observer.allocated_bytes;
    for _ in 0..2 {
        assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 1), Ok(()));
        assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 94), Ok(()));
    }
    assert_eq!(sensor.c1_observer.as_ref().unwrap().events.len(), 3);
    simulated_cycle(&mut sensor, 202);
    for _ in 0..2 { assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 2), Ok(())); }
    let observer = sensor.c1_observer.as_ref().unwrap();
    assert_eq!((observer.events.as_ptr(), observer.events.capacity(), observer.allocated_bytes), (ptr, capacity, allocated));
    assert_eq!(observer.phase, Phase::Active { branch: C1SensorBranch::R0, completed: 2, open: false });
    assert_eq!(observer.events.len(), 5);
    assert!(matches!(&observer.events[2], C1SensorEvent::EndCycleWithWall { wall_ns: 101, .. }));
    assert!(matches!(&observer.events[4], C1SensorEvent::EndCycleWithWall { wall_ns: 202, .. }));
    assert_eq!(witness::functional_values(&sensor), witness_before);
    assert_eq!(observer.fault(), None);
}

#[test]
fn another_branch_cannot_claim_the_observed_cycle() {
    let mut sensor = synthetic(8);
    sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93).unwrap();
    simulated_cycle(&mut sensor, 7);
    assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::C1, 1), Err(C1SensorFault::BranchOrder));
    assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 1), Err(C1SensorFault::BranchOrder));
    assert_eq!(sensor.c1_observer.as_ref().unwrap().events.len(), 3);
}

#[test]
fn open_or_wrong_completion_count_is_not_a_boundary() {
    for open in [false, true] {
        let mut sensor = synthetic(8);
        sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93).unwrap();
        if open {
            sensor.c1_observer.as_mut().unwrap().accept(C1SensorEvent::BeginCycle(CostContext::default())).unwrap();
        }
        assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 1), Err(C1SensorFault::CycleOrder));
    }
    let mut sensor = synthetic(8);
    sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93).unwrap();
    simulated_cycle(&mut sensor, 1);
    assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 2), Err(C1SensorFault::CycleOrder));
}

#[test]
fn changed_functional_values_fail_before_observer_phase_is_accepted() {
    let mut sensor = synthetic(8);
    sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93).unwrap();
    simulated_cycle(&mut sensor, 17);
    sensor.total_cycles += 1;
    assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 1), Err(C1SensorFault::FunctionalValueChanged));
    assert_eq!(sensor.c1_observer.as_ref().unwrap().events.len(), 3);
}

#[test]
fn absent_observer_and_invalid_cycle_have_no_implicit_freeze() {
    let mut absent = SubstrateSensor::new();
    assert_eq!(absent.c1_bind_suffix_entry(C1SensorBranch::R0, 94), Err(C1SensorFault::NotFrozen));
    assert!(absent.c1_observer.is_none());
    let mut sensor = synthetic(8);
    assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 95), Err(C1SensorFault::CycleOrder));
    assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93), Err(C1SensorFault::CycleOrder));
    assert!(sensor.c1_observer.as_ref().unwrap().events.is_empty());
}

#[test]
fn between_and_complete_do_not_reopen_for_postcycle_observation() {
    for phase in [Phase::Between(1), Phase::Complete] {
        let mut sensor = synthetic(8);
        sensor.c1_observer.as_mut().unwrap().phase = phase;
        assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::R0, 2), Err(C1SensorFault::BranchOrder));
        assert_eq!(sensor.c1_observer.as_ref().unwrap().phase, phase);
    }
}

#[test]
fn earlier_fault_wins_over_new_boundary_errors() {
    let mut sensor = synthetic(8);
    sensor.c1_observer.as_ref().unwrap().fail(C1SensorFault::TraceFull);
    assert_eq!(sensor.c1_check_suffix_boundary(C1SensorBranch::C5, 255), Err(C1SensorFault::TraceFull));
    assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 95), Err(C1SensorFault::TraceFull));
    assert!(sensor.c1_observer.as_ref().unwrap().events.is_empty());
}

#[test]
fn full_trace_keeps_old_events_and_does_not_publish_branch_begin() {
    let mut sensor = synthetic(1);
    sensor.c1_observer.as_mut().unwrap().events.push(C1SensorEvent::EndCycleWithWall {
        wall_ns: 999, exit_context: CostContext::default(),
    });
    assert_eq!(sensor.c1_bind_suffix_entry(C1SensorBranch::R0, 93), Err(C1SensorFault::TraceFull));
    let observer = sensor.c1_observer.as_ref().unwrap();
    assert_eq!(observer.phase, Phase::Between(0));
    assert_eq!(observer.events.len(), 1);
    assert!(matches!(&observer.events[0], C1SensorEvent::EndCycleWithWall { wall_ns: 999, .. }));
}
