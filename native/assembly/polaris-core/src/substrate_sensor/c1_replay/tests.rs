//! Prepared fixtures only. No Rust test or biological cycle has been executed.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn c93() -> SubstrateSensor {
    let mut sensor = SubstrateSensor::new();
    for i in 0..93 {
        sensor.begin_cycle(CostContext::default());
        sensor.record(CyclePhase::Forward, 10 + i);
        sensor.record_kernel("native_kernel", 3 + i);
        sensor.end_cycle_with_wall(1000 + i, CostContext::default());
    }
    sensor
}
fn budget(events: usize) -> C1SensorBudget {
    C1SensorBudget {
        events,
        bytes: events * std::mem::size_of::<C1SensorEvent>(),
    }
}
fn cycle(sensor: &mut SubstrateSensor, ns: u64) {
    let context = CostContext {
        execution_profile: ns,
        ..CostContext::default()
    };
    sensor.begin_cycle(context.clone());
    sensor.observe_context(context.clone());
    sensor.observe_field_forward_context(context.clone());
    sensor.record(CyclePhase::Forward, ns);
    sensor.record_kernel("observer_kernel", ns);
    sensor.end_cycle_with_wall(ns.saturating_mul(10), context);
}
fn branches() -> [C1SensorBranch; 8] {
    [
        C1SensorBranch::R0,
        C1SensorBranch::S0Pre,
        C1SensorBranch::C1,
        C1SensorBranch::C2,
        C1SensorBranch::C3,
        C1SensorBranch::C4,
        C1SensorBranch::C5,
        C1SensorBranch::S0Post,
    ]
}
fn expect_panic_fault<F: FnOnce()>(wanted: C1SensorFault, f: F) {
    let error = catch_unwind(AssertUnwindSafe(f)).expect_err("expected terminal typed panic");
    assert_eq!(error.downcast_ref::<C1SensorFault>(), Some(&wanted));
}

#[test]
fn ordinary_sensor_path_still_completes_and_clones_before_freeze() {
    let sensor = c93();
    assert_eq!(sensor.total_cycles, 93);
    assert_eq!(sensor.completed_receipts().len(), 93);
    assert_eq!(sensor.clone().total_cycles, 93);
    assert!(matches!(
        sensor.c1_observer_report(),
        Err(C1SensorFault::NotFrozen)
    ));
}

#[test]
fn freeze_requires_a_real_completed_c93_sensor_boundary() {
    assert_eq!(
        SubstrateSensor::new().c1_freeze(budget(64)),
        Err(C1SensorFault::WrongBoundary)
    );
    let mut pending = c93();
    pending.begin_cycle(CostContext::default());
    assert_eq!(
        pending.c1_freeze(budget(64)),
        Err(C1SensorFault::WrongBoundary)
    );
    let mut synthetic = SubstrateSensor::new();
    synthetic.total_cycles = 93;
    assert_eq!(
        synthetic.c1_freeze(budget(64)),
        Err(C1SensorFault::WrongBoundary)
    );
}

#[test]
fn divergent_observer_times_leave_all_functional_values_and_getters_frozen() {
    let mut sensor = c93();
    let before = witness::functional_values(&sensor);
    let overhead = sensor.compute_overhead_ratio().to_bits();
    let manifest = sensor.manifest();
    let breakdown = sensor.kernel_breakdown();
    sensor.c1_freeze(budget(256)).unwrap();
    for (i, branch) in branches().into_iter().enumerate() {
        sensor.c1_begin_branch(branch).unwrap();
        cycle(&mut sensor, (i as u64 + 1) * 100);
        cycle(&mut sensor, (i as u64 + 1) * 10_000);
        sensor.c1_end_branch().unwrap();
        assert_eq!(witness::functional_values(&sensor), before);
        assert_eq!(sensor.compute_overhead_ratio().to_bits(), overhead);
        assert_eq!(sensor.manifest(), manifest);
        assert_eq!(sensor.kernel_breakdown(), breakdown);
        assert_eq!(sensor.total_cycles, 93);
    }
    let report = sensor.c1_observer_report().unwrap();
    assert_eq!(report.branches_completed, 8);
    assert_eq!(report.fault, None);
    assert_eq!(report.functional_value_witness, before);
    assert_eq!(report.events.len(), 8 * (2 + 2 * 6));
    assert!(report.allocated_event_bytes <= budget(256).bytes);
    let wall: Vec<u64> = report
        .events
        .iter()
        .filter_map(|e| match e {
            C1SensorEvent::EndCycleWithWall { wall_ns, .. } => Some(*wall_ns),
            _ => None,
        })
        .collect();
    assert_eq!(wall.len(), 16);
    assert_ne!(wall[0], wall[14]);
}

#[test]
fn branch_order_and_rearm_are_terminal_instead_of_restarting() {
    let mut sensor = c93();
    sensor.c1_freeze(budget(64)).unwrap();
    assert_eq!(
        sensor.c1_begin_branch(C1SensorBranch::C1),
        Err(C1SensorFault::BranchOrder)
    );
    assert_eq!(
        sensor.c1_begin_branch(C1SensorBranch::R0),
        Err(C1SensorFault::BranchOrder)
    );
    assert_eq!(
        sensor.c1_freeze(budget(64)),
        Err(C1SensorFault::BranchOrder)
    );
    let report = sensor.c1_observer_report().unwrap();
    assert_eq!(report.events.len(), 0);
}

#[test]
fn missing_or_extra_cycle_cannot_be_accepted() {
    let mut missing = c93();
    missing.c1_freeze(budget(64)).unwrap();
    missing.c1_begin_branch(C1SensorBranch::R0).unwrap();
    cycle(&mut missing, 1);
    assert_eq!(
        missing.c1_end_branch(),
        Err(C1SensorFault::IncompleteBranch)
    );
    let mut extra = c93();
    extra.c1_freeze(budget(64)).unwrap();
    extra.c1_begin_branch(C1SensorBranch::R0).unwrap();
    cycle(&mut extra, 1);
    cycle(&mut extra, 2);
    expect_panic_fault(C1SensorFault::CycleOrder, || {
        extra.begin_cycle(CostContext::default())
    });
    assert_eq!(extra.c1_end_branch(), Err(C1SensorFault::CycleOrder));
}

#[test]
fn observer_buffer_overflow_retains_partial_trace_and_fault() {
    let mut sensor = c93();
    sensor.c1_freeze(budget(2)).unwrap();
    sensor.c1_begin_branch(C1SensorBranch::R0).unwrap();
    sensor.begin_cycle(CostContext::default());
    expect_panic_fault(C1SensorFault::TraceFull, || {
        sensor.record(CyclePhase::Forward, 1)
    });
    let report = sensor.c1_observer_report().unwrap();
    assert_eq!(report.events.len(), 2);
    assert_eq!(report.fault, Some(C1SensorFault::TraceFull));
    assert_eq!(sensor.c1_end_branch(), Err(C1SensorFault::TraceFull));
}

#[test]
fn invalid_budget_is_rejected_without_arming_or_advancing() {
    let mut sensor = c93();
    let before = witness::functional_values(&sensor);
    for value in [
        C1SensorBudget {
            events: 0,
            bytes: 0,
        },
        C1SensorBudget {
            events: 1,
            bytes: 1,
        },
        C1SensorBudget {
            events: usize::MAX,
            bytes: 500_000_000,
        },
        C1SensorBudget {
            events: 1,
            bytes: 500_000_001,
        },
    ] {
        assert_eq!(sensor.c1_freeze(value), Err(C1SensorFault::Budget));
    }
    assert_eq!(witness::functional_values(&sensor), before);
    assert!(sensor.c1_observer.is_none());
}

#[test]
fn clone_of_frozen_sensor_poison_original_and_cannot_duplicate_freeze() {
    let mut sensor = c93();
    sensor.c1_freeze(budget(64)).unwrap();
    expect_panic_fault(C1SensorFault::CloneWhileFrozen, || {
        let _ = sensor.clone();
    });
    assert_eq!(
        sensor.c1_observer_report().unwrap().fault,
        Some(C1SensorFault::CloneWhileFrozen)
    );
}

#[test]
fn scope_guard_drops_and_legacy_end_are_diverted_through_the_same_router() {
    let mut sensor = c93();
    sensor.c1_freeze(budget(64)).unwrap();
    sensor.c1_begin_branch(C1SensorBranch::R0).unwrap();
    for _ in 0..2 {
        sensor.begin_cycle(CostContext::default());
        {
            let _scope = sensor.scope(CyclePhase::Forward);
        }
        {
            let _scope = sensor.kernel_scope("scope_kernel");
        }
        sensor.end_cycle();
    }
    sensor.c1_end_branch().unwrap();
    let report = sensor.c1_observer_report().unwrap();
    assert!(report
        .events
        .iter()
        .any(|e| matches!(e, C1SensorEvent::Phase { .. })));
    assert!(report
        .events
        .iter()
        .any(|e| matches!(e,C1SensorEvent::Kernel{name,..} if name.as_bytes()==b"scope_kernel")));
    assert_eq!(sensor.total_cycles, 93);
}

#[test]
fn persistent_public_field_bypass_is_detected_at_branch_boundary() {
    let mut sensor = c93();
    sensor.c1_freeze(budget(64)).unwrap();
    sensor.best_cycle_ns += 1;
    assert_eq!(
        sensor.c1_begin_branch(C1SensorBranch::R0),
        Err(C1SensorFault::FunctionalValueChanged)
    );
}

#[test]
fn observer_readback_and_unbounded_kernel_names_fail_closed() {
    let mut readback = c93();
    readback.c1_freeze(budget(64)).unwrap();
    readback.c1_begin_branch(C1SensorBranch::R0).unwrap();
    assert!(matches!(
        readback.c1_observer_report(),
        Err(C1SensorFault::ObserverReadDuringBranch)
    ));
    assert_eq!(
        readback.c1_observer_report().unwrap().fault,
        Some(C1SensorFault::ObserverReadDuringBranch)
    );
    let mut long_name = c93();
    long_name.c1_freeze(budget(64)).unwrap();
    long_name.c1_begin_branch(C1SensorBranch::R0).unwrap();
    long_name.begin_cycle(CostContext::default());
    let name = "x".repeat(MAX_KERNEL_NAME_BYTES + 1);
    expect_panic_fault(C1SensorFault::KernelNameTooLong, || {
        long_name.record_kernel(&name, 1)
    });
    assert_eq!(long_name.c1_observer_report().unwrap().events.len(), 2);
}

#[test]
fn legacy_serde_is_explicitly_not_a_frozen_sensor_checkpoint() {
    let mut sensor = c93();
    sensor.c1_freeze(budget(64)).unwrap();
    let json = serde_json::to_string(&sensor).unwrap();
    let mut restored: SubstrateSensor = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.total_cycles, 93);
    assert!(restored.completed_receipts().is_empty());
    assert!(matches!(
        restored.c1_observer_report(),
        Err(C1SensorFault::NotFrozen)
    ));
    assert_eq!(
        restored.c1_freeze(budget(64)),
        Err(C1SensorFault::WrongBoundary)
    );
}
