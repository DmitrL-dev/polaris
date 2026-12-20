//! Prepared only. These fixtures do not construct an Organism or run_cycle.
use super::*;

fn captured(seconds: u64) -> C1Clock {
    C1Clock::capture(93, Some((93, seconds))).unwrap()
}

#[test]
fn proposer_absence_gate_rejects_some_without_discarding_its_payload() {
    // Synthetic payload only; no RuleProposer/StdRng/Organism is constructed.
    let absent: Option<[u64; 2]> = None;
    assert_eq!(require_absent_rule_proposer(&absent), Ok(()));
    for payload in [[0, 0], [u64::MAX, 0x7fc1_2345]] {
        let present = Some(payload);
        assert_eq!(require_absent_rule_proposer(&present), Err(C1EnvironmentFault::RuleProposerPresent));
        assert_eq!(present, Some(payload));
    }
}

#[test]
fn proposer_activation_rejects_frozen_and_broken_pairs_without_native_fallback() {
    let clock = captured(100);
    assert_eq!(rule_proposal_activation(false, None, Ok(false)), Ok(()));
    // An explicit C1 call cannot fall back after both stored markers disappear.
    assert_eq!(rule_proposal_activation(true, None, Ok(false)), Err(C1EnvironmentFault::RuleProposalForbidden));
    for active in [false, true] {
        assert_eq!(rule_proposal_activation(active, Some(&clock), Ok(true)), Err(C1EnvironmentFault::RuleProposalForbidden));
        assert_eq!(rule_proposal_activation(active, None, Ok(true)), Err(C1EnvironmentFault::MissingClock));
        assert_eq!(rule_proposal_activation(active, Some(&clock), Ok(false)), Err(C1EnvironmentFault::MissingFrozenSensor));
        for candidate in [None, Some(&clock)] {
            assert_eq!(rule_proposal_activation(active, candidate, Err(C1SensorFault::TraceFull)),
                Err(C1EnvironmentFault::Sensor(C1SensorFault::TraceFull)));
        }
    }
    assert_eq!(clock, captured(100));
}

#[test]
fn exact_c93_anchor_defines_the_two_suffix_timestamps() {
    let clock = captured(1_792_549_000);
    assert_eq!(clock.unix_seconds(93), Ok(1_792_549_000));
    assert_eq!(clock.unix_seconds(94), Ok(1_792_549_001));
    assert_eq!(clock.unix_seconds(95), Ok(1_792_549_002));
}

#[test]
fn missing_or_inconsistent_anchor_has_no_wall_or_zero_fallback() {
    assert_eq!(
        C1Clock::capture(92, Some((93, 10))),
        Err(C1ClockFault::WrongCheckpointCycle)
    );
    assert_eq!(
        C1Clock::capture(93, None),
        Err(C1ClockFault::MissingContinuityFrame)
    );
    assert_eq!(
        C1Clock::capture(93, Some((92, 10))),
        Err(C1ClockFault::WrongContinuityFrame)
    );
    assert_eq!(
        C1Clock::capture(93, Some((94, 10))),
        Err(C1ClockFault::WrongContinuityFrame)
    );
}

#[test]
fn overflow_is_rejected_for_the_whole_window_before_capture() {
    assert_eq!(captured(u64::MAX - 2).unix_seconds(95), Ok(u64::MAX));
    for timestamp in [u64::MAX - 1, u64::MAX] {
        assert_eq!(
            C1Clock::capture(93, Some((93, timestamp))),
            Err(C1ClockFault::TimestampOverflow)
        );
    }
}

#[test]
fn repeated_reads_and_branch_rewinds_do_not_advance_a_clock_cursor() {
    let clock = captured(100);
    let image = clock.image();
    for cycle in [94, 94, 95, 94, 95, 95] {
        assert_eq!(clock.unix_seconds(cycle), Ok(100 + (cycle - 93) as u64));
        assert_eq!(clock.image(), image);
    }
}

#[test]
fn unsupported_cycles_fail_without_substituting_a_timestamp() {
    let clock = captured(100);
    for cycle in [0, 92, 96, usize::MAX] {
        assert_eq!(clock.unix_seconds(cycle), Err(C1ClockFault::WrongCycle));
    }
}

#[test]
fn clock_image_is_exactly_version_cycle_and_little_endian_anchor() {
    let image = captured(0x0807_0605_0403_0201).image();
    assert_eq!(&image[..8], b"C1CLK001");
    assert_eq!(&image[8..16], &[93, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&image[16..24], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(image.len(), 24);
}

#[test]
fn every_image_byte_and_length_is_validated_without_replacing_anchor() {
    let clock = captured(100);
    let original = clock.image();
    assert_eq!(clock.validate_image(&original), Ok(()));
    for i in 0..original.len() {
        let mut changed = original;
        changed[i] ^= 1;
        assert_eq!(
            clock.validate_image(&changed),
            Err(C1ClockFault::ImageMismatch)
        );
        assert_eq!(clock.image(), original);
    }
    assert_eq!(
        clock.validate_image(&original[..23]),
        Err(C1ClockFault::ImageMismatch)
    );
    assert_eq!(
        clock.validate_image(&[0; 25]),
        Err(C1ClockFault::ImageMismatch)
    );
}

#[test]
fn preflight_admits_only_the_two_next_cycles_and_checks_integer_overflow() {
    let clock = captured(100);
    assert_eq!(clock.check_cycle_start(93), Ok(()));
    assert_eq!(clock.check_cycle_start(94), Ok(()));
    for previous in [0, 92, 95, 96] {
        assert_eq!(
            clock.check_cycle_start(previous),
            Err(C1ClockFault::WrongCycle)
        );
    }
    assert_eq!(
        clock.check_cycle_start(usize::MAX),
        Err(C1ClockFault::CycleOverflow)
    );
}

#[test]
fn partial_installation_and_poisoned_sensor_cannot_select_native_clock() {
    let clock = captured(100);
    assert_eq!(paired_clock(None, Ok(false)), Ok(None));
    assert_eq!(paired_clock(Some(&clock), Ok(true)), Ok(Some(&clock)));
    assert_eq!(
        paired_clock(None, Ok(true)),
        Err(C1EnvironmentFault::MissingClock)
    );
    assert_eq!(
        paired_clock(Some(&clock), Ok(false)),
        Err(C1EnvironmentFault::MissingFrozenSensor)
    );
    assert_eq!(
        paired_clock(Some(&clock), Err(C1SensorFault::TraceFull)),
        Err(C1EnvironmentFault::Sensor(C1SensorFault::TraceFull))
    );
}

#[test]
fn raw_tail_getter_preserves_order_zero_and_all_continuity_values() {
    use crate::continuity_engine::{ContextFrame, ContinuityEngine};
    let mut continuity = ContinuityEngine::new();
    assert_eq!(continuity.c1_last_frame_stamp(), None);
    for (cycle, timestamp) in [(100, 999), (93, 0)] {
        continuity.store_frame(ContextFrame {
            cycle,
            h_hash: 0,
            prediction_error: 0.0,
            score: 0.0,
            myelin: 0.0,
            learning_rate: 0.0,
            active_hypothesis: None,
            timestamp,
        });
    }
    let before = serde_json::to_vec(&continuity).unwrap();
    assert_eq!(continuity.c1_last_frame_stamp(), Some((93, 0)));
    assert_eq!(captured(0).unix_seconds(94), Ok(1));
    assert_eq!(serde_json::to_vec(&continuity).unwrap(), before);
    assert_eq!(continuity.working_memory_len(), 2);
}


#[test]
fn deep_thinking_journal_uses_the_same_frozen_cycle_seconds() {
    use crate::deep_thinking::{DeepThinkingManager, c1_journal::C1DeepThinkingJournal};
    use crate::deep_thinking::c1_history::route::C1HistoryRoute;
    let clock = captured(100);
    let mut manager = DeepThinkingManager::new();
    const IMAGE_GRANT: usize = 1_000_000;
    let mut history = C1HistoryRoute::capture_at_c93(
        &manager, 93, std::mem::size_of::<C1HistoryRoute>(), 0, IMAGE_GRANT,
    ).unwrap();
    for cycle in [94_usize, 95] {
        history.begin_cycle(&manager, cycle).unwrap();
        let mut journal = C1DeepThinkingJournal::new(
            cycle, std::mem::size_of::<C1DeepThinkingJournal>(), 16_384,
        ).unwrap();
        journal.admit_cycle(cycle, clock.unix_seconds(cycle).unwrap()).unwrap();
        manager.c1_cycle(cycle, 0.0, "concept_0", &mut journal, &mut history);
        journal.finish_cycle(cycle).unwrap();
        history.finish_cycle(&manager, cycle).unwrap();
        assert_eq!(&journal.encoded().unwrap()[16..24], &(100_u64+cycle as u64-93).to_le_bytes());
    }
}


#[test]
fn attractor_journal_uses_frozen_cycle_seconds() {
    use crate::attractor_memory::{AttractorMemory, c1_journal::C1AttractorJournal};
    let clock = captured(100);
    for cycle in [94_usize, 95] {
        let mut journal = C1AttractorJournal::new(
            cycle, std::mem::size_of::<C1AttractorJournal>(), 4096,
        ).unwrap();
        journal.admit_cycle(cycle, clock.unix_seconds(cycle).unwrap()).unwrap();
        let mut memory = AttractorMemory::new(256, 0.85, 0.1, 0.1, 0.01);
        let _ = memory.c1_present(cycle, "", &[], 0.0, &mut journal);
        journal.finish_cycle(cycle).unwrap();
        assert_eq!(&journal.encoded().unwrap()[16..24], &(100_u64+cycle as u64-93).to_le_bytes());
    }
}
