//! Prepared Rust fixtures. These have not been compiled or executed in C1 v1.
//! All specimens below are synthetic provenance values; no Organism is born.
use super::*;

fn specimen(bound: bool) -> LiveFieldProvenance {
    LiveFieldProvenance {
        pending_first_birth: false,
        owner: if bound { Some(Arc::new(())) } else { None },
        origin: Some(RuntimeFieldRuleBinding([1; 32])),
        expected: Some(RuntimeFieldRuleBinding([2; 32])),
        latest: Some(FieldTransitionRecord {
            kind: FieldTransitionKind::NativeGated,
            before: RuntimeFieldRuleBinding([1; 32]),
            after: RuntimeFieldRuleBinding([2; 32]),
            retention: RetentionEvidence::NotAssessed,
        }),
        fault: Some(FieldProvenanceStatus::UntrackedChange("original fault")),
        sequence: 93,
        in_flight: None,
    }
}

#[test]
fn capture_does_not_observe_or_mutate_values() {
    for bound in [false, true] {
        let state = specimen(bound);
        let before = Image::read(&state);
        let anchor = state.c1_capture_anchor().unwrap();
        assert_eq!(Image::read(&state), before);
        assert_eq!(anchor.image, before);
        assert_eq!(anchor.canonical_bytes().unwrap(), before.bytes().unwrap());
    }
}

#[test]
fn rewind_restores_fault_history_and_same_marker() {
    let mut state = specimen(true);
    let baseline = Image::read(&state);
    let anchor = state.c1_capture_anchor().unwrap();
    let section = anchor.canonical_bytes().unwrap();
    state.origin = None;
    state.expected = Some(RuntimeFieldRuleBinding([9; 32]));
    state.latest = None;
    state.fault = Some(FieldProvenanceStatus::Invalid("branch-local fault"));
    state.sequence = u64::MAX;
    anchor.rewind_in_place(&mut state, &section).unwrap();
    assert_eq!(Image::read(&state), baseline);
    assert!(Arc::ptr_eq(
        state.owner.as_ref().unwrap(),
        anchor.marker.as_ref().unwrap()
    ));
}

#[test]
fn ordinary_clone_remains_unbound_and_cannot_receive_marker() {
    let state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    let mut cloned = state.clone();
    assert!(cloned.owner.is_none() && cloned.origin.is_none() && cloned.fault.is_none());
    let before = Image::read(&cloned);
    assert_eq!(
        anchor.rewind_in_place(&mut cloned, &anchor.canonical_bytes().unwrap()),
        Err(C1ReplayError::MarkerChanged)
    );
    assert_eq!(Image::read(&cloned), before);
}

#[test]
fn foreign_marker_is_rejected_before_writes() {
    let state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    let mut other = specimen(true);
    let before = Image::read(&other);
    assert_eq!(
        anchor.rewind_in_place(&mut other, &anchor.canonical_bytes().unwrap()),
        Err(C1ReplayError::MarkerChanged)
    );
    assert_eq!(Image::read(&other), before);
}

#[test]
fn pending_birth_and_inflight_capture_are_rejected() {
    let mut state = specimen(true);
    state.pending_first_birth = true;
    assert!(matches!(
        state.c1_capture_anchor(),
        Err(C1ReplayError::PendingBirth)
    ));
    state.pending_first_birth = false;
    state.in_flight = Some(94);
    assert!(matches!(
        state.c1_capture_anchor(),
        Err(C1ReplayError::InFlight)
    ));
}

#[test]
fn in_flight_rewind_cannot_clear_an_open_transition() {
    let mut state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    state.in_flight = Some(94);
    let before = Image::read(&state);
    assert_eq!(
        anchor.rewind_in_place(&mut state, &anchor.canonical_bytes().unwrap()),
        Err(C1ReplayError::InFlight)
    );
    assert_eq!(Image::read(&state), before);
}

#[test]
fn alias_prevents_capture_and_previous_branch_token_prevents_rewind() {
    let mut state = specimen(true);
    let alias = state.owner.as_ref().unwrap().clone();
    assert!(matches!(
        state.c1_capture_anchor(),
        Err(C1ReplayError::MarkerAliased)
    ));
    drop(alias);
    let anchor = state.c1_capture_anchor().unwrap();
    let stale_token = state.owner.as_ref().unwrap().clone();
    let before = Image::read(&state);
    assert_eq!(
        anchor.rewind_in_place(&mut state, &anchor.canonical_bytes().unwrap()),
        Err(C1ReplayError::MarkerAliased)
    );
    assert_eq!(Image::read(&state), before);
    drop(stale_token);
    anchor
        .rewind_in_place(&mut state, &anchor.canonical_bytes().unwrap())
        .unwrap();
}

#[test]
fn weak_alias_is_rejected_at_capture_and_rewind() {
    let mut state = specimen(true);
    let weak = Arc::downgrade(state.owner.as_ref().unwrap());
    assert!(matches!(
        state.c1_capture_anchor(),
        Err(C1ReplayError::MarkerAliased)
    ));
    drop(weak);
    let anchor = state.c1_capture_anchor().unwrap();
    let weak = Arc::downgrade(state.owner.as_ref().unwrap());
    let before = Image::read(&state);
    assert_eq!(
        anchor.rewind_in_place(&mut state, &anchor.canonical_bytes().unwrap()),
        Err(C1ReplayError::MarkerAliased)
    );
    assert_eq!(Image::read(&state), before);
    drop(weak);
}

#[test]
fn corrupted_section_is_rejected_without_mutation() {
    let mut state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    let mut section = anchor.canonical_bytes().unwrap();
    section[0] ^= 1;
    state.sequence += 1;
    let before = Image::read(&state);
    assert_eq!(
        anchor.rewind_in_place(&mut state, &section),
        Err(C1ReplayError::SectionMismatch)
    );
    assert_eq!(Image::read(&state), before);
}

#[test]
fn absent_owner_stays_absent_without_history_defaulting() {
    let mut state = specimen(false);
    let baseline = Image::read(&state);
    let anchor = state.c1_capture_anchor().unwrap();
    state.sequence = 1;
    state.latest = None;
    state.fault = None;
    anchor
        .rewind_in_place(&mut state, &anchor.canonical_bytes().unwrap())
        .unwrap();
    assert!(state.owner.is_none());
    assert_eq!(Image::read(&state), baseline);
}

#[test]
fn dropping_anchor_does_not_change_native_values_or_owner() {
    let state = specimen(true);
    let before = Image::read(&state);
    let anchor = state.c1_capture_anchor().unwrap();
    assert_eq!(Arc::strong_count(state.owner.as_ref().unwrap()), 2);
    drop(anchor);
    assert_eq!(Arc::strong_count(state.owner.as_ref().unwrap()), 1);
    assert_eq!(Image::read(&state), before);
}

#[test]
fn canonical_empty_value_has_a_fixed_encoding() {
    let state = LiveFieldProvenance::default();
    let anchor = state.c1_capture_anchor().unwrap();
    let mut expected = b"polaris.c1.live-provenance.v1\0".to_vec();
    // pending, owner, origin, expected, latest, fault; sequence; in_flight.
    expected.extend_from_slice(&[0; 6]);
    expected.extend_from_slice(&0_u64.to_le_bytes());
    expected.push(0);
    assert_eq!(anchor.canonical_bytes().unwrap(), expected);
}

#[test]
fn canonical_status_reason_and_history_are_not_collapsed() {
    let mut state = specimen(false);
    let statuses = [
        None,
        Some(FieldProvenanceStatus::Missing),
        Some(FieldProvenanceStatus::Unbound),
        Some(FieldProvenanceStatus::Unsupported("x")),
        Some(FieldProvenanceStatus::Invalid("x")),
        Some(FieldProvenanceStatus::UntrackedChange("x")),
        Some(FieldProvenanceStatus::UntrackedChange("y")),
        Some(FieldProvenanceStatus::Current),
    ];
    let mut encodings = Vec::new();
    for status in statuses {
        state.fault = status;
        let bytes = Image::read(&state).bytes().unwrap();
        assert!(!encodings.contains(&bytes));
        encodings.push(bytes);
    }
    let before = Image::read(&state).bytes().unwrap();
    state.sequence += 1;
    assert_ne!(Image::read(&state).bytes().unwrap(), before);
}

#[test]
fn prepared_rewind_changes_values_only_at_commit() {
    let mut state = specimen(true);
    let original = Image::read(&state);
    let anchor = state.c1_capture_anchor().unwrap();
    let section = anchor.canonical_bytes().unwrap();
    state.sequence = 95;
    let bound = anchor.prepare_rewind(&mut state, &section).unwrap();
    bound.commit();
    assert_eq!(Image::read(&state), original);
    assert!(Arc::ptr_eq(state.owner.as_ref().unwrap(), anchor.marker.as_ref().unwrap()));
    assert_eq!(Arc::strong_count(state.owner.as_ref().unwrap()), 2);
}

#[test]
fn dropped_provenance_binding_preserves_current_values_and_marker() {
    let mut state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    state.sequence = 95;
    let before = Image::read(&state);
    let section = anchor.canonical_bytes().unwrap();
    drop(anchor.prepare_rewind(&mut state, &section).unwrap());
    assert_eq!(Image::read(&state), before);
    assert!(Arc::ptr_eq(state.owner.as_ref().unwrap(), anchor.marker.as_ref().unwrap()));
}

#[test]
fn foreign_provenance_binding_fails_without_mutation() {
    let state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    let mut foreign = specimen(true);
    let before = Image::read(&foreign);
    assert!(matches!(anchor.prepare_rewind(&mut foreign, &anchor.canonical_bytes().unwrap()),
                     Err(C1ReplayError::MarkerChanged)));
    assert_eq!(Image::read(&foreign), before);
}

#[test]
fn unbound_provenance_is_restored_as_values_without_minting_an_owner() {
    let mut state = specimen(false);
    let original = Image::read(&state);
    let anchor = state.c1_capture_anchor().unwrap();
    state.sequence = 95;
    state.fault = None;
    anchor.prepare_rewind(&mut state, &anchor.canonical_bytes().unwrap()).unwrap().commit();
    assert_eq!(Image::read(&state), original);
    assert!(state.owner.is_none());
    // This component test does not authenticate a None/None native object.
    // The retained Organism wrapper is responsible for selecting that slot.
}

// L: synthetic native-slot values only; NOT_RUN, no owner mint or birth.
#[test]
fn live_provenance_checks_each_quiescent_value_and_real_rewind_recovers() {
    let changes: [fn(&mut LiveFieldProvenance); 5] = [
        |s| s.origin = None,
        |s| s.expected = Some(RuntimeFieldRuleBinding([9; 32])),
        |s| s.latest = None,
        |s| s.fault = Some(FieldProvenanceStatus::Invalid("different fault")),
        |s| s.sequence += 1,
    ];
    for change in changes {
        let mut state = specimen(true);
        let anchor = state.c1_capture_anchor().unwrap();
        let retained = anchor.canonical_bytes().unwrap();
        assert_eq!(anchor.matches_declared_values(&state), Ok(()));
        change(&mut state);
        let changed = Image::read(&state);
        assert_eq!(anchor.canonical_bytes().unwrap(), retained);
        assert_eq!(anchor.matches_declared_values(&state), Err(C1ReplayError::BaselineMismatch));
        assert_eq!(Image::read(&state), changed);
        anchor.prepare_rewind(&mut state, &retained).unwrap().commit();
        assert_eq!(anchor.matches_declared_values(&state), Ok(()));
        assert_eq!(Arc::strong_count(state.owner.as_ref().unwrap()), 2);
    }
}

#[test]
fn live_provenance_checks_marker_identity_and_strong_and_weak_aliases() {
    let state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    let foreign = specimen(true);
    assert_eq!(Image::read(&state), Image::read(&foreign));
    assert_eq!(anchor.matches_declared_values(&foreign), Err(C1ReplayError::MarkerChanged));
    assert_eq!(anchor.matches_declared_values(&specimen(false)), Err(C1ReplayError::MarkerChanged));
    let strong = Arc::clone(state.owner.as_ref().unwrap());
    assert_eq!(anchor.matches_declared_values(&state), Err(C1ReplayError::MarkerAliased));
    drop(strong);
    let weak = Arc::downgrade(state.owner.as_ref().unwrap());
    assert_eq!(anchor.matches_declared_values(&state), Err(C1ReplayError::MarkerAliased));
    drop(weak);
    // This pure leaf can retry; sticky failure belongs to the common H guard.
    assert_eq!(anchor.matches_declared_values(&state), Ok(()));
    assert_eq!(Arc::strong_count(state.owner.as_ref().unwrap()), 2);
    assert_eq!(Arc::weak_count(state.owner.as_ref().unwrap()), 0);
}

#[test]
fn live_provenance_quiescence_and_absent_marker_limits_are_explicit() {
    let mut state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    state.pending_first_birth = true;
    assert_eq!(anchor.matches_declared_values(&state), Err(C1ReplayError::PendingBirth));
    assert!(state.pending_first_birth);
    state.pending_first_birth = false;
    state.in_flight = Some(94);
    assert_eq!(anchor.matches_declared_values(&state), Err(C1ReplayError::InFlight));
    assert_eq!(state.in_flight, Some(94));
    state.in_flight = None;
    state.fault = Some(FieldProvenanceStatus::UntrackedChange("other reason"));
    assert_eq!(anchor.matches_declared_values(&state), Err(C1ReplayError::BaselineMismatch));
    let absent = specimen(false);
    let absent_anchor = absent.c1_capture_anchor().unwrap();
    // Equal None markers in different objects are only a value equivalence.
    assert_eq!(absent_anchor.matches_declared_values(&specimen(false)), Ok(()));
    assert_eq!(absent_anchor.matches_declared_values(&specimen(true)), Err(C1ReplayError::MarkerChanged));
}

// Current provenance definitions NOT_RUN. Existing synthetic Arc specimens only;
// parity with the old encoder is additional to independent tag/sequence checks.
#[test]
fn current_provenance_streams_changed_sequence_all_kind_and_status_tags() {
    let mut live = specimen(true); let anchor = live.c1_capture_anchor().unwrap();
    let saved = anchor.canonical_bytes().unwrap(); live.origin = None; live.expected = None;
    for (kind, code) in [(FieldTransitionKind::NativeForward, 1), (FieldTransitionKind::NativeWarmup, 2),
        (FieldTransitionKind::NativeGated, 3), (FieldTransitionKind::MagnitudeRepair, 4),
        (FieldTransitionKind::RuleProposal, 5), (FieldTransitionKind::EngineeringApply, 6)] {
        live.latest = Some(FieldTransitionRecord { kind, before: RuntimeFieldRuleBinding([7; 32]),
            after: RuntimeFieldRuleBinding([8; 32]), retention: RetentionEvidence::NotAssessed });
        for (fault, tag) in [(None, 0), (Some(FieldProvenanceStatus::Missing), 1),
            (Some(FieldProvenanceStatus::Unbound), 2), (Some(FieldProvenanceStatus::Unsupported("α")), 3),
            (Some(FieldProvenanceStatus::Invalid("bad")), 4),
            (Some(FieldProvenanceStatus::UntrackedChange("changed")), 5), (Some(FieldProvenanceStatus::Current), 6)] {
            live.sequence = 95; live.fault = fault;
            let before = Image::read(&live); let length = anchor.current_image_bytes(&live).unwrap();
            let mut output = vec![0xaa; length];
            for _ in 0..2 {
                anchor.current_image_into(&live, &mut output).unwrap();
                let prefix = b"polaris.c1.live-provenance.v1\0".len();
                assert_eq!(&output[..prefix], b"polaris.c1.live-provenance.v1\0");
                assert_eq!(output[prefix + 4], 1); assert_eq!(output[prefix + 5], code);
                let status = prefix + 4 + 67;
                assert_eq!(output[status], u8::from(tag != 0));
                if tag != 0 { assert_eq!(output[status + 1], tag); }
                assert_eq!(&output[length - 9..length - 1], &95u64.to_le_bytes());
                assert_eq!(output[length - 1], 0);
                assert_eq!(output, before.bytes().unwrap()); assert_ne!(output, saved);
                assert_eq!(Image::read(&live), before); assert_eq!(anchor.canonical_bytes().unwrap(), saved);
            }
        }
    }
}
#[test]
fn current_provenance_rejects_lengths_aliases_and_unclosed_values_before_write() {
    let mut live = specimen(true); let anchor = live.c1_capture_anchor().unwrap();
    let length = anchor.current_image_bytes(&live).unwrap();
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(anchor.current_image_into(&live, &mut output), Err(C1ReplayError::SectionMismatch));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0x5a; length];
    let extra = Arc::clone(live.owner.as_ref().unwrap());
    assert_eq!(anchor.current_image_into(&live, &mut output), Err(C1ReplayError::MarkerAliased)); drop(extra);
    let weak = Arc::downgrade(live.owner.as_ref().unwrap());
    assert_eq!(anchor.current_image_into(&live, &mut output), Err(C1ReplayError::MarkerAliased)); drop(weak);
    live.pending_first_birth = true;
    assert_eq!(anchor.current_image_into(&live, &mut output), Err(C1ReplayError::PendingBirth)); live.pending_first_birth = false;
    live.in_flight = Some(95);
    assert_eq!(anchor.current_image_into(&live, &mut output), Err(C1ReplayError::InFlight)); live.in_flight = None;
    let foreign = specimen(true);
    assert_eq!(anchor.current_image_into(&foreign, &mut output), Err(C1ReplayError::MarkerChanged));
    assert!(output.iter().all(|&byte| byte == 0x5a));
    assert_eq!(Arc::strong_count(live.owner.as_ref().unwrap()), 2);
    assert!(anchor.current_image_bytes(&live).is_ok()); // Leaf retries do not certify the common sticky guard.
}
#[test]
fn current_provenance_none_marker_exports_values_without_slot_identity_claim() {
    let live = specimen(false); let anchor = live.c1_capture_anchor().unwrap();
    let mut other = specimen(false); other.sequence = 94; other.latest = None; other.origin = None;
    let mut output = vec![0; anchor.current_image_bytes(&other).unwrap()];
    anchor.current_image_into(&other, &mut output).unwrap();
    assert_eq!(output, Image::read(&other).bytes().unwrap());
    assert_ne!(output, anchor.canonical_bytes().unwrap());
    assert!(live.owner.is_none() && other.owner.is_none());
    // None/None deliberately does not prove these are the same native slot.
}

// Saved-image comparison definitions below are PREPARED_UNEXECUTED.
// They use synthetic value projections and do not exercise Organism or a native cycle.
#[test]
fn saved_compare_matches_old_wire_across_kinds_statuses_and_optional_values() {
    let kinds = [
        FieldTransitionKind::NativeForward, FieldTransitionKind::NativeWarmup,
        FieldTransitionKind::NativeGated, FieldTransitionKind::MagnitudeRepair,
        FieldTransitionKind::RuleProposal, FieldTransitionKind::EngineeringApply,
    ];
    let faults = [
        None, Some(FieldProvenanceStatus::Missing), Some(FieldProvenanceStatus::Unbound),
        Some(FieldProvenanceStatus::Unsupported("α")),
        Some(FieldProvenanceStatus::Invalid("bad")),
        Some(FieldProvenanceStatus::UntrackedChange("changed")),
        Some(FieldProvenanceStatus::Current),
    ];
    for (kind_index, kind) in kinds.into_iter().enumerate() {
        for (fault_index, fault) in faults.into_iter().enumerate() {
            let mut image = Image::read(&specimen(false));
            image.pending_first_birth = kind_index % 2 == 0;
            image.owner_present = fault_index % 2 == 0;
            image.origin = if kind_index % 2 == 0 { None } else { Some(RuntimeFieldRuleBinding([7; 32])) };
            image.expected = if fault_index % 2 == 0 { None } else { Some(RuntimeFieldRuleBinding([8; 32])) };
            image.latest = Some(FieldTransitionRecord {
                kind, before: RuntimeFieldRuleBinding([9; 32]),
                after: RuntimeFieldRuleBinding([10; 32]), retention: RetentionEvidence::NotAssessed,
            });
            image.fault = fault;
            image.sequence = (kind_index * faults.len() + fault_index) as u64;
            image.in_flight = if fault_index % 2 == 0 { None } else { Some(94) };
            let old_wire = image.bytes().unwrap();
            assert_eq!(match_saved_image(image, &old_wire), Ok(()));
            image.latest = None;
            assert_eq!(match_saved_image(image, &image.bytes().unwrap()), Ok(()));
        }
    }
}

#[test]
fn saved_compare_accepts_independent_utf8_golden_and_rejects_each_byte_flip() {
    let image = Image {
        pending_first_birth: true, owner_present: false, origin: None, expected: None,
        latest: None, fault: Some(FieldProvenanceStatus::Unsupported("α")),
        sequence: u64::MAX, in_flight: Some(94),
    };
    // Independent literal wire; no emitter or Image::bytes constructs this golden.
    let mut golden = b"polaris.c1.live-provenance.v1\0".to_vec();
    golden.extend_from_slice(&[1, 0, 0, 0, 0, 1, 3, 2, 0, 0, 0, 0xce, 0xb1]);
    golden.extend_from_slice(&[0xff; 8]);
    golden.extend_from_slice(&[1, 94, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(image.bytes().unwrap(), golden);
    assert_eq!(match_saved_image(image, &golden), Ok(()));
    for offset in 0..golden.len() {
        let mut changed = golden.clone();
        changed[offset] ^= 1;
        assert_eq!(match_saved_image(image, &changed), Err(C1ReplayError::SectionMismatch));
    }
}

#[test]
fn saved_compare_rejects_empty_truncated_and_trailing_sections_without_state_change() {
    let image = Image::read(&specimen(false));
    let retained = image.bytes().unwrap();
    let before = image;
    assert_eq!(match_saved_image(image, &[]), Err(C1ReplayError::SectionMismatch));
    assert_eq!(match_saved_image(image, &retained[..retained.len() - 1]), Err(C1ReplayError::SectionMismatch));
    let mut trailing = retained.clone();
    trailing.push(0);
    assert_eq!(match_saved_image(image, &trailing), Err(C1ReplayError::SectionMismatch));
    assert_eq!(image, before);
    assert_eq!(retained, image.bytes().unwrap());
    assert_eq!(match_saved_image(image, &retained), Ok(()));
}

#[test]
fn saved_compare_precedes_each_prepare_target_guard_and_preserves_marker() {
    fn check(anchor: &C1ReplayAnchor, target: &mut LiveFieldProvenance,
        wrong: &[u8], correct: &[u8], expected: C1ReplayError)
    {
        let before = Image::read(target);
        let marker = target.owner.as_ref().map(Arc::as_ptr);
        let strong = target.owner.as_ref().map(Arc::strong_count);
        let weak = target.owner.as_ref().map(Arc::weak_count);
        assert!(matches!(anchor.prepare_rewind(target, wrong), Err(C1ReplayError::SectionMismatch)));
        assert!(matches!(anchor.prepare_rewind(target, correct), Err(actual) if actual == expected));
        assert_eq!(Image::read(target), before);
        assert_eq!(target.owner.as_ref().map(Arc::as_ptr), marker);
        assert_eq!(target.owner.as_ref().map(Arc::strong_count), strong);
        assert_eq!(target.owner.as_ref().map(Arc::weak_count), weak);
    }

    let mut state = specimen(true);
    let anchor = state.c1_capture_anchor().unwrap();
    let correct = anchor.canonical_bytes().unwrap();
    let mut wrong = correct.clone();
    wrong[0] ^= 1;
    state.pending_first_birth = true;
    check(&anchor, &mut state, &wrong, &correct, C1ReplayError::PendingBirth);
    state.pending_first_birth = false;
    state.in_flight = Some(95);
    check(&anchor, &mut state, &wrong, &correct, C1ReplayError::InFlight);
    state.in_flight = None;
    let mut foreign = specimen(true);
    check(&anchor, &mut foreign, &wrong, &correct, C1ReplayError::MarkerChanged);
    let mut absent = specimen(false);
    check(&anchor, &mut absent, &wrong, &correct, C1ReplayError::MarkerChanged);
    let strong_alias = Arc::clone(state.owner.as_ref().unwrap());
    check(&anchor, &mut state, &wrong, &correct, C1ReplayError::MarkerAliased);
    drop(strong_alias);
    let weak_alias = Arc::downgrade(state.owner.as_ref().unwrap());
    check(&anchor, &mut state, &wrong, &correct, C1ReplayError::MarkerAliased);
    drop(weak_alias);
    let unchanged = Image::read(&state);
    drop(anchor.prepare_rewind(&mut state, &correct).unwrap());
    assert_eq!(Image::read(&state), unchanged);
}

#[test]
fn saved_count_and_comparator_bounds_are_checked_without_large_buffers() {
    let mut exact = CurrentCount { bytes: CURRENT_IMAGE_LIMIT - 1 };
    assert_eq!(exact.put(&[0]), Ok(()));
    assert_eq!(exact.bytes, CURRENT_IMAGE_LIMIT);
    assert_eq!(exact.put(&[0]), Err(C1ReplayError::ImageTooLarge));
    let mut overflow = CurrentCount { bytes: usize::MAX };
    assert_eq!(overflow.put(&[0]), Err(C1ReplayError::ImageTooLarge));
    let mut cursor_overflow = SavedCompare { expected: &[0], cursor: usize::MAX };
    assert_eq!(cursor_overflow.put(&[0]), Err(C1ReplayError::ImageTooLarge));
    assert_eq!(cursor_overflow.cursor, usize::MAX);
    let mut short = SavedCompare { expected: &[0], cursor: 1 };
    assert_eq!(short.put(&[0]), Err(C1ReplayError::SectionMismatch));
    assert_eq!(short.cursor, 1);
    let mut different = SavedCompare { expected: &[0], cursor: 0 };
    assert_eq!(different.put(&[1]), Err(C1ReplayError::SectionMismatch));
    assert_eq!(different.cursor, 0);
}
