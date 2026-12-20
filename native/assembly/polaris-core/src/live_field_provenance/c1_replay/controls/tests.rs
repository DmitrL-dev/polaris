//! Prepared synthetic definitions only: no Organism, C1 run, or native test result.
use super::*;

fn specimen(bound: bool) -> LiveFieldProvenance {
    LiveFieldProvenance {
        pending_first_birth: false,
        owner: if bound { Some(Arc::new(())) } else { None },
        origin: Some(RuntimeFieldRuleBinding([1; 32])),
        expected: Some(RuntimeFieldRuleBinding([2; 32])),
        latest: Some(FieldTransitionRecord {
            kind: FieldTransitionKind::NativeForward,
            before: RuntimeFieldRuleBinding([1; 32]),
            after: RuntimeFieldRuleBinding([2; 32]),
            retention: RetentionEvidence::NotAssessed,
        }),
        fault: Some(FieldProvenanceStatus::UntrackedChange("α")),
        sequence: 93,
        in_flight: None,
    }
}

fn word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn fault_tag(bytes: &[u8]) -> Option<u8> {
    let mut p = b"polaris.c1.live-provenance.v1\0".len() + 2;
    for _ in 0..2 {
        let present = bytes[p] != 0;
        p += 1 + if present { 32 } else { 0 };
    }
    let latest = bytes[p] != 0;
    p += 1 + if latest { 1 + 32 + 32 + 1 } else { 0 };
    if bytes[p] == 0 { None } else { Some(bytes[p + 1]) }
}

#[test]
fn bound_owner_header_values_counts_identities_and_repeated_boundaries() {
    let mut live = specimen(true);
    let anchor = live.c1_capture_anchor().unwrap();
    let saved = anchor.canonical_bytes().unwrap();
    for cycle in [93, 94, 95] {
        if cycle == 94 { live.sequence = 94; live.expected = None; }
        if cycle == 95 { live.fault = Some(FieldProvenanceStatus::Invalid("late")); }
        let before = Image::read(&live);
        let strong = Arc::strong_count(live.owner.as_ref().unwrap());
        let weak = Arc::weak_count(live.owner.as_ref().unwrap());
        let sizes = anchor.current_control_sizes(&live, cycle).unwrap();
        let mut bytes = vec![0xaa; sizes.bytes];
        let mut identities = [usize::MAX; 4];
        let frame = anchor.current_control_frame(&live, cycle, &mut bytes, &mut identities).unwrap();
        assert_eq!(&frame.bytes[..8], b"C1PVC001");
        assert_eq!(word(frame.bytes, 8), 3);
        assert_eq!(word(frame.bytes, 16), cycle as u64);
        assert_eq!(word(frame.bytes, 24), saved.len() as u64);
        assert_eq!(word(frame.bytes, 32), before.bytes().unwrap().len() as u64);
        assert_eq!(word(frame.bytes, 40), 15);
        assert_eq!([word(frame.bytes, 48), word(frame.bytes, 56),
            word(frame.bytes, 64), word(frame.bytes, 72)],
            [strong as u64, weak as u64, strong as u64, weak as u64]);
        assert_eq!(frame.saved_image, saved);
        assert_eq!(frame.live_image, before.bytes().unwrap());
        assert_eq!(frame.identities[0], Arc::as_ptr(anchor.marker.as_ref().unwrap()) as usize);
        assert_eq!(frame.identities[1], Arc::as_ptr(live.owner.as_ref().unwrap()) as usize);
        let saved_reason = match anchor.image.fault {
            Some(FieldProvenanceStatus::UntrackedChange(text)) => {
                assert_eq!(text, "α"); text
            }
            _ => panic!("unexpected saved status"),
        };
        let live_reason = match (cycle, live.fault) {
            (93 | 94, Some(FieldProvenanceStatus::UntrackedChange(text))) => {
                assert_eq!(text, "α"); text
            }
            (95, Some(FieldProvenanceStatus::Invalid(text))) => {
                assert_eq!(text, "late"); text
            }
            _ => panic!("unexpected live status"),
        };
        assert_eq!(frame.identities[2], saved_reason.as_ptr() as usize);
        assert_eq!(frame.identities[3], live_reason.as_ptr() as usize);
        let once = frame.bytes.to_vec();
        let once_ids = frame.identities.to_vec();
        drop(frame);
        anchor.current_control_frame(&live, cycle, &mut bytes, &mut identities).unwrap();
        assert_eq!(bytes, once);
        assert_eq!(identities.as_slice(), once_ids.as_slice());
        assert_eq!(Image::read(&live), before);
        assert_eq!(Arc::strong_count(live.owner.as_ref().unwrap()), strong);
        assert_eq!(Arc::weak_count(live.owner.as_ref().unwrap()), weak);
        assert_eq!(anchor.canonical_bytes().unwrap(), saved);
    }
}

#[test]
fn six_transition_kinds_and_every_status_tag_keep_reason_bytes_and_pointers() {
    let kinds = [FieldTransitionKind::NativeForward, FieldTransitionKind::NativeWarmup,
        FieldTransitionKind::NativeGated, FieldTransitionKind::MagnitudeRepair,
        FieldTransitionKind::RuleProposal, FieldTransitionKind::EngineeringApply];
    for (index, kind) in kinds.into_iter().enumerate() {
        let mut live = specimen(false);
        live.latest.as_mut().unwrap().kind = kind;
        let anchor = live.c1_capture_anchor().unwrap();
        let sizes = anchor.current_control_sizes(&live, 93).unwrap();
        let mut bytes = vec![0; sizes.bytes]; let mut identities = [0; 4];
        let frame = anchor.current_control_frame(&live, 93, &mut bytes, &mut identities).unwrap();
        assert_eq!(frame.saved_image, Image::read(&live).bytes().unwrap());
        assert_eq!(frame.live_image, frame.saved_image);
        assert_eq!(frame.saved_image[b"polaris.c1.live-provenance.v1\0".len() + 2 + 33 + 33 + 1], (index + 1) as u8);
    }
    let empty = "";
    let greek = "α";
    let fault = "fault";
    let statuses = [
        (None, None, None),
        (Some(FieldProvenanceStatus::Missing), Some(1), None),
        (Some(FieldProvenanceStatus::Unbound), Some(2), None),
        (Some(FieldProvenanceStatus::Unsupported(empty)), Some(3), Some(empty)),
        (Some(FieldProvenanceStatus::Invalid(greek)), Some(4), Some(greek)),
        (Some(FieldProvenanceStatus::UntrackedChange(fault)), Some(5), Some(fault)),
        (Some(FieldProvenanceStatus::Current), Some(6), None),
    ];
    for (status, expected_tag, expected_reason) in statuses {
        let mut live = specimen(false);
        live.fault = status;
        let anchor = live.c1_capture_anchor().unwrap();
        live.sequence = 94;
        let sizes = anchor.current_control_sizes(&live, 94).unwrap();
        let mut bytes = vec![0; sizes.bytes]; let mut identities = [usize::MAX; 4];
        let frame = anchor.current_control_frame(&live, 94, &mut bytes, &mut identities).unwrap();
        assert_eq!(fault_tag(frame.saved_image), expected_tag);
        assert_eq!(fault_tag(frame.live_image), expected_tag);
        assert_eq!(frame.saved_image, anchor.canonical_bytes().unwrap());
        assert_eq!(frame.live_image, Image::read(&live).bytes().unwrap());
        let reason_ptr = expected_reason.map_or(0, |text: &str| text.as_ptr() as usize);
        assert_eq!(frame.identities[2], reason_ptr);
        assert_eq!(frame.identities[3], reason_ptr);
        let saved_reason_bit = if expected_reason.is_some() { 4 } else { 0 };
        let live_reason_bit = if expected_reason.is_some() { 8 } else { 0 };
        assert_eq!(word(frame.bytes, 40) & 4, saved_reason_bit);
        assert_eq!(word(frame.bytes, 40) & 8, live_reason_bit);
        assert_eq!(word(frame.bytes, 40), saved_reason_bit | live_reason_bit);
    }
}

#[test]
fn exact_output_lengths_and_wrong_cycles_reject_without_touching_sentinels() {
    let live = specimen(true); let anchor = live.c1_capture_anchor().unwrap();
    let sizes = anchor.current_control_sizes(&live, 93).unwrap();
    for cycle in [92, 96] {
        assert!(matches!(anchor.current_control_sizes(&live, cycle), Err(C1ProvenanceControlError::Cycle)));
        let mut output = vec![0xa5; sizes.bytes]; let mut ids = [7usize; 4];
        assert!(matches!(anchor.current_control_frame(&live, cycle, &mut output, &mut ids), Err(C1ProvenanceControlError::Cycle)));
        assert!(output.iter().all(|byte| *byte == 0xa5)); assert_eq!(ids, [7; 4]);
    }
    for output_len in [sizes.bytes - 1, sizes.bytes + 1] {
        let mut output = vec![0xa5; output_len]; let mut ids = [7usize; 4];
        assert!(matches!(anchor.current_control_frame(&live, 93, &mut output, &mut ids), Err(C1ProvenanceControlError::LengthMismatch)));
        assert!(output.iter().all(|byte| *byte == 0xa5)); assert_eq!(ids, [7; 4]);
    }
    for id_len in [3, 5] {
        let mut output = vec![0xa5; sizes.bytes]; let mut ids = vec![7usize; id_len];
        assert!(matches!(anchor.current_control_frame(&live, 93, &mut output, &mut ids), Err(C1ProvenanceControlError::LengthMismatch)));
        assert!(output.iter().all(|byte| *byte == 0xa5)); assert!(ids.iter().all(|id| *id == 7));
    }
}

#[test]
fn guard_and_saved_image_failures_precede_output_and_preserve_native_slot() {
    fn rejected(anchor: &C1ReplayAnchor, target: &LiveFieldProvenance, cycle: usize,
        valid_sizes: C1ProvenanceControlSizes, expected: C1ReplayError)
    {
        let before = Image::read(target);
        let ptr = target.owner.as_ref().map(Arc::as_ptr);
        let strong = target.owner.as_ref().map(Arc::strong_count);
        let weak = target.owner.as_ref().map(Arc::weak_count);
        let anchor_image = anchor.image;
        let marker_ptr = anchor.marker.as_ref().map(Arc::as_ptr);
        let marker_strong = anchor.marker.as_ref().map(Arc::strong_count);
        let marker_weak = anchor.marker.as_ref().map(Arc::weak_count);
        let mut bytes = vec![0xa5u8; valid_sizes.bytes];
        let mut ids = vec![7usize; valid_sizes.identity_words];
        assert!(matches!(anchor.current_control_frame(target, cycle, &mut bytes, &mut ids),
            Err(C1ProvenanceControlError::Replay(actual)) if actual == expected));
        assert!(bytes.iter().all(|byte| *byte == 0xa5));
        assert!(ids.iter().all(|word| *word == 7));
        assert_eq!(Image::read(target), before);
        assert_eq!(target.owner.as_ref().map(Arc::as_ptr), ptr);
        assert_eq!(target.owner.as_ref().map(Arc::strong_count), strong);
        assert_eq!(target.owner.as_ref().map(Arc::weak_count), weak);
        assert_eq!(anchor.image, anchor_image);
        assert_eq!(anchor.marker.as_ref().map(Arc::as_ptr), marker_ptr);
        assert_eq!(anchor.marker.as_ref().map(Arc::strong_count), marker_strong);
        assert_eq!(anchor.marker.as_ref().map(Arc::weak_count), marker_weak);
    }
    let mut live = specimen(true); let mut anchor = live.c1_capture_anchor().unwrap();
    // Sizes come from the valid C93 baseline. Identity mutations and scalar
    // drift do not change image lengths; guard failures precede length checks.
    let valid93 = anchor.current_control_sizes(&live, 93).unwrap();
    let valid94 = anchor.current_control_sizes(&live, 94).unwrap();
    live.pending_first_birth = true; rejected(&anchor, &live, 94, valid94, C1ReplayError::PendingBirth);
    live.pending_first_birth = false; live.in_flight = Some(94);
    rejected(&anchor, &live, 94, valid94, C1ReplayError::InFlight); live.in_flight = None;
    let foreign = specimen(true);
    assert_eq!(Image::read(&foreign), anchor.image);
    rejected(&anchor, &foreign, 94, valid94, C1ReplayError::MarkerChanged);
    let mut absent = specimen(true);
    assert_eq!(Image::read(&absent), anchor.image);
    absent.owner = None;
    // Only owner identity/presence changed; the saved baseline lane length is unchanged.
    rejected(&anchor, &absent, 94, valid94, C1ReplayError::MarkerChanged);
    let strong_alias = Arc::clone(live.owner.as_ref().unwrap());
    rejected(&anchor, &live, 94, valid94, C1ReplayError::MarkerAliased); drop(strong_alias);
    let weak_alias = Arc::downgrade(live.owner.as_ref().unwrap());
    rejected(&anchor, &live, 94, valid94, C1ReplayError::MarkerAliased); drop(weak_alias);
    anchor.image.pending_first_birth = true;
    rejected(&anchor, &live, 94, valid94, C1ReplayError::PendingBirth);
    anchor.image.pending_first_birth = false; anchor.image.in_flight = Some(93);
    rejected(&anchor, &live, 94, valid94, C1ReplayError::InFlight);
    anchor.image.in_flight = None; anchor.image.owner_present = false;
    rejected(&anchor, &live, 94, valid94, C1ReplayError::BaselineMismatch);
    anchor.image.owner_present = true; live.sequence = 94;
    rejected(&anchor, &live, 93, valid93, C1ReplayError::BaselineMismatch);
}

#[test]
fn none_owner_is_only_value_equivalence_and_live_drift_is_independent() {
    let original = specimen(false); let anchor = original.c1_capture_anchor().unwrap();
    let mut other = specimen(false);
    let sizes = anchor.current_control_sizes(&other, 93).unwrap();
    let mut bytes = vec![0; sizes.bytes]; let mut ids = [usize::MAX; 4];
    let frame = anchor.current_control_frame(&other, 93, &mut bytes, &mut ids).unwrap();
    assert_eq!(&frame.identities[..2], &[0, 0]);
    assert_eq!([word(frame.bytes, 48), word(frame.bytes, 56), word(frame.bytes, 64), word(frame.bytes, 72)], [0; 4]);
    assert_eq!(frame.saved_image, frame.live_image);
    assert!(original.owner.is_none() && other.owner.is_none());
    // Two different None slots pass this leaf; only Retained chooses the native slot.
    other.sequence = 94; other.fault = Some(FieldProvenanceStatus::Current);
    let sizes = anchor.current_control_sizes(&other, 94).unwrap();
    let mut bytes = vec![0; sizes.bytes]; let mut ids = [usize::MAX; 4];
    let frame = anchor.current_control_frame(&other, 94, &mut bytes, &mut ids).unwrap();
    assert_eq!(&frame.identities[..2], &[0, 0]);
    assert_eq!(word(frame.bytes, 40), 4);
    let saved_reason = match anchor.image.fault {
        Some(FieldProvenanceStatus::UntrackedChange(text)) => {
            assert_eq!(text, "α"); text
        }
        _ => panic!("unexpected saved status"),
    };
    assert_eq!(frame.identities[2], saved_reason.as_ptr() as usize);
    assert_eq!(frame.identities[3], 0);
    assert_ne!(frame.saved_image, frame.live_image);
    assert_eq!(fault_tag(frame.live_image), Some(6));
}

#[test]
fn aggregate_limit_and_overflow_are_checked_without_large_allocations() {
    let overhead = HEADER_BYTES + IDENTITY_WORDS * std::mem::size_of::<usize>();
    let exact = layout(LIMIT - overhead, 0).unwrap();
    assert_eq!(exact.bytes + IDENTITY_WORDS * std::mem::size_of::<usize>(), LIMIT);
    assert_eq!(layout(LIMIT - overhead + 1, 0), Err(C1ProvenanceControlError::Budget));
    assert_eq!(layout(usize::MAX, 1), Err(C1ProvenanceControlError::Overflow));
}
