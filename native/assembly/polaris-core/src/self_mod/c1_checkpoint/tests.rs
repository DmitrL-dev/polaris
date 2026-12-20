//! One prospective qualification fixture, NOT_RUN. No Organism/cell is created.
//! One Instant::now below supplies a native anchor before any C93 capture; all
//! later timestamps are checked arithmetic from that value. No clock is sampled
//! inside a suffix, copier, encoder or oracle. Native execution needs permission.
use super::*;
use std::time::Duration;

fn text(s: &str) -> String {
    let mut result = String::with_capacity(s.len() + 13);
    result.push_str(s);
    result
}
fn fixture(anchor: Instant) -> Box<SelfMod> {
    let before = anchor.checked_sub(Duration::from_nanos(7)).unwrap();
    let after = anchor.checked_add(Duration::new(2, 11)).unwrap();
    let proposals = [Modification::None,
        Modification::PlasticityBurst { factor: f32::from_bits(0x7fc1_2345) },
        Modification::ResetGateBias,
        Modification::PruneWeakDirection { dir_index: 7 },
        Modification::AdjustMyelinThreshold { new_threshold: -0.0 },
        Modification::ApplyPrimitive { primitive_name: text("remember") }];
    let mut history = Vec::with_capacity(11);
    for (i, proposal) in proposals.into_iter().enumerate() {
        history.push(ModificationRecord { cycle: 11 + i, proposal,
            status: match i % 3 { 0 => ModificationStatus::Applied,
                1 => ModificationStatus::Rejected, _ => ModificationStatus::Reverted },
            timestamp: match i % 3 { 0 => anchor, 1 => before, _ => after } });
    }
    Box::new(SelfMod { history, cooldown: 100, last_mod_cycle: 0,
        pain_threshold: 20, negative_streak: 0, whiteboard_mode: true })
}
fn capacities(value: &SelfMod) -> Vec<usize> {
    let mut result = vec![value.history.capacity()];
    for record in &value.history {
        if let Modification::ApplyPrimitive { primitive_name } = &record.proposal {
            result.push(primitive_name.capacity());
        }
    }
    result
}
// Independent native-value oracle. Derived Clone retains values; capacities
// were sampled from the original before Clone. No production codec/comparator.
fn oracle(value: &SelfMod, expected: &SelfMod, caps: &[usize]) -> bool {
    if capacities(value) != caps || value.history.len() != expected.history.len()
        || value.cooldown != expected.cooldown || value.last_mod_cycle != expected.last_mod_cycle
        || value.pain_threshold != expected.pain_threshold || value.negative_streak != expected.negative_streak
        || value.whiteboard_mode != expected.whiteboard_mode { return false; }
    for (a, b) in value.history.iter().zip(&expected.history) {
        if (a.cycle, &a.status, a.timestamp) != (b.cycle, &b.status, b.timestamp) { return false; }
        let equal = match (&a.proposal, &b.proposal) {
            (Modification::None, Modification::None) | (Modification::ResetGateBias, Modification::ResetGateBias) => true,
            (Modification::PlasticityBurst { factor: a }, Modification::PlasticityBurst { factor: b }) => a.to_bits() == b.to_bits(),
            (Modification::PruneWeakDirection { dir_index: a }, Modification::PruneWeakDirection { dir_index: b }) => a == b,
            (Modification::AdjustMyelinThreshold { new_threshold: a }, Modification::AdjustMyelinThreshold { new_threshold: b }) => a.to_bits() == b.to_bits(),
            (Modification::ApplyPrimitive { primitive_name: a }, Modification::ApplyPrimitive { primitive_name: b }) => a.as_bytes() == b.as_bytes(),
            _ => false,
        };
        if !equal { return false; }
    }
    true
}
fn image(cp: &C1SelfModCheckpoint) -> Vec<u8> {
    let mut result = vec![0; cp.image_bytes().unwrap()];
    cp.canonical_bytes(&mut result).unwrap();
    result
}
fn restore(cp: &C1SelfModCheckpoint, live: &mut SelfMod, bytes: &[u8], grant: usize) {
    cp.prepare_restore(bytes, grant).unwrap().bind_to(live, 95).unwrap().commit().unwrap();
}

#[test]
fn selfmod_history_roundtrip_qualification() {
    let anchor = Instant::now(); // Exactly one fixture prelude clock read.
    let mut live = fixture(anchor);
    let owner = &*live as *const SelfMod;
    let expected = (*live).clone();
    let caps = capacities(&live);
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1SelfModCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let bytes = image(&cp);

    // False is not a no-op: these are the real native writers from the audit.
    assert!(!live.should_modify(94, -1.0, 0.0));
    assert!(!live.should_modify(95, -1.0, 0.0));
    assert_eq!(live.negative_streak, 2);
    assert!(!oracle(&live, &expected, &caps)); // Omitted restore is detected.
    assert_eq!(cp.verify_c93(&live, 93), Err(C1SelfModFault::Values));
    restore(&cp, &mut live, &bytes, grant);
    assert!(oracle(&live, &expected, &caps));
    assert_eq!(&*live as *const SelfMod, owner);

    // Every root field has a separate omission control and exact restore.
    for field in 0..6 {
        match field {
            0 => live.history[0].cycle += 1,
            1 => live.cooldown += 1,
            2 => live.last_mod_cycle += 1,
            3 => live.pain_threshold += 1,
            4 => live.negative_streak += 1,
            _ => live.whiteboard_mode = !live.whiteboard_mode,
        }
        assert!(!oracle(&live, &expected, &caps));
        restore(&cp, &mut live, &bytes, grant);
        assert!(oracle(&live, &expected, &caps));
    }

    // The raw image must distinguish enum tags, float bits and nested payloads,
    // including a NaN payload and the numeric-equal -0/+0 pair.
    for change in 0..6 {
        match change {
            0 => live.history[0].status = ModificationStatus::Reverted,
            1 => live.history[1].proposal = Modification::PlasticityBurst { factor: f32::from_bits(0x7fc1_2346) },
            2 => live.history[3].proposal = Modification::PruneWeakDirection { dir_index: 8 },
            3 => live.history[4].proposal = Modification::AdjustMyelinThreshold { new_threshold: 0.0 },
            4 => {
                if let Modification::ApplyPrimitive { primitive_name } = &mut live.history[5].proposal {
                    primitive_name.pop(); primitive_name.push('z');
                }
            },
            _ => live.history[0].proposal = Modification::ResetGateBias,
        }
        assert!(!oracle(&live, &expected, &caps));
        let mut changed = vec![0; cp.current_image_bytes(&live).unwrap()];
        cp.current_image(&live, &mut changed).unwrap();
        assert_ne!(changed, bytes);
        restore(&cp, &mut live, &bytes, grant);
        assert!(oracle(&live, &expected, &caps));
    }

    // A uniform time shift must remain visible; selecting the live first record
    // as a fresh anchor would incorrectly erase this difference.
    for record in &mut live.history {
        record.timestamp = record.timestamp.checked_add(Duration::from_nanos(1)).unwrap();
    }
    let shifted = (*live).clone();
    let mut frame1 = vec![0; cp.current_frame_bytes(&live).unwrap()];
    let mut frame2 = vec![0; frame1.len()];
    let mut ids1 = [0]; let mut ids2 = [0];
    cp.current_frame(&live, &mut frame1, &mut ids1).unwrap();
    cp.current_frame(&live, &mut frame2, &mut ids2).unwrap();
    assert_eq!(frame1, frame2); assert_eq!(ids1, ids2);
    assert_eq!(ids1, [owner as usize]);
    assert_eq!(&frame1[..8], b"C1SMFR01");
    let n = u64::from_le_bytes(frame1[16..24].try_into().unwrap()) as usize;
    assert_ne!(&frame1[32..32 + n], bytes.as_slice());
    assert_eq!(&frame1[32 + n..], bytes.as_slice());
    assert!(oracle(&live, &shifted, &caps));
    assert!(!oracle(&live, &expected, &caps));
    restore(&cp, &mut live, &bytes, grant);
    assert!(oracle(&live, &expected, &caps));
    assert_eq!(image(&cp), bytes);
    assert!(matches!(cp.current_frame(&live, &mut frame2, &mut []), Err(C1SelfModFault::Image)));

    // Untrusted images cannot change allocation requests or construct records.
    let mut altered = bytes.clone(); *altered.last_mut().unwrap() ^= 1;
    assert!(matches!(cp.prepare_restore(&altered, LIMIT + 1), Err(C1SelfModFault::Image)));
    assert!(matches!(cp.prepare_restore(&bytes[..bytes.len() - 1], 0), Err(C1SelfModFault::Image)));
    let mut extended = bytes.clone(); extended.push(0);
    assert!(matches!(cp.prepare_restore(&extended, grant), Err(C1SelfModFault::Image)));
    assert!(matches!(cp.prepare_restore(&bytes, grant - 1), Err(C1SelfModFault::Grant)));
    assert!(matches!(cp.prepare_restore(&bytes, LIMIT + 1), Err(C1SelfModFault::Grant)));
    let mut foreign = fixture(anchor);
    let foreign_expected = (*foreign).clone(); let foreign_caps = capacities(&foreign);
    assert!(matches!(cp.prepare_restore(&bytes, grant).unwrap().bind_to(&mut foreign, 95), Err(C1SelfModFault::Owner)));
    assert!(oracle(&foreign, &foreign_expected, &foreign_caps));
    assert!(matches!(cp.prepare_restore(&bytes, grant).unwrap().bind_to(&mut live, 94), Err(C1SelfModFault::Cycle)));
    assert!(matches!(C1SelfModCheckpoint::capture_at_c93(&live, 94, grant), Err(C1SelfModFault::Cycle)));
    assert_eq!(cp.current_image_bytes(&foreign), Err(C1SelfModFault::Owner));

    // Fresh direct equality rejects a corrupted staging value before writes.
    let mut staged = cp.prepare_restore(&bytes, grant).unwrap();
    staged.values.negative_streak = 77;
    assert_eq!(staged.bind_to(&mut live, 95).unwrap().commit(), Err(C1SelfModFault::Values));
    assert!(oracle(&live, &expected, &caps));
    cp.verify_c93(&live, 93).unwrap();

    // Empty C93 needs no invented timestamp. A later native clock value is an
    // unsupported transition, not a reason to re-anchor, delete a record or retry.
    let mut empty = Box::new(SelfMod { history: Vec::with_capacity(3), cooldown: 100,
        last_mod_cycle: 0, pain_threshold: 20, negative_streak: 0, whiteboard_mode: false });
    let empty_expected = (*empty).clone(); let empty_caps = capacities(&empty);
    let empty_grant = checkpoint_needs(&empty).unwrap().heap_request;
    let empty_cp = C1SelfModCheckpoint::capture_at_c93(&empty, 93, empty_grant).unwrap();
    let empty_bytes = image(&empty_cp);
    assert!(!empty.should_modify(94, -1.0, 0.0));
    assert!(!empty.should_modify(95, -1.0, 0.0));
    assert_eq!(empty.negative_streak, 2);
    restore(&empty_cp, &mut empty, &empty_bytes, empty_grant);
    assert!(oracle(&empty, &empty_expected, &empty_caps));
    empty.history.push(ModificationRecord { cycle: 94, proposal: Modification::None,
        status: ModificationStatus::Rejected, timestamp: anchor });
    let unsupported = (*empty).clone(); let unsupported_caps = capacities(&empty);
    assert_eq!(empty_cp.current_image_bytes(&empty), Err(C1SelfModFault::MissingAnchor));
    assert_eq!(empty_cp.current_frame_bytes(&empty), Err(C1SelfModFault::MissingAnchor));
    assert!(matches!(empty_cp.prepare_restore(&empty_bytes, empty_grant).unwrap().bind_to(&mut empty, 95), Err(C1SelfModFault::MissingAnchor)));
    assert!(oracle(&empty, &unsupported, &unsupported_caps));
    assert_eq!(image(&empty_cp), empty_bytes);
}
