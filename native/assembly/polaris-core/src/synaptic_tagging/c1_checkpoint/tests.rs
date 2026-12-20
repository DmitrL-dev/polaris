//! Prepared fixtures, NOT RUN. Synthetic Tagger only; no Organism or run_cycle.
//! Direct private fixture edits are test setup, not admitted native origin paths.
use super::*;
use std::hash::{BuildHasher, Hash, Hasher};

const HEAP: usize = 20_000_000;
const IMAGE: usize = 4_000_000;

fn fixture() -> Box<SynapticTagger> {
    let mut value = Box::new(SynapticTagger::new());
    value.tag(1, 2, TagReason::EligibilitySurprise, 91);
    value.tag(3, 4, TagReason::Eureka, 92);
    value.tag(5, 6, TagReason::Pain, 93);
    value.tag(7, 8, TagReason::Manual, 93);
    value.tags.get_mut(&(1, 2)).unwrap().intensity = f32::from_bits(0x8000_0000);
    value.tags.get_mut(&(3, 4)).unwrap().intensity = f32::from_bits(0x7fc1_2345);
    value.total_tagged = u64::MAX - 5;
    value.total_captured = 0x1234_5678_8765_4321;
    value.total_evaporated = 19;
    value.last_captures = Vec::with_capacity(11);
    value.last_captures.push(Capture { i: 17, j: 19, reason: TagReason::Manual,
        strength: f32::from_bits(0xffc0_4321), captured_cycle: 88 });
    value
}

fn capture(value: &SynapticTagger) -> C1TaggerCheckpoint {
    C1TaggerCheckpoint::capture_at_c93(value, 93, HEAP, IMAGE).unwrap()
}

fn probe_hash(value: &SynapticTagger, key: (usize, usize)) -> u64 {
    let mut hasher = value.tags.hasher().build_hasher();
    key.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn all_fields_raw_bits_and_spare_capture_capacity_survive_restore() {
    let mut value = fixture();
    let before_capacity = value.last_captures.capacity();
    let baseline = capture(&value);
    value.clear();
    value.total_tagged = 0;
    value.total_captured = 0;
    value.total_evaporated = 0;
    baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap()
        .bind_to(&mut value, 95).unwrap().commit();
    baseline.matches_current(&value).unwrap();
    assert_eq!(value.tags[&(1, 2)].intensity.to_bits(), 0x8000_0000);
    assert_eq!(value.tags[&(3, 4)].intensity.to_bits(), 0x7fc1_2345);
    assert_eq!(value.last_captures[0].strength.to_bits(), 0xffc0_4321);
    assert_eq!(value.last_captures.capacity(), before_capacity);
    assert_eq!(value.total_tagged, u64::MAX - 5);
    assert_eq!(value.total_captured, 0x1234_5678_8765_4321);
    assert_eq!(value.total_evaporated, 19);
}

#[test]
fn each_staging_comes_from_immutable_baseline() {
    let mut value = fixture();
    let baseline = capture(&value);
    for key in [(40, 41), (60, 61)] {
        value.clear();
        value.tag(key.0, key.1, TagReason::Manual, 95);
        baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap()
            .bind_to(&mut value, 95).unwrap().commit();
        baseline.matches_current(&value).unwrap();
        assert!(!value.tags.contains_key(&key));
    }
}

#[test]
fn wrong_owner_rejected_without_mutating_either_tagger() {
    let value = fixture();
    let mut other = fixture();
    let baseline = capture(&value);
    let other_before = capture(&other);
    let stage = baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap();
    assert!(matches!(stage.bind_to(&mut other, 95), Err(C1TaggerFault::Owner)));
    baseline.matches_current(&value).unwrap();
    other_before.matches_current(&other).unwrap();
}

#[test]
fn direct_deserialize_and_clear_do_not_claim_native_history() {
    let mut value = SynapticTagger::new();
    value.tag(2, 3, TagReason::Pain, 90);
    let bytes = serde_json::to_vec(&value).unwrap();
    let mut restored: SynapticTagger = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(restored.c1_origin, C1TaggerOrigin::Unproven);
    assert!(matches!(checkpoint_needs(&restored), Err(C1TaggerFault::Origin)));
    restored.clear();
    assert!(matches!(checkpoint_needs(&restored), Err(C1TaggerFault::Origin)));
    assert_eq!(value.clone().c1_origin, C1TaggerOrigin::NativeBounded);
}

#[test]
fn damaged_external_image_is_not_a_restore_source() {
    let value = fixture();
    let baseline = capture(&value);
    let mut damaged = baseline.canonical_bytes().to_vec();
    damaged[8] ^= 1;
    assert!(matches!(baseline.prepare_restore(&damaged, HEAP), Err(C1TaggerFault::Image)));
    assert!(matches!(baseline.prepare_restore(&damaged[..8], HEAP), Err(C1TaggerFault::Image)));
    baseline.matches_current(&value).unwrap();
}

#[test]
fn insufficient_or_excessive_local_grants_rejected() {
    let value = fixture();
    let needed = checkpoint_needs(&value).unwrap();
    assert!(matches!(C1TaggerCheckpoint::capture_at_c93(&value, 93,
        needed.baseline_request_bound - 1, IMAGE), Err(C1TaggerFault::Grant)));
    assert!(matches!(C1TaggerCheckpoint::capture_at_c93(&value, 93,
        HEAP, needed.image_bytes - 1), Err(C1TaggerFault::Grant)));
    assert!(matches!(C1TaggerCheckpoint::capture_at_c93(&value, 93,
        MAX_HEAP_GRANT + 1, IMAGE), Err(C1TaggerFault::Grant)));
    let baseline = capture(&value);
    assert!(matches!(baseline.prepare_restore(baseline.canonical_bytes(),
        needed.staging_request_bound - 1), Err(C1TaggerFault::Grant)));
    assert!(matches!(baseline.prepare_restore(baseline.canonical_bytes(),
        MAX_HEAP_GRANT + 1), Err(C1TaggerFault::Grant)));
    baseline.matches_current(&value).unwrap();
}

#[test]
fn retained_empty_table_is_copied_with_capacity_and_hash_state() {
    let mut value = Box::new(SynapticTagger::new());
    for i in 0..40 { value.tag(i, i + 1, TagReason::Manual, 91); }
    value.clear();
    assert!(value.tags.capacity() > 0);
    let baseline = capture(&value);
    let stage = baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap();
    assert_eq!(value.tags.capacity(), stage.value.tags.capacity());
    for key in [(0, 0), (40, 41), (usize::MAX, 17)] {
        assert_eq!(probe_hash(&value, key), probe_hash(&stage.value, key));
    }
    assert_eq!(stage.heap_request_bound(), baseline.needs().staging_request_bound);
    stage.bind_to(&mut value, 95).unwrap().commit();
    baseline.matches_current(&value).unwrap();
}

#[test]
fn copied_table_matches_addressed_component_continuation() {
    let mut value = Box::new(SynapticTagger::new());
    for i in 0..40 { value.tag(i, i + 1, TagReason::Eureka, 90); }
    // Native removals leave operational table history; this is not a proof
    // of every possible tombstone pattern or of a whole-organism sham.
    let _captured = value.fire_capture(91, 1.0);
    for i in 0..17 { value.tag(i, 2 * i, TagReason::Pain, 92); }
    let baseline = capture(&value);
    let mut other = baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap().value;
    for target in [&mut *value, &mut other] {
        target.tag(90, 91, TagReason::Manual, 94);
        target.tick(94);
        let _captures = target.fire_capture(95, 1.0);
    }
    let mut left = vec![0; checkpoint_needs(&value).unwrap().image_bytes];
    image_into(&value, &mut left).unwrap();
    matches_image(&other, &left).unwrap();
}

#[test]
fn boundary_cycle_and_live_origin_fail_closed() {
    let mut value = fixture();
    assert!(matches!(C1TaggerCheckpoint::capture_at_c93(&value, 92, HEAP, IMAGE),
        Err(C1TaggerFault::CaptureCycle)));
    let baseline = capture(&value);
    let stage = baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap();
    assert!(matches!(stage.bind_to(&mut value, 94), Err(C1TaggerFault::RestoreCycle)));
    baseline.matches_current(&value).unwrap();
    value.c1_origin = C1TaggerOrigin::Unproven;
    let stage = baseline.prepare_restore(baseline.canonical_bytes(), HEAP).unwrap();
    assert!(matches!(stage.bind_to(&mut value, 95), Err(C1TaggerFault::Origin)));
    assert_eq!(value.c1_origin, C1TaggerOrigin::Unproven);
}

// Prepared current-image definitions NOT_RUN. This manual synthetic origin is
// fixture setup, not proof of native history. Default map may seed its hasher.
fn current_tagger_fixture() -> Box<SynapticTagger> {
    let mut value = Box::new(SynapticTagger {
        tags: Default::default(), total_tagged: 7, total_captured: 3,
        total_evaporated: 2, last_captures: Vec::with_capacity(4),
        c1_origin: C1TaggerOrigin::NativeBounded,
    });
    value.tags.insert((1, 2), Tag { intensity: -0.0, set_cycle: 93, reason: TagReason::Manual });
    value.last_captures.push(Capture { i: 3, j: 4, reason: TagReason::Pain,
        strength: -0.0, captured_cycle: 92 });
    value
}

#[test]
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
fn current_tagger_writes_live_order_bits_and_counters_not_saved_image() {
    let mut live = current_tagger_fixture(); let checkpoint = capture(&live);
    let baseline = checkpoint.canonical_bytes().to_vec();
    for bits in [0x8000_0000, 0x7fc1_2345, 0x7fa1_2345] {
        live.total_tagged += 1;
        live.tags.get_mut(&(1, 2)).unwrap().intensity = f32::from_bits(bits);
        live.last_captures[0].strength = f32::from_bits(bits);
        let length = checkpoint.current_image_bytes(&live).unwrap();
        let mut expected = vec![0; length]; image_into(&live, &mut expected).unwrap();
        let mut output = vec![0xff; length];
        for _ in 0..2 {
            checkpoint.current_image_into(&live, &mut output).unwrap();
            assert_eq!(output, expected); assert_ne!(output, baseline);
            assert_eq!(&output[89..93], &bits.to_le_bytes());
            assert_eq!(&output[118..122], &bits.to_le_bytes());
            assert_eq!(&output[33..41], &live.total_tagged.to_le_bytes());
            assert_eq!(checkpoint.canonical_bytes(), baseline.as_slice());
            assert_eq!(live.tags[&(1, 2)].intensity.to_bits(), bits);
            assert_eq!(live.last_captures[0].strength.to_bits(), bits);
        }
    }
}

#[test]
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
fn current_tagger_rejects_nonexact_output_and_equal_foreign_owner_before_writes() {
    let live = current_tagger_fixture(); let foreign = current_tagger_fixture();
    let checkpoint = capture(&live); let length = checkpoint.current_image_bytes(&live).unwrap();
    let baseline = checkpoint.canonical_bytes().to_vec();
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(checkpoint.current_image_into(&live, &mut output), Err(C1TaggerFault::Image));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0x5a; length];
    assert_eq!(checkpoint.current_image_bytes(&foreign), Err(C1TaggerFault::Owner));
    assert_eq!(checkpoint.current_image_into(&foreign, &mut output), Err(C1TaggerFault::Owner));
    assert!(output.iter().all(|&byte| byte == 0x5a));
    assert_eq!(checkpoint.canonical_bytes(), baseline.as_slice());
}

// Prepared retained Tagger graph fixtures NOT_RUN. Manual NativeBounded marker
// is synthetic setup; map Default may seed a hasher if these tests ever run.
#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
mod remaining_control_frames {
    use super::*;
    use crate::cell::c1_transaction::control_frame::fixture_support::{Lane, Reader};
    fn write(cp: &C1TaggerCheckpoint,live: &SynapticTagger,lane: &mut Lane) -> Result<()> {
        cp.control_preflight(live)?; cp.emit_controls(lane)
    }
    fn read(cp: &C1TaggerCheckpoint,live: &SynapticTagger) -> Lane {
        let mut lane=Lane::gather(); write(cp,live,&mut lane).unwrap(); lane
    }
    fn reason(reason: &TagReason) -> u8 {
        match reason { TagReason::EligibilitySurprise=>0,TagReason::Eureka=>1,TagReason::Pain=>2,TagReason::Manual=>3 }
    }
    fn decode(cp: &C1TaggerCheckpoint,lane: &Lane) {
        let mut r=Reader::new(&lane.bytes); assert_eq!(r.take(8),b"C1TCP001"); let n=cp.needs;
        for v in [n.table_request_bound,n.capture_vector_request,n.image_bytes,n.baseline_request_bound,n.staging_request_bound] { assert_eq!(r.word(),v); }
        assert_eq!(r.word(),cp.image.len()); assert_eq!(r.word(),cp.image.capacity());
        assert_eq!(r.take(cp.image.len()),cp.image.as_slice()); let length=r.word(); let graph=r.take(length); r.done();
        let mut r=Reader::new(graph); let saved=&cp.value;
        assert_eq!(r.take(8),b"C1TAG001"); assert_eq!(r.byte(),1); assert_eq!(r.word(),50_000);
        assert_eq!(r.word(),saved.tags.len()); assert_eq!(r.word(),saved.tags.capacity());
        for v in [saved.total_tagged,saved.total_captured,saved.total_evaporated] { assert_eq!(r.word(),v as usize); }
        assert_eq!(r.word(),saved.last_captures.len()); assert_eq!(r.word(),saved.last_captures.capacity());
        for ((i,j),tag) in &saved.tags {
            assert_eq!(r.word(),*i); assert_eq!(r.word(),*j); assert_eq!(r.bits(),tag.intensity.to_bits());
            assert_eq!(r.word(),tag.set_cycle); assert_eq!(r.byte(),reason(&tag.reason));
        }
        for event in &saved.last_captures {
            assert_eq!(r.word(),event.i); assert_eq!(r.word(),event.j);
            assert_eq!(r.bits(),event.strength.to_bits()); assert_eq!(r.word(),event.captured_cycle);
            assert_eq!(r.byte(),reason(&event.reason));
        }
        r.done();
        assert_eq!(lane.ids.len(),7+2*saved.tags.len());
        assert_eq!(&lane.ids[..7],&[cp as *const _ as usize,cp.owner as usize,saved as *const _ as usize,
            cp.image.as_ptr() as usize,&saved.tags as *const _ as usize,
            &saved.last_captures as *const _ as usize,saved.last_captures.as_ptr() as usize]);
        for (index,(key,tag)) in saved.tags.iter().enumerate() {
            assert_eq!(&lane.ids[7+2*index..9+2*index],&[key as *const _ as usize,tag as *const _ as usize]);
        }
    }

    #[test]
    fn tagger_control_decodes_saved_nonempty_graph_order_bits_and_identity_lane() {
        let mut live=current_tagger_fixture();
        live.tags.insert((8,9),Tag { intensity:f32::from_bits(0x7fa12345),set_cycle:91,reason:TagReason::Eureka });
        live.last_captures[0].strength=f32::from_bits(0x7fc12345);
        let cp=capture(&live); let baseline=cp.image.clone(); let first=read(&cp,&live); decode(&cp,&first);
        live.tags.get_mut(&(1,2)).unwrap().intensity=42.0; live.total_tagged+=11; live.last_captures[0].strength=17.0;
        let native=(live.total_tagged,live.tags[&(1,2)].intensity.to_bits(),live.last_captures[0].strength.to_bits());
        for _ in 0..2 {
            let lane=read(&cp,&live); decode(&cp,&lane); assert_eq!(lane.bytes,first.bytes); assert_eq!(lane.ids,first.ids);
            assert_eq!(cp.image,baseline); assert_eq!(cp.value.tags[&(8,9)].intensity.to_bits(),0x7fa12345);
            assert_eq!(cp.value.last_captures[0].strength.to_bits(),0x7fc12345);
            assert_eq!((live.total_tagged,live.tags[&(1,2)].intensity.to_bits(),live.last_captures[0].strength.to_bits()),native);
        }
    }

    #[test]
    fn tagger_control_rejects_saved_corruption_owner_and_origin_without_repair() {
        for case in 0..6 {
            let live=current_tagger_fixture(); let foreign=current_tagger_fixture(); let mut cp=capture(&live);
            let valid=read(&cp,&live); // Measured before corruption, not a failing size oracle.
            let expected=match case {
                0=>{cp.image[0]^=1;C1TaggerFault::Image},
                1=>{cp.value.total_tagged+=1;C1TaggerFault::Image},
                2=>{cp.needs.baseline_request_bound+=1;C1TaggerFault::LogicalMismatch},
                3=>{cp.value.c1_origin=C1TaggerOrigin::Unproven;C1TaggerFault::Origin},
                4=>{cp.image.pop();C1TaggerFault::Image},
                _=>C1TaggerFault::Owner,
            };
            let before=(cp.image.clone(),cp.needs,cp.value.total_tagged,cp.value.c1_origin,cp.value.last_captures.as_ptr());
            let native=(live.total_tagged,live.tags[&(1,2)].intensity.to_bits(),live.last_captures.as_ptr());
            let mut output=Lane::sentinels(&valid);
            assert_eq!(write(&cp,if case==5 {&foreign} else {&live},&mut output),Err(expected)); output.assert_untouched();
            assert_eq!((cp.image.clone(),cp.needs,cp.value.total_tagged,cp.value.c1_origin,cp.value.last_captures.as_ptr()),before);
            assert_eq!((live.total_tagged,live.tags[&(1,2)].intensity.to_bits(),live.last_captures.as_ptr()),native);
        }
    }
}
