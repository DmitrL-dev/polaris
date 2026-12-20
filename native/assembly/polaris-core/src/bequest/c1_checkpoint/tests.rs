//! Prospective component fixtures only; no Organism/controller/native qualification.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Debug, PartialEq, Eq)]
struct Raw {
    scalar: (u64,u64,Option<usize>,u64,Option<usize>,u32,u64,Option<usize>,u64,u32,bool),
    owners: [usize;3],
    bonds: Vec<(Vec<u8>,usize,usize,usize,usize,u32,u8,usize,usize,u64,bool)>,
}
// Independent explicit projection: no checkpoint encoder, Saved, RootScalars or BondRaw.
fn raw(b:&Bequest)->Raw {
    let Bequest{hearth,beloved,beauty,play,mortality_peace}=b;
    let Hearth{warmth,care_events,last_warming_cycle}=hearth;
    let BeautyDetector{total_beauty_events,last_beauty_cycle,recent_beauty_ema}=beauty;
    let Play{total_play_events,last_play_cycle}=play;
    let MortalityPeace{close_calls_survived,peace_level,in_danger}=mortality_peace;
    let Beloved{bonds,c1_control:_}=beloved;
    Raw{scalar:(warmth.to_bits(),*care_events,*last_warming_cycle,*total_beauty_events,*last_beauty_cycle,
        recent_beauty_ema.to_bits(),*total_play_events,*last_play_cycle,*close_calls_survived,peace_level.to_bits(),*in_danger),
        owners:[b as *const Bequest as usize,beloved as *const Beloved as usize,bonds as *const _ as usize],
        bonds:bonds.iter().map(|(key,bond)|{
            let Bond{depth,kind,first_met_cycle,last_interaction_cycle,interaction_count,still_present}=bond;
            let tag=match kind{BondKind::Parent=>0,BondKind::Sibling=>1,BondKind::Friend=>2,BondKind::Child=>3,BondKind::Beloved=>4,BondKind::Mentor=>5};
            (key.as_bytes().to_vec(),key.capacity(),key as *const String as usize,bond as *const Bond as usize,key.as_ptr()as usize,
                depth.to_bits(),tag,*first_met_cycle,*last_interaction_cycle,*interaction_count,*still_present)
        }).collect()}
}
fn specimen()->Box<Bequest>{
    let mut b=Box::new(Bequest::new());
    b.hearth.warmth=f64::from_bits(0x8000_0000_0000_0000);b.hearth.care_events=17;b.hearth.last_warming_cycle=Some(0);
    b.beauty.total_beauty_events=19;b.beauty.last_beauty_cycle=None;b.beauty.recent_beauty_ema=0.125;
    b.play.total_play_events=23;b.play.last_play_cycle=Some(91);
    b.mortality_peace.close_calls_survived=29;b.mortality_peace.peace_level=f32::from_bits(0x8000_0000);b.mortality_peace.in_danger=false;
    for (name,kind) in [("",BondKind::Parent),("親",BondKind::Mentor),("friend",BondKind::Friend)] {
        let mut key=String::with_capacity(32);key.push_str(name);
        b.beloved.bonds.insert(key,Bond{depth:0.25,kind,first_met_cycle:0,last_interaction_cycle:92,interaction_count:31,still_present:true});
    }b
}
// Fixed actions use actual component writers; there is no formula simulator.
fn action_tape(b: &mut Bequest) -> bool {
    b.hearth.receive_warmth(2.0, 94);
    let received_warmth = b.hearth.warmth.to_bits();
    b.hearth.slow_decay();
    assert_ne!(b.hearth.warmth.to_bits(), received_warmth);
    let beautiful = b.beauty.observe(0.9, 0.1, 0.2, 94);
    b.play.played(95);
    b.mortality_peace.update_danger_state(true);
    assert!(b.mortality_peace.in_danger);
    b.mortality_peace.update_danger_state(false);
    b.beloved.deepen("friend", 0.5, 95);
    assert!(b.beloved.bonds_view().get("親").unwrap().still_present);
    b.beloved.mark_lost("親");
    beautiful
}
#[test]
fn exact_roundtrip_raw_ownership_corruption_and_sticky_new_key() {
    let mut b = specimen();
    let before = raw(&b);
    let needs = checkpoint_needs(&b).unwrap();
    // K=2, n=3, L=0+3+6; explicit fixed specimen wire length.
    assert_eq!(needs.image_bytes, 255);
    let cp = C1BequestCheckpoint::capture_at_c93(&mut b, 93, needs.heap_request).unwrap();
    cp.verify_c93(&b, 93).unwrap();
    assert_eq!(raw(&b), before);
    let mut section = vec![0; cp.image_bytes().unwrap()];
    cp.canonical_bytes(&mut section).unwrap();
    let mut bad = section.clone();
    bad[0] ^= 1;
    assert!(cp.prepare_restore(&bad, 0).is_err());
    assert_eq!(raw(&b), before);

    let original_beautiful = action_tape(&mut b);
    let original_suffix = raw(&b);
    assert!(original_beautiful);
    assert_ne!(original_suffix, before);
    assert!(b.hearth.warmth.is_finite() && b.hearth.warmth > 0.0);
    assert_ne!(b.hearth.warmth.to_bits(), before.scalar.0);
    assert_eq!(b.hearth.care_events, 18);
    assert_eq!(b.hearth.last_warming_cycle, Some(94));
    assert_eq!(b.beauty.total_beauty_events, 20);
    assert_eq!(b.beauty.last_beauty_cycle, Some(94));
    assert_ne!(b.beauty.recent_beauty_ema.to_bits(), before.scalar.5);
    assert_eq!(b.play.total_play_events, 24);
    assert_eq!(b.play.last_play_cycle, Some(95));
    assert_eq!(b.mortality_peace.close_calls_survived, 30);
    assert!(!b.mortality_peace.in_danger);
    assert_ne!(b.mortality_peace.peace_level.to_bits(), before.scalar.9);
    let friend = b.beloved.bonds_view().get("friend").unwrap();
    assert_ne!(friend.depth.to_bits(), 0.25f32.to_bits());
    assert_eq!(friend.interaction_count, 32);
    assert_eq!(friend.last_interaction_cycle, 95);
    assert!(!b.beloved.bonds_view().get("親").unwrap().still_present);
    assert_eq!(original_suffix.owners, before.owners);

    // Prepared-value corruption is rejected before any live write.
    let mut corrupt = cp.prepare_restore(&section, LIMIT).unwrap();
    corrupt.bonds[0].interaction_count ^= 1;
    assert!(corrupt.bind_to(&mut b, 95).unwrap().commit().is_err());
    assert_eq!(raw(&b), original_suffix);
    let mut corrupt_scalar = cp.prepare_restore(&section, LIMIT).unwrap();
    corrupt_scalar.scalars.care ^= 1;
    assert!(corrupt_scalar.bind_to(&mut b, 95).unwrap().commit().is_err());
    assert_eq!(raw(&b), original_suffix);

    cp.prepare_restore(&section, LIMIT).unwrap().bind_to(&mut b, 95).unwrap().commit().unwrap();
    assert_eq!(raw(&b), before);
    cp.verify_c93(&b, 93).unwrap();
    let replay_beautiful = action_tape(&mut b);
    assert_eq!(replay_beautiful, original_beautiful);
    assert_eq!(raw(&b), original_suffix);
    cp.prepare_restore(&section, LIMIT).unwrap().bind_to(&mut b, 95).unwrap().commit().unwrap();
    assert_eq!(raw(&b), before);

    // Direct live scalar corruption: raw equality and the C93 comparator fail.
    // Generic current-image export remains allowed and exposes the changed bytes.
    b.hearth.warmth = f64::from_bits(b.hearth.warmth.to_bits() ^ 1);
    assert_ne!(raw(&b), before);
    assert!(cp.verify_c93(&b, 93).is_err());
    let mut current = vec![0; cp.current_image_bytes(&b).unwrap()];
    cp.current_image(&b, &mut current).unwrap();
    assert_ne!(current, section);
    let mut saved_again = vec![0; cp.image_bytes().unwrap()];
    cp.canonical_bytes(&mut saved_again).unwrap();
    assert_eq!(saved_again, section);
    cp.prepare_restore(&section, LIMIT).unwrap().bind_to(&mut b, 95).unwrap().commit().unwrap();
    cp.verify_c93(&b, 93).unwrap();
    assert_eq!(raw(&b), before);

    // Separate IEEE edge baseline preserves NaN payloads and signed zero exactly.
    let mut edge = specimen();
    edge.beauty.recent_beauty_ema = f32::from_bits(0x7fc1_2345);
    edge.beloved.bonds.get_mut("親").unwrap().depth = f32::from_bits(0x7fc5_4321);
    let edge_before = raw(&edge);
    let edge_needs = checkpoint_needs(&edge).unwrap();
    let edge_cp = C1BequestCheckpoint::capture_at_c93(&mut edge, 93, edge_needs.heap_request).unwrap();
    let mut edge_section = vec![0; edge_cp.image_bytes().unwrap()];
    edge_cp.canonical_bytes(&mut edge_section).unwrap();
    edge.beauty.recent_beauty_ema = 0.0;
    edge.hearth.warmth = 0.0;
    // Test-only direct mutation of a private slot; no production escape is added.
    edge.beloved.bonds.get_mut("親").unwrap().depth = 0.0;
    assert_ne!(raw(&edge), edge_before);
    edge_cp.prepare_restore(&edge_section, LIMIT).unwrap().bind_to(&mut edge, 95).unwrap().commit().unwrap();
    edge_cp.verify_c93(&edge, 93).unwrap();
    assert_eq!(raw(&edge), edge_before);

    // Arbitrary cardinality includes zero; no constructor-specific two-key assumption.
    let mut empty = Box::new(Bequest::new());
    let zero_before = raw(&empty);
    let n = checkpoint_needs(&empty).unwrap();
    let zero = C1BequestCheckpoint::capture_at_c93(&mut empty, 93, n.heap_request).unwrap();
    zero.verify_c93(&empty, 93).unwrap();
    assert_eq!(zero.current_frame_identity_words(&empty).unwrap(), 3);
    let mut zero_section = vec![0; zero.image_bytes().unwrap()];
    zero.canonical_bytes(&mut zero_section).unwrap();
    zero.prepare_restore(&zero_section, 0).unwrap().bind_to(&mut empty, 95).unwrap().commit().unwrap();
    assert_eq!(raw(&empty), zero_before);

    b.beloved.bond_with("friend", BondKind::Child, 95);
    assert_eq!(raw(&b), before);
    let clone = b.beloved.clone();
    assert_eq!(clone.c1_control.phase, Phase::Unbound);
    // Terminal branch: never run the tape again after the sticky new-key fault.
    let pending = raw(&b);
    assert!(catch_unwind(AssertUnwindSafe(|| b.beloved.bond_with("new", BondKind::Child, 95))).is_err());
    assert_eq!(raw(&b), pending);
    assert_eq!(b.beloved.c1_control.phase, Phase::Violated);
    assert!(cp.verify_c93(&b, 93).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| b.beloved.deepen("friend", 0.5, 95))).is_err());
    assert_eq!(raw(&b), pending);
}
