//! Prepared component fixtures only; execution/type/native qualification NOT_RUN.
//! Raw projection deliberately uses neither checkpoint codec nor saved State.
use super::*;
use crate::hypothalamus::HypothalamusInput;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Debug, PartialEq)]
struct Raw {
    niche: String, baseline: Vec<(String, u32)>, counts: Vec<(String, usize, usize)>,
    deficit: Vec<(String, usize, u32)>, maps: [usize; 6], witnesses: Vec<usize>,
    intensities: Vec<(String, u32, Vec<u8>, usize)>, intensity_capacity: usize,
    dominant: String, history: Vec<(usize, Vec<u8>, usize)>,
    history_geometry: (usize, usize, usize, usize), control_origin: Option<usize>, total: usize, gain: u32, max: usize,
}
fn raw(h: &Hypothalamus) -> Raw {
    let (a, b) = h.history.as_slices();
    // Pinned deque geometry from actual slice pointers, independently of codec.
    let head = if h.history.is_empty() { h.c1_control.history_origin.unwrap_or(usize::MAX) }
        else { (a.as_ptr() as usize - b.as_ptr() as usize) / size_of::<(usize, String)>() };
    let mut witnesses = vec![h as *const Hypothalamus as usize,
        &h.baseline as *const _ as usize, h.baseline.hasher() as *const _ as usize,
        &h.dominance_counts as *const _ as usize, h.dominance_counts.hasher() as *const _ as usize,
        &h.deficit as *const _ as usize, h.deficit.hasher() as *const _ as usize];
    for (k, v) in &h.baseline { witnesses.extend([k as *const Drive as usize, v as *const f32 as usize]); }
    for (k, v) in &h.dominance_counts { witnesses.extend([k as *const String as usize, k.as_ptr() as usize, v as *const usize as usize]); }
    for (k, v) in &h.deficit { witnesses.extend([k as *const String as usize, k.as_ptr() as usize, v as *const f32 as usize]); }
    Raw { niche: format!("{:?}", h.niche),
        baseline: h.baseline.iter().map(|(k,v)| (k.name().to_owned(),v.to_bits())).collect(),
        counts: h.dominance_counts.iter().map(|(k,v)| (k.clone(),k.capacity(),*v)).collect(),
        deficit: h.deficit.iter().map(|(k,v)| (k.clone(),k.capacity(),v.to_bits())).collect(),
        maps: [h.baseline.len(),h.baseline.capacity(),h.dominance_counts.len(),h.dominance_counts.capacity(),h.deficit.len(),h.deficit.capacity()], witnesses,
        intensities: h.last_intensities.iter().map(|v| (v.drive.name().to_owned(),v.intensity.to_bits(),v.reason.as_bytes().to_vec(),v.reason.capacity())).collect(),
        intensity_capacity: h.last_intensities.capacity(), dominant:h.dominant.name().to_owned(),
        history:h.history.iter().map(|(n,s)| (*n,s.as_bytes().to_vec(),s.capacity())).collect(),
        history_geometry:(h.history.capacity(),head,a.len(),b.len()), control_origin:h.c1_control.history_origin, total:h.total_cycles,
        gain:h.hormone_gain.to_bits(), max:h.max_history }
}
fn input(b: bool) -> HypothalamusInput {
    HypothalamusInput { atp:if b {0.0} else {500.0}, atp_max:1000.0, atp_trend:0.0,
        dopamine:0.5,cortisol:0.1,neural_hunger:0.3,myelin_level:0.05,myelin_recent_delta:0.001,
        prediction_error:0.5,recent_eurekas:0,recent_stagnations:0,age_cycles:if b {95} else {94},
        time_since_last_meiosis:0,time_since_last_social:0,compute_overhead_ratio:0.0 }
}
#[derive(Debug, PartialEq)]
struct Output { winner:String, snapshot:Vec<(String,u32,Vec<u8>)>, breakdown:Vec<(String,usize)>, entropy:u32, yearning:Option<(String,u32)>, recent:Vec<bool> }
fn step(h:&mut Hypothalamus,b:bool,calls:&mut usize)->Output {
    *calls += 1;
    let winner=h.integrate(&input(b));
    Output {winner:winner.name().to_owned(),snapshot:h.snapshot().iter().map(|v|(v.drive.name().to_owned(),v.intensity.to_bits(),v.reason.as_bytes().to_vec())).collect(),
        breakdown:h.dominance_breakdown(),entropy:h.diversity_entropy().to_bits(),
        yearning:h.most_yearning_drive().map(|(d,v)|(d.name().to_owned(),v.to_bits())),
        recent:Drive::all().iter().map(|d|h.was_dominant_recently(d,7)).collect()}
}
fn capture(h:&mut Hypothalamus)->(C1HypothalamusCheckpoint,Vec<u8>,usize) {
    let needs=checkpoint_needs(h).unwrap();
    let cp=C1HypothalamusCheckpoint::capture_at_c93(h,93,needs.heap_request).unwrap();
    let mut image=vec![0;cp.image_bytes().unwrap()];cp.canonical_bytes(&mut image).unwrap();
    (cp,image,needs.heap_request)
}
fn restore(cp:&C1HypothalamusCheckpoint,image:&[u8],grant:usize,h:&mut Hypothalamus) {
    cp.prepare_restore(image,grant).unwrap().bind_to(h,95).unwrap().commit().unwrap();
}
#[test]
fn native_ab_restore_ab_four_calls_and_omission_negative_control() {
    let mut h=Box::new(Hypothalamus::generalist());
    let owner=&*h as *const Hypothalamus;
    let (cp,image,grant)=capture(&mut h);let baseline=raw(&h);let mut calls=0;
    let a=step(&mut h,false,&mut calls);let after_a=raw(&h);
    let b=step(&mut h,true,&mut calls);let after_b=raw(&h);
    restore(&cp,&image,grant,&mut h);assert_eq!(raw(&h),baseline);cp.verify_c93(&h,93).unwrap();
    assert_eq!(step(&mut h,false,&mut calls),a);assert_eq!(raw(&h),after_a);
    assert_eq!(step(&mut h,true,&mut calls),b);assert_eq!(raw(&h),after_b);
    assert_eq!(calls,4);assert_eq!(&*h as *const Hypothalamus,owner);
    let omitted:Vec<_>=h.deficit.iter().map(|(k,v)|(k.clone(),v.to_bits())).collect();
    restore(&cp,&image,grant,&mut h);assert_eq!(raw(&h),baseline);
    // Test-only omission injection: resolve every slot before assigning.
    let slots:Vec<_>=h.deficit.iter_mut().map(|(k,v)| {
        let bits=omitted.iter().find(|(name,_)|name==k).unwrap().1;(v,bits)
    }).collect();
    for (slot,bits) in slots {*slot=f32::from_bits(bits);}
    assert_ne!(raw(&h),baseline);assert!(cp.verify_c93(&h,93).is_err());
    assert_eq!(calls,4); // No integrate after the fresh refusal.
}
#[test]
fn changed_map_domain_refuses_first_writer_without_biological_mutation() {
    for case in 0..5 {
        let mut h=Box::new(Hypothalamus::generalist());let (_cp,_,_)=capture(&mut h);
        match case {
            0 => {h.baseline.remove(&Drive::Hunger);},
            1 => {h.dominance_counts.remove(Drive::Hunger.name());},
            2 => {h.dominance_counts.insert("extra".into(),7);},
            3 => {h.deficit.remove(Drive::Hunger.name());},
            _ => {h.deficit.insert("extra".into(),7.0);},
        }
        let before=raw(&h);
        assert!(catch_unwind(AssertUnwindSafe(||h.integrate(&input(false)))).is_err());
        assert_eq!(raw(&h),before);assert!(matches!(h.c1_control.phase,Phase::Violated));
    }
}
#[test]
fn replacement_allocated_while_original_map_lives_is_refused() {
    let mut h=Box::new(Hypothalamus::generalist());let (cp,_,_)=capture(&mut h);
    let replacement:HashMap<_,_>=h.baseline.iter().map(|(k,v)|(k.clone(),*v)).collect();
    let old=std::mem::replace(&mut h.baseline,replacement);
    assert!(cp.verify_c93(&h,93).is_err());let before=raw(&h);
    assert!(catch_unwind(AssertUnwindSafe(||h.integrate(&input(false)))).is_err());
    assert_eq!(raw(&h),before);drop(old);
}
#[test]
fn clone_and_serde_do_not_inherit_owner_or_seal() {
    let mut h=Box::new(Hypothalamus::generalist());let (cp,_,_)=capture(&mut h);
    let clone=Box::new((*h).clone());let json=serde_json::to_string(&*h).unwrap();
    let mut restored:Box<Hypothalamus>=Box::new(serde_json::from_str(&json).unwrap());
    for other in [&clone,&restored] {assert!(matches!(other.c1_control.phase,Phase::Unbound));assert_eq!(other.c1_control.owner,0);assert!(other.c1_control.structure.is_none());assert!(cp.verify_c93(other,93).is_err());}
    assert_eq!(clone.c1_control.history_origin,Some(0));
    assert_eq!(restored.c1_control.history_origin,None);
    // Serde empty may have capacity zero; create a nonzero empty allocation
    // while preserving its unknown origin, without claiming a recovered head.
    restored.history.reserve(8);
    assert!(matches!(checkpoint_needs(&restored),Err(C1HypothalamusFault::UnknownEmptyHead)));
}
#[test]
fn empty_origin_capacity_and_zero_history_limit_cases() {
    for (capacity,origin,accepted) in [(8,Some(3),true),(8,None,false),(0,None,true)] {
        let mut h=Box::new(Hypothalamus::generalist());h.history=VecDeque::with_capacity(capacity);
        if capacity > 0 {
            if let Some(offset) = origin {
                for _ in 0..offset {
                    h.history.push_back((0,String::new()));h.history.pop_front();
                }
            }
        }
        // Test-only metadata injection records the actual push/pop provenance;
        // unknown stays unknown. This is not a production admission bypass.
        h.c1_control.history_origin=origin;h.max_history=0;
        if !accepted {assert!(matches!(checkpoint_needs(&h),Err(C1HypothalamusFault::UnknownEmptyHead)));continue;}
        let (cp,image,grant)=capture(&mut h);let before=raw(&h);let mut calls=0;
        step(&mut h,false,&mut calls);step(&mut h,true,&mut calls);restore(&cp,&image,grant,&mut h);
        assert_eq!(raw(&h),before);cp.verify_c93(&h,93).unwrap();
    }
}
#[test]
fn nondefault_niche_gain_float_bits_and_string_capacities_roundtrip() {
    let mut h=Box::new(Hypothalamus::engineer());h.hormone_gain=-0.0;
    *h.baseline.get_mut(&Drive::Hunger).unwrap()=f32::from_bits(0x7fc1_2345);
    *h.deficit.get_mut(Drive::Curiosity.name()).unwrap()=-0.0;
    let mut reason=String::with_capacity(97);reason.push_str("nondefault λ");
    h.last_intensities.push(DriveIntensity{drive:Drive::Sleep,intensity:f32::from_bits(0x7fc0_1234),reason});
    let mut label=String::with_capacity(83);label.push_str("history λ");h.history.push_back((17,label));
    let (cp,image,grant)=capture(&mut h);let before=raw(&h);
    h.hormone_gain=0.75;h.last_intensities.clear();h.history.clear();h.c1_control.history_origin=Some(0);
    *h.deficit.get_mut(Drive::Curiosity.name()).unwrap()=9.0;
    restore(&cp,&image,grant,&mut h);assert_eq!(raw(&h),before);cp.verify_c93(&h,93).unwrap();
}
