//! Native fixture definitions NOT_RUN. No Organism or explicit clock/RNG calls; library internals not qualified.
//! Oracle independent of codec; deque head shares conditional pinned std premise.
use super::*;
use crate::immune_system::OrganismHealthState;
#[derive(Debug,
PartialEq)]
struct Q {
    bits:Vec<u32>,
    cap:usize,
    head:Option<usize>,
    origin:bool
}
fn q(v:&VecDeque<f32>,
o:&C1EmptyOrigin)->Q {
    let h=if v.is_empty(){
        if v.capacity()==0 || o.0 {
            Some(0)
        }
        else{
            None
        }
    }
    else{
        let(a,
        b)=v.as_slices();
        Some((a.as_ptr() as usize-b.as_ptr() as usize)/size_of::<f32>())
    }
    ;
    Q{
        bits:v.iter().map(|x|x.to_bits()).collect(),
        cap:v.capacity(),
        head:h,
        origin:o.0
    }
}
fn strings(v:&Vec<String>)->(usize,
Vec<(String,
usize)>){
    (v.capacity(),
    v.iter().map(|s|(s.to_string(),
    s.capacity())).collect())
}
#[derive(Debug,
PartialEq)]
struct Oracle {
    b:(usize,
    u64,
    u32,
    u32,
    (usize,
    Vec<(String,
    usize)>)),
    a:(Q,
    usize,
    u32,
    u32,
    usize,
    u32,
    u32),
    f:(u32,
    u32,
    u32),
    d:(Q,
    Q,
    usize,
    u32,
    u32,
    usize,
    usize),
    e:((usize,
    Vec<(String,
    usize)>),
    usize),
}
fn oracle(v:&ImmuneSystem)->Oracle{
    Oracle{
        b:(v.boundary.max_memory,
        v.boundary.max_cycle_time_us,
        v.boundary.max_weight_norm.to_bits(),
        v.boundary.max_gradient_norm.to_bits(),
        strings(&v.boundary.forbidden_patterns)),
        a:(q(&v.anomaly.error_history,
        &v.anomaly.c1_error_empty_head_zero),
        v.anomaly.window_size,
        v.anomaly.tail_index.to_bits(),
        v.anomaly.dragon_king_threshold.to_bits(),
        v.anomaly.dragon_king_count,
        v.anomaly.u_test_g.to_bits(),
        v.anomaly.u_test_critical.to_bits()),
        f:(v.firewall.max_weight_delta.to_bits(),
        v.firewall.max_h_delta.to_bits(),
        v.firewall.max_learning_rate.to_bits()),
        d:(q(&v.drift.accuracy_history,
        &v.drift.c1_accuracy_empty_head_zero),
        q(&v.drift.kl_history,
        &v.drift.c1_kl_empty_head_zero),
        v.drift.window_size,
        v.drift.drift_threshold.to_bits(),
        v.drift.stagnation_threshold.to_bits(),
        v.drift.stagnation_patience,
        v.drift.stagnation_counter),
        e:(strings(&v.ethics.commitments),
        v.ethics.violations)
    }
}
fn words(s:&str)->Vec<String>{
    let mut v=Vec::with_capacity(4);
    let mut t=String::with_capacity(32);
    t.push_str(s);
    v.push(t);
    v
}
fn queue(wrapped:bool)->VecDeque<f32>{
    let mut q=VecDeque::with_capacity(8);
    if wrapped{
        for i in 0..8{
            q.push_back(i as f32);
        }
        for _ in 0..6{
            q.pop_front();
        }
    }
    q.push_back(0.25);
    q.push_back(0.5);
    q.push_back(0.75);
    q
}
fn specimen()->Box<ImmuneSystem>{
    Box::new(ImmuneSystem{
        boundary:BoundaryGuard{
            max_memory:1_000_000,
            max_cycle_time_us:99,
            max_weight_norm:100.0,
            max_gradient_norm:100.0,
            forbidden_patterns:words("forbidden")
        }
        ,
        anomaly:AnomalyDetector{
            error_history:queue(true),
            c1_error_empty_head_zero:C1EmptyOrigin::native(),
            window_size:16,
            tail_index:1.16,
            dragon_king_threshold:10.0,
            dragon_king_count:2,
            u_test_g:-0.0,
            u_test_critical:6.9
        }
        ,
        firewall:HallucinationFirewall{
            max_weight_delta:1.0,
            max_h_delta:10.0,
            max_learning_rate:0.1
        }
        ,
        drift:DriftMonitor{
            accuracy_history:queue(false),
            c1_accuracy_empty_head_zero:C1EmptyOrigin::native(),
            kl_history:queue(true),
            c1_kl_empty_head_zero:C1EmptyOrigin::native(),
            window_size:16,
            drift_threshold:5.0,
            stagnation_threshold:0.5,
            stagnation_patience:50,
            stagnation_counter:3
        }
        ,
        ethics:EthicalCompass{
            commitments:words("preserve"),
            violations:7
        }
    }
    )
}
fn health(cycle:usize)->OrganismHealthState{
    OrganismHealthState{
        weight_norm:1.0,
        gradient_norm:1.0,
        nca_perception_rms:0.1,
        nca_update_rms:0.1,
        nca_operator_max_abs:0.1,
        prediction_error:0.4,
        accuracy:0.5,
        memory_bytes:1024,
        cycle,
        myelin:0.15
    }
}
fn capture(v:&ImmuneSystem)->C1ImmuneCheckpoint{
    C1ImmuneCheckpoint::capture_at_c93(v,
    93,
    checkpoint_needs(v).unwrap().heap_request).unwrap()
}
fn image(c:&C1ImmuneCheckpoint)->Vec<u8>{
    let mut b=vec![0;
    c.image_bytes().unwrap()];
    c.canonical_bytes(&mut b).unwrap();
    b
}
fn restore(c:&C1ImmuneCheckpoint,
v:&mut ImmuneSystem){
    c.prepare_restore(&image(c),
    LIMIT).unwrap().bind_to(v,
    95).unwrap().commit().unwrap();
}
#[test]
fn native_healthy_94_95_changes_and_exact_restore(){
    let mut v=specimen();
    let before=oracle(&v);
    let c=capture(&v);
    assert!(v.check(&health(94)).safe);
    assert!(v.check(&health(95)).safe);
    assert_ne!(oracle(&v),
    before);
    restore(&c,
    &mut v);
    assert_eq!(oracle(&v),
    before);
    c.verify_c93(&v,
    93).unwrap();
}
#[test]
fn all_27_declared_leaf_fields_have_omission_controls(){
    for change in 0..27{
        let mut v=specimen();
        let before=oracle(&v);
        let c=capture(&v);
        match change{
            0=>v.boundary.max_memory+=1,
            1=>v.boundary.max_cycle_time_us+=1,
            2=>v.boundary.max_weight_norm=-0.0,
            3=>v.boundary.max_gradient_norm=-0.0,
            4=>v.boundary.forbidden_patterns[0].push('!'),
            5=>v.anomaly.error_history[0]=-0.0,
            6=>v.anomaly.c1_error_empty_head_zero=C1EmptyOrigin::unknown(),
            7=>v.anomaly.window_size+=1,
            8=>v.anomaly.tail_index=-0.0,
            9=>v.anomaly.dragon_king_threshold=-0.0,
            10=>v.anomaly.dragon_king_count+=1,
            11=>v.anomaly.u_test_g=0.0,
            12=>v.anomaly.u_test_critical=-0.0,
            13=>v.firewall.max_weight_delta=-0.0,
            14=>v.firewall.max_h_delta=-0.0,
            15=>v.firewall.max_learning_rate=-0.0,
            16=>v.drift.accuracy_history[0]=-0.0,
            17=>v.drift.c1_accuracy_empty_head_zero=C1EmptyOrigin::unknown(),
            18=>v.drift.kl_history[0]=-0.0,
            19=>v.drift.c1_kl_empty_head_zero=C1EmptyOrigin::unknown(),
            20=>v.drift.window_size+=1,
            21=>v.drift.drift_threshold=-0.0,
            22=>v.drift.stagnation_threshold=-0.0,
            23=>v.drift.stagnation_patience+=1,
            24=>v.drift.stagnation_counter+=1,
            25=>v.ethics.commitments[0].push('!'),
            26=>v.ethics.violations+=1,
            _=>unreachable!()
        }
        assert_ne!(oracle(&v),
        before);
        assert!(c.verify_c93(&v,
        93).is_err());
        restore(&c,
        &mut v);
        assert_eq!(oracle(&v),
        before);
    }
}
#[test]
fn capacities_heads_order_and_float_bits_roundtrip(){
    let mut v=specimen();
    v.anomaly.tail_index=f32::from_bits(0x7fc01234);
    v.firewall.max_h_delta=-0.0;
    v.anomaly.error_history[0]=f32::from_bits(0x7fc05678);
    v.drift.kl_history[0]=-0.0;
    assert!(!v.anomaly.error_history.as_slices().1.is_empty());
    assert!(v.drift.accuracy_history.as_slices().1.is_empty());
    let before=oracle(&v);
    let c=capture(&v);
    v.boundary.forbidden_patterns.reserve(30);
    v.boundary.forbidden_patterns[0].reserve(50);
    v.ethics.commitments.reserve(20);
    v.ethics.commitments[0].reserve(40);
    v.anomaly.error_history.reserve(30);
    v.drift.accuracy_history.reserve(30);
    v.drift.kl_history.reserve(30);
    restore(&c,
    &mut v);
    assert_eq!(oracle(&v),
    before);
}
#[test]
fn empty_known_unknown_and_zero_capacity_domain(){
    let mut v=specimen();
    v.anomaly.error_history=VecDeque::with_capacity(8);
    v.drift.accuracy_history=VecDeque::new();
    v.drift.c1_accuracy_empty_head_zero=C1EmptyOrigin::unknown();
    let before=oracle(&v);
    let c=capture(&v);
    v.anomaly.error_history.push_back(1.0);
    restore(&c,
    &mut v);
    assert_eq!(oracle(&v),
    before);
    v.anomaly.c1_error_empty_head_zero=C1EmptyOrigin::unknown();
    assert!(matches!(checkpoint_needs(&v),
    Err(C1ImmuneFault::UnknownEmptyHead)));
    v.anomaly.error_history=VecDeque::new();
    assert!(checkpoint_needs(&v).is_ok());
}
#[test]
fn boundary_early_kill_leaves_all_queue_state_unchanged(){
    let mut v=specimen();
    let before=oracle(&v);
    let mut s=health(94);
    s.weight_norm=1000.0;
    assert!(!v.check(&s).safe);
    assert_eq!(oracle(&v),
    before);
}
#[test]
fn native_zero_windows_revoke_all_empty_origin_witnesses(){
    let mut v=specimen();
    v.anomaly.error_history=VecDeque::with_capacity(8);
    v.anomaly.window_size=0;
    v.drift.accuracy_history=VecDeque::with_capacity(8);
    v.drift.kl_history=VecDeque::with_capacity(8);
    v.drift.window_size=0;
    v.check(&health(94));
    assert!(v.anomaly.error_history.is_empty());
    assert!(v.drift.accuracy_history.is_empty());
    assert!(v.drift.kl_history.is_empty());
    assert!(!v.anomaly.c1_error_empty_head_zero.0);
    assert!(!v.drift.c1_accuracy_empty_head_zero.0);
    assert!(!v.drift.c1_kl_empty_head_zero.0);
    assert!(matches!(checkpoint_needs(&v),
    Err(C1ImmuneFault::UnknownEmptyHead)));
}
#[test]
fn clone_and_serde_origins_differ_from_checkpoint_copy(){
    let mut v=specimen();
    v.anomaly.error_history=VecDeque::with_capacity(8);
    v.anomaly.c1_error_empty_head_zero=C1EmptyOrigin::unknown();
    let cloned=(*v).clone();
    assert!(cloned.anomaly.c1_error_empty_head_zero.0);
    assert!(checkpoint_needs(&cloned).is_ok());
    assert!(!v.anomaly.c1_error_empty_head_zero.0);
    let mut json=serde_json::to_value(&*v).unwrap();
    json["anomaly"]["c1_error_empty_head_zero"]=serde_json::json!(true);
    let decoded:ImmuneSystem=serde_json::from_value(json).unwrap();
    assert!(!decoded.anomaly.c1_error_empty_head_zero.0);
    assert!(!decoded.drift.c1_accuracy_empty_head_zero.0);
    assert!(!decoded.drift.c1_kl_empty_head_zero.0);
    let mut allocated=decoded;
    allocated.anomaly.error_history.reserve(8);
    assert!(matches!(checkpoint_needs(&allocated),
    Err(C1ImmuneFault::UnknownEmptyHead)));
}
#[test]
fn fresh_frames_are_current_plus_saved_and_pure(){
    let mut v=specimen();
    let c=capture(&v);
    let saved=image(&c);
    v.check(&health(94));
    let before=oracle(&v);
    let mut out=vec![0;
    c.current_frame_bytes(&v).unwrap()];
    let mut ids=[0usize;
    1];
    c.current_frame(&v,
    &mut out,
    &mut ids).unwrap();
    let n=u64::from_le_bytes(out[16..24].try_into().unwrap()) as usize;
    assert_ne!(&out[32..32+n],
    saved.as_slice());
    assert_eq!(&out[32+n..],
    saved.as_slice());
    assert_eq!(ids,
    [&*v as *const ImmuneSystem as usize]);
    let first=out.clone();
    c.current_frame(&v,
    &mut out,
    &mut ids).unwrap();
    assert_eq!(out,
    first);
    assert_eq!(oracle(&v),
    before);
    assert!(matches!(c.current_frame(&v,
    &mut out,
    &mut []),
    Err(C1ImmuneFault::Image)));
    let mut short=vec![0;
    out.len()-1];
    let mut long=vec![0;
    out.len()+1];
    assert!(matches!(c.current_frame(&v,
    &mut short,
    &mut ids),
    Err(C1ImmuneFault::Image)));
    assert!(matches!(c.current_frame(&v,
    &mut long,
    &mut ids),
    Err(C1ImmuneFault::Image)));
}
#[test]
fn owner_cycle_grants_images_and_prewrite_staging_refuse(){
    let mut v=specimen();
    let before=oracle(&v);
    let needs=checkpoint_needs(&v).unwrap();
    assert!(matches!(C1ImmuneCheckpoint::capture_at_c93(&v,
    94,
    needs.heap_request),
    Err(C1ImmuneFault::Cycle)));
    assert!(matches!(C1ImmuneCheckpoint::capture_at_c93(&v,
    93,
    needs.heap_request-1),
    Err(C1ImmuneFault::Grant)));
    assert!(matches!(C1ImmuneCheckpoint::capture_at_c93(&v,
    93,
    LIMIT+1),
    Err(C1ImmuneFault::Grant)));
    let c=capture(&v);
    let saved=image(&c);
    assert!(matches!(c.prepare_restore(&saved,
    LIMIT+1),
    Err(C1ImmuneFault::Grant)));
    assert!(matches!(c.verify_c93(&v,
    94),
    Err(C1ImmuneFault::Cycle)));
    let mut other=specimen();
    let other_before=oracle(&other);
    assert!(matches!(c.verify_c93(&other,
    93),
    Err(C1ImmuneFault::Owner)));
    assert!(matches!(c.prepare_restore(&saved,
    LIMIT).unwrap().bind_to(&mut other,
    95),
    Err(C1ImmuneFault::Owner)));
    assert_eq!(oracle(&other),
    other_before);
    for bad in [saved[..saved.len()-1].to_vec(),
    {
        let mut b=saved.clone();
        b.push(0);
        b
    }
    ,
    {
        let mut b=saved.clone();
        b[0]^=1;
        b
    }
    ]{
        assert!(matches!(c.prepare_restore(&bad,
        LIMIT),
        Err(C1ImmuneFault::Image)));
        assert_eq!(oracle(&v),
        before);
    }
    let stage=c.prepare_restore(&saved,
    LIMIT).unwrap();
    let h=stage.retained_heap_bound();
    assert_eq!(needs.heap_request,
    h+needs.image_bytes);
    assert!(matches!(c.prepare_restore(&saved,
    h-1),
    Err(C1ImmuneFault::Grant)));
    assert!(matches!(c.prepare_restore(&saved,
    LIMIT).unwrap().bind_to(&mut v,
    94),
    Err(C1ImmuneFault::Cycle)));
    let stage=c.prepare_restore(&saved,
    LIMIT).unwrap();
    assert_eq!(oracle(&v),
    before);
    stage.bind_to(&mut v,
    95).unwrap().commit().unwrap();
    assert_eq!(oracle(&v),
    before);
    v.anomaly.error_history=VecDeque::with_capacity(8);
    v.anomaly.c1_error_empty_head_zero=C1EmptyOrigin::unknown();
    let invalid_before=oracle(&v);
    assert!(matches!(c.prepare_restore(&saved,
    LIMIT).unwrap().bind_to(&mut v,
    95),
    Err(C1ImmuneFault::UnknownEmptyHead)));
    assert_eq!(oracle(&v),
    invalid_before);
}
