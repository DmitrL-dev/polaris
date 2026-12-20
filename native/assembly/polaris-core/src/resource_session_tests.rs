//! New component ecology/session qualifications. No Organism or native lifecycle.
use super::*;
use crate::active_inference::{ActiveInferenceLoop, resource::CostBound};
use crate::internal_resource_choice::{Action, Outcome};
use crate::internal_resource_choice::mechanics::TICKS_PER_ENERGY;
use crate::metabolism::Metabolism;
const ID: [u8;32] = [7;32];
const EPOCH: u64 = 1;

fn fixture(law: StationaryLaw, mode: EpistemicMode) -> ResourceSession {
    ResourceSession::new_component(SessionConfig { binding_id: ID, epoch: EPOCH,
        channel_seed: 73, environment_seed: 73, law, mode,
        cost_bound: CostBound { max_paid_attempts: 32,
            minimum_post_attempt_atp_ticks: TICKS_PER_ENERGY } },
        Metabolism::new(100.0, 1500.0), ActiveInferenceLoop::new(8,8,4)).unwrap()
}
fn binding(s: &ResourceSession) -> SessionBinding {
    SessionBinding { binding_id: ID, epoch: EPOCH, completed_cycle: s.metabolism().cycle }
}
fn resume(s: &ResourceSession) -> ResourceSession {
    ResourceSession::restore_json(&s.checkpoint_json().unwrap(), binding(s)).unwrap()
}
fn paired_continuation(a: &mut ResourceSession, b: &mut ResourceSession, steps: usize) {
    assert_eq!(a.checkpoint_json().unwrap(), b.checkpoint_json().unwrap());
    for _ in 0..steps {
        let x=a.step().unwrap(); let y=b.step().unwrap();
        assert_eq!(x,y);
        assert_eq!(a.policy_draw_count(),b.policy_draw_count());
        assert_eq!(a.environment_draw_count(),b.environment_draw_count());
        assert_eq!(a.checkpoint_json().unwrap(),b.checkpoint_json().unwrap());
    }
}

#[test]
fn prepared_zero_row_profile_survives_composite_resume_without_legacy_downgrade() {
    let mut live=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    assert_eq!(live.committed_count(),0);
    assert!(serde_json::to_vec(live.active_inference()).is_err());
    let mut restored=resume(&live);
    assert!(restored.active_inference().resource_profile_present());
    paired_continuation(&mut live,&mut restored,3);
}

#[test]
fn genuine_failure_prefix_has_exact_uninterrupted_and_resumed_continuation() {
    let mut live=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    let(r,_)=live.step().unwrap();
    assert_eq!(r.actual.outcome,Outcome::Blocked);
    assert_eq!(live.metabolism().atp,99.0);
    let mut restored=resume(&live);
    paired_continuation(&mut live,&mut restored,7);
}

#[test]
fn genuine_success_prefix_resumes_remaining_source_without_refill() {
    let mut live=fixture(StationaryLaw::FullPass,EpistemicMode::Eta1);
    let(r,_)=live.step().unwrap();
    assert_eq!(r.actual.actual_received_ticks,10*TICKS_PER_ENERGY);
    assert_eq!(r.actual.reserve_after_ticks,10*TICKS_PER_ENERGY);
    let mut restored=resume(&live);
    paired_continuation(&mut live,&mut restored,1);
    assert_eq!(live.metabolism().atp,118.0);
    for s in [&mut live,&mut restored] {
        assert!(s.prepare().is_err());
        assert_eq!(s.committed_count(),2);
        assert_eq!(s.policy_draw_count(),6);
        assert_eq!(s.environment_draw_count(),2);
        assert_eq!(s.metabolism().atp,118.0);
    }
}

#[test]
fn current_public_view_is_identical_across_hidden_laws_and_omits_provider_secrets() {
    let laws=[StationaryLaw::Blocked,StationaryLaw::FullPass,
        StationaryLaw::Scarce,StationaryLaw::Permeable];
    let mut expected=None;
    for law in laws {
        let s=fixture(law,EpistemicMode::Eta1);
        let bytes=serde_json::to_vec(&s.view().unwrap()).unwrap();
        if let Some(previous)=&expected {assert_eq!(&bytes,previous);} else {expected=Some(bytes.clone());}
        let value:serde_json::Value=serde_json::from_slice(&bytes).unwrap();
        let names=value.as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>();
        for hidden in ["law","seed","environment_seed","draw","condition","probability"] {
            assert!(!names.contains(&hidden));
        }
        assert_eq!(s.policy_draw_count(),0);
        assert_eq!(s.environment_draw_count(),0);
    }
}

#[test]
fn pending_choice_precedes_hidden_draw_and_checkpoint_cannot_drop_it() {
    let mut s=fixture(StationaryLaw::FullPass,EpistemicMode::Eta1);
    let frozen=s.prepare().unwrap();
    assert_eq!(frozen.choice.action,Action::RequestLocalAbsorption);
    assert_eq!(s.policy_draw_count(),3);
    assert_eq!(s.environment_draw_count(),0);
    assert_eq!(s.metabolism().atp,100.0);
    assert!(s.checkpoint_json().is_err());
    assert!(s.prepare().is_err());
    let r=s.commit().unwrap();
    assert_eq!(r.choice,frozen.choice);
    assert_eq!(s.environment_draw_count(),1);
    assert_eq!(s.metabolism().atp,109.0);
    assert!(s.commit().is_err());
    assert_eq!(s.committed_count(),1);
    assert_eq!(s.environment_draw_count(),1);
    assert_eq!(s.metabolism().atp,109.0);
}

#[test]
fn idle_still_advances_exactly_one_environment_draw_without_physical_cost() {
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta0);
    let mut requests=0;let mut idle=0;
    for _ in 0..20 {
        let(r,d)=s.step().unwrap();
        assert_eq!(d.epistemic_coefficient,0.0);
        if r.choice.action==Action::Idle {
            idle+=1;assert_eq!(r.actual.actual_cost_ticks,0);
            assert_eq!(r.actual.actual_received_ticks,0);
        } else {requests+=1;}
    }
    assert!(idle>0); // direct consequence of declared eta0/binary cost, no tuned seed.
    assert_eq!(s.environment_draw_count(),20);
    assert_eq!(s.policy_draw_count(),60);
    assert_eq!(s.metabolism().atp,100.0-requests as f32);
}

#[test]
fn matched_eta_modes_and_sham_have_truthful_scores_and_separate_real_ledgers() {
    let mut eta1=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    let mut eta0=fixture(StationaryLaw::Blocked,EpistemicMode::Eta0);
    let mut sham=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    for _ in 0..20 {
        let(r1,d1)=eta1.step().unwrap();let(r0,d0)=eta0.step().unwrap();
        let(rs,ds)=sham.step().unwrap();
        assert_eq!((&r1,&d1),(&rs,&ds));
        assert_eq!(d1.total_request_minus_idle,
            d1.extrinsic_request_minus_idle-d1.parameter_information_nats);
        assert_eq!(d0.total_request_minus_idle,d0.extrinsic_request_minus_idle);
        assert_eq!(r1.actual.actual_received_ticks,0);
        assert_eq!(r0.actual.actual_received_ticks,0);
        assert_eq!(eta1.environment_draw_count(),eta0.environment_draw_count());
    }
    // No assertion that curiosity must improve ATP or win a fixed action count.
    assert_eq!(eta1.checkpoint_json().unwrap(),sham.checkpoint_json().unwrap());
}

#[test]
fn research_laws_resume_with_preserved_rng_and_never_refill() {
    for law in [StationaryLaw::Scarce,StationaryLaw::Permeable] {
        let mut live=fixture(law,EpistemicMode::Eta1);
        live.step().unwrap();
        let mut restored=resume(&live);
        paired_continuation(&mut live,&mut restored,1);
    }
}

#[test]
fn foreign_external_binding_epoch_and_completed_cycle_are_rejected() {
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    s.step().unwrap();let bytes=s.checkpoint_json().unwrap();
    let good=binding(&s);
    for wrong in [SessionBinding{binding_id:[8;32],epoch:good.epoch,completed_cycle:good.completed_cycle},
        SessionBinding{binding_id:good.binding_id,epoch:2,completed_cycle:good.completed_cycle},
        SessionBinding{binding_id:good.binding_id,epoch:good.epoch,completed_cycle:good.completed_cycle+1}] {
        assert!(ResourceSession::restore_json(&bytes,wrong).is_err());
    }
    assert_eq!(bytes,s.checkpoint_json().unwrap());
}

#[test]
fn checkpoint_input_bound_and_invalid_json_fail_without_a_fresh_session() {
    let s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    for bytes in [b"{}".to_vec(),vec![b' ';16*1024*1024+1],b"null".to_vec()] {
        assert!(ResourceSession::restore_json(&bytes,binding(&s)).is_err());
    }
}

#[test]
fn required_factor_and_replay_inconsistent_physics_or_evidence_cannot_be_dropped() {
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    s.step().unwrap();
    let original:serde_json::Value=serde_json::from_slice(&s.checkpoint_json().unwrap()).unwrap();
    let mut missing=original.clone();
    assert!(missing["current"].as_object_mut().unwrap().remove("resource_factor").is_some());
    assert!(ResourceSession::restore_json(&serde_json::to_vec(&missing).unwrap(),binding(&s)).is_err());
    for path in ["/current/resource_factor/failures",
        "/current/controller/world/reserve_ticks",
        "/current/controller/rows/0/actual/actual_cost_ticks",
        "/binding/completed_cycle"] {
        let mut altered=original.clone();
        let slot=altered.pointer_mut(path).expect("required frozen schema field");
        let value=slot.as_u64().expect("unsigned physical count");
        *slot=serde_json::json!(value+1);
        assert!(ResourceSession::restore_json(&serde_json::to_vec(&altered).unwrap(),binding(&s)).is_err(),"{path}");
    }
    assert_eq!(original,serde_json::from_slice::<serde_json::Value>(&s.checkpoint_json().unwrap()).unwrap());
}

#[test]
fn initial_and_current_rng_recipes_are_independently_required_and_replayed() {
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);s.step().unwrap();
    let original:serde_json::Value=serde_json::from_slice(&s.checkpoint_json().unwrap()).unwrap();
    for paths in [
        &["/initial/provider_rng/seed"][..],
        &["/current/provider/rng/count","/current/provider/rng/draw_count"][..],
        &["/current/controller/rng/count"][..],
    ] {
        let mut altered=original.clone();
        let path=paths.iter().copied().find(|p| altered.pointer(p).is_some()).expect("required RNG recipe field");
        let slot=altered.pointer_mut(path).unwrap();
        *slot=serde_json::json!(slot.as_u64().unwrap()+1);
        assert!(ResourceSession::restore_json(&serde_json::to_vec(&altered).unwrap(),binding(&s)).is_err(),"{path}");
    }
    for section in ["initial","current"] {
        let mut altered=original.clone();
        let name=if section=="initial" {"provider_rng"} else {"provider"};
        assert!(altered[section].as_object_mut().unwrap().remove(name).is_some());
        assert!(ResourceSession::restore_json(&serde_json::to_vec(&altered).unwrap(),binding(&s)).is_err());
    }
}

#[test]
fn pure_same_query_controls_do_not_consume_a_draw_or_create_an_experience() {
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    s.step().unwrap();
    let before=s.checkpoint_json().unwrap();
    let(eta1,eta0,sham)=s.next_choice_controls().unwrap();
    assert_eq!(eta1,sham);
    assert_eq!(eta1.predicted_success,eta0.predicted_success);
    assert_eq!(eta1.extrinsic_request_minus_idle,eta0.extrinsic_request_minus_idle);
    assert_eq!(eta1.parameter_information_nats,eta0.parameter_information_nats);
    assert_eq!(eta1.epistemic_coefficient,1.0);
    assert_eq!(eta0.epistemic_coefficient,0.0);
    assert_eq!(before,s.checkpoint_json().unwrap());
}

#[test]
fn replay_consistency_is_explicitly_not_exclusive_custody_or_anti_fork() {
    let s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    let bytes=s.checkpoint_json().unwrap();let expected=binding(&s);
    let mut first=ResourceSession::restore_json(&bytes,expected).unwrap();
    let mut second=ResourceSession::restore_json(&bytes,binding(&s)).unwrap();
    assert_eq!(first.step().unwrap(),second.step().unwrap());
    // Both pure components coexist. No claim that either became a live owner.
    assert_eq!(first.committed_count(),1);assert_eq!(second.committed_count(),1);
}

#[test]
fn post_draw_feedback_preflight_failure_retires_and_never_redraws() {
    let mut s=fixture(StationaryLaw::FullPass,EpistemicMode::Eta1);
    s.prepare().unwrap();
    // Private fault fixture: remove the prepared model to exercise the actual
    // commit error path after provider sampling. No receipt or effect is forged.
    s.aif.resource_factor=None;
    assert!(s.commit().is_err());
    assert_eq!(s.environment_draw_count(),1);
    assert_eq!(s.committed_count(),0);
    assert_eq!(s.metabolism().atp,100.0);
    assert!(s.controller.retired);
    assert!(s.checkpoint_json().is_err());
    assert!(s.commit().is_err());
    assert!(s.prepare().is_err());
    assert_eq!(s.environment_draw_count(),1);
    assert_eq!(s.policy_draw_count(),3);
    assert_eq!(s.metabolism().atp,100.0);
}

#[test]
fn post_effect_failure_preserves_real_receipt_and_advanced_provider_without_retry() {
    let mut s=fixture(StationaryLaw::FullPass,EpistemicMode::Eta1);
    s.prepare().unwrap();
    assert!(s.controller.rows.is_empty());
    // Lose ONLY the empty pre-reserved slot in a private fault fixture. The real
    // mechanics then commits; the existing post-effect allocation guard fails.
    s.controller.rows=Vec::new();
    assert!(s.commit().is_err());
    assert!(s.controller.retired);
    assert_eq!(s.environment_draw_count(),1);
    assert_eq!(s.controller.world.revision(),1);
    assert_eq!(s.metabolism().atp,109.0);
    let retained=s.controller.pending.as_ref().unwrap().observed.unwrap();
    assert_eq!(retained.actual_received_ticks,10*TICKS_PER_ENERGY);
    assert_eq!(retained.actual_cost_ticks,TICKS_PER_ENERGY);
    assert_eq!(retained.reserve_after_ticks,10*TICKS_PER_ENERGY);
    assert_eq!(s.active_inference().resource_factor.as_ref().unwrap().observation_count(),0);
    assert!(s.commit().is_err());assert!(s.prepare().is_err());assert!(s.checkpoint_json().is_err());
    assert_eq!(s.environment_draw_count(),1);
    assert_eq!(s.metabolism().atp,109.0);
    assert_eq!(s.controller.pending.as_ref().unwrap().observed,Some(retained));
}

#[test]
fn both_research_laws_have_matched_eta_modes_and_sham_until_first_domain_stop() {
    for law in [StationaryLaw::Scarce,StationaryLaw::Permeable] {
        let mut eta1=fixture(law,EpistemicMode::Eta1);
        let mut eta0=fixture(law,EpistemicMode::Eta0);
        let mut sham=fixture(law,EpistemicMode::Eta1);
        let mut steps=0;let mut successes1=0;let mut successes0=0;
        for _ in 0..16 {
            let a=eta1.next_choice_controls();let b=eta0.next_choice_controls();let c=sham.next_choice_controls();
            // Truncate the paired window before another effect when any arm
            // leaves the certified/budgeted domain. Never refill or retry.
            let (Ok(a),Ok(b),Ok(c))=(a,b,c) else {break;};
            let(r1,d1)=eta1.step().unwrap();let(r0,d0)=eta0.step().unwrap();let(rs,ds)=sham.step().unwrap();
            assert_eq!(d1,a.0);assert_eq!(d0,b.1);assert_eq!(ds,c.0);
            assert_eq!((&r1,&d1),(&rs,&ds));
            assert_eq!(d1.total_request_minus_idle,d1.extrinsic_request_minus_idle-d1.parameter_information_nats);
            assert_eq!(d0.total_request_minus_idle,d0.extrinsic_request_minus_idle);
            successes1+=usize::from(r1.actual.actual_received_ticks==10*TICKS_PER_ENERGY);
            successes0+=usize::from(r0.actual.actual_received_ticks==10*TICKS_PER_ENERGY);
            steps+=1;
            assert_eq!(eta1.environment_draw_count(),steps);
            assert_eq!(eta0.environment_draw_count(),steps);
            assert_eq!(sham.environment_draw_count(),steps);
        }
        assert!(steps>0);assert!(successes1<=2 && successes0<=2);
        assert_eq!(eta1.checkpoint_json().unwrap(),sham.checkpoint_json().unwrap());
        // These fixed laws/seeds do not assert an ATP advantage or action-count win.
    }
}

#[test]
fn provider_has_versioned_nonzero_chacha_stream_while_policy_stays_qualified_stream_zero() {
    use rand::{RngCore,SeedableRng};
    let mut reference=rand_chacha::ChaCha12Rng::seed_from_u64(73);
    assert_eq!(reference.get_stream(),0);
    let mut policy=PolicyRng::new(73);
    for _ in 0..4 {
        let d=policy.next_choice().unwrap();
        assert_eq!(d.explore,reference.next_u64());
        assert_eq!(d.tie,reference.next_u64());
        assert_eq!(d.babble,reference.next_u64());
    }
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);
    let domain=u64::from_le_bytes(*b"ResEnvV1");assert_ne!(domain,0);
    assert_eq!(s.provider.rng.get_stream(),domain);
    assert_eq!(s.provider.rng.get_word_pos(),0);
    s.step().unwrap();
    assert_eq!(s.provider.rng.get_stream(),domain);
    assert_eq!(s.provider.rng.get_word_pos(),2);
    let value:serde_json::Value=serde_json::from_slice(&s.checkpoint_json().unwrap()).unwrap();
    for path in ["/initial/provider_rng","/current/provider/rng"] {
        let r=value.pointer(path).unwrap();
        assert_eq!(r["domain"],"polaris-resource-provider-v1");
        assert_eq!(r["stream"].as_u64(),Some(domain));
        assert_eq!(r["seed"].as_u64(),Some(73));
    }
    let mut wrong=value.clone();wrong["current"]["provider"]["rng"]["stream"]=serde_json::json!(0);
    assert!(ResourceSession::restore_json(&serde_json::to_vec(&wrong).unwrap(),binding(&s)).is_err());
}

#[test]
fn session_budget_and_floor_predraw_refusal_preserve_complete_boundary() {
    for (atp,max_paid,floor,commit_prefix) in [(100.0,1,TICKS_PER_ENERGY,true),(1.0,32,TICKS_PER_ENERGY,false)] {
        let mut s=ResourceSession::new_component(SessionConfig {binding_id:ID,epoch:EPOCH,
            channel_seed:73,environment_seed:73,law:StationaryLaw::Blocked,mode:EpistemicMode::Eta1,
            cost_bound:CostBound {max_paid_attempts:max_paid,minimum_post_attempt_atp_ticks:floor}},
            Metabolism::new(atp,1500.0),ActiveInferenceLoop::new(8,8,4)).unwrap();
        if commit_prefix {s.step().unwrap();}
        let before=s.checkpoint_json().unwrap();let cycle=s.metabolism().cycle;
        let draws=(s.policy_draw_count(),s.environment_draw_count());
        assert!(s.next_choice_controls().is_err());
        assert!(s.prepare().is_err());
        assert_eq!(s.metabolism().cycle,cycle);
        assert_eq!((s.policy_draw_count(),s.environment_draw_count()),draws);
        assert_eq!(before,s.checkpoint_json().unwrap());
    }
}

#[test]
fn session_schema_and_more_than_sixty_four_rows_are_rejected_before_publication() {
    let mut s=fixture(StationaryLaw::Blocked,EpistemicMode::Eta1);s.step().unwrap();
    let original:serde_json::Value=serde_json::from_slice(&s.checkpoint_json().unwrap()).unwrap();
    for path in ["/schema","/mechanics_schema","/model_schema","/current/controller/schema","/current/provider/schema"] {
        let mut wrong=original.clone();*wrong.pointer_mut(path).unwrap()=serde_json::json!(999);
        assert!(ResourceSession::restore_json(&serde_json::to_vec(&wrong).unwrap(),binding(&s)).is_err());
    }
    let mut too_many=original.clone();
    let row=too_many["current"]["controller"]["rows"][0].clone();
    too_many["current"]["controller"]["rows"]=serde_json::Value::Array(vec![row;65]);
    assert!(ResourceSession::restore_json(&serde_json::to_vec(&too_many).unwrap(),binding(&s)).is_err());
    assert_eq!(original,serde_json::from_slice::<serde_json::Value>(&s.checkpoint_json().unwrap()).unwrap());
}
