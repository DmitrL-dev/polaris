//! Actual-type component controls only. No Organism, native call or imported row.
//! Private access freezes component inputs; every training row comes from real
//! world.apply -> controller commit -> CommittedForAif -> ResourceFactor update.
use super::*;
use super::super::{Action, Pending};
use super::super::mechanics::{NonabsorbingCertificate, TICKS_PER_ENERGY};
use crate::active_inference::resource::Error as FactorError;
use serde_json::{json, Value};

const CHECKS: [&str; 17] = [
    "available_prefix", "blocked_prefix", "old_budget_refusal_preserves_boundary",
    "old_full_batch_reserve_refusal", "idle_certificate_issue_is_pure",
    "paid_equal_max_idle_preflight", "absorption_decide_refused", "absorption_prior_refused",
    "first_idle_sealed_commit", "request_receipt_refused", "revision_receipt_refused",
    "atp_receipt_refused", "second_idle_sealed_prefix", "historical_receipts_still_valid",
    "duplicate_apply_refused", "duplicate_feedback_refused", "duplicate_feedback_retains_history",
];
fn check(ok: bool, name: &str, done: &mut Vec<&'static str>) -> Result<(), String> {
    if !ok { return Err(format!("component check failed: {name}")); }
    let expected = CHECKS.get(done.len()).ok_or("too many component checks")?;
    if *expected != name { return Err("component check order differs".into()); }
    done.push(*expected); Ok(())
}
fn map<T, E: std::fmt::Debug>(result: Result<T, E>) -> Result<T, String> {
    result.map_err(|e| format!("component: {e:?}"))
}
fn fixture(law: StationaryLaw) -> Result<ResourceSession, String> {
    map(ResourceSession::new_component(SessionConfig {
        binding_id: [31;32], epoch: 1, channel_seed: 73, environment_seed: 73,
        law, mode: EpistemicMode::Eta1,
        cost_bound: CostBound { max_paid_attempts: 2,
            minimum_post_attempt_atp_ticks: TICKS_PER_ENERGY },
    }, Metabolism::new(1000.0,1500.0), ActiveInferenceLoop::new(8,8,4)))
}
fn counts(s: &ResourceSession) -> Result<(u64,u64,u64), String> {
    map(s.aif.resource_factor.as_ref().ok_or("missing factor")?
        .validate_owner_boundary(&s.controller.owner_key, s.controller.world.revision(),
            &s.view().map_err(|e|format!("{e:?}"))?.stationary_context(), s.config.cost_bound))
}
fn boundary(s: &ResourceSession) -> Value {
    // Historical/ledger data only: retirement is intentionally omitted. The
    // final duplicate-feedback check separately requires controller.retired=true.
    json!({"metabolism":s.metabolism,"world":s.controller.world.checkpoint(&s.metabolism),
        "rows":s.controller.rows,"factor":s.aif.resource_factor,"policy":s.controller.rng.recipe(),
        "provider":s.provider.recipe(),"pending":s.controller.pending.is_some(),
        "feedback_pending":s.controller.aif_step.is_some()})
}
fn prefix(s: &mut ResourceSession) -> Result<Vec<Report>, String> {
    let mut reports=Vec::new();
    for _ in 0..2 { reports.push(map(s.step())?.0); }
    Ok(reports)
}

// Only this private fixture uses zero component context, exactly as the retained
// component chooser does. This grants no native endpoint or production bypass.
fn freeze_idle(s: &mut ResourceSession, step: PreparedResourceStep) -> Result<Choice,String> {
    let c=&s.controller;
    if c.retired || c.world.poison().is_some() { return Err("retired component".into()); }
    if c.pending.is_some() || c.aif_step.is_some() { return Err("pending component".into()); }
    if c.rows.len()>=MAX_ROWS || c.rows.len()>=EXPERIENCE_CAPACITY { return Err("component capacity".into()); }
    if c.last_choice_cycle.checked_add(1)!=Some(s.metabolism.cycle)
        || s.metabolism.cycle.checked_sub(c.activated_cycle)!=Some(c.rows.len()+1)
        || c.world.revision()!=c.rows.len() as u64 || c.rng.draw_count()!=3*c.rows.len() as u64
        || s.provider.count!=c.rows.len() as u64 { return Err("prospective component boundary".into()); }
    map(s.aif.preflight_resource(&s.controller.owner_key,s.controller.world.revision(),&step))?;
    s.controller.rows.try_reserve(1).map_err(|e|e.to_string())?;
    let mut rng=s.controller.rng.clone();let draws=map(rng.next_choice())?;
    let decision=map(s.aif.decide_resource(&s.controller.owner_key,s.controller.world.revision(),
        &step,LocalCapabilities {idle:true,absorption:false},draws.tie,true))?;
    let need=map(Need::observe(&s.metabolism))?;
    let choice=Choice {channel:super::super::ChannelKind::AifBetaResourceV1,
        sequence:s.controller.rows.len() as u64+1,cycle:s.metabolism.cycle,
        action:decision.action,reason:decision.reason,score:Some(decision.score),need};
    let mut context=vec![0.0;super::super::FIELD_LEN];context.extend_from_slice(&need.coordinates());
    s.controller.pending=Some(Pending {choice:choice.clone(),context,draws,
        memory_revision:s.controller.rows.len() as u64,atp_bits:s.metabolism.atp.to_bits(),
        capacity_bits:s.metabolism.atp_max.to_bits(),world_revision:s.controller.world.revision(),
        reserve_before:s.controller.world.reserve_ticks(),dissipated_before:s.controller.world.dissipated_ticks(),observed:None});
    s.controller.aif_step=Some(step);s.controller.rng=rng;s.controller.last_choice_cycle=s.metabolism.cycle;
    Ok(choice)
}
fn idle_step(s: &mut ResourceSession) -> Result<(Report,NonabsorbingCertificate),String> {
    map(s.require_quiescent())?;
    // Component cycle metadata only; this is not a physiological/native tick.
    s.metabolism.cycle=s.metabolism.cycle.checked_add(1).ok_or("cycle overflow")?;
    let certificate=map(s.controller.world.nonabsorbing_certificate(&s.metabolism,s.controller.world.revision()))?;
    let step=PreparedResourceStep {context:map(s.view())?.stationary_context(),certificate:certificate.clone().into()};
    freeze_idle(s,step)?;
    Ok((map(s.commit())?,certificate))
}

pub(super) fn run() -> Result<Value,String> {
    let mut done=Vec::new();
    let mut available=fixture(StationaryLaw::FullPass)?;
    let prior=available.aif.resource_factor.as_ref().ok_or("missing initial factor")?.clone();
    let mut initial_prospective=Metabolism::new(available.metabolism.atp,available.metabolism.atp_max);
    initial_prospective.cycle=1;
    let historical_request_certificate=map(available.controller.world.full_batch_certificate(&initial_prospective,0))?;
    let available_reports=prefix(&mut available)?;
    check(available_reports.iter().all(|r|r.actual.action==Action::RequestLocalAbsorption
        && r.actual.actual_received_ticks==10*TICKS_PER_ENERGY)
        && available.controller.world.reserve_ticks()==0 && counts(&available)?==(2,0,2),CHECKS[0],&mut done)?;
    let mut blocked=fixture(StationaryLaw::Blocked)?;let blocked_reports=prefix(&mut blocked)?;
    check(blocked_reports.iter().all(|r|r.actual.action==Action::RequestLocalAbsorption
        && r.actual.actual_received_ticks==0) && blocked.controller.world.reserve_ticks()==20*TICKS_PER_ENERGY
        && counts(&blocked)?==(0,2,2),CHECKS[1],&mut done)?;
    let mut blocked_prospective=Metabolism::new(blocked.metabolism.atp,blocked.metabolism.atp_max);
    blocked_prospective.cycle=blocked.metabolism.cycle+1;
    let full_batch_valid=blocked.controller.world.full_batch_certificate(&blocked_prospective,2).is_ok();
    let before=boundary(&blocked);let refusal=blocked.prepare();
    check(full_batch_valid && matches!(refusal,Err(Error::AifUnknown))
        && boundary(&blocked)==before,CHECKS[2],&mut done)?;
    // Actual retained full-batch method on the exhausted Available history.
    let mut prospective=Metabolism::new(available.metabolism.atp,available.metabolism.atp_max);
    prospective.cycle=available.metabolism.cycle+1;
    check(matches!(available.controller.world.full_batch_certificate(&prospective,2),
        Err(super::super::mechanics::Error::PreparationFailed)),CHECKS[3],&mut done)?;
    let before=boundary(&available);
    let certificate=map(available.controller.world.nonabsorbing_certificate(&prospective,2))?;
    check(boundary(&available)==before && certificate.revision()==2
        && certificate.atp_ticks()==map(Need::observe(&prospective))?.atp_ticks,CHECKS[4],&mut done)?;
    let step=PreparedResourceStep {context:map(available.view())?.stationary_context(),certificate:certificate.into()};
    check(available.aif.preflight_resource(&available.controller.owner_key,2,&step).is_ok(),CHECKS[5],&mut done)?;
    check(matches!(available.aif.decide_resource(&available.controller.owner_key,2,&step,
        LocalCapabilities {idle:true,absorption:true},0,true),Err(FactorError::NoCapability)),CHECKS[6],&mut done)?;
    check(matches!(available.aif.resource_factor.as_ref().ok_or("factor")?.previous_model_control(
        &prior,&available.controller.owner_key,2,&step,LocalCapabilities {idle:false,absorption:true},0),
        Err(FactorError::NoCapability)),CHECKS[7],&mut done)?;
    let prefix_rows=serde_json::to_value(&available.controller.rows).map_err(|e|e.to_string())?;
    let (first,first_certificate)=idle_step(&mut available)?;
    check(first.actual.action==Action::Idle && first.actual.actual_cost_ticks==0
        && first.actual.actual_received_ticks==0 && counts(&available)?==(2,0,2)
        && available.controller.rows.len()==3 && available.aif.resource_factor.as_ref().ok_or("factor")?.observation_count()==3,
        CHECKS[8],&mut done)?;
    let mut forged=first.actual;forged.action=Action::RequestLocalAbsorption;forged.outcome=super::super::mechanics::Outcome::Blocked;
    forged.actual_cost_ticks=TICKS_PER_ENERGY;
    check(first_certificate.validate_receipt(&forged).is_err(),CHECKS[9],&mut done)?;
    let mut altered=first.actual;altered.revision_after+=1;
    check(first_certificate.validate_receipt(&altered).is_err(),CHECKS[10],&mut done)?;
    let mut altered=first.actual;altered.atp_after_bits^=1;
    check(first_certificate.validate_receipt(&altered).is_err(),CHECKS[11],&mut done)?;
    let (second,second_certificate)=idle_step(&mut available)?;
    check(second.actual.action==Action::Idle && second.actual.actual_cost_ticks==0 && second.actual.actual_received_ticks==0
        && counts(&available)?==(2,0,2) && available.controller.rows.len()==4
        && available.aif.resource_factor.as_ref().ok_or("factor")?.observation_count()==4
        && available.controller.world.reserve_ticks()==0 && available.controller.rng.draw_count()==12
        && available.provider.count==4 && serde_json::to_value(&available.controller.rows[..2]).map_err(|e|e.to_string())?==prefix_rows,
        CHECKS[12],&mut done)?;
    check(first_certificate.validate_receipt(&first.actual).is_ok()
        && second_certificate.validate_receipt(&second.actual).is_ok()
        && historical_request_certificate.validate_receipt(&available_reports[0].actual).is_ok(),CHECKS[13],&mut done)?;
    let before=boundary(&available);
    check(available.controller.apply_aif_component(&mut available.metabolism,&mut available.aif,
        &second.choice,TransferCondition::Available).is_err() && boundary(&available)==before,CHECKS[14],&mut done)?;
    let refusal=available.controller.deliver_aif_commit(&mut available.aif,&second);
    check(refusal.is_err() && available.controller.retired,CHECKS[15],&mut done)?;
    check(boundary(&available)==before && first_certificate.validate_receipt(&first.actual).is_ok(),CHECKS[16],&mut done)?;
    Ok(json!({"status":"COMPONENT_CHECKS_PASSED","checks":done,"component_worlds":2,
        "component_effects":6,"organism_births":0,"native_calls":0,
        "scope":"actual types/sealed commits; component metadata only; no native authority or utility claim"}))
}
