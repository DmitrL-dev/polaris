//! NBRIDGE1: actual component payment through the shared native percept checks.
//! No Organism construction, native execution or NCA calls.
use super::*;
use crate::internal_resource_choice::{Error, resource_percept, boundary_debit};

fn owner(case:u8)->Owner {Owner::new_config(case,128.0,StationaryLaw::FullPass,8,true)}
fn metadata(o:&Owner)->Result<Value,Error> {
    resource_percept::observe_component(&o.session.controller,&o.session.metabolism)
        .map(|m|serde_json::to_value(m).unwrap())
}
fn frame(o:&Owner,label:&str)->Value {
    let observation=match metadata(o) {Ok(v)=>json!({"ok":v}),Err(e)=>json!({"error":format!("{e:?}")})};
    json!({"label":label,"state":o.state(),"percept":observation})
}
fn refusal<T:std::fmt::Debug>(o:&mut Owner,label:&str,args:Value,expected:Fault,
    f:impl FnOnce(&mut Owner)->R<T>)->Value {
    let before=o.state(); let error=f(o).unwrap_err(); let after=o.state();
    assert_eq!(error,expected); assert_eq!(before,after);
    json!({"case":label,"args":args,"result_ok":false,"error":format!("{error:?}"),
        "before":before,"after":after})
}

pub fn run()->Value {
    let mut cases=Vec::new();
    let mut o=owner(91); let mut frames=vec![frame(&o,"initial")];
    let old=prefix(&mut o); let original=o.history(1).unwrap().unwrap();
    let first_percept=metadata(&o).unwrap(); let acquired=o.factor();
    frames.push(frame(&o,"before_damage"));
    o.damage().unwrap(); let intent=o.intent();
    let repair=o.repair(901,intent.clone(),RepairFault::None).unwrap();
    assert_eq!(repair.stage,Stage::Activated); assert_eq!(o.session.metabolism.atp,135.0);
    assert_eq!(o.history(1).unwrap().unwrap().actual,original.actual);
    assert_eq!(o.factor(),acquired);
    let after_percept=metadata(&o).unwrap();
    assert_eq!(first_percept["previous"],after_percept["previous"]);
    assert_eq!(after_percept["need"]["atp_ticks"],json!(135*TICKS_PER_ENERGY));
    frames.push(frame(&o,"paid_repair_before_new_feedback"));
    let stable=o.state();
    let duplicate=o.repair(901,intent.clone(),RepairFault::None).unwrap();
    assert_eq!(duplicate,repair);
    assert_eq!(o.state(),stable);
    let duplicate_control=json!({"case":"duplicate_repair","args":{"id":901,"intent":intent},
        "result_ok":true,"result":duplicate,"before":stable,"after":o.state()});
    let old_token_control=refusal(&mut o,"old_token",json!({"token":old,"id":2}),Fault::Revoked,
        |o|o.dispatch(old,2,ActionFault::None));
    let checkpoint_before=o.state(); let checkpoint=o.session.checkpoint_data().err().unwrap();
    assert_eq!(checkpoint,Error::IncompatibleCheckpoint); assert_eq!(o.state(),checkpoint_before);
    let checkpoint_control=json!({"case":"legacy_checkpoint","args":{},"result_ok":false,
        "error":format!("{checkpoint:?}"),"before":checkpoint_before,"after":o.state()});
    let corruptions=boundary_debit::qualify_bad_journal(&mut o.session.controller,&o.session.metabolism);
    assert_eq!(o.state(),stable);
    // Test-only invalid capabilities; production has exactly one constructor,
    // inside repair_inner after all endpoint/pending checks. None is published.
    let mut invalid_authorizations=Vec::new();
    for label in ["foreign_world","foreign_custody","foreign_epoch"] {
        let mut a=RepairAuthorization {owner_key:o.session.controller.owner_key.clone(),
            world:o.world,custody:o.custody,epoch:o.session.config.epoch,id:902,old:1,new:2};
        match label {"foreign_world"=>a.world[0]^=1,"foreign_custody"=>a.custody+=1,_=>a.epoch+=1};
        let before=o.state(); let args=json!({"owner_key":a.owner_key,"world":a.world,
            "custody":a.custody,"epoch":a.epoch,"id":a.id,"old":a.old,"new":a.new});
        let error=o.session.controller.pay_repair_boundary(&mut o.session.metabolism,a).unwrap_err();
        assert_eq!(error,Error::OwnerMismatch); assert_eq!(before,o.state());
        invalid_authorizations.push(json!({"case":label,"args":args,"result_ok":false,
            "error":format!("{error:?}"),"before":before,"after":o.state(),"unchanged":true}));
    }
    let new=o.token().unwrap(); assert_ne!(old,new);
    o.dispatch(new,2,ActionFault::None).unwrap();
    let second=o.history(2).unwrap().unwrap();
    assert_eq!(second.actual.action,Action::RequestLocalAbsorption);
    assert_eq!(second.actual.actual_received_ticks,10*TICKS_PER_ENERGY);
    assert_eq!(o.session.metabolism.atp,144.0);
    assert_eq!(o.history(1).unwrap().unwrap().actual,original.actual);
    assert!(metadata(&o).is_ok()); // prior revision's repair is not charged twice
    frames.push(frame(&o,"new_endpoint_effect_and_feedback"));
    cases.push(json!({"case":"paid_boundary_and_new_effect","frames":frames,
        "repair_receipt":repair,"first_receipt":original.actual,"second_receipt":second.actual,
        "corruptions":corruptions,"invalid_authorizations":invalid_authorizations,
        "controls":[duplicate_control,old_token_control,checkpoint_control],
        "duplicate_repair_unchanged":true,"old_token_rejected":true,"legacy_checkpoint_refused":true}));

    let mut o=owner(92); prefix(&mut o); let before=frame(&o,"before_untracked_debit");
    o.session.metabolism.drain(0.5); // Deliberate invalid external effect, retained.
    assert!(matches!(metadata(&o),Err(Error::Mismatch)));
    o.damage().unwrap(); let intent=o.intent();
    let rejected=refusal(&mut o,"untracked_repair",json!({"id":902,"intent":intent}),Fault::Uncertain,
        |o|o.repair(902,intent,RepairFault::None));
    cases.push(json!({"case":"untracked_debit_refused","injected_unledgered_debit_ticks":TICKS_PER_ENERGY/2,
        "frames":[before,frame(&o,"invalid_debit_retained_no_repair")],"controls":[rejected]}));

    let mut o=owner(93); let t=o.token().unwrap();
    assert_eq!(o.dispatch(t,1,ActionFault::AfterEffect),Err(Fault::Interrupted));
    assert_eq!(o.session.metabolism.atp,137.0);
    assert!(matches!(metadata(&o),Err(Error::Pending)));
    o.damage().unwrap(); let intent=o.intent();
    let rejected=refusal(&mut o,"pending_repair",json!({"id":903,"intent":intent}),Fault::Pending,
        |o|o.repair(903,intent,RepairFault::None));
    let unsettled=frame(&o,"effect_real_feedback_pending");
    let before=o.state(); let receipt=o.settle(1).unwrap().unwrap();
    let settlement=json!({"case":"lawful_settlement","args":{"id":1},"result_ok":true,
        "result":receipt,"before":before,"after":o.state()});
    assert_eq!(o.session.metabolism.atp,137.0); assert!(metadata(&o).is_ok());
    assert_eq!(o.session.controller.rows.len(),1);
    cases.push(json!({"case":"pending_effect_then_lawful_settlement",
        "frames":[unsettled,frame(&o,"settled_once_still_damaged")],"receipt":receipt.actual,
        "controls":[rejected,settlement]}));

    let mut o=owner(94); let t=o.token().unwrap();
    assert_eq!(o.dispatch(t,1,ActionFault::AfterCost),Err(Fault::Uncertain));
    assert_eq!(o.session.metabolism.atp,127.0);
    assert!(matches!(metadata(&o),Err(Error::Retired)));
    o.damage().unwrap(); let intent=o.intent();
    let rejected=refusal(&mut o,"poison_repair",json!({"id":904,"intent":intent}),Fault::Pending,
        |o|o.repair(904,intent,RepairFault::None));
    let settlement=refusal(&mut o,"poison_settlement",json!({"id":1}),Fault::Uncertain,|o|o.settle(1));
    cases.push(json!({"case":"partial_paid_poison_not_repaired",
        "frames":[frame(&o,"cost_retained_no_fabricated_receipt")],"controls":[rejected,settlement]}));

    let mut o=owner(95); o.session.controller.retired=true; // explicit latch fault injection
    assert!(matches!(metadata(&o),Err(Error::Retired)));
    o.damage().unwrap(); let intent=o.intent();
    let rejected=refusal(&mut o,"retired_repair",json!({"id":905,"intent":intent}),Fault::Uncertain,
        |o|o.repair(905,intent,RepairFault::None));
    cases.push(json!({"case":"retired_latch_not_reset","frames":[frame(&o,"retired_no_payment")],
        "controls":[rejected]}));
    json!({"protocol":"NBRIDGE1","scope":"shared native validator, component execution only",
        "component_fixtures":5,"organism_births":0,"native_calls":0,"nca_calls":0,
        "price_ticks":PRICE,"ticks_per_atp":TICKS_PER_ENERGY,"cases":cases})
}
