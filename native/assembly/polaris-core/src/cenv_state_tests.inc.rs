// Source prepared only. These tests have NOT been compiled or executed.
// Synthetic qualification inputs; no native owner, nonce record or authority.
#[cfg(test)]
mod cenv_state_tests {
    use super::*;
    fn bytes<T:serde::Serialize>(v:&T)->Vec<u8>{let mut b=Vec::new();ciborium::into_writer(v,&mut b).unwrap();b}
    fn spec()->EnvironmentSpec {
        let h=|suffix:&str|GraphLife::checkpoint_hash(format!("CENV1-QUALIFICATION-v2|{suffix}").as_bytes());
        let mut s=EnvironmentSpec{schema:"polaris-cenv1-environment-spec-v2".into(),purpose:EnvironmentPurpose::Qualification,
            profile:CENV_PROFILE.into(),
            identity:h("synthetic-owner"),anchor_event_sha256:h("synthetic-event"),anchor_body_sha256:h("synthetic-body"),
            entropy_record_sha256:h("fixed-synthetic-record-not-owner-entropy"),activation_id:String::new(),
            anchor_cycle:436,probability_numerator:1,probability_denominator:200};
        s.activation_id=s.digest().unwrap().iter().map(|b|format!("{b:02x}")).collect();s
    }
    fn world()->World {let mut w=a1_world("G3_seasons",1);w.tox=[true,false];w}
    #[test]
    fn cenv_purpose_changes_domain_even_for_identical_anchor_and_entropy_digest(){
        let qualification=spec();
        qualification.validate_purpose(EnvironmentPurpose::Qualification).unwrap();
        assert!(qualification.validate_purpose(EnvironmentPurpose::Native).is_err());
        let mut native=qualification.clone();native.purpose=EnvironmentPurpose::Native;
        assert_ne!(qualification.digest().unwrap(),native.digest().unwrap());
        // Merely changing purpose invalidates the existing activation binding.
        assert!(native.validate().is_err());
        native.activation_id=native.digest().unwrap().iter().map(|b|format!("{b:02x}")).collect();
        native.validate_purpose(EnvironmentPurpose::Native).unwrap();
        assert!(native.validate_purpose(EnvironmentPurpose::Qualification).is_err());
    }
    #[test]
    fn cenv_missing_or_unknown_purpose_is_not_a_native_default(){
        let value=serde_json::to_value(spec()).unwrap();
        let mut missing=value.clone();missing.as_object_mut().unwrap().remove("purpose");
        assert!(serde_json::from_value::<EnvironmentSpec>(missing).is_err());
        let mut unknown=value;unknown["purpose"]=serde_json::json!("unrecognized");
        assert!(serde_json::from_value::<EnvironmentSpec>(unknown).is_err());
    }
    #[test]
    fn cenv_initialization_does_not_draw_and_spec_is_strict(){
        let s=spec();let a=EnvironmentState::new(&s).unwrap();
        a.validate(436,[true,false]).unwrap();
        assert_eq!(a.rng.counter,0);assert_eq!(a.rng.idx,8);assert!(a.last_transition.is_none());
        let mut bad=s.clone();bad.probability_numerator=2;assert!(bad.validate().is_err());
        let mut bad=s.clone();bad.activation_id="0".repeat(64);assert!(bad.validate().is_err());
        let mut bad=s;bad.identity="é".repeat(32);assert!(bad.validate().is_err());
    }
    #[test]
    fn cenv_roundtrip_across_rng_blocks_preserves_next_transition(){
        let s=spec();let mut a=EnvironmentState::new(&s).unwrap();let mut w=world();
        for t in 437..=460 {
            let raw=bytes(&a);let mut restored:EnvironmentState=ciborium::from_reader(raw.as_slice()).unwrap();
            let mut other=world();other.tox=w.tox;
            a.advance(&mut w,t).unwrap();restored.advance(&mut other,t).unwrap();
            assert_eq!(bytes(&a),bytes(&restored));assert_eq!(w.tox,other.tox);
            assert_eq!(a.draw_count,(t-436) as u64);
        }
    }
    #[test]
    fn cenv_clock_refusal_draws_zero_dead_at_base_draws_once(){
        let mut a=EnvironmentState::new(&spec()).unwrap();let w=world();
        let mut agent=nrgraph_agent(Family::Seasons,"CENV1-QUALIFICATION-v2|clock");
        let mut sim=GraphSim::new(&w,&mut agent);sim.t=436;sim.atp=0.5;
        let before=bytes(&a);
        assert!(step_until_transition(&mut sim,&mut agent,false,&mut |_,_,_|panic!("policy must not run"),436,
            &mut |w,t|a.advance(w,t)).unwrap().is_none());
        assert_eq!(bytes(&a),before);assert_eq!(sim.t,436);
        step_until_transition(&mut sim,&mut agent,false,&mut |_,_,_|panic!("DeadAtBase must not observe"),500,
            &mut |w,t|a.advance(w,t)).unwrap();
        assert!(sim.dead);assert_eq!(sim.t,437);assert_eq!(a.draw_count,1);
        let saved=bytes(&a);
        step_until_transition(&mut sim,&mut agent,false,&mut |_,_,_|panic!("dead must not observe"),500,
            &mut |w,t|a.advance(w,t)).unwrap();
        assert_eq!(bytes(&a),saved);
    }
    #[test]
    fn cenv_oracle_refuses_before_rng_clock_cost_or_pending(){
        let mut state=EnvironmentState::new(&spec()).unwrap();let w=world();
        let mut agent=nrgraph_agent(Family::Seasons,"CENV1-QUALIFICATION-v2|oracle");
        let mut sim=GraphSim::new(&w,&mut agent);sim.t=436;agent.oracle=true;
        let before=(bytes(&state),bytes(&sim),bytes(&agent));
        assert!(public_step_until_transition(&mut sim,&mut agent,false,&mut |_,_|panic!("oracle policy"),500,
            &mut |w,t|state.advance(w,t)).is_err());
        assert_eq!(before,(bytes(&state),bytes(&sim),bytes(&agent)));
    }
    #[test]
    fn cenv_corrupt_rng_and_trace_are_rejected(){
        let mut s=EnvironmentState::new(&spec()).unwrap();let mut w=world();s.advance(&mut w,437).unwrap();
        let raw=bytes(&s);
        let restore=||ciborium::from_reader::<EnvironmentState,_>(raw.as_slice()).unwrap();
        let mut b=restore();b.rng.counter+=1;assert!(b.validate(437,w.tox).is_err());
        let mut b=restore();b.rng.idx=0;assert!(b.validate(437,w.tox).is_err());
        let mut b=restore();b.rng.key[0]^=1;assert!(b.validate(437,w.tox).is_err());
        let mut b=restore();b.rng.buf[0]=f64::NAN;assert!(b.validate(437,w.tox).is_err());
        let mut b=restore();b.rng.buf[7]=0.125;assert!(b.validate(437,w.tox).is_err());
        let mut b=restore();b.last_transition.as_mut().unwrap().draw_index=u64::MAX;assert!(b.validate(437,w.tox).is_err());
        let mut b=restore();b.last_transition.as_mut().unwrap().swapped^=true;assert!(b.validate(437,w.tox).is_err());
    }
}
