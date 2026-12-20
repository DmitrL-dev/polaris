// Source only: NOT_COMPILED / NOT_RUN. No real owner, entropy file, Lease or RNG.
#[cfg(test)]
mod cenv_contract_tests {
    use super::*;
    fn fixture(purpose:graph::EnvironmentPurpose)->(Vec<u8>,graph::EnvironmentSpec){
        let h=|s:&str|hex(&digest(format!("CENV1-QUALIFICATION-v2|{s}").as_bytes()));
        // Native here is solely a synthetic pure-validator control, never a runtime approval.
        let e=CenvEntropyRecord{schema:"polaris-cenv1-entropy-v2".into(),purpose,
            identity:h("owner"),source_cycle:436,source_event_sha256:h("event"),source_body_sha256:h("body"),
            profile:graph::CENV_PROFILE.into(),probability_numerator:1,probability_denominator:200,
            nonce_hex:"11".repeat(32),first_source_freeze_sha256:h("source"),first_executable_sha256:h("binary")};
        let raw=serde_json::to_vec(&e).unwrap();
        let mut spec=graph::EnvironmentSpec{schema:"polaris-cenv1-environment-spec-v2".into(),purpose,
            profile:e.profile,identity:e.identity,anchor_cycle:436,
            anchor_event_sha256:e.source_event_sha256,anchor_body_sha256:e.source_body_sha256,
            entropy_record_sha256:hex(&digest(&raw)),activation_id:String::new(),
            probability_numerator:1,probability_denominator:200};
        spec.activation_id=hex(&spec.digest().unwrap());(raw,spec)
    }
    #[test]
    fn cenv_entropy_domains_accept_only_the_matching_execution_purpose(){
        use graph::EnvironmentPurpose::{Native,Qualification};
        for purpose in [Native,Qualification] {
            let(raw,spec)=fixture(purpose);
            assert!(cenv_decode_entropy_record(&raw,&spec,purpose).is_ok());
            let other=if purpose==Native{Qualification}else{Native};
            assert!(cenv_decode_entropy_record(&raw,&spec,other).is_err());
        }
    }
    #[test]
    fn cenv_retagging_only_the_spec_cannot_admit_a_qualification_record(){
        use graph::EnvironmentPurpose::{Native,Qualification};
        let(raw,mut spec)=fixture(Qualification);
        assert!(cenv_decode_entropy_record(&raw,&spec,Qualification).is_ok());
        spec.purpose=Native;spec.activation_id=hex(&spec.digest().unwrap());
        assert!(cenv_decode_entropy_record(&raw,&spec,Native).is_err());
    }
    #[test]
    fn cenv_entropy_requires_explicit_known_purpose_even_with_updated_digest(){
        use graph::EnvironmentPurpose::Qualification;
        let(raw,spec)=fixture(Qualification);
        assert!(cenv_decode_entropy_record(&raw,&spec,Qualification).is_ok());
        for replacement in [None,Some(json!("unknown"))] {
            let mut value:Value=serde_json::from_slice(&raw).unwrap();
            if let Some(v)=replacement{value["purpose"]=v;}else{value.as_object_mut().unwrap().remove("purpose");}
            let changed=serde_json::to_vec(&value).unwrap();let mut bound=spec.clone();
            bound.entropy_record_sha256=hex(&digest(&changed));bound.activation_id=hex(&bound.digest().unwrap());
            assert!(cenv_decode_entropy_record(&changed,&bound,Qualification).is_err());
        }
    }
    #[test]
    fn cenv_entropy_bytes_and_anchor_cannot_be_rebound_independently(){
        use graph::EnvironmentPurpose::Qualification;
        let(raw,spec)=fixture(Qualification);
        assert!(cenv_decode_entropy_record(&raw,&spec,Qualification).is_ok());
        let mut wrong_anchor=spec.clone();wrong_anchor.anchor_event_sha256=hex(&digest(b"another synthetic event"));
        wrong_anchor.activation_id=hex(&wrong_anchor.digest().unwrap());
        assert!(cenv_decode_entropy_record(&raw,&wrong_anchor,Qualification).is_err());
        let mut value:Value=serde_json::from_slice(&raw).unwrap();value["nonce_hex"]=json!("22".repeat(32));
        let changed=serde_json::to_vec(&value).unwrap();
        assert!(cenv_decode_entropy_record(&changed,&spec,Qualification).is_err());
    }
}
