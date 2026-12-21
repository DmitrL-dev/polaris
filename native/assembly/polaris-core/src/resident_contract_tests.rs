// Model-only fixtures. No owner store, service publication or funding.
use super::*;

#[test]
fn legacy_quote_preserves_the_400_tick_horizon() {
    for tick in [0, 399, 400, 401] {
        assert_eq!(budget::route_quote(tick, 80, 0, 1, 0),
                   budget::route_quote_until(400, tick, 80, 0, 1, 0));
    }
}

#[test]
fn legacy_grant_checks_the_original_recipient_and_id() {
    let contract = b"test contract";
    let mut grant = json!({
        "schema":"polaris-research-grant-v1", "id":"NMLIFE1-START-001",
        "source":"USER_AUTHORIZED_RESEARCH_ALLOCATION", "recipient":"fixture",
        "atp":40, "contract_sha256":hex(&digest(contract)), "refund_policy":"NO_REGRANT_AFTER_INIT_ATTEMPT"
    });
    let bytes = serde_json::to_vec(&grant).unwrap();
    research_funding::validate(&bytes, "fixture", contract).unwrap();
    assert!(research_funding::validate(&bytes, "other", contract).is_err());
    grant["id"] = json!("NPLIFE1-START-001");
    assert!(research_funding::validate(&serde_json::to_vec(&grant).unwrap(), "fixture", contract).is_err());
}

fn synthetic_graph() -> graph::GraphLife {
    let parent = graph::GraphLife::birth(TERRITORY, 1, 1, None);
    graph::GraphLife::birth(TERRITORY, 1, 2, Some(&parent.heritage()))
}

#[test]
fn legacy_intent_rejects_stale_operation_and_paid_cycle_has_no_service() {
    let mut g = synthetic_graph();
    let mut endpoint = port::Endpoint::new([7; 32]);
    let stale = intent_executor::Authority { identity: [7; 32], epoch: 0, operation: 0 };
    assert!(intent_executor::cycle(&mut g, &mut endpoint, stale, None,
        &mut |_,_,_| panic!("unexpected service")).is_err());
    assert_eq!(g.t(), 0);
    let (step, used, execution) = paid::cycle(&mut g, &mut endpoint, 1, None,
        &mut |_,_,_| panic!("unexpected service")).unwrap();
    assert!(used.is_none());
    assert_eq!(execution.fee, 0.0);
    assert_eq!(execution.profile, paid::PROFILE);
    assert!(!step.action.is_empty());
    assert_eq!(g.t(), 1);
    endpoint.validate([7; 32], 0).unwrap();
}

#[test]
fn reservation_cannot_replace_the_resident() -> Result<(), String> {
    use self2_work::{cursor::{Binding, Cursor}, job::{Job, Envelope, Request, validate_transition}};
    let g = synthetic_graph();
    let id = [7; 32];
    let endpoint = port::Endpoint::new(id);
    let b = graph::GraphBinding {
        identity: hex(&id), cycle: g.t(),
        previous_history_sha256: hex(&digest(b"prior")), body_sha256: hex(&digest(b"body")),
    };
    let binding = Binding {
        identity: id, epoch: 0, operation: 1, index: 1, for_cycle: g.t()+1, generation3: false,
        source_event: hex(&digest(b"event")), source_body: b.body_sha256.clone(),
        source_graph: hex(&digest(&g.checkpoint_encode_timed(&b, true)?)),
        previous_history: b.previous_history_sha256,
        endpoint_sha: hex(&digest(&serde_json::to_vec(&endpoint).unwrap())),
    };
    let cursor = Cursor::new(g, endpoint, binding.clone())?;
    let job = Job::new(binding, cursor.encode()?, 8)?;
    let image = b"fixture".to_vec();
    let before = Envelope { resident_sha: hex(&digest(&image)), resident_image: image, job };
    let before = Envelope::from_bytes(&before.bytes()?)?;
    let proposal = before.job.proposal(1);
    let mut after = before.clone();
    after.job = before.job.reserve(&proposal)?;
    let request = Request::Reserve(proposal);
    validate_transition(&before, &request, &after)?;
    after.resident_image.push(1);
    assert!(after.bytes().is_err());
    after.resident_sha = hex(&digest(&after.resident_image));
    after.validate()?;
    assert!(validate_transition(&before, &request, &after).is_err());
    Ok(())
}
