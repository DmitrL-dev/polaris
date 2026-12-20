#[test]
fn dot_node9_archived_graph_necessity() {
    fn text<'a>(v:&'a Value,field:&str)->&'a str{v[field].as_str().unwrap()}
    let input=std::env::var("DOT_NODE9_CONTEXT").expect("isolated fixture context");
    let report=std::env::var("DOT_NODE9_REPORT").expect("isolated test report");
    let root=std::path::PathBuf::from(std::env::var_os("DOT_NODE9_FIXTURE").or_else(||std::env::var_os("POLARIS_NODE9_FIXTURE"))
        .expect("set POLARIS_NODE9_FIXTURE to the graph fixture root"));
    let root=root.canonicalize().expect("fixture directory");
    let raw=fs::read(root.join("events/00000653.json")).unwrap();
    let post=fs::read(root.join("events/00000654.json")).unwrap();
    assert_eq!(hex(&digest(&raw)),"defc193bf46a84ecace980536087f0473392374a8f023a0835538a46e2741baf");
    assert_eq!(hex(&digest(&post)),"e09334f40a0737e7c991426ed8161194ae045edc219f92c1d75216896f8fdb8c");
    let prior:Value=serde_json::from_slice(&raw).unwrap();
    let expected:Value=serde_json::from_slice(&post).unwrap();
    // The digest above pins the entire event before any identity is read.
    let historical=text(&prior,"identity");
    assert_eq!(historical.len(),64);
    assert!(historical.bytes().all(|b|b.is_ascii_hexdigit()));
    let historical_identity=std::array::from_fn(|i|
        u8::from_str_radix(&historical[2*i..2*i+2],16).unwrap());
    let ctx=Ctx{kind:"astra1",root,qualification:Some(CenvQualificationCtx{
        historical_identity,
        authority_identity:digest(b"node9-standalone-read-only-fixture-v1"),
    })};
    assert_eq!(hex(&ctx.identity()),historical);
    assert_ne!(ctx.identity(),ctx.authority_identity());
    let body=text(&prior,"body_sha256");
    assert_eq!(prior["operation"],683);assert_eq!(prior["epoch"],28);
    assert_eq!(expected["epoch"],28);assert_eq!(expected["operation"],684);
    let data:Value=serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let spec:graph::EnvironmentSpec=serde_json::from_value(data["environment"].clone()).unwrap();
    let clock:temporal::ClockPolicy=serde_json::from_value(prior["continuation_v1"]["clock"].clone()).unwrap();
    let anchor=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
        cycle:653,current_epoch:28,history_sha256:hex(&digest(&raw)),body_sha256:body.into()};
    let run=|arm:&str|{
        let mut graph=load_graph_checkpoint(&ctx,&prior).expect("verified archived native graph");
        let mut endpoint:port::Endpoint=serde_json::from_value(prior["endpoint_after"].clone()).unwrap();
        let receipt=graph.receipt_from_committed(&anchor,&raw).unwrap();
        let auth=intent_executor::Authority{identity:ctx.identity(),epoch:28,operation:684};
        graph::dot_node9_arm(arm);
        let (step,consumption,execution)=intent_executor::cycle_cenv(&mut graph,&mut endpoint,auth,
            Some((&anchor,raw.as_slice(),&receipt)),&mut |_,_,_|Err("unexpected service in node9 fixture".into()),Some(clock),&spec)
            .unwrap();
        let (before,after,restored)=graph::dot_node9_disarm();
        let binding=graph_binding(&ctx,&expected).unwrap();
        let checkpoint=graph.checkpoint_encode_timed(&binding,true).unwrap();
        let graph_hash=hex(&digest(&checkpoint));
        let execution=serde_json::to_value(execution).unwrap();
        let consumption=serde_json::to_value(consumption).unwrap();
        let endpoint=serde_json::to_value(endpoint).unwrap();
        let physical=serde_json::to_value(graph.environment_transition().unwrap()).unwrap();
        let rs=json!({"arm":arm,"action":step.action,"atp":step.atp,"graph":graph_view(&step),"graph_sha256":graph_hash,
            "proposal":execution["proposal"],"execution":execution,"endpoint":endpoint,
            "receipt_consumption":consumption,"physical":physical,
            "choice_agent_before_sha256":hex(&digest(&before)),"choice_agent_after_sha256":hex(&digest(&after)),
            "choice_agent_reconstituted_sha256":hex(&digest(&restored))});
        (rs,before,after)
    };
    let (untouched, before, unchanged)=run("untouched");
    assert_eq!(before,unchanged);
    assert_eq!(untouched["action"],"Move(9)");
    for (field,archived) in [
        ("action",&expected["action"]),("atp",&expected["atp_after_effect"]),("graph",&expected["graph"]),
        ("graph_sha256",&expected["graph_checkpoint"]["sha256"]),("execution",&expected["execution_v1"]),
        ("endpoint",&expected["endpoint_after"]),("receipt_consumption",&expected["receipt_consumption"]),
        ("physical",&expected["environment_v1"])] {
        assert_eq!(&untouched[field],archived,"historical qualification failed at {field}");
    }
    // Optional isolated body replay. The public graph-only fixture needs no owner data.
    #[cfg(all(feature="astra-continuity-proof",not(feature="c1-replay-v1")))]
    if let Some(directory) = std::env::var_os("DOT_BODY_REPLAY_DIR") {
        let dir = std::path::PathBuf::from(directory);
        let bytes = fs::read(dir.join("prior.bin")).unwrap();
        assert_eq!(hex(&digest(&bytes)), body);
        let tape = serde_json::from_slice(&fs::read(dir.join("tape.json")).unwrap()).unwrap();
        let (mut owner, mut world, mut controller, cycle, dead) =
            checkpoint_body::restore_parts(&bytes).expect("body admission");
        assert_eq!(cycle, 653);
        assert!(!dead);
        let rebuilt = crate::body_replay::run(tape, 654, || {
            inert_draws(&mut world, &mut controller).unwrap();
            let before = owner.metabolism.atp;
            owner.run_cycle(&Array1::zeros(1024), |_|EvalResult {
                score:0.0,event_type:"NRGRAPH10".into()
            });
            let native = owner.metabolism.atp;
            assert_eq!(native, (before-1.0).max(0.0));
            let target = untouched["atp"].as_f64().unwrap() as f32;
            let net = target - native;
            if net < 0.0 { owner.metabolism.drain(-net); }
            else { owner.metabolism.recharge(net); }
            assert_eq!(owner.metabolism.atp, target);
            let dead = !owner.is_alive();
            let session = StakesLifeSession {
                owner:&mut owner,world,controller,cycle:cycle+1,dead,poisoned:false,
            };
            checkpoint_body::encode_session(&session).unwrap()
        });
        let sha = hex(&digest(&rebuilt));
        eprintln!("restored tick 654: {} bytes, sha256={sha}", rebuilt.len());
        if let Some(out) = std::env::var_os("DOT_BODY_OUTPUT") {
            use std::io::Write;
            let mut file = fs::OpenOptions::new().write(true).create_new(true).open(out).unwrap();
            file.write_all(&rebuilt).unwrap();
            file.sync_all().unwrap();
        }
        assert_eq!(rebuilt.len() as u64, expected["body_bytes"].as_u64().unwrap());
        assert_eq!(sha, text(&expected, "body_sha256"));
    }
    let (sham,pre_sham,post_sham)=run("sham");
    assert_eq!(before,pre_sham);assert_eq!(before,post_sham);
    for(field,v)in untouched.as_object().unwrap() {if field!="arm" {assert_eq!(v,&sham[field],"sham drift at {field}");}}
    let (ablated,pre_ablation,post_ablation)=run("remove");
    assert_eq!(before,pre_ablation);assert_ne!(before,post_ablation);
    assert_eq!(ablated["physical"],untouched["physical"],"external world transition drift");
    let same=ablated["action"]==untouched["action"];
    let out=json!({"schema":"dot-node9-graph-necessity-v1","scope":"one historical native graph decision; no resident write, no body integration",
        "verdict":if same{"MEMORY_NOT_NECESSARY_IN_THIS_STATE"}else{"MEMORY_NECESSARY_IN_THIS_STATE"},
        "snapshot":653,"action_tick":654,"untouched":untouched,"sham":sham,"ablation":ablated});
    use std::io::Write;
    let mut file=fs::OpenOptions::new().write(true).create_new(true).open(report).unwrap();
    file.write_all(&serde_json::to_vec_pretty(&out).unwrap()).unwrap();file.sync_all().unwrap();
}
