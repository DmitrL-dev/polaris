// RECOVER-A1: writer6 W1 adapted to LIFECORE1. No new native step or owner capability.
// The selector is deliberately order-independent. Unresolved evidence never means NOT_APPLIED.
fn select_adoption_pair(identity:&str,cycle:usize,history:&str,timed:bool,
    graphs:&[(String,Vec<u8>)],addresses:&[String])->Result<Option<[String;2]>,String>{
    if graphs.is_empty() && addresses.is_empty(){return Ok(None);}
    let mut pairs=std::collections::BTreeSet::new();
    for (g,bytes) in graphs {
        for b in addresses {
            if b==g {continue;}
            let binding=graph::GraphBinding{identity:identity.into(),cycle,
                previous_history_sha256:history.into(),body_sha256:b.clone()};
            if graph::GraphLife::checkpoint_decode_timed(bytes,&binding,g,timed).is_ok(){
                pairs.insert([b.clone(),g.clone()]);
            }
        }
    }
    require(pairs.len()<=1,"RECOVER_A1: multiple bound orphan pairs")?;
    require(!pairs.is_empty(),"RECOVER_A1: orphan evidence unresolved; no native retry")?;
    let pair=pairs.into_iter().next().ok_or("RECOVER_A1: empty pair")?;
    require(addresses.len()==2 && addresses.iter().all(|a|pair.contains(a)),
        "RECOVER_A1: unaccounted orphan evidence")?;
    Ok(Some(pair))
}
fn validate_adoption_invocation(image:&Image,intent:&Invocation)->Result<(),String>{
    require(intent.native_operation==image.cycle as u64+1 && intent.origin_epoch==image.generation,
        "RECOVER_A1: invocation cycle/epoch")?;
    require(native_think_plan::Plan::parse(&intent.request)?.is_some() || intent.request==execution_request(image),
        "not an NINATIVE1 invocation; no implicit migration of pending work")
}
fn orphan_length(ctx:&Ctx,h:&str)->Result<usize,String>{
    let _=unhex(h)?;
    let m:Value=serde_json::from_slice(&read(&ctx.root.join("manifests").join(format!("{h}.json")),8*1024*1024)?).map_err(|e|e.to_string())?;
    require(m["body"]==h,"RECOVER_A1: manifest body binding")?;
    let n=usize::try_from(m["length"].as_u64().ok_or("RECOVER_A1: manifest length")?).map_err(|e|e.to_string())?;
    require(n>0 && n<=128*1024*1024,"RECOVER_A1: body length cap")?;Ok(n)
}
fn resolve_adoption_pair(ctx:&Ctx,image:&Image,orphans:&[String])->Result<Option<[String;2]>,String>{
    require(ctx.kind=="astra1","RECOVER_A1: candidate is astra1 only")?;
    require(orphans.len()<=1024,"RECOVER_A1: orphan count cap")?;
    require(orphans.iter().collect::<std::collections::BTreeSet<_>>().len()==orphans.len(),"RECOVER_A1: duplicate orphan address")?;
    let mut graphs=Vec::new();
    for h in orphans {
        let n=orphan_length(ctx,h)?;
        if n<=graph::GRAPH_CK_MAX {graphs.push((h.clone(),chunks::load(&ctx.root,unhex(h)?,n)?));}
    }
    select_adoption_pair(&hex(&ctx.identity()),image.cycle+1,&hex(&image.history_sha256),
        image.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),&graphs,orphans)
}
fn exclude_initial_graph(image:&Image,orphans:Vec<String>)->Vec<String>{
    let initial=image.birth_graph_checkpoint_v1.as_ref().map(|i|hex(&i.sha256));
    orphans.into_iter().filter(|h|Some(h)!=initial.as_ref()).collect()
}
impl Resident {
    // Legacy saved-data proof has no Lease; retrieve its authentic retained invocation read-only.
    fn adopt_saved_orphan(&mut self,ctx:&Ctx,tx:u64,orphans:&[String])->Result<Option<(Vec<u8>,[String;2])>,String>{
        let i=native_restart_authority_v1::inspect_invocation(&ctx.store(),ctx.authority_identity(),tx)
            .map_err(|e|e.to_string())?.invocation.ok_or("saved invocation missing")?;
        self.adopt_saved_invocation(ctx,&i,orphans)
    }
    /// Returns exact candidate event bytes. Only the caller with the existing dirty Lease may commit them.
    /// This method never invokes Organism::run_cycle, changes HEAD, or writes repair records.
    fn adopt_saved_invocation(&mut self,ctx:&Ctx,intent:&Invocation,orphans:&[String])->Result<Option<(Vec<u8>,[String;2])>,String>{
        require(self.image.cenv_v1.is_none(),"CENV1 requires saved result capsule; legacy graph replay is forbidden")?;
        let tx=intent.transaction;
        require(ctx.kind=="astra1" && self.image.cycle<self.image.authorized_end(),"RECOVER_A1: owner/horizon")?;
        let planned_think=restore_think_plan(ctx,&self.image,&self.state.as_ref().ok_or("state")?.glife,intent)?;
        self.image.check_think_dispatch(planned_think.is_some())?;
        let think_plan=planned_think.as_ref().map(|(p,_)|p.clone());
        let Some(pair)=resolve_adoption_pair(ctx,&self.image,orphans)? else{return Ok(None)};
        let [b,g]=pair.clone();
        let cycle=self.image.cycle+1;let history=self.image.history_sha256;
        let timed=self.image.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE);
        let incoming=self.incoming_receipt(ctx)?;
        require(incoming.is_some() || self.image.cycle==0,"live continuation requires bound receipt")?;
        let mut s=self.state.take().ok_or("state consumed")?;
        let atp_before=s.owner.metabolism.atp;
        let atp_after_native=(atp_before-1.0).max(0.0);
        let mut endpoint:port::Endpoint=serde_json::from_value(serde_json::to_value(&self.image.endpoint).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        let epoch=self.image.generation;
        let mut deliberation=Vec::new();
        if self.image.thinking_v1.is_none()&&cycle==1 {runtime_evaluate(ctx,&mut s.glife,&endpoint,epoch,tx,cycle,&mut deliberation);}
        let active_policy=s.glife.lineage_flags();
        let authority=intent_executor::Authority{identity:ctx.identity(),epoch,operation:tx};
        let(st,receipt_consumption,execution)=if let Some((plan,next))=planned_think {
            s.glife=next;let mut st=s.glife.now();st.action="Think".into();
            (st,plan.execution.interval.receipt.clone(),plan.execution(&endpoint)?)
        }else{intent_executor::cycle_with_clock(&mut s.glife,&mut endpoint,authority,
            incoming.as_ref().map(|(a,e,r)|(a,e.as_slice(),r)),&mut |_,_,_|Ok(()),timed,self.image.clock())?};
        endpoint.validate(ctx.identity(),epoch).map_err(|e|format!("executor completed state {e:?}"))?;
        require(s.glife.t()==cycle,"graph cycle follows the native cycle")?;
        let target=st.atp.max(0.0) as f32;
        require(target as f64==st.atp.max(0.0),"graph ATP exact in f32")?;
        let net=target-atp_after_native;let base_cost=atp_before-atp_after_native;
        if self.image.thinking_v1.is_none() && !st.dead && cycle%25==0 && (cycle<400 || self.image.continuation_v1.is_some()) {runtime_evaluate(ctx,&mut s.glife,&endpoint,epoch,tx,cycle+1,&mut deliberation);}
        let binding=graph::GraphBinding{identity:hex(&ctx.identity()),cycle,previous_history_sha256:hex(&history),body_sha256:b.clone()};
        let graph_body=s.glife.checkpoint_encode_timed(&binding,execution.profile==intent_executor::TIMED_PROFILE)?;
        require(hex(&digest(&graph_body))==g,"RECOVER_A1: replayed graph differs from saved result")?;
        let body=chunks::load(&ctx.root,unhex(&b)?,orphan_length(ctx,&b)?)?;
        let(owner,world,controller,bcycle,dead)=checkpoint_body::restore_parts(&body)?;
        require(bcycle==cycle && owner.metabolism.atp==target && dead==st.dead,"RECOVER_A1: saved body cycle/ATP/death")?;
        require(owner.metabolism.atp==START_ATP-(self.image.base_cost+base_cost)+(self.image.graph_net+net),"energy ledger")?;
        let mut event=json!({"cycle":cycle,"identity":hex(&ctx.identity()),"epoch":epoch,"operation":tx,
            "previous_sha256":hex(&history),"action":st.action,"atp_before_native":atp_before,
            "atp_after_native":atp_after_native,"atp_after_effect":owner.metabolism.atp,
            "base_cost":base_cost,"graph_net":net,"graph":graph_view(&st),"dead":dead,
            "endpoint_after":endpoint,"execution_v1":execution,
            "native_rng_words":owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
            "d_model":owner.cell.d_model,"profile":profile_summary(&owner),
            "body_sha256":b,"body_bytes":body.len(),
            "graph_checkpoint":{"schema":"polaris-graph-checkpoint-v1","sha256":g,"bytes":graph_body.len()},
            "receipt_consumption":receipt_consumption,"deliberation":deliberation,
            "active_policy":active_policy,"next_policy":s.glife.lineage_flags()});
        self.image.continuation_event(&mut event)?;
        if let Some(plan)=&think_plan {event["think_plan_v1"]=plan.reference()?;}
        let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
        s.owner=owner;s.world=world;s.controller=controller;s.cycle=cycle;s.dead=dead;
        self.state=Some(s);Ok(Some((bytes,pair)))
    }
}
