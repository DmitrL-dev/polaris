// NMLIFE1 funding is external and explicit; it is not earned reproduction.
fn funding_record(ctx:&Ctx)->Result<Option<Value>,String>{
    if ctx.kind!="mchild"&&ctx.kind!="pchild2"&&ctx.kind!="schild"&&ctx.kind!="lg2"&&ctx.kind!="lg3"&&ctx.kind!="astra1" {return Ok(None);}
    let raw=read(&ctx.root.join("RESEARCH_GRANT.json"),4096)?;
    let contract=read(&ctx.root.join("RESEARCH_CONTRACT_RU.md"),64*1024)?;
    let id=if ctx.kind=="astra1" {ASTRA_GRANT} else if ctx.kind=="pchild2" {"NPLIFE1-START-001"} else if ctx.kind=="schild" {"NSLIFE1-START-001"} else if ctx.kind=="lg2" {"NLINEAGE1-LG2-002"} else if ctx.kind=="lg3" {"NLINEAGE1-LG3-002"} else {"NMLIFE1-START-001"};
    let grant=research_funding::validate_id(&raw,&hex(&ctx.identity()),&contract,id)?;
    Ok(Some(json!({"grant":grant,"grant_sha256":hex(&digest(&raw)),
        "reservation":"FIRST_PROVENANCE_RESERVES_ENTIRE_40_ATP_NO_REFUND",
        "external_allocation_atp":40,"remaining_allocation_after_reservation":0})))
}
fn funding_history_check(ctx:&Ctx,provenance:&[u8])->Result<(),String>{
    if let Some(expected)=funding_record(ctx)? {
        let p:Value=serde_json::from_slice(provenance).map_err(|e|e.to_string())?;
        require(p["research_funding"]==expected,"immutable birth funding provenance")?;
    }
    Ok(())
}
