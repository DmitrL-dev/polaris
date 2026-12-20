//! One finite component qualification and descriptive profile; no Organism.
use super::{controls, fixture::{self, Boundary}, parity, state};
use super::super as field_api;
use serde_json::{json, Value};
use std::{fs, path::Path};

fn need(ok: bool, message: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(message.into()) }
}
fn selectors() -> Result<Value, String> {
    need(!cfg!(test), "TEST_MODE_PROHIBITED")?;
    for (name, _) in std::env::vars_os() {
        need(!name.to_string_lossy().starts_with("POLARIS_") && name != "W1_DEBUG",
             "AMBIENT_RESEARCH_SELECTOR")?;
    }
    need(rayon::current_num_threads()==1, "RAYON_THREAD_COUNT")?;
    need(!field_api::research_crn_competence_enabled()
        && !field_api::research_gate_from_start_enabled()
        && field_api::research_field_step_cap().is_none()
        && field_api::forward_model_enabled()
        && !field_api::forward_model_explicit_on()
        && field_api::forward_model_steps()==1
        && field_api::forward_model_interval()==200
        && field_api::forward_shuffle_depth()==8, "EFFECTIVE_SELECTOR_MISMATCH")?;
    Ok(json!({"test":false,"rayon_threads":rayon::current_num_threads(),
        "crn":field_api::research_crn_competence_enabled(),
        "gate_from_start":field_api::research_gate_from_start_enabled(),
        "relative_step_cap":field_api::research_field_step_cap(),
        "forward_model":field_api::forward_model_enabled(),
        "forward_explicit_on":field_api::forward_model_explicit_on(),
        "forward_steps":field_api::forward_model_steps(),
        "forward_interval":field_api::forward_model_interval(),
        "shuffle_depth":field_api::forward_shuffle_depth(),
        "legacy_readout":field_api::legacy_field_readout_enabled(),
        "centered_readout":field_api::centered_field_readout_enabled(),
        "centered_normalize":field_api::centered_field_readout_normalize_enabled(),
        "live_polaris_selectors":[],"w1_debug_present":false,
        "cpu_backend_requirement":"no accelerator feature; checked against build receipt",
        "runtime_settle_override":null,"runtime_input_gain_override":null,
        "parallel_nca_env":false,"parallel_read_env":false,"meanonly_env":false,
        "fold_percept_env":false,"min_seed_rms_env":null}))
}

fn receipt_context(base: &Boundary) -> Value {
    let shape=base.receipt.shape(); let config=base.receipt.config(); let sources=base.receipt.sources();
    json!({"shape":{"height":shape.height,"width":shape.width,"state_channels":shape.state_channels},
        "config":{"settle_steps":config.effective_settle_steps,"input_gain_bits":config.effective_input_gain_bits,
                  "microcycles":config.effective_microcycles},
        "sources":{"heard":format!("{:?}",sources.heard),"reafferent":sources.reafferent,
                   "text_blended":sources.text_blended},"learning_contract":base.receipt.learning_contract()})
}

fn small_case(base: &Boundary, ticks: usize) -> Boundary {
    let mut field=base.field.clone(); field.forward_model.ticks=ticks;
    Boundary {field,ring:base.ring.clone(),receipt:fixture::copy_receipt(&base.receipt),
        lr:base.lr,modulation:base.modulation,eps:base.eps,
        provenance:json!({"base_fixture":base.provenance,"control_override":{"forward_model.ticks":ticks},
            "purpose":"telemetry path control, never representative timing",
            "small_field_preparation_reused":true})}
}

fn validate_case(dir: &Path, base: &Boundary, expected_shadow: bool) -> Result<Value,String> {
    let mut forward_count=0usize; let mut shadow_count=0usize; let mut steps=0u64;
    let cells=base.field.nca.height*base.field.nca.width;
    let count=base.ring.len(); let tick=base.field.forward_model.ticks;
    for branch in ["R","P"] {
        let v:Value=serde_json::from_slice(&fs::read(dir.join(format!("{branch}.json"))).map_err(|e|e.to_string())?)
            .map_err(|e|e.to_string())?;
        for battery in ["before","after"] {
            let probes=v["numeric"][battery]["probes"].as_array().ok_or("MISSING_PROBES")?;
            need(probes.len()==count,"PROBE_COUNT")?;
            for (index,p) in probes.iter().enumerate() {
                need(p["index"].as_u64()==Some(index as u64)
                    && p["seed"].as_u64()==Some(0xC0DE_0000+index as u64),"INDEX_RNG_ROUTE")?;
                let settles=p["settles"].as_array().ok_or("MISSING_SETTLES")?;
                need(settles.len()==1,"UNEXPECTED_SEGMENTS")?;
                let s=&settles[0]; let actual=s["actual_steps"].as_u64().ok_or("MISSING_STEPS")?;
                need(actual>=1 && actual<=24 && s["requested_max_steps"]==24
                    && s["micro"]==0 && s["segment"]==0,"SETTLE_CONTRACT")?;
                let draws=p["draws"].as_array().ok_or("MISSING_DRAWS")?;
                need(draws.len()==actual as usize*cells && draws.iter().all(|d|d.get("U32").is_some()),
                     "PRIMARY_DRAW_COUNT_OR_ROUTE")?;
                need(p["state_bits"].as_array().ok_or("MISSING_STATE")?.len()==cells*32,"FULL_STATE_READOUT")?;
                let sections=p["final_probe"]["sections"].as_array().ok_or("MISSING_SECTIONS")?;
                let tick_section=sections.iter().find(|x|x["name"]=="forward_model.ticks").ok_or("MISSING_TICK")?;
                need(tick_section["words"][0].as_u64()==Some((tick+1) as u64),"PROBE_TELEMETRY_TICK")?;
                let gpu=sections.iter().find(|x|x["name"]=="nca.gpu_steps_taken").ok_or("MISSING_GPU_COUNTER")?;
                need(gpu["words"][0].as_u64()==Some(0),"GPU_STEPS_PROHIBITED")?;
                need(!p["shadow"].is_null()==expected_shadow,"SHADOW_SCHEDULE")?;
                if expected_shadow {
                    let shadow=&p["shadow"];
                    need(shadow["actual_steps"]==1,"SHADOW_STEPS")?;
                    let sd=shadow["draws"].as_array().ok_or("SHADOW_DRAWS")?;
                    need(sd.len()==cells && sd.iter().all(|d|d.get("U32").is_some()),"SHADOW_DRAW_ROUTE")?;
                    shadow_count+=1;
                }
                forward_count+=1;steps+=actual;
            }
        }
    }
    Ok(json!({"observed_forward_calls_R_P":forward_count,"observed_primary_steps_R_P":steps,
        "observed_shadow_calls_R_P":shadow_count,"q_forward_calls_by_pinned_source":2*count,
        "q_shadow_calls_by_pinned_source":if expected_shadow{2*count}else{0},
        "q_hidden_steps_not_observed":true,"probe_order_validated":true}))
}

pub(crate) fn run(output: &Path) -> Result<(),String> {
    need(output.is_dir() && fs::read_dir(output).map_err(|e|e.to_string())?.next().is_none(),
        "EMPTY_OUTPUT_DIRECTORY_REQUIRED")?;
    let effective=selectors()?;
    parity::save(&output.join("START.json"),&json!({"schema":"cgprofile-component-run/1",
        "status":"STARTED","effective_selectors":effective,"field_initializations":2,
        "planned_primary_fixture_calls":2,"planned_parity_gate_calls":12,
        "planned_parity_forward_calls":120,"planned_total_full_forward_calls":122,
        "planned_max_shadow_calls_including_fixture":50,"planned_control_local_learn_calls":6,
        "planned_total_local_learn_calls":18,"organism_births":0,
        "fixed_order":["controls","small_tick1","small_tick0","small_tick199","profile24"],
        "no_automatic_retry":true}))?;
    parity::save(&output.join("SMALL_PREP_START.json"),&json!({"side":5,"primary_calls":1}))?;
    let small=fixture::prepare(5)?;
    parity::save(&output.join("SMALL_FIXTURE.json"),&json!({"provenance":small.provenance,
        "receipt_context":receipt_context(&small)}))?;
    let control_dir=output.join("controls");fs::create_dir(&control_dir).map_err(|e|e.to_string())?;
    controls::run(&small,&control_dir)?;
    let mut summaries=Vec::new();
    for (name,ticks) in [("small_tick1",1),("small_tick0",0),("small_tick199",199)] {
        let case=small_case(&small,ticks);let dir=output.join(name);
        fs::create_dir(&dir).map_err(|e|e.to_string())?;
        parity::save(&dir.join("RECEIPT_CONTEXT.json"),&receipt_context(&case))?;
        let parity_result=parity::qualify(&case,&dir)?;
        let count=validate_case(&dir,&case,ticks!=1)?;
        parity::save(&dir.join("COUNTS.json"),&count)?;
        summaries.push(json!({"case":name,"parity":parity_result,"counts":count,"timing_scope":"control_only"}));
    }
    parity::save(&output.join("PROFILE_PREP_START.json"),&json!({"side":24,"primary_calls":1}))?;
    let large=fixture::prepare(24)?;
    need(large.field.forward_model.ticks==1,"LARGE_FIXTURE_TICK")?;
    let dir=output.join("profile24");fs::create_dir(&dir).map_err(|e|e.to_string())?;
    parity::save(&dir.join("RECEIPT_CONTEXT.json"),&receipt_context(&large))?;
    let parity_result=parity::qualify(&large,&dir)?;
    let count=validate_case(&dir,&large,false)?;
    parity::save(&dir.join("COUNTS.json"),&count)?;
    summaries.push(json!({"case":"profile24","parity":parity_result,"counts":count,
        "timing_scope":"single_fixed_synthetic_24x24_fixture"}));
    let effective_after=selectors()?;
    need(effective_after==effective,"SELECTORS_CHANGED")?;
    state::require_unbound(&small.field)?;state::require_unbound(&large.field)?;
    parity::save(&output.join("RESULT.json"),&json!({"schema":"cgprofile-component-result/1",
        "status":"PARITY_PASSED_PROFILE_DESCRIPTIVE","cases":summaries,
        "completed_primary_fixture_calls":2,"completed_parity_gate_calls":12,
        "completed_full_forward_calls_by_control_flow":122,"completed_local_learn_calls":18,
        "organism_births":0,"effective_selectors_after":effective_after,
        "limitation":"single synthetic fixture; observation overhead included; no learning-benefit or speedup claim"}))
}
