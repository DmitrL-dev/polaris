// Read-only reconstruction. No live store, authority lease or new birth.
use super::*;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    clock: crate::body_replay::Tape,
    effect: f32,
    sha: String,
    bytes: usize,
}

struct Window {
    ctx: Ctx,
    graph: graph::GraphLife,
    endpoint: port::Endpoint,
    spec: graph::EnvironmentSpec,
    prior: Vec<u8>,
}

impl Window {
    fn open(dir: &Path) -> Self {
        let prior = fs::read(dir.join("633.event")).unwrap();
        assert_eq!(hex(&digest(&prior)), "486576bfbb448ad123912e90ebdd31127804a6300848b58fa653a5eca99c8da5");
        let ev: Value = serde_json::from_slice(&prior).unwrap();
        let identity = unhex(ev["identity"].as_str().unwrap()).unwrap();
        let ctx = Ctx {
            kind: "astra1", root: dir.to_owned(),
            qualification: Some(CenvQualificationCtx {
                historical_identity: identity,
                authority_identity: digest(b"read-only-trajectory-v1"),
            }),
        };
        assert_ne!(ctx.identity(), ctx.authority_identity());
        let bytes = fs::read(dir.join("prior.graph")).unwrap();
        let graph = graph::GraphLife::checkpoint_decode_timed(
            &bytes, &graph_binding(&ctx, &ev).unwrap(),
            ev["graph_checkpoint"]["sha256"].as_str().unwrap(), true,
        ).unwrap();
        let mut endpoint: port::Endpoint = serde_json::from_value(ev["endpoint_after"].clone()).unwrap();
        endpoint.enter_epoch(28).unwrap();
        endpoint.validate(identity, 28).unwrap();
        let context: Value = serde_json::from_slice(&fs::read(
            std::env::var_os("DOT_NODE9_CONTEXT").unwrap()).unwrap()).unwrap();
        let spec = serde_json::from_value(context["environment"].clone()).unwrap();
        Self { ctx, graph, endpoint, spec, prior }
    }

    fn advance(&mut self, tick: usize, previous_body: &str, native: f32, sample: &Sample) -> f32 {
        let raw = fs::read(self.ctx.root.join(format!("{tick}.event"))).unwrap();
        let event: Value = serde_json::from_slice(&raw).unwrap();
        let prev: Value = serde_json::from_slice(&self.prior).unwrap();
        let history = hex(&digest(&self.prior));
        assert_eq!(event["previous_sha256"], history);
        assert_eq!(prev["body_sha256"], previous_body);
        assert_eq!(event["cycle"], tick);
        assert_eq!(event["epoch"], 28);
        assert_eq!(event["body_sha256"], sample.sha);
        let anchor = graph::ReceiptAnchor {
            identity: hex(&self.ctx.identity()), lineage: self.ctx.label().into(),
            territory_index: self.ctx.index(), cycle: tick - 1, current_epoch: 28,
            history_sha256: history, body_sha256: previous_body.into(),
        };
        let receipt = self.graph.receipt_from_committed(&anchor, &self.prior).unwrap();
        let clock = serde_json::from_value(prev["continuation_v1"]["clock"].clone()).unwrap();
        let operation = tick as u64 + 30;
        assert_eq!(event["operation"], operation);
        let auth = intent_executor::Authority { identity: self.ctx.identity(), epoch: 28, operation };
        let (step, consumption, execution) = intent_executor::cycle_cenv(
            &mut self.graph, &mut self.endpoint, auth,
            Some((&anchor, &self.prior, &receipt)), &mut |_,_,_| Ok(()), Some(clock), &self.spec,
        ).unwrap();
        assert_eq!(event["action"], step.action);
        assert_eq!(event["graph"], graph_view(&step));
        assert_eq!(event["execution_v1"], serde_json::to_value(execution).unwrap());
        assert_eq!(event["receipt_consumption"], serde_json::to_value(consumption).unwrap());
        assert_eq!(event["endpoint_after"], serde_json::to_value(&self.endpoint).unwrap());
        assert_eq!(event["environment_v1"], serde_json::to_value(self.graph.environment_transition().unwrap()).unwrap());
        let binding = graph_binding(&self.ctx, &event).unwrap();
        let bytes = self.graph.checkpoint_encode_timed(&binding, true).unwrap();
        assert_eq!(event["graph_checkpoint"]["sha256"], hex(&digest(&bytes)), "graph tick {tick}");
        if tick == 655 {
            assert_eq!(hex(&digest(&raw)), "6871c1155f8b2e9accd766fe61a79f81b139298b622a26705449a886db112b05");
        }
        self.prior = raw;
        let effect = step.atp.max(0.0) as f32 - native;
        assert_eq!(effect, sample.effect);
        effect
    }
}

#[test]
#[ignore = "requires private clock records and starting body"]
fn archived_body_trajectory() {
    let dir = PathBuf::from(std::env::var_os("DOT_TRAJECTORY").expect("private input directory"));
    let mode = std::env::var("DOT_TRAJECTORY_MODE").unwrap();
    let (start, end, mut window) = match mode.as_str() {
        "window" => (633, 655, Some(Window::open(&dir))),
        "early" => (0, 633, None),
        "life" | "retrospective" => (0, 3092, None),
        _ => panic!("unsupported trajectory"),
    };
    let bytes = fs::read(dir.join("prior.bin")).unwrap();
    let mut previous = hex(&digest(&bytes));
    assert_eq!(previous, if window.is_some() {
        "9706de1d561f03fa7ec7934ea440e6df812f0c30cc626c9ed1c7e83bdc3ad82e"
    } else {
        "ec7a5da59fe061075e06520405ebe7180908821cbea5d2863660318cd55fbd3d"
    });
    let (mut owner, world, controller, cycle, dead) = checkpoint_body::restore_parts(&bytes).unwrap();
    assert_eq!(cycle, start);
    drop(bytes);
    let mut session = StakesLifeSession {
        owner: &mut owner, world, controller, cycle, dead, poisoned: false,
    };
    let refresh = if start == 0 {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Host { cycle: usize, pid: std::num::NonZeroU32 }
        let data = fs::read(dir.join("host.json")).unwrap();
        let host: Host = serde_json::from_slice(&data).unwrap();
        assert_eq!(host.cycle, 200);
        Some(host.pid.get())
    } else { None };
    // The ranks are inferred from consecutive archived key sets. This mode
    // cannot independently demonstrate which tied topic would have won.
    let ties = if mode == "retrospective" {
        let ranks: Vec<usize> = serde_json::from_slice(&fs::read(dir.join("ties.json")).unwrap()).unwrap();
        assert_eq!(ranks.len(), 3092 - 1024);
        assert!(ranks.iter().all(|&r| r <= 1024));
        Some(ranks)
    } else { None };
    for tick in start + 1..=end {
        assert!(!session.dead);
        let sample: Sample = serde_json::from_slice(
            &fs::read(dir.join(format!("{tick}.json"))).unwrap()).unwrap();
        let clock = sample.clock.clone();
        let pid = refresh.filter(|_| tick == 200);
        let rank = tick.checked_sub(1025).and_then(|i| ties.as_ref().map(|v| v[i]));
        let bytes = crate::body_replay::run_with_refresh(clock, tick as u64, pid, rank, || {
            session.cycle += 1;
            inert_draws(&mut session.world, &mut session.controller).unwrap();
            let before = session.owner.metabolism.atp;
            session.owner.run_cycle(&Array1::zeros(1024), |_| EvalResult {
                score: 0.0, event_type: "NRGRAPH10".into(),
            });
            let native = session.owner.metabolism.atp;
            assert_eq!(native, (before - 1.0).max(0.0));
            let net = match window.as_mut() {
                Some(g) => g.advance(tick, &previous, native, &sample),
                None => sample.effect,
            };
            assert!(net.is_finite());
            if net < 0.0 { session.owner.metabolism.drain(-net); }
            if net > 0.0 { session.owner.metabolism.recharge(net); }
            session.dead = !session.owner.is_alive();
            checkpoint_body::encode_session(&session).unwrap()
        });
        previous = hex(&digest(&bytes));
        if previous != sample.sha {
            let mut out = fs::OpenOptions::new().write(true).create_new(true)
                .open(std::env::var_os("DOT_FIRST_DIFFERENCE").unwrap()).unwrap();
            std::io::Write::write_all(&mut out, &bytes).unwrap();
            out.sync_all().unwrap();
        }
        assert_eq!(previous, sample.sha, "body tick {tick}");
        assert_eq!(bytes.len(), sample.bytes);
        println!("verified {tick} {previous}");
    }
    let final_digest = match end {
        633 => "9706de1d561f03fa7ec7934ea440e6df812f0c30cc626c9ed1c7e83bdc3ad82e",
        655 => "8b1a82d6da6cd2b2771e249e54525aa0492a121b4ec826ed909651144c0016fb",
        3092 => "1d839f5fc6e8bd1aaeb225bff456c83ec05fd1c3ebe1adbd1f025bf6dafc7540",
        _ => unreachable!(),
    };
    assert_eq!(previous, final_digest);
}

// The two operator windows in think_window.inc.rs require a paid interval
// first, followed by an ordinary step. Build its receipt from the preceding
// model step. No operational Image, worker settlement or lease is produced.
pub(super) fn model_think(g: &mut graph::GraphLife, identity: &str, prior: &Value) -> graph::GraphStep {
    let cycle = g.t();
    assert_eq!(prior["cycle"], cycle);
    let history = hex(&digest(&serde_json::to_vec(prior).unwrap()));
    let body = prior["canonical_body"].as_str().map(str::to_owned)
        .unwrap_or_else(|| hex(&digest(b"graph-only-model-no-body-v1")));
    let binding = graph::GraphBinding {
        identity: identity.into(), cycle, previous_history_sha256: history.clone(), body_sha256: body.clone(),
    };
    let bytes = g.checkpoint_encode_timed(&binding, true).unwrap();
    let before = prior["before"].as_f64().unwrap();
    let native = (before - 1.0).max(0.0);
    let raw = serde_json::to_vec(&json!({
        "scope":"model-only", "identity":identity, "cycle":cycle, "operation":cycle, "epoch":1,
        "body_sha256":body,"previous_sha256":history,"action":prior["action"],
        "graph_checkpoint":{"schema":"polaris-graph-checkpoint-v1","sha256":hex(&digest(&bytes)),"bytes":bytes.len()},
        "execution_v1":{"profile":intent_executor::TIMED_PROFILE},
        "atp_before_native":before,"atp_after_native":native,"atp_after_effect":g.atp(),
        "base_cost":before-native,"graph_net":g.atp()-native,
    })).unwrap();
    let anchor = graph::ReceiptAnchor {
        identity: identity.into(), lineage: TERRITORY.into(), territory_index: LINEAGE_INDEX,
        cycle, current_epoch: 1, history_sha256: hex(&digest(&raw)), body_sha256: body,
    };
    let receipt = g.receipt_from_committed(&anchor, &raw).unwrap();
    g.think_interval(1, &g.think_digest().unwrap(),
        graph::ThinkIncoming::Committed(&anchor, &raw, &receipt)).unwrap();
    let mut step = g.now();
    step.action = "Think".into();
    step
}

// Historical host inputs and tied eviction choices only. In particular, the
// reader rejects the old Sample format containing an energy effect and hash.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    clock: crate::body_replay::Tape,
    pid: Option<std::num::NonZeroU32>,
    eviction: Option<usize>,
}

impl Observation {
    fn apply<T>(self, tick: usize, step: impl FnOnce() -> T) -> T {
        assert_eq!(self.pid.is_some(), tick == 200, "PID schedule at {tick}");
        assert_eq!(self.eviction.is_some(), tick > 1024, "eviction schedule at {tick}");
        assert!(self.eviction.is_none_or(|rank| rank <= 1024));
        crate::body_replay::run_with_refresh(
            self.clock, tick as u64, self.pid.map(|p| p.get()), self.eviction, step,
        )
    }
}

#[test]
fn observations_reject_archived_outcomes() {
    let clock = json!({"cycle":1,"unix":1,"wall":1,"phases":vec![0;12],"calls":vec![0;12],
                       "kernels":[],"order":vec![Vec::<usize>::new();7]});
    let input = json!({"clock":clock,"pid":null,"eviction":null});
    assert!(serde_json::from_value::<Observation>(input.clone()).is_ok());
    for key in ["effect","action","sha","bytes"] {
        let mut bad = input.clone();
        bad[key] = json!(0);
        assert!(serde_json::from_value::<Observation>(bad).is_err());
    }
}

// Graph and coupled modes use no per-step historical data. The separate
// historical mode replays body observations with forward-computed energy.
#[test]
#[ignore = "run with the birth fixture and a selected forecast mode"]
fn birth_forecast() {
    const BODY: &str = "ec7a5da59fe061075e06520405ebe7180908821cbea5d2863660318cd55fbd3d";
    const GRAPH: &str = "aada871330dc255e0eb4d118188f621a5a7d5f66af7fc29989b797fbf2299ad4";
    let dir = PathBuf::from(std::env::var_os("DOT_BIRTH").expect("isolated birth inputs"));
    let raw = fs::read(std::env::var_os("DOT_NODE9_CONTEXT").unwrap()).unwrap();
    assert_eq!(hex(&digest(&raw)), "bfa452f8137c6d8bca7a3a9c3ec1517a8d5d4e897259f46a3b33062dbc1119eb");
    let context: Value = serde_json::from_slice(&raw).unwrap();
    let spec: graph::EnvironmentSpec = serde_json::from_value(context["environment"].clone()).unwrap();
    let identity = unhex(&spec.identity).unwrap();
    let binding = graph::GraphBinding {
        identity: spec.identity.clone(), cycle: 0, body_sha256: BODY.into(),
        previous_history_sha256: "71598ba2740d69ffe76e957a9119e5d5c8c1ef6a274d2db31996eb071948170e".into(),
    };
    let bytes = chunks::load(&dir, unhex(GRAPH).unwrap(), 2505).unwrap();
    let mut g = graph::GraphLife::checkpoint_decode(&bytes, &binding, GRAPH).unwrap();
    let mut ep = port::Endpoint::new(identity);
    ep.enter_epoch(1).unwrap();
    let mut draw = graph::forecast_draws(&spec);
    let mut owner_slot;
    use std::io::BufRead;
    let mode = std::env::var("DOT_FORECAST").unwrap();
    let mut observations = (mode == "historical").then(|| {
        std::io::BufReader::new(File::open(dir.join("observations.jsonl")).unwrap()).lines()
    });
    let mut body_list = Sha256::new();
    let mut body = match mode.as_str() {
        "graph" => None,
        "coupled" | "historical" => {
            let bytes = fs::read(dir.join("prior.bin")).unwrap();
            assert_eq!(hex(&digest(&bytes)), BODY);
            let (owner, world, controller, cycle, dead) = checkpoint_body::restore_parts(&bytes).unwrap();
            assert_eq!((cycle, dead), (0, false));
            owner_slot = owner;
            Some(StakesLifeSession { owner: &mut owner_slot, world, controller,
                                     cycle, dead, poisoned: false })
        }
        _ => panic!("unknown forecast mode"),
    };
    let mut prior = Value::Null;
    let windows = [432, 434];
    for tick in 1..=3092 {
        assert_eq!(g.t() + 1, tick);
        assert!(!g.dead());
        let before = g.atp() as f32;
        let mut transitions = 0;
        // The initial fixed window ends at 400. The rolling profile runs
        // Self2 at the close of tick 425, then the timed work window begins.
        if tick == 1 {
            nl_evaluate_counted(&mut g, &ep, identity, 1, 0, LINEAGE_INDEX, tick, true, &mut transitions);
        }
        if tick == 2837 { g.start_forecast_inquiry(); }
        let policy = g.lineage_flags();
        let mut advance = || {
            // Simulate the external shock stream, like the dry lineage model.
            // There is no native CENV activation in this forecast.
            let shock = (tick > spec.anchor_cycle).then(&mut draw);
            if shock.is_some_and(|u| u < 1.0 / 200.0) { g.swap_imagined_poison(); }
            let clock = (tick > 400).then_some(temporal::ClockPolicy::Rolling399After400 {});
            let auth = intent_executor::Authority { identity, epoch: 1, operation: tick as u64 };
            let (step, fee, repair) = if windows.contains(&g.t()) {
                (model_think(&mut g, &spec.identity, &prior), 0.5, false)
            } else {
                let (step, _, execution) = intent_executor::cycle_with_clock(
                    &mut g, &mut ep, auth, None, &mut |_,_,_| Ok(()), true, clock,
                ).unwrap();
                (step, execution.fee, execution.repair.is_some())
            };
            if (tick < 400 && tick % 25 == 0) || tick == 425 {
                nl_evaluate_counted(&mut g, &ep, identity, 1, tick as u64, LINEAGE_INDEX,
                                    tick + 1, true, &mut transitions);
            }
            json!({"cycle":tick,"action":step.action,"graph":graph_view(&step),
                   "active_policy":policy,"next_policy":g.lineage_flags(),
                   "fee":fee,"repair":repair,"inquiry":g.forecast_journal(),
                   "draw_bits":shock.map(f64::to_bits),"model_transitions":transitions})
        };
        let row = if let Some(s) = body.as_mut() {
            let step = || {
                assert!(!s.dead);
                assert_eq!(s.owner.metabolism.atp, before);
                let prior_emission = s.owner.markov_last_emit_cycle;
                s.cycle += 1;
                inert_draws(&mut s.world, &mut s.controller).unwrap();
                s.owner.run_cycle(&Array1::zeros(1024), |_| EvalResult {
                    score: 0.0, event_type: "NRGRAPH10".into(),
                });
                let expected_emission = if mode == "historical" && tick % 1000 == 0 {
                    tick
                } else {
                    prior_emission
                };
                assert_eq!(s.owner.markov_last_emit_cycle, expected_emission, "telemetry at {tick}");
                let native = s.owner.metabolism.atp;
                assert_eq!(native, (before - 1.0).max(0.0));
                let mut row = advance();
                let target = row["graph"]["t_atp"].as_f64().unwrap().max(0.0) as f32;
                let effect = target - native;
                if effect < 0.0 { s.owner.metabolism.drain(-effect); }
                if effect > 0.0 { s.owner.metabolism.recharge(effect); }
                assert_eq!(s.owner.metabolism.atp, target);
                s.dead = !s.owner.is_alive();
                assert_eq!(row["graph"]["dead"], s.dead);
                let bytes = checkpoint_body::encode_session(s).unwrap();
                let sha = hex(&digest(&bytes));
                body_list.update(format!("{tick} {sha}\n"));
                if mode == "historical" {
                    row["historical_body"] = json!(sha);
                } else {
                    row["canonical_body"] = json!(sha);
                }
                row
            };
            match observations.as_mut() {
                None => crate::body_replay::canonical_cycle(tick as u64, step),
                Some(lines) => {
                    let line = lines.next().expect("missing observation").unwrap();
                    serde_json::from_str::<Observation>(&line).unwrap().apply(tick, step)
                }
            }
        } else { advance() };
        println!("forecast {row}");
        prior = row;
        prior["before"] = json!(before);
    }
    if mode == "coupled" {
        assert_eq!(hex(&body_list.clone().finalize()),
            "9b5f80a072714a49fb249db8d2e81824baacc90a89f00ff03cf574d5ced03e66");
    }
    if let Some(mut lines) = observations {
        assert!(lines.next().is_none(), "trailing observations");
        // Check the ordered historical digests only after all cycles finish.
        assert_eq!(hex(&body_list.finalize()),
            "d59eaf7782898a1f895f6c9a6e6f00acfaa49586ef75b7effad30a65916e972b");
    }
}
