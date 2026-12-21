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
