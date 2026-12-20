// NGCP1: serialization/binding only. No lease, endpoint, action permission, or fresh-world constructor.
const GRAPH_CK_SCHEMA: &str = "polaris-graph-checkpoint-v1";
const GRAPH_CK_MECHANISM: &str =
    "NRGRAPH10:Hmix-E5:34990f28:779d25c5:d8766cc8:28d0f9ca:c371cd41:b314450c";
const GRAPH_CK_TIMED_MECHANISM:&str="NRGRAPH10:Hmix-E5:receipt-source-time-v2";
pub(super) const GRAPH_CK_MAX: usize = 131072;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GraphBinding {
    pub(super) identity: String,
    pub(super) cycle: usize,
    pub(super) previous_history_sha256: String,
    pub(super) body_sha256: String,
}
#[derive(serde::Serialize)]
struct GraphImageRef<'a> {
    schema: &'static str,
    mechanism: &'static str,
    binding: &'a GraphBinding,
    state: &'a GraphLife,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphImageOwned {
    schema: String,
    mechanism: String,
    binding: GraphBinding,
    state: GraphLife,
}
fn ck_need(ok: bool, why: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("GRAPH_CHECKPOINT: {why}"))
    }
}
fn ck_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn ck_rng(u: &stand::Uniforms) -> bool {
    u.idx <= 8 && u.buf.iter().all(|x| x.is_finite() && *x >= 0.0 && *x < 1.0)
}
fn ck_inherit(h: &Inherit) -> bool {
    h.visited.len() == N
        && h.seen.len() == N
        && h.adj.len() == N
        && h.kinds.len() == N
        && h.adj.iter().flatten().all(|x| *x < N)
        && h.kinds.iter().flatten().all(|k| *k < 2)
        && h.broken.map_or(true, |(x, y)| x < N && y < N)
        && (0..2).all(|k| h.lo[k] <= h.hi[k])
}
impl GraphLife {
    pub(super) fn checkpoint_hash(b: &[u8]) -> String {
        use sha2::Digest;
        sha2::Sha256::digest(b)
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect()
    }
    fn validate_checkpoint_state(&self) -> Result<(), String> {
        let (s, a) = match &self.life {
            GenMind::Parent(p) => (&p.sim, &p.agent),
            GenMind::Child(c) => (&c.sim, &c.agent),
        };
        self.validate_clock()?;
        self.validate_environment()?;
        ck_need(s.node < N, "world node")?;
        ck_need(
            [s.atp, s.income, s.spent].iter().all(|x| x.is_finite()),
            "finite ledger",
        )?;
        ck_need(
            s.income >= 0.0
                && s.spent >= 0.0
                && (s.atp - (START + s.income - s.spent)).abs() < 1e-9,
            "ledger identity",
        )?;
        ck_need(s.w.adj.len() == N && s.w.at.len() == N, "world dimensions")?;
        ck_need(s.w.adj.iter().flatten().all(|x| *x < N), "world adjacency")?;
        ck_need(
            s.w.plank.map_or(true, |n| n < N) && s.w.broken.map_or(true, |(x, y)| x < N && y < N),
            "world object indices",
        )?;
        ck_need(s.w.src.len() <= N, "source count")?;
        for (j, v) in s.w.src.iter().enumerate() {
            ck_need(
                v.node < N && v.kind < 2 && s.w.at[v.node] == Some(j),
                "source node binding",
            )?;
        }
        for (n, j) in s.w.at.iter().enumerate() {
            if let Some(j) = j {
                ck_need(
                    *j < s.w.src.len() && s.w.src[*j].node == n,
                    "source reverse binding",
                )?;
            }
        }
        ck_need(
            s.harvested.map_or(true, |x| x.is_finite()),
            "pending outcome finite",
        )?;
        ck_need(
            a.visited.len() == N && a.seen.len() == N && a.adj.len() == N && a.srcs.len() == N,
            "agent dimensions",
        )?;
        ck_need(
            a.adj.iter().flatten().all(|x| *x < N) && a.srcs.iter().flatten().all(|k| k.kind < 2),
            "agent map indices",
        )?;
        ck_need(
            a.pending_inspect.map_or(true, |(x, _)| x < N)
                && a.pending_harvest.map_or(true, |k| k < 2),
            "pending indices",
        )?;
        ck_need(
            [a.plank_at, a.blocked, a.target]
                .iter()
                .all(|x| x.map_or(true, |n| n < N)),
            "agent target indices",
        )?;
        ck_need(
            a.broken.map_or(true, |(x, y)| x < N && y < N),
            "agent broken indices",
        )?;
        ck_need((0..2).all(|k| a.lo[k] <= a.hi[k]), "agent law intervals")?;
        ck_need(
            a.ptox
                .iter()
                .all(|p| p.is_finite() && *p >= -1e-12 && *p <= 1.0 + 1e-12)
                && a.eta.is_finite()
                && a.n_agents.is_finite(),
            "agent finite",
        )?;
        ck_need(
            !a.oracle && ck_rng(&a.rng) && a.inherit.as_ref().map_or(true, ck_inherit),
            "agent RNG/inheritance/profile",
        )?;
        match &self.life {
            GenMind::Parent(p) => {
                ck_need(ck_rng(&p.u) && p.lv < LEVELS.len(), "parent RNG/config")?;
                ck_need(
                    p.f.zero == 0 && p.f.prior.iter().all(|v| v.is_finite() && *v >= 0.0),
                    "parent filter",
                )?;
                ck_need(
                    [p.f.fa.0, p.f.fa.1, p.f.mi.0, p.f.mi.1]
                        .iter()
                        .all(|v| v.is_finite() && *v > 0.0),
                    "parent sensor",
                )?;
            }
            GenMind::Child(c) => {
                ck_need(ck_rng(&c.u), "child sensor RNG")?;
                ck_need(
                    c.hm.zero == 0
                        && c.hm.b.iter().flatten().all(|p| p.is_finite() && *p >= 0.0)
                        && (c.hm.b.iter().flatten().sum::<f64>() - 1.0).abs() < 1e-10,
                    "HMix distribution",
                )?;
                ck_need(
                    c.m.pending.map_or(true, |p| p.is_finite())
                        && c.m
                            .watch
                            .map_or(true, |(k, p, q)| k < 2 && p.is_finite() && q.is_finite()),
                    "pending forecast",
                )?;
                ck_need(
                    c.m.insp.map_or(true, |(k, _)| k < 2) && c.chain_at.iter().all(|t| *t <= s.t),
                    "monitor indices",
                )?;
                ck_need(c.lvl.0.is_finite() && c.lvl.1.is_finite(), "sensor config")?;
            }
        }
        Ok(())
    }
    pub(super) fn checkpoint_encode(&self, binding: &GraphBinding) -> Result<Vec<u8>, String> {
        self.checkpoint_encode_timed(binding,false)
    }
    pub(super) fn checkpoint_encode_timed(&self,binding:&GraphBinding,receipt_first:bool)->Result<Vec<u8>,String>{
        self.validate_checkpoint_state()?;
        if let Some(spec)=self.environment_spec() {
            ck_need(receipt_first && binding.identity==spec.identity,"CENV1 checkpoint owner/timing")?;
        }
        ck_need(
            binding.cycle == self.t()
                && ck_hex(&binding.identity)
                && ck_hex(&binding.previous_history_sha256)
                && ck_hex(&binding.body_sha256),
            "encode binding",
        )?;
        let mut b = Vec::new();
        ciborium::ser::into_writer(
            &GraphImageRef {
                schema: GRAPH_CK_SCHEMA,
                mechanism: if self.has_environment(){"ncont-cenv1-receipt-first-v1"}else if receipt_first{GRAPH_CK_TIMED_MECHANISM}else{GRAPH_CK_MECHANISM},
                binding,
                state: self,
            },
            &mut b,
        )
        .map_err(|e| e.to_string())?;
        ck_need(b.len() <= GRAPH_CK_MAX, "image size")?;
        Ok(b)
    }
    pub(super) fn checkpoint_decode(
        b: &[u8],
        binding: &GraphBinding,
        expected_sha256: &str,
    ) -> Result<Self, String> {
        Self::checkpoint_decode_timed(b,binding,expected_sha256,false)
    }
    pub(super) fn checkpoint_decode_timed(b:&[u8],binding:&GraphBinding,expected_sha256:&str,receipt_first:bool)->Result<Self,String>{
        ck_need(
            b.len() <= GRAPH_CK_MAX
                && ck_hex(expected_sha256)
                && Self::checkpoint_hash(b) == expected_sha256,
            "size/hash",
        )?;
        let mut cur = std::io::Cursor::new(b);
        let image: GraphImageOwned =
            ciborium::de::from_reader(&mut cur).map_err(|e| e.to_string())?;
        ck_need(cur.position() == b.len() as u64, "trailing bytes")?;
        ck_need(
            image.schema == GRAPH_CK_SCHEMA && image.mechanism == if image.state.has_environment(){"ncont-cenv1-receipt-first-v1"}else if receipt_first{GRAPH_CK_TIMED_MECHANISM}else{GRAPH_CK_MECHANISM},
            "schema/mechanism",
        )?;
        ck_need(
            image.binding == *binding && image.state.t() == binding.cycle,
            "restore binding",
        )?;
        image.state.validate_checkpoint_state()?;
        if let Some(spec)=image.state.environment_spec() {
            ck_need(receipt_first && binding.identity==spec.identity,"CENV1 restored owner/timing")?;
        }
        Ok(image.state)
    }
    // Complete witness: every serialized field, replacing floating values by their IEEE bits.
    pub(super) fn checkpoint_witness(&self) -> Result<Vec<u8>, String> {
        fn bits(v: serde_json::Value) -> serde_json::Value {
            match v {
                serde_json::Value::Number(n) if n.is_f64() => {
                    serde_json::json!({"ieee_f64":n.as_f64().unwrap().to_bits()})
                }
                serde_json::Value::Array(a) => {
                    serde_json::Value::Array(a.into_iter().map(bits).collect())
                }
                serde_json::Value::Object(a) => {
                    serde_json::Value::Object(a.into_iter().map(|(k, v)| (k, bits(v))).collect())
                }
                x => x,
            }
        }
        serde_json::to_vec(&bits(
            serde_json::to_value(self).map_err(|e| e.to_string())?,
        ))
        .map_err(|e| e.to_string())
    }
    pub(super) fn checkpoint_negative_checks(
        &self,
        binding: &GraphBinding,
    ) -> Result<Vec<&'static str>, String> {
        let b = self.checkpoint_encode(binding)?;
        let h = Self::checkpoint_hash(&b);
        let mut names = Vec::new();
        for field in ["identity", "cycle", "history", "body"] {
            let mut q = binding.clone();
            match field {
                "identity" => q.identity = "0".repeat(64),
                "cycle" => q.cycle += 1,
                "history" => q.previous_history_sha256 = "0".repeat(64),
                _ => q.body_sha256 = "0".repeat(64),
            };
            ck_need(
                Self::checkpoint_decode(&b, &q, &h).is_err(),
                "binding refusal missing",
            )?;
            names.push(field);
        }
        let mut altered = b.clone();
        altered[0] ^= 1;
        ck_need(
            Self::checkpoint_decode(&altered, binding, &h).is_err(),
            "damage accepted",
        )?;
        names.push("damage");
        ck_need(
            Self::checkpoint_decode(
                &b[..b.len() - 1],
                binding,
                &Self::checkpoint_hash(&b[..b.len() - 1]),
            )
            .is_err(),
            "truncation accepted",
        )?;
        names.push("truncation");
        let mut trail = b.clone();
        trail.push(0);
        ck_need(
            Self::checkpoint_decode(&trail, binding, &Self::checkpoint_hash(&trail)).is_err(),
            "trailing accepted",
        )?;
        names.push("trailing");
        let mut generic: ciborium::Value =
            ciborium::de::from_reader(b.as_slice()).map_err(|e| e.to_string())?;
        if let ciborium::Value::Map(m) = &mut generic {
            for (k, v) in m {
                if k.as_text() == Some("mechanism") {
                    *v = ciborium::Value::Text("other".into());
                }
            }
        }
        let mut wrong = Vec::new();
        ciborium::ser::into_writer(&generic, &mut wrong).map_err(|e| e.to_string())?;
        ck_need(
            Self::checkpoint_decode(&wrong, binding, &Self::checkpoint_hash(&wrong)).is_err(),
            "mechanism accepted",
        )?;
        names.push("mechanism");
        let mut bad = Self::checkpoint_decode(&b, binding, &h)?;
        match &mut bad.life {
            GenMind::Parent(p) => p.agent.rng.idx = 9,
            GenMind::Child(c) => c.agent.rng.idx = 9,
        };
        ck_need(
            bad.checkpoint_encode(binding).is_err(),
            "invalid RNG accepted",
        )?;
        names.push("invalid_rng");
        let mut raw_bad = Vec::new();
        ciborium::ser::into_writer(
            &GraphImageRef {
                schema: GRAPH_CK_SCHEMA,
                mechanism: GRAPH_CK_MECHANISM,
                binding,
                state: &bad,
            },
            &mut raw_bad,
        )
        .map_err(|e| e.to_string())?;
        ck_need(
            Self::checkpoint_decode(&raw_bad, binding, &Self::checkpoint_hash(&raw_bad)).is_err(),
            "invalid RNG decoded",
        )?;
        names.push("invalid_rng_decode");
        bad = Self::checkpoint_decode(&b, binding, &h)?;
        match &mut bad.life {
            GenMind::Parent(p) => {
                p.sim.w.adj.pop();
            }
            GenMind::Child(c) => {
                c.sim.w.adj.pop();
            }
        };
        raw_bad.clear();
        ciborium::ser::into_writer(
            &GraphImageRef {
                schema: GRAPH_CK_SCHEMA,
                mechanism: GRAPH_CK_MECHANISM,
                binding,
                state: &bad,
            },
            &mut raw_bad,
        )
        .map_err(|e| e.to_string())?;
        ck_need(
            Self::checkpoint_decode(&raw_bad, binding, &Self::checkpoint_hash(&raw_bad)).is_err(),
            "invalid dimensions decoded",
        )?;
        names.push("invalid_dimensions_decode");
        for field in ["pending_witness", "rng_witness", "learner_witness"] {
            let mut q = Self::checkpoint_decode(&b, binding, &h)?;
            match &mut q.life {
                GenMind::Parent(p) => match field {
                    "pending_witness" => {
                        p.sim.harvested = if p.sim.harvested.is_some() {
                            None
                        } else {
                            Some(YIELD)
                        }
                    }
                    "rng_witness" => p.u.counter = p.u.counter.wrapping_add(1),
                    _ => p.f.prior[0] += f64::EPSILON,
                },
                GenMind::Child(c) => match field {
                    "pending_witness" => {
                        c.sim.harvested = if c.sim.harvested.is_some() {
                            None
                        } else {
                            Some(YIELD)
                        }
                    }
                    "rng_witness" => c.u.counter = c.u.counter.wrapping_add(1),
                    _ => c.hm.b[0][0] += f64::EPSILON,
                },
            }
            ck_need(
                q.checkpoint_witness()? != self.checkpoint_witness()?,
                "field sensitivity",
            )?;
            names.push(field);
        }
        // Semantic sensitivity: ATP is read immediately by the next step. These copies have no authority.
        if !self.dead() && self.t() < H {
            let mut plain = Self::checkpoint_decode(&b, binding, &h)?;
            let mut changed = Self::checkpoint_decode(&b, binding, &h)?;
            match &mut changed.life {
                GenMind::Parent(p) => {
                    p.sim.atp -= 0.25;
                    p.sim.spent += 0.25;
                }
                GenMind::Child(c) => {
                    c.sim.atp -= 0.25;
                    c.sim.spent += 0.25;
                }
            };
            ck_need(
                plain.checkpoint_witness()? != changed.checkpoint_witness()?,
                "ATP sensitivity witness",
            )?;
            plain.cycle();
            changed.cycle();
            ck_need(
                plain.checkpoint_witness()? != changed.checkpoint_witness()?,
                "ATP next-step sensitivity",
            )?;
            names.push("next_step_ATP");
            if self.t() == 50 {
                ck_need(plain.atp() != changed.atp(), "ATP read sensitivity at50")?;
                names.push("actual_next_ATP_at50");
            }
        }
        Ok(names)
    }
}
