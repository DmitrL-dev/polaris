// CENV1: private physical environment state. Never an observation or an authority token.
pub(super) const CENV_PROFILE: &str = "geometric_poison_swap_v1";
pub(super) const CENV_ANCHOR_CYCLE: usize = 436;
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum EnvironmentPurpose {
    Native,
    Qualification,
}
impl EnvironmentPurpose {
    fn digest_domain(self) -> &'static [u8] {
        match self {
            Self::Native => b"POLARIS-CENV1-v2\0",
            Self::Qualification => b"CENV1-QUALIFICATION-v2\0",
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EnvironmentSpec {
    pub schema: String,
    // Required in serialized data. Missing/unknown purpose never defaults to native.
    pub purpose: EnvironmentPurpose,
    pub profile: String,
    pub identity: String,
    pub anchor_event_sha256: String,
    pub anchor_body_sha256: String,
    pub entropy_record_sha256: String,
    pub activation_id: String,
    pub anchor_cycle: usize,
    pub probability_numerator: u32,
    pub probability_denominator: u32,
}
fn cenv_need(ok: bool, message: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("CENV1: {message}")) }
}
fn cenv_raw_hash(value: &str) -> Result<[u8; 32], String> {
    cenv_need(value.len() == 64 && value.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "hash syntax")?;
    let mut bytes = [0u8; 32];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[2*i..2*i+2], 16).map_err(|e| e.to_string())?;
    }
    Ok(bytes)
}
impl EnvironmentSpec {
    // Derives an id from the immutable record digest, never from a later executable approval.
    pub(super) fn digest(&self) -> Result<[u8; 32], String> {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(self.purpose.digest_domain());
        h.update(cenv_raw_hash(&self.identity)?);
        h.update(cenv_raw_hash(&self.anchor_event_sha256)?);
        h.update(cenv_raw_hash(&self.anchor_body_sha256)?);
        h.update((self.anchor_cycle as u64).to_le_bytes());
        h.update(cenv_raw_hash(&self.entropy_record_sha256)?);
        Ok(h.finalize().into())
    }
    pub(super) fn validate(&self) -> Result<(), String> {
        cenv_need(self.schema == "polaris-cenv1-environment-spec-v2" && self.profile == CENV_PROFILE
            && self.anchor_cycle == CENV_ANCHOR_CYCLE && self.probability_numerator == 1
            && self.probability_denominator == 200, "environment law/version")?;
        cenv_need(cenv_raw_hash(&self.activation_id)? == self.digest()?, "activation digest")
    }
    pub(super) fn validate_purpose(&self, expected: EnvironmentPurpose) -> Result<(), String> {
        cenv_need(self.purpose == expected, "environment execution purpose")?;
        self.validate()
    }
    fn seed(&self) -> Result<u64, String> {
        self.validate()?;
        Ok(u64::from_le_bytes(self.digest()?[..8].try_into().map_err(|_| "seed bytes")?))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EnvironmentTransition {
    pub schema: String,
    pub activation_id: String,
    pub cycle: usize,
    pub draw_index: u64,
    pub draw_bits: u64,
    pub before_sha256: String,
    pub after_sha256: String,
    pub before_tox: [bool; 2],
    pub after_tox: [bool; 2],
    pub swapped: bool,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EnvironmentState {
    schema: String,
    algorithm: String,
    spec: EnvironmentSpec,
    rng: stand::Uniforms,
    draw_count: u64,
    last_cycle: usize,
    last_transition: Option<EnvironmentTransition>,
}
impl EnvironmentState {
    fn new(spec: &EnvironmentSpec) -> Result<Self, String> {
        Ok(Self { schema: "polaris-cenv1-environment-state-v1".into(), algorithm: "Uniforms-ChaCha12-v1".into(),
            spec: spec.clone(), rng: stand::Uniforms::new(spec.seed()?), draw_count: 0,
            last_cycle: spec.anchor_cycle, last_transition: None })
    }
    // Excludes last_transition: an event must not hash a container containing its own hash.
    fn core_digest(&self) -> Result<String, String> {
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&(&self.schema, &self.algorithm, &self.spec, &self.rng,
            self.draw_count, self.last_cycle), &mut bytes).map_err(|e| e.to_string())?;
        Ok(GraphLife::checkpoint_hash(&bytes))
    }
    fn validate(&self, cycle: usize, tox: [bool; 2]) -> Result<(), String> {
        self.spec.validate()?;
        cenv_need(self.schema == "polaris-cenv1-environment-state-v1"
            && self.algorithm == "Uniforms-ChaCha12-v1", "state/RNG version")?;
        cenv_need(cycle >= self.spec.anchor_cycle && cycle <= u32::MAX as usize
            && self.last_cycle == cycle && self.draw_count == (cycle - self.spec.anchor_cycle) as u64
            && tox[0] != tox[1], "state clock/count/mask")?;
        let initial = stand::Uniforms::new(self.spec.seed()?); // no draw or block is computed
        let blocks = (self.draw_count + 7) / 8;
        let index = if self.draw_count == 0 { 8 } else { ((self.draw_count - 1) % 8 + 1) as usize };
        cenv_need(self.rng.key == initial.key && self.rng.counter == blocks && self.rng.idx == index
            && self.rng.buf.iter().all(|v| v.is_finite() && *v >= 0.0 && *v < 1.0), "RNG position/range")?;
        if self.draw_count == 0 {
            cenv_need(self.rng.buf.iter().all(|v| v.to_bits() == 0) && self.last_transition.is_none(), "initial RNG state")?;
        } else {
            // Verify the already generated block, including its unread buffer. No next block or logical draw.
            let mut block=initial;
            block.counter=blocks-1;block.block();
            cenv_need(block.buf.iter().zip(&self.rng.buf).all(|(a,b)|a.to_bits()==b.to_bits()),"stored RNG block")?;
            let r = self.last_transition.as_ref().ok_or("CENV1: missing last transition")?;
            let u = f64::from_bits(r.draw_bits);
            cenv_need(r.schema == "polaris-cenv1-environment-transition-v1" && r.cycle == cycle
                && r.activation_id == self.spec.activation_id && r.draw_index.checked_add(1) == Some(self.draw_count)
                && r.after_sha256 == self.core_digest()? && r.after_tox == tox && r.before_tox[0] != r.before_tox[1]
                && u.is_finite() && u >= 0.0 && u < 1.0 && u.to_bits() == self.rng.buf[self.rng.idx - 1].to_bits()
                && r.swapped == (u < 1.0_f64 / 200.0_f64), "last transition binding")?;
            let mut expected = r.before_tox;
            if r.swapped { expected.swap(0, 1); }
            cenv_need(expected == r.after_tox, "swap mask")?;
            let _ = cenv_raw_hash(&r.before_sha256)?;
        }
        Ok(())
    }
    // Called solely after the physical clock gate; one logical draw even at DeadAtBase.
    fn advance(&mut self, world: &mut World, next_cycle: usize) -> Result<(), String> {
        self.validate(self.last_cycle, world.tox)?;
        cenv_need(self.last_cycle.checked_add(1) == Some(next_cycle) && next_cycle <= u32::MAX as usize,
            "next physical cycle")?;
        let before_sha256 = self.core_digest()?;
        let before_tox = world.tox;
        let draw_index = self.draw_count;
        let u = self.rng.next();
        let swapped = u < (1.0_f64 / 200.0_f64);
        if swapped { world.tox.swap(0, 1); }
        self.draw_count += 1;
        self.last_cycle = next_cycle;
        let after_sha256 = self.core_digest()?;
        self.last_transition = Some(EnvironmentTransition { schema: "polaris-cenv1-environment-transition-v1".into(),
            activation_id: self.spec.activation_id.clone(), cycle: next_cycle, draw_index, draw_bits: u.to_bits(),
            before_sha256, after_sha256, before_tox, after_tox: world.tox, swapped });
        self.validate(next_cycle, world.tox)
    }
}

impl GraphLife {
    pub(super) fn has_environment(&self) -> bool { self.environment_v1.is_some() }
    pub(super) fn reject_environment_model(&self) -> Result<(), String> {
        cenv_need(self.environment_v1.is_none(), "Active physical environment is not a model input")
    }
    pub(super) fn environment_spec(&self) -> Option<&EnvironmentSpec> {
        self.environment_v1.as_ref().map(|s| &s.spec)
    }
    pub(super) fn environment_transition(&self) -> Option<&EnvironmentTransition> {
        self.environment_v1.as_ref().and_then(|s| s.last_transition.as_ref())
    }
    // Readback only. No RNG next(), learner update, action or clock transition.
    pub(super) fn validate_environment_successor(&self,prior:&GraphLife,spec:&EnvironmentSpec,
        record:&EnvironmentTransition)->Result<(),String>{
        prior.check_environment_context(Some(spec))?;self.check_environment_context(Some(spec))?;
        let before=match &prior.environment_v1 {
            Some(s)=>s.core_digest()?, None=>EnvironmentState::new(spec)?.core_digest()?,
        };
        cenv_need(prior.t().checked_add(1)==Some(self.t()) && self.environment_transition()==Some(record)
            && record.before_sha256==before && record.before_tox==prior.sim().w.tox
            && record.after_tox==self.sim().w.tox,"saved environment successor")
    }
    /// Verifies a supplied, already committed prefix. The caller must bind its length to HEAD.
    /// Uses the pinned Uniforms generator, separately from advance(); not an independent RNG implementation.
    pub(super) fn verify_environment_prefix(&self,spec:&EnvironmentSpec,records:&[EnvironmentTransition])->Result<(),String>{
        cenv_need(self.t()==spec.anchor_cycle && !self.has_environment() && records.len()<=400,"prefix anchor/length")?;
        self.check_environment_context(Some(spec))?;
        let mut state=EnvironmentState::new(spec)?;
        let mut mask=self.sim().w.tox;
        for (i,r) in records.iter().enumerate(){
            let before=state.core_digest()?;let old_mask=mask;
            let u=state.rng.next();let swapped=u<1.0_f64/200.0_f64;
            if swapped{mask.swap(0,1);}
            state.draw_count+=1;state.last_cycle+=1;
            cenv_need(r.schema=="polaris-cenv1-environment-transition-v1" && r.activation_id==spec.activation_id
                && r.cycle==state.last_cycle && r.draw_index==i as u64 && r.draw_bits==u.to_bits()
                && r.before_sha256==before && r.after_sha256==state.core_digest()?
                && r.before_tox==old_mask && r.after_tox==mask && r.swapped==swapped,"committed prefix mismatch")?;
        }
        Ok(())
    }
    pub(super) fn check_environment_context(&self, expected: Option<&EnvironmentSpec>) -> Result<(), String> {
        match (self.environment_v1.as_ref(), expected) {
            (None, None) => Ok(()),
            (None, Some(spec)) => {
                spec.validate()?;
                cenv_need(self.t() == spec.anchor_cycle && !self.dead() && self.supports_receipt_timing()
                    && self.sim().w.tox[0] != self.sim().w.tox[1], "Armed environment anchor")
            },
            (Some(state), Some(spec)) => {
                cenv_need(&state.spec == spec && self.t() > spec.anchor_cycle, "environment/Image conflict")?;
                state.validate(self.t(), self.sim().w.tox)
            },
            (Some(_), None) => Err("CENV1: missing physical execution context".into()),
        }
    }
    fn validate_environment(&self) -> Result<(), String> {
        if let Some(state) = &self.environment_v1 {
            cenv_need(self.supports_receipt_timing() && self.clock_v1.is_some()
                && self.t() > state.spec.anchor_cycle, "Active environment profile")?;
            state.validate(self.t(), self.sim().w.tox)?;
        }
        Ok(())
    }
}
