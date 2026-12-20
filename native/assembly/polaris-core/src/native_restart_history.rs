//! Joint resource-history data. No owner construction, activation or authority.
//! The caller must additionally bind operation/repair journals and runtime state
//! under a live store Lease before any future native resume can be admitted.
use super::*;
use super::super::{Action,NetEnergy,validate_context,energy_value,ticks,boundary_debit};
use super::super::mechanics::{WorldCheckpoint,Outcome,INITIAL_RESERVE_TICKS,
    ATTEMPT_COST_TICKS,MAX_PORTION_TICKS};
#[path="restart_wire.rs"]
mod wire;

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct HistoryBoundary {
    schema:u32,
    config:SessionConfig,
    custody:u64,
    owner_key:String,
    activated_cycle:usize,
    completed_cycle:usize,
    rows:Vec<Row>,
    policy:Recipe,
    provider:ProviderRecipe,
    world:WorldCheckpoint,
    debits:boundary_debit::Ledger,
    paid_repairs:Vec<boundary_debit::PaidRepairData>,
    factor:ResourceFactor,
    initial_factor:ResourceFactor,
}

impl HistoryBoundary {
    /// Data-only same-owner one-cycle extension; never returns runtime rights.
    #[cfg(feature="native-completion-v1")]
    pub(super) fn validate_extension_from(&self,before:&Self)->Result<(),Error> {
        fn bytes<T:Serialize>(v:&T)->Result<Vec<u8>,Error>{
            let mut out=Vec::new();ciborium::into_writer(v,&mut out).map_err(|_|Error::IncompatibleCheckpoint)?;Ok(out)
        }
        self.validate()?;before.validate()?;
        if self.custody!=before.custody || self.owner_key!=before.owner_key
            || self.activated_cycle!=before.activated_cycle
            || self.completed_cycle!=before.completed_cycle.checked_add(1).ok_or(Error::Cycle)?
            || self.rows.len()!=before.rows.len().checked_add(1).ok_or(Error::Capacity)?
            || bytes(&self.config)?!=bytes(&before.config)?
            || bytes(&self.initial_factor)?!=bytes(&before.initial_factor)?
            || bytes(&self.debits)?!=bytes(&before.debits)?
            || bytes(&self.paid_repairs)?!=bytes(&before.paid_repairs)?
            || self.policy.count()!=before.policy.count().checked_add(3).ok_or(Error::Rng)?
            || self.provider.count!=before.provider.count.checked_add(1).ok_or(Error::Rng)?
            || self.provider.engine!=before.provider.engine || self.provider.domain!=before.provider.domain
            || self.provider.stream!=before.provider.stream || self.provider.seed!=before.provider.seed {
            return Err(Error::IncompatibleCheckpoint);
        }
        for(old,new)in before.rows.iter().zip(&self.rows) {
            if bytes(old)?!=bytes(new)? {return Err(Error::Mismatch);}
        }
        // Both complete validations bind policy recipes to the same config seed,
        // and factor evidence to the exact complete rows. No live RNG is advanced.
        Ok(())
    }
    pub(super) fn expected_mode(&self)->resource_owner_session::ResourceEpistemicMode {
        match self.config.mode {EpistemicMode::Eta1=>resource_owner_session::ResourceEpistemicMode::Eta1,
            EpistemicMode::Eta0=>resource_owner_session::ResourceEpistemicMode::Eta0}
    }
    pub(super) fn paid_revision(&self,id:u64)->Option<u64> {self.debits.paid_revision(id)}
    pub(super) fn owner_key(&self)->&str {&self.owner_key}
    pub(super) fn binding(&self)->([u8;32],u64,u64) {(self.config.binding_id,self.config.epoch,self.custody)}
    pub(super) fn rows(&self)->&[Row] {&self.rows}
    pub(super) fn paid_repairs(&self)->&[boundary_debit::PaidRepairData] {&self.paid_repairs}
    pub(super) fn initial_cycle(&self)->usize {self.activated_cycle}
    pub(super) fn input_atp_bits(&self,revision:usize)->Result<u32,Error> {
        self.debits.input_atp_bits(revision,&self.rows)
    }
    pub(super) fn factor_bytes(&self)->Result<[Vec<u8>;2],Error> {
        Ok([serde_json::to_vec(&self.factor).map_err(|_|Error::IncompatibleCheckpoint)?,
            serde_json::to_vec(&self.initial_factor).map_err(|_|Error::IncompatibleCheckpoint)?])
    }
    pub(super) fn validate_owner(&self,o:&crate::lifecycle::Organism)->Result<(),Error> {
        self.validate()?;
        if self.owner_key!=o.soul.pubkey_hex() || self.completed_cycle!=o.cycle
            || self.world.metabolism_cycle!=o.metabolism.cycle
            || self.world.metabolism_atp_bits!=o.metabolism.atp.to_bits()
            || self.world.metabolism_capacity_bits!=o.metabolism.atp_max.to_bits() {
            return Err(Error::OwnerMismatch);
        }
        Ok(())
    }
    pub(super) fn into_native_parts(mut self,o:&crate::lifecycle::Organism,
        permit:&resource_owner_session::paid_repair::restart::ResumePermit<'_>)
        ->Result<(SessionConfig,Controller,Provider,ResourceFactor,ResourceFactor),Error> {
        self.validate_owner(o)?;
        let factor=self.factor.resume_under_permit(permit).map_err(|_|Error::IncompatibleCheckpoint)?;
        let initial=self.initial_factor.resume_under_permit(permit).map_err(|_|Error::IncompatibleCheckpoint)?;
        self.debits.reserve_resume_capacity()?;
        let mut provider=Provider::new(self.config.law,self.config.environment_seed);
        for _ in 0..self.provider.count {provider.next_condition()?;}
        if provider.recipe()!=self.provider {return Err(Error::Rng);}
        let controller=Controller {owner_key:self.owner_key,activated_cycle:self.activated_cycle,
            last_choice_cycle:self.completed_cycle,rows:self.rows,rng:PolicyRng::replay(&self.policy)?,
            pending:None,retired:false,world:InternalResourceV1::restore_component(self.world,&o.metabolism)
                .map_err(|_|Error::Mechanical)?,boundary_debits:Some(self.debits),
            aif_profile_present:true,aif_step:None,
};
        controller.check_owner(o)?;
        Ok((self.config,controller,provider,factor,initial))
    }
    /// Capture only a complete resource boundary. Exact native histories and
    /// one-shot latches are mandatory separate members of the eventual envelope.
    pub(super) fn capture(c:&Controller,m:&Metabolism,
        config:&SessionConfig,custody:u64,provider:&Provider,factor:&ResourceFactor,
        initial_factor:&ResourceFactor,paid_repairs:Vec<boundary_debit::PaidRepairData>)->Result<Self,Error> {
        if c.retired || c.world.poison().is_some() {return Err(Error::Retired);}
        if c.pending.is_some() || c.aif_step.is_some() {return Err(Error::Pending);}
        if !c.aif_profile_present || !factor.active() || !initial_factor.active()
            || provider.law!=config.law {return Err(Error::IncompatibleCheckpoint);}
        let wire=Self {schema:1,config:config.clone(),custody,owner_key:c.owner_key.clone(),
            activated_cycle:c.activated_cycle,completed_cycle:c.last_choice_cycle,
            rows:c.rows.clone(),policy:c.rng.recipe(),provider:provider.recipe(),
            world:c.world.checkpoint(m),debits:c.boundary_debits.as_ref()
                .ok_or(Error::IncompatibleCheckpoint)?.clone(),
            factor:factor.clone(),initial_factor:initial_factor.clone(),paid_repairs};
        // Decode makes only these private copies inactive, exactly as on disk.
        // The live factors retain their state and authority. No learner replay.
        let wire=Self::decode(&wire.encode()?)?;
        if wire.world.metabolism_cycle!=m.cycle {return Err(Error::Cycle);}
        Ok(wire)
    }
    pub(in crate::internal_resource_choice) fn encode(&self)->Result<Vec<u8>,Error> {
        let mut bytes=Vec::new();
        ciborium::into_writer(self,&mut bytes).map_err(|_|Error::IncompatibleCheckpoint)?;
        if bytes.len()>MAX_BYTES {return Err(Error::Capacity);}
        Ok(bytes)
    }
    pub(in crate::internal_resource_choice) fn decode(bytes:&[u8])->Result<Self,Error> {
        if bytes.is_empty() || bytes.len()>MAX_BYTES {return Err(Error::Capacity);}
        // Preflight collection bounds before serde allocation; exact one item.
        wire::bounded_cbor(bytes).map_err(|_|Error::IncompatibleCheckpoint)?;
        let wire:Self=ciborium::from_reader(bytes).map_err(|_|Error::IncompatibleCheckpoint)?;
        wire.validate()?;
        Ok(wire)
    }
    fn validate(&self)->Result<(),Error> {
        let n=self.rows.len();
        if self.schema!=1 || n>MAX_ROWS || n>EXPERIENCE_CAPACITY || self.custody==0
            || self.config.epoch==0 || self.owner_key.is_empty()
            || self.completed_cycle.checked_sub(self.activated_cycle)!=Some(n)
            || self.world.schema_version!=1 || self.world.poison.is_some()
            || self.world.first_cycle!=self.activated_cycle
            || self.world.metabolism_cycle!=self.completed_cycle
            || self.world.revision!=n as u64
            || self.world.last_cycle!=self.rows.last().map(|r|r.actual.cycle)
            || self.policy.count()!=3*n as u64 || self.provider.count!=n as u64 {
            return Err(Error::IncompatibleCheckpoint);
        }
        let mut policy=PolicyRng::start_recipe(&self.policy)?;
        if !policy.matches_seed(self.config.channel_seed) {return Err(Error::Rng);}
        let mut provider=Provider::new(self.config.law,self.config.environment_seed);
        let mut reserve=INITIAL_RESERVE_TICKS;let mut dissipated=0u64;let mut paid_attempts=0u64;
        let mut history=Vec::with_capacity(n);
        for (i,row) in self.rows.iter().enumerate() {
            let r=&row.actual;let need=row.choice.need;
            if row.choice.channel!=ChannelKind::AifBetaResourceV1
                || row.choice.sequence!=i as u64+1 || r.revision_before!=i as u64
                || r.revision_after!=i as u64+1
                || r.cycle!=self.activated_cycle.checked_add(i+1).ok_or(Error::Cycle)?
                || row.choice.cycle!=r.cycle || row.choice.action!=r.action
                || row.choice.score.is_none_or(|s|!s.is_finite())
                || row.draws!=policy.next_choice()? || r.reserve_before_ticks!=reserve
                || r.dissipated_before_ticks!=dissipated {return Err(Error::Mismatch);}
            validate_context(&row.context,need)?;
            let mut m=Metabolism::new(f32::from_bits(r.atp_before_bits),energy_value(need.capacity_ticks)?);
            m.cycle=r.cycle;
            if Need::observe(&m)?!=need || NetEnergy::from_receipt(r)?!=row.net {return Err(Error::Mismatch);}
            let checkpoint=WorldCheckpoint {schema_version:1,reserve_ticks:reserve,
                dissipated_ticks:dissipated,revision:i as u64,first_cycle:self.activated_cycle,
                last_cycle:if i==0 {None} else {Some(r.cycle-1)},poison:None,
                metabolism_atp_bits:m.atp.to_bits(),metabolism_capacity_bits:m.atp_max.to_bits(),
                metabolism_cycle:m.cycle};
            let world=InternalResourceV1::restore_component(checkpoint,&m).map_err(|_|Error::Mechanical)?;
            let condition=provider.next_condition()?;
            match r.action {
                Action::RequestLocalAbsorption=>{
                    if paid_attempts>=self.config.cost_bound.max_paid_attempts
                        || need.atp_ticks.checked_sub(ATTEMPT_COST_TICKS)
                            .is_none_or(|n|n<self.config.cost_bound.minimum_post_attempt_atp_ticks) {
                        return Err(Error::IncompatibleCheckpoint);
                    }
                    world.full_batch_certificate(&m,i as u64).map_err(|_|Error::Mechanical)?
                        .validate_receipt(r).map_err(|_|Error::Mechanical)?;
                    let expected=match condition {TransferCondition::Available=>Outcome::Absorbed,
                        TransferCondition::Blocked=>Outcome::Blocked};
                    if r.outcome!=expected || r.actual_cost_ticks!=ATTEMPT_COST_TICKS {
                        return Err(Error::Mismatch);
                    }
                    if r.actual_received_ticks!=0 && r.actual_received_ticks!=MAX_PORTION_TICKS {
                        return Err(Error::Mismatch);
                    }
                    paid_attempts+=1;
                },
                Action::Idle=>{
                    if need.atp_ticks<self.config.cost_bound.minimum_post_attempt_atp_ticks {
                        return Err(Error::IncompatibleCheckpoint);
                    }
                    world.nonabsorbing_certificate(&m,i as u64)
                        .map_err(|_|Error::Mechanical)?.validate_receipt(r).map_err(|_|Error::Mechanical)?;
                },
            }
            reserve=r.reserve_after_ticks;dissipated=r.dissipated_after_ticks;
            history.push((need,*r));
        }
        if policy.recipe()!=self.policy || provider.recipe()!=self.provider {return Err(Error::Rng);}
        if reserve!=self.world.reserve_ticks || dissipated!=self.world.dissipated_ticks {
            return Err(Error::Mismatch);
        }
        let mut current=Metabolism::new(f32::from_bits(self.world.metabolism_atp_bits),
            f32::from_bits(self.world.metabolism_capacity_bits));current.cycle=self.completed_cycle;
        // Constructors may clamp unsupported input: reject any such change.
        if current.atp.to_bits()!=self.world.metabolism_atp_bits
            || current.atp_max.to_bits()!=self.world.metabolism_capacity_bits {return Err(Error::Energy);}
        let need=Need::observe(&current)?;
        if self.rows.last().is_some_and(|r|r.choice.need.capacity_ticks!=need.capacity_ticks) {
            return Err(Error::Energy);
        }
        let view=ResourceView {sensor_schema:SENSOR_SCHEMA,source_schema:MECHANICS_SCHEMA as u64,
            binding_id:self.config.binding_id,epoch:self.config.epoch,cycle:self.completed_cycle,
            cue:LocalPortCue::FiniteLocalPortV1,need};
        let context=view.stationary_context();
        self.factor.validate_restart_history(&self.owner_key,&context,self.config.cost_bound,&history)
            .map_err(|_|Error::IncompatibleCheckpoint)?;
        self.initial_factor.validate_restart_history(&self.owner_key,&context,self.config.cost_bound,&[])
            .map_err(|_|Error::IncompatibleCheckpoint)?;
        let final_bits=self.debits.validate_restart(&self.owner_key,self.config.binding_id,
            self.custody,self.config.epoch,self.activated_cycle,&self.rows,&self.paid_repairs)?;
        if final_bits!=current.atp.to_bits() {return Err(Error::Mismatch);}
        ticks(current.atp)?;
        Ok(())
    }
}
