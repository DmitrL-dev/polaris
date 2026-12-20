//! Exact selected root scalars and the nested SelfHonesty values.
//! This section grants neither whole-state equivalence nor branch permission.
use crate::lifecycle::Organism;

mod layout;
mod honesty;

const MAGIC: &[u8; 8] = b"C1RTV002";
const HEADER_BYTES: usize = 32;
// Only the cfg switches affecting this fixed-value section, not a build attestation.
const FIELD_CFG_MASK: u64 = (cfg!(feature = "cuda_graphs") as u64)
    | ((cfg!(feature = "tensor_cores") as u64) << 1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1RootValueFault {
    Platform,
    CaptureCycle,
    RestoreCycle,
    BaselineCycle,
    BaselineMismatch,
    Owner,
    ImageMismatch,
    ImageLayout,
    MissingField,
    MissingAttractorMemory,
    MissingDeepThinking,
}

/// Closed local encoding vocabulary. Raw float values are integer bit patterns.
/// No decoder consumes an external section or constructs a native owner.
trait FixedValue: Copy {
    type Raw: Copy;
    const WIDTH: usize;
    fn raw(self) -> Self::Raw;
    fn native(raw: Self::Raw) -> Self;
    fn append(raw: Self::Raw, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault>;
}

fn put(out: &mut [u8], cursor: &mut usize, bytes: &[u8]) -> Result<(), C1RootValueFault> {
    let end = cursor.checked_add(bytes.len()).ok_or(C1RootValueFault::ImageLayout)?;
    out.get_mut(*cursor..end).ok_or(C1RootValueFault::ImageLayout)?
        .copy_from_slice(bytes);
    *cursor = end;
    Ok(())
}

macro_rules! integer_value {
    ($ty:ty, $width:expr) => {
        impl FixedValue for $ty {
            type Raw = Self;
            const WIDTH: usize = $width;
            fn raw(self) -> Self { self }
            fn native(raw: Self) -> Self { raw }
            fn append(raw: Self, out: &mut [u8], cursor: &mut usize)
                -> Result<(), C1RootValueFault> {
                put(out, cursor, &raw.to_le_bytes())
            }
        }
    };
}
integer_value!(u32, 4);
integer_value!(u64, 8);

impl FixedValue for usize {
    type Raw = usize;
    const WIDTH: usize = 8;
    fn raw(self) -> Self { self }
    fn native(raw: Self) -> Self { raw }
    fn append(raw: Self, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault> {
        let word = u64::try_from(raw).map_err(|_| C1RootValueFault::Platform)?;
        put(out, cursor, &word.to_le_bytes())
    }
}

impl FixedValue for f32 {
    type Raw = u32;
    const WIDTH: usize = 4;
    fn raw(self) -> u32 { self.to_bits() }
    fn native(raw: u32) -> Self { Self::from_bits(raw) }
    fn append(raw: u32, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault> {
        put(out, cursor, &raw.to_le_bytes())
    }
}

impl FixedValue for bool {
    type Raw = bool;
    const WIDTH: usize = 1;
    fn raw(self) -> Self { self }
    fn native(raw: Self) -> Self { raw }
    fn append(raw: Self, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault> {
        put(out, cursor, &[u8::from(raw)])
    }
}

impl FixedValue for [u8; 32] {
    type Raw = Self;
    const WIDTH: usize = 32;
    fn raw(self) -> Self { self }
    fn native(raw: Self) -> Self { raw }
    fn append(raw: Self, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault> {
        put(out, cursor, &raw)
    }
}

impl<T: FixedValue> FixedValue for Option<T> {
    type Raw = Option<T::Raw>;
    const WIDTH: usize = 1 + T::WIDTH;
    fn raw(self) -> Self::Raw { self.map(T::raw) }
    fn native(raw: Self::Raw) -> Self { raw.map(T::native) }
    fn append(raw: Self::Raw, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault> {
        match raw {
            Some(value) => {
                put(out, cursor, &[1])?;
                T::append(value, out, cursor)
            }
            None => {
                put(out, cursor, &[0])?;
                let end = cursor.checked_add(T::WIDTH).ok_or(C1RootValueFault::ImageLayout)?;
                out.get_mut(*cursor..end).ok_or(C1RootValueFault::ImageLayout)?.fill(0);
                *cursor = end;
                Ok(())
            }
        }
    }
}

impl<A: FixedValue, B: FixedValue, C: FixedValue> FixedValue for (A, B, C) {
    type Raw = (A::Raw, B::Raw, C::Raw);
    const WIDTH: usize = A::WIDTH + B::WIDTH + C::WIDTH;
    fn raw(self) -> Self::Raw { (A::raw(self.0), B::raw(self.1), C::raw(self.2)) }
    fn native(raw: Self::Raw) -> Self { (A::native(raw.0), B::native(raw.1), C::native(raw.2)) }
    fn append(raw: Self::Raw, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault> {
        A::append(raw.0, out, cursor)?;
        B::append(raw.1, out, cursor)?;
        C::append(raw.2, out, cursor)
    }
}

macro_rules! fixed_root_fields {
    ($($(#[$attr:meta])* $name:ident : $ty:ty,)*) => {
        const FIELD_COUNT: u64 = {
            let mut count = 1 + honesty::FIELD_COUNT;
            $($(#[$attr])* { count += 1; })*
            count
        };
        pub(super) const IMAGE_BYTES: usize = {
            let mut width = HEADER_BYTES + <usize as FixedValue>::WIDTH + honesty::IMAGE_BYTES;
            $($(#[$attr])* { width += <$ty as FixedValue>::WIDTH; })*
            width
        };

        #[derive(Clone, Copy)]
        struct RootValues {
            cycle: usize,
            $($(#[$attr])* $name: <$ty as FixedValue>::Raw,)*
            honesty: honesty::HonestyValues,
        }
        struct RootTargets<'a> {
            cycle: &'a mut usize,
            $($(#[$attr])* $name: &'a mut $ty,)*
            honesty: honesty::HonestyTargets<'a>,
        }

        impl RootValues {
            fn capture(live: &Organism) -> Self {
                Self { cycle: live.cycle,
                    $($(#[$attr])* $name: <$ty as FixedValue>::raw(live.$name),)*
                    honesty: honesty::HonestyValues::capture(&live.honesty) }
            }

            fn image(&self) -> Result<[u8; IMAGE_BYTES], C1RootValueFault> {
                let mut bytes = [0; IMAGE_BYTES];
                let mut cursor = 0;
                put(&mut bytes, &mut cursor, MAGIC)?;
                u64::append(64, &mut bytes, &mut cursor)?;
                u64::append(FIELD_CFG_MASK, &mut bytes, &mut cursor)?;
                u64::append(FIELD_COUNT, &mut bytes, &mut cursor)?;
                usize::append(self.cycle, &mut bytes, &mut cursor)?;
                $($(#[$attr])* {
                    <$ty as FixedValue>::append(self.$name, &mut bytes, &mut cursor)?;
                })*
                self.honesty.append(&mut bytes, &mut cursor)?;
                if cursor != IMAGE_BYTES { return Err(C1RootValueFault::ImageLayout); }
                Ok(bytes)
            }

            /// Split one original borrow into disjoint addressed targets only.
            fn bind<'a>(self, live: &'a mut Organism) -> Result<C1RootSplit<'a>, C1RootValueFault> {
                let field = live.field_heart.as_mut().ok_or(C1RootValueFault::MissingField)?;
                let attractor = live.attractor_memory.as_mut()
                    .ok_or(C1RootValueFault::MissingAttractorMemory)?;
                let thinking = live.deep_thinking.as_mut()
                    .ok_or(C1RootValueFault::MissingDeepThinking)?;
                let targets = RootTargets { cycle: &mut live.cycle,
                    $($(#[$attr])* $name: &mut live.$name,)*
                    honesty: honesty::HonestyTargets::bind(&mut live.honesty) };
                Ok(C1RootSplit { values: C1BoundRootValues { targets, saved: self },
                    field, attractor, thinking, provenance: &mut live.field_rule_provenance,
                    cell: &mut live.cell,
                    continuity: &mut live.continuity,
                    hippocampus: &mut live.hippocampus,
                    self_mod: &mut live.self_mod,
                    metacog: &mut live.metacog,
                    hypothalamus: &mut live.hypothalamus,
                    cep: &mut live.cep,
                    bequest: &mut live.bequest,
                    immune: &mut live.immune,
                    meiosis_gate: &mut live.meiosis_gate,
                    eureka_cal: &mut live.eureka_cal,
                    recent_eureka_cycles: &mut live.recent_eureka_cycles,
                    c1_recent_eureka_cycles_origin: &mut live.c1_recent_eureka_cycles_origin,
                    #[cfg(feature = "c1-cell-transaction-v1")]
                    autobiography: &mut live.autobiography,
                    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
                    metabolism: &mut live.metabolism,
                    #[cfg(feature = "c1-feedback-checkpoint-v1")]
                    pcl: &mut live.pcl,
                    #[cfg(feature = "c1-feedback-checkpoint-v1")]
                    cig: &mut live.cig,
                    #[cfg(feature = "c1-feedback-checkpoint-v1")]
                    linearity: &mut live.linearity,
                    #[cfg(feature = "c1-sleep-checkpoint-v1")]
                    sleep_cycle: &mut live.sleep_cycle,
                    #[cfg(feature = "c1-sleep-checkpoint-v1")]
                    last_metabolism_state: &mut live.last_metabolism_state,
                    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
                    astrocyte: &mut live.astrocyte,
                    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
                    last_awake_h: &mut live.last_awake_h })
            }
        }

        impl RootTargets<'_> {
            fn write_values_then_cycle(self, saved: RootValues) {
                $($(#[$attr])* { *self.$name = <$ty as FixedValue>::native(saved.$name); })*
                self.honesty.commit(saved.honesty);
                // Last native write in this section. Not permission to run/rearm.
                *self.cycle = saved.cycle;
            }
        }

        #[cfg(test)]
        struct FixedFixture {
            cycle: usize,
            $($(#[$attr])* $name: $ty,)*
            honesty: crate::self_honesty::SelfHonesty,
        }
        #[cfg(test)]
        impl FixedFixture {
            fn pattern(salt: u32) -> Self {
                let mut ordinal = 0;
                Self { cycle: 93,
                    $($(#[$attr])* $name: {
                        ordinal += 1;
                        <$ty as tests::ProbeValue>::probe(ordinal, salt)
                    },)*
                    honesty: tests::honesty_pattern(salt) }
            }
            fn values(&self) -> RootValues {
                RootValues { cycle: self.cycle,
                    $($(#[$attr])* $name: <$ty as FixedValue>::raw(self.$name),)*
                    honesty: honesty::HonestyValues::capture(&self.honesty) }
            }
            fn targets(&mut self) -> RootTargets<'_> {
                RootTargets { cycle: &mut self.cycle,
                    $($(#[$attr])* $name: &mut self.$name,)*
                    honesty: honesty::HonestyTargets::bind(&mut self.honesty) }
            }
        }
    };
}

// Exact declaration order, apart from cycle (declared separately and written last).
// cfg attributes are field-local. SelfHonesty follows these fields as a fixed tail;
// other named nested types remain separate obligations.
fixed_root_fields! {
    cycle_speed_factor: f32,
    total_score: f32,
    total_eurekas: usize,
    total_stagnations: usize,
    total_immune_blocks: usize,
    last_cycle_score: f32,
    eureka_window_size: usize,
    use_custom_kernels: bool,
    last_crystallization_ratio: f32,
    last_novelty_error: f32,
    recall_baseline: f32,
    last_recall_surprise: f32,
    action_rhythm_baseline: f32,
    acted_outward_this_cycle: bool,
    cutwatch_last_eurekas: usize,
    cutwatch_last_cycle: usize,
    last_invariants_all_hold: Option<bool>,
    last_world_surprise: f32,
    competence_baseline_ema: f32,
    last_drive_reward: f32,
    last_field_competence: f32,
    pending_hyp: Option<(u32, f32, usize)>,
    stdp_w_baseline: f32,
    _nca_first_fire_logged: bool,
    thermo_nvml_unavailable_logged: bool,
    markov_prev_breath_phase: f32,
    markov_last_emit_cycle: usize,
    markov_total_bytes_received: u64,
    markov_total_voice_reads: u32,
    markov_total_peer_drained: u32,
    markov_snapshot_at_last_emit: (u64, u32, u32),
    markov_last_architect_voice_cycle: Option<usize>,
    markov_last_outgoing_write_cycle: Option<usize>,
    markov_peer_org_count: usize,
    high_hunger_cycles: usize,
    force_hap_once: bool,
    forced_d_model_target: Option<usize>,
    force_rtl_test: bool,
    causal_probe_seeded: bool,
    causal_probe_last_cycle: usize,
    causal_probe_total: usize,
    current_effector_action_idx: Option<usize>,
    last_effector_prediction_error: Option<f32>,
    last_effector_prediction_shuffle_error: Option<f32>,
    effector_prediction_samples: usize,
    last_agency_self_prediction_error: Option<f32>,
    last_agency_self_prediction_shuffle_error: Option<f32>,
    agency_self_prediction_samples: usize,
    last_known_atp: f32,
    cortisol_ema: f32,
    drive_reward_coupling: bool,
    consecutive_non_pristine: u64,
    entropy_seed: [u8; 32],
    total_dreams: u64,
    last_quarantine_cycle: Option<usize>,
    over_confidence_streak: u32,
    omega_deploy_grace_cycle: Option<u64>,
    #[cfg(feature = "cuda_graphs")]
    cycle_graph_d_model: Option<usize>,
    #[cfg(feature = "cuda_graphs")]
    last_use_custom_kernels: bool,
    #[cfg(feature = "tensor_cores")]
    conscience_projector_gpu_upload_attempted: bool,
    #[cfg(feature = "tensor_cores")]
    last_conscience_reortho_cycle: u64,
    audio_emit_interval: usize,
    audio_blend_weight: f32,
    vision_blend_weight: f32,
    visual_compose_interval: usize,
    sprint62_migration_cycle: Option<usize>,
}

pub(super) struct C1RootValueCheckpoint {
    original: *const Organism,
    saved: RootValues,
}

pub(super) struct C1BoundRootValues<'a> {
    targets: RootTargets<'a>,
    saved: RootValues,
}

pub(super) struct C1RootSplit<'a> {
    pub(super) values: C1BoundRootValues<'a>,
    pub(super) field: &'a mut crate::field_cognition::FieldCognition,
    pub(super) provenance: &'a mut crate::live_field_provenance::LiveFieldProvenance,
    pub(super) attractor: &'a mut crate::attractor_memory::AttractorMemory,
    pub(super) thinking: &'a mut crate::deep_thinking::DeepThinkingManager,
    pub(super) cell: &'a mut crate::cell::PolarRecurrentCell,
    pub(super) continuity: &'a mut crate::continuity_engine::ContinuityEngine,
    pub(super) hippocampus: &'a mut crate::goal_directed::Hippocampus,
    pub(super) self_mod: &'a mut crate::self_mod::SelfMod,
    pub(super) metacog: &'a mut crate::metacog::MetaCog,
    pub(super) hypothalamus: &'a mut crate::hypothalamus::Hypothalamus,
    pub(super) cep: &'a mut crate::compression_efficiency::CompressionEfficiency,
    pub(super) bequest: &'a mut crate::bequest::Bequest,
    pub(super) immune: &'a mut crate::immune_system::ImmuneSystem,
    pub(super) meiosis_gate: &'a mut Option<crate::meiosis_gate::MeiosisGate>,
    pub(super) eureka_cal: &'a mut super::super::EurekaCalibrator,
    pub(super) recent_eureka_cycles: &'a mut std::collections::VecDeque<usize>,
    pub(super) c1_recent_eureka_cycles_origin: &'a mut super::super::c1_eureka::C1EurekaOrigin,
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(super) autobiography: &'a mut crate::autobiography::Autobiography,
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    pub(super) metabolism: &'a mut crate::metabolism::Metabolism,
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    pub(super) pcl: &'a mut crate::pcl_filter::PclFilter,
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    pub(super) cig: &'a mut crate::curiosity_decomposition::CigDecomposer,
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    pub(super) linearity: &'a mut crate::linearity_injector::LinearityInjector,
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    pub(super) sleep_cycle: &'a mut crate::sleep_glymphatic::SleepCycle,
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    pub(super) last_metabolism_state: &'a mut Option<crate::metabolism::LifecycleState>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(super) astrocyte: &'a mut Option<crate::astrocyte_gate::AstrocyteGate>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(super) last_awake_h: &'a mut Option<ndarray::Array1<f32>>,
}

fn check_platform() -> Result<(), C1RootValueFault> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1RootValueFault::Platform);
    }
    Ok(())
}

impl C1RootValueCheckpoint {
    pub(super) fn capture_at_c93(live: &Organism) -> Result<Self, C1RootValueFault> {
        check_platform()?;
        if live.cycle != 93 { return Err(C1RootValueFault::CaptureCycle); }
        layout::acknowledge_schema(live);
        Ok(Self { original: live as *const Organism, saved: RootValues::capture(live) })
    }

    pub(super) fn canonical_bytes(&self) -> Result<[u8; IMAGE_BYTES], C1RootValueFault> {
        self.saved.image()
    }

    /// Current declared scalar bytes on the original owner, without cycle
    /// admission or another checkpoint. The actual native cycle is preserved.
    pub(super) fn current_fixed_bytes(&self, live: &Organism)
        -> Result<[u8; IMAGE_BYTES], C1RootValueFault> {
        check_platform()?;
        if self.original != live as *const Organism { return Err(C1RootValueFault::Owner); }
        // Guards precede evaluation of the raw capture. The private helper
        // repeats them so scalar fixtures do not bypass its identity contract.
        let current = RootValues::capture(live);
        self.current_image(live as *const Organism, current)
    }

    fn current_image(&self, original: *const Organism, current: RootValues)
        -> Result<[u8; IMAGE_BYTES], C1RootValueFault> {
        check_platform()?;
        if original != self.original { return Err(C1RootValueFault::Owner); }
        current.image()
    }

    // The raw identity is only compared, never dereferenced. Native entry below
    // supplies both the original pointer and values from the actual live owner.
    fn check_current_c93(&self, original: *const Organism, current: RootValues)
        -> Result<(), C1RootValueFault> {
        check_platform()?;
        if original != self.original { return Err(C1RootValueFault::Owner); }
        if current.cycle != 93 { return Err(C1RootValueFault::BaselineCycle); }
        if current.image()? != self.saved.image()? {
            return Err(C1RootValueFault::BaselineMismatch);
        }
        Ok(())
    }

    /// Pure comparison of this declared fixed section, not a restore receipt.
    /// Reading values does not mint another checkpoint or grant branch authority.
    pub(super) fn verify_fixed_c93(&self, live: &Organism) -> Result<(), C1RootValueFault> {
        self.check_current_c93(live as *const Organism, RootValues::capture(live))
    }

    fn check_restore(&self, original: *const Organism, cycle: usize, section: &[u8])
        -> Result<(), C1RootValueFault> {
        check_platform()?;
        if original != self.original { return Err(C1RootValueFault::Owner); }
        if cycle != 95 { return Err(C1RootValueFault::RestoreCycle); }
        if section != &self.canonical_bytes()?[..] { return Err(C1RootValueFault::ImageMismatch); }
        Ok(())
    }

    pub(super) fn bind_to<'a>(&self, live: &'a mut Organism, section: &[u8])
        -> Result<C1RootSplit<'a>, C1RootValueFault> {
        self.check_restore(&*live as *const Organism, live.cycle, section)?;
        self.saved.bind(live)
    }
}

impl C1BoundRootValues<'_> {
    pub(super) fn commit(self) {
        self.targets.write_values_then_cycle(self.saved);
    }
}

#[cfg(test)]
mod tests;
