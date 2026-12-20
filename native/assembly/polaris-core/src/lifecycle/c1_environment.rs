//! C1 source candidate: a captured, immutable functional Unix-seconds clock.
//! No global clock interception or full lifecycle/state closure is claimed.
use super::Organism;
use super::c1_config::{self, C1ConfigFault, C1ConfigPhase};
use super::c1_primary::C1CycleRuntime;
use crate::cell::c1_accuracy::C1AccuracyFault;
#[cfg(feature = "c1-cell-transaction-v1")]
use crate::cell::c1_transaction::C1CellFault;
#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
use crate::astrocyte_gate::c1_checkpoint::C1AstroFault;
use crate::deep_thinking::c1_journal::{C1DeepThinkingFault, C1DeepThinkingJournal};
use crate::deep_thinking::c1_history::route::C1HistoryRouteFault;
use crate::attractor_memory::c1_journal::{C1AttractorFault, C1AttractorJournal};
use crate::field_cognition::FieldPerceptShape;
use crate::substrate_sensor::c1_replay::{C1SensorBudget, C1SensorFault};

const CHECKPOINT_CYCLE: usize = 93;
const LAST_CYCLE: usize = 95;
const IMAGE_MAGIC: &[u8; 8] = b"C1CLK001";
const IMAGE_BYTES: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ClockFault {
    WrongCheckpointCycle,
    MissingContinuityFrame,
    WrongContinuityFrame,
    TimestampOverflow,
    WrongCycle,
    CycleOverflow,
    ImageMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1EnvironmentFault {
    Config(C1ConfigFault),
    Continuity(crate::continuity_engine::c1_checkpoint::C1ContinuityFault),
    #[cfg(feature = "c1-side-input-gate-v1")]
    SideInput(super::c1_side_input::C1SideInputFault),
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    Astro(C1AstroFault),
    Clock(C1ClockFault),
    Sensor(C1SensorFault),
    MissingClock,
    MissingFrozenSensor,
    AlreadyInstalled,
    MissingPrimaryField,
    FieldBirthForbidden,
    RuleProposerPresent,
    RuleProposalForbidden,
    MissingPrimaryRng,
    UnexpectedPrimaryRng,
    UnsupportedPrimaryProfile,
    MissingDeepThinking,
    DeepThinking(C1DeepThinkingFault),
    History(C1HistoryRouteFault),
    Accuracy(C1AccuracyFault),
    #[cfg(feature = "c1-cell-transaction-v1")]
    Cell(C1CellFault),
    MissingAttractorMemory,
    Attractor(C1AttractorFault),
}

/// Immutable E* input, not an owner/provenance capability or RNG cursor.
/// Copying these values does not authorize a new organism or a branch replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct C1Clock {
    anchor_seconds: u64,
}

impl C1Clock {
    fn capture(
        organism_cycle: usize,
        last_frame: Option<(usize, u64)>,
    ) -> Result<Self, C1ClockFault> {
        if organism_cycle != CHECKPOINT_CYCLE {
            return Err(C1ClockFault::WrongCheckpointCycle);
        }
        let (frame_cycle, anchor_seconds) =
            last_frame.ok_or(C1ClockFault::MissingContinuityFrame)?;
        if frame_cycle != CHECKPOINT_CYCLE {
            return Err(C1ClockFault::WrongContinuityFrame);
        }
        // Reject the entire window before installing or running any branch.
        anchor_seconds
            .checked_add(2)
            .ok_or(C1ClockFault::TimestampOverflow)?;
        Ok(Self { anchor_seconds })
    }

    fn unix_seconds(&self, organism_cycle: usize) -> Result<u64, C1ClockFault> {
        if !(CHECKPOINT_CYCLE..=LAST_CYCLE).contains(&organism_cycle) {
            return Err(C1ClockFault::WrongCycle);
        }
        let delta = (organism_cycle - CHECKPOINT_CYCLE) as u64;
        self.anchor_seconds
            .checked_add(delta)
            .ok_or(C1ClockFault::TimestampOverflow)
    }

    fn check_cycle_start(&self, previous_cycle: usize) -> Result<(), C1ClockFault> {
        let next = previous_cycle
            .checked_add(1)
            .ok_or(C1ClockFault::CycleOverflow)?;
        if next != 94 && next != 95 {
            return Err(C1ClockFault::WrongCycle);
        }
        self.unix_seconds(next).map(|_| ())
    }

    fn image(&self) -> [u8; IMAGE_BYTES] {
        let mut bytes = [0; IMAGE_BYTES];
        bytes[..8].copy_from_slice(IMAGE_MAGIC);
        bytes[8..16].copy_from_slice(&(CHECKPOINT_CYCLE as u64).to_le_bytes());
        bytes[16..24].copy_from_slice(&self.anchor_seconds.to_le_bytes());
        bytes
    }

    /// Validate against the retained C93 clock; never decode into a new anchor.
    fn validate_image(&self, bytes: &[u8]) -> Result<(), C1ClockFault> {
        if bytes == &self.image()[..] {
            Ok(())
        } else {
            Err(C1ClockFault::ImageMismatch)
        }
    }
}

fn paired_clock(
    clock: Option<&C1Clock>,
    sensor_status: Result<bool, C1SensorFault>,
) -> Result<Option<&C1Clock>, C1EnvironmentFault> {
    let frozen = sensor_status.map_err(C1EnvironmentFault::Sensor)?;
    match (clock, frozen) {
        (None, false) => Ok(None),
        (Some(clock), true) => Ok(Some(clock)),
        (None, true) => Err(C1EnvironmentFault::MissingClock),
        (Some(_), false) => Err(C1EnvironmentFault::MissingFrozenSensor),
    }
}

/// ABSENT_REQUIRED for the fixed fresh-source C1 profile. Never clear a slot.
/// Generic only so synthetic fixtures need no native owner or RNG constructor.
fn require_absent_rule_proposer<T>(proposer: &Option<T>) -> Result<(), C1EnvironmentFault> {
    if proposer.is_some() { return Err(C1EnvironmentFault::RuleProposerPresent); }
    Ok(())
}

/// Ordinary execution needs both no explicit C1 runtime and no installed pair.
/// A lost or broken pair must not turn C1 activation into ordinary execution.
fn rule_proposal_activation(
    has_c1_runtime: bool, clock: Option<&C1Clock>, sensor_status: Result<bool, C1SensorFault>,
) -> Result<(), C1EnvironmentFault> {
    let installed = paired_clock(clock, sensor_status)?.is_some();
    if has_c1_runtime || installed {
        return Err(C1EnvironmentFault::RuleProposalForbidden);
    }
    Ok(())
}

impl Organism {
    /// Check actual presence; fresh-constructor defaults are not a C93 witness.
    pub(super) fn c1_validate_rule_proposer_absent(&self) -> Result<(), C1EnvironmentFault> {
        require_absent_rule_proposer(&self.rule_proposer)
    }

    /// At the native block, before any lazy task/proposer construction or draw.
    /// Panic invalidates the attempt; no successful skip, repair or reseeding.
    pub(super) fn c1_reject_rule_proposer_activation(&self, has_c1_runtime: bool) {
        rule_proposal_activation(has_c1_runtime, self.c1_clock.as_ref(), self.substrate_sensor.c1_guard_status())
            .unwrap_or_else(|error| std::panic::panic_any(error));
    }

    fn c1_validate_attractor_memory(&self) -> Result<(), C1EnvironmentFault> {
        let memory = self.attractor_memory.as_ref().ok_or(C1EnvironmentFault::MissingAttractorMemory)?;
        C1AttractorJournal::validate_manager(memory).map_err(C1EnvironmentFault::Attractor)
    }

    fn c1_validate_deep_thinking(&self) -> Result<(), C1EnvironmentFault> {
        let manager = self.deep_thinking.as_ref().ok_or(C1EnvironmentFault::MissingDeepThinking)?;
        C1DeepThinkingJournal::validate_manager(manager).map_err(C1EnvironmentFault::DeepThinking)
    }

    /// The future runner calls this once, before R0, on the original organism.
    /// Capture/validate first; sensor allocation is the last fallible operation.
    /// A returned error aborts the attempt: it is not permission to retry a budget.
    pub(crate) fn c1_freeze_environment(
        &mut self,
        budget: C1SensorBudget,
    ) -> Result<(), C1EnvironmentFault> {
        self.continuity.c1_require_no_io().map_err(C1EnvironmentFault::Continuity)?;
        c1_config::check_current(C1ConfigPhase::Boundary).map_err(C1EnvironmentFault::Config)?;
        self.c1_validate_rule_proposer_absent()?;
        #[cfg(feature = "c1-side-input-gate-v1")]
        self.c1_validate_side_inputs().map_err(C1EnvironmentFault::SideInput)?;
        let sensor_frozen = self
            .substrate_sensor
            .c1_guard_status()
            .map_err(C1EnvironmentFault::Sensor)?;
        if self.c1_clock.is_some() || sensor_frozen {
            return Err(C1EnvironmentFault::AlreadyInstalled);
        }
        if self.field_heart.is_none() {
            return Err(C1EnvironmentFault::MissingPrimaryField);
        }
        self.c1_validate_deep_thinking()?;
        self.c1_validate_attractor_memory()?;
        let clock = C1Clock::capture(self.cycle, self.continuity.c1_last_frame_stamp())
            .map_err(C1EnvironmentFault::Clock)?;
        self.substrate_sensor
            .c1_freeze(budget)
            .map_err(C1EnvironmentFault::Sensor)?;
        self.c1_clock = Some(clock);
        Ok(())
    }

    /// Called at run_cycle_impl entry, before counters, timing or substantive work.
    /// Native prefix has no clock/sensor/token. C1 requires paired primary and journal tokens.
    pub(super) fn c1_preflight_cycle(&self, runtime: Option<&mut C1CycleRuntime<'_>>) {
        self.continuity.c1_require_no_io()
            .unwrap_or_else(|fault| std::panic::panic_any(C1EnvironmentFault::Continuity(fault)));
        let clock = paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )
        .unwrap_or_else(|error| std::panic::panic_any(error));
        match (clock, runtime) {
            (None, None) => {}
            (None, Some(_)) => std::panic::panic_any(C1EnvironmentFault::UnexpectedPrimaryRng),
            (Some(_), None) => std::panic::panic_any(C1EnvironmentFault::MissingPrimaryRng),
            (Some(clock), Some(runtime)) => {
                c1_config::check_current(C1ConfigPhase::Task)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Config(error)));
                self.c1_validate_rule_proposer_absent()
                    .unwrap_or_else(|error| std::panic::panic_any(error));
                #[cfg(feature = "c1-side-input-gate-v1")]
                self.c1_validate_side_inputs()
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::SideInput(error)));
                if cfg!(any(feature = "gpu", feature = "cuda-kernels", feature = "postagi_cpu_full")) {
                    std::panic::panic_any(C1EnvironmentFault::UnsupportedPrimaryProfile);
                }
                let field = self.field_heart.as_ref().unwrap_or_else(|| {
                    std::panic::panic_any(C1EnvironmentFault::MissingPrimaryField)
                });
                clock
                    .check_cycle_start(self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Clock(error)));
                self.c1_validate_deep_thinking()
                    .unwrap_or_else(|error| std::panic::panic_any(error));
                self.c1_validate_attractor_memory()
                    .unwrap_or_else(|error| std::panic::panic_any(error));
                // check_cycle_start established that next is exactly 94 or 95.
                let seconds = clock.unix_seconds(self.cycle + 1)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Clock(error)));
                let manager = self.deep_thinking.as_ref().unwrap_or_else(|| {
                    std::panic::panic_any(C1EnvironmentFault::MissingDeepThinking)
                });
                #[cfg(not(feature = "c1-cell-transaction-v1"))]
                runtime.accuracy.begin_cycle(&self.cell, self.cycle + 1)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Accuracy(error)));
                #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
                runtime.astro.begin_cycle(&self.astrocyte, &self.last_awake_h, self.cycle + 1)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Astro(error)));
                #[cfg(feature = "c1-cell-transaction-v1")]
                runtime.cell.begin_cycle(&self.cell, self.cycle + 1)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Cell(error)));
                runtime.history.begin_cycle(manager, self.cycle + 1)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::History(error)));
                runtime.journal.admit_cycle(self.cycle + 1, seconds)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::DeepThinking(error)));
                runtime.attractor.admit_cycle(self.cycle + 1, seconds)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Attractor(error)));
                runtime.primary
                    .admit_registered_cycle(
                        (self.cycle + 1) as u64,
                        FieldPerceptShape {
                            height: field.nca.height,
                            width: field.nca.width,
                            state_channels: field.nca.n_state_channels,
                        },
                    )
                    .unwrap_or_else(|error| std::panic::panic_any(error));
            }
        }
    }

    /// Both real lifecycle returns must pass this check. Never repair or retry.
    pub(super) fn c1_postflight_cycle(&self, runtime: Option<&mut C1CycleRuntime<'_>>) {
        self.continuity.c1_require_no_io()
            .unwrap_or_else(|fault| std::panic::panic_any(C1EnvironmentFault::Continuity(fault)));
        let clock = paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )
        .unwrap_or_else(|error| std::panic::panic_any(error));
        match (clock, runtime) {
            (None, None) => {}
            (None, Some(_)) => std::panic::panic_any(C1EnvironmentFault::UnexpectedPrimaryRng),
            (Some(_), None) => std::panic::panic_any(C1EnvironmentFault::MissingPrimaryRng),
            (Some(clock), Some(runtime)) => {
                c1_config::check_current(C1ConfigPhase::Task)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Config(error)));
                self.c1_validate_rule_proposer_absent()
                    .unwrap_or_else(|error| std::panic::panic_any(error));
                #[cfg(feature = "c1-side-input-gate-v1")]
                self.c1_validate_side_inputs()
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::SideInput(error)));
                clock
                    .unix_seconds(self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Clock(error)));
                runtime.primary
                    .check_registered_cycle_finished(self.cycle as u64)
                    .unwrap_or_else(|error| std::panic::panic_any(error));
                runtime.journal.finish_cycle(self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::DeepThinking(error)));
                runtime.attractor.finish_cycle(self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Attractor(error)));
                let manager = self.deep_thinking.as_ref().unwrap_or_else(|| {
                    std::panic::panic_any(C1EnvironmentFault::MissingDeepThinking)
                });
                runtime.history.finish_cycle(manager, self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::History(error)));
                #[cfg(not(feature = "c1-cell-transaction-v1"))]
                runtime.accuracy.finish_cycle(&self.cell, self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Accuracy(error)));
                #[cfg(feature = "c1-cell-transaction-v1")]
                runtime.cell.finish_cycle(&self.cell, self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Cell(error)));
                #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
                runtime.astro.finish_cycle(&self.astrocyte, &self.last_awake_h, self.cycle)
                    .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Astro(error)));
            }
        }
    }

    /// Refuse a new random operator while the branch environment is installed.
    /// Called before field/provenance mutation, not after constructor entropy.
    pub(super) fn c1_reject_field_birth(&self) {
        let clock = paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )
        .unwrap_or_else(|error| std::panic::panic_any(error));
        if clock.is_some() {
            std::panic::panic_any(C1EnvironmentFault::FieldBirthForbidden);
        }
    }

    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(super) fn c1_reject_experience_resize(&self) {
        let clock = paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )
        .unwrap_or_else(|error| std::panic::panic_any(error));
        if clock.is_some() || self.astrocyte.as_ref().map_or(false, |g| g.c1_is_armed()) {
            std::panic::panic_any(C1EnvironmentFault::Astro(C1AstroFault::UnroutedWrite));
        }
    }

    /// Ordinary prefix keeps native Unix seconds/error-to-zero semantics.
    /// Installed C1 never falls back to wall time after a clock/pair error.
    pub(super) fn c1_unix_seconds(&self) -> u64 {
        match paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )
        .unwrap_or_else(|error| std::panic::panic_any(error))
        {
            Some(clock) => clock
                .unix_seconds(self.cycle)
                .unwrap_or_else(|error| std::panic::panic_any(C1EnvironmentFault::Clock(error))),
            None => std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_secs())
                .unwrap_or(0),
        }
    }

    pub(crate) fn c1_clock_image(&self) -> Result<[u8; IMAGE_BYTES], C1EnvironmentFault> {
        #[cfg(feature = "c1-side-input-gate-v1")]
        self.c1_validate_side_inputs().map_err(C1EnvironmentFault::SideInput)?;
        let clock = paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )?
        .ok_or(C1EnvironmentFault::MissingClock)?;
        Ok(clock.image())
    }

    /// A future full restore validates this section before committing any state.
    /// The clock itself is retained, not replaced or reset by replay.
    pub(crate) fn c1_validate_clock_image(&self, bytes: &[u8]) -> Result<(), C1EnvironmentFault> {
        let clock = paired_clock(
            self.c1_clock.as_ref(),
            self.substrate_sensor.c1_guard_status(),
        )?
        .ok_or(C1EnvironmentFault::MissingClock)?;
        clock
            .validate_image(bytes)
            .map_err(C1EnvironmentFault::Clock)
    }
}

#[cfg(test)]
mod tests;
