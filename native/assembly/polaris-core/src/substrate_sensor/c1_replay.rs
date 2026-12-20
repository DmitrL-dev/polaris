//! C1 source candidate: retain the original functional sensor, divert timing writes.
//! This is neither a checkpoint codec nor a global clock/RNG closure mechanism.
use super::{CostContext, CyclePhase, SubstrateSensor, MAX_KERNEL_NAME_BYTES};
use std::sync::atomic::{AtomicU8, Ordering};

mod witness;
mod suffix_boundary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SensorBranch {
    R0,
    S0Pre,
    C1,
    C2,
    C3,
    C4,
    C5,
    S0Post,
}
impl C1SensorBranch {
    fn ordinal(self) -> u8 {
        match self {
            Self::R0 => 0,
            Self::S0Pre => 1,
            Self::C1 => 2,
            Self::C2 => 3,
            Self::C3 => 4,
            Self::C4 => 5,
            Self::C5 => 6,
            Self::S0Post => 7,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum C1SensorFault {
    AlreadyFrozen = 1,
    NotFrozen,
    WrongBoundary,
    Budget,
    Allocation,
    TraceFull,
    KernelNameTooLong,
    BranchOrder,
    CycleOrder,
    IncompleteBranch,
    FunctionalValueChanged,
    ObserverReadDuringBranch,
    CloneWhileFrozen,
}

/// The allowance is reserved from the existing process budget, never added to it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C1SensorBudget {
    pub events: usize,
    pub bytes: usize,
}

/// Fixed storage: recording a name never creates a HashMap, hasher, or String.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct C1KernelName {
    bytes: [u8; MAX_KERNEL_NAME_BYTES],
    len: usize,
}
impl C1KernelName {
    fn new(name: &str) -> Result<Self, C1SensorFault> {
        if name.len() > MAX_KERNEL_NAME_BYTES {
            return Err(C1SensorFault::KernelNameTooLong);
        }
        let mut result = Self {
            bytes: [0; MAX_KERNEL_NAME_BYTES],
            len: name.len(),
        };
        result.bytes[..name.len()].copy_from_slice(name.as_bytes());
        Ok(result)
    }
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

/// Actual observer order, including whole-cycle wall values. Not functional state.
#[derive(Clone, Debug)]
pub(crate) enum C1SensorEvent {
    BranchBegin(C1SensorBranch),
    BeginCycle(CostContext),
    ObserveContext(CostContext),
    ObserveFieldForward(CostContext),
    Phase {
        phase: CyclePhase,
        ns: u64,
    },
    Kernel {
        name: C1KernelName,
        ns: u64,
    },
    EndCycle,
    EndCycleWithWall {
        wall_ns: u64,
        exit_context: CostContext,
    },
    BranchEnd(C1SensorBranch),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Between(u8),
    Active {
        branch: C1SensorBranch,
        completed: u8,
        open: bool,
    },
    Complete,
}

pub(super) struct C1FrozenSensor {
    witness: [u8; 32],
    events: Vec<C1SensorEvent>,
    event_limit: usize,
    allocated_bytes: usize,
    phase: Phase,
    fault: AtomicU8,
}

/// The derived parent Clone must not make a second active frozen sensor.
/// A panic is terminal for the attempt; the future runner must not catch-and-resume.
impl Clone for C1FrozenSensor {
    fn clone(&self) -> Self {
        self.fail(C1SensorFault::CloneWhileFrozen);
        std::panic::panic_any(C1SensorFault::CloneWhileFrozen)
    }
}

impl C1FrozenSensor {
    fn fault(&self) -> Option<C1SensorFault> {
        use C1SensorFault::*;
        match self.fault.load(Ordering::Relaxed) {
            0 => None,
            1 => Some(AlreadyFrozen),
            2 => Some(NotFrozen),
            3 => Some(WrongBoundary),
            4 => Some(Budget),
            5 => Some(Allocation),
            6 => Some(TraceFull),
            7 => Some(KernelNameTooLong),
            8 => Some(BranchOrder),
            9 => Some(CycleOrder),
            10 => Some(IncompleteBranch),
            11 => Some(FunctionalValueChanged),
            12 => Some(ObserverReadDuringBranch),
            13 => Some(CloneWhileFrozen),
            _ => panic!("invalid C1 sensor fault representation"),
        }
    }
    fn fail(&self, fault: C1SensorFault) -> C1SensorFault {
        let _ = self
            .fault
            .compare_exchange(0, fault as u8, Ordering::Relaxed, Ordering::Relaxed);
        self.fault().expect("a sticky C1 fault was just recorded")
    }
    fn healthy(&self) -> Result<(), C1SensorFault> {
        match self.fault() {
            Some(fault) => Err(fault),
            None => Ok(()),
        }
    }
    fn push(&mut self, event: C1SensorEvent) -> Result<(), C1SensorFault> {
        self.healthy()?;
        if self.events.len() >= self.event_limit {
            return Err(self.fail(C1SensorFault::TraceFull));
        }
        // capacity >= event_limit was checked once; this push cannot grow the Vec.
        self.events.push(event);
        Ok(())
    }
    fn accept(&mut self, event: C1SensorEvent) -> Result<(), C1SensorFault> {
        self.healthy()?;
        let (branch, completed, open) = match self.phase {
            Phase::Active {
                branch,
                completed,
                open,
            } => (branch, completed, open),
            _ => return Err(self.fail(C1SensorFault::CycleOrder)),
        };
        let next = match &event {
            C1SensorEvent::BeginCycle(_) if !open && completed < 2 => Phase::Active {
                branch,
                completed,
                open: true,
            },
            C1SensorEvent::EndCycle | C1SensorEvent::EndCycleWithWall { .. } if open => {
                Phase::Active {
                    branch,
                    completed: completed + 1,
                    open: false,
                }
            }
            C1SensorEvent::ObserveContext(_)
            | C1SensorEvent::ObserveFieldForward(_)
            | C1SensorEvent::Phase { .. }
            | C1SensorEvent::Kernel { .. }
                if open =>
            {
                self.phase
            }
            _ => return Err(self.fail(C1SensorFault::CycleOrder)),
        };
        self.push(event)?;
        self.phase = next;
        Ok(())
    }
}

pub(crate) struct C1SensorReport<'a> {
    pub events: &'a [C1SensorEvent],
    pub fault: Option<C1SensorFault>,
    pub branches_completed: u8,
    pub allocated_event_bytes: usize,
    pub functional_value_witness: [u8; 32],
}

impl SubstrateSensor {
    /// Pairing/control status only; no observer payload is exposed.
    pub(crate) fn c1_guard_status(&self) -> Result<bool, C1SensorFault> {
        match self.c1_observer.as_ref() {
            None => Ok(false),
            Some(observer) => { observer.healthy()?; Ok(true) }
        }
    }

    /// Arm once on the original sensor at the completed C93 boundary.
    /// The runner must separately bind the organism, owner, cycle and checkpoint.
    pub(crate) fn c1_freeze(&mut self, budget: C1SensorBudget) -> Result<(), C1SensorFault> {
        if let Some(observer) = &self.c1_observer {
            return Err(observer.fail(C1SensorFault::AlreadyFrozen));
        }
        let r = &self.runtime;
        if self.total_cycles != 93
            || r.raw.back().map(|x| x.cycle) != Some(93)
            || r.active.is_some()
            || r.last_observed.is_some()
            || r.field_forward_context.is_some()
            || r.pending_ns.iter().any(|&x| x != 0)
            || r.pending_calls.iter().any(|&x| x != 0)
            || !r.pending_kernels.is_empty()
            || r.pending_saturated
            || r.mixed
        {
            return Err(C1SensorFault::WrongBoundary);
        }
        let item = std::mem::size_of::<C1SensorEvent>();
        let required = budget
            .events
            .checked_mul(item)
            .ok_or(C1SensorFault::Budget)?;
        if budget.events == 0
            || budget.bytes == 0
            || budget.bytes > 500_000_000
            || required > budget.bytes
        {
            return Err(C1SensorFault::Budget);
        }
        let mut events = Vec::new();
        events
            .try_reserve_exact(budget.events)
            .map_err(|_| C1SensorFault::Allocation)?;
        let allocated = events
            .capacity()
            .checked_mul(item)
            .ok_or(C1SensorFault::Budget)?;
        if allocated > budget.bytes {
            return Err(C1SensorFault::Budget);
        }
        let state = C1FrozenSensor {
            witness: witness::functional_values(self),
            events,
            event_limit: budget.events,
            allocated_bytes: allocated,
            phase: Phase::Between(0),
            fault: AtomicU8::new(0),
        };
        self.c1_observer = Some(state);
        Ok(())
    }

    pub(crate) fn c1_begin_branch(&mut self, branch: C1SensorBranch) -> Result<(), C1SensorFault> {
        let current = witness::functional_values(self);
        let o = self.c1_observer.as_mut().ok_or(C1SensorFault::NotFrozen)?;
        o.healthy()?;
        if current != o.witness {
            return Err(o.fail(C1SensorFault::FunctionalValueChanged));
        }
        if o.phase != Phase::Between(branch.ordinal()) {
            return Err(o.fail(C1SensorFault::BranchOrder));
        }
        o.push(C1SensorEvent::BranchBegin(branch))?;
        o.phase = Phase::Active {
            branch,
            completed: 0,
            open: false,
        };
        Ok(())
    }

    pub(crate) fn c1_end_branch(&mut self) -> Result<(), C1SensorFault> {
        let current = witness::functional_values(self);
        let o = self.c1_observer.as_mut().ok_or(C1SensorFault::NotFrozen)?;
        o.healthy()?;
        if current != o.witness {
            return Err(o.fail(C1SensorFault::FunctionalValueChanged));
        }
        let branch = match o.phase {
            Phase::Active {
                branch,
                completed: 2,
                open: false,
            } => branch,
            _ => return Err(o.fail(C1SensorFault::IncompleteBranch)),
        };
        o.push(C1SensorEvent::BranchEnd(branch))?;
        o.phase = if branch == C1SensorBranch::S0Post {
            Phase::Complete
        } else {
            Phase::Between(branch.ordinal() + 1)
        };
        Ok(())
    }

    /// No observer payload is available to a running branch. After a terminal
    /// fault, partial evidence remains available without resetting cost or state.
    pub(crate) fn c1_observer_report(&self) -> Result<C1SensorReport<'_>, C1SensorFault> {
        let o = self.c1_observer.as_ref().ok_or(C1SensorFault::NotFrozen)?;
        if matches!(o.phase, Phase::Active { .. }) && o.fault().is_none() {
            return Err(o.fail(C1SensorFault::ObserverReadDuringBranch));
        }
        let branches_completed = match o.phase {
            Phase::Between(next) => next,
            Phase::Active { branch, .. } => branch.ordinal(),
            Phase::Complete => 8,
        };
        Ok(C1SensorReport {
            events: &o.events,
            fault: o.fault(),
            branches_completed,
            allocated_event_bytes: o.allocated_bytes,
            functional_value_witness: o.witness,
        })
    }

    pub(super) fn c1_record(&mut self, event: C1SensorEvent) -> bool {
        match self.c1_observer.as_mut() {
            None => false,
            Some(observer) => {
                if let Err(fault) = observer.accept(event) {
                    std::panic::panic_any(fault);
                }
                true
            }
        }
    }

    pub(super) fn c1_record_kernel(&mut self, name: &str, ns: u64) -> bool {
        if self.c1_observer.is_none() {
            return false;
        }
        let name = C1KernelName::new(name).unwrap_or_else(|fault| {
            let observer = self.c1_observer.as_ref().unwrap();
            std::panic::panic_any(observer.fail(fault))
        });
        self.c1_record(C1SensorEvent::Kernel { name, ns })
    }
}

#[cfg(test)]
mod tests;
