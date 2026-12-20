//! Addressed active-window baseline. Not a whole-checkpoint or C1 admission API.
//! Table cloning is conditional on the pinned std/hashbrown/Global source path.
//! No serialization, new hash seed, reinsertion, sorting, or original-owner clone.

use super::{DeepThinkingManager, ThinkingWindow};
use std::collections::HashMap;
use std::mem::{align_of, size_of};

mod control_frame;

const MAX_LOCAL_GRANT: usize = 500_000_000;
type Map = HashMap<String, ThinkingWindow>;
type Result<T> = std::result::Result<T, C1ActiveFault>;

/// Private, in-process provenance for the conditional <=32-bucket proof.
/// A deserialized manager starts Unproven, regardless of serialized map shape.
/// NativeBounded does not certify the binary, the prefix, or the whole C1 state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum C1ActiveOrigin {
    #[default]
    Unproven,
    NativeBounded,
}

impl C1ActiveOrigin {
    pub(super) fn image_code(self) -> u64 {
        match self { Self::Unproven => 0, Self::NativeBounded => 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ActiveFault {
    Cycle, Origin, Owner, Configuration, Platform, Shape, KeyCapacity,
    Overflow, Grant, Allocation, Capacity, LogicalMismatch,
}

/// Immutable typed baseline, bound to the original manager's address.
/// The exclusive outer owner must prevent moving/replacing that manager.
/// Raw identity pointers are never dereferenced; they are not ownership proofs.
pub(crate) struct C1ActiveCheckpoint {
    owner: *const DeepThinkingManager,
    map: Map,
    max_history: usize,
    opened: u64,
    resolved: u64,
    retained_heap_bound: usize,
}

/// A fresh clone of the immutable baseline, not of the previous branch.
/// No Clone, serde, Default, mutation accessor, or constructor from bytes.
pub(crate) struct C1StagedActive {
    owner: *const DeepThinkingManager,
    map: Map,
    max_history: usize,
    opened: u64,
    resolved: u64,
    retained_heap_bound: usize,
}

fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(C1ActiveFault::Overflow)
}

fn times(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(C1ActiveFault::Overflow)
}

fn window_heap(window: &ThinkingWindow) -> Result<usize> {
    let ThinkingWindow { topic, opened_cycle: _, planned_cycles: _,
        accumulated_signals, current_cycle: _, minimum_signals: _, trigger: _ } = window;
    let mut n = plus(topic.capacity(), times(accumulated_signals.capacity(), size_of::<String>())?)?;
    for signal in accumulated_signals { n = plus(n, signal.capacity())?; }
    Ok(n)
}

/// Request bounds, not allocator overhead or RSS. The origin proof, not public
/// capacity(), gives B<=32. Native key Clone cannot preserve spare capacity, so
/// such a source is rejected before table cloning; keys are never normalized.
fn bounds(map: &Map) -> Result<(usize, usize)> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1ActiveFault::Platform);
    }
    if map.len() > 10 || map.capacity() > 28 { return Err(C1ActiveFault::Shape); }
    let element_bytes = size_of::<(String, ThinkingWindow)>();
    let alignment = align_of::<(String, ThinkingWindow)>().max(8);
    let raw = times(32, element_bytes)?;
    let aligned = plus(raw, alignment - 1)? & !(alignment - 1);
    let table = plus(aligned, 40)?;
    let mut keys = 0;
    let mut values = 0;
    for (key, value) in map {
        if key.capacity() != key.len() { return Err(C1ActiveFault::KeyCapacity); }
        keys = plus(keys, key.capacity())?;
        values = plus(values, window_heap(value)?)?;
    }
    let retained = plus(plus(table, keys)?, values)?;
    // Initial derived value clones use at most V under the pinned allocator.
    // While replacing one value, its exact-capacity replacement also lives.
    // T+K+2V conservatively covers all such temporaries before old values drop.
    let peak = plus(retained, values)?;
    Ok((retained, peak))
}

fn exact_string(source: &String) -> Result<String> {
    let mut result = String::new();
    result.try_reserve_exact(source.capacity()).map_err(|_| C1ActiveFault::Allocation)?;
    if result.capacity() != source.capacity() { return Err(C1ActiveFault::Capacity); }
    result.push_str(source);
    Ok(result)
}

fn exact_window(source: &ThinkingWindow) -> Result<ThinkingWindow> {
    let ThinkingWindow { topic, opened_cycle, planned_cycles, accumulated_signals,
        current_cycle, minimum_signals, trigger } = source;
    let mut signals = Vec::new();
    signals.try_reserve_exact(accumulated_signals.capacity()).map_err(|_| C1ActiveFault::Allocation)?;
    if signals.capacity() != accumulated_signals.capacity() { return Err(C1ActiveFault::Capacity); }
    for signal in accumulated_signals { signals.push(exact_string(signal)?); }
    Ok(ThinkingWindow { topic: exact_string(topic)?, opened_cycle: *opened_cycle,
        planned_cycles: *planned_cycles, accumulated_signals: signals,
        current_cycle: *current_cycle, minimum_signals: *minimum_signals, trigger: *trigger })
}

fn same_string(a: &String, b: &String) -> bool {
    a.as_bytes() == b.as_bytes() && a.capacity() == b.capacity()
}

fn same_window(a: &ThinkingWindow, b: &ThinkingWindow) -> bool {
    let ThinkingWindow { topic, opened_cycle, planned_cycles, accumulated_signals,
        current_cycle, minimum_signals, trigger } = a;
    same_string(topic, &b.topic) && *opened_cycle == b.opened_cycle
        && *planned_cycles == b.planned_cycles && *current_cycle == b.current_cycle
        && *minimum_signals == b.minimum_signals && *trigger == b.trigger
        && accumulated_signals.len() == b.accumulated_signals.len()
        && accumulated_signals.capacity() == b.accumulated_signals.capacity()
        && accumulated_signals.iter().zip(&b.accumulated_signals).all(|(x, y)| same_string(x, y))
}

fn same_map(a: &Map, b: &Map) -> bool {
    a.len() == b.len() && a.capacity() == b.capacity()
        && a.iter().zip(b).all(|((ka, va), (kb, vb))| same_string(ka, kb) && same_window(va, vb))
}

/// Only called for a NativeBounded manager or this module's private baseline.
/// HashMap::clone is infallible allocation: abort/OOM is terminal, not a Result
/// promising recovery. Postchecks do not replace the hidden-layout source proof.
fn copy_map(source: &Map, grant: usize) -> Result<(Map, usize)> {
    let (retained, peak) = bounds(source)?;
    if grant > MAX_LOCAL_GRANT || peak > grant { return Err(C1ActiveFault::Grant); }
    let mut result = source.clone();
    for (key, value) in source {
        let target = result.get_mut(key).ok_or(C1ActiveFault::LogicalMismatch)?;
        *target = exact_window(value)?;
    }
    if !same_map(source, &result) { return Err(C1ActiveFault::LogicalMismatch); }
    Ok((result, retained))
}

impl C1ActiveCheckpoint {
    pub(crate) fn capture_at_c93(manager: &DeepThinkingManager, actual_cycle: usize, grant: usize) -> Result<Self> {
        if actual_cycle != 93 { return Err(C1ActiveFault::Cycle); }
        let DeepThinkingManager { active_windows, history: _, max_history,
            total_windows_opened, total_windows_resolved, c1_active_origin } = manager;
        if *c1_active_origin != C1ActiveOrigin::NativeBounded { return Err(C1ActiveFault::Origin); }
        let (map, retained_heap_bound) = copy_map(active_windows, grant)?;
        Ok(Self { owner: manager, map, max_history: *max_history,
            opened: *total_windows_opened, resolved: *total_windows_resolved, retained_heap_bound })
    }

    pub(crate) fn retained_heap_bound(&self) -> usize { self.retained_heap_bound }

    pub(crate) fn prepare_restore(&self, grant: usize) -> Result<C1StagedActive> {
        let (map, retained_heap_bound) = copy_map(&self.map, grant)?;
        if retained_heap_bound != self.retained_heap_bound { return Err(C1ActiveFault::LogicalMismatch); }
        Ok(C1StagedActive { owner: self.owner, map, max_history: self.max_history,
            opened: self.opened, resolved: self.resolved, retained_heap_bound })
    }
}

impl C1StagedActive {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.retained_heap_bound }

    pub(super) fn check_target(&self, manager: &DeepThinkingManager) -> Result<()> {
        if !std::ptr::eq(self.owner, manager) { return Err(C1ActiveFault::Owner); }
        if manager.c1_active_origin != C1ActiveOrigin::NativeBounded { return Err(C1ActiveFault::Origin); }
        if manager.max_history != self.max_history { return Err(C1ActiveFault::Configuration); }
        Ok(())
    }

    /// Used only by the combined history/active binding, which holds the same
    /// manager exclusively after check_target and all history preflight checks.
    pub(super) fn commit_prechecked(self, manager: &mut DeepThinkingManager) {
        manager.active_windows = self.map;
        manager.total_windows_opened = self.opened;
        manager.total_windows_resolved = self.resolved;
    }
}

#[cfg(test)]
mod tests;
