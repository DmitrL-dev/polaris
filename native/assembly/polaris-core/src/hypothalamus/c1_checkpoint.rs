//! Source proposal: retained original maps, restored values and owned histories.
//! No whole-organism admission; native/type qualification remains NOT_RUN.
use super::{Drive, DriveIntensity, Hypothalamus, Niche};
use std::collections::VecDeque;
use std::mem::size_of;

mod codec;
mod maps;
use codec::{Mode, State, View};
use maps::Structure;

const LIMIT: usize = 200_000_000;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1HypothalamusFault {
    Platform, Cycle, Owner, Seal, AlreadySealed, Writer, Domain, Structure,
    UnknownEmptyHead, Head, Overflow, Grant, Allocation, Capacity, Image, Values,
}
type Result<T> = std::result::Result<T, C1HypothalamusFault>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase { Unbound, Sealed, Violated }

/// Hidden admission state is neither serialized nor inherited by whole clone.
pub(super) struct C1HypothalamusControl {
    phase: Phase,
    owner: usize,
    structure: Option<Structure>,
    history_origin: Option<usize>,
}
impl Default for C1HypothalamusControl {
    fn default() -> Self {
        Self { phase: Phase::Unbound, owner: 0, structure: None, history_origin: None }
    }
}
impl Clone for C1HypothalamusControl {
    fn clone(&self) -> Self {
        // Pinned VecDeque clone constructs contiguous storage at head zero.
        // This is origin metadata only: no old owner or admission survives.
        Self::native()
    }
}
impl C1HypothalamusControl {
    pub(super) fn native() -> Self {
        Self { phase: Phase::Unbound, owner: 0, structure: None, history_origin: Some(0) }
    }
    pub(super) fn track_last_pop(&mut self, queue: &VecDeque<(usize, String)>) {
        if queue.len() == 1 {
            self.history_origin = observed_head(queue).ok().map(|h| (h + 1) % queue.capacity());
        }
    }
}

impl Hypothalamus {
    /// Shared views do not permit changing retained map structure or history head.
    pub fn baseline_view(&self) -> &std::collections::HashMap<Drive, f32> { &self.baseline }
    pub fn dominance_counts_view(&self) -> &std::collections::HashMap<String, usize> { &self.dominance_counts }
    pub fn deficit_view(&self) -> &std::collections::HashMap<String, f32> { &self.deficit }
    pub fn history_view(&self) -> &VecDeque<(usize, String)> { &self.history }

    fn c1_writer_check(&self) -> Result<()> {
        match self.c1_control.phase {
            Phase::Unbound => {
                if self.c1_control.owner != 0 || self.c1_control.structure.is_some() {
                    return Err(C1HypothalamusFault::Seal);
                }
                Ok(())
            }
            Phase::Violated => Err(C1HypothalamusFault::Writer),
            Phase::Sealed => {
                if self.c1_control.owner != self as *const Self as usize {
                    return Err(C1HypothalamusFault::Owner);
                }
                if self.c1_control.structure != Some(maps::structure(self)?) {
                    return Err(C1HypothalamusFault::Structure);
                }
                head(&self.history, self.c1_control.history_origin)?;
                Ok(())
            }
        }
    }
    pub(super) fn c1_before_write(&mut self) {
        if let Err(fault) = self.c1_writer_check() {
            self.c1_control.phase = Phase::Violated;
            panic!("C1 Hypothalamus writer refused before biological mutation: {:?}", fault);
        }
    }
    pub(super) fn c1_count_slot(&mut self, key: String) -> &mut usize {
        if self.c1_control.phase == Phase::Sealed {
            self.dominance_counts.get_mut(key.as_str()).expect("C1 admitted count key")
        } else {
            self.dominance_counts.entry(key).or_insert(0)
        }
    }
    pub(super) fn c1_deficit_slot(&mut self, key: String) -> &mut f32 {
        if self.c1_control.phase == Phase::Sealed {
            self.deficit.get_mut(key.as_str()).expect("C1 admitted deficit key")
        } else {
            self.deficit.entry(key).or_insert(0.0)
        }
    }
    pub(crate) fn c1_bump_drive(&mut self, drive: Drive, amount: f32) {
        self.c1_before_write();
        let key = drive.name().to_string();
        let entry = self.c1_deficit_slot(key);
        *entry = (*entry + amount).clamp(0.0, 1_000_000.0);
    }
}

fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1HypothalamusFault::Platform);
    }
    Ok(())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|n| *n <= LIMIT).ok_or(C1HypothalamusFault::Overflow)
}
fn allocation<T>(count: usize) -> Result<usize> {
    count.checked_mul(size_of::<T>()).filter(|n| *n <= LIMIT).ok_or(C1HypothalamusFault::Overflow)
}
fn observed_head<T>(queue: &VecDeque<T>) -> Result<usize> {
    platform()?;
    if queue.is_empty() { return Err(C1HypothalamusFault::Head); }
    let (first, second) = queue.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1HypothalamusFault::Head)?;
    let width = size_of::<T>();
    if width == 0 || offset % width != 0 || offset / width >= queue.capacity() {
        return Err(C1HypothalamusFault::Head);
    }
    Ok(offset / width)
}
fn head<T>(queue: &VecDeque<T>, origin: Option<usize>) -> Result<usize> {
    if let Some(h) = origin {
        if (queue.capacity() == 0 && h != 0) || (queue.capacity() != 0 && h >= queue.capacity()) {
            return Err(C1HypothalamusFault::Head);
        }
    }
    if !queue.is_empty() { return observed_head(queue); }
    if queue.capacity() == 0 { return Ok(0); }
    origin.ok_or(C1HypothalamusFault::UnknownEmptyHead)
}
fn exact_vec<T>(capacity: usize) -> Result<Vec<T>> {
    allocation::<T>(capacity)?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity).map_err(|_| C1HypothalamusFault::Allocation)?;
    if out.capacity() != capacity { return Err(C1HypothalamusFault::Capacity); }
    Ok(out)
}

pub(crate) struct C1HypothalamusNeeds { pub(crate) heap_request: usize, pub(crate) image_bytes: usize }
pub(crate) struct C1HypothalamusCheckpoint {
    owner: usize,
    structure: Structure,
    saved: State,
    heap_request: usize,
}
pub(crate) struct C1StagedHypothalamus<'a> {
    baseline: &'a C1HypothalamusCheckpoint,
    values: State,
    heap_request: usize,
}
pub(crate) struct C1BoundHypothalamusRestore<'a> {
    baseline: &'a C1HypothalamusCheckpoint,
    target: &'a mut Hypothalamus,
    values: State,
}

fn require_unbound(live: &Hypothalamus) -> Result<()> {
    platform()?;
    if live.c1_control.phase != Phase::Unbound { return Err(C1HypothalamusFault::AlreadySealed); }
    if live.c1_control.owner != 0 || live.c1_control.structure.is_some() { return Err(C1HypothalamusFault::Seal); }
    Ok(())
}
pub(crate) fn checkpoint_needs(live: &Hypothalamus) -> Result<C1HypothalamusNeeds> {
    require_unbound(live)?;
    let structure = maps::structure(live)?;
    let view = codec::view(live)?;
    Ok(C1HypothalamusNeeds { heap_request: codec::heap(&view)?,
        image_bytes: codec::encode(&view, &structure, Mode::Count)? })
}
/// Named conservative local scratch reservation, not native stack/RSS evidence.
pub(crate) fn scratch_inline_bytes() -> Result<usize> {
    let views = allocation::<View<'static>>(4)?;
    let structures = allocation::<Structure>(4)?;
    let states = allocation::<State>(2)?;
    let targets = size_of::<maps::Targets<'static>>();
    add(add(views, structures)?, add(states, targets)?)
}

impl C1HypothalamusCheckpoint {
    pub(crate) fn capture_at_c93(live: &mut Hypothalamus, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1HypothalamusFault::Cycle); }
        let needs = checkpoint_needs(live)?;
        if grant > LIMIT || needs.heap_request > grant { return Err(C1HypothalamusFault::Grant); }
        let owner = live as *const Hypothalamus as usize;
        let structure = maps::structure(live)?;
        let saved = codec::copy_state(codec::view(live)?, grant)?;
        codec::same(&saved.view(), &codec::view(live)?)?;
        if maps::structure(live)? != structure { return Err(C1HypothalamusFault::Structure); }
        let result = Self { owner, structure, saved, heap_request: needs.heap_request };
        // Last writes: all fallible preparation precedes arming. Outer failure
        // is terminal and does not undo this seal or grant a retry.
        live.c1_control.owner = owner;
        live.c1_control.structure = Some(structure);
        live.c1_control.phase = Phase::Sealed;
        Ok(result)
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    fn check_retained(&self, live: &Hypothalamus) -> Result<()> {
        platform()?;
        if self.owner != live as *const Hypothalamus as usize || self.owner != live.c1_control.owner {
            return Err(C1HypothalamusFault::Owner);
        }
        if live.c1_control.phase != Phase::Sealed { return Err(C1HypothalamusFault::Seal); }
        if live.c1_control.structure != Some(self.structure) || maps::structure(live)? != self.structure {
            return Err(C1HypothalamusFault::Structure);
        }
        Ok(())
    }
    pub(crate) fn image_bytes(&self) -> Result<usize> { codec::encode(&self.saved.view(), &self.structure, Mode::Count) }
    pub(crate) fn canonical_bytes<'o>(&self, out: &'o mut [u8]) -> Result<&'o [u8]> {
        codec::encode(&self.saved.view(), &self.structure, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, live: &Hypothalamus) -> Result<usize> {
        self.check_retained(live)?;
        codec::encode(&codec::view(live)?, &maps::structure(live)?, Mode::Count)
    }
    pub(crate) fn current_image<'o>(&self, live: &Hypothalamus, out: &'o mut [u8]) -> Result<&'o [u8]> {
        self.check_retained(live)?;
        codec::encode(&codec::view(live)?, &maps::structure(live)?, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &Hypothalamus) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame_identity_words(&self, live: &Hypothalamus) -> Result<usize> {
        self.check_retained(live)?; Ok(71)
    }
    pub(crate) fn current_frame<'o>(&self, live: &Hypothalamus, out: &'o mut [u8],
        identities: &'o mut [usize]) -> Result<(&'o [u8], &'o [usize])>
    {
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != self.current_frame_identity_words(live)? {
            return Err(C1HypothalamusFault::Image);
        }
        let (header, images) = out.split_at_mut(32);
        let mut wire = codec::Wire { mode: Mode::Write(header), position: 0 };
        wire.put(b"C1HYFR01")?; wire.word(self.heap_request)?;
        wire.word(current)?; wire.word(saved)?; wire.finish()?;
        let (now, before) = images.split_at_mut(current);
        self.current_image(live, now)?; self.canonical_bytes(before)?;
        maps::identities(self.owner, &maps::structure(live)?, identities)?;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &Hypothalamus, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1HypothalamusFault::Cycle); }
        self.matches(live)
    }
    fn matches(&self, live: &Hypothalamus) -> Result<()> {
        self.check_retained(live)?;
        codec::same(&self.saved.view(), &codec::view(live)?)
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedHypothalamus<'_>> {
        codec::encode(&self.saved.view(), &self.structure, Mode::Compare(section))?;
        let values = codec::copy_state(self.saved.view(), grant)?;
        let heap_request = codec::heap(&values.view())?;
        Ok(C1StagedHypothalamus { baseline: self, values, heap_request })
    }
}
impl<'a> C1StagedHypothalamus<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut Hypothalamus, cycle: usize) -> Result<C1BoundHypothalamusRestore<'a>> {
        if cycle != 95 { return Err(C1HypothalamusFault::Cycle); }
        self.baseline.check_retained(target)?;
        self.baseline.current_image_bytes(target)?;
        codec::heap(&codec::view(target)?)?;
        Ok(C1BoundHypothalamusRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundHypothalamusRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_retained(self.target)?;
        self.baseline.current_image_bytes(self.target)?;
        codec::same(&self.baseline.saved.view(), &self.values.view())?;
        let State { niche, baseline, last_intensities, dominant, history, total_cycles,
            dominance_counts, hormone_gain, max_history, deficit, history_origin } = self.values;
        let niche = codec::niche(niche)?;
        let dominant = codec::drive(dominant)?;
        // Resolve all 24 disjoint value references before the first write. This
        // block has no lookup, allocation or fallible operation after binding.
        {
            let targets = maps::bind_values(&mut self.target.baseline,
                &mut self.target.dominance_counts, &mut self.target.deficit)?;
            targets.write(baseline, dominance_counts, deficit);
            self.target.niche = niche;
            self.target.last_intensities = last_intensities;
            self.target.dominant = dominant;
            self.target.history = history;
            self.target.total_cycles = total_cycles;
            self.target.hormone_gain = f32::from_bits(hormone_gain);
            self.target.max_history = max_history;
            self.target.c1_control.history_origin = history_origin;
        }
        // Any failure is terminal; the outer route must never run a suffix on
        // a partly committed organism. This is independent fresh state reading.
        self.baseline.matches(self.target)
    }
}

#[cfg(test)]
mod tests;
