//! Complete declared Continuity values, bound to the retained original slot.
//! No Organism construction, file resume, RNG draw or continuation authority.
//! Deque head observation is conditional on the pinned std slice_ranges layout;
//! it must be qualified with the actual build. Raw pointers are never dereferenced.
use super::{ArchitecturalScar, ContextFrame, ContinuityEngine, ScarSeverity, SemanticRule};
use std::collections::VecDeque;
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
const MAGIC: &[u8; 8] = b"C1CONT01";
type Result<T> = std::result::Result<T, C1ContinuityFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ContinuityFault {
    Platform, Cycle, Owner, JournalPresent, PersistenceForbidden, UnknownEmptyHead,
    Head, Overflow, Grant, Allocation, Capacity, Image, Values,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1ContinuityNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}

pub(crate) struct C1ContinuityCheckpoint {
    owner: *const ContinuityEngine,
    saved: ContinuityEngine,
    heap_request: usize,
}

pub(crate) struct C1StagedContinuity<'a> {
    baseline: &'a C1ContinuityCheckpoint,
    values: ContinuityEngine,
}

pub(crate) struct C1BoundContinuityRestore<'a> {
    baseline: &'a C1ContinuityCheckpoint,
    target: &'a mut ContinuityEngine,
    values: ContinuityEngine,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1ContinuityFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1ContinuityFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1ContinuityFault::Platform);
    }
    Ok(())
}

impl ContinuityEngine {
    pub(crate) fn c1_require_no_io(&self) -> Result<()> {
        if self.journal_path.is_some() { return Err(C1ContinuityFault::JournalPresent); }
        Ok(())
    }
}

// Same conditional source premise as the existing BPTT/Astro witnesses: the
// second slice begins at the buffer base even when empty. Not a portable ABI.
fn head(queue: &VecDeque<ContextFrame>) -> Result<usize> {
    if queue.is_empty() {
        return if queue.capacity() == 0 { Ok(0) } else { Err(C1ContinuityFault::UnknownEmptyHead) };
    }
    let (first, second) = queue.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1ContinuityFault::Head)?;
    let width = size_of::<ContextFrame>();
    if width == 0 || offset % width != 0 || offset / width >= queue.capacity() {
        return Err(C1ContinuityFault::Head);
    }
    Ok(offset / width)
}

enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1ContinuityFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) { return Err(C1ContinuityFault::Image); }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1ContinuityFault::Overflow)?.to_le_bytes())
    }
    fn number(&mut self, value: f32) -> Result<()> { self.put(&value.to_bits().to_le_bytes()) }
    fn shape(&mut self, length: usize, capacity: usize) -> Result<()> {
        self.word(length)?;
        self.word(capacity)
    }
    fn string(&mut self, value: &String) -> Result<()> {
        self.shape(value.len(), value.capacity())?;
        self.put(value.as_bytes())
    }
    fn option(&mut self, value: &Option<String>) -> Result<()> {
        match value { None => self.put(&[0]), Some(value) => { self.put(&[1])?; self.string(value) } }
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode { Mode::Count => self.position, Mode::Write(out) => out.len(), Mode::Compare(input) => input.len() };
        if self.position != length { return Err(C1ContinuityFault::Image); }
        Ok(length)
    }
}

fn encode(source: &ContinuityEngine, mode: Mode<'_>) -> Result<usize> {
    platform()?;
    source.c1_require_no_io()?;
    let ContinuityEngine { working_memory, max_working_memory, semantic_rules,
        max_rules, next_rule_id, scars, max_scars, last_extraction_cycle,
        extraction_interval, total_frames_stored, journal_path } = source;
    let mut out = Wire { mode, position: 0 };
    out.put(MAGIC)?;
    out.word(64)?;
    out.word(11)?;
    out.shape(working_memory.len(), working_memory.capacity())?;
    out.word(head(working_memory)?)?;
    for frame in working_memory {
        let ContextFrame { cycle, h_hash, prediction_error, score, myelin,
            learning_rate, active_hypothesis, timestamp } = frame;
        out.word(*cycle)?; out.put(&h_hash.to_le_bytes())?;
        for value in [prediction_error, score, myelin, learning_rate] { out.number(*value)?; }
        out.option(active_hypothesis)?; out.put(&timestamp.to_le_bytes())?;
    }
    out.word(*max_working_memory)?;
    out.shape(semantic_rules.len(), semantic_rules.capacity())?;
    for rule in semantic_rules {
        let SemanticRule { id, pattern, confidence, times_confirmed, times_violated,
            source_cycles, created_cycle, last_checked_cycle } = rule;
        out.put(&id.to_le_bytes())?; out.string(pattern)?; out.number(*confidence)?;
        out.word(*times_confirmed)?; out.word(*times_violated)?;
        out.shape(source_cycles.len(), source_cycles.capacity())?;
        for cycle in source_cycles { out.word(*cycle)?; }
        out.word(*created_cycle)?; out.word(*last_checked_cycle)?;
    }
    out.word(*max_rules)?; out.put(&next_rule_id.to_le_bytes())?;
    out.shape(scars.len(), scars.capacity())?;
    for scar in scars {
        let ArchitecturalScar { lesson, evidence, severity, created_cycle,
            source_hypothesis, modification_type, was_positive } = scar;
        out.string(lesson)?; out.string(evidence)?;
        out.put(&[match severity { ScarSeverity::Minor => 0, ScarSeverity::Major => 1, ScarSeverity::Critical => 2 }])?;
        out.word(*created_cycle)?; out.option(source_hypothesis)?; out.option(modification_type)?;
        out.put(&[u8::from(*was_positive)])?;
    }
    out.word(*max_scars)?; out.word(*last_extraction_cycle)?; out.word(*extraction_interval)?;
    out.put(&total_frames_stored.to_le_bytes())?;
    match journal_path { None => out.put(&[0])?, Some(_) => return Err(C1ContinuityFault::JournalPresent) }
    out.finish()
}

fn option_heap(value: &Option<String>) -> usize { value.as_ref().map_or(0, String::capacity) }
fn heap(source: &ContinuityEngine) -> Result<usize> {
    let mut n = allocation::<ContextFrame>(source.working_memory.capacity())?;
    for frame in &source.working_memory { n = add(n, option_heap(&frame.active_hypothesis))?; }
    n = add(n, allocation::<SemanticRule>(source.semantic_rules.capacity())?)?;
    for rule in &source.semantic_rules {
        n = add(n, rule.pattern.capacity())?;
        n = add(n, allocation::<usize>(rule.source_cycles.capacity())?)?;
    }
    n = add(n, allocation::<ArchitecturalScar>(source.scars.capacity())?)?;
    for scar in &source.scars {
        n = add(n, scar.lesson.capacity())?; n = add(n, scar.evidence.capacity())?;
        n = add(n, option_heap(&scar.source_hypothesis))?;
        n = add(n, option_heap(&scar.modification_type))?;
    }
    Ok(n)
}

pub(crate) fn checkpoint_needs(source: &ContinuityEngine) -> Result<C1ContinuityNeeds> {
    let image_bytes = encode(source, Mode::Count)?;
    Ok(C1ContinuityNeeds { heap_request: heap(source)?, image_bytes })
}

fn exact_string(source: &String) -> Result<String> {
    let mut value = String::new();
    value.try_reserve_exact(source.capacity()).map_err(|_| C1ContinuityFault::Allocation)?;
    if value.capacity() != source.capacity() { return Err(C1ContinuityFault::Capacity); }
    value.push_str(source);
    Ok(value)
}
fn exact_option(source: &Option<String>) -> Result<Option<String>> {
    source.as_ref().map(exact_string).transpose()
}
fn exact_vec<T>(capacity: usize) -> Result<Vec<T>> {
    let mut value = Vec::new();
    value.try_reserve_exact(capacity).map_err(|_| C1ContinuityFault::Allocation)?;
    if value.capacity() != capacity { return Err(C1ContinuityFault::Capacity); }
    Ok(value)
}
fn copy_frame(frame: &ContextFrame) -> Result<ContextFrame> {
    let ContextFrame { cycle, h_hash, prediction_error, score, myelin, learning_rate,
        active_hypothesis, timestamp } = frame;
    Ok(ContextFrame { cycle: *cycle, h_hash: *h_hash, prediction_error: *prediction_error,
        score: *score, myelin: *myelin, learning_rate: *learning_rate,
        active_hypothesis: exact_option(active_hypothesis)?, timestamp: *timestamp })
}

fn copy_engine(source: &ContinuityEngine, grant: usize) -> Result<ContinuityEngine> {
    let needs = checkpoint_needs(source)?;
    if grant > LIMIT || needs.heap_request > grant { return Err(C1ContinuityFault::Grant); }
    let mut working_memory = VecDeque::new();
    working_memory.try_reserve_exact(source.working_memory.capacity())
        .map_err(|_| C1ContinuityFault::Allocation)?;
    if working_memory.capacity() != source.working_memory.capacity() { return Err(C1ContinuityFault::Capacity); }
    // Advance only the private staging queue. The placeholder has no heap and
    // is removed before real values enter; it is never a native history record.
    for _ in 0..head(&source.working_memory)? {
        working_memory.push_back(ContextFrame { cycle: 0, h_hash: 0, prediction_error: 0.0,
            score: 0.0, myelin: 0.0, learning_rate: 0.0, active_hypothesis: None, timestamp: 0 });
        working_memory.pop_front();
    }
    for frame in &source.working_memory { working_memory.push_back(copy_frame(frame)?); }
    let mut semantic_rules = exact_vec(source.semantic_rules.capacity())?;
    for rule in &source.semantic_rules {
        let SemanticRule { id, pattern, confidence, times_confirmed, times_violated,
            source_cycles, created_cycle, last_checked_cycle } = rule;
        let mut cycles = exact_vec(source_cycles.capacity())?;
        cycles.extend_from_slice(source_cycles);
        semantic_rules.push(SemanticRule { id: *id, pattern: exact_string(pattern)?, confidence: *confidence,
            times_confirmed: *times_confirmed, times_violated: *times_violated, source_cycles: cycles,
            created_cycle: *created_cycle, last_checked_cycle: *last_checked_cycle });
    }
    let mut scars = exact_vec(source.scars.capacity())?;
    for scar in &source.scars {
        let ArchitecturalScar { lesson, evidence, severity, created_cycle,
            source_hypothesis, modification_type, was_positive } = scar;
        scars.push(ArchitecturalScar { lesson: exact_string(lesson)?, evidence: exact_string(evidence)?,
            severity: match severity { ScarSeverity::Minor => ScarSeverity::Minor,
                ScarSeverity::Major => ScarSeverity::Major, ScarSeverity::Critical => ScarSeverity::Critical },
            created_cycle: *created_cycle, source_hypothesis: exact_option(source_hypothesis)?,
            modification_type: exact_option(modification_type)?, was_positive: *was_positive });
    }
    let ContinuityEngine { working_memory: _, max_working_memory, semantic_rules: _,
        max_rules, next_rule_id, scars: _, max_scars, last_extraction_cycle,
        extraction_interval, total_frames_stored, journal_path } = source;
    let journal_path = match journal_path { None => None, Some(_) => return Err(C1ContinuityFault::JournalPresent) };
    let copy = ContinuityEngine { working_memory, max_working_memory: *max_working_memory,
        semantic_rules, max_rules: *max_rules, next_rule_id: *next_rule_id, scars,
        max_scars: *max_scars, last_extraction_cycle: *last_extraction_cycle,
        extraction_interval: *extraction_interval, total_frames_stored: *total_frames_stored, journal_path };
    if heap(&copy)? != needs.heap_request || !same_engine(source, &copy)? { return Err(C1ContinuityFault::Values); }
    Ok(copy)
}

fn same_string(a: &String, b: &String) -> bool { a.as_bytes() == b.as_bytes() && a.capacity() == b.capacity() }
fn same_option(a: &Option<String>, b: &Option<String>) -> bool {
    match (a, b) { (None, None) => true, (Some(a), Some(b)) => same_string(a, b), _ => false }
}
fn same_frame(a: &ContextFrame, b: &ContextFrame) -> bool {
    let ContextFrame { cycle, h_hash, prediction_error, score, myelin,
        learning_rate, active_hypothesis, timestamp } = a;
    *cycle == b.cycle && *h_hash == b.h_hash && prediction_error.to_bits() == b.prediction_error.to_bits()
        && score.to_bits() == b.score.to_bits() && myelin.to_bits() == b.myelin.to_bits()
        && learning_rate.to_bits() == b.learning_rate.to_bits()
        && same_option(active_hypothesis, &b.active_hypothesis) && *timestamp == b.timestamp
}
fn same_rule(a: &SemanticRule, b: &SemanticRule) -> bool {
    let SemanticRule { id, pattern, confidence, times_confirmed, times_violated,
        source_cycles, created_cycle, last_checked_cycle } = a;
    *id == b.id && same_string(pattern, &b.pattern) && confidence.to_bits() == b.confidence.to_bits()
        && *times_confirmed == b.times_confirmed && *times_violated == b.times_violated
        && source_cycles == &b.source_cycles && source_cycles.capacity() == b.source_cycles.capacity()
        && *created_cycle == b.created_cycle && *last_checked_cycle == b.last_checked_cycle
}
fn same_scar(a: &ArchitecturalScar, b: &ArchitecturalScar) -> bool {
    let ArchitecturalScar { lesson, evidence, severity, created_cycle,
        source_hypothesis, modification_type, was_positive } = a;
    same_string(lesson, &b.lesson) && same_string(evidence, &b.evidence) && *severity == b.severity
        && *created_cycle == b.created_cycle && same_option(source_hypothesis, &b.source_hypothesis)
        && same_option(modification_type, &b.modification_type) && *was_positive == b.was_positive
}
fn same_engine(a: &ContinuityEngine, b: &ContinuityEngine) -> Result<bool> {
    a.c1_require_no_io()?; b.c1_require_no_io()?;
    let ContinuityEngine { working_memory, max_working_memory, semantic_rules,
        max_rules, next_rule_id, scars, max_scars, last_extraction_cycle,
        extraction_interval, total_frames_stored, journal_path: _ } = a;
    Ok(working_memory.len() == b.working_memory.len() && working_memory.capacity() == b.working_memory.capacity()
        && head(working_memory)? == head(&b.working_memory)?
        && working_memory.iter().zip(&b.working_memory).all(|(a, b)| same_frame(a, b))
        && *max_working_memory == b.max_working_memory && semantic_rules.len() == b.semantic_rules.len()
        && semantic_rules.capacity() == b.semantic_rules.capacity()
        && semantic_rules.iter().zip(&b.semantic_rules).all(|(a, b)| same_rule(a, b))
        && *max_rules == b.max_rules && *next_rule_id == b.next_rule_id
        && scars.len() == b.scars.len() && scars.capacity() == b.scars.capacity()
        && scars.iter().zip(&b.scars).all(|(a, b)| same_scar(a, b))
        && *max_scars == b.max_scars && *last_extraction_cycle == b.last_extraction_cycle
        && *extraction_interval == b.extraction_interval && *total_frames_stored == b.total_frames_stored)
}

impl C1ContinuityCheckpoint {
    pub(crate) fn capture_at_c93(live: &ContinuityEngine, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1ContinuityFault::Cycle); }
        let saved = copy_engine(live, grant)?;
        let heap_request = heap(&saved)?;
        Ok(Self { owner: live, saved, heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    pub(crate) fn image_bytes(&self) -> Result<usize> { encode(&self.saved, Mode::Count) }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        encode(&self.saved, Mode::Write(out))?;
        Ok(out)
    }
    fn check_owner(&self, live: &ContinuityEngine) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live) { return Err(C1ContinuityFault::Owner); }
        live.c1_require_no_io()
    }
    pub(crate) fn current_image_bytes(&self, live: &ContinuityEngine) -> Result<usize> {
        self.check_owner(live)?;
        encode(live, Mode::Count)
    }
    pub(crate) fn current_image<'out>(&self, live: &ContinuityEngine, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.check_owner(live)?;
        encode(live, Mode::Write(out))?;
        Ok(out)
    }
    /// Both the current organ and its immutable retained baseline, with the
    /// declared resource metadata. Original slot identity travels separately.
    pub(crate) fn current_frame_bytes(&self, live: &ContinuityEngine) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'out>(&self, live: &ContinuityEngine, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        self.check_owner(live)?;
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != 1 {
            return Err(C1ContinuityFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1CNFR01")?;
        header.word(self.heap_request)?; header.word(current)?; header.word(saved)?;
        header.finish()?;
        let (now, before) = values.split_at_mut(current);
        encode(live, Mode::Write(now))?;
        encode(&self.saved, Mode::Write(before))?;
        identities[0] = self.owner as usize;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &ContinuityEngine, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1ContinuityFault::Cycle); }
        self.matches(live)
    }
    fn matches(&self, live: &ContinuityEngine) -> Result<()> {
        self.check_owner(live)?;
        if !same_engine(&self.saved, live)? { return Err(C1ContinuityFault::Values); }
        Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedContinuity<'_>> {
        // Complete equality, including magic/schema/length/capacity/tags/bits;
        // no decoding attacker-controlled lengths into allocations or defaults.
        encode(&self.saved, Mode::Compare(section))?;
        let values = copy_engine(&self.saved, grant)?;
        Ok(C1StagedContinuity { baseline: self, values })
    }
}

impl<'a> C1StagedContinuity<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.baseline.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut ContinuityEngine, cycle: usize) -> Result<C1BoundContinuityRestore<'a>> {
        if cycle != 95 { return Err(C1ContinuityFault::Cycle); }
        self.baseline.check_owner(target)?;
        Ok(C1BoundContinuityRestore { baseline: self.baseline, target, values: self.values })
    }
}

impl C1BoundContinuityRestore<'_> {
    /// Consumed under the common commit guard. No allocation, file access,
    /// native mutator or constructor. Failure after a write is terminal outside.
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.target)?;
        let ContinuityEngine { working_memory, max_working_memory, semantic_rules,
            max_rules, next_rule_id, scars, max_scars, last_extraction_cycle,
            extraction_interval, total_frames_stored, journal_path } = self.values;
        self.target.working_memory = working_memory;
        self.target.max_working_memory = max_working_memory;
        self.target.semantic_rules = semantic_rules;
        self.target.max_rules = max_rules;
        self.target.next_rule_id = next_rule_id;
        self.target.scars = scars;
        self.target.max_scars = max_scars;
        self.target.last_extraction_cycle = last_extraction_cycle;
        self.target.extraction_interval = extraction_interval;
        self.target.total_frames_stored = total_frames_stored;
        self.target.journal_path = journal_path;
        self.baseline.matches(self.target)
    }
}

#[cfg(test)]
mod tests;
