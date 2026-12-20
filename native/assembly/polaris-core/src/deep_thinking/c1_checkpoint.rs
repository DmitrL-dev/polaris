//! Read-only declared-value image, not a complete DeepThinking checkpoint.
//! Private HashMap state and the exact VecDeque head are not exported. The
//! mandatory wire flags prevent treating this image as a restore authority.

use super::{DeepThinkingManager, ThinkingTrigger, ThinkingWindow};
use std::collections::{HashMap, VecDeque};

pub(in crate::deep_thinking) mod control_frame;
pub(crate) use control_frame::{C1DeepControlError, C1DeepControlSizes, C1DeepControlFrame};

const MAGIC: &[u8; 8] = b"C1DTV002";
const MAX_IMAGE_BYTES: usize = 200_000_000;
const OPAQUE_MAP_STATE_NOT_EXPORTED: u8 = 1;
const EXACT_DEQUE_HEAD_NOT_EXPORTED: u8 = 2;
const UNRESOLVED_STATE_FLAGS: u8 =
    OPAQUE_MAP_STATE_NOT_EXPORTED | EXACT_DEQUE_HEAD_NOT_EXPORTED;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1DeepThinkingImageError {
    Budget,
    Overflow,
    Allocation,
    LengthMismatch,
    ValueMismatch,
}

/// Owned declared-value bytes for inspection and a necessary replay guard.
/// Flags still forbid complete-state authority. No Clone, Deserialize, native
/// manager, admission token, target binding or restore operation is exposed.
pub(crate) struct C1DeepThinkingValueImage {
    bytes: Vec<u8>,
}

type Error = C1DeepThinkingImageError;
type Result<T> = std::result::Result<T, Error>;

trait Sink {
    fn append(&mut self, bytes: &[u8]) -> Result<()>;
}

struct Count { len: usize, limit: usize }

impl Sink for Count {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let next = self.len.checked_add(bytes.len()).ok_or(Error::Overflow)?;
        if next > self.limit { return Err(Error::Budget); }
        self.len = next;
        Ok(())
    }
}

struct Buffer { bytes: Vec<u8>, expected: usize }

impl Sink for Buffer {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let next = self.bytes.len().checked_add(bytes.len()).ok_or(Error::Overflow)?;
        if next > self.expected || next > self.bytes.capacity() {
            return Err(Error::LengthMismatch);
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
}

/// Compare the existing wire stream without allocating a second image.
struct Compare<'image> { expected: &'image [u8], cursor: usize }

impl Sink for Compare<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let next = self.cursor.checked_add(bytes.len()).ok_or(Error::Overflow)?;
        let expected = self.expected.get(self.cursor..next).ok_or(Error::LengthMismatch)?;
        if expected != bytes { return Err(Error::ValueMismatch); }
        self.cursor = next;
        Ok(())
    }
}

struct Slice<'out> { target: &'out mut [u8], cursor: usize }
impl Sink for Slice<'_> {
    fn append(&mut self, bytes: &[u8]) -> std::result::Result<(), C1DeepThinkingImageError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1DeepThinkingImageError::Overflow)?;
        self.target.get_mut(self.cursor..end).ok_or(C1DeepThinkingImageError::LengthMismatch)?.copy_from_slice(bytes);
        self.cursor = end;
        Ok(())
    }
}

impl C1DeepThinkingValueImage {
    /// Current declared bytes only; no capture, allocation or owner authority.
    pub(super) fn current_image_bytes(value: &DeepThinkingManager) -> std::result::Result<usize, C1DeepThinkingImageError> {
        let mut count = Count { len: 0, limit: MAX_IMAGE_BYTES };
        emit_manager(&mut count, value)?;
        Ok(count.len)
    }

    pub(super) fn current_image_into(value: &DeepThinkingManager, output: &mut [u8])
        -> std::result::Result<(), C1DeepThinkingImageError>
    {
        let bytes = Self::current_image_bytes(value)?;
        if output.len() != bytes { return Err(C1DeepThinkingImageError::LengthMismatch); }
        let mut sink = Slice { target: output, cursor: 0 };
        emit_manager(&mut sink, value)?;
        if sink.cursor != sink.target.len() { return Err(C1DeepThinkingImageError::LengthMismatch); }
        Ok(())
    }


    /// The grant is drawn from the remaining shared checkpoint/RSS allowance.
    /// Observing unsupported values does not make those values admissible to C1.
    pub(crate) fn capture(memory: &DeepThinkingManager, limit: usize) -> Result<Self> {
        if limit > MAX_IMAGE_BYTES { return Err(Error::Budget); }
        let mut count = Count { len: 0, limit };
        emit_manager(&mut count, memory)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count.len).map_err(|_| Error::Allocation)?;
        if bytes.capacity() > limit { return Err(Error::Budget); }
        let mut buffer = Buffer { bytes, expected: count.len };
        emit_manager(&mut buffer, memory)?;
        if buffer.bytes.len() != count.len { return Err(Error::LengthMismatch); }
        Ok(Self { bytes: buffer.bytes })
    }

    /// Necessary declared-value equality only: map opaque state and exact deque
    /// head remain unexported. Read-only; uses the unchanged C1DTV002 serializer.
    pub(crate) fn matches_declared_values(&self, memory: &DeepThinkingManager) -> Result<()> {
        let mut compare = Compare { expected: &self.bytes, cursor: 0 };
        emit_manager(&mut compare, memory)?;
        if compare.cursor != self.bytes.len() { return Err(Error::LengthMismatch); }
        Ok(())
    }

    pub(crate) fn canonical_bytes(&self) -> &[u8] { &self.bytes }

    /// Canonical byte buffer capacity only; not original HashMap or total RSS.
    pub(crate) fn allocated_heap_bytes(&self) -> usize { self.bytes.capacity() }

    /// A successful capture cannot discharge either of these two proof gaps.
    pub(crate) fn unresolved_state_flags(&self) -> u8 { UNRESOLVED_STATE_FLAGS }
}

fn label<S: Sink>(out: &mut S, tag: u8, name: &str) -> Result<()> {
    let len = u16::try_from(name.len()).map_err(|_| Error::Overflow)?;
    out.append(&[tag])?;
    out.append(&len.to_le_bytes())?;
    out.append(name.as_bytes())
}

fn raw_usize<S: Sink>(out: &mut S, value: usize) -> Result<()> {
    let value = u64::try_from(value).map_err(|_| Error::Overflow)?;
    out.append(&value.to_le_bytes())
}

fn emit_usize<S: Sink>(out: &mut S, value: usize) -> Result<()> {
    out.append(&[2])?;
    raw_usize(out, value)
}

fn emit_u64<S: Sink>(out: &mut S, value: u64) -> Result<()> {
    out.append(&[3])?;
    out.append(&value.to_le_bytes())
}

fn header<S: Sink>(out: &mut S, tag: u8, len: usize, capacity: usize) -> Result<()> {
    out.append(&[tag])?;
    raw_usize(out, len)?;
    raw_usize(out, capacity)
}

fn emit_string<S: Sink>(out: &mut S, value: &String) -> Result<()> {
    header(out, 11, value.len(), value.capacity())?;
    out.append(value.as_bytes())
}

fn emit_signals<S: Sink>(out: &mut S, value: &Vec<String>) -> Result<()> {
    header(out, 13, value.len(), value.capacity())?;
    for signal in value { emit_string(out, signal)?; }
    Ok(())
}

fn emit_trigger<S: Sink>(out: &mut S, value: ThinkingTrigger) -> Result<()> {
    // Exhaustive named variants, independent of enum ABI and native as_str().
    let code = match value {
        ThinkingTrigger::NoveltyChallenge => 0,
        ThinkingTrigger::LawConflict => 1,
        ThinkingTrigger::AmbiguousOrder => 2,
        ThinkingTrigger::AestheticPuzzle => 3,
        ThinkingTrigger::SelfModProposal => 4,
    };
    out.append(&[18, code])
}

fn emit_window<S: Sink>(out: &mut S, value: &ThinkingWindow) -> Result<()> {
    let ThinkingWindow {
        topic, opened_cycle, planned_cycles, accumulated_signals,
        current_cycle, minimum_signals, trigger,
    } = value;
    label(out, 112, "ThinkingWindow")?;
    label(out, 113, "topic")?;
    emit_string(out, topic)?;
    label(out, 113, "opened_cycle")?;
    emit_usize(out, *opened_cycle)?;
    label(out, 113, "planned_cycles")?;
    emit_usize(out, *planned_cycles)?;
    label(out, 113, "accumulated_signals")?;
    emit_signals(out, accumulated_signals)?;
    label(out, 113, "current_cycle")?;
    emit_usize(out, *current_cycle)?;
    label(out, 113, "minimum_signals")?;
    emit_usize(out, *minimum_signals)?;
    label(out, 113, "trigger")?;
    emit_trigger(out, *trigger)?;
    out.append(&[114])
}

fn emit_active<S: Sink>(out: &mut S, value: &HashMap<String, ThinkingWindow>) -> Result<()> {
    // capacity() is a public growth guarantee, NOT bucket count or heap bytes.
    header(out, 20, value.len(), value.capacity())?;
    for (key, window) in value {
        emit_string(out, key)?;
        emit_window(out, window)?;
    }
    Ok(())
}

fn emit_history<S: Sink>(out: &mut S, value: &VecDeque<ThinkingWindow>) -> Result<()> {
    header(out, 21, value.len(), value.capacity())?;
    let (first, second) = value.as_slices();
    raw_usize(out, first.len())?;
    raw_usize(out, second.len())?;
    // Record the observed split and the chronological values. A contiguous
    // split does not reveal the private ring head; no pointer arithmetic here.
    for window in first { emit_window(out, window)?; }
    for window in second { emit_window(out, window)?; }
    Ok(())
}

fn emit_manager<S: Sink>(out: &mut S, value: &DeepThinkingManager) -> Result<()> {
    let DeepThinkingManager {
        active_windows, history, max_history, total_windows_opened, total_windows_resolved,
        c1_active_origin,
    } = value;
    out.append(MAGIC)?;
    out.append(&[UNRESOLVED_STATE_FLAGS])?;
    label(out, 112, "DeepThinkingManager")?;
    label(out, 113, "active_windows")?;
    emit_active(out, active_windows)?;
    label(out, 113, "history")?;
    emit_history(out, history)?;
    label(out, 113, "max_history")?;
    emit_usize(out, *max_history)?;
    label(out, 113, "total_windows_opened")?;
    emit_u64(out, *total_windows_opened)?;
    label(out, 113, "total_windows_resolved")?;
    emit_u64(out, *total_windows_resolved)?;
    label(out, 113, "c1_active_origin")?;
    emit_u64(out, c1_active_origin.image_code())?;
    out.append(&[114])
}

#[cfg(test)]
mod tests;
