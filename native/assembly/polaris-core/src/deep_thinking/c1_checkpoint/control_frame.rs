//! Declared controls only. Address observations have no canonical/ABA authority.
use super::{C1DeepThinkingImageError, C1DeepThinkingValueImage, ThinkingWindow};
use crate::deep_thinking::{c1_active::C1ActiveFault, c1_history::route::C1HistoryRouteFault};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1DeepControlError {
    History(C1HistoryRouteFault), Active(C1ActiveFault), Image(C1DeepThinkingImageError),
}
impl From<C1DeepThinkingImageError> for C1DeepControlError {
    fn from(value: C1DeepThinkingImageError) -> Self { Self::Image(value) }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1DeepControlSizes { pub(crate) bytes: usize, pub(crate) identity_words: usize }
pub(crate) struct C1DeepControlFrame<'out> {
    pub(crate) bytes: &'out [u8], pub(crate) identities: &'out [usize],
}
type Result<T> = std::result::Result<T, C1DeepThinkingImageError>;
const LIMIT: usize = 200_000_000;
impl C1DeepControlSizes {
    pub(crate) fn checked_add(self, other: Self) -> Result<Self> {
        let value = Self {
            bytes: self.bytes.checked_add(other.bytes).ok_or(C1DeepThinkingImageError::Overflow)?,
            identity_words: self.identity_words.checked_add(other.identity_words).ok_or(C1DeepThinkingImageError::Overflow)?,
        };
        value.check()?; Ok(value)
    }
    pub(in crate::deep_thinking) fn check(self) -> Result<()> {
        let total = self.identity_words.checked_mul(std::mem::size_of::<usize>())
            .and_then(|n| n.checked_add(self.bytes)).ok_or(C1DeepThinkingImageError::Overflow)?;
        if total > LIMIT { return Err(C1DeepThinkingImageError::Budget.into()); }
        Ok(())
    }
}
pub(in crate::deep_thinking) trait Sink {
    fn append(&mut self, bytes: &[u8]) -> Result<()>;
    fn identity(&mut self, word: usize) -> Result<()>;
}
pub(in crate::deep_thinking) struct Count { sizes: C1DeepControlSizes }
impl Count {
    pub(in crate::deep_thinking) fn new() -> Self { Self { sizes: C1DeepControlSizes { bytes: 0, identity_words: 0 } } }
    pub(in crate::deep_thinking) fn sizes(&self) -> C1DeepControlSizes { self.sizes }
}
impl Sink for Count {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        self.sizes = self.sizes.checked_add(C1DeepControlSizes { bytes: bytes.len(), identity_words: 0 })?; Ok(())
    }
    fn identity(&mut self, _: usize) -> Result<()> {
        self.sizes = self.sizes.checked_add(C1DeepControlSizes { bytes: 0, identity_words: 1 })?; Ok(())
    }
}
pub(in crate::deep_thinking) struct Slice<'out> {
    bytes: &'out mut [u8], identities: &'out mut [usize], cursor: C1DeepControlSizes,
}
impl<'out> Slice<'out> {
    pub(in crate::deep_thinking) fn new(bytes: &'out mut [u8], identities: &'out mut [usize], sizes: C1DeepControlSizes) -> Result<Self> {
        sizes.check()?;
        if bytes.len() != sizes.bytes || identities.len() != sizes.identity_words {
            return Err(C1DeepThinkingImageError::LengthMismatch.into());
        }
        Ok(Self { bytes, identities, cursor: C1DeepControlSizes { bytes: 0, identity_words: 0 } })
    }
    pub(in crate::deep_thinking) fn finish(self) -> Result<C1DeepControlFrame<'out>> {
        if self.cursor.bytes != self.bytes.len() || self.cursor.identity_words != self.identities.len() {
            return Err(C1DeepThinkingImageError::LengthMismatch.into());
        }
        Ok(C1DeepControlFrame { bytes: self.bytes, identities: self.identities })
    }
}
impl Sink for Slice<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let next = self.cursor.checked_add(C1DeepControlSizes { bytes: bytes.len(), identity_words: 0 })?;
        self.bytes.get_mut(self.cursor.bytes..next.bytes).ok_or(C1DeepThinkingImageError::LengthMismatch)?.copy_from_slice(bytes);
        self.cursor = next; Ok(())
    }
    fn identity(&mut self, word: usize) -> Result<()> {
        let next = self.cursor.checked_add(C1DeepControlSizes { bytes: 0, identity_words: 1 })?;
        *self.identities.get_mut(self.cursor.identity_words).ok_or(C1DeepThinkingImageError::LengthMismatch)? = word;
        self.cursor = next; Ok(())
    }
}
pub(in crate::deep_thinking) fn word<S: Sink>(out: &mut S, value: usize) -> Result<()> {
    let value = u64::try_from(value).map_err(|_| C1DeepThinkingImageError::Overflow)?;
    out.append(&value.to_le_bytes())
}
// Existing emitters can only produce Image faults. Transport faults here also
// originate from checked sizes/exact caller lanes, never a native leaf call.
struct Adapter<'a, S>(&'a mut S);
impl<S: Sink> super::Sink for Adapter<'_, S> {
    fn append(&mut self, bytes: &[u8]) -> std::result::Result<(), C1DeepThinkingImageError> {
        self.0.append(bytes)
    }
}
pub(in crate::deep_thinking) fn window_size(value: &ThinkingWindow) -> Result<usize> {
    let mut out = Count::new(); super::emit_window(&mut Adapter(&mut out), value)?; Ok(out.sizes.bytes)
}
fn window_identities<S: Sink>(out: &mut S, value: &ThinkingWindow) -> Result<()> {
    let ThinkingWindow { topic, opened_cycle: _, planned_cycles: _, accumulated_signals,
        current_cycle: _, minimum_signals: _, trigger: _ } = value;
    out.identity(topic.as_ptr() as usize)?;
    out.identity(accumulated_signals.as_ptr() as usize)?;
    for row in accumulated_signals { out.identity(row.as_ptr() as usize)?; }
    Ok(())
}
pub(in crate::deep_thinking) fn window<S: Sink>(out: &mut S, value: &ThinkingWindow) -> Result<()> {
    super::emit_window(&mut Adapter(out), value)?; window_identities(out, value)
}
pub(in crate::deep_thinking) fn map_size(value: &HashMap<String, ThinkingWindow>) -> Result<usize> {
    let mut out = Count::new(); super::emit_active(&mut Adapter(&mut out), value)?; Ok(out.sizes.bytes)
}
pub(in crate::deep_thinking) fn map<S: Sink>(out: &mut S, value: &HashMap<String, ThinkingWindow>) -> Result<()> {
    super::emit_active(&mut Adapter(out), value)?;
    out.identity(value as *const _ as usize)?;
    for (key, value) in value { out.identity(key.as_ptr() as usize)?; window_identities(out, value)?; }
    Ok(())
}
pub(in crate::deep_thinking) fn check_image(value: &C1DeepThinkingValueImage) -> Result<()> {
    let C1DeepThinkingValueImage { bytes } = value;
    if bytes.len() > bytes.capacity() || bytes.capacity() > LIMIT {
        return Err(C1DeepThinkingImageError::Budget.into());
    }
    // C1DTV002's existing raw header: magic then flags3.
    if bytes.get(..8) != Some(&b"C1DTV002"[..]) || bytes.get(8) != Some(&3) {
        return Err(C1DeepThinkingImageError::ValueMismatch.into());
    }
    Ok(())
}
pub(in crate::deep_thinking) fn image<S: Sink>(out: &mut S, value: &C1DeepThinkingValueImage) -> Result<()> {
    let C1DeepThinkingValueImage { bytes } = value;
    word(out, bytes.len())?; word(out, bytes.capacity())?; out.append(bytes)
}
