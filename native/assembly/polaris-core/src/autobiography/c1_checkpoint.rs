//! Complete declared Autobiography leaf for an admitted owned-array domain.
//! Source proposal only. Hidden backing elements are not assumed initialized:
//! every backing-length slot must be covered by the rank-one logical values.
//! Spare capacity is preserved as MaybeUninit by the bound ndarray helper and
//! never encoded as bytes or f32. Unknown empty queue origin explicitly refuses.
use super::{Autobiography, Episode};
use super::c1_story_origin::C1StoryHeadFault;
use ndarray::Array1;
use ndarray::c1_storage_copy::{C1F32StorageLayout, C1StorageCopyError};
use std::collections::VecDeque;
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
const MAGIC: &[u8; 8] = b"C1AUT001";
type Result<T> = std::result::Result<T, C1AutobiographyFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1AutobiographyFault {
    Platform, Cycle, Owner, Overflow, Grant, Allocation, Capacity, Image, Values,
    UnobservableBacking,
    StoryHead(C1StoryHeadFault),
    Storage(C1StorageCopyError),
}
impl From<C1StoryHeadFault> for C1AutobiographyFault {
    fn from(value: C1StoryHeadFault) -> Self { Self::StoryHead(value) }
}
impl From<C1StorageCopyError> for C1AutobiographyFault {
    fn from(value: C1StorageCopyError) -> Self { Self::Storage(value) }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1AutobiographyNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}
pub(crate) struct C1AutobiographyCheckpoint {
    owner: *const Autobiography,
    saved: Autobiography,
    heap_request: usize,
}
pub(crate) struct C1StagedAutobiography<'a> {
    baseline: &'a C1AutobiographyCheckpoint,
    values: Autobiography,
}
pub(crate) struct C1BoundAutobiographyRestore<'a> {
    baseline: &'a C1AutobiographyCheckpoint,
    target: &'a mut Autobiography,
    values: Autobiography,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1AutobiographyFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT)
        .ok_or(C1AutobiographyFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1AutobiographyFault::Platform);
    }
    Ok(())
}

// Coverage, not a normalization. For len >= 2 only +/-1 can visit every backing
// slot exactly once; len 1 admits its stored stride, len 0 its checked offset.
// A sliced array with hidden backing values explicitly fails even when those
// particular hidden values happen to be initialized. No raw read is attempted.
fn covered_array(array: &Array1<f32>) -> Result<C1F32StorageLayout> {
    let layout = array.c1_storage_layout()?;
    let len = array.len();
    let stride = array.strides()[0];
    let covers = layout.backing_len == len && match len {
        0 => true,
        1 => layout.logical_offset == 0,
        _ => (stride == 1 && layout.logical_offset == 0)
            || (stride == -1 && layout.logical_offset == len - 1),
    };
    if !covers { return Err(C1AutobiographyFault::UnobservableBacking); }
    allocation::<f32>(layout.capacity)?;
    Ok(layout)
}

enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1AutobiographyFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) {
                    return Err(C1AutobiographyFault::Image);
                }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1AutobiographyFault::Overflow)?.to_le_bytes())
    }
    fn number(&mut self, value: f32) -> Result<()> { self.put(&value.to_bits().to_le_bytes()) }
    fn string(&mut self, value: &String) -> Result<()> {
        self.word(value.len())?; self.word(value.capacity())?; self.put(value.as_bytes())
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode {
            Mode::Count => self.position, Mode::Write(out) => out.len(),
            Mode::Compare(input) => input.len(),
        };
        if self.position != length { return Err(C1AutobiographyFault::Image); }
        Ok(length)
    }
}
fn encode_array(array: &Array1<f32>, out: &mut Wire<'_>) -> Result<()> {
    let layout = covered_array(array)?;
    out.put(&[1, 4])?; // Rank one, IEEE754 binary32; both fixed by this schema.
    out.word(array.shape()[0])?;
    let stride = i64::try_from(array.strides()[0]).map_err(|_| C1AutobiographyFault::Overflow)?;
    out.put(&stride.to_le_bytes())?;
    out.word(layout.backing_len)?; out.word(layout.capacity)?;
    out.word(layout.logical_offset)?; out.word(array.len())?;
    for &value in array { out.number(value)?; }
    Ok(())
}
fn encode(source: &Autobiography, mode: Mode<'_>) -> Result<usize> {
    platform()?;
    let Autobiography { narrative_embedding, life_story, c1_empty_story_head_zero,
        peak_narrative, peak_reward, max_episodes, accumulated_events,
        last_update_cycle, update_interval, ema_alpha, d_model } = source;
    let head = source.c1_story_head()?;
    let mut out = Wire { mode, position: 0 };
    out.put(MAGIC)?; out.word(64)?; out.word(11)?;
    encode_array(narrative_embedding, &mut out)?;
    out.word(life_story.len())?; out.word(life_story.capacity())?; out.word(head)?;
    for story in life_story { out.string(story)?; }
    out.put(&[u8::from(*c1_empty_story_head_zero)])?;
    match peak_narrative {
        None => out.put(&[0])?,
        Some(story) => { out.put(&[1])?; out.string(story)?; },
    }
    out.number(*peak_reward)?; out.word(*max_episodes)?;
    out.word(accumulated_events.len())?; out.word(accumulated_events.capacity())?;
    for event in accumulated_events {
        let Episode { cycle, action, reward, event_type } = event;
        out.word(*cycle)?; out.string(action)?; out.number(*reward)?; out.string(event_type)?;
    }
    out.word(*last_update_cycle)?; out.word(*update_interval)?;
    out.number(*ema_alpha)?; out.word(*d_model)?;
    out.finish()
}
fn heap(source: &Autobiography) -> Result<usize> {
    let mut n = covered_array(&source.narrative_embedding)?.storage_bytes;
    n = add(n, allocation::<String>(source.life_story.capacity())?)?;
    for story in &source.life_story { n = add(n, story.capacity())?; }
    if let Some(story) = &source.peak_narrative { n = add(n, story.capacity())?; }
    n = add(n, allocation::<Episode>(source.accumulated_events.capacity())?)?;
    for event in &source.accumulated_events {
        n = add(n, event.action.capacity())?;
        n = add(n, event.event_type.capacity())?;
    }
    Ok(n)
}
pub(crate) fn checkpoint_needs(source: &Autobiography) -> Result<C1AutobiographyNeeds> {
    let heap_request = heap(source)?;
    let image_bytes = encode(source, Mode::Count)?;
    Ok(C1AutobiographyNeeds { heap_request, image_bytes })
}
fn exact_string(source: &String) -> Result<String> {
    let mut value = String::new();
    value.try_reserve_exact(source.capacity()).map_err(|_| C1AutobiographyFault::Allocation)?;
    if value.capacity() != source.capacity() { return Err(C1AutobiographyFault::Capacity); }
    value.push_str(source);
    Ok(value)
}
fn copy_organ(source: &Autobiography, grant: usize) -> Result<Autobiography> {
    // Validate the complete source and aggregate local request before allocating.
    let needs = checkpoint_needs(source)?;
    if grant > LIMIT || needs.heap_request > grant { return Err(C1AutobiographyFault::Grant); }
    let Autobiography { narrative_embedding, life_story, c1_empty_story_head_zero,
        peak_narrative, peak_reward, max_episodes, accumulated_events,
        last_update_cycle, update_interval, ema_alpha, d_model } = source;
    let narrative_embedding = narrative_embedding.c1_try_clone_storage(
        covered_array(narrative_embedding)?.storage_bytes)?;
    let head = source.c1_story_head()?;
    let mut stories = VecDeque::new();
    stories.try_reserve_exact(life_story.capacity()).map_err(|_| C1AutobiographyFault::Allocation)?;
    if stories.capacity() != life_story.capacity() { return Err(C1AutobiographyFault::Capacity); }
    // Only the new staging allocation is advanced. No native queue mutation.
    for _ in 0..head { stories.push_back(String::new()); stories.pop_front(); }
    for story in life_story { stories.push_back(exact_string(story)?); }
    let peak_narrative = match peak_narrative {
        None => None, Some(story) => Some(exact_string(story)?),
    };
    let mut events = Vec::new();
    events.try_reserve_exact(accumulated_events.capacity()).map_err(|_| C1AutobiographyFault::Allocation)?;
    if events.capacity() != accumulated_events.capacity() { return Err(C1AutobiographyFault::Capacity); }
    for event in accumulated_events {
        let Episode { cycle, action, reward, event_type } = event;
        events.push(Episode { cycle: *cycle, action: exact_string(action)?, reward: *reward,
            event_type: exact_string(event_type)? });
    }
    let copy = Autobiography { narrative_embedding, life_story: stories,
        c1_empty_story_head_zero: *c1_empty_story_head_zero, peak_narrative,
        peak_reward: *peak_reward, max_episodes: *max_episodes, accumulated_events: events,
        last_update_cycle: *last_update_cycle, update_interval: *update_interval,
        ema_alpha: *ema_alpha, d_model: *d_model };
    if heap(&copy)? != needs.heap_request || !same_organ(source, &copy)? {
        return Err(C1AutobiographyFault::Values);
    }
    Ok(copy)
}
fn same_string(a: &String, b: &String) -> bool {
    a.as_bytes() == b.as_bytes() && a.capacity() == b.capacity()
}
fn same_episode(a: &Episode, b: &Episode) -> bool {
    let Episode { cycle, action, reward, event_type } = a;
    *cycle == b.cycle && same_string(action, &b.action)
        && reward.to_bits() == b.reward.to_bits() && same_string(event_type, &b.event_type)
}
fn same_organ(a: &Autobiography, b: &Autobiography) -> Result<bool> {
    let Autobiography { narrative_embedding, life_story, c1_empty_story_head_zero,
        peak_narrative, peak_reward, max_episodes, accumulated_events,
        last_update_cycle, update_interval, ema_alpha, d_model } = a;
    let array_a = covered_array(narrative_embedding)?;
    let array_b = covered_array(&b.narrative_embedding)?;
    let head_a = a.c1_story_head()?;
    let head_b = b.c1_story_head()?;
    Ok(array_a == array_b && narrative_embedding.shape() == b.narrative_embedding.shape()
        && narrative_embedding.strides() == b.narrative_embedding.strides()
        && narrative_embedding.iter().zip(&b.narrative_embedding)
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && life_story.len() == b.life_story.len() && life_story.capacity() == b.life_story.capacity()
        && head_a == head_b && life_story.iter().zip(&b.life_story).all(|(a, b)| same_string(a, b))
        && *c1_empty_story_head_zero == b.c1_empty_story_head_zero
        && match (peak_narrative, &b.peak_narrative) {
            (None, None) => true, (Some(a), Some(b)) => same_string(a, b), _ => false,
        }
        && peak_reward.to_bits() == b.peak_reward.to_bits() && *max_episodes == b.max_episodes
        && accumulated_events.len() == b.accumulated_events.len()
        && accumulated_events.capacity() == b.accumulated_events.capacity()
        && accumulated_events.iter().zip(&b.accumulated_events).all(|(a, b)| same_episode(a, b))
        && *last_update_cycle == b.last_update_cycle && *update_interval == b.update_interval
        && ema_alpha.to_bits() == b.ema_alpha.to_bits() && *d_model == b.d_model)
}

impl C1AutobiographyCheckpoint {
    pub(crate) fn capture_at_c93(live: &Autobiography, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1AutobiographyFault::Cycle); }
        let saved = copy_organ(live, grant)?;
        let heap_request = heap(&saved)?;
        Ok(Self { owner: live, saved, heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    pub(crate) fn image_bytes(&self) -> Result<usize> { encode(&self.saved, Mode::Count) }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        encode(&self.saved, Mode::Write(out))?;
        Ok(out)
    }
    fn check_owner(&self, live: &Autobiography) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live) { return Err(C1AutobiographyFault::Owner); }
        Ok(())
    }
    pub(crate) fn current_image_bytes(&self, live: &Autobiography) -> Result<usize> {
        self.check_owner(live)?;
        encode(live, Mode::Count)
    }
    pub(crate) fn current_image<'out>(&self, live: &Autobiography, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.check_owner(live)?;
        encode(live, Mode::Write(out))?;
        Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &Autobiography) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'out>(&self, live: &Autobiography, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        self.check_owner(live)?;
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != 1 {
            return Err(C1AutobiographyFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1AUFR01")?;
        header.word(self.heap_request)?; header.word(current)?; header.word(saved)?;
        header.finish()?;
        let (now, before) = values.split_at_mut(current);
        encode(live, Mode::Write(now))?;
        encode(&self.saved, Mode::Write(before))?;
        identities[0] = self.owner as usize;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &Autobiography, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1AutobiographyFault::Cycle); }
        self.matches(live)
    }
    fn matches(&self, live: &Autobiography) -> Result<()> {
        self.check_owner(live)?;
        encode(live, Mode::Count)?;
        if !same_organ(&self.saved, live)? { return Err(C1AutobiographyFault::Values); }
        Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedAutobiography<'_>> {
        // The input image must equal this retained baseline before allocation.
        // It cannot allocate an attacker-selected shape or construct new data.
        encode(&self.saved, Mode::Compare(section))?;
        let values = copy_organ(&self.saved, grant)?;
        Ok(C1StagedAutobiography { baseline: self, values })
    }
}
impl<'a> C1StagedAutobiography<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.baseline.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut Autobiography, cycle: usize) -> Result<C1BoundAutobiographyRestore<'a>> {
        if cycle != 95 { return Err(C1AutobiographyFault::Cycle); }
        self.baseline.check_owner(target)?;
        encode(target, Mode::Count)?;
        heap(target)?;
        Ok(C1BoundAutobiographyRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundAutobiographyRestore<'_> {
    /// The shared partial-commit guard owns failure handling. No local rollback,
    /// native writer, allocation, RNG or clock access occurs during commit.
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.target)?;
        encode(self.target, Mode::Count)?;
        heap(self.target)?;
        encode(&self.values, Mode::Count)?;
        if !same_organ(&self.baseline.saved, &self.values)? { return Err(C1AutobiographyFault::Values); }
        let Autobiography { narrative_embedding, life_story, c1_empty_story_head_zero,
            peak_narrative, peak_reward, max_episodes, accumulated_events,
            last_update_cycle, update_interval, ema_alpha, d_model } = self.values;
        self.target.narrative_embedding = narrative_embedding;
        self.target.life_story = life_story;
        self.target.c1_empty_story_head_zero = c1_empty_story_head_zero;
        self.target.peak_narrative = peak_narrative;
        self.target.peak_reward = peak_reward;
        self.target.max_episodes = max_episodes;
        self.target.accumulated_events = accumulated_events;
        self.target.last_update_cycle = last_update_cycle;
        self.target.update_interval = update_interval;
        self.target.ema_alpha = ema_alpha;
        self.target.d_model = d_model;
        self.baseline.matches(self.target)
    }
}

#[cfg(test)]
mod tests;
