use super::{add, allocation, exact_vec, head, maps, C1HypothalamusFault, Drive,
    DriveIntensity, Hypothalamus, Niche, Result, Structure, LIMIT};
use std::collections::VecDeque;

pub(super) fn drive_tag(value: &Drive) -> u8 {
    match value { Drive::Hunger => 0, Drive::Curiosity => 1, Drive::Mastery => 2,
        Drive::Affiliation => 3, Drive::Reproduction => 4, Drive::Sleep => 5,
        Drive::Substrate => 6, Drive::Reflection => 7 }
}
pub(super) fn drive(value: u8) -> Result<Drive> {
    match value { 0 => Ok(Drive::Hunger), 1 => Ok(Drive::Curiosity), 2 => Ok(Drive::Mastery),
        3 => Ok(Drive::Affiliation), 4 => Ok(Drive::Reproduction), 5 => Ok(Drive::Sleep),
        6 => Ok(Drive::Substrate), 7 => Ok(Drive::Reflection), _ => Err(C1HypothalamusFault::Values) }
}
fn niche_tag(value: &Niche) -> u8 {
    match value { Niche::Generalist => 0, Niche::Specialist => 1, Niche::Explorer => 2,
        Niche::Engineer => 3, Niche::Breeder => 4 }
}
pub(super) fn niche(value: u8) -> Result<Niche> {
    match value { 0 => Ok(Niche::Generalist), 1 => Ok(Niche::Specialist), 2 => Ok(Niche::Explorer),
        3 => Ok(Niche::Engineer), 4 => Ok(Niche::Breeder), _ => Err(C1HypothalamusFault::Values) }
}
pub(super) struct State {
    pub(super) niche: u8,
    pub(super) baseline: [u32; 8],
    pub(super) last_intensities: Vec<DriveIntensity>,
    pub(super) dominant: u8,
    pub(super) history: VecDeque<(usize, String)>,
    pub(super) total_cycles: usize,
    pub(super) dominance_counts: [usize; 8],
    pub(super) hormone_gain: u32,
    pub(super) max_history: usize,
    pub(super) deficit: [u32; 8],
    pub(super) history_origin: Option<usize>,
}
pub(super) struct View<'a> {
    niche: u8,
    baseline: [u32; 8],
    last_intensities: &'a Vec<DriveIntensity>,
    dominant: u8,
    history: &'a VecDeque<(usize, String)>,
    total_cycles: usize,
    dominance_counts: [usize; 8],
    hormone_gain: u32,
    max_history: usize,
    deficit: [u32; 8],
    history_origin: Option<usize>,
}
pub(super) fn view(live: &Hypothalamus) -> Result<View<'_>> {
    let Hypothalamus { niche, baseline: _, last_intensities, dominant, history, total_cycles,
        dominance_counts: _, hormone_gain, max_history, deficit: _, c1_control } = live;
    let (baseline, dominance_counts, deficit) = maps::values(live)?;
    Ok(View { niche: niche_tag(niche), baseline, last_intensities, dominant: drive_tag(dominant),
        history, total_cycles: *total_cycles, dominance_counts, hormone_gain: hormone_gain.to_bits(),
        max_history: *max_history, deficit, history_origin: c1_control.history_origin })
}
impl State {
    pub(super) fn view(&self) -> View<'_> {
        let Self { niche, baseline, last_intensities, dominant, history, total_cycles,
            dominance_counts, hormone_gain, max_history, deficit, history_origin } = self;
        View { niche: *niche, baseline: *baseline, last_intensities, dominant: *dominant,
            history, total_cycles: *total_cycles, dominance_counts: *dominance_counts,
            hormone_gain: *hormone_gain, max_history: *max_history, deficit: *deficit, history_origin: *history_origin }
    }
}
pub(super) enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
pub(super) struct Wire<'a> { pub(super) mode: Mode<'a>, pub(super) position: usize }
impl Wire<'_> {
    pub(super) fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end).ok_or(C1HypothalamusFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => if input.get(self.position..end) != Some(bytes) { return Err(C1HypothalamusFault::Image); },
        }
        self.position = end; Ok(())
    }
    pub(super) fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1HypothalamusFault::Overflow)?.to_le_bytes())
    }
    fn string(&mut self, value: &String) -> Result<()> {
        self.word(value.len())?; self.word(value.capacity())?; self.put(value.as_bytes())
    }
    pub(super) fn finish(self) -> Result<usize> {
        let length = match self.mode { Mode::Count => self.position, Mode::Write(out) => out.len(), Mode::Compare(input) => input.len() };
        if self.position != length { return Err(C1HypothalamusFault::Image); }
        Ok(length)
    }
}
pub(super) fn encode(source: &View<'_>, structure: &Structure, mode: Mode<'_>) -> Result<usize> {
    let mut out = Wire { mode, position: 0 };
    out.put(b"C1HYP001")?; out.word(64)?; out.word(11)?;
    out.put(&[source.niche])?;
    for bits in source.baseline { out.put(&bits.to_le_bytes())?; }
    out.word(source.last_intensities.len())?; out.word(source.last_intensities.capacity())?;
    for value in source.last_intensities {
        let DriveIntensity { drive, intensity, reason } = value;
        out.put(&[drive_tag(drive)])?; out.put(&intensity.to_bits().to_le_bytes())?; out.string(reason)?;
    }
    out.put(&[source.dominant])?;
    out.word(source.history.len())?; out.word(source.history.capacity())?;
    out.word(head(source.history, source.history_origin)?)?;
    let (first, second) = source.history.as_slices(); out.word(first.len())?; out.word(second.len())?;
    for (cycle, name) in source.history { out.word(*cycle)?; out.string(name)?; }
    out.word(source.total_cycles)?;
    for count in source.dominance_counts { out.word(count)?; }
    out.put(&source.hormone_gain.to_le_bytes())?; out.word(source.max_history)?;
    for bits in source.deficit { out.put(&bits.to_le_bytes())?; }
    // Control is a normalized sealed image, owner/slot identities are a separate
    // lane. Live readback checks the actual phase/owner/retained witness first.
    out.put(&[1])?;
    match source.history_origin { None => out.put(&[0])?, Some(h) => { out.put(&[1])?; out.word(h)?; } }
    maps::encode(structure, &mut out)?;
    out.finish()
}
pub(super) fn heap(source: &View<'_>) -> Result<usize> {
    let mut bytes = allocation::<DriveIntensity>(source.last_intensities.capacity())?;
    bytes = add(bytes, allocation::<(usize, String)>(source.history.capacity())?)?;
    for value in source.last_intensities { bytes = add(bytes, value.reason.capacity())?; }
    for (_, name) in source.history { bytes = add(bytes, name.capacity())?; }
    Ok(bytes)
}
fn copy_string(source: &String) -> Result<String> {
    let mut value = String::new();
    value.try_reserve_exact(source.capacity()).map_err(|_| C1HypothalamusFault::Allocation)?;
    if value.capacity() != source.capacity() { return Err(C1HypothalamusFault::Capacity); }
    value.push_str(source);
    Ok(value)
}
pub(super) fn copy_state(source: View<'_>, grant: usize) -> Result<State> {
    if grant > LIMIT || heap(&source)? > grant { return Err(C1HypothalamusFault::Grant); }
    let original_head = head(source.history, source.history_origin)?;
    let mut last_intensities = exact_vec::<DriveIntensity>(source.last_intensities.capacity())?;
    for value in source.last_intensities {
        last_intensities.push(DriveIntensity { drive: drive(drive_tag(&value.drive))?,
            intensity: f32::from_bits(value.intensity.to_bits()), reason: copy_string(&value.reason)? });
    }
    let mut history = VecDeque::new();
    history.try_reserve_exact(source.history.capacity()).map_err(|_| C1HypothalamusFault::Allocation)?;
    if history.capacity() != source.history.capacity() { return Err(C1HypothalamusFault::Capacity); }
    // Concrete non-ZST dummy, no String allocation. This preserves a known
    // nonzero head even when the saved queue is empty (including max_history=0).
    for _ in 0..original_head { history.push_back((0, String::new())); history.pop_front(); }
    for (cycle, name) in source.history { history.push_back((*cycle, copy_string(name)?)); }
    let out = State { niche: source.niche, baseline: source.baseline, last_intensities,
        dominant: source.dominant, history, total_cycles: source.total_cycles,
        dominance_counts: source.dominance_counts, hormone_gain: source.hormone_gain,
        max_history: source.max_history, deficit: source.deficit, history_origin: source.history_origin };
    same(&source, &out.view())?;
    Ok(out)
}
fn same_string(a: &String, b: &String) -> bool { a.as_bytes() == b.as_bytes() && a.capacity() == b.capacity() }
pub(super) fn same(a: &View<'_>, b: &View<'_>) -> Result<()> {
    if a.niche != b.niche || a.baseline != b.baseline || a.dominant != b.dominant
        || a.total_cycles != b.total_cycles || a.dominance_counts != b.dominance_counts
        || a.hormone_gain != b.hormone_gain || a.max_history != b.max_history || a.deficit != b.deficit
        || a.history_origin != b.history_origin
        || a.last_intensities.len() != b.last_intensities.len() || a.last_intensities.capacity() != b.last_intensities.capacity()
        || a.history.len() != b.history.len() || a.history.capacity() != b.history.capacity()
        || head(a.history, a.history_origin)? != head(b.history, b.history_origin)?
        || a.history.as_slices().0.len() != b.history.as_slices().0.len()
        || a.history.as_slices().1.len() != b.history.as_slices().1.len() { return Err(C1HypothalamusFault::Values); }
    for (left, right) in a.last_intensities.iter().zip(b.last_intensities.iter()) {
        if drive_tag(&left.drive) != drive_tag(&right.drive) || left.intensity.to_bits() != right.intensity.to_bits()
            || !same_string(&left.reason, &right.reason) { return Err(C1HypothalamusFault::Values); }
    }
    for ((ac, an), (bc, bn)) in a.history.iter().zip(b.history.iter()) {
        if ac != bc || !same_string(an, bn) { return Err(C1HypothalamusFault::Values); }
    }
    Ok(())
}
