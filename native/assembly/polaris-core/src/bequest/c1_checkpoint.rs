//! Retained Bequest source proposal. No native/type/runtime qualification.
//! Original map/key storage is retained; no portable pointer authority is claimed.
use super::{Bequest, Beloved, Bond, BondKind, Hearth, BeautyDetector, Play, MortalityPeace};
use std::mem::size_of;
const LIMIT: usize = 200_000_000;
type Result<T> = std::result::Result<T,C1BequestFault>;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum C1BequestFault {
    Platform, Cycle, Owner, Seal, AlreadySealed, Structure, NewKey,
    Overflow, Grant, Allocation, Capacity, Image, Values,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Phase { Unbound, Sealed, Violated }
#[derive(Debug)]
pub(super) struct C1BelovedControl {
    phase: Phase,
    owner: usize,
    len: usize,
}
impl Default for C1BelovedControl { fn default()->Self { Self{phase:Phase::Unbound,owner:0,len:0} } }
impl Clone for C1BelovedControl { fn clone(&self)->Self { Self::default() } }
impl Beloved {
    fn c1_check(&self)->Result<()> {
        match self.c1_control.phase {
            Phase::Unbound if self.c1_control.owner==0 && self.c1_control.len==0 => Ok(()),
            Phase::Sealed if self.c1_control.owner==self as *const Self as usize
                && self.c1_control.len==self.bonds.len() => Ok(()),
            _ => Err(C1BequestFault::Seal),
        }
    }
    pub(super) fn c1_before_write(&mut self,new_name:Option<&str>) {
        let result=self.c1_check().and_then(|()| {
            if self.c1_control.phase==Phase::Sealed && new_name.map_or(false,|key| !self.bonds.contains_key(key)) {
                Err(C1BequestFault::NewKey)
            } else { Ok(()) }
        });
        if let Err(fault)=result {
            self.c1_control.phase=Phase::Violated;
            panic!("C1 Bequest writer refused before mutation: {:?}",fault);
        }
    }
}
fn platform()->Result<()> { if cfg!(all(target_arch="aarch64",target_pointer_width="64")){Ok(())}else{Err(C1BequestFault::Platform)} }
fn add(a:usize,b:usize)->Result<usize>{a.checked_add(b).filter(|v|*v<=LIMIT).ok_or(C1BequestFault::Overflow)}
fn allocation<T>(n:usize)->Result<usize>{n.checked_mul(size_of::<T>()).filter(|v|*v<=LIMIT).ok_or(C1BequestFault::Overflow)}
fn exact<T>(n:usize)->Result<Vec<T>> {
    allocation::<T>(n)?;
    let mut v=Vec::new();
    v.try_reserve_exact(n).map_err(|_|C1BequestFault::Allocation)?;
    if v.capacity()!=n{return Err(C1BequestFault::Capacity)} Ok(v)
}
#[derive(Clone,Copy,PartialEq,Eq)]
struct RootScalars {
    warmth:u64, care:u64, warming:Option<usize>, beauty:u64, beauty_cycle:Option<usize>, ema:u32,
    play:u64, play_cycle:Option<usize>, close_calls:u64, peace:u32, danger:bool,
}
impl RootScalars {
    fn read(b:&Bequest)->Self {
        let Bequest { hearth, beloved, beauty, play, mortality_peace } = b;
        let Beloved { bonds: _, c1_control: _ } = beloved;
        let Hearth { warmth, care_events, last_warming_cycle } = hearth;
        let BeautyDetector { total_beauty_events, last_beauty_cycle, recent_beauty_ema } = beauty;
        let Play { total_play_events, last_play_cycle } = play;
        let MortalityPeace { close_calls_survived, peace_level, in_danger } = mortality_peace;
        Self { warmth: warmth.to_bits(), care: *care_events, warming: *last_warming_cycle,
            beauty: *total_beauty_events, beauty_cycle: *last_beauty_cycle, ema: recent_beauty_ema.to_bits(),
            play: *total_play_events, play_cycle: *last_play_cycle, close_calls: *close_calls_survived,
            peace: peace_level.to_bits(), danger: *in_danger }
    }
    fn write(self,b:&mut Bequest) {
        let Bequest { hearth, beloved, beauty, play, mortality_peace } = b;
        let Beloved { bonds: _, c1_control: _ } = beloved;
        let Hearth { warmth, care_events, last_warming_cycle } = hearth;
        let BeautyDetector { total_beauty_events, last_beauty_cycle, recent_beauty_ema } = beauty;
        let Play { total_play_events, last_play_cycle } = play;
        let MortalityPeace { close_calls_survived, peace_level, in_danger } = mortality_peace;
        *warmth = f64::from_bits(self.warmth);
        *care_events = self.care;
        *last_warming_cycle = self.warming;
        *total_beauty_events = self.beauty;
        *last_beauty_cycle = self.beauty_cycle;
        *recent_beauty_ema = f32::from_bits(self.ema);
        *total_play_events = self.play;
        *last_play_cycle = self.play_cycle;
        *close_calls_survived = self.close_calls;
        *peace_level = f32::from_bits(self.peace);
        *in_danger = self.danger;
    }
    fn encode(self,w:&mut Wire<'_>)->Result<()> {
        w.put(&self.warmth.to_le_bytes())?;
        w.put(&self.care.to_le_bytes())?;
        w.option(self.warming)?;
        w.put(&self.beauty.to_le_bytes())?;
        w.option(self.beauty_cycle)?;
        w.put(&self.ema.to_le_bytes())?;
        w.put(&self.play.to_le_bytes())?;
        w.option(self.play_cycle)?;
        w.put(&self.close_calls.to_le_bytes())?;
        w.put(&self.peace.to_le_bytes())?;
        w.put(&[u8::from(self.danger)])
    }
}
#[derive(Clone,Copy)]
struct BondRaw {
    depth: u32,
    kind: u8,
    first: usize,
    last: usize,
    count: u64,
    present: bool,
}
fn kind_tag(k: &BondKind) -> u8 {
    match k {
        BondKind::Parent => 0,
        BondKind::Sibling => 1,
        BondKind::Friend => 2,
        BondKind::Child => 3,
        BondKind::Beloved => 4,
        BondKind::Mentor => 5,
    }
}
fn decode_kind(k: u8) -> Result<BondKind> {
    Ok(match k {
        0 => BondKind::Parent,
        1 => BondKind::Sibling,
        2 => BondKind::Friend,
        3 => BondKind::Child,
        4 => BondKind::Beloved,
        5 => BondKind::Mentor,
        _ => return Err(C1BequestFault::Values),
    })
}
impl BondRaw {
    fn read(b: &Bond) -> Self {
        let Bond { depth, kind, first_met_cycle, last_interaction_cycle,
            interaction_count, still_present } = b;
        Self {
            depth: depth.to_bits(), kind: kind_tag(kind), first: *first_met_cycle,
            last: *last_interaction_cycle, count: *interaction_count,
            present: *still_present,
        }
    }
    fn decode(self) -> Result<Bond> {
        Ok(Bond {
            depth: f32::from_bits(self.depth), kind: decode_kind(self.kind)?,
            first_met_cycle: self.first, last_interaction_cycle: self.last,
            interaction_count: self.count, still_present: self.present,
        })
    }
    fn encode(self, w: &mut Wire<'_>) -> Result<()> {
        w.put(&self.depth.to_le_bytes())?;
        w.put(&[self.kind])?;
        w.word(self.first)?;
        w.word(self.last)?;
        w.put(&self.count.to_le_bytes())?;
        w.put(&[u8::from(self.present)])
    }
}
struct SavedBond {
    key: Vec<u8>,
    key_capacity: usize,
    key_slot: usize,
    value_slot: usize,
    key_buffer: usize,
    value: BondRaw,
}
struct Saved {
    scalars: RootScalars,
    bonds: Vec<SavedBond>,
}
enum Mode<'a> {
    Count,
    Write(&'a mut [u8]),
    Compare(&'a [u8]),
}
struct Wire<'a> {
    mode: Mode<'a>,
    position: usize,
}
impl Wire<'_> {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        let end = add(self.position, b.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1BequestFault::Image)?.copy_from_slice(b),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(b) {
                    return Err(C1BequestFault::Image);
                }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, n: usize) -> Result<()> {
        self.put(&u64::try_from(n).map_err(|_| C1BequestFault::Overflow)?.to_le_bytes())
    }
    fn option(&mut self, n: Option<usize>) -> Result<()> {
        match n {
            None => self.put(&[0]),
            Some(v) => {
                self.put(&[1])?;
                self.word(v)
            },
        }
    }
    fn finish(self) -> Result<usize> {
        let expected = match self.mode {
            Mode::Count => self.position,
            Mode::Write(b) => b.len(),
            Mode::Compare(b) => b.len(),
        };
        if expected != self.position {
            return Err(C1BequestFault::Image);
        }
        Ok(expected)
    }
}
fn header(w: &mut Wire<'_>, n: usize) -> Result<()> {
    w.put(b"C1BEQ001")?;
    w.word(64)?;
    w.word(5)?;
    w.word(6)?;
    w.word(n)
}
fn encode_live(b: &Bequest, mode: Mode<'_>) -> Result<usize> {
    platform()?;
    let mut w = Wire { mode, position: 0 };
    header(&mut w, b.beloved.bonds.len())?;
    RootScalars::read(b).encode(&mut w)?;
    for (k, v) in &b.beloved.bonds {
        w.word(k.len())?;
        w.word(k.capacity())?;
        w.put(k.as_bytes())?;
        BondRaw::read(v).encode(&mut w)?;
    }
    w.finish()
}
fn encode_saved(b: &Saved, mode: Mode<'_>) -> Result<usize> {
    let mut w = Wire { mode, position: 0 };
    header(&mut w, b.bonds.len())?;
    b.scalars.encode(&mut w)?;
    for row in &b.bonds {
        w.word(row.key.len())?;
        w.word(row.key_capacity)?;
        w.put(&row.key)?;
        row.value.encode(&mut w)?;
    }
    w.finish()
}
fn heap_saved(b: &Bequest, image: usize) -> Result<usize> {
    let mut n = add(allocation::<SavedBond>(b.beloved.bonds.len())?, image)?;
    for key in b.beloved.bonds.keys() {
        n = add(n, key.len())?;
    }
    Ok(n)
}
pub(crate) struct C1BequestNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}
pub(crate) fn checkpoint_needs(b: &Bequest) -> Result<C1BequestNeeds> {
    platform()?;
    b.beloved.c1_check()?;
    if b.beloved.c1_control.phase != Phase::Unbound {
        return Err(C1BequestFault::AlreadySealed);
    }
    let image_bytes = encode_live(b, Mode::Count)?;
    Ok(C1BequestNeeds { heap_request: heap_saved(b, image_bytes)?, image_bytes })
}
pub(crate) fn scratch_inline_bytes() -> Result<usize> {
    add(allocation::<RootScalars>(4)?,
        add(allocation::<BondRaw>(4)?, allocation::<Bond>(2)?)?)
}
pub(crate) struct C1BequestCheckpoint {
    owner: usize,
    beloved: usize,
    map: usize,
    saved: Saved,
    bytes: Vec<u8>,
    heap_request: usize,
}
pub(crate) struct C1StagedBequest<'a> {
    baseline: &'a C1BequestCheckpoint,
    scalars: RootScalars,
    bonds: Vec<Bond>,
    heap_request: usize,
}
pub(crate) struct C1BoundBequestRestore<'a> {
    baseline: &'a C1BequestCheckpoint,
    target: &'a mut Bequest,
    scalars: RootScalars,
    bonds: Vec<Bond>,
}
impl C1BequestCheckpoint {
    pub(crate) fn capture_at_c93(b: &mut Bequest, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1BequestFault::Cycle); }
        let needs = checkpoint_needs(b)?;
        if grant > LIMIT || needs.heap_request > grant {
            return Err(C1BequestFault::Grant);
        }
        let owner = b as *const Bequest as usize;
        let beloved = &b.beloved as *const Beloved as usize;
        let map = &b.beloved.bonds as *const _ as usize;
        let mut bonds = exact::<SavedBond>(b.beloved.bonds.len())?;
        for (k, v) in &b.beloved.bonds {
            let mut key = exact::<u8>(k.len())?;
            key.extend_from_slice(k.as_bytes());
            bonds.push(SavedBond {
                key, key_capacity: k.capacity(), key_slot: k as *const String as usize,
                value_slot: v as *const Bond as usize, key_buffer: k.as_ptr() as usize,
                value: BondRaw::read(v),
            });
        }
        let saved = Saved { scalars: RootScalars::read(b), bonds };
        let mut bytes = exact::<u8>(needs.image_bytes)?;
        bytes.resize(needs.image_bytes, 0);
        encode_live(b, Mode::Write(&mut bytes))?;
        encode_saved(&saved, Mode::Compare(&bytes))?;
        let cp = Self { owner, beloved, map, saved, bytes, heap_request: needs.heap_request };
        cp.check_structure_unsealed(b)?;
        cp.check_saved()?;
        // Last operation: all capture checks and allocations precede sealing.
        b.beloved.c1_control = C1BelovedControl {
            phase: Phase::Sealed, owner: beloved, len: b.beloved.bonds.len(),
        };
        Ok(cp)
    }
    fn check_structure_unsealed(&self, b: &Bequest) -> Result<()> {
        platform()?;
        if self.owner != b as *const Bequest as usize
            || self.beloved != &b.beloved as *const Beloved as usize
            || self.map != &b.beloved.bonds as *const _ as usize
        {
            return Err(C1BequestFault::Owner);
        }
        if b.beloved.bonds.len() != self.saved.bonds.len() {
            return Err(C1BequestFault::Structure);
        }
        for ((key, value), row) in b.beloved.bonds.iter().zip(&self.saved.bonds) {
            if key.as_bytes() != row.key.as_slice()
                || key.capacity() != row.key_capacity
                || key as *const String as usize != row.key_slot
                || value as *const Bond as usize != row.value_slot
                || key.as_ptr() as usize != row.key_buffer
            {
                return Err(C1BequestFault::Structure);
            }
        }
        Ok(())
    }
    fn check_owner(&self, b: &Bequest) -> Result<()> {
        b.beloved.c1_check()?;
        if b.beloved.c1_control.phase != Phase::Sealed {
            return Err(C1BequestFault::Seal);
        }
        self.check_structure_unsealed(b)
    }
    fn check_saved(&self) -> Result<()> {
        if self.saved.bonds.capacity() != self.saved.bonds.len()
            || self.bytes.capacity() != self.bytes.len()
        {
            return Err(C1BequestFault::Capacity);
        }
        let mut heap = add(allocation::<SavedBond>(self.saved.bonds.capacity())?, self.bytes.capacity())?;
        for row in &self.saved.bonds {
            if row.key.capacity() != row.key.len() {
                return Err(C1BequestFault::Capacity);
            }
            heap = add(heap, row.key.capacity())?;
            decode_kind(row.value.kind)?;
        }
        if heap != self.heap_request {
            return Err(C1BequestFault::Values);
        }
        encode_saved(&self.saved, Mode::Compare(&self.bytes))?;
        Ok(())
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    pub(crate) fn image_bytes(&self) -> Result<usize> {
        self.check_saved()?;
        Ok(self.bytes.len())
    }
    pub(crate) fn canonical_bytes<'o>(&self, out: &'o mut [u8]) -> Result<&'o [u8]> {
        self.check_saved()?;
        encode_saved(&self.saved, Mode::Write(out))?;
        Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, b: &Bequest) -> Result<usize> {
        self.check_owner(b)?;
        encode_live(b, Mode::Count)
    }
    pub(crate) fn current_image<'o>(&self, b: &Bequest, out: &'o mut [u8]) -> Result<&'o [u8]> {
        self.check_owner(b)?;
        encode_live(b, Mode::Write(out))?;
        Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, b: &Bequest) -> Result<usize> {
        add(32, add(self.current_image_bytes(b)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame_identity_words(&self, b: &Bequest) -> Result<usize> {
        self.check_owner(b)?;
        add(3, b.beloved.bonds.len().checked_mul(3).ok_or(C1BequestFault::Overflow)?)
    }
    pub(crate) fn current_frame<'o>(&self, b: &Bequest, out: &'o mut [u8], ids: &'o mut [usize])
        -> Result<(&'o [u8], &'o [usize])>
    {
        let now = self.current_image_bytes(b)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(now, saved)?)? || ids.len() != self.current_frame_identity_words(b)? {
            return Err(C1BequestFault::Image);
        }
        let (header, images) = out.split_at_mut(32);
        let mut w = Wire { mode: Mode::Write(header), position: 0 };
        w.put(b"C1BQFR01")?;
        w.word(self.heap_request)?;
        w.word(now)?;
        w.word(saved)?;
        w.finish()?;
        let (current, before) = images.split_at_mut(now);
        encode_live(b, Mode::Write(current))?;
        encode_saved(&self.saved, Mode::Write(before))?;
        ids[..3].copy_from_slice(&[self.owner, self.beloved, self.map]);
        for (n, row) in self.saved.bonds.iter().enumerate() {
            ids[3 + 3*n..6 + 3*n].copy_from_slice(&[row.key_slot, row.value_slot, row.key_buffer]);
        }
        Ok((out, ids))
    }
    pub(crate) fn verify_c93(&self, b: &Bequest, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1BequestFault::Cycle); }
        self.matches(b)
    }
    fn matches(&self, b: &Bequest) -> Result<()> {
        self.check_owner(b)?;
        self.check_saved()?;
        encode_live(b, Mode::Compare(&self.bytes))?;
        Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedBequest<'_>> {
        if section != self.bytes.as_slice() { return Err(C1BequestFault::Image); }
        self.check_saved()?;
        let heap = allocation::<Bond>(self.saved.bonds.len())?;
        if grant > LIMIT || heap > grant { return Err(C1BequestFault::Grant); }
        let mut bonds = exact::<Bond>(self.saved.bonds.len())?;
        for row in &self.saved.bonds {
            bonds.push(row.value.decode()?);
        }
        Ok(C1StagedBequest { baseline: self, scalars: self.saved.scalars, bonds, heap_request: heap })
    }
}
impl<'a> C1StagedBequest<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut Bequest, cycle: usize) -> Result<C1BoundBequestRestore<'a>> {
        if cycle != 95 { return Err(C1BequestFault::Cycle); }
        self.baseline.check_owner(target)?;
        self.baseline.check_saved()?;
        Ok(C1BoundBequestRestore {
            baseline: self.baseline, target, scalars: self.scalars, bonds: self.bonds,
        })
    }
}
impl C1BoundBequestRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        let Self { baseline, target, scalars, bonds } = self;
        baseline.check_owner(target)?;
        baseline.check_saved()?;
        if scalars != baseline.saved.scalars {
            return Err(C1BequestFault::Values);
        }
        if bonds.len() != baseline.saved.bonds.len() || bonds.capacity() != bonds.len() {
            return Err(C1BequestFault::Values);
        }
        for (bond, row) in bonds.iter().zip(&baseline.saved.bonds) {
            let raw = BondRaw::read(bond);
            let expected = row.value;
            if raw.depth != expected.depth || raw.kind != expected.kind
                || raw.first != expected.first || raw.last != expected.last
                || raw.count != expected.count || raw.present != expected.present
            {
                return Err(C1BequestFault::Values);
            }
        }
        // All structure/value checks precede writing. The original map/key
        // storage remains borrowed, with validated length and iteration order.
        for (slot, value) in target.beloved.bonds.values_mut().zip(bonds) {
            *slot = value;
        }
        scalars.write(target);
        baseline.matches(target)
    }
}
#[cfg(test)]
mod tests;
