//! Fixed witnesses of the original tables. Hidden hasher/control bytes are not
//! observable here; privacy and writer/whole-owner closure remain obligations.
use super::{codec, C1HypothalamusFault, Drive, Hypothalamus, Result};
use std::collections::HashMap;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Entry {
    tag: usize,
    key_slot: usize,
    value_slot: usize,
    buffer: usize,
    length: usize,
    capacity: usize,
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct Table {
    slot: usize,
    hasher: usize,
    length: usize,
    capacity: usize,
    entries: [Entry; 8],
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Structure { baseline: Table, counts: Table, deficit: Table }

pub(super) fn name_tag(key: &str) -> Result<usize> {
    Drive::all().iter().position(|drive| drive.name() == key).ok_or(C1HypothalamusFault::Domain)
}
fn metadata<K, V>(map: &HashMap<K, V>) -> Result<Table> {
    if map.len() != 8 { return Err(C1HypothalamusFault::Domain); }
    Ok(Table { slot: map as *const _ as usize, hasher: map.hasher() as *const _ as usize,
        length: map.len(), capacity: map.capacity(), entries: [Entry::default(); 8] })
}
fn accept(seen: &mut u16, tag: usize) -> Result<()> {
    if tag >= 8 || *seen & (1 << tag) != 0 { return Err(C1HypothalamusFault::Domain); }
    *seen |= 1 << tag; Ok(())
}
fn string_table<V>(map: &HashMap<String, V>) -> Result<Table> {
    let mut out = metadata(map)?;
    let mut seen = 0;
    for (index, (key, value)) in map.iter().enumerate() {
        let tag = name_tag(key)?; accept(&mut seen, tag)?;
        let slot = out.entries.get_mut(index).ok_or(C1HypothalamusFault::Domain)?;
        *slot = Entry { tag, key_slot: key as *const _ as usize, value_slot: value as *const _ as usize,
            buffer: key.as_ptr() as usize, length: key.len(), capacity: key.capacity() };
    }
    if seen != 255 { return Err(C1HypothalamusFault::Domain); }
    Ok(out)
}
pub(super) fn structure(live: &Hypothalamus) -> Result<Structure> {
    let mut baseline = metadata(&live.baseline)?;
    let mut seen = 0;
    for (index, (key, value)) in live.baseline.iter().enumerate() {
        let tag = usize::from(codec::drive_tag(key)); accept(&mut seen, tag)?;
        let slot = baseline.entries.get_mut(index).ok_or(C1HypothalamusFault::Domain)?;
        *slot = Entry { tag, key_slot: key as *const _ as usize,
            value_slot: value as *const _ as usize, buffer: 0, length: 0, capacity: 0 };
    }
    if seen != 255 { return Err(C1HypothalamusFault::Domain); }
    Ok(Structure { baseline, counts: string_table(&live.dominance_counts)?, deficit: string_table(&live.deficit)? })
}
pub(super) fn values(live: &Hypothalamus) -> Result<([u32; 8], [usize; 8], [u32; 8])> {
    if live.baseline.len() != 8 || live.dominance_counts.len() != 8 || live.deficit.len() != 8 {
        return Err(C1HypothalamusFault::Domain);
    }
    let mut baseline = [0; 8]; let mut counts = [0; 8]; let mut deficit = [0; 8];
    let mut seen = 0;
    for (key, value) in &live.baseline {
        let tag = usize::from(codec::drive_tag(key)); accept(&mut seen, tag)?;
        baseline[tag] = value.to_bits();
    }
    if seen != 255 { return Err(C1HypothalamusFault::Domain); }
    seen = 0;
    for (key, value) in &live.dominance_counts {
        let tag = name_tag(key)?; accept(&mut seen, tag)?; counts[tag] = *value;
    }
    if seen != 255 { return Err(C1HypothalamusFault::Domain); }
    seen = 0;
    for (key, value) in &live.deficit {
        let tag = name_tag(key)?; accept(&mut seen, tag)?; deficit[tag] = value.to_bits();
    }
    if seen != 255 { return Err(C1HypothalamusFault::Domain); }
    Ok((baseline, counts, deficit))
}
pub(super) fn encode(source: &Structure, out: &mut codec::Wire<'_>) -> Result<()> {
    for (kind, table) in [&source.baseline, &source.counts, &source.deficit].iter().enumerate() {
        out.word(table.length)?; out.word(table.capacity)?;
        for entry in &table.entries {
            out.word(entry.tag)?;
            if kind != 0 {
                // Domain validated original String bytes equal this exact name.
                let key = codec::drive(u8::try_from(entry.tag).map_err(|_| C1HypothalamusFault::Domain)?)?;
                out.word(entry.length)?; out.word(entry.capacity)?; out.put(key.name().as_bytes())?;
            }
        }
    }
    Ok(())
}
pub(super) fn identities(owner: usize, source: &Structure, out: &mut [usize]) -> Result<()> {
    if out.len() != 71 { return Err(C1HypothalamusFault::Image); }
    let mut position = 0;
    let mut put = |value| -> Result<()> {
        *out.get_mut(position).ok_or(C1HypothalamusFault::Image)? = value;
        position += 1; Ok(())
    };
    put(owner)?;
    for (kind, table) in [&source.baseline, &source.counts, &source.deficit].iter().enumerate() {
        put(table.slot)?; put(table.hasher)?;
        for entry in &table.entries {
            put(entry.key_slot)?; put(entry.value_slot)?;
            if kind != 0 { put(entry.buffer)?; }
        }
    }
    if position != out.len() { return Err(C1HypothalamusFault::Image); }
    Ok(())
}

pub(super) struct Targets<'a> {
    baseline: [&'a mut f32; 8],
    counts: [&'a mut usize; 8],
    deficit: [&'a mut f32; 8],
}
fn bind<'a, K, V>(map: &'a mut HashMap<K, V>, tag: impl Fn(&K) -> Result<usize>) -> Result<[&'a mut V; 8]> {
    if map.len() != 8 { return Err(C1HypothalamusFault::Domain); }
    let mut slots: [Option<&'a mut V>; 8] = std::array::from_fn(|_| None);
    for (key, value) in map.iter_mut() {
        let slot = slots.get_mut(tag(key)?).ok_or(C1HypothalamusFault::Domain)?;
        if slot.is_some() { return Err(C1HypothalamusFault::Domain); }
        *slot = Some(value);
    }
    let [a, b, c, d, e, f, g, h] = slots;
    let missing = C1HypothalamusFault::Domain;
    Ok([a.ok_or(missing)?, b.ok_or(missing)?, c.ok_or(missing)?, d.ok_or(missing)?,
        e.ok_or(missing)?, f.ok_or(missing)?, g.ok_or(missing)?, h.ok_or(missing)?])
}
pub(super) fn bind_values<'a>(baseline: &'a mut HashMap<Drive, f32>,
    counts: &'a mut HashMap<String, usize>, deficit: &'a mut HashMap<String, f32>) -> Result<Targets<'a>>
{
    Ok(Targets { baseline: bind(baseline, |d| Ok(usize::from(codec::drive_tag(d))))?,
        counts: bind(counts, |key| name_tag(key))?, deficit: bind(deficit, |key| name_tag(key))? })
}
impl Targets<'_> {
    pub(super) fn write(self, baseline: [u32; 8], counts: [usize; 8], deficit: [u32; 8]) {
        for (target, bits) in self.baseline.into_iter().zip(baseline) { *target = f32::from_bits(bits); }
        for (target, value) in self.counts.into_iter().zip(counts) { *target = value; }
        for (target, bits) in self.deficit.into_iter().zip(deficit) { *target = f32::from_bits(bits); }
    }
}
