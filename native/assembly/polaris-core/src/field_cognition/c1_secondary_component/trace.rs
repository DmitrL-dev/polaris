//! Prepared NOT_RUN: bounded byte replay, not an independent physics oracle.
//! Sequential probe streams are supported in their recorded order. Interleaved
//! streams are refused rather than sorted into an invented execution order.
use super::Check;
use rand::{rngs::StdRng, RngCore, SeedableRng};

const HEADER: usize = 111;
const EVENT: usize = 105;
const MAX_EVENTS: usize = 26_064;
const CELLS: usize = 64;
const SEED_ADVANCE: u64 = 0x9E3779B97F4A7C15;
const PROBE_SEED: u64 = 0xC0DE0000;

#[derive(Clone, Debug)]
pub(super) struct Context {
    pub cycle: u64,
    pub gain_bits: u32,
    pub ticks: u64,
    pub shadow_seed: u64,
    pub before_bits: u32,
    pub after_bits: u32,
    pub applied: bool,
    pub budget: usize,
    pub event_storage_bytes: usize,
}

fn need(value: bool, message: &str) -> Check<()> {
    if value { Ok(()) } else { Err(format!("trace: {message}")) }
}

struct Reader<'a> { bytes: &'a [u8], at: usize }
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, at: 0 } }
    fn take(&mut self, len: usize) -> Check<&'a [u8]> {
        let end = self.at.checked_add(len).ok_or("trace: byte offset overflow")?;
        let value = self.bytes.get(self.at..end).ok_or("trace: truncated bytes")?;
        self.at = end;
        Ok(value)
    }
    fn byte(&mut self) -> Check<u8> {
        self.take(1)?.first().copied().ok_or_else(|| "trace: missing byte".into())
    }
    fn word(&mut self) -> Check<u64> {
        let mut value = [0; 8];
        value.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(value))
    }
    fn size(&mut self) -> Check<usize> {
        usize::try_from(self.word()?).map_err(|_| "trace: usize conversion".into())
    }
}

struct Header {
    cycle: u64, height: u64, width: u64, channels: u64, budget: usize,
    mutex: u8, phase: u8, fault: u8, streams: [u8; 33], probes: u64,
    owner: u8, epsilon: u8, evaluation: u8, len: usize, cap: usize,
}
fn header(bytes: &[u8]) -> Check<Header> {
    let max = MAX_EVENTS.checked_mul(EVENT).and_then(|v| v.checked_add(HEADER))
        .ok_or("trace: wire bound overflow")?;
    need(bytes.len() >= HEADER && bytes.len() <= max, "secondary wire bound")?;
    let mut r = Reader::new(bytes);
    need(r.take(8)? == b"C1SCR001", "secondary magic")?;
    let cycle = r.word()?;
    let height = r.word()?;
    let width = r.word()?;
    let channels = r.word()?;
    let budget = r.size()?;
    let mutex = r.byte()?;
    let phase = r.byte()?;
    let fault = r.byte()?;
    let mut streams = [0; 33];
    streams.copy_from_slice(r.take(33)?);
    let probes = r.word()?;
    let owner = r.byte()?;
    let epsilon = r.byte()?;
    let evaluation = r.byte()?;
    let len = r.size()?;
    let cap = r.size()?;
    need(r.at == HEADER && len <= MAX_EVENTS && len <= cap && cap != 0,
        "secondary length/capacity")?;
    let exact = len.checked_mul(EVENT).and_then(|v| v.checked_add(HEADER))
        .ok_or("trace: secondary size overflow")?;
    need(bytes.len() == exact, "secondary trailing or missing bytes")?;
    Ok(Header { cycle, height, width, channels, budget, mutex, phase, fault,
        streams, probes, owner, epsilon, evaluation, len, cap })
}

struct Event { ordinal: u64, tag: u8, words: [u64; 12] }
impl Event {
    fn word(&self, index: usize) -> Check<u64> {
        self.words.get(index).copied().ok_or_else(|| "trace: event field index".into())
    }
}
fn event(bytes: &[u8], index: usize) -> Check<Event> {
    let start = index.checked_mul(EVENT).and_then(|v| v.checked_add(HEADER))
        .ok_or("trace: event offset overflow")?;
    let end = start.checked_add(EVENT).ok_or("trace: event end overflow")?;
    let mut r = Reader::new(bytes.get(start..end).ok_or("trace: missing event")?);
    let ordinal = r.word()?;
    let tag = r.byte()?;
    let mut words = [0; 12];
    for value in &mut words { *value = r.word()?; }
    Ok(Event { ordinal, tag, words })
}
fn arity(tag: u8) -> Check<usize> {
    match tag {
        1 => Ok(4), 2 => Ok(3), 3 => Ok(2), 4 => Ok(0), 5 => Ok(3),
        6 => Ok(4), 7 => Ok(1), 8 => Ok(2), 9 => Ok(8), 10 => Ok(1),
        11 => Ok(2), 12 => Ok(1), 13 => Ok(6), 14 | 15 => Ok(3),
        16 => Ok(3), 17 => Ok(2), 18 => Ok(1), 19 | 21 => Ok(5),
        20 => Ok(7), 22 => Ok(1), _ => Err(format!("trace: unknown event tag {tag}")),
    }
}
fn framing(bytes: &[u8], h: &Header) -> Check<()> {
    for index in 0..h.len {
        let e = event(bytes, index)?;
        need(e.ordinal == index as u64, "event ordinal")?;
        let used = arity(e.tag)?;
        need(e.words.iter().skip(used).all(|v| *v == 0), "nonzero event tail")?;
    }
    Ok(())
}
struct Events<'a> { bytes: &'a [u8], len: usize, next: usize }
impl Events<'_> {
    fn peek(&self) -> Check<Event> {
        need(self.next < self.len, "unexpected end of event stream")?;
        event(self.bytes, self.next)
    }
    fn expect(&mut self, tag: u8, values: &[u64]) -> Check<()> {
        let e = self.peek()?;
        need(e.tag == tag, &format!("event {} expected tag {tag}, got {} (interleaving unsupported)",
            self.next, e.tag))?;
        need(values.len() == arity(tag)?, "checker event arity")?;
        need(e.words.iter().take(values.len()).copied().eq(values.iter().copied()),
            &format!("event {} tag {tag} fields", self.next))?;
        self.next = self.next.checked_add(1).ok_or("trace: event cursor overflow")?;
        Ok(())
    }
}

fn bits(word: u32) -> u32 {
    ((word >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32)).to_bits()
}

fn primary(bytes: &[u8], seed: u64, segments: usize, per: usize) -> Check<usize> {
    need(bytes.len() <= 24 + 64 * 24 * 48, "primary wire bound")?;
    let mut r = Reader::new(bytes);
    need(r.take(8)? == b"C1NPR001", "primary magic")?;
    need(r.word()? == seed, "primary seed")?;
    let count = r.size()?;
    let exact = count.checked_mul(48).and_then(|v| v.checked_add(24))
        .ok_or("trace: primary length overflow")?;
    need(count > 0 && count <= CELLS * 24 && bytes.len() == exact, "primary length")?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut consumed = 0usize;
    for segment in 0..segments {
        let mut used = 0usize;
        while consumed < count {
            let mut peek = Reader { bytes: r.bytes, at: r.at };
            let micro = peek.word()?;
            let recorded_segment = peek.word()?;
            if recorded_segment != segment as u64 { break; }
            need(micro == 0 && used < CELLS * per, "primary micro/step bound")?;
            need(r.word()? == 0 && r.word()? == segment as u64, "primary segment")?;
            need(r.word()? == (used / CELLS) as u64 && r.word()? == (used % CELLS) as u64,
                "primary local step/cell")?;
            let word = rng.next_u32();
            need(r.word()? == u64::from(word), "primary independent RNG word")?;
            need(r.word()? == u64::from(bits(word)), "primary f32 bits")?;
            used += 1;
            consumed += 1;
        }
        need(used != 0 && used % CELLS == 0, "primary nonempty whole-cell segment")?;
    }
    need(consumed == count && r.at == bytes.len(), "primary extra segment/record")?;
    Ok(count)
}

fn settle(events: &mut Events<'_>, rng: &mut StdRng, slot: u64,
    segment: usize, max_steps: usize) -> Check<()> {
    events.expect(19, &[slot, 0, segment as u64, max_steps as u64, CELLS as u64])?;
    let max = CELLS.checked_mul(max_steps).ok_or("trace: settle draw overflow")?;
    let mut used = 0usize;
    while events.peek()?.tag == 20 {
        need(used < max, "settle draw bound")?;
        let word = rng.next_u32();
        events.expect(20, &[slot, 0, segment as u64, (used / CELLS) as u64,
            (used % CELLS) as u64, u64::from(word), u64::from(bits(word))])?;
        used += 1;
    }
    need(used != 0 && used % CELLS == 0, "settle nonempty whole-cell steps")?;
    events.expect(21, &[slot, 0, segment as u64, (used / CELLS) as u64, used as u64])
}

// Returns the terminal stream byte and this clone's post-refresh seed. Native
// ticks saturate; only a due refresh advances the seed with wrapping arithmetic.
fn shadow(events: &mut Events<'_>, slot: usize, role: u64, index: u64,
    ticks: u64, seed: u64) -> Check<(u8, u64)> {
    events.expect(13, &[slot as u64, 1, role, index, 1, ticks])?;
    let next_ticks = ticks.saturating_add(1);
    events.expect(14, &[slot as u64, next_ticks, 200])?;
    let due = next_ticks == 1 || next_ticks % 200 == 0;
    if !due {
        events.expect(17, &[slot as u64, 2])?;
        return Ok((3, seed));
    }
    events.expect(15, &[slot as u64, 1024, 0])?;
    let derived = seed ^ (8_u64 << 32) ^ (8_u64 << 16) ^ 16;
    events.expect(16, &[slot as u64, derived, 1])?;
    let mut rng = StdRng::seed_from_u64(derived);
    settle(events, &mut rng, slot as u64, 0, 1)?;
    events.expect(18, &[slot as u64])?;
    Ok((2, seed.wrapping_add(SEED_ADVANCE)))
}

/// Prepared NOT_RUN. Replays declared byte grammar and RNG consumption only;
/// recorded convergence counts and score bits are not a physics oracle.
pub(super) fn verify(secondary: &[u8], primary_bytes: &[u8], context: &Context) -> Check<usize> {
    need(context.cycle == 94 || context.cycle == 95, "context cycle")?;
    let (segments, per) = if context.gain_bits == 0.0_f32.to_bits() { (1, 24) }
        else if context.gain_bits == 0.35_f32.to_bits() { (5, 4) }
        else { return Err("trace: unsupported context gain".into()); };
    need(context.budget <= 500_000_000 && context.event_storage_bytes != 0,
        "context event budget/storage")?;
    let h = header(secondary)?;
    need(h.cycle == context.cycle && h.height == 8 && h.width == 8 && h.channels == 16,
        "secondary cycle/geometry")?;
    need(h.budget == context.budget, "secondary exact budget")?;
    let reserved = h.cap.checked_mul(context.event_storage_bytes)
        .ok_or("trace: event storage multiplication overflow")?;
    need(reserved <= context.budget, "secondary reserved event storage")?;
    need(h.mutex == 0 && h.phase == 8 && h.fault == 0 && h.probes == 8
        && h.owner == 0 && h.epsilon == 1 && h.evaluation == 4,
        "secondary terminal control header")?;
    framing(secondary, &h)?;
    let seed = if context.cycle == 94 { 0xC1 } else { 0xC2 };
    let primary_count = primary(primary_bytes, seed, segments, per)?;
    let mut e = Events { bytes: secondary, len: h.len, next: 0 };
    let mut streams = [0_u8; 33];
    e.expect(1, &[context.cycle, 8, 8, 16])?;
    e.expect(2, &[24, u64::from(context.gain_bits), 1])?;
    e.expect(3, &[0, primary_count as u64])?;
    let (terminal, probe_shadow_seed) = shadow(&mut e, 16, 0, 0,
        context.ticks, context.shadow_seed)?;
    *streams.get_mut(16).ok_or("trace: primary shadow slot")? = terminal;
    e.expect(4, &[])?;
    e.expect(5, &[1, 0, 8])?;
    e.expect(6, &[8, 0, u64::from(0.05_f32.to_bits()), u64::from(1.0_f32.to_bits())])?;
    e.expect(7, &[u64::from(0.001_f32.to_bits())])?;
    for (role, offset, score) in [(1_u64, 0_usize, context.before_bits),
        (2_u64, 8_usize, context.after_bits)] {
        e.expect(8, &[role, 8])?;
        let mut seen = [false; 8];
        for _ in 0..8 {
            let open = e.peek()?;
            need(open.tag == 9, "probe begin required; interleaving unsupported")?;
            let id = open.word(3)?.checked_sub(1).ok_or("trace: zero probe ID")?;
            let id = usize::try_from(id).map_err(|_| "trace: probe ID conversion")?;
            let seen_slot = seen.get_mut(id).ok_or("trace: probe ID range")?;
            need(!*seen_slot, "duplicate probe ID")?;
            *seen_slot = true;
            let slot = offset.checked_add(id).ok_or("trace: probe slot overflow")?;
            e.expect(9, &[slot as u64, 0, role, (id + 1) as u64, PROBE_SEED,
                24, u64::from(context.gain_bits), 1])?;
            let mut rng = StdRng::seed_from_u64(PROBE_SEED);
            for segment in 0..segments { settle(&mut e, &mut rng, slot as u64, segment, per)?; }
            let shadow_slot = 17usize.checked_add(slot).ok_or("trace: shadow slot overflow")?;
            let (terminal, _) = shadow(&mut e, shadow_slot, role, (id + 1) as u64,
                context.ticks.saturating_add(1), probe_shadow_seed)?;
            *streams.get_mut(shadow_slot).ok_or("trace: probe shadow slot range")? = terminal;
            e.expect(10, &[slot as u64])?;
            *streams.get_mut(slot).ok_or("trace: probe stream slot range")? = 2;
        }
        need(seen.iter().all(|v| *v), "missing probe ID")?;
        e.expect(11, &[role, u64::from(score)])?;
    }
    e.expect(12, &[u64::from(context.applied)])?;
    e.expect(22, &[context.cycle])?;
    need(e.next == h.len, "extra events after cycle finish")?;
    need(h.streams == streams, "terminal stream bytes disagree with replay")?;
    Ok(h.len)
}

fn write_word(bytes: &mut [u8], at: usize, word: u64) -> Check<()> {
    let end = at.checked_add(8).ok_or("trace corruption: offset overflow")?;
    bytes.get_mut(at..end).ok_or("trace corruption: missing word")?
        .copy_from_slice(&word.to_le_bytes());
    Ok(())
}
fn event_start(index: usize) -> Check<usize> {
    index.checked_mul(EVENT).and_then(|v| v.checked_add(HEADER))
        .ok_or_else(|| "trace corruption: event offset overflow".into())
}
fn word_start(index: usize, field: usize) -> Check<usize> {
    need(field < 12, "corruption field range")?;
    field.checked_mul(8).and_then(|v| v.checked_add(9))
        .and_then(|v| event_start(index).ok().and_then(|start| start.checked_add(v)))
        .ok_or_else(|| "trace corruption: field offset overflow".into())
}

/// Prepared NOT_RUN. Exactly three owned trace copies; framing stays valid.
/// Their rejection must come from grammar/ID/RNG replay, not length/ordinals.
pub(super) fn corruptions(bytes: &[u8]) -> Check<Vec<(&'static str, Vec<u8>)>> {
    let h = header(bytes)?;
    framing(bytes, &h)?;
    let mut first_probe: Option<(usize, u64, u64)> = None;
    let mut duplicate: Option<(usize, u64, u64)> = None;
    let mut draw: Option<(usize, u32)> = None;
    for index in 0..h.len {
        let e = event(bytes, index)?;
        if e.tag == 9 {
            match first_probe {
                None => { first_probe = Some((index, e.word(2)?, e.word(3)?)); }
                Some((_, role, id)) if duplicate.is_none() && e.word(2)? == role
                    && e.word(3)? != id => { duplicate = Some((index, role, id)); }
                _ => {}
            }
        }
        if e.tag == 20 && draw.is_none() {
            let word = u32::try_from(e.word(5)?).map_err(|_| "trace corruption: draw u32")?;
            need(e.word(6)? == u64::from(bits(word)), "corruption input draw bits")?;
            draw = Some((index, word));
        }
    }
    let (removed_index, _, _) = first_probe.ok_or("trace corruption: no tag 9")?;
    let (duplicate_index, role, id) = duplicate.ok_or("trace corruption: no distinct second probe")?;
    need((role == 1 || role == 2) && (1..=8).contains(&id), "corruption probe range")?;
    let (draw_index, old_word) = draw.ok_or("trace corruption: no tag 20")?;
    let mut removed = bytes.to_vec();
    let start = event_start(removed_index)?;
    let end = start.checked_add(EVENT).ok_or("trace corruption: remove end overflow")?;
    need(end <= removed.len(), "corruption removal bounds")?;
    removed.drain(start..end);
    let new_len = h.len.checked_sub(1).ok_or("trace corruption: empty trace")?;
    write_word(&mut removed, 95, new_len as u64)?;
    for index in removed_index..new_len {
        write_word(&mut removed, event_start(index)?, index as u64)?;
    }
    let mut repeated = bytes.to_vec();
    let slot = if role == 1 { id - 1 } else { 8 + id - 1 };
    write_word(&mut repeated, word_start(duplicate_index, 0)?, slot)?;
    write_word(&mut repeated, word_start(duplicate_index, 3)?, id)?;
    let mut wrong_word = bytes.to_vec();
    let new_word = old_word ^ 1; // discarded low bit: float remains bit-for-bit equal.
    write_word(&mut wrong_word, word_start(draw_index, 5)?, u64::from(new_word))?;
    write_word(&mut wrong_word, word_start(draw_index, 6)?, u64::from(bits(new_word)))?;
    Ok(vec![("missing_probe_begin", removed), ("duplicate_probe_id", repeated),
        ("rng_word_with_consistent_float", wrong_word)])
}
