//! Test-only external inputs for one historical CPU cycle.
//! Map ranks select existing entries. No key or value is imported from the target.
use serde::{Deserialize, Serialize, Serializer, ser::{Error, SerializeMap}};
use std::{cell::RefCell, collections::HashMap};

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct Tape {
    cycle: u64,
    unix: u64,
    wall: u64,
    phases: [u64; 12],
    calls: [u64; 12],
    kernels: Vec<(String,u64)>,
    order: [Vec<usize>; 7],
}

struct Active {
    input: Tape,
    portable: bool,
    canonical: bool,
    refresh_pid: Option<u32>,
    eviction: Option<usize>,
    sampled: [bool; 12],
    timestamp: bool,
    closed: bool,
    emitted: [bool; 7],
}

thread_local! {
    static CURRENT: RefCell<Option<Active>> = const { RefCell::new(None) };
}

// Cross-platform diagnostic for the small self-state inputs in the archive.
// Preserve the host path outside replay and for the native comparison arm.
pub(crate) fn self_activation(x: f32) -> f32 {
    if !CURRENT.with(|s| s.borrow().as_ref().is_some_and(|a| a.portable)) {
        return x.tanh();
    }
    assert!(x.is_finite() && x.abs() < 1.0, "unsupported activation range");
    let t = libm::expm1f(-2.0 * x.abs());
    (-t / (2.0 + t)).copysign(x)
}

fn valid_ranks(ranks: &[usize]) -> bool {
    let mut seen = vec![false; ranks.len()];
    for &i in ranks {
        if i >= seen.len() || std::mem::replace(&mut seen[i], true) { return false; }
    }
    true
}

impl Tape {
    fn validate(&self, cycle: u64) -> Result<(), &'static str> {
        if self.cycle != cycle || !self.kernels.is_empty() { return Err("unsupported cycle or kernel stream"); }
        let mut total = 0u64;
        for (&count, &elapsed) in self.calls.iter().zip(&self.phases) {
            if count > 1 || (count == 0 && elapsed != 0) { return Err("ambiguous phase"); }
            total = total.checked_add(elapsed).ok_or("timing overflow")?;
        }
        if total > self.wall { return Err("phase total exceeds cycle"); }
        if !self.order.iter().all(|r| valid_ranks(r)) { return Err("invalid map permutation"); }
        Ok(())
    }
}

pub(crate) fn run<T>(input: Tape, cycle: u64, f: impl FnOnce() -> T) -> T {
    run_with_refresh(input, cycle, None, None, f)
}

// Only a serialized sensor reading. Never query the host using this PID.
pub(crate) fn observed_pid(cycle: usize, actual: u32) -> u32 {
    CURRENT.with(|slot| {
        let mut state = slot.borrow_mut();
        let Some(active) = state.as_mut() else { return actual };
        assert_eq!(cycle as u64, active.input.cycle);
        active.refresh_pid.take().expect("missing or duplicate PID sample")
    })
}

pub(crate) fn take_eviction(cycle: usize) -> Option<usize> {
    CURRENT.with(|slot| {
        let mut state = slot.borrow_mut();
        let active = state.as_mut()?;
        assert_eq!(cycle as u64, active.input.cycle);
        active.eviction.take()
    })
}

pub(crate) fn run_with_refresh<T>(input: Tape, cycle: u64, refresh_pid: Option<u32>, eviction: Option<usize>, f: impl FnOnce() -> T) -> T {
    run_profile(input, cycle, refresh_pid, eviction, false, f)
}

// Diagnostic v1 has no per-tick input stream. Synthetic telemetry is part of
// this model only. It cannot reproduce a historical host's physical readings.
pub(crate) fn canonical_cycle<T>(cycle: u64, f: impl FnOnce() -> T) -> T {
    let tape = Tape {
        cycle, unix: 1_700_000_000 + cycle, wall: 1_000_000_000,
        phases: [0; 12], calls: [0; 12], kernels: vec![], order: Default::default(),
    };
    run_profile(tape, cycle, (cycle == 200).then_some(1), None, true, f)
}

// The original observations include successful UI emissions. The dry
// canonical forecast has no UI consumer. Outside replay the host decides.
pub(crate) fn replay_publication() -> Option<bool> {
    CURRENT.with(|slot| slot.borrow().as_ref().map(|a| !a.canonical))
}

pub(crate) fn canonical() -> bool {
    CURRENT.with(|slot| slot.borrow().as_ref().is_some_and(|a| a.canonical))
}

fn run_profile<T>(input: Tape, cycle: u64, refresh_pid: Option<u32>, eviction: Option<usize>,
                  canonical: bool, f: impl FnOnce() -> T) -> T {
    input.validate(cycle).expect("clock input");
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) { CURRENT.with(|s| { s.take(); }); }
    }
    CURRENT.with(|s| {
        assert!(s.borrow().is_none(), "nested replay");
        let portable = match std::env::var_os("DOT_BODY_MATH").as_deref() {
            None => false,
            Some(mode) if mode == "portable" => true,
            _ => panic!("unknown body math profile"),
        };
        s.replace(Some(Active { input, portable: canonical || portable, canonical, refresh_pid, eviction, sampled: [false;12], timestamp: false,
                                closed: false, emitted: [false; 7] }));
    });
    let _reset = Reset;
    let result = f();
    CURRENT.with(|s| {
        let state = s.borrow();
        let a = state.as_ref().unwrap();
        assert!(a.refresh_pid.is_none(), "unused PID sample");
        assert!(a.eviction.is_none(), "unused topic tie");
        assert!(a.timestamp && a.closed && a.emitted.iter().all(|x| *x), "incomplete replay");
    });
    result
}

fn clock(default: u64, f: impl FnOnce(&mut Active) -> u64) -> u64 {
    CURRENT.with(|s| s.borrow_mut().as_mut().map_or(default, f))
}

pub(crate) fn phase(i: usize, observed: u64) -> u64 {
    clock(observed, |a| {
        if a.canonical {
            assert!(!a.closed && !a.sampled[i], "unexpected phase {i}");
            a.input.calls[i] = 1;
            a.input.phases[i] = 1_000_000;
        }
        assert!(!a.closed && !a.sampled[i] && a.input.calls[i] == 1, "unexpected phase {i}");
        a.sampled[i] = true;
        a.input.phases[i]
    })
}

pub(crate) fn wall(cycle: u64, observed: u64) -> u64 {
    clock(observed, |a| {
        assert_eq!(cycle, a.input.cycle);
        assert!(!a.closed && a.sampled == a.input.calls.map(|n| n == 1), "missing phase or duplicate close");
        a.closed = true;
        a.input.wall
    })
}

// The identity reference uses the same recorded second as working memory.
// Reading it must not consume the independent memory-write check.
pub(crate) fn identity_time(observed: u64) -> u64 {
    clock(observed, |a| a.input.unix)
}

pub(crate) fn timestamp(cycle: u64, observed: u64) -> u64 {
    clock(observed, |a| {
        assert_eq!(cycle, a.input.cycle);
        assert!(!a.timestamp, "duplicate timestamp");
        a.timestamp = true;
        a.input.unix
    })
}

fn serialize<K: Serialize, V: Serialize, S: Serializer>(
    id: usize, map: &HashMap<K,V>, serializer: S
) -> Result<S::Ok, S::Error> {
    let order = CURRENT.with(|s| {
        let mut state = s.borrow_mut();
        let a = state.as_mut()?;
        if !a.closed { return None; }
        a.emitted[id] = true;
        Some(if a.canonical { (0..map.len()).collect() } else { a.input.order[id].clone() })
    });
    let Some(order) = order else { return map.serialize(serializer); };
    if map.len() != order.len() { return Err(S::Error::custom("map size changed")); }
    let mut entries = Vec::with_capacity(map.len());
    for (key,value) in map {
        let mut bytes = Vec::new();
        ciborium::into_writer(key, &mut bytes).map_err(S::Error::custom)?;
        entries.push((bytes, key, value));
    }
    entries.sort_unstable_by(|a,b| a.0.cmp(&b.0));
    if entries.windows(2).any(|p| p[0].0==p[1].0) { return Err(S::Error::custom("duplicate key encoding")); }
    let mut out = serializer.serialize_map(Some(entries.len()))?;
    for i in order { out.serialize_entry(entries[i].1,entries[i].2)?; }
    out.end()
}

macro_rules! map_writer {
    ($name:ident,$id:expr) => {
        pub(crate) fn $name<K: Serialize,V: Serialize,S: Serializer>(
            map:&HashMap<K,V>,s:S
        )->Result<S::Ok,S::Error>{serialize($id,map,s)}
    }
}
map_writer!(topics,0);
map_writer!(baseline,1);
map_writer!(deficit,2);
map_writer!(dominance_counts,3);
map_writer!(stats,4);
map_writer!(assignment,5);
map_writer!(winners_by_source,6);

#[test]
fn rejects_invalid_clock_inputs_and_clears_thread_state() {
    let mut t = Tape {cycle:7,unix:42,wall:11,phases:[0;12],calls:[0;12],
                      kernels:vec![],order:Default::default()};
    t.calls[2]=1; t.phases[2]=10;
    assert!(t.validate(7).is_ok());
    assert!(t.validate(6).is_err());
    assert!(std::panic::catch_unwind(||run(t.clone(),7,||wall(7,0))).is_err());
    assert_eq!(phase(2,88),88);
    t.calls[2]=2;
    assert!(t.validate(7).is_err());
    t.calls[2]=1; t.wall=9;
    assert!(t.validate(7).is_err());
    assert!(!valid_ranks(&[1,1]));
    assert!(!valid_ranks(&[2,0]));
    assert!(valid_ranks(&[2,0,1]));
}
