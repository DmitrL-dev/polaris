//! Prepared component fixtures, NOT_RUN. They neither construct an Organism nor run C1.
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;

fn pair(window: usize, count: usize, with_last: bool)
    -> (Option<AstrocyteGate>, Option<Array1<f32>>)
{
    let mut g = AstrocyteGate::new(2);
    g.ap_window = window;
    g.ap_history = VecDeque::with_capacity(count + 3);
    for n in 0..count { g.ap_history.push_back(vec![n % 2 == 0, true]); }
    g.calcium = vec![-0.0, f32::from_bits(0x7fc0_1234)];
    g.ap_counts = vec![count, count];
    let last = with_last.then(|| Array1::from_vec(vec![-0.0, f32::from_bits(0x7fc0_5678)]));
    (Some(g), last)
}
fn capture(gate: &mut Option<AstrocyteGate>, last: &Option<Array1<f32>>)
    -> C1AstroPairCheckpoint
{
    // Both Option slots must already occupy their final local addresses.
    C1AstroPairCheckpoint::capture_at_c93(gate, last, 93, HEAP_LIMIT, IMAGE_LIMIT).unwrap()
}
fn output(cp: &mut C1AstroPairCheckpoint, gate: &Option<AstrocyteGate>,
    last: &Option<Array1<f32>>, cycle: usize, branch: usize) -> (Vec<u8>, Vec<usize>)
{
    let sizes = cp.current_control_sizes(gate, last, cycle, branch).unwrap();
    let mut bytes = vec![0xa5; sizes.bytes];
    let mut identities = vec![usize::MAX; sizes.identity_words];
    cp.current_control_frame(gate, last, cycle, branch, &mut bytes, &mut identities).unwrap();
    (bytes, identities)
}
fn cycle(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>,
    last: &mut Option<Array1<f32>>, n: usize, awake: bool)
{
    cp.begin_cycle(gate, last, n).unwrap(); cp.record_awake(n, awake).unwrap();
    if awake {
        let h = Array1::from_vec(vec![0.8, -0.3]);
        cp.write_last(gate, last, n, &h).unwrap();
        if let Some(g) = gate.as_mut() { g.c1_update(&h, cp); }
    }
    cp.finish_cycle(gate, last, n).unwrap();
}
struct Reader<'a> { bytes: &'a [u8], at: usize }
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, at: 0 } }
    fn take(&mut self, n: usize) -> &'a [u8] {
        let end = self.at + n; let part = &self.bytes[self.at..end]; self.at = end; part
    }
    fn byte(&mut self) -> u8 { self.take(1)[0] }
    fn word(&mut self) -> u64 { u64::from_le_bytes(self.take(8).try_into().unwrap()) }
}
struct GraphReader<'a> { wire: Reader<'a>, identities: &'a [usize], next_identity: usize }
impl<'a> GraphReader<'a> {
    fn new(bytes: &'a [u8], identities: &'a [usize], cycle: usize, branch: usize) -> Self {
        header(bytes, cycle, branch, identities.len());
        Self { wire: Reader { bytes, at: 48 }, identities, next_identity: 0 }
    }
    fn byte(&mut self, expected: u8) { assert_eq!(self.wire.byte(), expected); }
    fn word(&mut self, expected: usize) { assert_eq!(self.wire.word(), expected as u64); }
    fn raw(&mut self, expected: u32) { assert_eq!(self.wire.take(4), &expected.to_le_bytes()); }
    fn identity(&mut self, expected: usize) {
        assert_eq!(self.identities[self.next_identity], expected);
        self.next_identity += 1;
    }
    fn option_usize(&mut self, value: Option<usize>) {
        match value { None => self.byte(0), Some(n) => { self.byte(1); self.word(n); } }
    }
    fn witness(&mut self, w: Witness) {
        self.identity(w.pointer); self.word(w.start); self.word(w.end); self.word(w.storage);
    }
    fn option_witness(&mut self, value: Option<Witness>) {
        match value { None => self.byte(0), Some(w) => { self.byte(1); self.witness(w); } }
    }
    fn origin(&mut self, value: Origin) {
        match value { Origin::Initial(n) => { self.byte(0); self.word(n); },
            Origin::Appended(n) => { self.byte(1); self.word(n); } }
    }
    fn vector<T>(&mut self, value: &Vec<T>, mut element: impl FnMut(&mut Self, &T)) {
        self.word(value.len()); self.word(value.capacity());
        self.identity(value.as_ptr() as usize);
        for item in value { element(self, item); }
    }
    fn needs(&mut self, n: &C1AstroNeeds) {
        for value in [n.image_bytes, n.arena_bytes, n.scratch_shadow_bytes,
            n.current_frame_buffer_bytes, n.typed_vectors_bytes, n.witness_vectors_bytes,
            n.retained_payload_reserve, n.heap_request, n.checkpoint_request,
            n.bound_inline_bytes, n.original_queue_slots_bytes, n.original_payload_bytes,
            n.native_suffix_array_storage_bound] { self.word(value); }
    }
    fn scalars(&mut self, s: Scalars) {
        for bits in s.floats { self.raw(bits); }
        for size in s.sizes { self.word(size); }
        for stat in s.stats { assert_eq!(self.wire.word(), stat); }
    }
    fn bitmap(&mut self, bitmap: &Vec<bool>) {
        self.vector(bitmap, |r, bit| r.byte(u8::from(*bit)));
    }
    fn record(&mut self, value: &Record) {
        self.word(value.before_len); self.witness(value.appended);
        match value.evicted_origin {
            None => self.byte(0), Some(origin) => { self.byte(1); self.origin(origin); }
        }
        match &value.evicted {
            None => self.byte(0), Some(bits) => { self.byte(1); self.bitmap(bits); }
        }
    }
    fn baseline(&mut self, a: &AstroBaseline) {
        self.identity(a.owner); self.identity(Arc::as_ptr(&a.anchor) as usize);
        self.word(Arc::strong_count(&a.anchor)); self.word(Arc::weak_count(&a.anchor));
        self.identity(a.calcium_ptr); self.identity(a.counts_ptr);
        self.word(a.calcium_cap); self.word(a.counts_cap);
        self.vector(&a.calcium, |r, bits| r.raw(*bits));
        self.vector(&a.counts, |r, n| r.word(*n));
        self.scalars(a.scalars);
        self.identity(a.queue_buffer); self.word(a.queue_cap);
        self.option_usize(a.initial_head); self.option_usize(a.expected_head);
        self.vector(&a.initial, |r, w| r.witness(*w));
        self.vector(&a.expected, |r, o| r.origin(*o));
        self.vector(&a.inverse, |r, o| r.origin(*o));
        for record in &a.records {
            match record { None => self.byte(0), Some(record) => { self.byte(1); self.record(record); } }
        }
        self.word(a.used);
        match &a.pending { None => self.byte(0), Some(record) => { self.byte(1); self.record(record); } }
    }
    fn storage<T>(&mut self, value: &Vec<T>) {
        self.identity(value.as_ptr() as usize);
        self.word(value.len()); self.word(value.capacity());
    }
    fn captured_storage<T>(&mut self, value: &Vec<T>, captured_length: usize) {
        self.identity(value.as_ptr() as usize);
        self.word(captured_length); self.word(value.capacity());
    }
    fn ready(&mut self, cp: &C1AstroPairCheckpoint) {
        // Independent expected values come from captured CP storage, not ReadyControl's private fields.
        for slot in cp.slots { self.identity(slot); }
        self.needs(&cp.needs);
        self.storage(&cp.image); self.storage(&cp.arena); self.storage(&cp.scratch_shadow);
        match &cp.astro {
            None => self.byte(0),
            Some(a) => {
                // Ready.head is captured before after_push; an originally empty
                // queue may later set a.initial_head from None to Some(observed).
                let captured_head = if a.initial.is_empty() { None } else { a.initial_head };
                self.byte(1); self.option_usize(captured_head);
                self.storage(&a.calcium); self.storage(&a.counts);
                self.storage(&a.initial);
                // Ready lengths are frozen at capture: expected starts with the initial queue,
                // while capture_at_c93 reserves inverse storage but does not push an origin.
                self.captured_storage(&a.expected, a.initial.len());
                self.captured_storage(&a.inverse, 0);
            }
        }
        self.option_witness(cp.original_last);
    }
    fn array(&mut self, array: &Array1<f32>) {
        let layout = array.c1_storage_layout().unwrap();
        self.byte(1); self.word(array.shape()[0]);
        assert_eq!(i64::from_le_bytes(self.wire.take(8).try_into().unwrap()), array.strides()[0] as i64);
        for n in [layout.backing_len, layout.capacity, layout.logical_offset, array.len()] {
            self.word(n);
        }
        for value in array { self.raw(value.to_bits()); }
    }
    fn saved_last(&mut self, value: &Option<Option<Array1<f32>>>) {
        match value {
            None => self.byte(0), Some(None) => self.byte(1),
            Some(Some(array)) => {
                self.byte(2); self.identity(array.as_ptr() as usize); self.array(array);
            }
        }
    }
    fn live(&mut self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) {
        self.identity(gate as *const _ as usize); self.identity(last as *const _ as usize);
        match gate {
            None => self.byte(0),
            Some(g) => {
                self.byte(1); self.identity(g as *const AstrocyteGate as usize);
                self.identity(Arc::as_ptr(&g.c1_owner.identity) as usize);
                self.word(Arc::strong_count(&g.c1_owner.identity));
                self.word(Arc::weak_count(&g.c1_owner.identity));
                self.byte(u8::from(g.c1_owner.armed));
                self.word(g.calcium.len()); self.word(g.calcium.capacity());
                self.identity(g.calcium.as_ptr() as usize);
                self.word(g.ap_counts.len()); self.word(g.ap_counts.capacity());
                self.identity(g.ap_counts.as_ptr() as usize);
                self.word(g.ap_history.len()); self.word(g.ap_history.capacity());
                self.identity(buffer(&g.ap_history)); self.option_usize(head(&g.ap_history).unwrap());
                for bits in &g.ap_history {
                    self.word(bits.len()); self.word(bits.capacity());
                    self.identity(bits.as_ptr() as usize);
                }
                self.scalars(Scalars::read(g));
            }
        }
        match last {
            None => self.byte(0), Some(a) => {
                self.byte(1); self.identity(a.as_ptr() as usize); self.array(a);
            }
        }
    }
    fn finish(self) {
        assert_eq!(self.wire.at, self.wire.bytes.len());
        assert_eq!(self.next_identity, self.identities.len());
    }
}
fn decode(bytes: &[u8], ids: &[usize], cp: &C1AstroPairCheckpoint,
    gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>, cycle: usize, branch: usize)
{
    let mut r = GraphReader::new(bytes, ids, cycle, branch);
    for slot in cp.slots { r.identity(slot); }
    match &cp.astro { None => r.byte(0), Some(a) => { r.byte(1); r.baseline(a); } }
    r.vector(&cp.image, |r, b| r.byte(*b));
    r.vector(&cp.arena, |r, b| r.byte(*b));
    r.needs(&cp.needs);
    r.vector(&cp.scratch_shadow, |r, b| r.byte(*b));
    r.ready(cp);
    r.option_witness(cp.original_last); r.option_witness(cp.current_last);
    r.saved_last(&cp.retained_last);
    r.word(cp.last_writes);
    r.byte(match cp.phase { Phase::Ready => 0, Phase::Active => 1, Phase::Updating => 2,
        Phase::Pushed => 3, Phase::Growing => 4, Phase::Complete => 5,
        Phase::Prepared => 6, Phase::Restored => 7, Phase::Poisoned => 8 });
    r.word(cp.completed); r.word(cp.active);
    r.byte(match cp.awake { None => 0, Some(false) => 1, Some(true) => 2 });
    for value in [cp.wrote_this_cycle, cp.updated_this_cycle, cp.grew_this_cycle] {
        r.byte(u8::from(value));
    }
    assert_eq!(cp.first_fault, None); r.byte(0);
    r.word(cp.branch_ordinal);
    r.live(gate, last);
    r.finish();
}
fn header(bytes: &[u8], cycle: usize, branch: usize, identities: usize) {
    let mut r = Reader::new(bytes);
    assert_eq!(r.take(8), b"C1AGC001");
    assert_eq!([r.word(), r.word(), r.word(), r.word(), r.word()],
        [7, cycle as u64, branch as u64, bytes.len() as u64, identities as u64]);
    assert_eq!(r.at, 48);
}
fn native(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    emit_pair(gate, last, |part| { bytes.extend_from_slice(part); Ok(()) }).unwrap();
    bytes
}
#[derive(Debug, PartialEq, Eq)]
struct ArrayState {
    pointer: usize, shape: usize, stride: isize, backing: [usize; 3], bits: Vec<u32>,
}
fn array_state(a: &Array1<f32>) -> ArrayState {
    let layout = a.c1_storage_layout().unwrap();
    ArrayState { pointer: a.as_ptr() as usize, shape: a.shape()[0], stride: a.strides()[0],
        backing: [layout.backing_len, layout.capacity, layout.logical_offset],
        bits: a.iter().map(|x| x.to_bits()).collect() }
}
fn vec_state<T>(v: &Vec<T>) -> [usize; 3] { [v.as_ptr() as usize, v.len(), v.capacity()] }
#[derive(Debug, PartialEq, Eq)]
struct RecordState {
    before_len: usize, appended: Witness, evicted_origin: Option<Origin>,
    evicted: Option<Vec<bool>>, evicted_storage: Option<[usize; 3]>,
}
fn record_state(record: &Record) -> RecordState {
    RecordState { before_len: record.before_len, appended: record.appended,
        evicted_origin: record.evicted_origin, evicted: record.evicted.clone(),
        evicted_storage: record.evicted.as_ref().map(vec_state) }
}
#[derive(Debug, PartialEq, Eq)]
struct BaselineState {
    owner: usize, anchor: usize, anchor_counts: [usize; 2],
    calcium_ptr: usize, counts_ptr: usize, calcium_cap: usize, counts_cap: usize,
    calcium: Vec<u32>, calcium_storage: [usize; 3], counts: Vec<usize>, counts_storage: [usize; 3],
    floats: [u32; 3], sizes: [usize; 2], stats: [u64; 2],
    queue_buffer: usize, queue_cap: usize, initial_head: Option<usize>, expected_head: Option<usize>,
    initial: Vec<Witness>, initial_storage: [usize; 3],
    expected: Vec<Origin>, expected_storage: [usize; 3],
    inverse: Vec<Origin>, inverse_storage: [usize; 3],
    records: [Option<RecordState>; 2], used: usize, pending: Option<RecordState>,
}
fn baseline_state(a: &AstroBaseline) -> BaselineState {
    BaselineState { owner: a.owner, anchor: Arc::as_ptr(&a.anchor) as usize,
        anchor_counts: [Arc::strong_count(&a.anchor), Arc::weak_count(&a.anchor)],
        calcium_ptr: a.calcium_ptr, counts_ptr: a.counts_ptr,
        calcium_cap: a.calcium_cap, counts_cap: a.counts_cap,
        calcium: a.calcium.clone(), calcium_storage: vec_state(&a.calcium),
        counts: a.counts.clone(), counts_storage: vec_state(&a.counts),
        floats: a.scalars.floats, sizes: a.scalars.sizes, stats: a.scalars.stats,
        queue_buffer: a.queue_buffer, queue_cap: a.queue_cap,
        initial_head: a.initial_head, expected_head: a.expected_head,
        initial: a.initial.clone(), initial_storage: vec_state(&a.initial),
        expected: a.expected.clone(), expected_storage: vec_state(&a.expected),
        inverse: a.inverse.clone(), inverse_storage: vec_state(&a.inverse),
        records: [a.records[0].as_ref().map(record_state), a.records[1].as_ref().map(record_state)],
        used: a.used, pending: a.pending.as_ref().map(record_state) }
}
#[derive(Debug, PartialEq, Eq)]
struct NativeGateState {
    object: usize, owner: usize, owner_counts: [usize; 2], armed: bool,
    calcium: [usize; 3], calcium_bits: Vec<u32>,
    counts: [usize; 3], counts_values: Vec<usize>,
    queue: [usize; 3], queue_head: Option<usize>,
    bitmaps: Vec<(Vec<bool>, [usize; 3])>,
    floats: [u32; 3], sizes: [usize; 2], stats: [u64; 2],
}
fn native_gate_state(g: &AstrocyteGate) -> NativeGateState {
    let scalars = Scalars::read(g);
    NativeGateState { object: g as *const _ as usize,
        owner: Arc::as_ptr(&g.c1_owner.identity) as usize,
        owner_counts: [Arc::strong_count(&g.c1_owner.identity), Arc::weak_count(&g.c1_owner.identity)],
        armed: g.c1_owner.armed, calcium: vec_state(&g.calcium),
        calcium_bits: g.calcium.iter().map(|x| x.to_bits()).collect(),
        counts: vec_state(&g.ap_counts), counts_values: g.ap_counts.clone(),
        queue: [buffer(&g.ap_history), g.ap_history.len(), g.ap_history.capacity()],
        queue_head: head(&g.ap_history).unwrap(),
        bitmaps: g.ap_history.iter().map(|v| (v.clone(), vec_state(v))).collect(),
        floats: scalars.floats, sizes: scalars.sizes, stats: scalars.stats }
}
#[derive(Debug, PartialEq, Eq)]
struct StateSnapshot {
    slots: [usize; 2], native_slots: [usize; 2], native_image: Vec<u8>, gate: Option<NativeGateState>,
    last: Option<ArrayState>, astro: Option<BaselineState>,
    image: Vec<u8>, image_storage: [usize; 3],
    arena: Vec<u8>, arena_storage: [usize; 3], needs: C1AstroNeeds,
    shadow: Vec<u8>, shadow_storage: [usize; 3],
    // This is state-preservation evidence only; the independent decoder above
    // remains the wire oracle and never consumes this emitter's output.
    ready_bytes: Vec<u8>, ready_identities: Vec<usize>,
    original_last: Option<Witness>, current_last: Option<Witness>,
    retained_last: Option<Option<ArrayState>>, last_writes: usize,
    phase: Phase, completed: usize, active: usize, awake: Option<bool>,
    flags: [bool; 3], first_fault: Option<C1AstroFault>, branch_ordinal: usize,
}
fn snapshot(cp: &C1AstroPairCheckpoint, gate: &Option<AstrocyteGate>,
    last: &Option<Array1<f32>>) -> StateSnapshot
{
    let mut count = Count { bytes: 0, identities: 0 };
    cp.ready.emit_control(&mut count).unwrap();
    let mut ready_bytes = vec![0; count.bytes];
    let mut ready_identities = vec![0; count.identities];
    let mut fill = Fill { bytes: &mut ready_bytes, identities: &mut ready_identities,
        byte_cursor: 0, identity_cursor: 0 };
    cp.ready.emit_control(&mut fill).unwrap();
    assert_eq!(fill.byte_cursor, count.bytes);
    assert_eq!(fill.identity_cursor, count.identities);
    StateSnapshot { slots: cp.slots, native_slots: slot_ids(gate, last),
        native_image: native(gate, last),
        gate: gate.as_ref().map(native_gate_state), last: last.as_ref().map(array_state),
        astro: cp.astro.as_ref().map(baseline_state),
        image: cp.image.clone(), image_storage: vec_state(&cp.image),
        arena: cp.arena.clone(), arena_storage: vec_state(&cp.arena), needs: cp.needs,
        shadow: cp.scratch_shadow.clone(), shadow_storage: vec_state(&cp.scratch_shadow),
        ready_bytes, ready_identities,
        original_last: cp.original_last, current_last: cp.current_last,
        retained_last: cp.retained_last.as_ref().map(|v| v.as_ref().map(array_state)),
        last_writes: cp.last_writes, phase: cp.phase, completed: cp.completed,
        active: cp.active, awake: cp.awake,
        flags: [cp.wrote_this_cycle, cp.updated_this_cycle, cp.grew_this_cycle],
        first_fault: cp.first_fault, branch_ordinal: cp.branch_ordinal }
}

#[test]
fn absent_pair_has_independent_header_graph_and_slot_identities() {
    let mut gate = None; let last = None; let mut cp = capture(&mut gate, &last);
    let (bytes, ids) = output(&mut cp, &gate, &last, 93, 0);
    header(&bytes, 93, 0, ids.len());
    assert_eq!(&ids[..2], &slot_ids(&gate, &last));
    let mut r = Reader { bytes: &bytes, at: 48 };
    assert_eq!(r.byte(), 0); // astro None
    assert_eq!(r.word() as usize, cp.image.len());
    assert_eq!(r.word() as usize, cp.image.capacity());
    assert_eq!(r.take(cp.image.len()), cp.image.as_slice());
    assert_eq!(r.word() as usize, cp.arena.len());
    assert_eq!(r.word() as usize, cp.arena.capacity());
    assert_eq!(r.take(cp.arena.len()), cp.arena.as_slice());
    decode(&bytes, &ids, &cp, &gate, &last, 93, 0);
    assert_eq!(cp.phase, Phase::Ready);
    assert_eq!(cp.first_fault, None);
}

#[test]
fn present_c93_preserves_raw_bits_needs_storage_and_witness_identities() {
    let (mut gate, last) = pair(2, 2, true); let mut cp = capture(&mut gate, &last);
    let (bytes, ids) = output(&mut cp, &gate, &last, 93, 0);
    header(&bytes, 93, 0, ids.len());
    assert_eq!(&ids[..2], &slot_ids(&gate, &last));
    let g = gate.as_ref().unwrap();
    assert!(ids.contains(&(g.calcium.as_ptr() as usize)));
    assert!(ids.contains(&(g.ap_counts.as_ptr() as usize)));
    assert!(ids.contains(&(Arc::as_ptr(&g.c1_owner.identity) as usize)));
    assert!(ids.contains(&(cp.original_last.unwrap().pointer)));
    let negative_zero = (-0.0f32).to_bits().to_le_bytes();
    let nan = 0x7fc0_1234u32.to_le_bytes();
    assert!(bytes.windows(4).any(|w| w == negative_zero));
    assert!(bytes.windows(4).any(|w| w == nan));
    decode(&bytes, &ids, &cp, &gate, &last, 93, 0);
    assert_eq!(cp.astro.as_ref().unwrap().scalars.floats[0], g.ca_decay.to_bits());
    assert_eq!(cp.first_fault, None);
}

#[test]
fn repeated_four_boundaries_preserve_native_and_named_controls() {
    let (mut gate, mut last) = pair(2, 2, true); let mut cp = capture(&mut gate, &last);
    for stage in 0..4 {
        if stage == 1 { cycle(&mut cp, &mut gate, &mut last, 94, true); }
        if stage == 2 { cycle(&mut cp, &mut gate, &mut last, 95, false); }
        if stage == 3 {
            let baseline = cp.canonical_bytes().to_vec();
            cp.prepare_restore(&mut gate, &mut last, 95, &baseline).unwrap()
                .commit_pair_only().unwrap();
        }
        let cycle = [93, 94, 95, 93][stage];
        let before = snapshot(&cp, &gate, &last);
        let first = output(&mut cp, &gate, &last, cycle, 0);
        let second = output(&mut cp, &gate, &last, cycle, 0);
        assert_eq!(first, second); header(&first.0, cycle, 0, first.1.len());
        decode(&first.0, &first.1, &cp, &gate, &last, cycle, 0);
        assert_eq!(snapshot(&cp, &gate, &last), before);
    }
    cp.rearm_pair_only(&gate, &last, 93, 1).unwrap();
    let next = output(&mut cp, &gate, &last, 93, 1);
    decode(&next.0, &next.1, &cp, &gate, &last, 93, 1);
    assert_eq!(cp.phase, Phase::Ready); assert_eq!(cp.branch_ordinal, 1);
}

#[test]
fn one_and_two_awake_evictions_retain_both_record_slots() {
    for window in [0, 2] {
        let count = if window == 0 { 0 } else { 2 };
        let (mut gate, mut last) = pair(window, count, true); let mut cp = capture(&mut gate, &last);
        cycle(&mut cp, &mut gate, &mut last, 94, true);
        assert_eq!(cp.astro.as_ref().unwrap().used, 1);
        assert!(cp.astro.as_ref().unwrap().records[0].is_some());
        let one = output(&mut cp, &gate, &last, 94, 0);
        decode(&one.0, &one.1, &cp, &gate, &last, 94, 0);
        cycle(&mut cp, &mut gate, &mut last, 95, true);
        let a = cp.astro.as_ref().unwrap();
        assert_eq!(a.used, 2);
        assert!(a.records[0].is_some() && a.records[1].is_some());
        assert!(a.records.iter().flatten().all(|r| r.evicted_origin.is_some()));
        if window == 0 {
            assert!(matches!(a.records[1].as_ref().unwrap().evicted_origin,
                Some(Origin::Appended(_))));
        }
        assert!(a.records.iter().flatten().filter_map(|r| r.evicted.as_ref())
            .all(|bitmap| !bitmap.is_empty()));
        let two = output(&mut cp, &gate, &last, 95, 0);
        decode(&two.0, &two.1, &cp, &gate, &last, 95, 0);
        assert_ne!(one.0, two.0);
    }
}

#[test]
fn retained_last_three_states_and_strided_raw_float_are_distinct() {
    let (mut gate, mut last) = pair(2, 0, true);
    last.as_mut().unwrap().invert_axis(ndarray::Axis(0));
    assert_eq!(last.as_ref().unwrap().strides(), &[-1]);
    let mut cp = capture(&mut gate, &last);
    let none = output(&mut cp, &gate, &last, 93, 0);
    decode(&none.0, &none.1, &cp, &gate, &last, 93, 0);
    assert!(cp.retained_last.is_none());
    cycle(&mut cp, &mut gate, &mut last, 94, true);
    let some_some = output(&mut cp, &gate, &last, 94, 0);
    decode(&some_some.0, &some_some.1, &cp, &gate, &last, 94, 0);
    assert!(matches!(cp.retained_last, Some(Some(_))));
    assert_ne!(none.0, some_some.0);
    let (mut gate2, mut last2) = pair(2, 0, false);
    let mut cp2 = capture(&mut gate2, &last2);
    cycle(&mut cp2, &mut gate2, &mut last2, 94, true);
    let some_none = output(&mut cp2, &gate2, &last2, 94, 0);
    decode(&some_none.0, &some_none.1, &cp2, &gate2, &last2, 94, 0);
    assert!(matches!(cp2.retained_last, Some(None)));
    assert_ne!(some_none.0, some_some.0);
    assert!(some_some.0.windows(4).any(|w| w == (-0.0f32).to_bits().to_le_bytes()));
    assert!(some_some.0.windows(4).any(|w| w == 0x7fc0_5678u32.to_le_bytes()));
}

#[test]
fn wrong_lane_lengths_leave_sentinels_and_latch_capacity() {
    for lane in 0..2 { for delta in [-1isize, 1] {
        let (mut gate, last) = pair(2, 1, true); let mut cp = capture(&mut gate, &last);
        let sizes = cp.current_control_sizes(&gate, &last, 93, 0).unwrap();
        let nbytes = sizes.bytes.checked_add_signed(if lane == 0 { delta } else { 0 }).unwrap();
        let nids = sizes.identity_words.checked_add_signed(if lane == 1 { delta } else { 0 }).unwrap();
        let mut bytes = vec![0xa5; nbytes]; let mut ids = vec![usize::MAX; nids];
        assert!(matches!(cp.current_control_frame(&gate, &last, 93, 0, &mut bytes, &mut ids),
            Err(C1AstroFault::Capacity)));
        assert!(bytes.iter().all(|b| *b == 0xa5));
        assert!(ids.iter().all(|v| *v == usize::MAX));
        assert_eq!(cp.phase, Phase::Poisoned); assert_eq!(cp.first_fault, Some(C1AstroFault::Capacity));
    }}
}

#[test]
fn wrong_cycle_order_owner_and_aliases_are_sticky_without_repair() {
    for case in 0..8 {
        let (mut gate, last) = pair(2, 1, true); let mut cp = capture(&mut gate, &last);
        let sizes = cp.current_control_sizes(&gate, &last, 93, 0).unwrap();
        let mut bytes = vec![0xa5; sizes.bytes]; let mut ids = vec![usize::MAX; sizes.identity_words];
        let foreign = Option::<AstrocyteGate>::None;
        let alias = if case == 4 { Some(Arc::clone(&gate.as_ref().unwrap().c1_owner.identity)) }
            else { None };
        let weak = if case == 5 { Some(Arc::downgrade(&gate.as_ref().unwrap().c1_owner.identity)) }
            else { None };
        let (g, cycle, ordinal, expected) = match case {
            0 => (&gate, 94, 0, C1AstroFault::Cycle),
            1 => (&gate, 93, 1, C1AstroFault::Order),
            2 => (&foreign, 93, 0, C1AstroFault::Owner),
            3 => { cp.slots[0] ^= 1; (&gate, 93, 0, C1AstroFault::Image) },
            4 | 5 => (&gate, 93, 0, C1AstroFault::Alias),
            6 => { gate.as_mut().unwrap().c1_owner.armed = false;
                (&gate, 93, 0, C1AstroFault::Owner) },
            _ => { cp.phase = Phase::Active; (&gate, 93, 0, C1AstroFault::Cycle) },
        };
        let mut expected_state = snapshot(&cp, &gate, &last);
        expected_state.phase = Phase::Poisoned;
        expected_state.first_fault = Some(expected);
        assert_eq!(cp.current_control_frame(g, &last, cycle, ordinal, &mut bytes, &mut ids).err(), Some(expected));
        assert!(bytes.iter().all(|b| *b == 0xa5) && ids.iter().all(|v| *v == usize::MAX));
        assert_eq!(snapshot(&cp, &gate, &last), expected_state);
        assert_eq!(cp.phase, Phase::Poisoned); assert_eq!(cp.first_fault, Some(expected));
        drop(alias);
        drop(weak);
    }
    let (mut gate, mut last) = pair(2, 1, true);
    let mut cp = capture(&mut gate, &last);
    cycle(&mut cp, &mut gate, &mut last, 94, false);
    cycle(&mut cp, &mut gate, &mut last, 95, false);
    let baseline = cp.canonical_bytes().to_vec();
    cp.prepare_restore(&mut gate, &mut last, 95, &baseline).unwrap().commit_pair_only().unwrap();
    cp.rearm_pair_only(&gate, &last, 93, 1).unwrap();
    let sizes = cp.current_control_sizes(&gate, &last, 93, 1).unwrap();
    let mut bytes = vec![0xa5; sizes.bytes]; let mut ids = vec![usize::MAX; sizes.identity_words];
    assert_eq!(cp.current_control_frame(&gate, &last, 93, 0, &mut bytes, &mut ids).err(),
        Some(C1AstroFault::Order));
    assert_eq!(cp.first_fault, Some(C1AstroFault::Order));
    assert!(bytes.iter().all(|b| *b == 0xa5) && ids.iter().all(|v| *v == usize::MAX));
}

#[test]
fn saved_arena_shadow_and_typed_corruption_reject_without_repair() {
    for case in 0..3 {
        let (mut gate, last) = pair(2, 1, true); let mut cp = capture(&mut gate, &last);
        let sizes = cp.current_control_sizes(&gate, &last, 93, 0).unwrap();
        match case {
            0 => cp.arena[0] ^= 1,
            1 => cp.scratch_shadow[0] ^= 1,
            _ => cp.astro.as_mut().unwrap().calcium[0] ^= 1,
        }
        let mut expected_state = snapshot(&cp, &gate, &last);
        expected_state.phase = Phase::Poisoned;
        expected_state.first_fault = Some(C1AstroFault::Image);
        let mut bytes = vec![0xa5; sizes.bytes]; let mut ids = vec![usize::MAX; sizes.identity_words];
        assert_eq!(cp.current_control_frame(&gate, &last, 93, 0, &mut bytes, &mut ids).err(),
            Some(C1AstroFault::Image));
        assert!(bytes.iter().all(|b| *b == 0xa5) && ids.iter().all(|v| *v == usize::MAX));
        assert_eq!(snapshot(&cp, &gate, &last), expected_state);
    }
}

#[test]
fn same_capacity_replacement_rejects_old_storage_identity() {
    let (mut gate, last) = pair(2, 1, true); let mut cp = capture(&mut gate, &last);
    let sizes = cp.current_control_sizes(&gate, &last, 93, 0).unwrap();
    let a = cp.astro.as_mut().unwrap();
    let capacity = a.expected.capacity();
    let retained = std::mem::replace(&mut a.expected, Vec::with_capacity(capacity));
    let mut expected_state = snapshot(&cp, &gate, &last);
    expected_state.phase = Phase::Poisoned;
    expected_state.first_fault = Some(C1AstroFault::Pointer);
    let mut bytes = vec![0xa5; sizes.bytes]; let mut ids = vec![usize::MAX; sizes.identity_words];
    assert_eq!(cp.current_control_frame(&gate, &last, 93, 0, &mut bytes, &mut ids).err(),
        Some(C1AstroFault::Pointer));
    assert_eq!(cp.current_control_sizes(&gate, &last, 93, 0).err(), Some(C1AstroFault::Pointer));
    assert_eq!(snapshot(&cp, &gate, &last), expected_state);
    assert!(bytes.iter().all(|b| *b == 0xa5) && ids.iter().all(|v| *v == usize::MAX));
    drop(retained);
}

#[test]
fn layout_limit_overflow_and_explicit_codec_tags_are_independent() {
    assert_eq!(layout(IMAGE_LIMIT - HEADER_BYTES, 0).unwrap().bytes, IMAGE_LIMIT);
    assert_eq!(layout(IMAGE_LIMIT - HEADER_BYTES + 1, 0).err(), Some(C1AstroFault::Grant));
    assert_eq!(layout(0, usize::MAX).err(), Some(C1AstroFault::Overflow));
    let mut tags = Fill { bytes: &mut [0; 128], identities: &mut [], byte_cursor: 0, identity_cursor: 0 };
    put_origin(&mut tags, Origin::Initial(7)).unwrap();
    put_origin(&mut tags, Origin::Appended(8)).unwrap();
    for phase in [Phase::Ready, Phase::Active, Phase::Updating, Phase::Pushed,
        Phase::Growing, Phase::Complete, Phase::Prepared, Phase::Restored, Phase::Poisoned] {
        put_phase(&mut tags, phase).unwrap();
    }
    put_option_bool(&mut tags, None).unwrap();
    put_option_bool(&mut tags, Some(false)).unwrap();
    put_option_bool(&mut tags, Some(true)).unwrap();
    put_saved_last(&mut tags, &None).unwrap();
    put_saved_last(&mut tags, &Some(None)).unwrap();
    put_fault(&mut tags, None).unwrap();
    let cases = [
        (C1AstroFault::Platform, 0), (C1AstroFault::Cycle, 1),
        (C1AstroFault::Phase, 2), (C1AstroFault::Owner, 3),
        (C1AstroFault::Alias, 4), (C1AstroFault::AlreadyArmed, 5),
        (C1AstroFault::UnroutedWrite, 6), (C1AstroFault::Presence, 7),
        (C1AstroFault::Width, 8), (C1AstroFault::Capacity, 9),
        (C1AstroFault::Pointer, 10), (C1AstroFault::Image, 11),
        (C1AstroFault::Record, 12), (C1AstroFault::Order, 13),
        (C1AstroFault::Overflow, 14), (C1AstroFault::Grant, 15),
        (C1AstroFault::Allocation, 16), (C1AstroFault::ArrayLayout, 17),
        (C1AstroFault::InterruptedWrite, 18), (C1AstroFault::AbandonedRestore, 19),
        (C1AstroFault::InterruptedCommit, 20), (C1AstroFault::InterruptedRearm, 21),
    ];
    for (fault, _) in cases { put_fault(&mut tags, Some(fault)).unwrap(); }
    assert_eq!(&tags.bytes[..18], &[0, 7, 0, 0, 0, 0, 0, 0, 0, 1, 8, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&tags.bytes[18..27], &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(&tags.bytes[27..33], &[0, 1, 2, 0, 1, 0]);
    let mut cursor = 33;
    for (_, expected) in cases {
        assert_eq!(&tags.bytes[cursor..cursor + 2], &[1, expected]);
        cursor += 2;
    }
    assert_eq!(tags.byte_cursor, cursor);
}
