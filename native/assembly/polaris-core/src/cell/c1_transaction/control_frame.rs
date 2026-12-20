//! Declared persistent Cell checkpoint controls, not a whole-state wire.
use super::*;

const CONTROL_HEADER_BYTES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1CellControlSizes {
    pub(crate) bytes: usize,
    pub(crate) identity_words: usize,
}

pub(crate) struct C1CellCurrentControls<'out> {
    pub(crate) header: &'out [u8],
    pub(crate) declared: &'out [u8],
    pub(crate) identity_words: &'out [usize],
    pub(crate) bptt: c1_bptt::C1BpttControlFrame<'out>,
    pub(crate) control: C1CellControlSnapshot,
}

/// Implementations produce only Overflow, Grant or ImageLayout sink faults.
pub(crate) trait Sink {
    fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault>;
    fn identity(&mut self, value: usize) -> std::result::Result<(), C1CellValueFault>;
    fn position(&self) -> usize;
}

pub(crate) fn word(sink: &mut impl Sink, value: usize) -> std::result::Result<(), C1CellValueFault> {
    sink.put(&(value as u64).to_le_bytes())
}

fn charge(bytes: usize, words: usize) -> std::result::Result<(), C1CellValueFault> {
    let lane = words.checked_mul(size_of::<usize>()).ok_or(C1CellValueFault::Overflow)?;
    let total = bytes.checked_add(lane).ok_or(C1CellValueFault::Overflow)?;
    if total > MAX_CHECKPOINT { return Err(C1CellValueFault::Grant); }
    Ok(())
}

struct Count { bytes: usize, words: usize }
impl Sink for Count {
    fn position(&self) -> usize { self.bytes }
    fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault> {
        let end = self.bytes.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
        charge(end, self.words)?;
        self.bytes = end; Ok(())
    }
    fn identity(&mut self, _value: usize) -> std::result::Result<(), C1CellValueFault> {
        let end = self.words.checked_add(1).ok_or(C1CellValueFault::Overflow)?;
        charge(self.bytes, end)?;
        self.words = end; Ok(())
    }
}

struct Slice<'out> {
    bytes: &'out mut [u8], words: &'out mut [usize], cursor: usize, identity_cursor: usize,
}
impl Sink for Slice<'_> {
    fn position(&self) -> usize { self.cursor }
    fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
        charge(end, self.identity_cursor)?;
        self.bytes.get_mut(self.cursor..end).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(bytes);
        self.cursor = end; Ok(())
    }
    fn identity(&mut self, value: usize) -> std::result::Result<(), C1CellValueFault> {
        let end = self.identity_cursor.checked_add(1).ok_or(C1CellValueFault::Overflow)?;
        charge(self.cursor, end)?;
        *self.words.get_mut(self.identity_cursor).ok_or(C1CellValueFault::ImageLayout)? = value;
        self.identity_cursor = end; Ok(())
    }
}

fn emit_bptt_needs(needs: &C1BpttNeeds, sink: &mut impl Sink) -> Result<()> {
    let C1BpttNeeds { baseline_image_bytes, arena_bytes, state_box_bytes,
        retained_payload_reserve_bytes, baseline_heap_request, route_inline_bytes,
        additional_cell_slot_inline_bytes, bound_inline_bytes, checkpoint_storage_request,
        original_queue_slot_bytes, original_payload_storage_bytes } = needs;
    for value in [*baseline_image_bytes, *arena_bytes, *state_box_bytes,
        *retained_payload_reserve_bytes, *baseline_heap_request, *route_inline_bytes,
        *additional_cell_slot_inline_bytes, *bound_inline_bytes, *checkpoint_storage_request,
        *original_queue_slot_bytes, *original_payload_storage_bytes] {
        word(sink, value).map_err(C1CellFault::Values)?;
    }
    Ok(())
}

fn emit_needs(needs: &C1CellNeeds, sink: &mut impl Sink) -> Result<()> {
    let C1CellNeeds { values, tagger, bptt, baseline_heap_request,
        restore_heap_request, baseline_inline_bytes, checkpoint_storage_request } = needs;
    c1_values::control_frame::emit_needs(values, sink).map_err(C1CellFault::Values)?;
    tagger::control_frame::emit_needs(tagger, sink).map_err(C1CellFault::Tagger)?;
    emit_bptt_needs(bptt, sink)?;
    for value in [*baseline_heap_request, *restore_heap_request,
        *baseline_inline_bytes, *checkpoint_storage_request] {
        word(sink, value).map_err(C1CellFault::Values)?;
    }
    Ok(())
}

impl C1CellCheckpoint {
    fn controls_preflight(&self, cell: &PolarRecurrentCell, actual_cycle: usize)
        -> Result<(C1CellReadBoundary, usize)>
    {
        let boundary = self.current_read_boundary(cell, actual_cycle)?;
        let C1CellCheckpoint { owner: _, values, tagger, accuracy, bptt,
            header, accuracy_image, needs, state: _ } = self;
        values.control_preflight(cell).map_err(C1CellFault::Values)?;
        tagger.control_preflight(&cell.tagger).map_err(C1CellFault::Tagger)?;
        accuracy.control_preflight(cell, boundary, self.state.branch_ordinal).map_err(C1CellFault::Accuracy)?;
        let value_needs = values.needs(); let tagger_needs = tagger.needs(); let bptt_needs = bptt.needs();
        if needs.values != value_needs || needs.tagger != tagger_needs || needs.bptt != bptt_needs {
            return Err(C1CellFault::Image);
        }
        let heap = plus(plus(value_needs.baseline_heap_request, tagger_needs.baseline_request_bound)?,
            bptt_needs.baseline_heap_request)?;
        let restore = plus(value_needs.restore_heap_request, tagger_needs.staging_request_bound)?;
        if needs.baseline_heap_request != heap || needs.restore_heap_request != restore
            || needs.baseline_inline_bytes != size_of::<C1CellCheckpoint>()
            || needs.checkpoint_storage_request != plus(heap, checkpoint_inline_bytes()?)? {
            return Err(C1CellFault::Image);
        }
        if *header != section_header([values.canonical_bytes().len(), tagger.canonical_bytes().len(),
            accuracy_image.len(), bptt.canonical_bytes().len()])
            || *accuracy_image != accuracy.canonical_bytes() {
            return Err(C1CellFault::Image);
        }
        let bptt_bytes = bptt.current_control_frame_bytes(cell, boundary, self.state.branch_ordinal)
            .map_err(C1CellFault::Bptt)?;
        Ok((boundary, bptt_bytes))
    }

    fn emit_declared_controls(&self, actual_cycle: usize, sink: &mut impl Sink) -> Result<()> {
        let C1CellCheckpoint { owner, values, tagger, accuracy, bptt: _, header,
            accuracy_image, needs, state } = self;
        let State { phase, completed_cycle, active_cycle, first_fault, branch_ordinal } = state;
        if let Some(fault) = first_fault { return Err(*fault); }
        word(sink, actual_cycle).map_err(C1CellFault::Values)?;
        sink.put(&[match phase {
            Phase::Ready => 1, Phase::Active => 2, Phase::Updated => 3,
            Phase::Complete => 4, Phase::Preparing => 5, Phase::Prepared => 6,
            Phase::Committing => 7, Phase::Committed => 8, Phase::Poisoned => 9,
        }]).map_err(C1CellFault::Values)?;
        for value in [*completed_cycle, *active_cycle] { word(sink, value).map_err(C1CellFault::Values)?; }
        sink.put(&[0]).map_err(C1CellFault::Values)?;
        word(sink, *branch_ordinal).map_err(C1CellFault::Values)?;
        emit_needs(needs, sink)?;
        word(sink, header.len()).map_err(C1CellFault::Values)?;
        sink.put(header).map_err(C1CellFault::Values)?;
        word(sink, accuracy_image.len()).map_err(C1CellFault::Values)?;
        sink.put(accuracy_image).map_err(C1CellFault::Values)?;
        sink.identity(self as *const Self as usize).map_err(C1CellFault::Values)?;
        sink.identity(*owner as usize).map_err(C1CellFault::Values)?;
        accuracy.emit_controls(sink).map_err(C1CellFault::Values)?;
        values.emit_controls(sink).map_err(C1CellFault::Values)?;
        tagger.emit_controls(sink).map_err(C1CellFault::Tagger)?;
        Ok(())
    }

    fn control_sizes(&self, cell: &PolarRecurrentCell, actual_cycle: usize)
        -> Result<(C1CellReadBoundary, C1CellControlSizes, usize, usize)>
    {
        let (boundary, bptt_bytes) = self.controls_preflight(cell, actual_cycle)?;
        let mut count = Count { bytes: 0, words: 0 };
        self.emit_declared_controls(actual_cycle, &mut count)?;
        let bytes = plus(plus(CONTROL_HEADER_BYTES, count.bytes)?, bptt_bytes)?;
        charge(bytes, count.words).map_err(C1CellFault::Values)?;
        Ok((boundary, C1CellControlSizes { bytes, identity_words: count.words }, count.bytes, bptt_bytes))
    }

    pub(crate) fn current_controls_frame_sizes(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize) -> Result<C1CellControlSizes>
    {
        Ok(self.control_sizes(cell, actual_cycle)?.1)
    }

    /// Err invalidates both outputs; no rollback of partially written output.
    pub(crate) fn current_controls_frame<'out>(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize, output: &'out mut [u8], identity_words: &'out mut [usize])
        -> Result<C1CellCurrentControls<'out>>
    {
        let (boundary, sizes, declared_bytes, bptt_bytes) = self.control_sizes(cell, actual_cycle)?;
        if output.len() != sizes.bytes || identity_words.len() != sizes.identity_words {
            return Err(C1CellFault::Image);
        }
        let (header, rest) = output.split_at_mut(CONTROL_HEADER_BYTES);
        let (declared, bptt_output) = rest.split_at_mut(declared_bytes);
        {
            let mut sink = Slice { bytes: &mut *declared, words: &mut *identity_words,
                cursor: 0, identity_cursor: 0 };
            self.emit_declared_controls(actual_cycle, &mut sink)?;
            if sink.cursor != declared_bytes || sink.identity_cursor != sizes.identity_words {
                return Err(C1CellFault::Image);
            }
        }
        let bptt = self.bptt.current_control_frame(cell, boundary, self.state.branch_ordinal, bptt_output)
            .map_err(C1CellFault::Bptt)?;
        header[..8].copy_from_slice(b"C1CCP001");
        header[8..16].copy_from_slice(&7u64.to_le_bytes());
        header[16..24].copy_from_slice(&(declared_bytes as u64).to_le_bytes());
        header[24..32].copy_from_slice(&(bptt_bytes as u64).to_le_bytes());
        Ok(C1CellCurrentControls { header, declared, identity_words, bptt,
            control: self.current_control_snapshot() })
    }
}

// Prepared source fixtures only. No tests below have been executed.
#[cfg(test)]
pub(crate) mod fixture_support {
    use super::*;

    pub(crate) struct Lane {
        pub(crate) bytes: Vec<u8>, pub(crate) ids: Vec<usize>,
        at: usize, id_at: usize, fixed: bool,
    }
    impl Lane {
        pub(crate) fn gather() -> Self {
            Self { bytes: Vec::new(), ids: Vec::new(), at: 0, id_at: 0, fixed: false }
        }
        pub(crate) fn sentinels(valid: &Self) -> Self {
            Self { bytes: vec![0xa5; valid.bytes.len()], ids: vec![usize::MAX; valid.ids.len()],
                at: 0, id_at: 0, fixed: true }
        }
        pub(crate) fn assert_untouched(&self) {
            assert!(self.bytes.iter().all(|v| *v == 0xa5));
            assert!(self.ids.iter().all(|v| *v == usize::MAX));
            assert_eq!((self.at, self.id_at), (0, 0));
        }
    }
    impl Sink for Lane {
        fn position(&self) -> usize { self.at }
        fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault> {
            let end = self.at.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
            if self.fixed {
                self.bytes.get_mut(self.at..end).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(bytes);
            } else { self.bytes.extend_from_slice(bytes); }
            self.at = end; Ok(())
        }
        fn identity(&mut self, value: usize) -> std::result::Result<(), C1CellValueFault> {
            if self.fixed { *self.ids.get_mut(self.id_at).ok_or(C1CellValueFault::ImageLayout)? = value; }
            else { self.ids.push(value); }
            self.id_at += 1; Ok(())
        }
    }
    /// Independent test-local reader; it does not invoke a production emitter.
    pub(crate) struct Reader<'a> { pub(crate) bytes: &'a [u8], pub(crate) at: usize }
    impl<'a> Reader<'a> {
        pub(crate) fn new(bytes: &'a [u8]) -> Self { Self { bytes, at: 0 } }
        pub(crate) fn take(&mut self, len: usize) -> &'a [u8] {
            let result = &self.bytes[self.at..self.at + len]; self.at += len; result
        }
        pub(crate) fn byte(&mut self) -> u8 { self.take(1)[0] }
        pub(crate) fn word(&mut self) -> usize { u64::from_le_bytes(self.take(8).try_into().unwrap()) as usize }
        pub(crate) fn bits(&mut self) -> u32 { u32::from_le_bytes(self.take(4).try_into().unwrap()) }
        pub(crate) fn done(&self) { assert_eq!(self.at, self.bytes.len()); }
    }

    #[test]
    fn remaining_cell_control_count_slice_budget_and_overflow_are_bounded() {
        let mut count = Count { bytes: MAX_CHECKPOINT - size_of::<usize>(), words: 0 };
        count.identity(17).unwrap();
        assert_eq!(count.identity(19), Err(C1CellValueFault::Grant));
        assert_eq!((count.bytes, count.words), (MAX_CHECKPOINT - size_of::<usize>(), 1));
        let mut count = Count { bytes: usize::MAX, words: 0 };
        assert_eq!(count.put(&[0]), Err(C1CellValueFault::Overflow));
        assert_eq!(count.bytes, usize::MAX);
        assert_eq!(charge(0, usize::MAX), Err(C1CellValueFault::Overflow));
        let mut bytes = [0xa5; 1]; let mut words = [usize::MAX; 1];
        {
            let mut slice = Slice { bytes: &mut bytes, words: &mut words, cursor: 0, identity_cursor: 0 };
            assert_eq!(slice.put(&[1, 2]), Err(C1CellValueFault::ImageLayout));
            assert_eq!((slice.cursor, slice.identity_cursor), (0, 0));
            slice.identity(13).unwrap();
            assert_eq!(slice.identity(15), Err(C1CellValueFault::ImageLayout));
            assert_eq!(slice.identity_cursor, 1);
        }
        assert_eq!(bytes, [0xa5]); assert_eq!(words, [13]);
        {
            let mut slice = Slice { bytes: &mut bytes, words: &mut words,
                cursor: MAX_CHECKPOINT, identity_cursor: 0 };
            assert_eq!(slice.put(&[1]), Err(C1CellValueFault::Grant));
            assert_eq!(slice.cursor, MAX_CHECKPOINT);
            slice.cursor = usize::MAX;
            assert_eq!(slice.put(&[1]), Err(C1CellValueFault::Overflow));
            assert_eq!(slice.cursor, usize::MAX);
            slice.cursor = 0; slice.identity_cursor = usize::MAX;
            assert_eq!(slice.identity(21), Err(C1CellValueFault::Overflow));
            assert_eq!(slice.identity_cursor, usize::MAX);
        }
        assert_eq!(bytes, [0xa5]); assert_eq!(words, [13]);
        // No huge allocation is made: grant/overflow use only private counters.
    }
}

