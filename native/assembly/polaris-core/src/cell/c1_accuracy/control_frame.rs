//! Declared retained accuracy state; identities occupy the separate word lane.
use super::*;
use crate::cell::c1_transaction::{C1CellReadBoundary, control_frame::{Sink, word}};
use crate::cell::c1_values::C1CellValueFault;

impl C1AccuracyRoute {
    pub(in crate::cell) fn control_preflight(&self, cell: &PolarRecurrentCell,
        boundary: C1CellReadBoundary, ordinal: usize) -> Result<(), C1AccuracyFault>
    {
        self.current_image(cell, boundary, ordinal)?;
        let expected_used = match boundary {
            C1CellReadBoundary::Ready93 | C1CellReadBoundary::Restored93 => 0,
            C1CellReadBoundary::Ready94 => 1,
            C1CellReadBoundary::Complete95 => 2,
        };
        if self.limit > MAX_VALUES || self.initial_len > MAX_VALUES
            || self.expected_len > MAX_VALUES || self.used > RECORDS || self.used != expected_used {
            return Err(C1AccuracyFault::Record);
        }
        if self.baseline[self.initial_len..].iter().any(|bits| *bits != 0)
            || self.records[..self.used].iter().any(Option::is_none)
            || self.records[self.used..].iter().any(Option::is_some) {
            return Err(C1AccuracyFault::Record);
        }
        let mut bits = self.baseline;
        let mut length = self.initial_len;
        for entry in &self.records[..self.used] {
            let entry = entry.as_ref().ok_or(C1AccuracyFault::Record)?;
            if entry.before_len != length || length >= self.capacity
                || entry.evicted_bits.is_some() != (length >= self.limit) {
                return Err(C1AccuracyFault::Record);
            }
            if let Some(evicted) = entry.evicted_bits {
                let front = if length == 0 { entry.appended_bits } else { bits[0] };
                if evicted != front { return Err(C1AccuracyFault::Record); }
                if length != 0 {
                    bits.copy_within(1..length, 0);
                    bits[length - 1] = entry.appended_bits;
                }
            } else {
                if length >= MAX_VALUES { return Err(C1AccuracyFault::Record); }
                bits[length] = entry.appended_bits;
                length += 1;
            }
        }
        if length != self.expected_len || bits != self.expected { return Err(C1AccuracyFault::Record); }
        Ok(())
    }

    pub(in crate::cell) fn emit_controls(&self, sink: &mut impl Sink)
        -> Result<(), C1CellValueFault>
    {
        let C1AccuracyRoute { owner, slot, allocation, capacity, limit, initial_len,
            expected_len, baseline, expected, records, used, completed_cycle,
            active_cycle, phase, first_fault, branch_ordinal } = self;
        if first_fault.is_some() { return Err(C1CellValueFault::Image); }
        sink.put(b"C1ACP001")?;
        for value in [*capacity, *limit, *initial_len, *expected_len] { word(sink, value)?; }
        for bits in baseline { sink.put(&bits.to_le_bytes())?; }
        for bits in expected { sink.put(&bits.to_le_bytes())?; }
        for record in records {
            match record {
                None => sink.put(&[0])?,
                Some(record) => {
                    let Record { before_len, appended_bits, evicted_bits } = record;
                    sink.put(&[1])?; word(sink, *before_len)?;
                    sink.put(&appended_bits.to_le_bytes())?;
                    match evicted_bits {
                        None => sink.put(&[0])?,
                        Some(bits) => { sink.put(&[1])?; sink.put(&bits.to_le_bytes())?; }
                    }
                }
            }
        }
        for value in [*used, *completed_cycle, *active_cycle] { word(sink, value)?; }
        sink.put(&[match phase {
            Phase::Ready => 1, Phase::Admitted => 2, Phase::Updated => 3,
            Phase::Complete => 4, Phase::Prepared => 5, Phase::Restored => 6, Phase::Poisoned => 7,
        }])?;
        sink.put(&[0])?; word(sink, *branch_ordinal)?;
        for identity in [self as *const Self as usize, *owner as usize, *slot as usize, *allocation as usize] {
            sink.identity(identity)?;
        }
        Ok(())
    }
}
