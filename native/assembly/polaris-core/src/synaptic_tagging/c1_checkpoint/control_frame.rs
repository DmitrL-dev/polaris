//! Retained Tagger declared graph and separate logical identity observations.
use super::*;
use crate::cell::c1_transaction::control_frame::Sink;
use crate::cell::c1_values::C1CellValueFault;

fn sink_fault(fault: C1CellValueFault) -> C1TaggerFault {
    match fault {
        C1CellValueFault::Overflow => C1TaggerFault::Overflow,
        C1CellValueFault::Grant => C1TaggerFault::Grant,
        C1CellValueFault::ImageLayout => C1TaggerFault::Image,
        _ => C1TaggerFault::Image,
    }
}

pub(crate) fn emit_needs(value: &C1TaggerNeeds, sink: &mut impl Sink) -> Result<()> {
    let C1TaggerNeeds { table_request_bound, capture_vector_request, image_bytes,
        baseline_request_bound, staging_request_bound } = value;
    for value in [*table_request_bound, *capture_vector_request, *image_bytes,
        *baseline_request_bound, *staging_request_bound] {
        sink.put(&(value as u64).to_le_bytes()).map_err(sink_fault)?;
    }
    Ok(())
}

impl C1TaggerCheckpoint {
    pub(crate) fn control_preflight(&self, source: &SynapticTagger) -> Result<()> {
        if !std::ptr::eq(self.owner, source) { return Err(C1TaggerFault::Owner); }
        if checkpoint_needs(&self.value)? != self.needs { return Err(C1TaggerFault::LogicalMismatch); }
        if self.image.len() != self.needs.image_bytes { return Err(C1TaggerFault::Image); }
        matches_image(&self.value, &self.image)
    }

    pub(crate) fn emit_controls(&self, sink: &mut impl Sink) -> Result<()> {
        let C1TaggerCheckpoint { owner, value, image, needs } = self;
        let SynapticTagger { tags, total_tagged: _, total_captured: _, total_evaporated: _,
            last_captures, c1_origin: _ } = value;
        sink.put(b"C1TCP001").map_err(sink_fault)?; emit_needs(needs, sink)?;
        for number in [image.len(), image.capacity()] {
            sink.put(&(number as u64).to_le_bytes()).map_err(sink_fault)?;
        }
        sink.put(image).map_err(sink_fault)?;
        sink.put(&(needs.image_bytes as u64).to_le_bytes()).map_err(sink_fault)?;
        let start = sink.position();
        emit(value, |bytes| sink.put(bytes).map_err(sink_fault))?;
        if sink.position().checked_sub(start) != Some(needs.image_bytes) { return Err(C1TaggerFault::Image); }
        for identity in [self as *const Self as usize, *owner as usize,
            value as *const SynapticTagger as usize, image.as_ptr() as usize,
            tags as *const std::collections::HashMap<(usize, usize), Tag> as usize,
            last_captures as *const Vec<Capture> as usize, last_captures.as_ptr() as usize] {
            sink.identity(identity).map_err(sink_fault)?;
        }
        for (key, tag) in tags {
            sink.identity(key as *const (usize, usize) as usize).map_err(sink_fault)?;
            sink.identity(tag as *const Tag as usize).map_err(sink_fault)?;
        }
        Ok(())
    }
}
