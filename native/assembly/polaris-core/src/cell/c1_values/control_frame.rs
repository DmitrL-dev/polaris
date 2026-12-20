//! Retained Values graph, not an image substituted for that graph.
use super::*;
use crate::cell::c1_transaction::control_frame::{Sink, word};

pub(crate) fn emit_needs(value: &C1CellValueNeeds, sink: &mut impl Sink) -> Result<()> {
    let C1CellValueNeeds { array_storage_bytes, direction_vector_bytes, image_bytes,
        baseline_heap_request, restore_heap_request, baseline_inline_bytes,
        staged_inline_bytes, bound_inline_bytes, checkpoint_storage_request } = value;
    for value in [*array_storage_bytes, *direction_vector_bytes, *image_bytes,
        *baseline_heap_request, *restore_heap_request, *baseline_inline_bytes,
        *staged_inline_bytes, *bound_inline_bytes, *checkpoint_storage_request] { word(sink, value)?; }
    Ok(())
}

fn array_identity<D: Dimension>(array: &Array<f32, D>, sink: &mut impl Sink) -> Result<()> {
    sink.identity(array as *const Array<f32, D> as usize)?;
    sink.identity(array.as_ptr() as usize)
}

impl C1CellValueCheckpoint {
    pub(in crate::cell) fn control_preflight(&self, source: &PolarRecurrentCell) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, source) { return Err(C1CellValueFault::Owner); }
        if self.value.view().needs()? != self.needs { return Err(C1CellValueFault::BaselineMismatch); }
        if self.image.len() != self.needs.image_bytes { return Err(C1CellValueFault::BaselineMismatch); }
        self.value.view().matches(&self.image).map_err(|fault| match fault {
            C1CellValueFault::Image => C1CellValueFault::BaselineMismatch,
            other => other,
        })
    }

    pub(in crate::cell) fn emit_controls(&self, sink: &mut impl Sink) -> Result<()> {
        let C1CellValueCheckpoint { owner, value, image, needs } = self;
        let Values { fixed, dir_mix, gate_bias, h, last_input, predicted_next_h,
            self_state, w_input, w_recurrent, sigma2_input, sigma2_recurrent,
            myelin, eligibility_trace, associative_memory } = value;
        let Fixed { d_model: _, n_dir: _, bptt_k: _, max_recent_accuracy: _,
            memory_size: _, memory_ptr: _, hunger_log_counter: _, prediction_error: _,
            learning_rate: _, neural_hunger: _, self_alpha: _, learning_rate_mod: _, myelin_sum_cache: _ } = fixed;
        sink.put(b"C1VCP001")?; emit_needs(needs, sink)?;
        word(sink, image.len())?; word(sink, image.capacity())?; sink.put(image)?;
        let length = value.view().needs()?.image_bytes;
        word(sink, length)?;
        let start = sink.position();
        value.view().emit(|bytes| sink.put(bytes))?;
        if sink.position().checked_sub(start) != Some(length) { return Err(C1CellValueFault::ImageLayout); }
        for identity in [self as *const Self as usize, *owner as usize,
            value as *const Values as usize, image.as_ptr() as usize,
            dir_mix as *const Vec<Array2<f32>> as usize, dir_mix.as_ptr() as usize] {
            sink.identity(identity)?;
        }
        for array in dir_mix { array_identity(array, sink)?; }
        for array in [gate_bias, h, last_input, predicted_next_h, self_state] { array_identity(array, sink)?; }
        for array in [w_input, w_recurrent, sigma2_input, sigma2_recurrent, myelin,
            eligibility_trace, associative_memory] { array_identity(array, sink)?; }
        Ok(())
    }
}
