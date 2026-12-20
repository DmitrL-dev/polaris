//! Typed copies of 26 named Cell fields. The two queues and Tagger are separate.
//! Source proposal only: no full checkpoint, branch authority or C1 runner.
//! Requires the separately reviewed ndarray c1-storage-copy-v1 dependency patch.

use super::PolarRecurrentCell;
use ndarray::{Array, Array1, Array2, Dimension};
use ndarray::c1_storage_copy::{C1F32StorageLayout, C1StorageCopyError};
use std::mem::size_of;

const MAGIC: &[u8; 8] = b"C1CEL001";
const FIXED_AND_VECTOR_HEADER: usize = 105;
const MAX_HEAP_GRANT: usize = 500_000_000;
const MAX_CHECKPOINT_GRANT: usize = 200_000_000;
type Result<T> = std::result::Result<T, C1CellValueFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1CellValueFault {
    Platform, CaptureCycle, RestoreCycle, Owner, Overflow, Grant,
    Allocation, Capacity, Image, ImageLayout, BaselineMismatch,
    Storage(C1StorageCopyError),
}
impl From<C1StorageCopyError> for C1CellValueFault {
    fn from(error: C1StorageCopyError) -> Self { Self::Storage(error) }
}

/// Requested storage only, not allocator overhead, transient stack or RSS.
/// Outer accounting must add native state, every other section and named inline
/// owners without counting an embedded child owner twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1CellValueNeeds {
    pub(crate) array_storage_bytes: usize,
    pub(crate) direction_vector_bytes: usize,
    pub(crate) image_bytes: usize,
    pub(crate) baseline_heap_request: usize,
    pub(crate) restore_heap_request: usize,
    pub(crate) baseline_inline_bytes: usize,
    pub(crate) staged_inline_bytes: usize,
    pub(crate) bound_inline_bytes: usize,
    pub(crate) checkpoint_storage_request: usize,
}

#[derive(Clone, Copy)]
struct Fixed {
    d_model: usize, n_dir: usize, bptt_k: usize, max_recent_accuracy: usize,
    memory_size: usize, memory_ptr: usize, hunger_log_counter: u64,
    prediction_error: u32, learning_rate: u32, neural_hunger: u32,
    self_alpha: u32, learning_rate_mod: u32, myelin_sum_cache: Option<u32>,
}

struct FixedTargets<'a> {
    d_model: &'a mut usize, n_dir: &'a mut usize, bptt_k: &'a mut usize,
    max_recent_accuracy: &'a mut usize, memory_size: &'a mut usize,
    memory_ptr: &'a mut usize, hunger_log_counter: &'a mut u64,
    prediction_error: &'a mut f32, learning_rate: &'a mut f32,
    neural_hunger: &'a mut f32, self_alpha: &'a mut f32,
    learning_rate_mod: &'a mut f32,
    myelin_sum_cache: &'a mut std::cell::Cell<Option<f32>>,
}

fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(C1CellValueFault::Overflow)
}
fn times(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(C1CellValueFault::Overflow)
}
fn platform() -> Result<()> {
    if cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) { Ok(()) }
    else { Err(C1CellValueFault::Platform) }
}

impl Fixed {
    fn emit(&self, put: &mut impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        put(MAGIC)?;
        for value in [self.d_model, self.n_dir, self.bptt_k,
            self.max_recent_accuracy, self.memory_size, self.memory_ptr] {
            put(&(value as u64).to_le_bytes())?;
        }
        put(&self.hunger_log_counter.to_le_bytes())?;
        for value in [self.prediction_error, self.learning_rate, self.neural_hunger,
            self.self_alpha, self.learning_rate_mod] { put(&value.to_le_bytes())?; }
        put(&[u8::from(self.myelin_sum_cache.is_some())])?;
        put(&self.myelin_sum_cache.unwrap_or(0).to_le_bytes())?;
        Ok(())
    }
}

impl FixedTargets<'_> {
    fn commit(self, saved: Fixed) {
        *self.d_model = saved.d_model;
        *self.n_dir = saved.n_dir;
        *self.bptt_k = saved.bptt_k;
        *self.max_recent_accuracy = saved.max_recent_accuracy;
        *self.memory_size = saved.memory_size;
        *self.memory_ptr = saved.memory_ptr;
        *self.hunger_log_counter = saved.hunger_log_counter;
        *self.prediction_error = f32::from_bits(saved.prediction_error);
        *self.learning_rate = f32::from_bits(saved.learning_rate);
        *self.neural_hunger = f32::from_bits(saved.neural_hunger);
        *self.self_alpha = f32::from_bits(saved.self_alpha);
        *self.learning_rate_mod = f32::from_bits(saved.learning_rate_mod);
        // This restores the cache itself; it never calls a computing getter.
        self.myelin_sum_cache.set(saved.myelin_sum_cache.map(f32::from_bits));
    }
}

pub(super) fn array_image_bytes<D: Dimension>(array: &Array<f32, D>) -> Result<usize> {
    // rank:u8; shape:u64[rank]; strides:i64[rank]; backing/cap/offset/len:u64.
    let metadata = plus(33, times(16, array.ndim())?)?;
    plus(metadata, times(4, array.len())?)
}

pub(super) fn emit_array<D: Dimension>(array: &Array<f32, D>, layout: C1F32StorageLayout,
    put: &mut impl FnMut(&[u8]) -> Result<()>) -> Result<()>
{
    if !(1..=2).contains(&array.ndim()) { return Err(C1CellValueFault::ImageLayout); }
    put(&[array.ndim() as u8])?;
    for &length in array.shape() { put(&(length as u64).to_le_bytes())?; }
    for &stride in array.strides() { put(&(stride as i64).to_le_bytes())?; }
    for value in [layout.backing_len, layout.capacity, layout.logical_offset, array.len()] {
        put(&(value as u64).to_le_bytes())?;
    }
    // Only initialized logical values in ndarray's logical traversal order.
    // Hidden/spare storage is neither read as values nor included in this image.
    for value in array.iter() { put(&value.to_bits().to_le_bytes())?; }
    Ok(())
}

macro_rules! cell_arrays {
    (one: [$($one:ident),+]; two: [$($two:ident),+]) => {
        struct Values {
            fixed: Fixed, dir_mix: Vec<Array2<f32>>,
            $($one: Array1<f32>,)+ $($two: Array2<f32>,)+
        }
        struct View<'a> {
            fixed: Fixed, dir_mix: &'a Vec<Array2<f32>>,
            $($one: &'a Array1<f32>,)+ $($two: &'a Array2<f32>,)+
        }
        pub(super) struct Targets<'a> {
            fixed: FixedTargets<'a>, dir_mix: &'a mut Vec<Array2<f32>>,
            $($one: &'a mut Array1<f32>,)+ $($two: &'a mut Array2<f32>,)+
        }

        /// All native fields are named once in this disjoint mutable split.
        /// The cfg control slot is separate from the 29 native fields.
        #[cfg(feature = "c1-cell-transaction-v1")]
        pub(super) fn split_cell(target: &mut PolarRecurrentCell) -> C1CellParts<'_> {
            let owner = target as *const PolarRecurrentCell;
            let bptt_limit = target.bptt_k;
            let accuracy_limit = target.max_recent_accuracy;
            let PolarRecurrentCell {
                d_model, n_dir, dir_mix, $($one,)+ $($two,)+
                prediction_error, learning_rate, bptt_k, neural_hunger,
                hunger_log_counter, max_recent_accuracy, memory_size,
                memory_ptr, self_alpha, learning_rate_mod, myelin_sum_cache,
                bptt_history, recent_accuracy, tagger, c1_bptt,
            } = target;
            C1CellParts { owner, bptt_limit, accuracy_limit, bptt_history,
                recent_accuracy, tagger, slot: c1_bptt,
                values: Targets { dir_mix, $($one,)+ $($two,)+ fixed: FixedTargets {
                    d_model, n_dir, bptt_k, max_recent_accuracy, memory_size, memory_ptr,
                    hunger_log_counter, prediction_error, learning_rate, neural_hunger,
                    self_alpha, learning_rate_mod, myelin_sum_cache,
                } },
            }
        }

        impl<'a> View<'a> {
            fn from_cell(source: &'a PolarRecurrentCell) -> Self {
                // No '..': adding a native field requires an explicit decision.
                let PolarRecurrentCell {
                    d_model, n_dir, dir_mix, $($one,)+ $($two,)+
                    prediction_error, learning_rate, bptt_k, neural_hunger,
                    hunger_log_counter, max_recent_accuracy, memory_size,
                    memory_ptr, self_alpha, learning_rate_mod, myelin_sum_cache,
                    bptt_history: _, recent_accuracy: _, tagger: _,
                    #[cfg(feature = "c1-bptt-rewind-v1")]
                    c1_bptt: _,
                } = source;
                Self { dir_mix, $($one,)+ $($two,)+ fixed: Fixed {
                    d_model: *d_model, n_dir: *n_dir, bptt_k: *bptt_k,
                    max_recent_accuracy: *max_recent_accuracy,
                    memory_size: *memory_size, memory_ptr: *memory_ptr,
                    hunger_log_counter: *hunger_log_counter,
                    prediction_error: prediction_error.to_bits(),
                    learning_rate: learning_rate.to_bits(),
                    neural_hunger: neural_hunger.to_bits(), self_alpha: self_alpha.to_bits(),
                    learning_rate_mod: learning_rate_mod.to_bits(),
                    myelin_sum_cache: myelin_sum_cache.get().map(f32::to_bits),
                } }
            }

            fn needs(&self) -> Result<C1CellValueNeeds> {
                platform()?;
                let mut array_storage_bytes = 0;
                let mut image_bytes = FIXED_AND_VECTOR_HEADER;
                for array in self.dir_mix {
                    array_storage_bytes = plus(array_storage_bytes, array.c1_storage_layout()?.storage_bytes)?;
                    image_bytes = plus(image_bytes, array_image_bytes(array)?)?;
                }
                $(array_storage_bytes = plus(array_storage_bytes, self.$one.c1_storage_layout()?.storage_bytes)?;
                    image_bytes = plus(image_bytes, array_image_bytes(self.$one)?)?;)+
                $(array_storage_bytes = plus(array_storage_bytes, self.$two.c1_storage_layout()?.storage_bytes)?;
                    image_bytes = plus(image_bytes, array_image_bytes(self.$two)?)?;)+
                let direction_vector_bytes = times(self.dir_mix.capacity(), size_of::<Array2<f32>>())?;
                let restore_heap_request = plus(array_storage_bytes, direction_vector_bytes)?;
                let baseline_heap_request = plus(restore_heap_request, image_bytes)?;
                let baseline_inline_bytes = size_of::<C1CellValueCheckpoint>();
                let checkpoint_storage_request = plus(baseline_heap_request, baseline_inline_bytes)?;
                Ok(C1CellValueNeeds { array_storage_bytes, direction_vector_bytes, image_bytes,
                    baseline_heap_request, restore_heap_request, baseline_inline_bytes,
                    staged_inline_bytes: size_of::<C1StagedCellValues>(),
                    bound_inline_bytes: size_of::<C1BoundCellValues<'static>>(),
                    checkpoint_storage_request })
            }

            fn emit(&self, mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
                self.fixed.emit(&mut put)?;
                put(&(self.dir_mix.len() as u64).to_le_bytes())?;
                put(&(self.dir_mix.capacity() as u64).to_le_bytes())?;
                for array in self.dir_mix { emit_array(array, array.c1_storage_layout()?, &mut put)?; }
                $(emit_array(self.$one, self.$one.c1_storage_layout()?, &mut put)?;)+
                $(emit_array(self.$two, self.$two.c1_storage_layout()?, &mut put)?;)+
                Ok(())
            }

            fn copy_values(&self, heap_grant: usize) -> Result<Values> {
                // Aggregate check BEFORE the first allocation. Per-array limits
                // below are disjoint pieces of this sum, not fresh budgets.
                let needs = self.needs()?;
                if heap_grant > MAX_HEAP_GRANT || needs.restore_heap_request > heap_grant {
                    return Err(C1CellValueFault::Grant);
                }
                let mut dir_mix = Vec::new();
                dir_mix.try_reserve_exact(self.dir_mix.capacity()).map_err(|_| C1CellValueFault::Allocation)?;
                if dir_mix.capacity() != self.dir_mix.capacity() { return Err(C1CellValueFault::Capacity); }
                for array in self.dir_mix {
                    dir_mix.push(array.c1_try_clone_storage(array.c1_storage_layout()?.storage_bytes)?);
                }
                Ok(Values { fixed: self.fixed, dir_mix,
                    $($one: self.$one.c1_try_clone_storage(self.$one.c1_storage_layout()?.storage_bytes)?,)+
                    $($two: self.$two.c1_try_clone_storage(self.$two.c1_storage_layout()?.storage_bytes)?,)+
                })
            }

            fn matches(&self, expected: &[u8]) -> Result<()> {
                let mut cursor = 0;
                self.emit(|bytes| {
                    let end = plus(cursor, bytes.len())?;
                    if expected.get(cursor..end) != Some(bytes) { return Err(C1CellValueFault::Image); }
                    cursor = end;
                    Ok(())
                })?;
                if cursor != expected.len() { return Err(C1CellValueFault::Image); }
                Ok(())
            }
        }

        impl Values {
            fn view(&self) -> View<'_> {
                View { fixed: self.fixed, dir_mix: &self.dir_mix,
                    $($one: &self.$one,)+ $($two: &self.$two,)+ }
            }
        }
        impl<'a> Targets<'a> {
            fn from_cell(target: &'a mut PolarRecurrentCell) -> Self {
                let PolarRecurrentCell {
                    d_model, n_dir, dir_mix, $($one,)+ $($two,)+
                    prediction_error, learning_rate, bptt_k, neural_hunger,
                    hunger_log_counter, max_recent_accuracy, memory_size,
                    memory_ptr, self_alpha, learning_rate_mod, myelin_sum_cache,
                    bptt_history: _, recent_accuracy: _, tagger: _,
                    #[cfg(feature = "c1-bptt-rewind-v1")]
                    c1_bptt: _,
                } = target;
                Self { dir_mix, $($one,)+ $($two,)+ fixed: FixedTargets {
                    d_model, n_dir, bptt_k, max_recent_accuracy, memory_size, memory_ptr,
                    hunger_log_counter, prediction_error, learning_rate, neural_hunger,
                    self_alpha, learning_rate_mod, myelin_sum_cache,
                } }
            }
            fn commit(self, saved: Values) {
                *self.dir_mix = saved.dir_mix;
                $(*self.$one = saved.$one;)+ $(*self.$two = saved.$two;)+
                self.fixed.commit(saved.fixed);
            }
        }
    };
}

cell_arrays! {
    one: [gate_bias, h, last_input, predicted_next_h, self_state];
    two: [w_input, w_recurrent, sigma2_input, sigma2_recurrent, myelin, eligibility_trace, associative_memory]
}

/// A retained immutable value baseline; never native Cell Clone/serde/new.
/// The outer owner must keep the original Cell in the same slot, exclusively.
/// Pointer equality is checked but does not establish that lifetime discipline.
pub(crate) struct C1CellValueCheckpoint {
    owner: *const PolarRecurrentCell,
    value: Values,
    image: Vec<u8>,
    needs: C1CellValueNeeds,
}
pub(crate) struct C1StagedCellValues {
    owner: *const PolarRecurrentCell,
    value: Values,
    heap_request: usize,
}
pub(crate) struct C1BoundCellValues<'a> {
    target: Targets<'a>,
    value: Values,
}

#[cfg(feature = "c1-cell-transaction-v1")]
pub(super) struct C1CellParts<'a> {
    pub(super) owner: *const PolarRecurrentCell,
    pub(super) values: Targets<'a>,
    pub(super) bptt_history: &'a mut std::collections::VecDeque<super::ForwardSnapshot>,
    pub(super) recent_accuracy: &'a mut std::collections::VecDeque<f32>,
    pub(super) tagger: &'a mut crate::synaptic_tagging::SynapticTagger,
    pub(super) slot: &'a mut super::c1_bptt::C1BpttSlot,
    pub(super) bptt_limit: usize,
    pub(super) accuracy_limit: usize,
}

pub(crate) fn checkpoint_needs(source: &PolarRecurrentCell) -> Result<C1CellValueNeeds> {
    View::from_cell(source).needs()
}

impl C1CellValueCheckpoint {
    pub(crate) fn capture_at_c93(source: &PolarRecurrentCell, actual_cycle: usize,
        heap_grant: usize, checkpoint_grant: usize) -> Result<Self>
    {
        if actual_cycle != 93 { return Err(C1CellValueFault::CaptureCycle); }
        let view = View::from_cell(source);
        let needs = view.needs()?;
        if heap_grant > MAX_HEAP_GRANT || checkpoint_grant > MAX_CHECKPOINT_GRANT
            || needs.baseline_heap_request > heap_grant
            || needs.checkpoint_storage_request > checkpoint_grant
        { return Err(C1CellValueFault::Grant); }
        let mut image = Vec::new();
        image.try_reserve_exact(needs.image_bytes).map_err(|_| C1CellValueFault::Allocation)?;
        if image.capacity() != needs.image_bytes { return Err(C1CellValueFault::Capacity); }
        image.resize(needs.image_bytes, 0);
        let mut cursor = 0;
        view.emit(|bytes| {
            let end = plus(cursor, bytes.len())?;
            image.get_mut(cursor..end).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(bytes);
            cursor = end;
            Ok(())
        })?;
        if cursor != image.len() { return Err(C1CellValueFault::ImageLayout); }
        let value = view.copy_values(needs.restore_heap_request)?;
        value.view().matches(&image).map_err(|_| C1CellValueFault::BaselineMismatch)?;
        Ok(Self { owner: source, value, image, needs })
    }

    pub(crate) fn canonical_bytes(&self) -> &[u8] { &self.image }
    pub(crate) fn needs(&self) -> C1CellValueNeeds { self.needs }

    /// Current declared values only; no capture, storage clone or admission.
    pub(crate) fn current_image_bytes(&self, source: &PolarRecurrentCell) -> Result<usize> {
        platform()?;
        if !std::ptr::eq(self.owner, source) { return Err(C1CellValueFault::Owner); }
        let bytes = View::from_cell(source).needs()?.image_bytes;
        if bytes > MAX_CHECKPOINT_GRANT { return Err(C1CellValueFault::Grant); }
        Ok(bytes)
    }

    pub(crate) fn current_image_into(&self, source: &PolarRecurrentCell,
        output: &mut [u8]) -> Result<()>
    {
        let bytes = self.current_image_bytes(source)?;
        if output.len() != bytes { return Err(C1CellValueFault::ImageLayout); }
        let mut cursor = 0;
        View::from_cell(source).emit(|chunk| {
            let end = plus(cursor, chunk.len())?;
            output.get_mut(cursor..end).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(chunk);
            cursor = end;
            Ok(())
        })?;
        if cursor != output.len() { return Err(C1CellValueFault::ImageLayout); }
        Ok(())
    }

    /// External bytes only select this retained baseline; they are not decoded
    /// into a native Cell. The outer transaction must latch all failures.
    pub(crate) fn prepare_restore(&self, expected: &[u8], heap_grant: usize) -> Result<C1StagedCellValues> {
        if expected != self.image.as_slice() { return Err(C1CellValueFault::Image); }
        let view = self.value.view();
        if view.needs()? != self.needs { return Err(C1CellValueFault::BaselineMismatch); }
        view.matches(&self.image).map_err(|_| C1CellValueFault::BaselineMismatch)?;
        let value = view.copy_values(heap_grant)?;
        value.view().matches(&self.image).map_err(|_| C1CellValueFault::BaselineMismatch)?;
        Ok(C1StagedCellValues { owner: self.owner, value, heap_request: self.needs.restore_heap_request })
    }

    pub(crate) fn matches_current(&self, source: &PolarRecurrentCell) -> Result<()> {
        if !std::ptr::eq(self.owner, source) { return Err(C1CellValueFault::Owner); }
        View::from_cell(source).matches(&self.image)
    }
}

impl C1StagedCellValues {
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(super) fn bind_parts<'a>(self, owner: *const PolarRecurrentCell,
        target: Targets<'a>, actual_cycle: usize) -> Result<C1BoundCellValues<'a>>
    {
        if actual_cycle != 95 { return Err(C1CellValueFault::RestoreCycle); }
        if !std::ptr::eq(self.owner, owner) { return Err(C1CellValueFault::Owner); }
        Ok(C1BoundCellValues { target, value: self.value })
    }
    pub(crate) fn bind_to(self, target: &mut PolarRecurrentCell, actual_cycle: usize)
        -> Result<C1BoundCellValues<'_>>
    {
        if actual_cycle != 95 { return Err(C1CellValueFault::RestoreCycle); }
        if !std::ptr::eq(self.owner, target) { return Err(C1CellValueFault::Owner); }
        Ok(C1BoundCellValues { target: Targets::from_cell(target), value: self.value })
    }
}
impl C1BoundCellValues<'_> {
    /// Partial commit only: the BPTT queue, accuracy queue and Tagger are untouched.
    /// Their preflights/restores and every other section belong to the future
    /// whole-state binder. Panic/abort is terminal; Drop is not a rollback.
    pub(crate) fn commit_values_only(self) { self.target.commit(self.value); }
}

#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) mod control_frame;

#[cfg(test)]
mod tests;
