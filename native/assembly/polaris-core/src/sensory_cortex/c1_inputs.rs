//! Retain the original immutable Cortex and bind six prescribed raw input rows.
//! Full logical field fingerprint plus retained opaque storage; not a portable
//! checkpoint or proof of source birth/C93 provenance. No source reconstruction.
use super::SensoryCortex;
use crate::tokenizer::c1_fingerprint::C1FingerprintFault;
use ndarray::Array1;
use sha2::{Digest, Sha256};

mod whole;
mod assignment;
use whole::C1RetainedCortex;

const WIDTH: usize = 1024;
const CLASSES: usize = 6;
const ROW_BYTES: usize = WIDTH * 4;
const SYMBOLS: [&str; CLASSES] = ["q", "x", "z", "k", "v", "w"];
const TOKENS: [usize; CLASSES] = [3, 33, 35, 21, 31, 32];
const COMBINED: &str = "qxzkvwqxzkvwqxzkvw";
const COMBINED_IDS: [usize; 18] = [3, 33, 35, 21, 31, 32,
    3, 33, 35, 21, 31, 32, 3, 33, 35, 21, 31, 32];
const ROW_DOMAIN: &[u8] = b"Polaris/C1/input-row/v1\0";
const BANK_DOMAIN: &[u8] = b"Polaris/C1/input-bank/v1\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FrozenInputFault {
    CortexWidth, EmbeddingWidth, VocabularyShape, TokenRange, Tokenization,
    Class, TaskStep, OrganismCycle, InputWidth, Nonfinite, BranchAssignment,
    RowChanged, BankChanged, RawBufferLength, CortexFingerprint(C1FingerprintFault),
}

impl From<C1FingerprintFault> for C1FrozenInputFault {
    fn from(fault: C1FingerprintFault) -> Self { Self::CortexFingerprint(fault) }
}

/// The borrow keeps the provided original alive and prevents safe mutation.
/// The complete controller must establish that this is the sole source's
/// Cortex at C93. This type cannot establish that provenance by itself.
/// No Clone, serde, Default, mutable getter, native getter or unfreeze API.
pub(crate) struct C1FrozenInputs<'cortex> {
    cortex: C1RetainedCortex<'cortex>,
    row_hashes: [[u8; 32]; CLASSES],
    bank_hash: [u8; 32],
    vocabulary_rows: usize,
}

/// A checked task input owned by this handle and borrowed from one bank's
/// authority. Repeated calls/branch order still require the attempt controller.
pub(crate) struct C1TaskInput<'bank, 'cortex> {
    bank: &'bank C1FrozenInputs<'cortex>,
    input: Array1<f32>,
    class: usize,
    task_t: usize,
    before_cycle: usize,
}

/// Fresh metadata from the held task and retained logical Cortex state.
/// This is an observation, not source-birth/C93 provenance or a release permit.
/// Opaque HashMap/ndarray storage remains in the original borrowed owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1TaskInputReadback {
    pub(crate) organism_cycle: usize,
    pub(crate) task_t: usize,
    pub(crate) class: usize,
    pub(crate) before_cycle: usize,
    pub(crate) row_hash: [u8; 32],
    pub(crate) bank_hash: [u8; 32],
    pub(crate) cortex_hash: [u8; 32],
    pub(crate) cortex_encoded_bytes: u64,
}

impl<'cortex> C1FrozenInputs<'cortex> {
    /// Read-only with respect to Cortex. The native tokenizer allocates local
    /// temporaries; the outer budget/ledger must cover them and any abort.
    /// Errors are terminal for the attempt; this Result does not enforce that.
    pub(crate) fn capture(cortex: &'cortex SensoryCortex) -> Result<Self, C1FrozenInputFault> {
        validate_shape(cortex)?;
        let retained = C1RetainedCortex::capture(cortex)?;
        // Fixed acceptance checks, not a search for alternative symbols.
        for class in 0..CLASSES {
            if cortex.tokenizer.encode(SYMBOLS[class]).as_slice() != &[TOKENS[class]] {
                return Err(C1FrozenInputFault::Tokenization);
            }
        }
        // v6's final concatenation test: the six-symbol string repeated three
        // times, NOT six independently repeated symbols. UNK is not forbidden.
        if cortex.tokenizer.encode(COMBINED).as_slice() != &COMBINED_IDS[..] {
            return Err(C1FrozenInputFault::Tokenization);
        }
        let row_hashes = source_hashes(cortex)?;
        retained.validate()?;
        Ok(Self { cortex: retained, row_hashes, bank_hash: bank_digest(&row_hashes),
            vocabulary_rows: cortex.embedding.nrows() })
    }

    /// Digest of this input bank only, not the whole Cortex/Tokenizer state.
    pub(crate) fn bank_hash(&self) -> [u8; 32] { self.bank_hash }

    /// Metadata of the retained full logical state. Does not release its source.
    pub(crate) fn cortex_hash(&self) -> [u8; 32] { self.cortex.hash() }

    /// Canonical stream length, not allocated bytes, RSS or attempt admission.
    pub(crate) fn cortex_encoded_bytes(&self) -> u64 { self.cortex.encoded_bytes() }

    /// Fresh full-state/row validation for checkpoint/sham observations, also
    /// after the last suffix cycle. Cached metadata alone is not that check.
    pub(crate) fn checked_cortex_state(&self) -> Result<([u8; 32], u64), C1FrozenInputFault> {
        self.validate_source()?;
        Ok((self.cortex.hash(), self.cortex.encoded_bytes()))
    }

    pub(crate) fn row_hash(&self, class: usize) -> Result<[u8; 32], C1FrozenInputFault> {
        check_class(class)?;
        Ok(self.row_hashes[class])
    }

    fn validate_source(&self) -> Result<(), C1FrozenInputFault> {
        self.cortex.validate()?;
        let cortex = self.cortex.source();
        validate_shape(cortex)?;
        if cortex.embedding.nrows() != self.vocabulary_rows {
            return Err(C1FrozenInputFault::VocabularyShape);
        }
        let current = source_hashes(cortex)?;
        if current != self.row_hashes { return Err(C1FrozenInputFault::RowChanged); }
        if bank_digest(&current) != self.bank_hash { return Err(C1FrozenInputFault::BankChanged); }
        Ok(())
    }

    /// Export exactly 4096 raw little-endian bytes for one row to a caller's
    /// already reserved buffer. Every fallible check precedes the first write.
    pub(crate) fn copy_raw_row(
        &self, class: usize, out: &mut [u8],
    ) -> Result<(), C1FrozenInputFault> {
        check_class(class)?;
        if out.len() != ROW_BYTES { return Err(C1FrozenInputFault::RawBufferLength); }
        self.validate_source()?;
        for (value, bytes) in self.cortex.source().embedding.row(TOKENS[class]).iter().zip(out.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&value.to_bits().to_le_bytes());
        }
        Ok(())
    }

    /// The native embedding getter is reached only after all fixed token IDs
    /// have been range-checked. Its normal owned row copy is retained by the
    /// handle; no caller-provided array can be inserted into this constructor.
    pub(crate) fn prepare_input<'bank>(
        &'bank self, task_t: usize, class: usize,
    ) -> Result<C1TaskInput<'bank, 'cortex>, C1FrozenInputFault> {
        let before_cycle = expected_before_cycle(task_t, class)?;
        self.validate_source()?;
        let input = self.cortex.source().get_embedding(TOKENS[class]);
        if hash_row(input.iter().copied())? != self.row_hashes[class] {
            return Err(C1FrozenInputFault::RowChanged);
        }
        Ok(C1TaskInput { bank: self, input, class, task_t, before_cycle })
    }
}

impl C1TaskInput<'_, '_> {
    /// Validate the immediate successor of this exact task's before-cycle.
    /// The existing functional-view validator rechecks all logical Cortex
    /// fields, all bank rows and this input's raw bits; no native cycle runs.
    pub(crate) fn checked_after_cycle(
        &self, actual_after_cycle: usize,
    ) -> Result<C1TaskInputReadback, C1FrozenInputFault> {
        let before = actual_after_cycle.checked_sub(1)
            .ok_or(C1FrozenInputFault::OrganismCycle)?;
        self.checked_before_cycle(before)?;
        Ok(C1TaskInputReadback {
            organism_cycle: actual_after_cycle, task_t: self.task_t,
            class: self.class, before_cycle: self.before_cycle,
            row_hash: self.bank.row_hashes[self.class], bank_hash: self.bank.bank_hash,
            cortex_hash: self.bank.cortex.hash(),
            cortex_encoded_bytes: self.bank.cortex.encoded_bytes(),
        })
    }

    /// The only functional view. No branch/class metadata is forwarded into
    /// run_cycle_impl; only the already prescribed input bytes enter it.
    pub(crate) fn checked_before_cycle(
        &self, actual_before_cycle: usize,
    ) -> Result<&Array1<f32>, C1FrozenInputFault> {
        let expected = expected_before_cycle(self.task_t, self.class)?;
        if self.before_cycle != expected || actual_before_cycle != expected {
            return Err(C1FrozenInputFault::OrganismCycle);
        }
        self.bank.validate_source()?;
        if hash_row(self.input.iter().copied())? != self.bank.row_hashes[self.class] {
            return Err(C1FrozenInputFault::RowChanged);
        }
        Ok(&self.input)
    }
}

fn check_class(class: usize) -> Result<(), C1FrozenInputFault> {
    if class >= CLASSES { Err(C1FrozenInputFault::Class) } else { Ok(()) }
}

fn expected_before_cycle(task_t: usize, class: usize) -> Result<usize, C1FrozenInputFault> {
    check_class(class)?;
    match task_t {
        88 => Ok(93),
        89 if class == 0 => Ok(94),
        _ => Err(C1FrozenInputFault::TaskStep),
    }
}

fn validate_shape(cortex: &SensoryCortex) -> Result<(), C1FrozenInputFault> {
    if cortex.d_model != WIDTH { return Err(C1FrozenInputFault::CortexWidth); }
    if cortex.embedding.ncols() != WIDTH { return Err(C1FrozenInputFault::EmbeddingWidth); }
    if cortex.embedding.nrows() != cortex.tokenizer.vocab_size() {
        return Err(C1FrozenInputFault::VocabularyShape);
    }
    if TOKENS.iter().any(|&token| token >= cortex.embedding.nrows()) {
        return Err(C1FrozenInputFault::TokenRange);
    }
    Ok(())
}

fn source_hashes(cortex: &SensoryCortex) -> Result<[[u8; 32]; CLASSES], C1FrozenInputFault> {
    // Keep this check inside the helper as well: row indexing must not become
    // an implicit fallback or an unchecked out-of-bounds access in future use.
    validate_shape(cortex)?;
    let mut rows = [[0u8; 32]; CLASSES];
    for class in 0..CLASSES {
        rows[class] = hash_row(cortex.embedding.row(TOKENS[class]).iter().copied())?;
    }
    Ok(rows)
}

fn hash_row(values: impl IntoIterator<Item = f32>) -> Result<[u8; 32], C1FrozenInputFault> {
    let mut hash = Sha256::new();
    hash.update(ROW_DOMAIN);
    hash.update((WIDTH as u64).to_le_bytes());
    let mut count = 0usize;
    for value in values {
        if count == WIDTH { return Err(C1FrozenInputFault::InputWidth); }
        if !value.is_finite() { return Err(C1FrozenInputFault::Nonfinite); }
        hash.update(value.to_bits().to_le_bytes());
        count += 1;
    }
    if count != WIDTH { return Err(C1FrozenInputFault::InputWidth); }
    Ok(hash.finalize().into())
}

fn bank_digest(rows: &[[u8; 32]; CLASSES]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(BANK_DOMAIN);
    hash.update((WIDTH as u64).to_le_bytes());
    hash.update((CLASSES as u64).to_le_bytes());
    for class in 0..CLASSES {
        hash.update([class as u8, SYMBOLS[class].as_bytes()[0]]);
        hash.update((TOKENS[class] as u64).to_le_bytes());
        hash.update(rows[class]);
    }
    hash.finalize().into()
}

#[cfg(test)]
mod tests;
