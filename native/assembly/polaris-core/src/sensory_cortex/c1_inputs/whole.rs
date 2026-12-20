//! Same-process immutable retention of all native Cortex fields plus a bounded
//! logical fingerprint. No owner replacement, clone, reconstruction or unfreeze.
use super::SensoryCortex;
use crate::tokenizer::c1_fingerprint::{
    append_tokenizer, C1Fingerprint, C1FingerprintFault, C1RawHasher,
};
use ndarray::Array2;

const CORTEX_DOMAIN: &[u8] = b"Polaris/C1/cortex-state/v1\0";
const MAX_ENCODED_BYTES: u64 = 200_000_000;

/// This local ceiling is NOT admission against the entire checkpoint/attempt.
/// The complete controller must also bind this Cortex to the sole source at C93.
pub(super) struct C1RetainedCortex<'cortex> {
    source: &'cortex SensoryCortex,
    fingerprint: C1Fingerprint,
}

impl<'cortex> C1RetainedCortex<'cortex> {
    pub(super) fn capture(source: &'cortex SensoryCortex) -> Result<Self, C1FingerprintFault> {
        let fingerprint = fingerprint(source, MAX_ENCODED_BYTES)?;
        Ok(Self { source, fingerprint })
    }

    pub(super) fn validate(&self) -> Result<(), C1FingerprintFault> {
        if fingerprint(self.source, MAX_ENCODED_BYTES)? != self.fingerprint {
            return Err(C1FingerprintFault::StateChanged);
        }
        Ok(())
    }

    // Only the parent bank may obtain the native immutable source. The bank
    // exposes prescribed rows/metadata, never this reference, to crate callers.
    pub(super) fn source(&self) -> &'cortex SensoryCortex { self.source }

    pub(super) fn hash(&self) -> [u8; 32] { self.fingerprint.digest }

    pub(super) fn encoded_bytes(&self) -> u64 { self.fingerprint.encoded_bytes }
}

fn append_array(source: &Array2<f32>, out: &mut C1RawHasher) -> Result<(), C1FingerprintFault> {
    out.tag(2)?; // rank
    out.tag(1)?; // fixed dtype code: IEEE-754 binary32 raw bits
    out.usize(source.nrows())?;
    out.usize(source.ncols())?;
    out.usize(source.len())?;
    out.isize(source.strides()[0])?;
    out.isize(source.strides()[1])?;
    out.ensure_items(source.len(), 4)?;
    // Logical order and strides, not a normalized/copied contiguous matrix.
    // Unused backing storage/offset metadata stay in the retained original.
    for value in source.iter() { out.f32(*value)?; }
    Ok(())
}

fn fingerprint(source: &SensoryCortex, limit: u64) -> Result<C1Fingerprint, C1FingerprintFault> {
    let SensoryCortex {
        tokenizer, embedding, prediction_head, text_buffer, position, d_model,
        total_tokens_processed, correct_predictions, recent_correct, recent_total,
        corpus_accumulator, prediction_confidence, skip_streak, max_skip_streak,
        last_predicted_id, tokens_skipped, tokens_propagated,
    } = source;
    let mut out = C1RawHasher::new(limit);
    out.bytes(CORTEX_DOMAIN)?;
    out.tag(1)?; append_tokenizer(tokenizer, &mut out)?;
    out.tag(2)?; append_array(embedding, &mut out)?;
    out.tag(3)?; append_array(prediction_head, &mut out)?;
    out.tag(4)?;
    out.usize(text_buffer.len())?;
    out.usize(text_buffer.capacity())?;
    out.ensure_items(text_buffer.len(), 8)?;
    for token in text_buffer { out.usize(*token)?; }
    out.tag(5)?; out.usize(*position)?;
    out.tag(6)?; out.usize(*d_model)?;
    out.tag(7)?; out.usize(*total_tokens_processed)?;
    out.tag(8)?; out.usize(*correct_predictions)?;
    out.tag(9)?; out.usize(*recent_correct)?;
    out.tag(10)?; out.usize(*recent_total)?;
    out.tag(11)?; out.string(corpus_accumulator)?;
    // Unused/native-state NaN, infinities and signed zero remain raw. The
    // separate six selected input rows retain their own finite-value gate.
    out.tag(12)?; out.f32(*prediction_confidence)?;
    out.tag(13)?; out.usize(*skip_streak)?;
    out.tag(14)?; out.usize(*max_skip_streak)?;
    out.tag(15)?; out.option_usize(*last_predicted_id)?;
    out.tag(16)?; out.usize(*tokens_skipped)?;
    out.tag(17)?; out.usize(*tokens_propagated)?;
    Ok(out.finish())
}

#[cfg(test)]
mod tests;
