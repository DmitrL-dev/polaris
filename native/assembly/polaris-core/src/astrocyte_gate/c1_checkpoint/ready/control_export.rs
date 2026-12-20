//! Immutable readback of ReadyControl private storage, scoped to checkpoint.
use super::*;
use super::super::controls::{ControlSink, put_needs, put_option_usize,
    put_optional_witness, put_usize};

fn put_storage(sink: &mut impl ControlSink, storage: &Storage) -> Result<()> {
    let Storage { pointer, length, capacity } = *storage;
    sink.identity(pointer)?; put_usize(sink, length)?; put_usize(sink, capacity)
}

fn put_astro_ready(sink: &mut impl ControlSink, value: &AstroReady) -> Result<()> {
    let AstroReady { head, calcium, counts, initial, expected, inverse } = value;
    put_option_usize(sink, *head)?;
    for storage in [calcium, counts, initial, expected, inverse] {
        put_storage(sink, storage)?;
    }
    Ok(())
}

impl ReadyControl {
    pub(in crate::astrocyte_gate::c1_checkpoint) fn emit_control(
        &self, sink: &mut impl ControlSink) -> Result<()>
    {
        let ReadyControl { slots, needs, image, arena, shadow,
            astro, original_last } = self;
        for slot in slots { sink.identity(*slot)?; }
        put_needs(sink, needs)?;
        for storage in [image, arena, shadow] { put_storage(sink, storage)?; }
        match astro {
            None => sink.put(&[0])?,
            Some(value) => { sink.put(&[1])?; put_astro_ready(sink, value)?; }
        }
        put_optional_witness(sink, *original_last)
    }
}
