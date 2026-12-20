//! Explicit logical values and numerical layout; never raw padding or heap identity.
use super::super::*;
use super::Check;
use crate::c1_replay_rng::{route_frame::RouteWriter, secondary::C1SecondaryRoute};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(super) const IMAGE_LIMIT: usize = 262_144;
const FILE_LIMIT: usize = 180_000_000; // leaves 20 MB of the 200 MB cap for runner evidence

pub(super) fn image(field: &FieldCognition) -> Check<Vec<u8>> {
    if field.action_owner.is_bound() { return Err("INCONCLUSIVE_SETUP: bound owner".into()); }
    field.nca.validate_cpu_layout().map_err(|e| format!("INCONCLUSIVE_SETUP: layout {e:?}"))?;
    let held = super::super::c1_checkpoint::C1FieldImage::capture(field, IMAGE_LIMIT)
        .map_err(|e| format!("INCONCLUSIVE_SETUP: component image {e:?}"))?;
    let mut out = b"C1COI001".to_vec();
    append_bytes(&mut out, held.canonical_bytes());
    // C1FLD001 explicitly traverses every declared logical field. Record actual
    // ndarray strides separately. Clone arms do
    // not share allocation identities; pointers, spare bytes and padding are
    // deliberately not claimed as equal or read as initialized data.
    let n = &field.nca;
    layout(&mut out, &n.grid)?;
    layout(&mut out, &n.perception_w)?;
    layout(&mut out, &n.update_w)?;
    layout(&mut out, &n.percept_kernels)?;
    if let Some(c) = &n.compose {
        layout(&mut out, &c.wa)?; layout(&mut out, &c.wb)?; layout(&mut out, &c.wout)?;
    }
    if let Some(v) = &field.forward_model.next_prediction { layout(&mut out, v)?; }
    append_bytes(&mut out, &ring(&field.forward_model.actual_history));
    for v in &field.forward_model.actual_history { layout(&mut out, v)?; }
    if out.len() > IMAGE_LIMIT { return Err("INCONCLUSIVE_SETUP: oracle image limit".into()); }
    Ok(out)
}

fn layout<D: ndarray::Dimension>(out: &mut Vec<u8>, array: &ndarray::Array<f32, D>) -> Check<()> {
    if !array.is_standard_layout() || array.as_slice().is_none() {
        return Err("INCONCLUSIVE_SETUP: nonstandard oracle array".into());
    }
    out.extend_from_slice(&(array.ndim() as u64).to_le_bytes());
    out.extend_from_slice(&(array.len() as u64).to_le_bytes());
    for &d in array.shape() { out.extend_from_slice(&(d as u64).to_le_bytes()); }
    for &d in array.strides() { out.extend_from_slice(&(d as i64).to_le_bytes()); }
    Ok(())
}

pub(super) fn snapshot(field: &FieldCognition, probes: &VecDeque<Array1<f32>>) -> Check<Vec<u8>> {
    let mut out = b"C1CST001".to_vec();
    append_bytes(&mut out, &image(field)?);
    append_bytes(&mut out, &ring(probes));
    Ok(out)
}

pub(super) fn append_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

pub(super) fn vector(values: &Array1<f32>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values { out.extend_from_slice(&value.to_bits().to_le_bytes()); }
    out
}

pub(super) fn states(values: &[Array1<f32>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values { append_bytes(&mut out, &vector(value)); }
    out
}

pub(super) fn ring(values: &VecDeque<Array1<f32>>) -> Vec<u8> {
    let mut out = Vec::new();
    // Consumers use ordered elements, len/front and push/pop. Allocation
    // capacity and the physical ring split are not semantic equality fields.
    // Allocation/resource failure remains INCONCLUSIVE, never a passed sham.
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values { append_bytes(&mut out, &vector(value)); }
    out
}

pub(super) fn receipt(value: &EffectivePerceptReceipt) -> Vec<u8> {
    let mut out = Vec::new();
    append_bytes(&mut out, value.learning_contract().as_bytes());
    append_bytes(&mut out, &vector(value.seed()));
    let FieldPerceptShape { height, width, state_channels } = value.shape();
    let FieldForwardConfig { effective_settle_steps, effective_input_gain_bits,
        effective_microcycles } = value.config();
    for v in [height as u64, width as u64, state_channels as u64,
        effective_settle_steps as u64, effective_input_gain_bits as u64,
        effective_microcycles as u64] { out.extend_from_slice(&v.to_le_bytes()); }
    let FieldPerceptSources { heard, reafferent, text_blended } = value.sources();
    out.push(match heard { HeardPerceptSource::None => 0, HeardPerceptSource::ExternalHeard => 1,
        HeardPerceptSource::InjectedCausalProbe => 2 });
    out.extend_from_slice(&[reafferent as u8, text_blended as u8]);
    out
}

pub(super) fn trace(route: &C1SecondaryRoute) -> Check<Vec<u8>> {
    let mut count = RouteWriter::measure();
    route.append_readback(&mut count).map_err(|e| format!("INCONCLUSIVE: trace measure {e:?}"))?;
    let size = count.finish().map_err(|e| format!("INCONCLUSIVE: trace size {e:?}"))?;
    let mut bytes = vec![0; size];
    let mut out = RouteWriter::output(&mut bytes, size)
        .map_err(|e| format!("INCONCLUSIVE: trace buffer {e:?}"))?;
    route.append_readback(&mut out).map_err(|e| format!("INCONCLUSIVE: trace export {e:?}"))?;
    out.finish().map_err(|e| format!("INCONCLUSIVE: trace finish {e:?}"))?;
    Ok(bytes)
}

pub(super) struct Files {
    root: PathBuf,
    written: usize,
    started: Instant,
}
impl Files {
    pub(super) fn create(path: &Path) -> Check<Self> {
        if !path.is_absolute() || path.exists() { return Err("INCONCLUSIVE_SETUP: output must be fresh absolute path".into()); }
        for parent in path.ancestors().skip(1) {
            if parent.symlink_metadata().map_err(|e| e.to_string())?.file_type().is_symlink() {
                return Err("INCONCLUSIVE_SETUP: symlink output parent".into());
            }
        }
        fs::create_dir(path).map_err(|e| format!("INCONCLUSIVE_SETUP: create output {e}"))?;
        Ok(Self { root: path.to_path_buf(), written: 0, started: Instant::now() })
    }
    pub(super) fn write(&mut self, name: &str, bytes: &[u8]) -> Check<()> {
        if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)) {
            return Err("INCONCLUSIVE: artifact name".into());
        }
        if self.started.elapsed().as_secs_f64() >= 174.0 {
            return Err("INCONCLUSIVE: local wall reserve exhausted".into());
        }
        let end = self.written.checked_add(bytes.len()).ok_or("INCONCLUSIVE: file count overflow")?;
        if end > FILE_LIMIT { return Err("INCONCLUSIVE: native artifact allowance".into()); }
        let mut file = OpenOptions::new().write(true).create_new(true).open(self.root.join(name))
            .map_err(|e| format!("INCONCLUSIVE: create {name}: {e}"))?;
        file.write_all(bytes).and_then(|_| file.sync_all())
            .map_err(|e| format!("INCONCLUSIVE: persist {name}: {e}"))?;
        self.written = end;
        Ok(())
    }

    pub(super) fn read(&self, name: &str) -> Check<Vec<u8>> {
        if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)) {
            return Err("INCONCLUSIVE: readback artifact name".into());
        }
        let path = self.root.join(name);
        let meta = path.symlink_metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() > FILE_LIMIT as u64 {
            return Err("INCONCLUSIVE: readback artifact type or bound".into());
        }
        fs::read(path).map_err(|e| format!("INCONCLUSIVE: readback {name}: {e}"))
    }
}
