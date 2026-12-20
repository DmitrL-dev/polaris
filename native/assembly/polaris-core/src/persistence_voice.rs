//! Explicit used-head checkpoint. This API never falls back to a legacy loader,
//! repairs a field, fits a head, opens an authority lease, or dispatches an action.
//! Integrity hashes are not authentication against deliberate whole-file forgery.
pub(crate) mod joint_head;

use crate::{
    crystal_vocabulary::{
        BindingPatternRecipe, CrystalVocabulary, Primitive, N_PRIMITIVES, VOCAB_DIM,
    },
    field_cognition::FieldCognition,
    field_decoder::{FieldDecoder, ReadoutSource},
    persistence::PersistedState,
    persistence_v2,
};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fmt,
    fs::{self, File, OpenOptions},
    io::{Cursor, Read, Write},
    path::Path,
};

pub const MAGIC: &[u8; 8] = b"PVHEAD01";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: usize = 52;
pub const MAX_FILE_BYTES: usize = 96 * 1024 * 1024;
pub const MAX_OWNER_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_P_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_PATTERNS_BYTES: usize = 1024 * 1024;
const VOCAB_BYTES: usize = N_PRIMITIVES * VOCAB_DIM * 4;
const _: () = assert!(N_PRIMITIVES == 57 && VOCAB_DIM == 16384);
type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorKind {
    Io,
    Limit,
    Legacy,
    Corrupt,
    Incompatible,
    ActiveAuthority,
    UnsupportedProfile,
}
#[derive(Clone, Debug, Serialize)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
    pub published: bool,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}
impl std::error::Error for Error {}
fn error(kind: ErrorKind, message: impl fmt::Display) -> Error {
    Error {
        kind,
        message: message.to_string(),
        published: false,
    }
}
fn require(ok: bool, kind: ErrorKind, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(error(kind, message))
    }
}
fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn cbor<T: Serialize + ?Sized>(v: &T) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    ciborium::into_writer(v, &mut out).map_err(|e| error(ErrorKind::Corrupt, e))?;
    Ok(out)
}

// Definite-length preflight bounds collection declarations before serde reserves
// their lengths. Raw byte strings stay within the complete bounded file.
fn preflight(b: &[u8], maximum: usize) -> Result<()> {
    require(
        !b.is_empty() && b.len() <= maximum,
        ErrorKind::Limit,
        "CBOR byte bound",
    )?;
    fn item(b: &[u8], p: &mut usize, depth: usize, nodes: &mut usize) -> Result<()> {
        require(
            depth <= 96 && *nodes < 20_000_000 && *p < b.len(),
            ErrorKind::Corrupt,
            "CBOR depth/node/truncation bound",
        )?;
        *nodes += 1;
        let head = b[*p];
        *p += 1;
        let major = head >> 5;
        let add = head & 31;
        let n = match add {
            0..=23 => add as u64,
            24..=27 => {
                let size = 1usize << (add - 24);
                require(
                    size <= b.len() - *p,
                    ErrorKind::Corrupt,
                    "CBOR truncated length",
                )?;
                let mut n = 0u64;
                for &x in &b[*p..*p + size] {
                    n = (n << 8) | x as u64;
                }
                *p += size;
                n
            }
            _ => {
                return Err(error(
                    ErrorKind::Corrupt,
                    "indefinite/reserved CBOR refused",
                ))
            }
        };
        match major {
            0 | 1 => {}
            2 | 3 => {
                let n = usize::try_from(n).map_err(|e| error(ErrorKind::Limit, e))?;
                require(n <= b.len() - *p, ErrorKind::Corrupt, "CBOR string bound")?;
                *p += n;
            }
            4 | 5 => {
                let count = n
                    .checked_mul(if major == 5 { 2 } else { 1 })
                    .ok_or_else(|| error(ErrorKind::Limit, "CBOR count overflow"))?;
                require(
                    count <= (b.len() - *p) as u64,
                    ErrorKind::Corrupt,
                    "CBOR collection exceeds input",
                )?;
                for _ in 0..count {
                    item(b, p, depth + 1, nodes)?;
                }
            }
            6 => item(b, p, depth + 1, nodes)?,
            7 => require(
                matches!(add,20..=23|25..=27),
                ErrorKind::Corrupt,
                "unsupported CBOR simple value",
            )?,
            _ => unreachable!(),
        }
        Ok(())
    }
    let mut p = 0;
    let mut nodes = 0;
    item(b, &mut p, 0, &mut nodes)?;
    require(p == b.len(), ErrorKind::Corrupt, "trailing CBOR bytes")
}
fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8], maximum: usize) -> Result<T> {
    preflight(bytes, maximum)?;
    let mut cursor = Cursor::new(bytes);
    let value = ciborium::from_reader(&mut cursor).map_err(|e| error(ErrorKind::Corrupt, e))?;
    require(
        cursor.position() == bytes.len() as u64,
        ErrorKind::Corrupt,
        "trailing decoded bytes",
    )?;
    Ok(value)
}
mod bytes {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        v: &Vec<u8>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_bytes(v)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Vec<u8>, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("bounded CBOR byte string")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> std::result::Result<Vec<u8>, E> {
                if v.len() > MAX_OWNER_BYTES {
                    return Err(E::custom("byte string exceeds bound"));
                }
                Ok(v.to_vec())
            }
            fn visit_byte_buf<E: serde::de::Error>(
                self,
                v: Vec<u8>,
            ) -> std::result::Result<Vec<u8>, E> {
                if v.len() > MAX_OWNER_BYTES {
                    return Err(E::custom("byte string exceeds bound"));
                }
                Ok(v)
            }
        }
        d.deserialize_byte_buf(Visitor)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldProfile {
    height: usize,
    width: usize,
    identity_channels: usize,
    goal_channels: usize,
    state_channels: usize,
    settle_steps: usize,
    input_gain_bits: u32,
    perception_shape: [usize; 2],
    update_shape: [usize; 2],
    firing_rate_bits: u32,
    leak_rate_bits: u32,
    tanh_bound: bool,
    gate_enabled: bool,
    standardize: bool,
    norm_target_bits: u32,
    standardize_meanonly: bool,
    anchor_beta_bits: u32,
    compose_gain_bits: u32,
}
impl FieldProfile {
    pub fn from_field(field: &FieldCognition) -> Result<Self> {
        let n = &field.nca;
        require(
            n.height > 0
                && n.width > 0
                && n.n_state_channels > 0
                && n.n_state_channels <= 64
                && field.settle_steps <= 256
                && field.input_gain.is_finite(),
            ErrorKind::UnsupportedProfile,
            "field geometry/config unsupported",
        )?;
        require(
            [
                n.firing_rate,
                n.leak_rate,
                n.norm_target,
                n.anchor_beta,
                n.compose_gain,
            ]
            .iter()
            .all(|x| x.is_finite()),
            ErrorKind::UnsupportedProfile,
            "nonfinite field profile coefficient",
        )?;
        let channels = n
            .n_identity_channels
            .checked_add(n.n_goal_channels)
            .and_then(|x| x.checked_add(n.n_state_channels))
            .ok_or_else(|| error(ErrorKind::Limit, "field channel count overflow"))?;
        require(
            n.grid.shape() == [n.height, n.width, channels],
            ErrorKind::UnsupportedProfile,
            "field grid shape mismatch",
        )?;
        // These runtime rule structures are not preserved by the legacy owner
        // codec. Refuse instead of silently repairing/rebuilding them at load.
        require(
            n.percept_kernels.dim() == (0, 3, 3)
                && n.percept_scales.is_empty()
                && n.compose.is_none()
                && n.frozen_fire_rolls.is_none(),
            ErrorKind::UnsupportedProfile,
            "unpersisted runtime rule structures present",
        )?;
        require(
            n.perception_w.nrows() == 3 * n.n_state_channels
                && n.perception_w.ncols() > 0
                && n.update_w.dim() == (n.perception_w.ncols(), n.n_state_channels),
            ErrorKind::UnsupportedProfile,
            "principal matrix shapes unsupported",
        )?;
        Ok(Self {
            height: n.height,
            width: n.width,
            identity_channels: n.n_identity_channels,
            goal_channels: n.n_goal_channels,
            state_channels: n.n_state_channels,
            settle_steps: field.settle_steps,
            input_gain_bits: field.input_gain.to_bits(),
            perception_shape: [n.perception_w.nrows(), n.perception_w.ncols()],
            update_shape: [n.update_w.nrows(), n.update_w.ncols()],
            firing_rate_bits: n.firing_rate.to_bits(),
            leak_rate_bits: n.leak_rate.to_bits(),
            tanh_bound: n.tanh_bound,
            gate_enabled: n.gate_enabled,
            standardize: n.standardize,
            norm_target_bits: n.norm_target.to_bits(),
            standardize_meanonly: n.standardize_meanonly,
            anchor_beta_bits: n.anchor_beta.to_bits(),
            compose_gain_bits: n.compose_gain.to_bits(),
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceBinding {
    source_receipts: String,
    features: String,
    target: String,
    rustc: String,
    codec_code: [u8; 32],
    decoder_code: [u8; 32],
    vocabulary_code: [u8; 32],
    readout_code: [u8; 32],
    field_code: [u8; 32],
    consumer_sha256: [u8; 32],
    consumer_bytes: u64,
    consumer_contract: String,
}
fn consumer_identity() -> Result<([u8; 32], u64)> {
    // Streaming identity of the actual consumer binds its compiled profile and
    // codegen. It is a same-binary compatibility contract, not authentication or
    // self-attestation; dynamic library replacement/hotpatch is outside scope.
    const MAX_CONSUMER_BYTES: u64 = 1024 * 1024 * 1024;
    let path = std::env::current_exe().map_err(|e| error(ErrorKind::Io, e))?;
    let mut file = File::open(path).map_err(|e| error(ErrorKind::Io, e))?;
    let metadata = file.metadata().map_err(|e| error(ErrorKind::Io, e))?;
    require(
        metadata.is_file() && metadata.len() > 0 && metadata.len() <= MAX_CONSUMER_BYTES,
        ErrorKind::Limit,
        "consumer executable identity size bound",
    )?;
    let mut h = Sha256::new();
    let mut buffer = [0u8; 65536];
    let mut count = 0u64;
    loop {
        let n = file
            .read(&mut buffer)
            .map_err(|e| error(ErrorKind::Io, e))?;
        if n == 0 {
            break;
        }
        count = count
            .checked_add(n as u64)
            .ok_or_else(|| error(ErrorKind::Limit, "consumer size overflow"))?;
        require(
            count <= MAX_CONSUMER_BYTES && count <= metadata.len(),
            ErrorKind::Limit,
            "consumer executable grew while hashing",
        )?;
        h.update(&buffer[..n]);
    }
    require(
        count == metadata.len(),
        ErrorKind::Io,
        "consumer executable changed size while hashing",
    )?;
    Ok((h.finalize().into(), count))
}
fn source_binding() -> Result<SourceBinding> {
    let receipts = option_env!("POLARIS_BUILD_SOURCE_RECEIPTS_SHA256").unwrap_or("");
    require(
        receipts.len() == 64,
        ErrorKind::Incompatible,
        "current compiled source receipt missing",
    )?;
    let (consumer_sha256, consumer_bytes) = consumer_identity()?;
    Ok(SourceBinding {
        source_receipts: receipts.into(),
        features: option_env!("POLARIS_BUILD_ENABLED_FEATURES_HEX")
            .unwrap_or("")
            .into(),
        target: option_env!("POLARIS_BUILD_TARGET_HEX").unwrap_or("").into(),
        rustc: option_env!("POLARIS_BUILD_RUSTC_VERSION_VERBOSE_HEX")
            .unwrap_or("")
            .into(),
        codec_code: sha(include_bytes!("persistence_voice.rs")),
        decoder_code: sha(include_bytes!("field_decoder.rs")),
        vocabulary_code: sha(include_bytes!("crystal_vocabulary.rs")),
        readout_code: sha(include_bytes!("nca_reasoning.rs")),
        field_code: sha(include_bytes!("field_cognition.rs")),
        consumer_sha256,
        consumer_bytes,
        consumer_contract:"same consumer executable bytes across processes; no binary authentication or dynamically loaded library/hotpatch proof".into(),
    })
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrimitiveLabel {
    index: usize,
    name: String,
    name_ru: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VocabularyBinding {
    rows: usize,
    cols: usize,
    primitives_sha256: [u8; 32],
    cleanup_sha256: [u8; 32],
    patterns_sha256: [u8; 32],
    order: Vec<PrimitiveLabel>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingWire {
    profile: FieldProfile,
    source: SourceBinding,
    vocabulary: VocabularyBinding,
    readout_schema: String,
    normalization: String,
    scoring: String,
    ties: String,
    phrase_k: usize,
    phrase_max_len: usize,
    phrase_selection: String,
    realizer: String,
    p_dtype: String,
    p_layout: String,
    p_rows: usize,
    p_cols: usize,
}
/// Construct independently from trusted current field/vocabulary. No Deserialize,
/// old P, prior owner bytes, or payload-derived expected contract is required.
#[derive(Clone, Debug)]
pub struct ExpectedBinding {
    wire: BindingWire,
}
impl ExpectedBinding {
    pub fn from_current(profile: FieldProfile, vocab: &CrystalVocabulary) -> Result<Self> {
        let primitives = Matrix::capture(&vocab.primitives, VOCAB_BYTES)?;
        let cleanup = Matrix::capture(&vocab.cleanup, VOCAB_BYTES)?;
        require(
            primitives.rows == N_PRIMITIVES
                && primitives.cols == VOCAB_DIM
                && cleanup.rows == N_PRIMITIVES
                && cleanup.cols == VOCAB_DIM,
            ErrorKind::UnsupportedProfile,
            "vocabulary shape mismatch",
        )?;
        let patterns = cbor(&vocab.patterns)?;
        require(
            patterns.len() <= MAX_PATTERNS_BYTES,
            ErrorKind::Limit,
            "patterns byte bound",
        )?;
        let order = Primitive::ALL
            .iter()
            .map(|p| PrimitiveLabel {
                index: p.index(),
                name: p.name().into(),
                name_ru: p.name_ru().into(),
            })
            .collect();
        let p_cols = profile.state_channels;
        Ok(Self {
            wire: BindingWire {
                profile,
                source: source_binding()?,
                vocabulary: VocabularyBinding {
                    rows: N_PRIMITIVES,
                    cols: VOCAB_DIM,
                    primitives_sha256: primitives.sha256,
                    cleanup_sha256: cleanup.sha256,
                    patterns_sha256: sha(&patterns),
                    order,
                },
                readout_schema: "central-5x5-dh-dw-channel-state-offset-v1".into(),
                normalization: "P.dot then f32 L2; divide iff norm>0".into(),
                scoring: "crystal cosine f32 ordered fold-v1".into(),
                ties: "descending similarity then ascending primitive index".into(),
                phrase_k: 8,
                phrase_max_len: 4,
                phrase_selection: "greedy bundle cosine, strict improvement 1e-4".into(),
                realizer: "FieldDecoder::realize_ru/code-bound-v1".into(),
                p_dtype: "f32le".into(),
                p_layout: "row-major".into(),
                p_rows: VOCAB_DIM,
                p_cols,
            },
        })
    }
    pub fn capture(state: &PersistedState) -> Result<Self> {
        let head = state
            .organism
            .field_decoder
            .as_ref()
            .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "used head absent"))?;
        require(
            head.readout_source == ReadoutSource::CentralMean,
            ErrorKind::UnsupportedProfile,
            "pooled head unsupported",
        )?;
        Self::from_current(
            FieldProfile::from_field(
                state
                    .organism
                    .field_heart
                    .as_ref()
                    .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "field absent"))?,
            )?,
            &head.vocab,
        )
    }
    pub fn describe(&self) -> serde_json::Value {
        serde_json::to_value(&self.wire).expect("binding consists of bounded serializable data")
    }
    pub fn digest(&self) -> [u8; 32] {
        sha(&cbor(&self.wire).expect("binding serialization"))
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Matrix {
    rows: usize,
    cols: usize,
    dtype: String,
    layout: String,
    #[serde(with = "bytes")]
    bits: Vec<u8>,
    sha256: [u8; 32],
}
impl Matrix {
    fn capture(a: &Array2<f32>, maximum: usize) -> Result<Self> {
        require(
            a.is_standard_layout(),
            ErrorKind::UnsupportedProfile,
            "matrix must already use standard row-major layout",
        )?;
        let length = a
            .len()
            .checked_mul(4)
            .ok_or_else(|| error(ErrorKind::Limit, "matrix length overflow"))?;
        require(length <= maximum, ErrorKind::Limit, "matrix byte bound")?;
        require(
            a.iter().all(|x| x.is_finite()),
            ErrorKind::UnsupportedProfile,
            "nonfinite matrix",
        )?;
        let bits = a
            .iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        Ok(Self {
            rows: a.nrows(),
            cols: a.ncols(),
            dtype: "f32le".into(),
            layout: "row-major".into(),
            sha256: sha(&bits),
            bits,
        })
    }
    fn validate(&self, rows: usize, cols: usize, maximum: usize) -> Result<()> {
        let size = self
            .rows
            .checked_mul(self.cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| error(ErrorKind::Limit, "matrix shape overflow"))?;
        require(
            size <= maximum && self.bits.len() == size,
            ErrorKind::Limit,
            "matrix shape/byte bound",
        )?;
        require(
            self.rows == rows
                && self.cols == cols
                && self.dtype == "f32le"
                && self.layout == "row-major",
            ErrorKind::Incompatible,
            "matrix shape/dtype/layout mismatch",
        )?;
        require(
            sha(&self.bits) == self.sha256,
            ErrorKind::Corrupt,
            "matrix digest mismatch",
        )?;
        require(
            self.bits
                .chunks_exact(4)
                .all(|b| f32::from_bits(u32::from_le_bytes(b.try_into().unwrap())).is_finite()),
            ErrorKind::Corrupt,
            "nonfinite matrix bits",
        )
    }
    fn into_array(self) -> Result<Array2<f32>> {
        let values = self
            .bits
            .chunks_exact(4)
            .map(|b| f32::from_bits(u32::from_le_bytes(b.try_into().unwrap())))
            .collect();
        Array2::from_shape_vec((self.rows, self.cols), values)
            .map_err(|e| error(ErrorKind::Corrupt, e))
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UsedHeadWire {
    p: Matrix,
    primitives: Matrix,
    cleanup: Matrix,
    #[serde(with = "bytes")]
    patterns: Vec<u8>,
    patterns_sha256: [u8; 32],
}
impl UsedHeadWire {
    fn capture(head: &FieldDecoder, expected: &ExpectedBinding) -> Result<Self> {
        require(
            head.readout_source == ReadoutSource::CentralMean,
            ErrorKind::UnsupportedProfile,
            "pooled head unsupported",
        )?;
        require(
            head.readout_dim == expected.wire.p_cols,
            ErrorKind::Incompatible,
            "used head readout dimension mismatch",
        )?;
        let patterns = cbor(&head.vocab.patterns)?;
        require(
            patterns.len() <= MAX_PATTERNS_BYTES,
            ErrorKind::Limit,
            "patterns byte bound",
        )?;
        let value = Self {
            p: Matrix::capture(&head.p, MAX_P_BYTES)?,
            primitives: Matrix::capture(&head.vocab.primitives, VOCAB_BYTES)?,
            cleanup: Matrix::capture(&head.vocab.cleanup, VOCAB_BYTES)?,
            patterns_sha256: sha(&patterns),
            patterns,
        };
        value.validate(expected)?;
        Ok(value)
    }
    fn validate(&self, expected: &ExpectedBinding) -> Result<()> {
        self.p
            .validate(expected.wire.p_rows, expected.wire.p_cols, MAX_P_BYTES)?;
        self.primitives
            .validate(N_PRIMITIVES, VOCAB_DIM, VOCAB_BYTES)?;
        self.cleanup
            .validate(N_PRIMITIVES, VOCAB_DIM, VOCAB_BYTES)?;
        require(
            self.patterns.len() <= MAX_PATTERNS_BYTES,
            ErrorKind::Limit,
            "patterns byte bound",
        )?;
        require(
            sha(&self.patterns) == self.patterns_sha256,
            ErrorKind::Corrupt,
            "patterns digest mismatch",
        )?;
        let binding = &expected.wire.vocabulary;
        require(
            self.primitives.sha256 == binding.primitives_sha256,
            ErrorKind::Incompatible,
            "vocabulary primitive content mismatch",
        )?;
        require(
            self.cleanup.sha256 == binding.cleanup_sha256,
            ErrorKind::Incompatible,
            "vocabulary cleanup content mismatch",
        )?;
        require(
            self.patterns_sha256 == binding.patterns_sha256,
            ErrorKind::Incompatible,
            "vocabulary patterns mismatch",
        )
    }
    fn into_head(self, expected: &ExpectedBinding) -> Result<FieldDecoder> {
        let patterns: Vec<BindingPatternRecipe> = decode(&self.patterns, MAX_PATTERNS_BYTES)?;
        require(
            cbor(&patterns)? == self.patterns,
            ErrorKind::Corrupt,
            "patterns re-encoding mismatch",
        )?;
        // Preserve the stored vocabulary contents. Do not invoke a constructor
        // that regenerates it from a seed or substitutes cleanup/default data.
        Ok(FieldDecoder {
            vocab: CrystalVocabulary {
                primitives: self.primitives.into_array()?,
                cleanup: self.cleanup.into_array()?,
                patterns,
            },
            p: self.p.into_array()?,
            readout_dim: expected.wire.p_cols,
            readout_source: ReadoutSource::CentralMean,
        })
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    binding: BindingWire,
    #[serde(with = "bytes")]
    owner_bytes: Vec<u8>,
    owner_sha256: [u8; 32],
    field_sha256: [u8; 32],
    head: UsedHeadWire,
    head_sha256: [u8; 32],
}

fn authority_guard(state: &PersistedState) -> Result<()> {
    let org = &state.organism;
    require(
        !org.field_action_session
            .as_ref()
            .is_some_and(|s| s.is_bound()),
        ErrorKind::ActiveAuthority,
        "field action session has runtime authority",
    )?;
    require(
        !org.field_heart
            .as_ref()
            .is_some_and(|f| f.action_owner().is_bound()),
        ErrorKind::ActiveAuthority,
        "field action owner slot is bound",
    )?;
    #[cfg(feature = "aif-resource-beta-v1")]
    require(
        !org.active_inference
            .as_ref()
            .is_some_and(|a| a.resource_factor.is_some()),
        ErrorKind::ActiveAuthority,
        "native resource factor present",
    )?;
    Ok(())
}
fn field_digest(state: &PersistedState) -> Result<[u8; 32]> {
    let field = state
        .organism
        .field_heart
        .as_ref()
        .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "field absent"))?;
    Ok(sha(&cbor(field)?))
}
fn check_profile(state: &PersistedState, expected: &ExpectedBinding) -> Result<()> {
    let field = state
        .organism
        .field_heart
        .as_ref()
        .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "field absent"))?;
    require(
        FieldProfile::from_field(field)? == expected.wire.profile,
        ErrorKind::Incompatible,
        "current field/readout profile mismatch",
    )
}
fn frame(snapshot: &Snapshot) -> Result<Vec<u8>> {
    let body = cbor(snapshot)?;
    require(
        body.len() <= MAX_FILE_BYTES - HEADER_LEN,
        ErrorKind::Limit,
        "outer checkpoint byte bound",
    )?;
    let mut file = Vec::with_capacity(HEADER_LEN + body.len());
    file.extend_from_slice(MAGIC);
    file.extend_from_slice(&VERSION.to_le_bytes());
    file.extend_from_slice(&(body.len() as u64).to_le_bytes());
    file.extend_from_slice(&sha(&body));
    file.extend_from_slice(&body);
    Ok(file)
}
fn unframe(file: &[u8]) -> Result<Snapshot> {
    require(
        file.len() >= HEADER_LEN && file.len() <= MAX_FILE_BYTES,
        ErrorKind::Limit,
        "outer checkpoint file size bound",
    )?;
    require(
        &file[..8] == MAGIC && u32::from_le_bytes(file[8..12].try_into().unwrap()) == VERSION,
        ErrorKind::Legacy,
        "unsupported/legacy used-head checkpoint",
    )?;
    require(
        u64::from_le_bytes(file[12..20].try_into().unwrap()) == (file.len() - HEADER_LEN) as u64,
        ErrorKind::Corrupt,
        "checkpoint declared length/trailing bytes mismatch",
    )?;
    require(
        sha(&file[HEADER_LEN..]).as_slice() == &file[20..52],
        ErrorKind::Corrupt,
        "checkpoint payload digest mismatch",
    )?;
    decode(&file[HEADER_LEN..], MAX_FILE_BYTES - HEADER_LEN)
}
fn bounded_read(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(|e| error(ErrorKind::Io, e))?;
    let metadata = file.metadata().map_err(|e| error(ErrorKind::Io, e))?;
    require(
        metadata.is_file() && metadata.len() <= MAX_FILE_BYTES as u64,
        ErrorKind::Limit,
        "checkpoint regular file/size bound",
    )?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(metadata.len() as usize)
        .map_err(|e| error(ErrorKind::Limit, e))?;
    file.take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| error(ErrorKind::Io, e))?;
    require(
        bytes.len() <= MAX_FILE_BYTES && bytes.len() as u64 == metadata.len(),
        ErrorKind::Limit,
        "checkpoint changed size during read",
    )?;
    Ok(bytes)
}
fn check_binding(actual: &BindingWire, expected: &BindingWire) -> Result<()> {
    require(
        actual.source == expected.source,
        ErrorKind::Incompatible,
        "compiled source/code binding mismatch",
    )?;
    require(
        actual.profile == expected.profile,
        ErrorKind::Incompatible,
        "field profile binding mismatch",
    )?;
    require(
        actual.vocabulary.order == expected.vocabulary.order,
        ErrorKind::Incompatible,
        "primitive order binding mismatch",
    )?;
    require(
        actual.vocabulary == expected.vocabulary,
        ErrorKind::Incompatible,
        "vocabulary content binding mismatch",
    )?;
    require(
        actual.readout_schema == expected.readout_schema,
        ErrorKind::Incompatible,
        "readout coordinate order binding mismatch",
    )?;
    require(
        actual.normalization == expected.normalization
            && actual.scoring == expected.scoring
            && actual.ties == expected.ties,
        ErrorKind::Incompatible,
        "normalization/scoring/tie binding mismatch",
    )?;
    require(
        actual.phrase_k == expected.phrase_k
            && actual.phrase_max_len == expected.phrase_max_len
            && actual.phrase_selection == expected.phrase_selection
            && actual.realizer == expected.realizer,
        ErrorKind::Incompatible,
        "phrase/realizer binding mismatch",
    )?;
    require(
        actual == expected,
        ErrorKind::Incompatible,
        "remaining matrix/contract binding mismatch",
    )
}
fn prepare(snapshot: Snapshot, expected: &ExpectedBinding) -> Result<PersistedState> {
    check_binding(&snapshot.binding, &expected.wire)?;
    require(
        snapshot.owner_bytes.len() >= 24 && snapshot.owner_bytes.len() <= MAX_OWNER_BYTES,
        ErrorKind::Limit,
        "inner owner byte bound",
    )?;
    require(
        sha(&snapshot.owner_bytes) == snapshot.owner_sha256,
        ErrorKind::Corrupt,
        "paired owner digest mismatch",
    )?;
    require(
        sha(&cbor(&snapshot.head)?) == snapshot.head_sha256,
        ErrorKind::Corrupt,
        "paired used-head digest mismatch",
    )?;
    snapshot.head.validate(expected)?;
    require(
        &snapshot.owner_bytes[..8] == persistence_v2::MAGIC
            && u32::from_le_bytes(snapshot.owner_bytes[12..16].try_into().unwrap())
                == persistence_v2::FORMAT_VERSION,
        ErrorKind::Legacy,
        "inner owner must use current framed CBOR2 codec",
    )?;
    preflight(&snapshot.owner_bytes[24..], MAX_OWNER_BYTES - 24)?;
    // This is the existing production PersistedState deserializer. Its skipped
    // decoder slot stays empty; all new head reconstruction happens below.
    let (mut prepared, schema) = persistence_v2::decode_state(&snapshot.owner_bytes)
        .map_err(|e| error(ErrorKind::Corrupt, e))?;
    require(
        schema == persistence_v2::SCHEMA_VERSION,
        ErrorKind::Incompatible,
        "owner schema mismatch",
    )?;
    authority_guard(&prepared)?;
    check_profile(&prepared, expected)?;
    require(
        prepared.organism.field_decoder.is_none(),
        ErrorKind::Corrupt,
        "legacy owner codec unexpectedly supplied a decoder",
    )?;
    require(
        field_digest(&prepared)? == snapshot.field_sha256,
        ErrorKind::Corrupt,
        "paired field serde projection digest mismatch",
    )?;
    prepared.organism.field_decoder = Some(snapshot.head.into_head(expected)?);
    // No mutable live reference was used during preparation or validation.
    Ok(prepared)
}

#[derive(Clone, Debug, Serialize)]
pub struct SaveReceipt {
    pub bytes: usize,
    pub file_sha256: String,
    pub owner_sha256: String,
    pub head_sha256: String,
    pub binding_sha256: String,
    pub published: bool,
    pub durability: String,
}
#[derive(Clone, Debug, Serialize)]
pub struct LoadReceipt {
    pub bytes: usize,
    pub file_sha256: String,
    pub owner_sha256: String,
    pub head_sha256: String,
    pub binding_sha256: String,
    pub committed: bool,
}

/// Serialize one paired owner/head snapshot and publish one file. Directory-sync
/// errors after rename return published=true, meaning durability is uncertain.
/// This receipt is not a general crash-recovery or exactly-once guarantee.
pub fn save(
    path: &Path,
    state: &PersistedState,
    expected: &ExpectedBinding,
) -> Result<SaveReceipt> {
    require(
        expected.wire.source == source_binding()?,
        ErrorKind::Incompatible,
        "expected contract belongs to another compiled component",
    )?;
    authority_guard(state)?;
    check_profile(state, expected)?;
    let head = UsedHeadWire::capture(
        state
            .organism
            .field_decoder
            .as_ref()
            .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "used head absent"))?,
        expected,
    )?;
    let owner_bytes = persistence_v2::encode_state_bounded(state, MAX_OWNER_BYTES)
        .map_err(|e| error(ErrorKind::Corrupt, e))?;
    let owner_sha256 = sha(&owner_bytes);
    let head_sha256 = sha(&cbor(&head)?);
    let snapshot = Snapshot {
        binding: expected.wire.clone(),
        field_sha256: field_digest(state)?,
        owner_bytes,
        owner_sha256,
        head,
        head_sha256,
    };
    let encoded = frame(&snapshot)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp_name = path
        .file_name()
        .ok_or_else(|| error(ErrorKind::Io, "checkpoint filename absent"))?
        .to_os_string();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| error(ErrorKind::Io, e))?
        .as_nanos();
    temp_name.push(format!(".uhcp.{}.{}.tmp", std::process::id(), nonce));
    let tmp = parent.join(temp_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| error(ErrorKind::Io, e))?;
    file.write_all(&encoded)
        .and_then(|_| file.flush())
        .and_then(|_| file.sync_all())
        .map_err(|e| error(ErrorKind::Io, e))?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| error(ErrorKind::Io, e))?;
    File::open(parent)
        .and_then(|f| f.sync_all())
        .map_err(|e| Error {
            kind: ErrorKind::Io,
            published: true,
            message: format!(
                "checkpoint published; directory sync failed, durability unknown: {e}"
            ),
        })?;
    Ok(SaveReceipt {
        bytes: encoded.len(),
        file_sha256: hex(&sha(&encoded)),
        owner_sha256: hex(&owner_sha256),
        head_sha256: hex(&head_sha256),
        binding_sha256: hex(&expected.digest()),
        published: true,
        durability: "file_and_parent_synced; no complete crash-recovery claim".into(),
    })
}

/// Refusals leave the live object untouched, including its runtime-only slots.
/// Exclusive &mut prevents observation between preparation and the single commit.
pub fn load_into(
    path: &Path,
    live: &mut PersistedState,
    expected: &ExpectedBinding,
) -> Result<LoadReceipt> {
    require(
        expected.wire.source == source_binding()?,
        ErrorKind::Incompatible,
        "expected contract belongs to another compiled component",
    )?;
    authority_guard(live)?;
    let file = bounded_read(path)?;
    let snapshot = unframe(&file)?;
    let receipt = LoadReceipt {
        bytes: file.len(),
        file_sha256: hex(&sha(&file)),
        owner_sha256: hex(&snapshot.owner_sha256),
        head_sha256: hex(&snapshot.head_sha256),
        binding_sha256: hex(&expected.digest()),
        committed: true,
    };
    let prepared = prepare(snapshot, expected)?;
    *live = prepared;
    Ok(receipt)
}
