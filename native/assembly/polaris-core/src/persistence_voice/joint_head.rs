//! Head-only binding for the joint envelope. No owner serialization or runtime
//! admission happens here. The joint caller retains every existing authority gate.
use super::*;
use crate::lifecycle::Organism;

const SIDECAR_VERSION: u32 = 1;
pub(crate) const MAX_SIDECAR_BYTES: usize = MAX_P_BYTES + 2 * VOCAB_BYTES
    + MAX_PATTERNS_BYTES + 64 * 1024;

/// Opaque data, not an authority token. Deserialization alone admits nothing;
/// prepare always requires a separately supplied trusted ExpectedBinding.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HeadSidecar {
    version: u32,
    binding: BindingWire,
    owner_payload_sha256: [u8; 32],
    field_sha256: [u8; 32],
    head: UsedHeadWire,
    head_sha256: [u8; 32],
}

fn current_field<'a>(org: &'a Organism, expected: &ExpectedBinding)
    -> Result<&'a FieldCognition>
{
    let field = org.field_heart.as_ref()
        .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "joint head field absent"))?;
    require(
        FieldProfile::from_field(field)? == expected.wire.profile,
        ErrorKind::Incompatible,
        "joint head current field/readout profile mismatch",
    )?;
    Ok(field)
}

impl HeadSidecar {
    pub(crate) fn capture(
        org: &Organism,
        expected: &ExpectedBinding,
        owner_payload_sha: [u8; 32],
    ) -> Result<Self> {
        require(
            expected.wire.source == source_binding()?,
            ErrorKind::Incompatible,
            "joint head expected binding belongs to another compiled consumer",
        )?;
        let field = current_field(org, expected)?;
        let used = org.field_decoder.as_ref()
            .ok_or_else(|| error(ErrorKind::UnsupportedProfile, "joint used head absent"))?;
        let head = UsedHeadWire::capture(used, expected)?;
        let head_sha256 = sha(&cbor(&head)?);
        let sidecar = Self {
            version: SIDECAR_VERSION,
            binding: expected.wire.clone(),
            owner_payload_sha256: owner_payload_sha,
            field_sha256: sha(&cbor(field)?),
            head,
            head_sha256,
        };
        require(
            cbor(&sidecar)?.len() <= MAX_SIDECAR_BYTES,
            ErrorKind::Limit,
            "joint used head sidecar byte bound",
        )?;
        Ok(sidecar)
    }

    fn validate(
        &self,
        org: &Organism,
        expected: &ExpectedBinding,
        owner_payload_sha: [u8; 32],
    ) -> Result<()> {
        require(
            self.version == SIDECAR_VERSION,
            ErrorKind::Legacy,
            "unsupported joint used head sidecar version",
        )?;
        require(
            expected.wire.source == source_binding()?,
            ErrorKind::Incompatible,
            "joint head expected binding belongs to another compiled consumer",
        )?;
        check_binding(&self.binding, &expected.wire)?;
        require(
            self.owner_payload_sha256 == owner_payload_sha,
            ErrorKind::Corrupt,
            "joint head paired owner payload digest mismatch",
        )?;
        let field = current_field(org, expected)?;
        require(
            sha(&cbor(field)?) == self.field_sha256,
            ErrorKind::Corrupt,
            "joint head paired field serde projection digest mismatch",
        )?;
        // Validate all byte/shape/content limits before cloning or encoding the
        // deserialized head. No active ResourceFactor or authority slot is read.
        self.head.validate(expected)?;
        require(
            sha(&cbor(&self.head)?) == self.head_sha256,
            ErrorKind::Corrupt,
            "joint used head digest mismatch",
        )?;
        require(
            cbor(self)?.len() <= MAX_SIDECAR_BYTES,
            ErrorKind::Limit,
            "joint used head sidecar byte bound",
        )
    }

    /// Reconstructs head data only. The caller installs the returned value only
    /// after its complete joint validation; org and runtime are never mutated.
    pub(crate) fn prepare(
        &self,
        org: &Organism,
        expected: &ExpectedBinding,
        owner_payload_sha: [u8; 32],
    ) -> Result<FieldDecoder> {
        self.validate(org, expected, owner_payload_sha)?;
        self.head.clone().into_head(expected)
    }

    /// Read-only qualification data, not a live getter or authorization proof.
    /// The caller may inspect actual decoder outputs through prepare's data-only
    /// return and existing FieldDecoder methods, without fit or field forward.
    pub(crate) fn witness(
        &self,
        org: &Organism,
        expected: &ExpectedBinding,
        owner_payload_sha: [u8; 32],
    ) -> Result<serde_json::Value> {
        self.validate(org, expected, owner_payload_sha)?;
        Ok(serde_json::json!({
            "schema": "UHJOIN1_HEAD_WITNESS_V1",
            "owner_payload_sha256": hex(&self.owner_payload_sha256),
            "field_serde_sha256": hex(&self.field_sha256),
            "head_sha256": hex(&self.head_sha256),
            "p_sha256": hex(&self.head.p.sha256),
            "vocabulary_primitives_sha256": hex(&self.head.primitives.sha256),
            "vocabulary_cleanup_sha256": hex(&self.head.cleanup.sha256),
            "patterns_sha256": hex(&self.head.patterns_sha256),
            "binding_sha256": hex(&expected.digest()),
            "sidecar_bytes": cbor(self)?.len(),
            "scope": "head data and paired field serde projection only; no native authority admission"
        }))
    }
}
