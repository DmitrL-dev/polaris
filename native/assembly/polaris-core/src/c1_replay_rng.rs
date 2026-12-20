//! Indexed primary NCA draws for the proposed closed C1 suffix.
//!
//! The native submodule connects primary field settling; lifecycle is not wired.
//! The future closed runner must check the effective schedule, unique primary
//! forward per cycle, geometry, missing frozen mask and all other RNG sites.
//! Pure indexed draws do not themselves detect an unregistered random call.

use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;
use sha2::{Digest, Sha256};

pub(crate) const SCHEMA: &str = "C1AddressedRng-v2";
const DOMAIN: &[u8] = b"nca.fire";
const ROOT_KEY: [u8; 32] = [
    0x32, 0xf0, 0x44, 0x29, 0x5a, 0xc0, 0x17, 0x8f, 0x92, 0xba, 0x19, 0x29, 0x0c, 0x60, 0x31, 0x90,
    0x03, 0xbf, 0x86, 0x9d, 0xd4, 0x6f, 0x64, 0xf0, 0xd6, 0xa3, 0x5a, 0x6d, 0x78, 0x6b, 0xea, 0xf3,
];

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AddressError {
    Cycle,
    Microcycle,
    Segment,
    SettleStep,
    Cell,
}

/// Coordinates of one primary-cell draw. Construction rejects coordinates
/// outside the supported envelope; it does not validate a particular trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FireAddress {
    cycle: u64,
    micro: u32,
    segment: u32,
    settle: u32,
    cell: u64,
}

impl FireAddress {
    pub(crate) fn new(
        cycle: u64,
        micro: u32,
        segment: u32,
        settle: u32,
        cell: u64,
        cells: u64,
    ) -> Result<Self, AddressError> {
        if !(94..=95).contains(&cycle) {
            return Err(AddressError::Cycle);
        }
        if micro >= 256 {
            return Err(AddressError::Microcycle);
        }
        if segment >= 5 {
            return Err(AddressError::Segment);
        }
        if settle >= 256 {
            return Err(AddressError::SettleStep);
        }
        if cells == 0 || cell >= cells {
            return Err(AddressError::Cell);
        }
        Ok(Self {
            cycle,
            micro,
            segment,
            settle,
            cell,
        })
    }

    pub(crate) fn entity(&self) -> String {
        format!(
            "field=primary|micro={}|segment={}|settle={}|cell={}",
            self.micro, self.segment, self.settle, self.cell
        )
    }

    /// Existing C1 length-prefix format, with v2's explicit convergence segment.
    /// Decimal u32/u64 fields bound entity length far below u32::MAX.
    pub(crate) fn encoded(&self) -> Vec<u8> {
        let entity = self.entity();
        let mut bytes = Vec::with_capacity(56 + entity.len());
        bytes.extend_from_slice(&ROOT_KEY);
        bytes.extend_from_slice(&(DOMAIN.len() as u32).to_le_bytes());
        bytes.extend_from_slice(DOMAIN);
        bytes.extend_from_slice(&self.cycle.to_le_bytes());
        bytes.extend_from_slice(&(entity.len() as u32).to_le_bytes());
        bytes.extend_from_slice(entity.as_bytes());
        bytes
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct FireDraw {
    pub(crate) seed_sha256: [u8; 32],
    pub(crate) word: u32,
}

impl FireDraw {
    /// The high-24-bit mapping of rand 0.8.6 Standard<f32>; exactly [0, 1).
    pub(crate) fn uniform(&self) -> f32 {
        (self.word >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32)
    }
}

/// No cursor, branch identifier, input value, time or ambient RNG is read.
/// Fresh ChaCha12 starts at counter=0, stream=0, first u32 for each address.
pub(crate) fn draw(address: &FireAddress) -> FireDraw {
    let seed_sha256: [u8; 32] = Sha256::digest(address.encoded()).into();
    let mut rng = ChaCha12Rng::from_seed(seed_sha256);
    let word = rng.next_u32();
    FireDraw { seed_sha256, word }
}

pub(crate) mod native;
pub(crate) mod secondary;
pub(crate) mod route_frame;

#[cfg(test)]
mod tests;
