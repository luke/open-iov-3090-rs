//! GMMU VER2 PTE kind sanitization (TU102 / GA10x).
//!
//! Provenance: ported from `open-iov-lab/trees/rvv-f2280e4.tgz`
//! (`kernel/vgsp_kind.h`), which follows nouveau `tu102_mmu_kind()`.
//!
//! Guest compression is disabled (`supportCompressed=0`), so compressible kinds
//! `0x08..=0x0e` map to their uncompressed layout twin in `0x00..=0x06`, while
//! `0x07` (invalid), `0x0f`, and any kind >= `0x10` clamp to `GENERIC_MEMORY`
//! (`0x06`).
#![allow(missing_docs)]

use vstd::prelude::*;

verus! {

/// Uncompressed pitch layout.
pub const KIND_PITCH: u8 = 0x00;
/// Uncompressed Z16 depth layout.
pub const KIND_Z16: u8 = 0x01;
/// Uncompressed S8 stencil layout.
pub const KIND_S8: u8 = 0x02;
/// Uncompressed S8Z24 layout.
pub const KIND_S8Z24: u8 = 0x03;
/// Uncompressed ZF32_X24S8 layout.
pub const KIND_ZF32_X24S8: u8 = 0x04;
/// Uncompressed Z24S8 layout.
pub const KIND_Z24S8: u8 = 0x05;
/// Uncompressed generic block-linear layout.
pub const KIND_GENERIC: u8 = 0x06;
/// Invalid kind sentinel.
pub const KIND_INVALID: u8 = 0x07;

/// Result of sanitizing a guest PTE kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SanitizedKind {
    /// Sanitized uncompressed host kind (always in `0x00..=0x06`).
    pub kind: u8,
    /// True when `kind != input`.
    pub changed: bool,
    /// True when the input had no valid mapping and was clamped to `KIND_GENERIC`.
    pub unknown: bool,
}

/// Predicate: `k` is a valid, uncompressed host kind (`0x00..=0x06`).
pub open spec fn is_uncompressed_kind(k: u8) -> bool {
    k <= KIND_GENERIC
}

/// Spec table matching `tu102_kind[16]` in `vgsp_kind.h`.
pub open spec fn spec_raw_map(kind: u8) -> u8 {
    match kind {
        0x00 => 0x00,
        0x01 => 0x01,
        0x02 => 0x02,
        0x03 => 0x03,
        0x04 => 0x04,
        0x05 => 0x05,
        0x06 => 0x06,
        0x07 => 0x07,
        0x08 => 0x06,
        0x09 => 0x06,
        0x0a => 0x02,
        0x0b => 0x01,
        0x0c => 0x03,
        0x0d => 0x04,
        0x0e => 0x05,
        _ => 0x07,
    }
}

/// Exact specification of `sanitize_kind`.
pub open spec fn spec_sanitize_kind(kind: u8) -> SanitizedKind {
    let raw = spec_raw_map(kind);
    let unknown = raw == KIND_INVALID;
    let out = if unknown { KIND_GENERIC } else { raw };
    SanitizedKind {
        kind: out,
        changed: out != kind,
        unknown,
    }
}

/// Map any 8-bit guest PTE kind to a safe, uncompressed host kind.
///
/// Guarantees:
/// * `r.kind <= 0x06` (never `KIND_INVALID` and never compressible `>= 0x08`).
/// * Uncompressed valid inputs `0x00..=0x06` pass through unchanged.
/// * Compressible inputs `0x08..=0x0e` map to their exact uncompressed twin.
pub fn sanitize_kind(kind: u8) -> (r: SanitizedKind)
    ensures
        r == spec_sanitize_kind(kind),
        is_uncompressed_kind(r.kind),
        kind <= KIND_GENERIC ==> (r.kind == kind && !r.changed && !r.unknown),
        kind >= 0x08 && kind <= 0x0e ==> (!r.unknown && r.changed),
        (kind == KIND_INVALID || kind >= 0x0f) ==> (r.unknown && r.kind == KIND_GENERIC),
{
    let raw: u8 = match kind {
        0x00 => 0x00,
        0x01 | 0x0b => 0x01,
        0x02 | 0x0a => 0x02,
        0x03 | 0x0c => 0x03,
        0x04 | 0x0d => 0x04,
        0x05 | 0x0e => 0x05,
        0x06 | 0x08 | 0x09 => 0x06,
        _ => KIND_INVALID,
    };
    let unknown = raw == KIND_INVALID;
    let out = if unknown { KIND_GENERIC } else { raw };
    SanitizedKind {
        kind: out,
        changed: out != kind,
        unknown,
    }
}

/// Idempotence: sanitizing an already-sanitized kind is a no-op.
pub proof fn lemma_sanitize_idempotent(kind: u8)
    ensures
        spec_sanitize_kind(spec_sanitize_kind(kind).kind).kind == spec_sanitize_kind(kind).kind,
        !spec_sanitize_kind(spec_sanitize_kind(kind).kind).changed,
        !spec_sanitize_kind(spec_sanitize_kind(kind).kind).unknown,
{
}

} // verus!
