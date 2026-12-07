//! Verus-verified Copy Engine pushbuffer header decoding, 2D/REMAP span
//! bounds, physical VID relocation with Astra C1 `inst_base` protection, and
//! whole-batch pre-copy safety (closing Astra Finding #2).
//!
//! Guarantees (`#![no_std]`, `#![forbid(unsafe_code)]`, zero `assume`/`admit`):
//! - Every 8-byte entry in a pre-copied PT buffer must be a valid PDE/PTE
//!   (`(e & 7) != 0`); any `0x0` invalid or `0x8` sparse unmap entry rejects
//!   the entire pre-copy so hardware completion order is preserved.
//! - Both copy pre-copies and REMAP constant-fill pre-copies share the same
//!   [`PreCopyRangeLog`] overlap detector, so no two staged pre-copies in the
//!   same GPFIFO batch can ever overlap.
//! - Physical CE VID destinations are strictly contained in `slice` AND never
//!   overlap any active channel `inst_base` (Astra C1).
#![allow(
    missing_docs,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::manual_range_contains,
    clippy::must_use_candidate,
    clippy::new_without_default,
    clippy::verbose_bit_mask
)]

use vstd::prelude::*;

use crate::gmmu_ga102::overlaps_any_inst;
#[cfg(verus_keep_ghost)]
use crate::gmmu_ga102::spec_overlaps_any_inst;
#[cfg(verus_keep_ghost)]
use crate::range::in_range;
use crate::range::range_ok;
use crate::types::{VramSlice, slice_ok};
#[cfg(verus_keep_ghost)]
use crate::types::spec_slice_ok;

verus! {

/// Maximum number of staged pre-copy ranges tracked within one GPFIFO batch.
pub const MAX_STAGED_PRECOPIES: usize = 64;

/// Check whether `cls16` is a GA102/Turing/Ampere Copy Engine class (`0xc0b5..=0xc9b5`).
pub fn is_ce_class(cls16: u32) -> (r: bool)
    ensures
        r == (((cls16 & 0xffu32) == 0xb5u32) && cls16 >= 0xc0b5u32 && cls16 <= 0xc9b5u32),
{
    ((cls16 & 0xffu32) == 0xb5u32) && cls16 >= 0xc0b5u32 && cls16 <= 0xc9b5u32
}

/// Decoded GA102 PBDMA pushbuffer header word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PbHeader {
    /// `op == 7`: `END_PB_SEGMENT`.
    EndSegment,
    /// `op == 0` with `tert != 0`, or zero-count `op == 0`/`2`: skip word.
    Nop,
    /// `op == 4`: inline immediate method (`meth` = byte offset, `val` = 13-bit data).
    Immd { subch: u8, meth: u32, val: u32 },
    /// Method run (`op == 0/1/2/3/5`): `count` following data words.
    Run { op: u8, subch: u8, meth: u32, count: u32 },
    /// Malformed or disallowed header (`op == 6`, or `op == 2` with `tert != 0`).
    Invalid,
}

/// Decode a GA102 PBDMA pushbuffer header word (`METHOD_ADDRESS = [11:0] << 2`).
pub fn decode_pb_header(hdr: u32) -> (r: PbHeader)
    ensures
        ((hdr >> 29u32) & 7u32) == 6u32 ==> matches!(r, PbHeader::Invalid),
        (((hdr >> 29u32) & 7u32) == 2u32 && ((hdr >> 16u32) & 3u32) != 0u32)
            ==> matches!(r, PbHeader::Invalid),
        ((hdr >> 29u32) & 7u32) == 7u32 ==> matches!(r, PbHeader::EndSegment),
        match r {
            PbHeader::Immd { subch, meth, val } =>
                subch < 8 && meth <= 0x3ffc && (meth & 3u32) == 0 && val <= 0x1fff,
            PbHeader::Run { op, subch, meth, count } =>
                (op == 0 || op == 1 || op == 2 || op == 3 || op == 5)
                    && subch < 8 && meth <= 0x3ffc && (meth & 3u32) == 0 && count <= 0x1fff,
            PbHeader::EndSegment | PbHeader::Nop | PbHeader::Invalid => true,
        },
{
    let op = (hdr >> 29) & 7u32;
    let subch_u32 = (hdr >> 13) & 7u32;
    proof {
        assert(((hdr >> 29u32) & 7u32) < 8u32) by (bit_vector);
        assert(((hdr >> 13u32) & 7u32) < 8u32) by (bit_vector);
        assert((((hdr & 0x0fffu32) << 2u32) <= 0x3ffcu32)
            && ((((hdr & 0x0fffu32) << 2u32) & 3u32) == 0u32)) by (bit_vector);
        assert(((hdr >> 16u32) & 0x1fffu32) <= 0x1fffu32) by (bit_vector);
        assert(((hdr >> 18u32) & 0x7ffu32) <= 0x7ffu32) by (bit_vector);
    }
    let subch = subch_u32 as u8;
    let meth = (hdr & 0x0fffu32) << 2;
    if op == 7u32 {
        return PbHeader::EndSegment;
    }
    if op == 6u32 {
        return PbHeader::Invalid;
    }
    if op == 4u32 {
        let val = (hdr >> 16) & 0x1fffu32;
        return PbHeader::Immd { subch, meth, val };
    }
    if op == 0u32 {
        let tert = (hdr >> 16) & 3u32;
        if tert != 0u32 {
            return PbHeader::Nop;
        }
        let cnt = (hdr >> 18) & 0x7ffu32;
        if cnt == 0u32 {
            return PbHeader::Nop;
        }
        return PbHeader::Run { op: 0u8, subch, meth, count: cnt };
    }
    if op == 2u32 {
        let tert = (hdr >> 16) & 3u32;
        if tert != 0u32 {
            return PbHeader::Invalid;
        }
        let cnt = (hdr >> 18) & 0x7ffu32;
        if cnt == 0u32 {
            return PbHeader::Nop;
        }
        return PbHeader::Run { op: 2u8, subch, meth, count: cnt };
    }
    let cnt = (hdr >> 16) & 0x1fffu32;
    PbHeader::Run {
        op: op as u8,
        subch,
        meth,
        count: cnt,
    }
}

/// Compute overflow-checked `(src_span, dst_span)` byte extents for a CE
/// `LAUNCH_DMA` method word (`0x0300`), accounting for 2D `MULTI_LINE_ENABLE`
/// (bit 9) and `REMAP_ENABLE` (bit 10).
///
/// Guarantees: on `Some((src_span, dst_span))`, both spans are `>= 1` and
/// computed without `u64` overflow.
pub fn ce_launch_spans(
    val: u32,
    line_len: u32,
    line_cnt: u32,
    pitch_in: u32,
    pitch_out: u32,
    remap_comp: u32,
) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some((s, d)) ==> (s >= 1u64 && d >= 1u64),
{
    let multi = (val & (1u32 << 9)) != 0;
    let remap = (val & (1u32 << 10)) != 0;
    let lc: u64 = if multi && line_cnt > 1u32 {
        line_cnt as u64
    } else {
        1u64
    };
    proof {
        assert(((remap_comp >> 16u32) & 3u32) <= 3u32) by (bit_vector);
        assert(((remap_comp >> 20u32) & 3u32) <= 3u32) by (bit_vector);
        assert(((remap_comp >> 24u32) & 3u32) <= 3u32) by (bit_vector);
    }
    let csz: u64 = (((remap_comp >> 16) & 3u32) + 1u32) as u64;
    let src_comp: u64 = (((remap_comp >> 20) & 3u32) + 1u32) as u64;
    let dst_comp: u64 = (((remap_comp >> 24) & 3u32) + 1u32) as u64;
    proof {
        assert(1u64 <= csz && csz <= 4u64);
        assert(1u64 <= src_comp && src_comp <= 4u64);
        assert(1u64 <= dst_comp && dst_comp <= 4u64);
        assert(1 <= (csz as int) * (src_comp as int) && (csz as int) * (src_comp as int) <= 16)
            by (nonlinear_arith)
            requires 1u64 <= csz && csz <= 4u64 && 1u64 <= src_comp && src_comp <= 4u64;
        assert(1 <= (csz as int) * (dst_comp as int) && (csz as int) * (dst_comp as int) <= 16)
            by (nonlinear_arith)
            requires 1u64 <= csz && csz <= 4u64 && 1u64 <= dst_comp && dst_comp <= 4u64;
    }
    let src_cm: u64 = if remap {
        match csz.checked_mul(src_comp) {
            Some(v) => v,
            None => return None,
        }
    } else {
        1u64
    };
    let dst_cm: u64 = if remap {
        match csz.checked_mul(dst_comp) {
            Some(v) => v,
            None => return None,
        }
    } else {
        1u64
    };
    proof {
        assert(1u64 <= src_cm && src_cm <= 16u64);
        assert(1u64 <= dst_cm && dst_cm <= 16u64);
        assert((line_len as int) * (src_cm as int) <= (u32::MAX as int) * 16) by (nonlinear_arith)
            requires (line_len as int) <= (u32::MAX as int) && 1u64 <= src_cm && src_cm <= 16u64;
        assert((line_len as int) * (dst_cm as int) <= (u32::MAX as int) * 16) by (nonlinear_arith)
            requires (line_len as int) <= (u32::MAX as int) && 1u64 <= dst_cm && dst_cm <= 16u64;
    }

    let src_prod = match (line_len as u64).checked_mul(src_cm) {
        Some(v) => v,
        None => return None,
    };
    let dst_prod = match (line_len as u64).checked_mul(dst_cm) {
        Some(v) => v,
        None => return None,
    };
    let src_ll: u64 = if src_prod > 1u64 { src_prod } else { 1u64 };
    let dst_ll: u64 = if dst_prod > 1u64 { dst_prod } else { 1u64 };
    let src_stride: u64 = if (pitch_in as u64) > src_ll {
        pitch_in as u64
    } else {
        src_ll
    };
    let dst_stride: u64 = if (pitch_out as u64) > dst_ll {
        pitch_out as u64
    } else {
        dst_ll
    };

    if lc == 1u64 {
        return Some((src_ll, dst_ll));
    }
    let lm1 = match lc.checked_sub(1u64) {
        Some(v) => v,
        None => return None,
    };
    let src_rows = match lm1.checked_mul(src_stride) {
        Some(v) => v,
        None => return None,
    };
    let src_span = match src_rows.checked_add(src_ll) {
        Some(v) => v,
        None => return None,
    };
    let dst_rows = match lm1.checked_mul(dst_stride) {
        Some(v) => v,
        None => return None,
    };
    let dst_span = match dst_rows.checked_add(dst_ll) {
        Some(v) => v,
        None => return None,
    };
    Some((src_span, dst_span))
}

/// Validate and relocate a physical CE VID_MEM source or destination range
/// against `slice`, additionally enforcing Astra C1 (`inst_base` non-overlap)
/// on all destination writes (`is_dst == true`).
pub fn ce_plan_phys_vid(
    sl: VramSlice,
    g_pa: u64,
    span: u64,
    is_dst: bool,
    insts: &[u64],
    inst_cnt: usize,
) -> (r: Option<u64>)
    requires
        inst_cnt <= insts@.len(),
    ensures
        r matches Some(h_pa) ==> (
            spec_slice_ok(sl)
                && span > 0u64
                && in_range(g_pa, span, sl.size)
                && (h_pa as int) == (sl.base as int) + (g_pa as int)
                && (is_dst ==> !spec_overlaps_any_inst(g_pa, span, insts@, inst_cnt as int))
        ),
        (is_dst && spec_overlaps_any_inst(g_pa, span, insts@, inst_cnt as int))
            ==> r.is_none(),
{
    if span == 0u64 || !slice_ok(sl) || !range_ok(g_pa, span, sl.size) {
        return None;
    }
    let ic = if inst_cnt <= insts.len() {
        inst_cnt
    } else {
        insts.len()
    };
    if is_dst && overlaps_any_inst(g_pa, span, insts, ic) {
        return None;
    }
    sl.base.checked_add(g_pa)
}

// ---------------------------------------------------------------------------
// Whole-batch Pre-Copy Safety (Astra Finding #2)
// ---------------------------------------------------------------------------

/// Spec: byte slice `data` consists exclusively of 8-byte little-endian words
/// whose low 3 bits are non-zero (neither `0x0` invalid nor `0x8` sparse).
pub open spec fn spec_all_entries_valid_ptes(data: Seq<u8>) -> bool {
    data.len() >= 8
        && data.len() % 8 == 0
        && forall|k: int|
            0 <= k < data.len() / 8 ==> ((#[trigger] data[k * 8]) & 7u8) != 0u8
}

/// Verify that EVERY 8-byte entry in a candidate pre-copy PT buffer is a valid
/// PTE/PDE (`(byte0 & 7) != 0`), rejecting any buffer containing `0x0` invalid
/// or `0x8` sparse unmap entries (fixes Astra Finding #2).
pub fn precopy_entries_all_valid(data: &[u8]) -> (r: bool)
    ensures
        r == spec_all_entries_valid_ptes(data@),
{
    let n = data.len();
    if n < 8 || (n & 7usize) != 0 {
        proof {
            assert(((n & 7usize) == 0usize) <==> (n % 8usize == 0usize)) by (bit_vector);
        }
        return false;
    }
    proof {
        assert(((n & 7usize) == 0usize) <==> (n % 8usize == 0usize)) by (bit_vector);
    }
    let words = n / 8;
    let mut k: usize = 0;
    while k < words
        invariant
            n == data@.len(),
            n >= 8,
            n % 8 == 0,
            words == n / 8,
            k <= words,
            forall|j: int| 0 <= j < (k as int) ==> ((#[trigger] data@[j * 8]) & 7u8) != 0u8,
        decreases words - k,
    {
        let off = match k.checked_mul(8) {
            Some(v) if v < n => v,
            _ => return false,
        };
        if (data[off] & 7u8) == 0u8 {
            return false;
        }
        k = match k.checked_add(1) {
            Some(v) => v,
            None => return false,
        };
    }
    true
}

/// Validate a REMAP constant-fill pre-copy candidate (1× 4-byte or 2× 4-byte
/// pattern) for Astra Finding #2: requires `dst_span >= 8`, 8-byte alignment,
/// and non-zero low 3 bits `(remap_ca & 7) != 0` so no `0x0` invalid or `0x8`
/// sparse unmap can ever be pre-copied ahead of hardware completion.
///
/// Returns `Some(1)` for 4-byte repeating fill, `Some(2)` for 8-byte `(ca, cb)`
/// repeating fill, or `None` if unsafe to pre-copy.
pub fn precopy_remap_fill_kind(
    remap_comp: u32,
    remap_ca: u32,
    dst_span: u64,
) -> (r: Option<u8>)
    ensures
        r.is_some() ==> (
            dst_span >= 8u64
                && (dst_span & 7u64) == 0u64
                && (remap_ca & 7u32) != 0u32
                && (r == Some(1u8) || r == Some(2u8))
        ),
        (remap_ca & 7u32) == 0u32 ==> r.is_none(),
{
    if dst_span < 8u64 || (dst_span & 7u64) != 0u64 {
        return None;
    }
    if (remap_ca & 7u32) == 0u32 {
        return None;
    }
    proof {
        assert(((remap_comp >> 16u32) & 3u32) <= 3u32) by (bit_vector);
        assert(((remap_comp >> 24u32) & 3u32) <= 3u32) by (bit_vector);
    }
    let dst_x = remap_comp & 7u32;
    let dst_y = (remap_comp >> 4) & 7u32;
    let csz_r = ((remap_comp >> 16) & 3u32) + 1u32;
    let ndst_r = ((remap_comp >> 24) & 3u32) + 1u32;
    if dst_x != 4u32 || csz_r != 4u32 {
        return None;
    }
    if ndst_r == 1u32 {
        Some(1u8)
    } else if ndst_r == 2u32 && dst_y == 5u32 {
        Some(2u8)
    } else {
        None
    }
}

/// Recorded destination range for a staged pre-copy within one GPFIFO batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreCopyRange {
    pub h_pa: u64,
    pub len: u64,
}

/// Spec: two half-open ranges `[a, a + alen)` and `[b, b + blen)` overlap.
pub open spec fn spec_ranges_overlap(a: u64, alen: u64, b: u64, blen: u64) -> bool {
    (a as int) < (b as int) + (blen as int) && (b as int) < (a as int) + (alen as int)
}

/// Bounded log of staged pre-copy destination ranges in a single GPFIFO batch.
/// Shared by BOTH sysmem/VA copy pre-copies AND REMAP constant-fill pre-copies
/// (fixes Astra Finding #2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreCopyRangeLog {
    pub ranges: [PreCopyRange; MAX_STAGED_PRECOPIES],
    pub count: usize,
}

impl PreCopyRangeLog {
    /// Well-formedness: `count <= MAX_STAGED_PRECOPIES`, every active range is
    /// non-empty and non-overflowing, and all active ranges are pairwise disjoint.
    pub open spec fn wf(&self) -> bool {
        self.count <= MAX_STAGED_PRECOPIES
            && (forall|i: int|
                0 <= i < (self.count as int) ==> (
                    (#[trigger] self.ranges@[i]).len > 0u64
                        && (self.ranges@[i].h_pa as int) + (self.ranges@[i].len as int)
                            <= (u64::MAX as int)
                ))
            && (forall|i: int, j: int|
                0 <= i < (self.count as int) && 0 <= j < (self.count as int) && i != j ==> !(
                    spec_ranges_overlap(
                        (#[trigger] self.ranges@[i]).h_pa,
                        self.ranges@[i].len,
                        (#[trigger] self.ranges@[j]).h_pa,
                        self.ranges@[j].len,
                    )
                ))
    }

    /// Empty pre-copy log.
    pub fn new() -> (r: Self)
        ensures
            r.wf(),
            r.count == 0,
    {
        Self {
            ranges: [PreCopyRange { h_pa: 0, len: 0 }; MAX_STAGED_PRECOPIES],
            count: 0,
        }
    }

    /// Read-only pre-check: returns `true` iff `[h_pa, h_pa + len)` is non-empty,
    /// non-overflowing, fits in the log, and does not overlap any staged range.
    pub fn can_record(&self, h_pa: u64, len: u64) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok ==> (
                len > 0u64
                    && (h_pa as int) + (len as int) <= (u64::MAX as int)
                    && self.count < MAX_STAGED_PRECOPIES
                    && forall|i: int|
                        0 <= i < (self.count as int) ==> !spec_ranges_overlap(
                            h_pa,
                            len,
                            (#[trigger] self.ranges@[i]).h_pa,
                            self.ranges@[i].len,
                        )
            ),
    {
        if len == 0u64 || self.count >= MAX_STAGED_PRECOPIES {
            return false;
        }
        let end = match h_pa.checked_add(len) {
            Some(e) => e,
            None => return false,
        };
        let mut i: usize = 0;
        while i < self.count
            invariant
                self.wf(),
                i <= self.count,
                self.count < MAX_STAGED_PRECOPIES,
                len > 0u64,
                (end as int) == (h_pa as int) + (len as int),
                forall|k: int|
                    0 <= k < (i as int) ==> !spec_ranges_overlap(
                        h_pa,
                        len,
                        (#[trigger] self.ranges@[k]).h_pa,
                        self.ranges@[k].len,
                    ),
            decreases self.count - i,
        {
            let r = self.ranges[i];
            let r_end = match r.h_pa.checked_add(r.len) {
                Some(e) => e,
                None => return false,
            };
            if h_pa < r_end && r.h_pa < end {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Check that `[h_pa, h_pa + len)` is non-empty, does not overflow, fits
    /// in the log, and does NOT overlap any previously staged pre-copy range;
    /// if so, record it and return `true`. Otherwise leave state unchanged and
    /// return `false`.
    pub fn check_and_record(&mut self, h_pa: u64, len: u64) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            ok ==> (
                len > 0u64
                    && (h_pa as int) + (len as int) <= (u64::MAX as int)
                    && final(self).count == old(self).count + 1
                    && forall|i: int|
                        0 <= i < (old(self).count as int) ==> !spec_ranges_overlap(
                            h_pa,
                            len,
                            (#[trigger] old(self).ranges@[i]).h_pa,
                            old(self).ranges@[i].len,
                        )
            ),
            !ok ==> (*final(self) == *old(self)),
    {
        if len == 0u64 || self.count >= MAX_STAGED_PRECOPIES {
            return false;
        }
        let end = match h_pa.checked_add(len) {
            Some(e) => e,
            None => return false,
        };
        let mut i: usize = 0;
        while i < self.count
            invariant
                self.wf(),
                i <= self.count,
                self.count < MAX_STAGED_PRECOPIES,
                len > 0u64,
                (end as int) == (h_pa as int) + (len as int),
                forall|k: int|
                    0 <= k < (i as int) ==> !spec_ranges_overlap(
                        h_pa,
                        len,
                        (#[trigger] self.ranges@[k]).h_pa,
                        self.ranges@[k].len,
                    ),
            decreases self.count - i,
        {
            let r = self.ranges[i];
            let r_end = match r.h_pa.checked_add(r.len) {
                Some(e) => e,
                None => return false,
            };
            if h_pa < r_end && r.h_pa < end {
                return false;
            }
            i += 1;
        }
        let idx = self.count;
        self.ranges[idx] = PreCopyRange { h_pa, len };
        self.count = idx + 1;
        true
    }
}

/// Proof sanity: an invalid (`0x0`) or sparse (`0x8`) word anywhere in a multi-word
/// buffer fails `spec_all_entries_valid_ptes` (Astra Finding #2).
pub proof fn lemma_precopy_rejects_unmap_or_sparse(buf: Seq<u8>, bad_idx: int)
    requires
        buf.len() >= 8,
        buf.len() % 8 == 0,
        0 <= bad_idx < buf.len() / 8,
        buf[bad_idx * 8] == 0u8 || buf[bad_idx * 8] == 8u8,
    ensures
        !spec_all_entries_valid_ptes(buf),
{
    assert((0u8 & 7u8) == 0u8 && (8u8 & 7u8) == 0u8) by (bit_vector);
    assert((buf[bad_idx * 8] & 7u8) == 0u8);
}

} // verus!
