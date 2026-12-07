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

use crate::gmmu_ga102::{
    SHADOW_VA_HOLE_BASE, SHADOW_VA_HOLE_END, overlaps_any_inst, va_overlaps_shadow_hole,
};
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
    /// Zero padding word (`hdr == 0`) or zero-count modern header.
    Nop,
    /// `op == 0` with `tert != 0`: `GRP0_SET/STORE/USE_SUB_DEV_MASK`.
    SubdevMask,
    /// `op == 4`: inline immediate method (`meth` = byte offset, `val` = 13-bit data).
    Immd { subch: u8, meth: u32, val: u32 },
    /// Method run (`op == 0/1/2/3/5`): `count` following data words.
    Run { op: u8, subch: u8, meth: u32, count: u32 },
    /// Malformed or disallowed header (`op == 6`, or `op == 2` with `tert != 0`).
    Invalid,
}

/// Decode a GA102 PBDMA pushbuffer header word.
///
/// Modern packets (`op == 1, 3, 4, 5`) extract `METHOD_ADDRESS = [11:0] << 2`
/// (`clc56f.h` `NVC56F_DMA_METHOD_ADDRESS`).
/// Legacy packets (`op == 0, 2` with `tert == 0`) extract `METHOD_ADDRESS_OLD`
/// bits `[12:2]` (`hdr & 0x1ffc`).
/// `op == 0` with `tert != 0` is classified explicitly as `PbHeader::SubdevMask`
/// rather than silently treated as a NOP.
pub fn decode_pb_header(hdr: u32) -> (r: PbHeader)
    ensures
        ((hdr >> 29u32) & 7u32) == 6u32 ==> matches!(r, PbHeader::Invalid),
        (((hdr >> 29u32) & 7u32) == 2u32 && ((hdr >> 16u32) & 3u32) != 0u32)
            ==> matches!(r, PbHeader::Invalid),
        (((hdr >> 29u32) & 7u32) == 0u32 && ((hdr >> 16u32) & 3u32) != 0u32)
            ==> matches!(r, PbHeader::SubdevMask),
        ((hdr >> 29u32) & 7u32) == 7u32 ==> matches!(r, PbHeader::EndSegment),
        match r {
            PbHeader::Immd { subch, meth, val } =>
                subch < 8 && meth <= 0x3ffc && (meth & 3u32) == 0 && val <= 0x1fff,
            PbHeader::Run { op, subch, meth, count } =>
                (op == 0 || op == 1 || op == 2 || op == 3 || op == 5)
                    && subch < 8 && meth <= 0x3ffc && (meth & 3u32) == 0 && count <= 0x1fff,
            PbHeader::EndSegment | PbHeader::Nop | PbHeader::SubdevMask | PbHeader::Invalid => true,
        },
{
    let op = (hdr >> 29) & 7u32;
    let subch_u32 = (hdr >> 13) & 7u32;
    proof {
        assert(((hdr >> 29u32) & 7u32) < 8u32) by (bit_vector);
        assert(((hdr >> 13u32) & 7u32) < 8u32) by (bit_vector);
        assert((((hdr & 0x0fffu32) << 2u32) <= 0x3ffcu32)
            && ((((hdr & 0x0fffu32) << 2u32) & 3u32) == 0u32)) by (bit_vector);
        assert(((hdr & 0x1ffcu32) <= 0x3ffcu32)
            && (((hdr & 0x1ffcu32) & 3u32) == 0u32)) by (bit_vector);
        assert(((hdr >> 16u32) & 0x1fffu32) <= 0x1fffu32) by (bit_vector);
        assert(((hdr >> 18u32) & 0x7ffu32) <= 0x7ffu32) by (bit_vector);
    }
    let subch = subch_u32 as u8;
    let meth = (hdr & 0x0fffu32) << 2;
    let old_meth = hdr & 0x1ffcu32;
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
            return PbHeader::SubdevMask;
        }
        let cnt = (hdr >> 18) & 0x7ffu32;
        if cnt == 0u32 {
            return PbHeader::Nop;
        }
        return PbHeader::Run { op: 0u8, subch, meth: old_meth, count: cnt };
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
        return PbHeader::Run { op: 2u8, subch, meth: old_meth, count: cnt };
    }
    let cnt = (hdr >> 16) & 0x1fffu32;
    PbHeader::Run {
        op: op as u8,
        subch,
        meth,
        count: cnt,
    }
}

/// Strict GA102 PBDMA pushbuffer header decoder for host-shadowed physical-CE
/// channels.
///
/// Rejects ALL legacy packet encodings (`op == 0` when `hdr != 0`, `op == 2`),
/// subdevice-mask packets (`GRP0_SET/STORE/USE_SUB_DEV_MASK`), and reserved
/// `op == 6`. Accepts ONLY:
/// - `hdr == 0`: zero padding `Nop`
/// - `op == 1` (`INC_METHOD`), `op == 3` (`NON_INC_METHOD`), `op == 5` (`ONE_INC`)
/// - `op == 4` (`IMMD_DATA_METHOD`)
/// - `op == 7` (`END_PB_SEGMENT`)
pub fn decode_pb_header_shadow(hdr: u32) -> (r: PbHeader)
    ensures
        hdr == 0u32 ==> matches!(r, PbHeader::Nop),
        (((hdr >> 29u32) & 7u32) == 0u32 && hdr != 0u32) ==> matches!(r, PbHeader::Invalid),
        ((hdr >> 29u32) & 7u32) == 2u32 ==> matches!(r, PbHeader::Invalid),
        ((hdr >> 29u32) & 7u32) == 6u32 ==> matches!(r, PbHeader::Invalid),
        ((hdr >> 29u32) & 7u32) == 7u32 ==> matches!(r, PbHeader::EndSegment),
        match r {
            PbHeader::Immd { subch, meth, val } =>
                subch < 8 && meth <= 0x3ffc && (meth & 3u32) == 0 && val <= 0x1fff,
            PbHeader::Run { op, subch, meth, count } =>
                (op == 1 || op == 3 || op == 5)
                    && subch < 8 && meth <= 0x3ffc && (meth & 3u32) == 0 && count <= 0x1fff,
            PbHeader::EndSegment | PbHeader::Nop | PbHeader::Invalid => true,
            PbHeader::SubdevMask => false,
        },
{
    if hdr == 0u32 {
        proof {
            assert(((0u32 >> 29u32) & 7u32) == 0u32) by (bit_vector);
        }
        return PbHeader::Nop;
    }
    let op = (hdr >> 29) & 7u32;
    let subch_u32 = (hdr >> 13) & 7u32;
    proof {
        assert(((hdr >> 29u32) & 7u32) < 8u32) by (bit_vector);
        assert(((hdr >> 13u32) & 7u32) < 8u32) by (bit_vector);
        assert((((hdr & 0x0fffu32) << 2u32) <= 0x3ffcu32)
            && ((((hdr & 0x0fffu32) << 2u32) & 3u32) == 0u32)) by (bit_vector);
        assert(((hdr >> 16u32) & 0x1fffu32) <= 0x1fffu32) by (bit_vector);
    }
    if op == 0u32 || op == 2u32 || op == 6u32 {
        return PbHeader::Invalid;
    }
    if op == 7u32 {
        return PbHeader::EndSegment;
    }
    let subch = subch_u32 as u8;
    let meth = (hdr & 0x0fffu32) << 2;
    if op == 4u32 {
        let val = (hdr >> 16) & 0x1fffu32;
        return PbHeader::Immd { subch, meth, val };
    }
    let cnt = (hdr >> 16) & 0x1fffu32;
    PbHeader::Run {
        op: op as u8,
        subch,
        meth,
        count: cnt,
    }
}

/// Validate a guest host-channel semaphore address (`NVC56F_SEMAPHOREA/B` or
/// `NVC56F_SEM_ADDR_HI/LO`, 40-bit GA102 VA: 8-bit upper `[7:0]`, 4-byte aligned
/// lower `[31:2]`) for shadowed channels.
///
/// Rejects:
/// - ANY nonzero reserved upper bit above bit 7 (`hi & !0xFF != 0`), eliminating
///   host-vs-GPU truncation mismatch (`clc56f.h` `OFFSET_UPPER` is 8 bits).
/// - ANY effective 40-bit write interval `[va_aligned, va_aligned + write_bytes)`
///   overlapping `[SHADOW_VA_HOLE_BASE, SHADOW_VA_HOLE_END)`.
pub fn shadow_host_sem_va_check(hi: u32, lo: u32, write_bytes: u64) -> (r: Option<u64>)
    ensures
        (hi & !0xffu32) != 0u32 ==> r.is_none(),
        r matches Some(va) ==> (
            (va & 3u64) == 0u64
            && (va >> 40u64) == 0u64
            && !(va >= SHADOW_VA_HOLE_BASE && va < SHADOW_VA_HOLE_END)
            && (write_bytes > 0u64 ==> (
                (va as int + write_bytes as int) <= u64::MAX as int
                && !(va < SHADOW_VA_HOLE_END && (va as int + write_bytes as int) > SHADOW_VA_HOLE_BASE as int)
            ))
        ),
{
    if (hi & !0xffu32) != 0u32 {
        return None;
    }
    let eff_lo = lo & 0xffff_fffcu32;
    let va = ((hi as u64) << 32u64) | (eff_lo as u64);
    proof {
        assert((hi & !0xffu32) == 0u32 ==> ((((hi as u64) << 32u64) | ((lo & 0xffff_fffcu32) as u64)) >> 40u64) == 0u64)
            by (bit_vector);
        assert(((((hi as u64) << 32u64) | ((lo & 0xffff_fffcu32) as u64)) & 3u64) == 0u64)
            by (bit_vector);
    }
    if va_overlaps_shadow_hole(va, write_bytes) || (va >= SHADOW_VA_HOLE_BASE && va < SHADOW_VA_HOLE_END) {
        return None;
    }
    Some(va)
}

/// Validate a guest Copy Engine semaphore address (`NVC6B5_SET_SEMAPHORE_A/B`,
/// 49-bit GA102 VA: 17-bit upper `[16:0]`, 4-byte aligned lower) for shadowed
/// channels. Rejects reserved upper bits (`hi & !0x1_ffff != 0`) and any overlap
/// with `[SHADOW_VA_HOLE_BASE, SHADOW_VA_HOLE_END)`.
pub fn shadow_ce_sem_va_check(hi: u32, lo: u32) -> (r: Option<u64>)
    ensures
        (hi & !0x1_ffffu32) != 0u32 ==> r.is_none(),
        r matches Some(va) ==> (
            (va & 3u64) == 0u64
            && (va >> 49u64) == 0u64
            && (va as int + 16 <= u64::MAX as int)
            && !(va < SHADOW_VA_HOLE_END && (va as int + 16) > SHADOW_VA_HOLE_BASE as int)
        ),
{
    if (hi & !0x1_ffffu32) != 0u32 {
        return None;
    }
    let eff_lo = lo & 0xffff_fffcu32;
    let va = ((hi as u64) << 32u64) | (eff_lo as u64);
    proof {
        assert((hi & !0x1_ffffu32) == 0u32 ==> ((((hi as u64) << 32u64) | ((lo & 0xffff_fffcu32) as u64)) >> 49u64) == 0u64)
            by (bit_vector);
        assert(((((hi as u64) << 32u64) | ((lo & 0xffff_fffcu32) as u64)) & 3u64) == 0u64)
            by (bit_vector);
    }
    if va_overlaps_shadow_hole(va, 16u64) {
        return None;
    }
    Some(va)
}

/// Compute a sound, overflow-checked upper bound on the byte footprint of a
/// GA102 `C6B5` block-linear surface `[base, base + total_bytes)` from its
/// hardware block-size, dimensions, layer, and origin registers (`clc6b5.h`).
///
/// Rejects:
/// - Unknown GOB height (`gob_h > 1`) or block log2 shift `> 5`
/// - Zero width or zero height
/// - Out-of-bounds `layer >= eff_depth`, `origin_x + line_len > width`, or
///   `origin_y + eff_line_cnt > height`
/// - Any `u64` arithmetic overflow
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn ce_blocklinear_surface_bytes(
    blk_size: u32,
    width: u32,
    height: u32,
    depth: u32,
    layer: u32,
    origin_x: u32,
    origin_y: u32,
    line_len: u32,
    line_cnt: u32,
    comp_mult: u64,
) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n >= 512u64,
{
    let bw_log2 = blk_size & 0xfu32;
    let bh_log2 = (blk_size >> 4u32) & 0xfu32;
    let bd_log2 = (blk_size >> 8u32) & 0xfu32;
    let gob_h = (blk_size >> 12u32) & 0xfu32;
    if bw_log2 > 5u32 || bh_log2 > 5u32 || bd_log2 > 5u32 || gob_h > 1u32 {
        return None;
    }
    if width == 0u32 || height == 0u32 || comp_mult == 0u64 || comp_mult > 16u64 {
        return None;
    }
    let eff_depth: u64 = if depth == 0u32 { 1u64 } else { depth as u64 };
    if (layer as u64) >= eff_depth {
        return None;
    }
    let eff_lc: u64 = if line_cnt == 0u32 { 1u64 } else { line_cnt as u64 };
    let x_end = (origin_x as u64).checked_add(line_len as u64)?;
    let y_end = (origin_y as u64).checked_add(eff_lc)?;
    if x_end > (width as u64) || y_end > (height as u64) {
        return None;
    }
    let width_bytes = (width as u64).checked_mul(comp_mult)?;
    let blk_w: u64 = 64u64 << (bw_log2 as u64);
    let blk_h: u64 = 8u64 << (bh_log2 as u64);
    let blk_d: u64 = 1u64 << (bd_log2 as u64);
    proof {
        assert(bw_log2 <= 5u32 ==> (64u64 << (bw_log2 as u64)) >= 64u64 && (64u64 << (bw_log2 as u64)) <= 2048u64) by (bit_vector);
        assert(bh_log2 <= 5u32 ==> (8u64 << (bh_log2 as u64)) >= 8u64 && (8u64 << (bh_log2 as u64)) <= 256u64) by (bit_vector);
        assert(bd_log2 <= 5u32 ==> (1u64 << (bd_log2 as u64)) >= 1u64 && (1u64 << (bd_log2 as u64)) <= 32u64) by (bit_vector);
    }
    let aw_rem = width_bytes.checked_add(blk_w - 1u64)?;
    let aligned_w = (aw_rem / blk_w).checked_mul(blk_w)?;
    let ah_rem = (height as u64).checked_add(blk_h - 1u64)?;
    let aligned_h = (ah_rem / blk_h).checked_mul(blk_h)?;
    let ad_rem = eff_depth.checked_add(blk_d - 1u64)?;
    let aligned_d = (ad_rem / blk_d).checked_mul(blk_d)?;
    let wh = aligned_w.checked_mul(aligned_h)?;
    let total = wh.checked_mul(aligned_d)?;
    if total < 512u64 {
        return None;
    }
    Some(total)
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

/// Spec: 8-byte word `k` in `buf` is identically zero (`0u64`).
pub open spec fn spec_word_is_zero(buf: Seq<u8>, k: int) -> bool {
    forall|b: int| 0 <= b < 8 ==> #[trigger] buf[k * 8 + b] == 0u8
}

/// Spec: 8-byte word `k` in `old_buf` and `new_buf` are byte-for-byte equal.
pub open spec fn spec_word_eq(old_buf: Seq<u8>, new_buf: Seq<u8>, k: int) -> bool {
    forall|b: int| 0 <= b < 8 ==> #[trigger] old_buf[k * 8 + b] == new_buf[k * 8 + b]
}

/// Spec: 8-byte word `k` in `new_buf` is strictly monotonic over `old_buf`
/// (Astra Round-2 #8):
/// - `old == 0` AND `(new[0] & 7) != 0` (installing a brand-new valid PTE/PDE
///   into an empty slot — the ONLY words written during pre-copy commit), OR
/// - `old == new` AND (`new == 0` OR `(new[0] & 7) != 0`) (unchanged no-op
///   word — skipped at pre-copy commit time so zero halves are never written
///   early and live mappings are never replaced out of order).
/// Strictly rejects `0x8` sparse entries, clearing non-zero slots, and
/// replacing an existing non-zero word with a different valid word.
pub open spec fn spec_word_monotonic_safe(old_buf: Seq<u8>, new_buf: Seq<u8>, k: int) -> bool {
    (spec_word_is_zero(old_buf, k) && ((new_buf[k * 8] & 7u8) != 0u8))
        || (spec_word_eq(old_buf, new_buf, k)
            && (spec_word_is_zero(new_buf, k) || ((new_buf[k * 8] & 7u8) != 0u8)))
}

/// Spec: whole-buffer strictly monotonic pre-copy safety (Astra #2 & R2 #8):
/// - Both slices have equal non-empty 8-byte-aligned length.
/// - At least one 8-byte word installs a brand-new valid PTE/PDE over `0x0`.
/// - Every 8-byte word satisfies [`spec_word_monotonic_safe`].
pub open spec fn spec_monotonic_precopy_safe(old_buf: Seq<u8>, new_buf: Seq<u8>) -> bool {
    old_buf.len() == new_buf.len()
        && new_buf.len() >= 8
        && new_buf.len() % 8 == 0
        && (exists|k: int|
            0 <= k < new_buf.len() / 8
                && spec_word_is_zero(old_buf, k)
                && ((#[trigger] new_buf[k * 8]) & 7u8) != 0u8)
        && (forall|k: int|
            0 <= k < new_buf.len() / 8 ==> #[trigger] spec_word_monotonic_safe(old_buf, new_buf, k))
}

/// Helper: check whether all 8 bytes `buf[off..off+8]` are zero.
fn word_is_zero(buf: &[u8], off: usize) -> (r: bool)
    requires
        buf@.len() >= 8,
        off <= buf@.len() - 8,
    ensures
        r == (forall|b: int| 0 <= b < 8 ==> #[trigger] buf@[(off as int) + b] == 0u8),
{
    let _n = buf.len();
    let mut b: usize = 0;
    while b < 8
        invariant
            b <= 8,
            _n == buf@.len(),
            _n >= 8,
            off <= _n - 8,
            forall|j: int| 0 <= j < (b as int) ==> #[trigger] buf@[(off as int) + j] == 0u8,
        decreases 8 - b,
    {
        if buf[off + b] != 0u8 {
            return false;
        }
        b += 1;
    }
    true
}

/// Helper: check whether `old_buf[off..off+8] == new_buf[off..off+8]`.
fn word_eq(old_buf: &[u8], new_buf: &[u8], off: usize) -> (r: bool)
    requires
        old_buf@.len() == new_buf@.len(),
        new_buf@.len() >= 8,
        off <= new_buf@.len() - 8,
    ensures
        r == (forall|b: int| 0 <= b < 8 ==> #[trigger] old_buf@[(off as int) + b] == new_buf@[(off as int) + b]),
{
    let _n = new_buf.len();
    let mut b: usize = 0;
    while b < 8
        invariant
            b <= 8,
            old_buf@.len() == _n,
            new_buf@.len() == _n,
            _n >= 8,
            off <= _n - 8,
            forall|j: int| 0 <= j < (b as int) ==> #[trigger] old_buf@[(off as int) + j] == new_buf@[(off as int) + j],
        decreases 8 - b,
    {
        if old_buf[off + b] != new_buf[off + b] {
            return false;
        }
        b += 1;
    }
    true
}

/// Verify strictly monotonic pre-copy safety of `new_data` over current host
/// VRAM bytes `old_data`: allows GA102 16-byte single-size PD0 pairs
/// (`[0x0, valid_PDE]` / `[valid_PDE, 0x0]`) and fresh PT installs where new
/// valid entries land ONLY in `0x0` slots (and unchanged words are skipped at
/// commit time), while strictly rejecting ALL `0x8` sparse entries, ALL unmaps
/// of non-zero slots, AND ALL replacements of live non-zero entries with a
/// different value (Astra Round-2 #8).
pub fn precopy_monotonic_valid(old_data: &[u8], new_data: &[u8]) -> (r: bool)
    ensures
        r == spec_monotonic_precopy_safe(old_data@, new_data@),
{
    let n = new_data.len();
    if old_data.len() != n || n < 8 || (n & 7usize) != 0 {
        proof {
            assert(((n & 7usize) == 0usize) <==> (n % 8usize == 0usize)) by (bit_vector);
        }
        return false;
    }
    proof {
        assert(((n & 7usize) == 0usize) <==> (n % 8usize == 0usize)) by (bit_vector);
    }
    let words = n / 8;
    let mut has_new_install = false;
    let mut k: usize = 0;
    while k < words
        invariant
            old_data@.len() == n,
            new_data@.len() == n,
            n >= 8,
            n % 8 == 0,
            words == n / 8,
            k <= words,
            has_new_install <==> (exists|j: int|
                0 <= j < (k as int)
                    && spec_word_is_zero(old_data@, j)
                    && ((#[trigger] new_data@[j * 8]) & 7u8) != 0u8),
            forall|j: int|
                0 <= j < (k as int) ==> #[trigger] spec_word_monotonic_safe(
                    old_data@,
                    new_data@,
                    j,
                ),
        decreases words - k,
    {
        let off = match k.checked_mul(8) {
            Some(v) if v + 8 <= n => v,
            _ => return false,
        };
        let oz_zero = word_is_zero(old_data, off);
        if (new_data[off] & 7u8) != 0u8 {
            if oz_zero {
                has_new_install = true;
                proof {
                    assert(spec_word_is_zero(old_data@, k as int));
                    assert(spec_word_monotonic_safe(old_data@, new_data@, k as int));
                }
            } else if word_eq(old_data, new_data, off) {
                proof {
                    assert(spec_word_eq(old_data@, new_data@, k as int));
                    assert(spec_word_monotonic_safe(old_data@, new_data@, k as int));
                }
            } else {
                proof {
                    assert(!spec_word_is_zero(old_data@, k as int));
                    assert(!spec_word_eq(old_data@, new_data@, k as int));
                    assert(!spec_word_monotonic_safe(old_data@, new_data@, k as int));
                }
                return false;
            }
        } else {
            let nz_zero = word_is_zero(new_data, off);
            if !nz_zero || !oz_zero {
                proof {
                    assert(!spec_word_monotonic_safe(old_data@, new_data@, k as int));
                }
                return false;
            }
            proof {
                assert(spec_word_is_zero(new_data@, k as int));
                assert(spec_word_is_zero(old_data@, k as int));
                assert(spec_word_eq(old_data@, new_data@, k as int));
                assert(spec_word_monotonic_safe(old_data@, new_data@, k as int));
            }
        }
        k += 1;
    }
    has_new_install
}

/// Validate a REMAP constant-fill pre-copy candidate (1× 4-byte or 2× 4-byte
/// pattern) for Astra Findings #2 & #8: requires `dst_span >= 8`, 8-byte
/// aligned span, and non-zero low 3 bits `(remap_ca & 7) != 0` so no `0x0`
/// invalid or `0x8` sparse unmap can ever be pre-copied ahead of hardware
/// completion. Destination alignment `(h_pa & 7) == 0` is additionally enforced
/// by [`PreCopyRangeLog::can_record`] / [`PreCopyRangeLog::check_and_record`].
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

/// Bounded log of staged pre-copy AND deferred physical-DST write ranges in a
/// single GPFIFO batch (closes Astra Findings #2 & #8):
/// - Shared by sysmem/VA copy pre-copies AND REMAP constant-fill pre-copies.
/// - Enforces 8-byte destination alignment `(h_pa & 7) == 0` and 8-byte span
///   alignment `(len & 7) == 0` on every staged pre-copy.
/// - Tracks earlier deferred (non-pre-copied) writes in `deferred` and sets
///   `barrier` on overflow or unresolved `DST_VIRT`, preventing any later
///   staged pre-copy from leapfrogging an earlier deferred write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreCopyRangeLog {
    pub ranges: [PreCopyRange; MAX_STAGED_PRECOPIES],
    pub count: usize,
    pub deferred: [PreCopyRange; MAX_STAGED_PRECOPIES],
    pub deferred_cnt: usize,
    pub barrier: bool,
}

impl PreCopyRangeLog {
    /// Well-formedness: counts bounded, every active staged/deferred range is
    /// non-empty and non-overflowing, staged ranges are 8-byte aligned and
    /// pairwise disjoint, and no staged range overlaps an earlier deferred range
    /// recorded before it.
    pub open spec fn wf(&self) -> bool {
        self.count <= MAX_STAGED_PRECOPIES
            && self.deferred_cnt <= MAX_STAGED_PRECOPIES
            && (forall|i: int|
                0 <= i < (self.count as int) ==> (
                    (#[trigger] self.ranges@[i]).len >= 8u64
                        && (self.ranges@[i].h_pa & 7u64) == 0u64
                        && (self.ranges@[i].len & 7u64) == 0u64
                        && (self.ranges@[i].h_pa as int) + (self.ranges@[i].len as int)
                            <= (u64::MAX as int)
                ))
            && (forall|i: int|
                0 <= i < (self.deferred_cnt as int) ==> (
                    (#[trigger] self.deferred@[i]).len > 0u64
                        && (self.deferred@[i].h_pa as int) + (self.deferred@[i].len as int)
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
            r.deferred_cnt == 0,
            !r.barrier,
    {
        Self {
            ranges: [PreCopyRange { h_pa: 0, len: 0 }; MAX_STAGED_PRECOPIES],
            count: 0,
            deferred: [PreCopyRange { h_pa: 0, len: 0 }; MAX_STAGED_PRECOPIES],
            deferred_cnt: 0,
            barrier: false,
        }
    }

    /// Arm an ordering barrier (e.g. unresolved `DST_VIRT` or deferred-log
    /// overflow): suppresses all further pre-copies in this batch.
    pub fn mark_barrier(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).barrier,
    {
        self.barrier = true;
    }

    /// Record a deferred (non-pre-copied) physical DST write `[h_pa, h_pa + len)`
    /// so no subsequent pre-copy in this batch can leapfrog it (Astra #8).
    /// If the deferred table is full or `h_pa + len` overflows, arms `barrier`.
    pub fn record_deferred(&mut self, h_pa: u64, len: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            (len > 0u64
                && (h_pa as int) + (len as int) <= (u64::MAX as int)
                && old(self).deferred_cnt < MAX_STAGED_PRECOPIES)
                ==> (final(self).deferred_cnt == old(self).deferred_cnt + 1
                    && final(self).deferred@[old(self).deferred_cnt as int]
                        == PreCopyRange { h_pa, len }),
            (len > 0u64
                && ((h_pa as int) + (len as int) > (u64::MAX as int)
                    || old(self).deferred_cnt >= MAX_STAGED_PRECOPIES))
                ==> final(self).barrier,
    {
        if len == 0u64 {
            return;
        }
        if h_pa.checked_add(len).is_none() || self.deferred_cnt >= MAX_STAGED_PRECOPIES {
            self.barrier = true;
            return;
        }
        let idx = self.deferred_cnt;
        self.deferred[idx] = PreCopyRange { h_pa, len };
        self.deferred_cnt = idx + 1;
    }

    /// Read-only pre-check: returns `true` iff no barrier is armed, `h_pa` and
    /// `len` are 8-byte aligned with `len >= 8`, `[h_pa, h_pa + len)` does not
    /// overflow, fits in the log, and does not overlap any earlier staged
    /// pre-copy OR any earlier deferred write (Astra Findings #2 & #8).
    pub fn can_record(&self, h_pa: u64, len: u64) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok ==> (
                !self.barrier
                    && len >= 8u64
                    && (h_pa & 7u64) == 0u64
                    && (len & 7u64) == 0u64
                    && (h_pa as int) + (len as int) <= (u64::MAX as int)
                    && self.count < MAX_STAGED_PRECOPIES
                    && (forall|i: int|
                        0 <= i < (self.count as int) ==> !spec_ranges_overlap(
                            h_pa,
                            len,
                            (#[trigger] self.ranges@[i]).h_pa,
                            self.ranges@[i].len,
                        ))
                    && (forall|i: int|
                        0 <= i < (self.deferred_cnt as int) ==> !spec_ranges_overlap(
                            h_pa,
                            len,
                            (#[trigger] self.deferred@[i]).h_pa,
                            self.deferred@[i].len,
                        ))
            ),
    {
        if self.barrier
            || len < 8u64
            || (h_pa & 7u64) != 0u64
            || (len & 7u64) != 0u64
            || self.count >= MAX_STAGED_PRECOPIES
        {
            return false;
        }
        let end = match h_pa.checked_add(len) {
            Some(e) => e,
            None => return false,
        };
        let mut i: usize = 0;
        let rc = if self.count < MAX_STAGED_PRECOPIES {
            self.count
        } else {
            MAX_STAGED_PRECOPIES
        };
        while i < rc
            invariant
                self.wf(),
                !self.barrier,
                rc == self.count,
                i <= rc,
                rc < MAX_STAGED_PRECOPIES,
                len >= 8u64,
                (h_pa & 7u64) == 0u64,
                (len & 7u64) == 0u64,
                (end as int) == (h_pa as int) + (len as int),
                forall|k: int|
                    0 <= k < (i as int) ==> !spec_ranges_overlap(
                        h_pa,
                        len,
                        (#[trigger] self.ranges@[k]).h_pa,
                        self.ranges@[k].len,
                    ),
            decreases rc - i,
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
        let mut d: usize = 0;
        let dc = if self.deferred_cnt < MAX_STAGED_PRECOPIES {
            self.deferred_cnt
        } else {
            MAX_STAGED_PRECOPIES
        };
        while d < dc
            invariant
                self.wf(),
                !self.barrier,
                dc == self.deferred_cnt,
                d <= dc,
                dc <= MAX_STAGED_PRECOPIES,
                self.count < MAX_STAGED_PRECOPIES,
                len >= 8u64,
                (h_pa & 7u64) == 0u64,
                (len & 7u64) == 0u64,
                (end as int) == (h_pa as int) + (len as int),
                forall|k: int|
                    0 <= k < (self.count as int) ==> !spec_ranges_overlap(
                        h_pa,
                        len,
                        (#[trigger] self.ranges@[k]).h_pa,
                        self.ranges@[k].len,
                    ),
                forall|k: int|
                    0 <= k < (d as int) ==> !spec_ranges_overlap(
                        h_pa,
                        len,
                        (#[trigger] self.deferred@[k]).h_pa,
                        self.deferred@[k].len,
                    ),
            decreases dc - d,
        {
            let r = self.deferred[d];
            let r_end = match r.h_pa.checked_add(r.len) {
                Some(e) => e,
                None => return false,
            };
            if h_pa < r_end && r.h_pa < end {
                return false;
            }
            d += 1;
        }
        true
    }

    /// Check that `[h_pa, h_pa + len)` satisfies [`can_record`]; if so, record
    /// it and return `true`. Otherwise leave state unchanged and return `false`.
    pub fn check_and_record(&mut self, h_pa: u64, len: u64) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            ok ==> (
                !old(self).barrier
                    && len >= 8u64
                    && (h_pa & 7u64) == 0u64
                    && (len & 7u64) == 0u64
                    && (h_pa as int) + (len as int) <= (u64::MAX as int)
                    && final(self).count == old(self).count + 1
                    && (forall|i: int|
                        0 <= i < (old(self).count as int) ==> !spec_ranges_overlap(
                            h_pa,
                            len,
                            (#[trigger] old(self).ranges@[i]).h_pa,
                            old(self).ranges@[i].len,
                        ))
                    && (forall|i: int|
                        0 <= i < (old(self).deferred_cnt as int) ==> !spec_ranges_overlap(
                            h_pa,
                            len,
                            (#[trigger] old(self).deferred@[i]).h_pa,
                            old(self).deferred@[i].len,
                        ))
            ),
            !ok ==> (*final(self) == *old(self)),
    {
        if !self.can_record(h_pa, len) {
            return false;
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

/// Proof (fresh-VRAM soundness): if every 8-byte word in `new_buf` is valid
/// and `old_buf` is all-zero, then `new_buf` is strictly monotonic over `old_buf`.
pub proof fn lemma_all_valid_implies_monotonic(old_buf: Seq<u8>, new_buf: Seq<u8>)
    requires
        old_buf.len() == new_buf.len(),
        spec_all_entries_valid_ptes(new_buf),
        forall|i: int| 0 <= i < old_buf.len() ==> old_buf[i] == 0u8,
    ensures
        spec_monotonic_precopy_safe(old_buf, new_buf),
{
    assert(0int < new_buf.len() / 8);
    assert(spec_word_is_zero(old_buf, 0int));
    assert((new_buf[0int * 8] & 7u8) != 0u8);
    assert forall|k: int| 0 <= k < new_buf.len() / 8 implies #[trigger] spec_word_monotonic_safe(
        old_buf,
        new_buf,
        k,
    ) by {
        assert(spec_word_is_zero(old_buf, k));
        assert((new_buf[k * 8] & 7u8) != 0u8);
    }
}

/// Proof (Astra Round-2 #8): `spec_monotonic_precopy_safe` rejects replacing
/// ANY non-zero word with a different word (even if the new word is valid).
pub proof fn lemma_monotonic_rejects_live_replacement(
    old_buf: Seq<u8>,
    new_buf: Seq<u8>,
    bad_idx: int,
    nz_byte: int,
    diff_byte: int,
)
    requires
        old_buf.len() == new_buf.len(),
        new_buf.len() >= 8,
        new_buf.len() % 8 == 0,
        0 <= bad_idx < new_buf.len() / 8,
        0 <= nz_byte < 8,
        0 <= diff_byte < 8,
        old_buf[bad_idx * 8 + nz_byte] != 0u8,
        old_buf[bad_idx * 8 + diff_byte] != new_buf[bad_idx * 8 + diff_byte],
    ensures
        !spec_monotonic_precopy_safe(old_buf, new_buf),
{
    assert(!spec_word_is_zero(old_buf, bad_idx));
    assert(!spec_word_eq(old_buf, new_buf, bad_idx));
    assert(!spec_word_monotonic_safe(old_buf, new_buf, bad_idx));
}

/// Proof (Astra Finding #2): `spec_monotonic_precopy_safe` rejects ANY buffer
/// that overwrites a non-zero slot with `0x0`, OR installs a `0x8` sparse entry
/// anywhere (even over zero).
pub proof fn lemma_monotonic_rejects_unmap_and_sparse(
    old_buf: Seq<u8>,
    new_buf: Seq<u8>,
    bad_idx: int,
    nz_byte: int,
)
    requires
        old_buf.len() == new_buf.len(),
        new_buf.len() >= 8,
        new_buf.len() % 8 == 0,
        0 <= bad_idx < new_buf.len() / 8,
        0 <= nz_byte < 8,
        ((new_buf[bad_idx * 8] & 7u8) == 0u8)
            && (old_buf[bad_idx * 8 + nz_byte] != 0u8 || new_buf[bad_idx * 8] == 8u8),
    ensures
        !spec_monotonic_precopy_safe(old_buf, new_buf),
{
    if new_buf[bad_idx * 8] == 8u8 {
        assert(new_buf[bad_idx * 8 + 0] != 0u8);
        assert(!spec_word_is_zero(new_buf, bad_idx));
    } else {
        assert(old_buf[bad_idx * 8 + nz_byte] != 0u8);
        assert(!spec_word_is_zero(old_buf, bad_idx));
        if spec_word_eq(old_buf, new_buf, bad_idx) {
            assert(new_buf[bad_idx * 8 + nz_byte] != 0u8);
            assert(!spec_word_is_zero(new_buf, bad_idx));
        }
    }
    assert(!spec_word_monotonic_safe(old_buf, new_buf, bad_idx));
}

} // verus!
