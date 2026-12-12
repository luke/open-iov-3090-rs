//! Verus-verified pure GSP-RM RPC mediation helpers: payload bounds checks,
//! `GET_GSP_STATIC_INFO` & `BUS_GET_PCI_BAR_INFO` patching, per-VM handle/UPG/
//! ChID bank isolation, Astra C1 FBMEM buffer relocation, and RPC class/CTRL
//! classification (Phase 5).
//!
//! Guarantees (`#![no_std]`, `#![forbid(unsafe_code)]`, zero `assume`/`admit`):
//! - Zero out-of-bounds reads or writes on untrusted guest RPC payloads.
//! - Forged cross-VM root handle prefixes (`0xc1a1xxxx..0xc1b8xxxx`,
//!   `0xc1d1xxxx..0xc1dfxxxx`) and internal host handles are unconditionally
//!   rejected on `ALLOC_ROOT`.
//! - Per-VM `USERD` page bank (`upg < 16`, `upg + (vm_id - 1) * 16 < 512`) and
//!   per-VM `ChID` bank (`chid < 128`, `chid + (vm_id - 1) * 128`) are strictly
//!   disjoint across distinct `vm_id`s.
//! - Every RPC FBMEM buffer (`PROMOTE_CTX`, `INITIALIZE_CTX`, `DEFERRED_API`,
//!   `PROMOTE_FAULT_METHOD_BUFFERS`) is strictly contained in `slice` AND never
//!   overlaps any active channel `inst_base` (Astra C1/C2/C3).

#![allow(
    missing_docs,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::manual_range_contains,
    clippy::must_use_candidate,
    clippy::verbose_bit_mask
)]

use vstd::prelude::*;

use crate::ce_precopy::is_ce_class;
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

/// Minimum valid `GET_GSP_STATIC_INFO` payload length in bytes.
pub const STATIC_INFO_MIN_LEN: usize = 1656;

/// Minimum slice size required for static-info carveout patching (`32 MiB`).
pub const STATIC_INFO_MIN_SLICE: u64 = 33_554_432u64;

/// Minimum `BUS_GET_PCI_BAR_INFO` (`0x20801803`) RPC response payload length.
pub const PCI_BAR_INFO_MIN_LEN: usize = 24 + 8 + 48;

/// Local handling classification for `GSP_RM_CONTROL` commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtrlLocalAction {
    /// Displayless multi-VM vGPU: return `NV_ERR_NOT_SUPPORTED` (`0x56`) inside CTRL status.
    DisplaylessNotSupported,
    /// Multi-tenant UVM global fault / access-counter buffer: emulate OK (`0`).
    EmulateUvmOk,
    /// Physical NVLink link-training RPC (`0x20800a24`): return `0x56` inside CTRL status.
    EmulateNvlinkNotSupported,
    /// Forward (with normal allowlist/handle/buffer mediation) to host GSP-RM.
    Forward,
}

/// Classify whether a `GSP_RM_CONTROL` command is handled locally before
/// forwarding to GSP-RM.
pub fn classify_ctrl_local(cmd: u32) -> (r: CtrlLocalAction)
    ensures
        (cmd == 0x2080_0a4bu32 || cmd == 0x2080_0a01u32)
            <==> matches!(r, CtrlLocalAction::DisplaylessNotSupported),
        (cmd == 0x2080_0a9bu32
            || cmd == 0x2080_0a9du32
            || cmd == 0x2080_0a1du32
            || cmd == 0x2080_0a9cu32
            || cmd == 0x2080_0a9eu32
            || cmd == 0x2080_0a1eu32
            || cmd == 0x2080_1360u32)
            <==> matches!(r, CtrlLocalAction::EmulateUvmOk),
        (cmd == 0x2080_0a24u32)
            <==> matches!(r, CtrlLocalAction::EmulateNvlinkNotSupported),
{
    if cmd == 0x2080_0a4bu32 || cmd == 0x2080_0a01u32 {
        CtrlLocalAction::DisplaylessNotSupported
    } else if cmd == 0x2080_0a9bu32
        || cmd == 0x2080_0a9du32
        || cmd == 0x2080_0a1du32
        || cmd == 0x2080_0a9cu32
        || cmd == 0x2080_0a9eu32
        || cmd == 0x2080_0a1eu32
        || cmd == 0x2080_1360u32
    {
        CtrlLocalAction::EmulateUvmOk
    } else if cmd == 0x2080_0a24u32 {
        CtrlLocalAction::EmulateNvlinkNotSupported
    } else {
        CtrlLocalAction::Forward
    }
}

/// Classification of `GSP_RM_ALLOC` classes for mediation routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocClassKind {
    DisplaylessReject,
    Root,
    Device,
    Tsg,
    Channel,
    /// Unsupported GPFIFO channel classes (e.g. `0xc76f`, `0xc86f`, legacy `*6f`)
    /// that MUST be explicitly rejected before firmware submission rather than
    /// falling through to generic `Other` forwarding (Astra PR #4 Round-2 #7).
    DeniedChannel,
    Event,
    ReturnClient,
    EngineGr,
    EngineCe,
    EngineNvdec,
    EngineNvenc,
    Other,
}

/// Exact spec for GA102 `GSP_RM_ALLOC` mediation routing (`b8e7397` baseline).
pub open spec fn spec_classify_alloc_class(hcls: u32) -> AllocClassKind {
    if hcls == 0xc670u32 || hcls == 0xc67du32 || hcls == 0xc372u32 {
        AllocClassKind::DisplaylessReject
    } else if hcls == 0x0000u32 {
        AllocClassKind::Root
    } else if hcls == 0x0080u32 {
        AllocClassKind::Device
    } else if hcls == 0xa06cu32 {
        AllocClassKind::Tsg
    } else if hcls == 0xc56fu32 || hcls == 0xc46fu32 || hcls == 0xc36fu32 {
        AllocClassKind::Channel
    } else if (hcls & 0xffu32) == 0x6fu32 {
        AllocClassKind::DeniedChannel
    } else if hcls == 0x0005u32
        || hcls == 0x0078u32
        || hcls == 0x0079u32
        || hcls == 0x007eu32
        || hcls == 0x83deu32
    {
        AllocClassKind::Event
    } else if hcls == 0xc574u32 {
        AllocClassKind::ReturnClient
    } else if hcls == 0xc797u32 || hcls == 0xc7c0u32 || hcls == 0xc597u32 || hcls == 0xc5c0u32 {
        AllocClassKind::EngineGr
    } else if ((hcls & 0xffu32) == 0xb5u32) && hcls >= 0xc0b5u32 && hcls <= 0xc9b5u32 {
        AllocClassKind::EngineCe
    } else if hcls == 0xc7b0u32 || hcls == 0xc6b0u32 || hcls == 0xc4b0u32 || hcls == 0xb8b0u32 {
        AllocClassKind::EngineNvdec
    } else if hcls == 0xc7b7u32 || hcls == 0xc6b7u32 || hcls == 0xc4b7u32 {
        AllocClassKind::EngineNvenc
    } else {
        AllocClassKind::Other
    }
}

/// Classify a `GSP_RM_ALLOC` class ID (`hcls`).
pub fn classify_alloc_class(hcls: u32) -> (r: AllocClassKind)
    ensures
        r == spec_classify_alloc_class(hcls),
        (hcls == 0xc670u32 || hcls == 0xc67du32 || hcls == 0xc372u32)
            <==> matches!(r, AllocClassKind::DisplaylessReject),
        (hcls == 0x0000u32) <==> matches!(r, AllocClassKind::Root),
        (hcls == 0xc56fu32 || hcls == 0xc46fu32 || hcls == 0xc36fu32)
            <==> matches!(r, AllocClassKind::Channel),
        ((hcls & 0xffu32) == 0x6fu32
            && hcls != 0xc56fu32 && hcls != 0xc46fu32 && hcls != 0xc36fu32)
            <==> matches!(r, AllocClassKind::DeniedChannel),
        (hcls == 0x0005u32 || hcls == 0x0078u32 || hcls == 0x0079u32
            || hcls == 0x007eu32 || hcls == 0x83deu32)
            <==> matches!(r, AllocClassKind::Event),
{
    proof {
        assert((0xc670u32 & 0xffu32) != 0x6fu32
            && (0xc67du32 & 0xffu32) != 0x6fu32
            && (0xc372u32 & 0xffu32) != 0x6fu32
            && (0x0000u32 & 0xffu32) != 0x6fu32
            && (0x0080u32 & 0xffu32) != 0x6fu32
            && (0xa06cu32 & 0xffu32) != 0x6fu32
            && (0x0005u32 & 0xffu32) != 0x6fu32
            && (0x0078u32 & 0xffu32) != 0x6fu32
            && (0x0079u32 & 0xffu32) != 0x6fu32
            && (0x007eu32 & 0xffu32) != 0x6fu32
            && (0x83deu32 & 0xffu32) != 0x6fu32) by (bit_vector);
    }
    if hcls == 0xc670u32 || hcls == 0xc67du32 || hcls == 0xc372u32 {
        AllocClassKind::DisplaylessReject
    } else if hcls == 0x0000u32 {
        AllocClassKind::Root
    } else if hcls == 0x0080u32 {
        AllocClassKind::Device
    } else if hcls == 0xa06cu32 {
        AllocClassKind::Tsg
    } else if hcls == 0xc56fu32 || hcls == 0xc46fu32 || hcls == 0xc36fu32 {
        AllocClassKind::Channel
    } else if (hcls & 0xffu32) == 0x6fu32 {
        AllocClassKind::DeniedChannel
    } else if hcls == 0x0005u32
        || hcls == 0x0078u32
        || hcls == 0x0079u32
        || hcls == 0x007eu32
        || hcls == 0x83deu32
    {
        AllocClassKind::Event
    } else if hcls == 0xc574u32 {
        AllocClassKind::ReturnClient
    } else if hcls == 0xc797u32 || hcls == 0xc7c0u32 || hcls == 0xc597u32 || hcls == 0xc5c0u32 {
        AllocClassKind::EngineGr
    } else if is_ce_class(hcls) {
        AllocClassKind::EngineCe
    } else if hcls == 0xc7b0u32 || hcls == 0xc6b0u32 || hcls == 0xc4b0u32 || hcls == 0xb8b0u32 {
        AllocClassKind::EngineNvdec
    } else if hcls == 0xc7b7u32 || hcls == 0xc6b7u32 || hcls == 0xc4b7u32 {
        AllocClassKind::EngineNvenc
    } else {
        AllocClassKind::Other
    }
}

/// Validate a guest `ALLOC_ROOT` client handle `hc` and rewrite it into this
/// VM's disjoint `handle_prefix` (`0xc1a0_0000 | (vm_id << 16)`).
///
/// Rejects forged cross-VM handle prefixes (`0xc1a1_0000..=0xc1b8_0000`,
/// `0xc1d1_0000..=0xc1df_0000`) and internal host handles.
pub fn validate_guest_root_alloc_handle(
    hc: u32,
    handle_prefix: u32,
    is_internal: bool,
) -> (r: Option<u32>)
    ensures
        is_internal ==> r.is_none(),
        (hc == 0u32 && !is_internal) ==> r == Some(0u32),
        (hc != 0u32 && !is_internal && (
            ((hc & 0xffff_0000u32) >= 0xc1a1_0000u32 && (hc & 0xffff_0000u32) <= 0xc1b8_0000u32)
                || ((hc & 0xffff_0000u32) >= 0xc1d1_0000u32
                    && (hc & 0xffff_0000u32) <= 0xc1df_0000u32)
        )) ==> r.is_none(),
        r matches Some(host_hc) ==> (
            hc != 0u32 ==> (host_hc == ((hc & 0x0000_ffffu32) | handle_prefix))
        ),
{
    if is_internal {
        return None;
    }
    if hc == 0u32 {
        return Some(0u32);
    }
    let pfx = hc & 0xffff_0000u32;
    if (pfx >= 0xc1a1_0000u32 && pfx <= 0xc1b8_0000u32)
        || (pfx >= 0xc1d1_0000u32 && pfx <= 0xc1df_0000u32)
    {
        return None;
    }
    Some((hc & 0x0000_ffffu32) | handle_prefix)
}

/// Remap a channel's `USERD` page bank (`cflags[20:12]`) when `cflags & 0x200000 != 0`
/// into VM `vm_id`'s disjoint 16-page bank (`(vm_id - 1) * 16 .. +16 < 512`).
///
/// Returns `Some((host_cflags, patched))` on success, `None` if `upg >= 16` or
/// bank overflow occurs.
pub fn remap_chan_upg(cflags: u32, vm_id: u32) -> (r: Option<(u32, bool)>)
    ensures
        vm_id == 0u32 ==> r.is_none(),
        (vm_id >= 1u32 && (cflags & 0x0020_0000u32) == 0u32) ==> r == Some((cflags, false)),
        (vm_id >= 1u32 && (cflags & 0x0020_0000u32) != 0u32 && ((cflags >> 12u32) & 0x1ffu32) >= 16u32)
            ==> r.is_none(),
        r matches Some((hc, true)) ==> (
            vm_id > 1u32
                && ((cflags >> 12u32) & 0x1ffu32) < 16u32
                && (((hc >> 12u32) & 0x1ffu32) as int)
                    == (((cflags >> 12u32) & 0x1ffu32) as int) + ((vm_id - 1u32) as int) * 16
        ),
{
    if vm_id == 0u32 {
        return None;
    }
    if (cflags & 0x0020_0000u32) == 0u32 {
        return Some((cflags, false));
    }
    let upg = (cflags >> 12) & 0x1ffu32;
    if upg >= 16u32 {
        return None;
    }
    if vm_id == 1u32 {
        return Some((cflags, false));
    }
    let vm_idx = vm_id - 1u32;
    let vm_upg_off = match vm_idx.checked_mul(16u32) {
        Some(v) => v,
        None => return None,
    };
    let host_upg = match upg.checked_add(vm_upg_off) {
        Some(v) if v < 512u32 => v,
        _ => return None,
    };
    let host_cflags = (cflags & !0x001f_f000u32) | (host_upg << 12);
    proof {
        assert(host_upg < 512u32 ==> (((((cflags & !0x001f_f000u32) | (host_upg << 12u32)) >> 12u32) & 0x1ffu32) == host_upg))
            by (bit_vector);
    }
    Some((host_cflags, true))
}

/// Remap a guest channel ID (`p_chid`) in `PROMOTE_CTX` / `EVICT_CTX` /
/// `INITIALIZE_CTX` into VM `vm_id`'s disjoint 128-channel bank.
///
/// `0xffff_ffff` is the sentinel "unspecified" ChID and passes through unchanged.
/// Returns `Some((host_chid, patched))` on success, `None` if `chid >= 128` or overflow.
pub fn remap_chan_chid(chid: u32, vm_id: u32) -> (r: Option<(u32, bool)>)
    ensures
        vm_id == 0u32 ==> r.is_none(),
        (vm_id >= 1u32 && chid == 0xffff_ffffu32) ==> r == Some((0xffff_ffffu32, false)),
        (vm_id >= 1u32 && chid != 0xffff_ffffu32 && chid >= 128u32) ==> r.is_none(),
        r matches Some((h, true)) ==> (
            vm_id > 1u32
                && chid < 128u32
                && (h as int) == (chid as int) + ((vm_id - 1u32) as int) * 128
        ),
{
    if vm_id == 0u32 {
        return None;
    }
    if chid == 0xffff_ffffu32 {
        return Some((0xffff_ffffu32, false));
    }
    if chid >= 128u32 {
        return None;
    }
    if vm_id == 1u32 {
        return Some((chid, false));
    }
    let vm_idx = vm_id - 1u32;
    let off = match vm_idx.checked_mul(128u32) {
        Some(v) => v,
        None => return None,
    };
    let host_chid = match chid.checked_add(off) {
        Some(v) => v,
        None => return None,
    };
    Some((host_chid, true))
}

/// Derive the guest-visible work submit token from `host_tok` and channel `flags`.
pub fn compute_guest_work_token(flags: u32, host_tok: u32) -> (r: u32)
    ensures
        (flags & 0x0020_0000u32) == 0u32 ==> r == host_tok,
        (r & 0xffff_0000u32) == (host_tok & 0xffff_0000u32),
{
    if (flags & 0x0020_0000u32) == 0u32 {
        return host_tok;
    }
    proof {
        assert(((flags >> 12u32) & 0x1ffu32) <= 0x1ffu32) by (bit_vector);
        assert(((flags >> 8u32) & 7u32) <= 7u32) by (bit_vector);
    }
    let gchid = (((flags >> 12) & 0x1ffu32) * 8u32) + ((flags >> 8) & 7u32);
    let out = (host_tok & 0xffff_0000u32) | (gchid & 0x0000_ffffu32);
    proof {
        assert((((host_tok & 0xffff_0000u32) | (gchid & 0x0000_ffffu32)) & 0xffff_0000u32)
            == (host_tok & 0xffff_0000u32)) by (bit_vector);
    }
    out
}

/// Bounds check for `RPC_FN_ALLOC_MEMORY` (`fn = 4`): requires at least a 56-byte
/// header and `pg_cnt` 8-byte page addresses wholly within `payload_len`.
pub fn validate_alloc_mem_bounds(payload_len: usize, pg_cnt: u32) -> (ok: bool)
    ensures
        ok ==> (
            payload_len >= 56usize
                && 56 + (pg_cnt as int) * 8 <= (payload_len as int)
        ),
{
    if payload_len < 56usize {
        return false;
    }
    let rem = payload_len - 56usize;
    let max_pgs = rem / 8usize;
    (pg_cnt as usize) <= max_pgs
}

/// Bounds check for `PROMOTE_CTX` (`0x2080012b`) entry array: requires `cnt <= 16`
/// and `header_off + cnt * 32 <= buf_len` without overflow.
pub fn validate_promote_bounds(buf_len: usize, header_off: usize, cnt: u32) -> (ok: bool)
    ensures
        ok ==> (
            cnt <= 16u32
                && (header_off as int) + (cnt as int) * 32 <= (buf_len as int)
        ),
{
    if cnt > 16u32 {
        return false;
    }
    let entries_bytes: usize = (cnt as usize) * 32usize;
    match header_off.checked_add(entries_bytes) {
        Some(end) => end <= buf_len,
        None => false,
    }
}

/// Validate and relocate an RPC FBMEM buffer (`gpa`, `esz`) into `slice`,
/// optionally enforcing Astra C1 `inst_base` non-overlap (`check_inst == true`).
pub fn validate_rpc_fb_buf(
    sl: VramSlice,
    gpa: u64,
    esz: u64,
    check_inst: bool,
    insts: &[u64],
    inst_cnt: usize,
) -> (r: Option<u64>)
    requires
        inst_cnt <= insts@.len(),
    ensures
        r matches Some(h_fb) ==> (
            spec_slice_ok(sl)
                && esz > 0u64
                && in_range(gpa, esz, sl.size)
                && (h_fb as int) == (sl.base as int) + (gpa as int)
                && (check_inst ==> !spec_overlaps_any_inst(gpa, esz, insts@, inst_cnt as int))
        ),
        (check_inst && spec_overlaps_any_inst(gpa, esz, insts@, inst_cnt as int))
            ==> r.is_none(),
{
    if esz == 0u64 || !slice_ok(sl) || !range_ok(gpa, esz, sl.size) {
        return None;
    }
    let ic = if inst_cnt <= insts.len() {
        inst_cnt
    } else {
        insts.len()
    };
    if check_inst && overlaps_any_inst(gpa, esz, insts, ic) {
        return None;
    }
    sl.base.checked_add(gpa)
}

/// Spec: little-endian `u32` encoded at `buf[off..off+4]`.
pub open spec fn spec_le32(buf: Seq<u8>, off: int) -> u32 {
    (buf[off] as u32)
        | ((buf[off + 1] as u32) << 8u32)
        | ((buf[off + 2] as u32) << 16u32)
        | ((buf[off + 3] as u32) << 24u32)
}

/// Spec: little-endian `u64` encoded at `buf[off..off+8]`.
pub open spec fn spec_le64(buf: Seq<u8>, off: int) -> u64 {
    (spec_le32(buf, off) as u64) | ((spec_le32(buf, off + 4) as u64) << 32u64)
}

/// Helper: write a little-endian `u32` at `buf[off..off+4]` (panic-free).
#[inline]
fn put_le32(buf: &mut [u8], off: usize, v: u32)
    requires
        off <= usize::MAX - 4usize,
        off + 4 <= old(buf)@.len(),
    ensures
        final(buf)@.len() == old(buf)@.len(),
        spec_le32(final(buf)@, off as int) == v,
        forall|k: int| 0 <= k < old(buf)@.len() && (k < off as int || k >= off as int + 4)
            ==> final(buf)@[k] == old(buf)@[k],
{
    if let Some(end) = off.checked_add(4) {
        if end <= buf.len() {
            proof {
                assert((v & 0xffu32) <= 0xffu32) by (bit_vector);
                assert(((v >> 8u32) & 0xffu32) <= 0xffu32) by (bit_vector);
                assert(((v >> 16u32) & 0xffu32) <= 0xffu32) by (bit_vector);
                assert(((v >> 24u32) & 0xffu32) <= 0xffu32) by (bit_vector);
            }
            buf[off] = (v & 0xffu32) as u8;
            buf[off + 1] = ((v >> 8) & 0xffu32) as u8;
            buf[off + 2] = ((v >> 16) & 0xffu32) as u8;
            buf[off + 3] = ((v >> 24) & 0xffu32) as u8;
            proof {
                let b0 = buf@[off as int] as u32;
                let b1 = buf@[off as int + 1] as u32;
                let b2 = buf@[off as int + 2] as u32;
                let b3 = buf@[off as int + 3] as u32;
                assert((b0 | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32)) == v) by (bit_vector)
                    requires
                        b0 == (v & 0xffu32),
                        b1 == ((v >> 8u32) & 0xffu32),
                        b2 == ((v >> 16u32) & 0xffu32),
                        b3 == ((v >> 24u32) & 0xffu32);
            }
        }
    }
}

/// Helper: write a little-endian `u64` at `buf[off..off+8]` (panic-free).
#[inline]
fn put_le64(buf: &mut [u8], off: usize, v: u64)
    requires
        off <= usize::MAX - 8usize,
        off + 8 <= old(buf)@.len(),
    ensures
        final(buf)@.len() == old(buf)@.len(),
        spec_le64(final(buf)@, off as int) == v,
        forall|k: int| 0 <= k < old(buf)@.len() && (k < off as int || k >= off as int + 8)
            ==> final(buf)@[k] == old(buf)@[k],
{
    proof {
        assert((v & 0xffff_ffffu64) <= 0xffff_ffffu64) by (bit_vector);
        assert((v >> 32u64) <= 0xffff_ffffu64) by (bit_vector);
    }
    let lo = (v & 0xffff_ffffu64) as u32;
    let hi = (v >> 32) as u32;
    put_le32(buf, off, lo);
    put_le32(buf, off + 4, hi);
    proof {
        assert(spec_le32(buf@, off as int) == lo);
        assert(spec_le32(buf@, off as int + 4) == hi);
        assert(((lo as u64) | ((hi as u64) << 32u64)) == v) by (bit_vector)
            requires
                (lo as u64) == (v & 0xffff_ffffu64),
                (hi as u64) == (v >> 32u64);
    }
}

/// Helper: read a little-endian `u32` at `buf[off..off+4]` (panic-free).
#[inline]
fn get_le32(buf: &[u8], off: usize) -> (v: u32)
    requires
        off <= usize::MAX - 4usize,
        off + 4 <= buf@.len(),
    ensures
        v == spec_le32(buf@, off as int),
{
    if let Some(end) = off.checked_add(4) {
        if end <= buf.len() {
            return (buf[off] as u32)
                | ((buf[off + 1] as u32) << 8)
                | ((buf[off + 2] as u32) << 16)
                | ((buf[off + 3] as u32) << 24);
        }
    }
    0u32
}

/// Patch a `GET_GSP_STATIC_INFO` (`fn = 65`) response buffer in place to expose
/// only the VM's isolated VRAM slice `[0 .. slice_size)` and carveout offsets.
///
/// Proves zero out-of-bounds accesses, zero underflow on carveout subtraction,
/// and exact patched slice bounds (`region_cnt == 1`, `[0..slice_size-1]`,
/// `supportCompressed == 0`, `fb_length == slice_size`, `bar1/bar2/WPR` offsets).
pub fn patch_gsp_static_info(buf: &mut [u8], slice_size: u64) -> (ok: bool)
    ensures
        final(buf)@.len() == old(buf)@.len(),
        ok == (old(buf)@.len() >= STATIC_INFO_MIN_LEN && slice_size >= STATIC_INFO_MIN_SLICE),
        ok ==> (
            spec_le32(final(buf)@, 344) == 1u32
                && spec_le64(final(buf)@, 352) == 0u64
                && spec_le64(final(buf)@, 360) == slice_size - 1u64
                && final(buf)@[380] == 0u8
                && final(buf)@[381] == 1u8
                && final(buf)@[382] == 0u8
                && spec_le64(final(buf)@, 1224) == slice_size
                && spec_le64(final(buf)@, 1536) == slice_size - 0x0020_0000u64
                && spec_le64(final(buf)@, 1544) == slice_size - 0x001f_f000u64
                && spec_le64(final(buf)@, 1640) == slice_size - 0x0100_0000u64
                && spec_le64(final(buf)@, 1648) == slice_size - 0x0010_0000u64
        ),
{
    if buf.len() < STATIC_INFO_MIN_LEN || slice_size < STATIC_INFO_MIN_SLICE {
        return false;
    }
    // Zero fbRegionInfoParams (offset 344, 776 bytes -> [344..1120)).
    let mut i: usize = 344;
    while i < 1120usize
        invariant
            buf@.len() == old(buf)@.len(),
            buf@.len() >= STATIC_INFO_MIN_LEN,
            344usize <= i && i <= 1120usize,
        decreases 1120usize - i,
    {
        buf[i] = 0u8;
        i += 1;
    }
    // Single ISO-capable slice region [0 .. slice_size - 1].
    put_le32(buf, 344, 1u32);
    put_le64(buf, 344 + 8, 0u64);
    put_le64(buf, 344 + 16, slice_size - 1u64);
    put_le64(buf, 344 + 24, 0u64);
    put_le32(buf, 344 + 32, 0u32);
    buf[344 + 36] = 0u8; // supportCompressed
    buf[344 + 37] = 1u8; // supportISO
    buf[344 + 38] = 0u8; // bProtected

    // Patch fb_length (1224), bar1PdeBase (1536), bar2PdeBase (1544).
    put_le64(buf, 1224, slice_size);
    put_le64(buf, 1536, slice_size - 0x0020_0000u64);
    put_le64(buf, 1544, slice_size - 0x001f_f000u64);

    // Patch usable/reserved WPR bounds inside slice.
    put_le64(buf, 1640, slice_size - 0x0100_0000u64);
    put_le64(buf, 1648, slice_size - 0x0010_0000u64);
    true
}

/// Patch `NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO` (`0x20801803`) response so
/// `pciBarInfo[1]` advertises the guest's virtual `guest_bar1_bytes` (`256 MiB`)
/// even when host PF BAR1 is expanded via ReBAR (`8 GiB` / `32 GiB`).
pub fn patch_pci_bar1_info(buf: &mut [u8], guest_bar1_bytes: u64) -> (patched: bool)
    ensures
        final(buf)@.len() == old(buf)@.len(),
        old(buf)@.len() < PCI_BAR_INFO_MIN_LEN ==> !patched,
        patched ==> (
            old(buf)@.len() >= PCI_BAR_INFO_MIN_LEN
                && spec_le32(old(buf)@, 12) == 0u32
                && spec_le32(old(buf)@, 24) >= 2u32
                && spec_le32(final(buf)@, 60) == ((guest_bar1_bytes >> 20u64) & 0xffff_ffffu64) as u32
                && spec_le64(final(buf)@, 64) == guest_bar1_bytes
        ),
{
    if buf.len() < PCI_BAR_INFO_MIN_LEN {
        return false;
    }
    let ctrl_st = get_le32(buf, 12);
    if ctrl_st != 0u32 {
        return false;
    }
    let bar_cnt = get_le32(buf, 24);
    if bar_cnt < 2u32 {
        return false;
    }
    // pciBarInfo[1] starts at 24 + 8 + 24 = 56; barSize (MiB) at +4 (60), barSizeBytes at +8 (64).
    let bar_mib = ((guest_bar1_bytes >> 20) & 0xffff_ffffu64) as u32;
    put_le32(buf, 60, bar_mib);
    put_le64(buf, 64, guest_bar1_bytes);
    true
}

/// Proof sanity: distinct VMs (`vm1 != vm2`) have strictly disjoint ChID banks.
pub proof fn lemma_chid_banks_disjoint(vm1: u32, c1: u32, vm2: u32, c2: u32)
    requires
        vm1 >= 1u32,
        vm2 >= 1u32,
        vm1 != vm2,
        c1 < 128u32,
        c2 < 128u32,
    ensures
        (c1 as int) + ((vm1 - 1u32) as int) * 128 != (c2 as int) + ((vm2 - 1u32) as int) * 128,
{
}

/// Proof sanity: distinct VMs (`vm1 != vm2`) have strictly disjoint USERD page banks.
pub proof fn lemma_upg_banks_disjoint(vm1: u32, u1: u32, vm2: u32, u2: u32)
    requires
        vm1 >= 1u32,
        vm2 >= 1u32,
        vm1 != vm2,
        u1 < 16u32,
        u2 < 16u32,
    ensures
        (u1 as int) + ((vm1 - 1u32) as int) * 16 != (u2 as int) + ((vm2 - 1u32) as int) * 16,
{
}

/// Official NVIDIA 570.144 `NV_CHANNEL_ALLOC_PARAMS.flags` bit 7:
/// `NVOS04_FLAGS_CHANNEL_DENY_PHYSICAL_MODE_CE`.
pub const NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE: u32 = 1u32 << 7u32;

/// Official NVIDIA 570.144 `NV_CHANNEL_ALLOC_PARAMS.flags` bit 22:
/// `NVOS04_FLAGS_CHANNEL_DENY_AUTH_LEVEL_PRIV`.
pub const NVOS04_FLAGS_DENY_AUTH_LEVEL_PRIV: u32 = 1u32 << 22u32;

/// Official NVIDIA 570.144 `NV_CHANNEL_ALLOC_PARAMS.flags` bit 23:
/// `NVOS04_FLAGS_CHANNEL_SKIP_SCRUBBER` (NOT physical CE capability).
pub const NVOS04_FLAGS_SKIP_SCRUBBER: u32 = 1u32 << 23u32;

/// Bitmask for `NVOS04_FLAGS_CHANNEL_USERD_INDEX_*` & `USERD_INDEX_PAGE_*`
/// (bits `11:8` and `21:12`), cleared on host-shadowed channels whose hardware
/// USERD is a dedicated 4 KiB page at index 0.
pub const NVOS04_FLAGS_USERD_INDEX_MASK: u32 = 0x003f_ff00u32;

/// Result of host-enforced channel privilege policy (`enforce_chan_alloc_flags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChanPrivDecision {
    /// Outgoing `NV_CHANNEL_ALLOC_PARAMS.flags` sent to host GSP-RM.
    pub host_flags: u32,
    /// True iff this channel is permitted physical-mode CE (requires host shadowing).
    pub phys_ce_allowed: bool,
}

/// Determine whether a guest channel allocation requests physical-mode CE
/// capability on GA102: `COPY0` (`eng_type == 0x0b`) with bit 7
/// (`DENY_PHYSICAL_MODE_CE`) clear.
///
/// Verified across both Linux 570.144 and Windows 572.83:
/// - Only `COPY0` (`0x0b`) channels issue physical-mode CE work (RM kernel CE
///   `ho=0x2` and WDDM KMD paging CE).
/// - All other engines (`GR`, compute `0x0`, `COPY1..COPY9`, `NVDEC`, `NVENC`,
///   `NVJPG`, `OFA`) are unconditionally forced `DENY_PHYSICAL_MODE_CE |
///   DENY_AUTH_LEVEL_PRIV` in hardware.
/// - Bit 23 (`SKIP_SCRUBBER`) is intentionally NOT trusted as the security
///   boundary (PR #4 Astra scoping).
pub fn chan_requests_phys_ce(guest_flags: u32, eng_type: u32) -> (req: bool)
    ensures
        (guest_flags & NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE) != 0u32 ==> !req,
        eng_type != 0x0bu32 ==> !req,
{
    if (guest_flags & NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE) != 0u32 {
        return false;
    }
    eng_type == 0x0bu32
}

/// Enforce host channel privilege policy on outgoing `NV_CHANNEL_ALLOC_PARAMS.flags`
/// (called AFTER `remap_chan_upg` has remapped the VM's disjoint ChID bank):
/// - On EVERY unshadowed channel (`!is_shadowed`), unconditionally sets
///   `NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE` (bit 7) AND
///   `NVOS04_FLAGS_DENY_AUTH_LEVEL_PRIV` (bit 22), proving hardware denies
///   physical-mode CE and privileged host methods on every unshadowed route.
/// - On a host-shadowed channel (`is_shadowed`), preserves the VM-remapped
///   `USERD_INDEX_*` / `USERD_INDEX_PAGE_*` ChID bank bits (GSP-RM uses
///   `userdMem.base` directly for the host-owned 4 KiB `hw_userd` DMA page and
///   uses `USERD_INDEX_PAGE_VALUE * 8 + USERD_INDEX_VALUE` for ChID allocation;
///   every command word including `MEM_OP_D` is validated in immutable
///   host-owned shadow storage).
pub fn enforce_chan_alloc_flags(
    guest_flags: u32,
    is_shadowed: bool,
) -> (d: ChanPrivDecision)
    ensures
        !is_shadowed ==> (
            !d.phys_ce_allowed
            && (d.host_flags & NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE) != 0u32
            && (d.host_flags & NVOS04_FLAGS_DENY_AUTH_LEVEL_PRIV) != 0u32
        ),
        is_shadowed ==> (
            d.host_flags == guest_flags
            && d.phys_ce_allowed == ((guest_flags & NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE) == 0u32)
        ),
{
    if is_shadowed {
        let allow = (guest_flags & NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE) == 0u32;
        ChanPrivDecision {
            host_flags: guest_flags,
            phys_ce_allowed: allow,
        }
    } else {
        let out = guest_flags
            | NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE
            | NVOS04_FLAGS_DENY_AUTH_LEVEL_PRIV;
        proof {
            assert(((guest_flags | (1u32 << 7u32) | (1u32 << 22u32)) & (1u32 << 7u32)) != 0u32)
                by (bit_vector);
            assert(((guest_flags | (1u32 << 7u32) | (1u32 << 22u32)) & (1u32 << 22u32)) != 0u32)
                by (bit_vector);
        }
        ChanPrivDecision {
            host_flags: out,
            phys_ce_allowed: false,
        }
    }
}

/// Default-deny positive allowlist for child `GSP_RM_ALLOC` classes under a
/// host-shadowed physical-CE channel (`is_shadowed == true`).
///
/// Allows ONLY:
/// - Copy Engine classes (`is_ce_class(hcls)`: `0xc0b5..=0xc9b5`)
/// - Explicitly enumerated non-execution event classes (`AllocClassKind::Event`)
/// - `NV50_DEFERRED_API_CLASS` (`0x5080`), which Windows WDDM binds on `COPY0`
///   channels and whose deferred RM controls (`0x5080_0101`/`0x5080_0102`) are
///   strictly mediated by `classify_deferred_icmd` in `allowlist.rs`
/// - `GP100_UVM_SW` (`0xc076`), which Linux `nvidia-uvm` binds on `COPY0`
///   channels during init (`SET_OBJECT(0xc076)`) while all privileged `NVC076`
///   methods (`0x0104..=0x01ff`) are rejected by the shadow PB scanner
///
/// Rejects GR/Compute, NVDEC, NVENC, OFA, NVJPG, and every unknown (`Other`)
/// class before forwarding to firmware (Astra PR #4 Round-1 default-deny).
pub fn shadow_chan_child_allowed(hcls: u32) -> (ok: bool)
    ensures
        ok == (
            (((hcls & 0xffu32) == 0xb5u32) && hcls >= 0xc0b5u32 && hcls <= 0xc9b5u32)
            || hcls == 0x0005u32
            || hcls == 0x0078u32
            || hcls == 0x0079u32
            || hcls == 0x007eu32
            || hcls == 0x5080u32
            || hcls == 0x83deu32
            || hcls == 0xc076u32
        ),
{
    is_ce_class(hcls)
        || hcls == 0x5080u32
        || hcls == 0xc076u32
        || matches!(classify_alloc_class(hcls), AllocClassKind::Event)
}

/// Single canonical predicate shared between Rust and C for `GSP_RM_ALLOC`
/// classes that require explicit commit callbacks (`Root` or supported `Channel`).
pub fn is_tracked_alloc_class(hcls: u32) -> (r: bool)
    ensures
        r == (hcls == 0x0000u32 || hcls == 0xc56fu32 || hcls == 0xc46fu32 || hcls == 0xc36fu32),
{
    matches!(classify_alloc_class(hcls), AllocClassKind::Root | AllocClassKind::Channel)
}

} // verus!
