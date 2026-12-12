//! Safe, `#![no_std]`, `#![forbid(unsafe_code)]` GSP-RM RPC mediator replacing
//! C `guest_handle_one_rpc` and `mdev_translate_mem_desc` (Phase 5).
//!
//! Architecture:
//! - Every payload byte read/write is bounds-checked via `.get()` / `.get_mut()`
//!   (panic-never; zero raw pointer arithmetic on untrusted guest buffers).
//! - Every security/isolation decision delegates directly to Verus-verified
//!   functions in `vgpu_core` (`rpc_med`, `allowlist`, `ce_precopy`).
//! - Kernel locking and hardware I/O stay strictly inside atomic `RpcMedOps`
//!   callbacks implemented by `vgpu_rs_mdev.c` (`prepare -> effect -> finish`
//!   with zero lock nesting across FFI and zero re-entrant mutable borrows).

#![allow(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::verbose_bit_mask,
    clippy::similar_names
)]

use vgpu_core::allowlist::{
    Action, PolicyMode, classify_deferred_icmd, classify_internal_ctrl, decide_rpc_fn,
};
use vgpu_core::arch::{
    SupportedProfile, profile_chan_requests_phys_ce, profile_classify_alloc_kind,
    profile_shadow_chan_child_allowed, profile_va_range_in_domain,
};
use vgpu_core::gmmu_ga102::va_overlaps_shadow_hole;
use vgpu_core::rpc_med::{
    AllocClassKind, CtrlLocalAction, STATIC_INFO_MIN_LEN,
    classify_ctrl_local, compute_guest_work_token, enforce_chan_alloc_flags, patch_gsp_static_info,
    patch_pci_bar1_info, remap_chan_chid, remap_chan_upg, validate_alloc_mem_bounds,
    validate_guest_root_alloc_handle, validate_promote_bounds, validate_rpc_fb_buf,
};
use vgpu_core::types::VramSlice;

pub const RPC_FN_SET_GUEST_SYS_INFO: u32 = 1;
pub const RPC_FN_ALLOC_MEMORY: u32 = 4;
pub const RPC_FN_FREE: u32 = 10;
pub const RPC_FN_DUP_OBJECT: u32 = 21;
pub const RPC_FN_UNLOAD_GUEST: u32 = 47;
pub const RPC_FN_SET_PAGE_DIR: u32 = 54;
pub const RPC_FN_GET_GSP_STATIC_INFO: u32 = 65;
pub const RPC_FN_UPDATE_BAR_PDE: u32 = 70;
pub const RPC_FN_GSP_SET_SYS_INFO: u32 = 72;
pub const RPC_FN_SET_REGISTRY: u32 = 73;
pub const RPC_FN_GSP_RM_CONTROL: u32 = 76;
pub const RPC_FN_UNSET_PAGE_DIR: u32 = 79;
pub const RPC_FN_GSP_RM_ALLOC: u32 = 103;
pub const RPC_FN_INIT_GSP_TRACE_CRASH_BUFFER: u32 = 228;

/// NV_ERR_GENERIC (`0x1f`) and NV_ERR_NOT_SUPPORTED (`0x56`).
pub const NV_ERR_GENERIC: u32 = 0x1f;
pub const NV_ERR_NOT_SUPPORTED: u32 = 0x56;

/// Current v2 channel `inst_base` snapshot capacity (matches `VGPU_MDEV_MAX_CHANS = 256`
/// so snapshots never truncate live channels).
pub const RPC_MAX_CHAN_INSTS: usize = 256;

/// Static per-mdev immutable context passed to [`mdev_handle_rpc_v2`].
#[derive(Debug, Clone, Copy)]
pub struct RpcVmCfg {
    pub profile: SupportedProfile,
    pub vm_id: u32,
    pub handle_prefix: u32,
    pub slice: VramSlice,
    pub guest_bar1_bytes: u64,
    pub has_rusd: bool,
    pub rusd_dma: u64,
}

/// Pre-alloc action returned by [`RpcMedOps::alloc_engine_pre`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnginePreAction {
    Forward,
    EmulatedGoldenOk,
}

/// Global singleton acquisition state (`0x20800afe` / `0x20800a9f`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingletonClaim {
    EmulateOk,
    Claimed,
    FailBusy,
}

/// Golden `PROMOTE_CTX` (`0x2080012b` on `0xbaba0045`) coordination result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenPromoteAction {
    ProceedForward,
    EmulatedOk,
    TimeoutFail,
}

/// Host-owned physical-CE shadow backing prepared BEFORE forwarding a `COPY0`
/// channel `ALLOC` RPC to host GSP-RM (PR #4).
#[derive(Debug, Clone, Copy, Default)]
pub struct ChanShadowPrep {
    pub shadow_hdl: u64,
    pub gp_offset: u64,
    pub gp_entries: u32,
    pub userd_dma: u64,
    pub userd_size: u64,
    pub mthdbuf_dma: u64,
    pub mthdbuf_size: u64,
    pub inst_dma: u64,
    pub inst_size: u64,
    pub gpfifo_bytes: u64,
}

/// Decoded channel allocation metadata passed to [`RpcMedOps::alloc_chan_commit`].
#[derive(Debug, Clone, Copy)]
pub struct ChanAllocCommit {
    pub hc: u32,
    pub hp: u32,
    pub ho: u32,
    pub host_hc: u32,
    pub flags: u32,
    pub h_vaspace: u32,
    pub cid: u32,
    pub gp_offset: u64,
    pub gp_entries: u32,
    pub eng_type: u32,
    pub inst_base: u64,
    pub inst_is_sys: bool,
    pub errn_base: u64,
    pub errn_is_sys: bool,
    pub userd_base: u64,
    pub userd_is_sys: bool,
    pub is_shadowed: bool,
    pub shadow_hdl: u64,
    pub host_inst_dma: u64,
}

/// VAS reserved PDE level descriptor (`0x90f10106`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VasReserveLevel {
    pub pa: u64,
    pub ap: u32,
    pub page_shift: u8,
}

/// Decoded `PROMOTE_CTX` entry passed for golden replay inspection.
#[derive(Debug, Clone, Copy, Default)]
pub struct PromoteEntryMeta {
    pub gpa: u64,
    pub esz: u64,
    pub pattr: u32,
    pub bid: u16,
}

/// Outcome of forwarding one host RPC via [`RpcMedOps::host_raw_rpc_ex`].
///
/// Explicitly distinguishes a pre-submit cancellation (`NeverSubmitted`, e.g.
/// overlapping VFIO unmap detected BEFORE calling firmware) from a post-submit
/// transport error (`SubmittedUnknown`), so pre-submit cancellation frees
/// prepared shadow storage cleanly without latching firmware ambiguity or
/// triggering PF-wide teardown escalation (Astra PR #4 Round-2 #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpcRawResult {
    /// Firmware returned a reply `(rpc_res, rsp_len)`.
    Replied(u32, usize),
    /// Canceled strictly BEFORE firmware submission (`rpc_alloc_submitted == false`).
    NeverSubmitted,
    /// Submitted to firmware (or unknown transport failure after submission).
    SubmittedUnknown,
}

/// Atomic kernel-effect callbacks provided by `vgpu_rs_mdev.c`.
pub trait RpcMedOps {
    /// Post a status reply record back into the guest status queue.
    fn post_reply(&mut self, fn_num: u32, rpc_res: u32, rpc_seq: u32, payload: &[u8]);

    /// Forward an encoded host request `tx` to real GSP-RM, writing reply bytes
    /// into `rsp` and returning `Some((rpc_res, rsp_len))` on transport success.
    fn host_raw_rpc(&mut self, fn_num: u32, tx: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)>;

    /// Tri-state host RPC forwarding distinguishing `NeverSubmitted` from
    /// `SubmittedUnknown`. Default implementation delegates to [`Self::host_raw_rpc`].
    fn host_raw_rpc_ex(&mut self, fn_num: u32, tx: &[u8], rsp: &mut [u8]) -> RpcRawResult {
        match self.host_raw_rpc(fn_num, tx, rsp) {
            Some((res, len)) => RpcRawResult::Replied(res, len),
            None => RpcRawResult::SubmittedUnknown,
        }
    }

    /// Copy the host's boot-time `GET_GSP_STATIC_INFO` snapshot into `rsp`,
    /// returning `Some(len)` if present and valid.
    fn copy_static_info_snapshot(&mut self, rsp: &mut [u8]) -> Option<usize>;

    /// Remap a guest handle into host namespace (`None` if foreign/unmapped).
    fn remap_handle_in(&mut self, guest_h: u32) -> Option<u32>;

    /// Return `true` iff `h` is a host-internal GSP handle (`hInternalClient/Device/Subdevice`).
    fn is_internal_handle(&mut self, h: u32) -> bool;

    /// Pin a single 4 KiB guest sysmem GPA and return its host DMA address.
    fn pin_gpa(&mut self, gpa: u64) -> Option<u64>;

    /// Pin a contiguous (or bounce-allocated) guest sysmem buffer `[gpa, gpa + sz)`.
    fn pin_contig_or_dma(&mut self, gpa: u64, sz: u64) -> Option<u64>;

    /// Snapshot active channel `inst_base` GPAs into `out`, returning count.
    fn snapshot_insts(&mut self, out: &mut [u64]) -> usize;

    /// Apply `UPDATE_BAR_PDE` (`fn = 70`) host state & hardware BAR1 sync/revoke.
    fn on_update_bar_pde(&mut self, bar_type: u32, entry: u64, shift: u64);

    /// Checked `UPDATE_BAR_PDE` (`fn = 70`): returns `true` iff hardware BAR1 sync/revoke succeeded.
    fn on_update_bar_pde_checked(&mut self, bar_type: u32, entry: u64, shift: u64) -> bool {
        self.on_update_bar_pde(bar_type, entry, shift);
        true
    }

    /// Apply `UNLOADING_GUEST_DRIVER` (`fn = 47`) checked teardown; returns `true` on clean completion.
    fn on_unload_guest(&mut self) -> bool;

    /// Check whether per-VM root client table has a free slot.
    fn alloc_root_has_slot(&mut self) -> bool;

    /// Commit `ALLOC_ROOT` into HandleMap + root client table (freeing `host_hc`
    /// on host if insertion fails). Returns `true` on success.
    fn alloc_root_commit(&mut self, guest_hc: u32, host_hc: u32, hcls: u32) -> bool;

    /// Check whether per-VM channel table has a free slot.
    fn alloc_chan_has_slot(&mut self) -> bool;

    /// Prepare host-owned immutable shadow command storage (`hw_userd`, `hw_mthdbuf`,
    /// `hw_inst`, `shadow_gpfifo`, `shadow_pb`, `completion_page`, `priv_pd3`) BEFORE
    /// forwarding a physical-CE channel `ALLOC` RPC. Returns `None` if quotas or
    /// allocations fail (caller rejects `ALLOC` cleanly).
    fn alloc_chan_prep_shadow(
        &mut self,
        _guest_gp_entries: u32,
        _guest_inst_base: u64,
        _guest_inst_is_sys: bool,
        _guest_mthdbuf_sz: u64,
    ) -> Option<ChanShadowPrep> {
        None
    }

    /// Dispose or retain prepared shadow storage when channel `ALLOC` fails:
    /// - `definitely_rejected == true`: firmware never bound it (free immediately).
    /// - `definitely_rejected == false`: ambiguous outcome (retain until confirmed
    ///   VM-local isolation or confirmed PF stop).
    fn alloc_chan_abort_shadow(&mut self, _shadow_hdl: u64, _definitely_rejected: bool) {}

    /// Returns `true` iff `(hc, hp)` refers to an active shadowed physical-CE channel
    /// (used to reject binding non-CE engines onto a shadowed physical-CE channel).
    fn is_shadowed_chan(&mut self, _hc: u32, _chan_ho: u32) -> bool {
        false
    }

    /// Look up the inherited `engineType` of an active parent TSG `(hc, hp)`,
    /// returning `0` if `hp` is not a tracked TSG or has no `engineType`.
    fn lookup_tsg_eng_type(&mut self, _hc: u32, _hp: u32) -> u32 {
        0
    }

    /// Check whether a free TSG tracking slot exists before forwarding `0xa06c`
    /// so committed TSG allocations are never silently dropped on table exhaustion.
    fn alloc_tsg_has_slot(&mut self) -> bool {
        true
    }

    /// Allocate a host-owned DMA copy of a `0FB` guest channel instance block
    /// (with PDB `+0x200..+0x208` zeroed) so the guest cannot forge hardware PDBs
    /// in guest sysmem.
    fn alloc_host_inst(&mut self, _gpa: u64, _sz: u64) -> Option<u64> {
        None
    }

    /// Commit newly allocated channel, enforce Astra C1 `inst_base` protection,
    /// and bind initial work submit token.
    fn alloc_chan_commit(&mut self, info: &ChanAllocCommit);

    /// Commit newly allocated TSG (`0xa06c`).
    fn alloc_tsg_commit(&mut self, hc: u32, hp: u32, ho: u32, eng_type: u32);

    /// Pre-forward hook for engine object allocation (`GR`/`CE`/`NVDEC`/`NVENC`).
    fn alloc_engine_pre(&mut self, hc: u32, hp: u32, ho: u32, hcls: u32) -> EnginePreAction;

    /// Post-forward hook for engine object allocation (re-query token + golden snap).
    fn alloc_engine_post(&mut self, hc: u32, hp: u32, host_hc: u32, hcls: u32);

    /// Acquire transactional global singleton (`0x20800afe` / `0x20800a9f`).
    fn ctrl_singleton_acquire(&mut self, cmd: u32) -> SingletonClaim;

    /// Complete or quarantine a claimed global singleton after host RPC returns.
    fn ctrl_singleton_finish(&mut self, cmd: u32, transport_ok: bool, ctrl_status: u32);

    /// Execute `0x90f10106` (`COPY_SERVER_RESERVED_PDES`) under `pt_lock`,
    /// mutating each `levels[k].pa` to `nd->dma` and `levels[k].ap` to `4`.
    fn ctrl_vas_copy_reserved_pdes(&mut self, va_lo: u64, levels: &mut [VasReserveLevel]) -> bool;

    /// Coordinate golden `PROMOTE_CTX` (`ch_ho == 0xbaba0045` with `bid 10|11`).
    fn ctrl_golden_promote_try(
        &mut self,
        ch_ho: u32,
        entries: &[PromoteEntryMeta],
    ) -> GoldenPromoteAction;

    /// Record golden buffer descriptor (`bid 9..=11`) while owning golden capture.
    /// Returns `Some(0)` to keep the normal translated PA, `Some(pf_pa)` to redirect
    /// firmware capture into a PF-owned buffer unmapped from the guest (Astra R2 #11),
    /// or `None` if PF-owned capture allocation failed (caller aborts `PROMOTE_CTX`).
    fn ctrl_golden_promote_record(
        &mut self,
        bid: u16,
        is_sys: bool,
        gpa: u64,
        hdma: u64,
        sz: u64,
    ) -> Option<u64>;

    /// Release or quarantine golden capture ownership if `PROMOTE_CTX` failed.
    /// When `firmware_visible` is `true` (request already submitted to GSP-RM,
    /// e.g. ambiguous transport failure or firmware rejection), firmware-visible
    /// PF capture buffers MUST be quarantined and kept allocated until confirmed
    /// GSP teardown rather than freed immediately (Astra Round-3 #11).
    fn ctrl_golden_promote_abort(&mut self, firmware_visible: bool);

    /// Synchronize guest VAS (and optionally mark BAR1-mapped PTs dirty).
    fn ctrl_sync_vas(&mut self, mark_bar1_pts_dirty: bool);

    /// Query all unbound channel work tokens after `GPFIFO_SCHEDULE`/`TSG` bind.
    fn ctrl_query_unbound_tokens(&mut self);

    /// Bind `host_tok` on channel `(hc, ho)` with derived `guest_tok`.
    /// Returns `Some(final_guest_tok)` if the channel was found and bound.
    fn ctrl_bind_work_token(&mut self, hc: u32, ho: u32, host_tok: u32) -> Option<u32>;

    /// Check if `FREE(hr, ho)` targets an emulated golden engine object and clear it.
    fn free_check_emul_golden(&mut self, hr: u32, ho: u32) -> bool;

    /// Commit `FREE(hr, hp, ho)` cascade (root client / TSG / channels / tokens / set_pd3).
    fn free_commit(&mut self, hr: u32, hp: u32, ho: u32, host_hr: u32);

    /// Reserve `set_pd3` slot and mirror guest PD3 root for `SET_PAGE_DIR` (`fn = 54`).
    fn set_pd_prepare_and_mirror(
        &mut self,
        hc: u32,
        hvas: u32,
        gpa: u64,
        pdb_sys: bool,
    ) -> Option<(i32, u64)>;

    /// Commit `set_pd3` slot after GSP accepts `SET_PAGE_DIR`.
    fn set_pd_commit(
        &mut self,
        slot_idx: i32,
        hc: u32,
        hd: u32,
        hvas: u32,
        gpa: u64,
        pdb_sys: bool,
        mirror_dma: u64,
    );

    /// Retire matching `set_pd3` entries after GSP accepts `UNSET_PAGE_DIR` (`fn = 79`).
    fn unset_pd_commit(&mut self, hc: u32, hvas: u32);
}

// ---------------------------------------------------------------------------
// Panic-free little-endian slice helpers
// ---------------------------------------------------------------------------

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([*s.first()?, *s.get(1)?]))
}

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([
        *s.first()?,
        *s.get(1)?,
        *s.get(2)?,
        *s.get(3)?,
    ]))
}

fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    let lo = rd_u32(b, off)?;
    let hi = rd_u32(b, off.checked_add(4)?)?;
    Some((u64::from(hi) << 32) | u64::from(lo))
}

fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s;
    }
}

fn wr_u32(b: &mut [u8], off: usize, v: u32) -> bool {
    let Some(end) = off.checked_add(4) else {
        return false;
    };
    let Some(dst) = b.get_mut(off..end) else {
        return false;
    };
    copy_bytes(dst, &v.to_le_bytes());
    true
}

fn wr_u64(b: &mut [u8], off: usize, v: u64) -> bool {
    let Some(end) = off.checked_add(8) else {
        return false;
    };
    let Some(dst) = b.get_mut(off..end) else {
        return false;
    };
    copy_bytes(dst, &v.to_le_bytes());
    true
}

fn copy_slice(dst: &mut [u8], src: &[u8]) -> bool {
    let Some(d) = dst.get_mut(..src.len()) else {
        return false;
    };
    copy_bytes(d, src);
    true
}

/// Confirmed firmware RPC success requires transport success (caller checked
/// `Some((rpc_res, rsp_len))`), outer GSP-RM result `rpc_res == 0`, reply
/// payload containing the inner status word at `st_off`, AND inner status `== 0`
/// (Astra Review Finding #5).
fn rpc_confirmed_ok(rpc_res: u32, rsp_slice: &[u8], st_off: usize) -> bool {
    rpc_res == 0 && rd_u32(rsp_slice, st_off) == Some(0)
}

/// Remap a non-internal guest handle:
/// - `0` passes through as `0`.
/// - Internal host handles (`0xc1d0_0001` etc.) are ALWAYS rejected (`None`).
/// - Root/client handles are remapped through the per-VM `HandleMap` to their
///   host-allocated `0xc1a1..` client handle (foreign VM root prefixes are
///   rejected by `validate_guest_root_alloc_handle` and `is_foreign_root_handle`).
/// - Client-scoped child handles (whose namespace is already isolated by the
///   remapped host root client handle) pass through unchanged on a `HandleMap`
///   miss, while still being rejected if they collide with internal host handles.
fn remap_guest_non_internal<O: RpcMedOps>(ops: &mut O, h: u32) -> Option<u32> {
    if h == 0 {
        return Some(0);
    }
    if ops.is_internal_handle(h) {
        return None;
    }
    let rh = ops.remap_handle_in(h)?;
    if rh == 0 { None } else { Some(rh) }
}

/// Translate one 24-byte `NV_MEMORY_DESC_PARAMS` in place (`replaces mdev_translate_mem_desc`).
fn translate_mem_desc<O: RpcMedOps>(cfg: &RpcVmCfg, ops: &mut O, desc: &mut [u8]) -> bool {
    let (Some(base), Some(size), Some(aspace)) = (rd_u64(desc, 0), rd_u64(desc, 8), rd_u32(desc, 16))
    else {
        return false;
    };
    if size == 0 {
        return true;
    }
    if base.checked_add(size).is_none() {
        return false;
    }
    match aspace {
        2 => {
            // ADDR_FBMEM
            let Some(host_fb) = validate_rpc_fb_buf(cfg.slice, base, size, false, &[], 0) else {
                return false;
            };
            wr_u64(desc, 0, host_fb)
        }
        1 => {
            // ADDR_SYSMEM
            let Some(hpa) = ops.pin_contig_or_dma(base, size) else {
                return false;
            };
            wr_u64(desc, 0, hpa)
        }
        _ => false,
    }
}

/// Translate a single FBMEM/SYSMEM context buffer entry (`PROMOTE_CTX` / `INITIALIZE_CTX`),
/// enforcing Astra C1 (`inst_base` exclusion) on FBMEM.
fn translate_ctx_buf<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    insts: &[u64],
    inst_cnt: usize,
    gpa: u64,
    esz: u64,
    pattr: u32,
) -> Option<(u64, u64)> {
    if (pattr & 0x3u32) == 0 {
        let hfb = validate_rpc_fb_buf(cfg.slice, gpa, esz, true, insts, inst_cnt)?;
        Some((hfb, 0))
    } else {
        let hdma = ops.pin_contig_or_dma(gpa, esz)?;
        Some((hdma, hdma))
    }
}

// ---------------------------------------------------------------------------
// Per-RPC handlers
// ---------------------------------------------------------------------------

fn handle_static_info<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    rsp: &mut [u8],
) {
    let is_r580_zero_fb = cfg.profile == SupportedProfile::Gb10DgxSpark;
    let min_len = if is_r580_zero_fb {
        crate::rm_client::GSP_STATIC_INFO_R580_SIZE
    } else {
        STATIC_INFO_MIN_LEN
    };
    let rsp_len = if let Some(len) = ops.copy_static_info_snapshot(rsp) {
        if len >= min_len && len <= rsp.len() {
            len
        } else {
            let Some((res, len2)) = ops.host_raw_rpc(RPC_FN_GET_GSP_STATIC_INFO, req, rsp) else {
                ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, NV_ERR_GENERIC, rpc_seq, &[]);
                return;
            };
            if res != 0 || len2 < min_len || len2 > rsp.len() {
                let err = if res != 0 { res } else { NV_ERR_GENERIC };
                ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, err, rpc_seq, &[]);
                return;
            }
            len2
        }
    } else {
        let Some((res, len2)) = ops.host_raw_rpc(RPC_FN_GET_GSP_STATIC_INFO, req, rsp) else {
            ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, NV_ERR_GENERIC, rpc_seq, &[]);
            return;
        };
        if res != 0 || len2 < min_len || len2 > rsp.len() {
            let err = if res != 0 { res } else { NV_ERR_GENERIC };
            ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, err, rpc_seq, &[]);
            return;
        }
        len2
    };

    let Some(rsp_slice) = rsp.get_mut(..rsp_len) else {
        ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, NV_ERR_GENERIC, rpc_seq, &[]);
        return;
    };
    if is_r580_zero_fb {
        // Never leak PF BAR1/BAR2 page-directory physical bases (R580 offsets 1664 and 1672),
        // and clear host bAtsSupported (offset 1741) so guest UVM uses mirrored GMMU page
        // tables instead of host SMMU PASIDs.
        if !wr_u64(rsp_slice, 1664, 0) || !wr_u64(rsp_slice, 1672, 0) {
            ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, NV_ERR_GENERIC, rpc_seq, &[]);
            return;
        }
        if let Some(ats) = rsp_slice.get_mut(1741) {
            *ats = 0;
        }
    } else if !patch_gsp_static_info(rsp_slice, cfg.slice.size) {
        ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, NV_ERR_GENERIC, rpc_seq, &[]);
        return;
    }
    ops.post_reply(RPC_FN_GET_GSP_STATIC_INFO, 0, rpc_seq, rsp_slice);
}

const ALLOC_MEM_MAX_PAGES: u64 = 4096;

fn handle_alloc_memory<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    let (
        Some(hc),
        Some(hcls),
        Some(flags),
        Some(pte_adjust),
        Some(length),
        Some(pg_cnt),
        Some(pte_desc_hdr),
    ) = (
        rd_u32(req, 0),
        rd_u32(req, 12),
        rd_u32(req, 16),
        rd_u32(req, 20),
        rd_u64(req, 32),
        rd_u32(req, 40),
        rd_u32(req, 48),
    )
    else {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let Some(host_hc) = remap_guest_non_internal(ops, hc) else {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    // Validate struct pte_desc bitfields (idr:2 == 0, reserved1:14 == 0, length:16 == pg_cnt),
    // NVOS02_FLAGS_PHYSICALITY (bits 5:4: 0=CONTIGUOUS, 1=NONCONTIGUOUS, 2=ALLOW_NONCONTIGUOUS),
    // pteAdjust (< 4 KiB), length (> 0), and total 4 KiB page span.
    let desc_idr = pte_desc_hdr & 0x3u32;
    let desc_rsvd = (pte_desc_hdr >> 2) & 0x3fffu32;
    let desc_len = (pte_desc_hdr >> 16) & 0xffffu32;
    let phys_mode = (flags >> 4) & 0x3u32;
    let Some(total_bytes) = length.checked_add(u64::from(pte_adjust)) else {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let needed_pages = total_bytes.div_ceil(0x1000u64);
    let is_contig = match phys_mode {
        0u32 => pg_cnt == 1u32,
        1u32 => false,
        2u32 => pg_cnt == 1u32 && needed_pages > 1u64,
        _ => {
            ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
    };
    let count_matches = match phys_mode {
        0u32 => pg_cnt == 1u32,
        1u32 => u64::from(pg_cnt) == needed_pages,
        2u32 => pg_cnt == 1u32 || u64::from(pg_cnt) == needed_pages,
        _ => false,
    };
    if desc_idr != 0u32
        || desc_rsvd != 0u32
        || desc_len != pg_cnt
        || pg_cnt == 0u32
        || u64::from(pg_cnt) > ALLOC_MEM_MAX_PAGES
        || pte_adjust >= 0x1000u32
        || length == 0u64
        || needed_pages == 0u64
        || (!(hcls == 0x82 && is_contig) && needed_pages > ALLOC_MEM_MAX_PAGES)
        || !count_matches
        || !validate_alloc_mem_bounds(req.len(), pg_cnt)
        || !copy_slice(tx, req)
    {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let _ = wr_u32(tx_slice, 0, host_hc);

    if is_contig {
        // Contiguous multi-page descriptor: single PFN entry at offset 56 covers `needed_pages`.
        let Some(pfn) = rd_u64(tx_slice, 56) else {
            ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if pfn > (u64::MAX >> 12) {
            ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        let byte_addr = pfn << 12;
        let Some(span_bytes) = needed_pages.checked_mul(0x1000u64) else {
            ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if hcls == 0x82 {
            // NV01_MEMORY_LIST_FBMEM: validate full contiguous span inside VM slice.
            let Some(host_fb) = validate_rpc_fb_buf(cfg.slice, byte_addr, span_bytes, false, &[], 0)
            else {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            if (host_fb & 0xfffu64) != 0u64 {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let _ = wr_u64(tx_slice, 56, host_fb >> 12);
        } else if hcls == 0x81 {
            // NV01_MEMORY_LIST_SYSTEM: pin contiguous span via IOMMU coalescing (with
            // bounce forbidden for ALLOC_MEMORY) so multi-page contiguous sysmem works
            // under virtio-iommu + ARM SMMUv3 / VT-d / AMD-Vi without breaking coherency.
            let hpa0 = if needed_pages > 1u64 {
                let Some(h) = ops.pin_contig_or_dma(byte_addr, span_bytes) else {
                    ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                h
            } else {
                let Some(h) = ops.pin_gpa(byte_addr) else {
                    ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                h
            };
            if (hpa0 & 0xfffu64) != 0u64 {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let _ = wr_u64(tx_slice, 56, hpa0 >> 12);
        } else {
            ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
    } else {
        let mut i: u32 = 0;
        while i < pg_cnt {
            let Some(off) = usize::try_from(i)
                .ok()
                .and_then(|v| v.checked_mul(8))
                .and_then(|v| v.checked_add(56))
            else {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            let Some(pfn) = rd_u64(tx_slice, off) else {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            if pfn > (u64::MAX >> 12) {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let byte_addr = pfn << 12;
            if hcls == 0x82 {
                // NV01_MEMORY_LIST_FBMEM
                let Some(host_fb) =
                    validate_rpc_fb_buf(cfg.slice, byte_addr, 0x1000, false, &[], 0)
                else {
                    ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                if (host_fb & 0xfffu64) != 0u64 {
                    ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                }
                let _ = wr_u64(tx_slice, off, host_fb >> 12);
            } else if hcls == 0x81 {
                // NV01_MEMORY_LIST_SYSTEM
                let Some(hpa) = ops.pin_gpa(byte_addr) else {
                    ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                if (hpa & 0xfffu64) != 0u64 {
                    ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                }
                let _ = wr_u64(tx_slice, off, hpa >> 12);
            } else {
                ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            i = i.saturating_add(1);
        }
    }

    let Some((rpc_res, rsp_len)) = ops.host_raw_rpc(RPC_FN_ALLOC_MEMORY, tx_slice, rsp) else {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let out_len = rsp_len.min(rsp.len());
    if let Some(rsp_slice) = rsp.get_mut(..out_len) {
        if rsp_slice.len() >= 4 {
            let _ = wr_u32(rsp_slice, 0, hc);
        }
        // Restore guest PFN bytes so echoed RPC replies never leak host DMA PFNs.
        if rsp_slice.len() > 56 && req.len() > 56 {
            let pfn_bytes = rsp_slice.len().min(req.len()).saturating_sub(56);
            if let (Some(dst), Some(src)) = (
                rsp_slice.get_mut(56..56usize.saturating_add(pfn_bytes)),
                req.get(56..56usize.saturating_add(pfn_bytes)),
            ) {
                copy_bytes(dst, src);
            }
        }
        ops.post_reply(RPC_FN_ALLOC_MEMORY, rpc_res, rpc_seq, rsp_slice);
    } else {
        ops.post_reply(RPC_FN_ALLOC_MEMORY, NV_ERR_GENERIC, rpc_seq, req);
    }
}

/// Post a consistent local RPC rejection reply copied from the guest `req`,
/// stamping BOTH the outer RPC result AND the inner RM status field
/// (`offset 16` for `GSP_RM_ALLOC`, `offset 12` for `GSP_RM_CONTROL`) so guest
/// drivers never mistake an error reply for `NV_OK` (Astra PR #4 Round-3).
fn post_rpc_reject<O: RpcMedOps>(
    ops: &mut O,
    fn_num: u32,
    status: u32,
    rpc_seq: u32,
    req: &[u8],
    rsp: &mut [u8],
    inner_status_off: usize,
) {
    let rej_len = req.len().min(rsp.len());
    if let (Some(dst), Some(src)) = (rsp.get_mut(..rej_len), req.get(..rej_len)) {
        copy_bytes(dst, src);
        if dst.len() >= inner_status_off.saturating_add(4) {
            let _ = wr_u32(dst, inner_status_off, status);
        }
        ops.post_reply(fn_num, status, rpc_seq, dst);
    } else {
        ops.post_reply(fn_num, status, rpc_seq, req);
    }
}

fn handle_rm_alloc<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    const CHAN_DESC_OFFS: [usize; 6] = [144, 168, 192, 216, 248, 272];

    let (Some(hc), Some(hp), Some(ho), Some(hcls)) = (
        rd_u32(req, 0),
        rd_u32(req, 4),
        rd_u32(req, 8),
        rd_u32(req, 12),
    ) else {
        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if !copy_slice(tx, req) {
        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };

    let Some(kind) = profile_classify_alloc_kind(Some(cfg.profile), hcls) else {
        post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
        return;
    };
    if kind == AllocClassKind::DisplaylessReject {
        if tx_slice.len() >= 20 {
            let _ = wr_u32(tx_slice, 16, NV_ERR_NOT_SUPPORTED);
        }
        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_NOT_SUPPORTED, rpc_seq, tx_slice);
        return;
    }
    if kind == AllocClassKind::DeniedChannel {
        // Explicitly deny unsupported GPFIFO channel classes (e.g. 0xc76f/0xc86f)
        // before any descriptor translation, shadow prep, or firmware submission
        // (Astra PR #4 Round-2 #7).
        post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
        return;
    }

    let mut host_hc = hc;
    let mut saved_dev_share: u32 = 0;
    let mut saved_ret_hc: u32 = 0;
    let mut saved_ev_hc: u32 = 0;
    let mut saved_ev_src: u32 = 0;
    let mut saved_cflags: u32 = 0;
    let mut saved_eng_type: u32 = 0;
    let mut saved_tsg_eng_type: u32 = 0;
    let mut saved_gp_offset: u64 = 0;
    let mut saved_gp_entries: u32 = 0;
    let mut saved_huserd0: u32 = 0;
    let mut saved_userd_off0: u64 = 0;
    let mut patched_cflags = false;
    let mut shadow_hdl: u64 = 0;
    let mut host_inst_dma: u64 = 0;
    let mut saved_descs = [[0u8; 24]; 6];

    if kind == AllocClassKind::Root && tx_slice.len() >= 32 {
        if !ops.alloc_root_has_slot() {
            ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        let is_int = ops.is_internal_handle(hc);
        let Some(mapped_root) = validate_guest_root_alloc_handle(hc, cfg.handle_prefix, is_int)
        else {
            ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if hc != 0 {
            host_hc = mapped_root;
            let _ = wr_u32(tx_slice, 0, host_hc);
            let _ = wr_u32(tx_slice, 4, host_hc);
            let _ = wr_u32(tx_slice, 8, host_hc);
            if tx_slice.len() >= 36 {
                let _ = wr_u32(tx_slice, 32, host_hc);
            }
        }
    } else {
        let (Some(rhc), Some(rhp)) = (
            remap_guest_non_internal(ops, hc),
            remap_guest_non_internal(ops, hp),
        ) else {
            ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        host_hc = rhc;
        let _ = wr_u32(tx_slice, 0, rhc);
        let _ = wr_u32(tx_slice, 4, rhp);

        // Enforce default-deny shadowed-channel parent-child policy BEFORE any
        // class dispatch, descriptor translation, or shadow preparation so
        // Device / ReturnClient / Channel / Tsg / EngineGr / Other children
        // under a shadowed channel parent can NEVER bypass the guard or reach
        // firmware (Astra PR #4 Round-2 #7).
        if ops.is_shadowed_chan(hc, hp)
            && !profile_shadow_chan_child_allowed(Some(cfg.profile), hcls)
        {
            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
            return;
        }

        match kind {
            AllocClassKind::Device if tx_slice.len() >= 40 => {
                saved_dev_share = rd_u32(tx_slice, 36).unwrap_or(0);
                if saved_dev_share != 0 {
                    let Some(rh) = ops.remap_handle_in(saved_dev_share) else {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    };
                    if rh == 0 {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    }
                    let _ = wr_u32(tx_slice, 36, rh);
                }
            }
            AllocClassKind::ReturnClient if tx_slice.len() >= 36 => {
                saved_ret_hc = rd_u32(tx_slice, 32).unwrap_or(0);
                if saved_ret_hc != 0 {
                    let Some(rh) = ops.remap_handle_in(saved_ret_hc) else {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    };
                    if rh == 0 {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    }
                    let _ = wr_u32(tx_slice, 32, rh);
                }
            }
            AllocClassKind::Event if tx_slice.len() >= 40 => {
                saved_ev_hc = rd_u32(tx_slice, 32).unwrap_or(0);
                saved_ev_src = rd_u32(tx_slice, 36).unwrap_or(0);
                if saved_ev_hc != 0 {
                    let Some(rh) = ops.remap_handle_in(saved_ev_hc) else {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    };
                    if rh == 0 {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    }
                    let _ = wr_u32(tx_slice, 32, rh);
                }
                if saved_ev_src != 0 {
                    let Some(rh) = ops.remap_handle_in(saved_ev_src) else {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    };
                    if rh == 0 {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    }
                    let _ = wr_u32(tx_slice, 36, rh);
                }
            }
            AllocClassKind::Tsg => {
                if !ops.alloc_tsg_has_slot() {
                    post_rpc_reject(
                        ops,
                        RPC_FN_GSP_RM_ALLOC,
                        NV_ERR_GENERIC,
                        rpc_seq,
                        req,
                        rsp,
                        16,
                    );
                    return;
                }
                if tx_slice.len() >= 32 + 16 {
                    // NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.engineType is at offset +12.
                    saved_tsg_eng_type = rd_u32(tx_slice, 32 + 12).unwrap_or(0);
                }
            }
            AllocClassKind::Channel => {
                if tx_slice.len() < 32 + 296 || !ops.alloc_chan_has_slot() {
                    ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                }
                saved_gp_offset = rd_u64(tx_slice, 32 + 8).unwrap_or(0);
                saved_gp_entries = rd_u32(tx_slice, 32 + 16).unwrap_or(0);
                saved_cflags = rd_u32(tx_slice, 32 + 20).unwrap_or(0);
                saved_huserd0 = rd_u32(tx_slice, 32 + 32).unwrap_or(0);
                saved_userd_off0 = rd_u64(tx_slice, 32 + 64).unwrap_or(0);
                saved_eng_type = rd_u32(tx_slice, 32 + 128).unwrap_or(0);

                // Snapshot all 6 guest descriptors before any host translation/substitution.
                let mut k = 0usize;
                while k < 6 {
                    let Some(&rel) = CHAN_DESC_OFFS.get(k) else {
                        break;
                    };
                    let off = 32usize.saturating_add(rel);
                    let Some(dp) = tx_slice.get(off..off.saturating_add(24)) else {
                        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    };
                    if let Some(save) = saved_descs.get_mut(k) {
                        copy_bytes(save, dp);
                    }
                    k = k.saturating_add(1);
                }

                let Some((remapped_cflags, _)) = remap_chan_upg(saved_cflags, cfg.vm_id) else {
                    ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };

                let effective_eng_type = if saved_eng_type != 0 {
                    saved_eng_type
                } else {
                    ops.lookup_tsg_eng_type(hc, hp)
                };
                if saved_eng_type == 0 {
                    saved_eng_type = effective_eng_type;
                }
                let wants_phys_ce = profile_chan_requests_phys_ce(
                    Some(cfg.profile),
                    saved_cflags,
                    effective_eng_type,
                );
                let mut prep = ChanShadowPrep::default();
                if wants_phys_ce {
                    let g_inst_base = saved_descs
                        .first()
                        .and_then(|d| rd_u64(d, 0))
                        .unwrap_or(0);
                    let g_inst_is_sys =
                        saved_descs.first().and_then(|d| rd_u32(d, 16)) == Some(1);
                    let g_mthd_sz = saved_descs
                        .get(3)
                        .and_then(|d| rd_u64(d, 8))
                        .unwrap_or(0);
                    if let Some(p) = ops.alloc_chan_prep_shadow(
                        saved_gp_entries,
                        g_inst_base,
                        g_inst_is_sys,
                        g_mthd_sz,
                    ) {
                        let gp_need_bytes = u64::from(p.gp_entries).saturating_mul(8u64);
                        if p.shadow_hdl != 0
                            && p.gp_offset != 0
                            && p.gp_entries != 0
                            && p.gpfifo_bytes >= gp_need_bytes
                            && p.userd_dma != 0
                            && p.userd_size >= 0x200u64
                            && p.inst_dma != 0
                            && p.inst_size >= 0x1000u64
                        {
                            prep = p;
                            shadow_hdl = p.shadow_hdl;
                        } else if p.shadow_hdl != 0 {
                            ops.alloc_chan_abort_shadow(p.shadow_hdl, true);
                        }
                    }
                    if shadow_hdl == 0 {
                        // Fail-closed: never allow an unshadowed physical-CE channel.
                        post_rpc_reject(
                            ops,
                            RPC_FN_GSP_RM_ALLOC,
                            NV_ERR_GENERIC,
                            rpc_seq,
                            req,
                            rsp,
                            16,
                        );
                        return;
                    }
                    let priv_dec = enforce_chan_alloc_flags(remapped_cflags, true);
                    let _ = wr_u64(tx_slice, 32 + 8, prep.gp_offset);
                    let _ = wr_u32(tx_slice, 32 + 16, prep.gp_entries);
                    let _ = wr_u32(tx_slice, 32 + 20, priv_dec.host_flags);
                    let _ = wr_u32(tx_slice, 32 + 32, 0);
                    let _ = wr_u64(tx_slice, 32 + 64, 0);
                    patched_cflags = true;
                } else {
                    let priv_dec = enforce_chan_alloc_flags(remapped_cflags, false);
                    if priv_dec.host_flags != saved_cflags {
                        let _ = wr_u32(tx_slice, 32 + 20, priv_dec.host_flags);
                        patched_cflags = true;
                    }
                }

                let saved_inst_base = saved_descs
                    .first()
                    .and_then(|d| rd_u64(d, 0))
                    .unwrap_or(0);
                let saved_inst_sz = saved_descs
                    .first()
                    .and_then(|d| rd_u64(d, 8))
                    .unwrap_or(0);
                let is_zero_fb = cfg.profile == SupportedProfile::Gb10DgxSpark;

                k = 0;
                while k < 6 {
                    let Some(&rel) = CHAN_DESC_OFFS.get(k) else {
                        break;
                    };
                    let off = 32usize.saturating_add(rel);
                    let Some(dp) = tx_slice.get_mut(off..off.saturating_add(24)) else {
                        if shadow_hdl != 0 {
                            ops.alloc_chan_abort_shadow(shadow_hdl, true);
                        }
                        post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
                        return;
                    };
                    if shadow_hdl != 0 && k < 4 {
                        // On shadowed channels, EVERY fetch/control descriptor (instanceMem=0,
                        // userdMem=1, ramfcMem=2, methodBuf=3) MUST be strictly bounded by its
                        // host-owned allocation capacity and NEVER fall back to guest translation!
                        let orig_base = rd_u64(dp, 0).unwrap_or(0);
                        let orig_sz = rd_u64(dp, 8).unwrap_or(0);
                        let ok_desc = match k {
                            0 | 2 => {
                                if orig_sz == 0 && orig_base == 0 {
                                    true
                                } else if orig_sz > 0 && orig_sz <= prep.inst_size && prep.inst_dma != 0 {
                                    let _ = wr_u64(dp, 0, prep.inst_dma);
                                    let _ = wr_u64(dp, 8, orig_sz);
                                    let _ = wr_u32(dp, 16, 1); // ADDR_SYSMEM
                                    let _ = wr_u32(dp, 20, 0); // NV_MEMORY_CACHED
                                    true
                                } else {
                                    false
                                }
                            }
                            1 => {
                                let eff_sz = if orig_sz != 0 { orig_sz } else { 0x200u64 };
                                if eff_sz <= prep.userd_size && prep.userd_dma != 0 {
                                    let _ = wr_u64(dp, 0, prep.userd_dma);
                                    let _ = wr_u64(dp, 8, eff_sz);
                                    let _ = wr_u32(dp, 16, 1); // ADDR_SYSMEM
                                    let _ = wr_u32(dp, 20, 0); // NV_MEMORY_CACHED
                                    true
                                } else {
                                    false
                                }
                            }
                            3 => {
                                if orig_sz == 0 && orig_base == 0 {
                                    true
                                } else if orig_sz > 0
                                    && orig_sz <= prep.mthdbuf_size
                                    && prep.mthdbuf_dma != 0
                                {
                                    let _ = wr_u64(dp, 0, prep.mthdbuf_dma);
                                    let _ = wr_u64(dp, 8, orig_sz);
                                    let _ = wr_u32(dp, 16, 1); // ADDR_SYSMEM
                                    let _ = wr_u32(dp, 20, 0); // NV_MEMORY_CACHED
                                    true
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !ok_desc {
                            ops.alloc_chan_abort_shadow(shadow_hdl, true);
                            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
                            return;
                        }
                    } else if is_zero_fb && shadow_hdl == 0 && (k == 0 || k == 2) {
                        // On 0FB unified-sysmem GPUs, channel instanceMem/ramfcMem live in guest
                        // RAM; always back them with a host-owned coherent DMA copy so the guest
                        // can NEVER tamper with inst+0x200 (hardware PDB) after mirroring!
                        let orig_base = rd_u64(dp, 0).unwrap_or(0);
                        let orig_sz = rd_u64(dp, 8).unwrap_or(0);
                        let orig_ap = rd_u32(dp, 16).unwrap_or(0);
                        if orig_base == 0 && orig_sz == 0 {
                            // Empty descriptor allowed (e.g. optional ramfcMem).
                        } else if orig_ap != 1 || orig_base == 0 || orig_sz == 0 || orig_sz > 0x10_0000 {
                            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
                            return;
                        } else if k == 2
                            && host_inst_dma != 0
                            && orig_base == saved_inst_base
                            && orig_sz <= saved_inst_sz
                        {
                            let _ = wr_u64(dp, 0, host_inst_dma);
                            let _ = wr_u32(dp, 16, 1);
                            let _ = wr_u32(dp, 20, 0);
                        } else {
                            let Some(hdma) = ops.alloc_host_inst(orig_base, orig_sz) else {
                                post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
                                return;
                            };
                            if k == 0 {
                                host_inst_dma = hdma;
                            }
                            let _ = wr_u64(dp, 0, hdma);
                            let _ = wr_u32(dp, 16, 1);
                            let _ = wr_u32(dp, 20, 0);
                        }
                    } else if !translate_mem_desc(cfg, ops, dp) {
                        if shadow_hdl != 0 {
                            ops.alloc_chan_abort_shadow(shadow_hdl, true);
                        }
                        post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
                        return;
                    }
                    k = k.saturating_add(1);
                }
            }
            AllocClassKind::EngineGr
            | AllocClassKind::EngineCe
            | AllocClassKind::EngineNvdec
            | AllocClassKind::EngineNvenc
                if ops.alloc_engine_pre(hc, hp, ho, hcls) == EnginePreAction::EmulatedGoldenOk =>
            {
                let mut emul_len = req.len();
                if emul_len > rsp.len() {
                    emul_len = rsp.len();
                }
                if let (Some(src), Some(dst)) = (req.get(..emul_len), rsp.get_mut(..emul_len)) {
                    copy_bytes(dst, src);
                    if dst.len() >= 20 {
                        let _ = wr_u32(dst, 16, 0);
                    }
                    ops.post_reply(RPC_FN_GSP_RM_ALLOC, 0, rpc_seq, dst);
                }
                return;
            }
            _ => {}
        }
    }

    let (rpc_res, rsp_len_raw) = match ops.host_raw_rpc_ex(RPC_FN_GSP_RM_ALLOC, tx_slice, rsp) {
        RpcRawResult::Replied(res, len) => (res, len),
        RpcRawResult::NeverSubmitted => {
            if shadow_hdl != 0 {
                // Canceled strictly before firmware ever saw the descriptors:
                // free shadow storage cleanly with ZERO ambiguity/PF escalation.
                ops.alloc_chan_abort_shadow(shadow_hdl, true);
            }
            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
            return;
        }
        RpcRawResult::SubmittedUnknown => {
            if shadow_hdl != 0 {
                ops.alloc_chan_abort_shadow(shadow_hdl, false);
            }
            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
            return;
        }
    };
    let rsp_len = rsp_len_raw.min(rsp.len());
    let Some(rsp_slice) = rsp.get_mut(..rsp_len) else {
        if shadow_hdl != 0 {
            ops.alloc_chan_abort_shadow(shadow_hdl, false);
        }
        ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let alloc_ok = rpc_confirmed_ok(rpc_res, rsp_slice, 16);

    /* Validate channel ALLOC reply envelope BEFORE the generic `len >= 20` branch so
     * 0..19-byte outer-success replies (missing inner status) and 20..327-byte success
     * replies NEVER forward outer status 0 without committing channel ownership
     * (Astra R9 #10). On explicit firmware rejections (rpc_res != 0 or inner != 0),
     * build the reply from the saved guest `req` (never echoing host-translated handles
     * or descriptor addresses back to the guest, Astra R10). */
    if kind == AllocClassKind::Channel {
        if rpc_res != 0 {
            if shadow_hdl != 0 {
                ops.alloc_chan_abort_shadow(shadow_hdl, true);
            }
            let inner = rd_u32(rsp_slice, 16).unwrap_or(rpc_res);
            let rej_len = req.len().min(rsp.len());
            if let (Some(dst), Some(src)) = (rsp.get_mut(..rej_len), req.get(..rej_len)) {
                copy_bytes(dst, src);
                if dst.len() >= 20 {
                    let _ = wr_u32(dst, 16, inner);
                }
                ops.post_reply(RPC_FN_GSP_RM_ALLOC, rpc_res, rpc_seq, dst);
            } else {
                ops.post_reply(RPC_FN_GSP_RM_ALLOC, rpc_res, rpc_seq, req);
            }
            return;
        }
        let Some(inner_status) = rd_u32(rsp_slice, 16) else {
            if shadow_hdl != 0 {
                ops.alloc_chan_abort_shadow(shadow_hdl, false);
            }
            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
            return;
        };
        if inner_status != 0 {
            if shadow_hdl != 0 {
                ops.alloc_chan_abort_shadow(shadow_hdl, true);
            }
            let rej_len = req.len().min(rsp.len());
            if let (Some(dst), Some(src)) = (rsp.get_mut(..rej_len), req.get(..rej_len)) {
                copy_bytes(dst, src);
                if dst.len() >= 20 {
                    let _ = wr_u32(dst, 16, inner_status);
                }
                ops.post_reply(RPC_FN_GSP_RM_ALLOC, rpc_res, rpc_seq, dst);
            } else {
                ops.post_reply(RPC_FN_GSP_RM_ALLOC, rpc_res, rpc_seq, req);
            }
            return;
        }
        if rsp_slice.len() < 32 + 296 {
            if shadow_hdl != 0 {
                ops.alloc_chan_abort_shadow(shadow_hdl, false);
            }
            post_rpc_reject(ops, RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req, rsp, 16);
            return;
        }
    }

    if kind == AllocClassKind::Root && alloc_ok {
        let mut chosen = rd_u32(rsp_slice, 32).unwrap_or(host_hc);
        if chosen == 0 {
            chosen = host_hc;
        }
        if !ops.alloc_root_commit(hc, chosen, hcls) {
            ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        let _ = wr_u32(rsp_slice, 0, hc);
        let _ = wr_u32(rsp_slice, 4, hc);
        let _ = wr_u32(rsp_slice, 8, hc);
        if rsp_slice.len() >= 36 {
            let _ = wr_u32(rsp_slice, 32, hc);
        }
    } else if rsp_slice.len() >= 20 {
        let _ = wr_u32(rsp_slice, 0, hc);
        let _ = wr_u32(rsp_slice, 4, hp);
        if kind == AllocClassKind::Device && saved_dev_share != 0 && rsp_slice.len() >= 40 {
            let _ = wr_u32(rsp_slice, 36, saved_dev_share);
        }
        if kind == AllocClassKind::ReturnClient && saved_ret_hc != 0 && rsp_slice.len() >= 36 {
            let _ = wr_u32(rsp_slice, 32, saved_ret_hc);
        }
        if kind == AllocClassKind::Event && rsp_slice.len() >= 40 {
            if saved_ev_hc != 0 {
                let _ = wr_u32(rsp_slice, 32, saved_ev_hc);
            }
            if saved_ev_src != 0 {
                let _ = wr_u32(rsp_slice, 36, saved_ev_src);
            }
        }
        if kind == AllocClassKind::Tsg && alloc_ok {
            let rsp_tsg_eng = if rsp_slice.len() >= 32 + 16 {
                rd_u32(rsp_slice, 32 + 12).unwrap_or(0)
            } else {
                0
            };
            ops.alloc_tsg_commit(
                hc,
                hp,
                ho,
                if rsp_tsg_eng != 0 {
                    rsp_tsg_eng
                } else {
                    saved_tsg_eng_type
                },
            );
        }
        if kind == AllocClassKind::Channel {
            if alloc_ok && rsp_slice.len() < 32 + 296 {
                // Reject malformed short success reply rather than forwarding success
                // without committing channel ownership (Astra R8 #10).
                ops.post_reply(RPC_FN_GSP_RM_ALLOC, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            if rsp_slice.len() >= 32 + 296 {
                if patched_cflags {
                    let _ = wr_u32(rsp_slice, 32 + 20, saved_cflags);
                }
                if shadow_hdl != 0 {
                    let _ = wr_u64(rsp_slice, 32 + 8, saved_gp_offset);
                    let _ = wr_u32(rsp_slice, 32 + 16, saved_gp_entries);
                    let _ = wr_u32(rsp_slice, 32 + 32, saved_huserd0);
                    let _ = wr_u64(rsp_slice, 32 + 64, saved_userd_off0);
                }
                let mut k = 0usize;
                while k < 6 {
                    if let (Some(&rel), Some(save)) = (CHAN_DESC_OFFS.get(k), saved_descs.get(k)) {
                        let off = 32usize.saturating_add(rel);
                        if let Some(dp) = rsp_slice.get_mut(off..off.saturating_add(24)) {
                            copy_bytes(dp, save);
                        }
                    }
                    k = k.saturating_add(1);
                }
                if alloc_ok {
                    let rsp_eng = rd_u32(rsp_slice, 32 + 128).unwrap_or(0);
                    let info = ChanAllocCommit {
                        hc,
                        hp,
                        ho,
                        host_hc,
                        flags: rd_u32(rsp_slice, 32 + 20).unwrap_or(0),
                        h_vaspace: rd_u32(rsp_slice, 32 + 28).unwrap_or(0),
                        cid: rd_u32(rsp_slice, 32 + 132).unwrap_or(0),
                        gp_offset: if shadow_hdl != 0 {
                            saved_gp_offset
                        } else {
                            rd_u64(rsp_slice, 32 + 8).unwrap_or(0)
                        },
                        gp_entries: if shadow_hdl != 0 {
                            saved_gp_entries
                        } else {
                            rd_u32(rsp_slice, 32 + 16).unwrap_or(0)
                        },
                        eng_type: if rsp_eng != 0 { rsp_eng } else { saved_eng_type },
                        inst_base: saved_descs.first().and_then(|d| rd_u64(d, 0)).unwrap_or(0),
                        inst_is_sys: saved_descs.first().and_then(|d| rd_u32(d, 16)) == Some(1),
                        errn_base: saved_descs.get(4).and_then(|d| rd_u64(d, 0)).unwrap_or(0),
                        errn_is_sys: saved_descs.get(4).and_then(|d| rd_u32(d, 16)) == Some(1),
                        userd_base: saved_descs.get(1).and_then(|d| rd_u64(d, 0)).unwrap_or(0),
                        userd_is_sys: saved_descs.get(1).and_then(|d| rd_u32(d, 16)) == Some(1),
                        is_shadowed: shadow_hdl != 0,
                        shadow_hdl,
                        host_inst_dma,
                    };
                    ops.alloc_chan_commit(&info);
                }
            }
        }
    }

    if alloc_ok
        && matches!(
            kind,
            AllocClassKind::EngineGr
                | AllocClassKind::EngineCe
                | AllocClassKind::EngineNvdec
                | AllocClassKind::EngineNvenc
        )
    {
        ops.alloc_engine_post(hc, hp, host_hc, hcls);
    }

    ops.post_reply(RPC_FN_GSP_RM_ALLOC, rpc_res, rpc_seq, rsp_slice);
}

fn handle_rm_control<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    inst_snap: &mut [u64],
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    let (Some(hc), Some(ho), Some(cmd)) = (rd_u32(req, 0), rd_u32(req, 4), rd_u32(req, 8)) else {
        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if !copy_slice(tx, req) {
        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };

    // Local displayless / UVM global buffer / NVLink short-circuits.
    match classify_ctrl_local(cmd) {
        CtrlLocalAction::DisplaylessNotSupported | CtrlLocalAction::EmulateNvlinkNotSupported => {
            if tx_slice.len() >= 16 {
                let _ = wr_u32(tx_slice, 12, NV_ERR_NOT_SUPPORTED);
            }
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, 0, rpc_seq, tx_slice);
            return;
        }
        CtrlLocalAction::EmulateUvmOk => {
            if tx_slice.len() >= 16 {
                let _ = wr_u32(tx_slice, 12, 0);
            }
            // NV2080_CTRL_CMD_FB_GET_CARVEOUT_REGION_INFO (0x20801360): report 0 host
            // scanout carveout regions so guest drivers allocate surfaces in guest sysmem
            // and never learn host physical carveout addresses.
            if cmd == 0x2080_1360 {
                let hdr = if cfg.profile == SupportedProfile::Gb10DgxSpark {
                    40usize
                } else {
                    24usize
                };
                if let Some(body) = tx_slice.get_mut(hdr..) {
                    body.fill(0);
                }
            }
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, 0, rpc_seq, tx_slice);
            return;
        }
        CtrlLocalAction::Forward => {}
    }

    if ops.is_internal_handle(hc) && classify_internal_ctrl(cmd) != Action::Forward {
        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_NOT_SUPPORTED, rpc_seq, req);
        return;
    }
    let host_hc = if hc == 0 {
        0
    } else {
        match ops.remap_handle_in(hc) {
            Some(v) if v != 0 => v,
            _ => {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
        }
    };
    let host_ho = if ho == 0 {
        0
    } else {
        match ops.remap_handle_in(ho) {
            Some(v) if v != 0 => v,
            _ => {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
        }
    };

    // Transactional global singletons (0x20800afe / 0x20800a9f).
    let mut sgl_claimed = false;
    if cmd == 0x2080_0afe || cmd == 0x2080_0a9f {
        match ops.ctrl_singleton_acquire(cmd) {
            SingletonClaim::EmulateOk => {
                if tx_slice.len() >= 16 {
                    let _ = wr_u32(tx_slice, 12, 0);
                }
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, 0, rpc_seq, tx_slice);
                return;
            }
            SingletonClaim::Claimed => sgl_claimed = true,
            SingletonClaim::FailBusy => {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
        }
    }

    let _ = wr_u32(tx_slice, 0, host_hc);
    let _ = wr_u32(tx_slice, 4, host_ho);

    // R570 rpc_gsp_rm_control_v03_00 has a 24-byte header; R580 (580.178.04 on GB10)
    // adds rmctrlFlags(4) + rmctrlAccessRight(4) + reserved0(8) -> 40-byte header.
    let ctrl_hdr: usize = if cfg.profile == SupportedProfile::Gb10DgxSpark {
        40
    } else {
        24
    };
    let def_body: usize = ctrl_hdr.saturating_add(24);

    let mut saved_vas = [VasReserveLevel::default(); 6];
    let mut saved_vas_sz = [0u64; 6];
    let mut saved_vas_cnt: usize = 0;

    let mut saved_p_hc: u32 = 0;
    let mut saved_p_chc: u32 = 0;
    let mut saved_p_chid: u32 = 0;
    let mut saved_p_chid_off = false;
    let mut saved_promote_pa = [0u64; 16];
    let mut saved_promote_cnt: usize = 0;
    let mut saved_init_pa: u64 = 0;
    let mut saved_gr_hc: u32 = 0;
    let mut saved_gr_hc_off: usize = 0;
    let mut saved_rusd_pa: u64 = 0;
    let mut saved_fault_pa = [0u64; 2];
    let mut saved_fault_set = false;
    let mut saved_def_icmd: u32 = 0;
    let mut saved_def_hc_va: u32 = 0;
    let mut saved_def_hd_va: u32 = 0;
    let mut saved_def_bhc: u32 = 0;
    let mut saved_def_bchc: u32 = 0;
    let mut saved_def_chid: u32 = 0;
    let mut saved_def_chid_off = false;
    let mut saved_spd_slot: i32 = -1;
    let mut saved_spd_hvas: u32 = 0;
    let mut saved_spd_gpa: u64 = 0;
    let mut saved_spd_flags: u32 = 0;
    let mut saved_spd_pasid: u32 = 0;
    let mut saved_spd_sys = false;
    let mut saved_spd_mirror: u64 = 0;
    let mut saved_unset_hvas: u32 = 0;

    // 0. NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY (0x00801813) / UNSET_PAGE_DIRECTORY (0x00801814):
    //    R580 guests can issue SET/UNSET_PAGE_DIRECTORY via GSP_RM_CONTROL (fn=76) as well
    //    as standalone RPC fn=54/79. Always mirror & translate physAddress and strip PASID/ATS!
    if cmd == 0x0080_1813 {
        if tx_slice.len() < ctrl_hdr.saturating_add(32) {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        }
        let (Some(gpa), Some(pflags), Some(hvas), Some(pasid)) = (
            rd_u64(tx_slice, ctrl_hdr),
            rd_u32(tx_slice, ctrl_hdr.saturating_add(12)),
            rd_u32(tx_slice, ctrl_hdr.saturating_add(16)),
            rd_u32(tx_slice, ctrl_hdr.saturating_add(28)),
        ) else {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        };
        let ap = pflags & 3u32;
        let pdb_sys = ap == 1 || ap == 2;
        // Require NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS_TRUE (bit 3 = 0x08)
        // so GSP-RM scopes updates strictly to caller's hVASpace and ignores raw chId.
        if gpa == 0 || (pflags & 0x08u32) == 0u32 {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        }
        let Some((slot_idx, mirror_dma)) = ops.set_pd_prepare_and_mirror(hc, hvas, gpa, pdb_sys)
        else {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        };
        saved_spd_slot = slot_idx;
        saved_spd_hvas = hvas;
        saved_spd_gpa = gpa;
        saved_spd_flags = pflags;
        saved_spd_pasid = pasid;
        saved_spd_sys = pdb_sys;
        saved_spd_mirror = mirror_dma;
        let _ = wr_u64(tx_slice, ctrl_hdr, mirror_dma);
        // Force SYS_COH aperture (1), preserve ALL_CHANNELS, strip EXTEND_VASPACE/ATS (bit 5) + chId + PASID.
        let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(12), (pflags & !0x23u32) | 0x09u32);
        let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(20), 0);
        let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(28), 0);
    } else if cmd == 0x0080_1814 {
        if tx_slice.len() < ctrl_hdr.saturating_add(8) {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        }
        saved_unset_hvas = rd_u32(tx_slice, ctrl_hdr).unwrap_or(0);
    }

    // 1. COPY_SERVER_RESERVED_PDES (0x90f10106)
    if cmd == 0x90f1_0106 {
        const HOST_PT_ALLOC_BYTES: u64 = 4096u64;
        let is_v3 = matches!(
            cfg.profile,
            SupportedProfile::Gb202Rtx5090 | SupportedProfile::Gb10DgxSpark
        );
        let max_lvls: usize = if is_v3 { 5 } else { 4 };
        let (Some(page_size), Some(va_lo), Some(va_hi), Some(num)) = (
            rd_u64(tx_slice, ctrl_hdr.saturating_add(8)),
            rd_u64(tx_slice, ctrl_hdr.saturating_add(16)),
            rd_u64(tx_slice, ctrl_hdr.saturating_add(24)),
            rd_u32(tx_slice, ctrl_hdr.saturating_add(32)),
        ) else {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        };
        let empty_range_update = va_lo == 1u64 && va_hi == 0u64;
        let va_range_ok = if empty_range_update {
            page_size >= 4096u64 && page_size.is_power_of_two()
        } else if profile_va_range_in_domain(Some(cfg.profile), va_lo, va_hi) {
            let va_span = va_hi.saturating_sub(va_lo).saturating_add(1u64);
            let page_mask = page_size.saturating_sub(1u64);
            page_size >= 4096u64
                && page_size.is_power_of_two()
                && (va_lo & page_mask) == 0u64
                && (va_span & page_mask) == 0u64
                && !va_overlaps_shadow_hole(va_lo, va_span)
        } else {
            false
        };
        if !va_range_ok {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        }
        let cb_va_lo = if empty_range_update { 0u64 } else { va_lo };
        let num_u = usize::try_from(num).unwrap_or(usize::MAX);
        let vas_base = ctrl_hdr.saturating_add(40);
        let need = num_u.saturating_mul(24).saturating_add(vas_base);
        if num_u == 0 || num_u > max_lvls || need > tx_slice.len() {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        }
        let mut lvls = [VasReserveLevel::default(); 5];
        let mut prev_ps: u8 = 0;
        let mut k = 0usize;
        while k < num_u {
            let off = vas_base.saturating_add(k.saturating_mul(24));
            let (Some(gpa), Some(sz), Some(ap), Some(&ps)) = (
                rd_u64(tx_slice, off),
                rd_u64(tx_slice, off.saturating_add(8)),
                rd_u32(tx_slice, off.saturating_add(16)),
                tx_slice.get(off.saturating_add(20)),
            ) else {
                post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
                return;
            };
            let ps_ok = if is_v3 {
                matches!(ps, 56u8 | 47u8 | 38u8 | 29u8 | 21u8)
            } else {
                matches!(ps, 47u8 | 38u8 | 29u8 | 21u8)
            };
            let adj_ok = if k == 0 {
                true
            } else if is_v3 {
                matches!(
                    (prev_ps, ps),
                    (56u8, 47u8) | (47u8, 38u8) | (38u8, 29u8) | (29u8, 21u8)
                )
            } else {
                matches!((prev_ps, ps), (47u8, 38u8) | (38u8, 29u8) | (29u8, 21u8))
            };
            let ap_ok = matches!(ap, 1u32 | 4u32 | 5u32);
            let align_mask = if is_v3 {
                if ps == 56u8 { 0xfu64 } else { 0xfffu64 }
            } else if ps == 47u8 {
                0x1fu64
            } else {
                0xfffu64
            };
            let sz_ok = if is_v3 && ps == 56u8 {
                (16u64..=HOST_PT_ALLOC_BYTES).contains(&sz) && (sz & 0xfu64) == 0u64
            } else {
                (32u64..=HOST_PT_ALLOC_BYTES).contains(&sz) && (sz & 0x1fu64) == 0u64
            };
            // In guest VRAM (`ap == 1`), offset 0 is a valid guest VRAM page (`slice.base + 0`)
            // and must lie strictly inside `[0 .. cfg.slice.size)`. In SYSMEM (`ap == 4 | 5`),
            // reject null GPA 0.
            let pa_ok = if ap == 1u32 {
                (gpa & align_mask) == 0u64
                    && gpa
                        .checked_add(sz)
                        .is_some_and(|end| end <= cfg.slice.size)
            } else {
                gpa != 0u64 && (gpa & align_mask) == 0u64
            };
            if !ps_ok || !adj_ok || !ap_ok || !pa_ok || !sz_ok {
                post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
                return;
            }
            prev_ps = ps;
            if let Some(s) = saved_vas.get_mut(k) {
                *s = VasReserveLevel {
                    pa: gpa,
                    ap,
                    page_shift: ps,
                };
            }
            if let Some(ss) = saved_vas_sz.get_mut(k) {
                *ss = sz;
            }
            if let Some(l) = lvls.get_mut(k) {
                *l = VasReserveLevel {
                    pa: gpa,
                    ap,
                    page_shift: ps,
                };
            }
            k = k.saturating_add(1);
        }
        saved_vas_cnt = num_u;
        let Some(lvl_slice) = lvls.get_mut(..num_u) else {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        };
        if !ops.ctrl_vas_copy_reserved_pdes(cb_va_lo, lvl_slice) {
            post_rpc_reject(ops, RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req, rsp, 12);
            return;
        }
        k = 0;
        while k < num_u {
            let off = vas_base.saturating_add(k.saturating_mul(24));
            if let Some(l) = lvl_slice.get(k) {
                let host_sz = saved_vas_sz
                    .get(k)
                    .copied()
                    .unwrap_or(HOST_PT_ALLOC_BYTES)
                    .min(HOST_PT_ALLOC_BYTES);
                let _ = wr_u64(tx_slice, off, l.pa);
                let _ = wr_u64(tx_slice, off.saturating_add(8), host_sz);
                let _ = wr_u32(tx_slice, off.saturating_add(16), l.ap);
            }
            k = k.saturating_add(1);
        }
    }

    // 2. Direct PROMOTE_CTX (0x2080012b) / EVICT_CTX (0x2080012c) / INITIALIZE_CTX (0x2080012d)
    if cmd == 0x2080_012b || cmd == 0x2080_012c || cmd == 0x2080_012d {
        let min_len = if cmd == 0x2080_012b {
            ctrl_hdr.saturating_add(48)
        } else if cmd == 0x2080_012d {
            ctrl_hdr.saturating_add(56)
        } else {
            ctrl_hdr.saturating_add(16)
        };
        if tx_slice.len() < min_len {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        saved_p_hc = rd_u32(tx_slice, ctrl_hdr.saturating_add(4)).unwrap_or(0);
        saved_p_chid = rd_u32(tx_slice, ctrl_hdr.saturating_add(8)).unwrap_or(0);
        saved_p_chc = rd_u32(tx_slice, ctrl_hdr.saturating_add(12)).unwrap_or(0);
        let (Some(rh1), Some(rh2)) = (
            remap_guest_non_internal(ops, saved_p_hc),
            remap_guest_non_internal(ops, saved_p_chc),
        ) else {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if saved_p_hc != 0 {
            let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(4), rh1);
        }
        if saved_p_chc != 0 {
            let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(12), rh2);
        }
        let Some((host_chid, chid_patched)) = remap_chan_chid(saved_p_chid, cfg.vm_id) else {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if chid_patched {
            let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(8), host_chid);
            saved_p_chid_off = true;
        }

        if cmd == 0x2080_012b {
            let cnt = rd_u32(tx_slice, ctrl_hdr.saturating_add(40)).unwrap_or(u32::MAX);
            let ch_ho = rd_u32(tx_slice, ctrl_hdr.saturating_add(16)).unwrap_or(0);
            let promote_base = ctrl_hdr.saturating_add(48);
            if !validate_promote_bounds(tx_slice.len(), promote_base, cnt) {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let cnt_u = usize::try_from(cnt).unwrap_or(0);
            saved_promote_cnt = cnt_u;

            let mut metas = [PromoteEntryMeta::default(); 16];
            let mut is_golden = false;
            let mut k = 0usize;
            while k < cnt_u {
                let off = promote_base.saturating_add(k.saturating_mul(32));
                let meta = PromoteEntryMeta {
                    gpa: rd_u64(tx_slice, off).unwrap_or(0),
                    esz: rd_u64(tx_slice, off.saturating_add(16)).unwrap_or(0),
                    pattr: rd_u32(tx_slice, off.saturating_add(24)).unwrap_or(0),
                    bid: rd_u16(tx_slice, off.saturating_add(28)).unwrap_or(0),
                };
                if meta.bid == 10 || meta.bid == 11 {
                    is_golden = true;
                }
                if let Some(m) = metas.get_mut(k) {
                    *m = meta;
                }
                if let Some(s) = saved_promote_pa.get_mut(k) {
                    *s = meta.gpa;
                }
                k = k.saturating_add(1);
            }
            // Validate ALL PROMOTE_CTX destinations (slice bounds + inst_base exclusion
            // + non-overflow + distinct golden bid 10/11 IDs) BEFORE golden replay or
            // first-capture allocation (Astra Round-2 #11 & Round-3 #11).
            let inst_cnt = ops.snapshot_insts(inst_snap);
            let mut seen_b10 = false;
            let mut seen_b11 = false;
            k = 0;
            while k < cnt_u {
                if let Some(meta) = metas.get(k) {
                    if ch_ho == 0xbaba_0045 {
                        if meta.bid == 10 {
                            if seen_b10 {
                                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                                return;
                            }
                            seen_b10 = true;
                        } else if meta.bid == 11 {
                            if seen_b11 {
                                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                                return;
                            }
                            seen_b11 = true;
                        }
                    }
                    if meta.gpa != 0 && meta.esz != 0 {
                        if (meta.pattr & 0x3u32) == 0 {
                            if validate_rpc_fb_buf(
                                cfg.slice, meta.gpa, meta.esz, true, inst_snap, inst_cnt,
                            )
                            .is_none()
                            {
                                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                                return;
                            }
                        } else if meta.esz > 0x0100_0000u64
                            || meta.gpa.checked_add(meta.esz).is_none()
                        {
                            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                            return;
                        }
                    }
                }
                k = k.saturating_add(1);
            }
            if ch_ho == 0xbaba_0045 && is_golden {
                if !seen_b10 || !seen_b11 {
                    ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                }
                let mslice = metas.get(..cnt_u).unwrap_or(&[]);
                match ops.ctrl_golden_promote_try(ch_ho, mslice) {
                    GoldenPromoteAction::TimeoutFail => {
                        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    }
                    GoldenPromoteAction::EmulatedOk => {
                        if let Some(dst) = rsp.get_mut(..req.len()) {
                            copy_bytes(dst, req);
                            if dst.len() >= 16 {
                                let _ = wr_u32(dst, 12, 0);
                            }
                            ops.post_reply(RPC_FN_GSP_RM_CONTROL, 0, rpc_seq, dst);
                        }
                        return;
                    }
                    GoldenPromoteAction::ProceedForward => {}
                }
            }
            k = 0;
            while k < cnt_u {
                let off = promote_base.saturating_add(k.saturating_mul(32));
                if let Some(meta) = metas.get(k) {
                    if meta.gpa != 0 && meta.esz != 0 {
                        let Some((mut host_pa, hdma_out)) = translate_ctx_buf(
                            cfg,
                            ops,
                            inst_snap,
                            inst_cnt,
                            meta.gpa,
                            meta.esz,
                            meta.pattr,
                        ) else {
                            ops.ctrl_golden_promote_abort(false);
                            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                            return;
                        };
                        if ch_ho == 0xbaba_0045 && (meta.bid == 10 || meta.bid == 11) {
                            let Some(pf_override) = ops.ctrl_golden_promote_record(
                                meta.bid,
                                (meta.pattr & 3) != 0,
                                meta.gpa,
                                hdma_out,
                                meta.esz,
                            ) else {
                                ops.ctrl_golden_promote_abort(false);
                                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                                return;
                            };
                            if pf_override != 0 {
                                host_pa = pf_override;
                            }
                        }
                        let _ = wr_u64(tx_slice, off, host_pa);
                    }
                }
                k = k.saturating_add(1);
            }
        } else if cmd == 0x2080_012d {
            let gpa = rd_u64(tx_slice, ctrl_hdr.saturating_add(24)).unwrap_or(0);
            let pattr = rd_u32(tx_slice, ctrl_hdr.saturating_add(32)).unwrap_or(0);
            let esz = rd_u64(tx_slice, ctrl_hdr.saturating_add(48)).unwrap_or(0);
            saved_init_pa = gpa;
            if gpa != 0 && esz != 0 {
                let inst_cnt = ops.snapshot_insts(inst_snap);
                let Some((host_pa, _)) =
                    translate_ctx_buf(cfg, ops, inst_snap, inst_cnt, gpa, esz, pattr)
                else {
                    ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                let _ = wr_u64(tx_slice, ctrl_hdr.saturating_add(24), host_pa);
            }
        }
        ops.ctrl_sync_vas(false);
    }

    // 3. GR CTRL inner client handles (0x20801208 / 1209 / 123a / 1211)
    if cmd == 0x2080_1208 || cmd == 0x2080_1209 || cmd == 0x2080_123a {
        if tx_slice.len() < ctrl_hdr.saturating_add(8) {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        saved_gr_hc_off = 0;
        saved_gr_hc = rd_u32(tx_slice, ctrl_hdr).unwrap_or(0);
        let Some(rh) = remap_guest_non_internal(ops, saved_gr_hc) else {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if saved_gr_hc != 0 {
            let _ = wr_u32(tx_slice, ctrl_hdr, rh);
        }
    } else if cmd == 0x2080_1211 {
        if tx_slice.len() < ctrl_hdr.saturating_add(12) {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        saved_gr_hc_off = 4;
        saved_gr_hc = rd_u32(tx_slice, ctrl_hdr.saturating_add(4)).unwrap_or(0);
        let Some(rh) = remap_guest_non_internal(ops, saved_gr_hc) else {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if saved_gr_hc != 0 {
            let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(4), rh);
        }
    }

    // 4. DEFERRED_API (0x50800101 / 0x50800102)
    if cmd == 0x5080_0101 || cmd == 0x5080_0102 {
        if tx_slice.len() < ctrl_hdr.saturating_add(48) {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        let icmd = rd_u32(tx_slice, ctrl_hdr.saturating_add(4)).unwrap_or(0);
        let hc_va = rd_u32(tx_slice, ctrl_hdr.saturating_add(12)).unwrap_or(0);
        let hd_va = rd_u32(tx_slice, ctrl_hdr.saturating_add(16)).unwrap_or(0);
        let blen = tx_slice.len().saturating_sub(def_body);

        if classify_deferred_icmd(icmd) != Action::Forward {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        saved_def_icmd = icmd;
        saved_def_hc_va = hc_va;
        saved_def_hd_va = hd_va;

        let (Some(rh_c), Some(rh_d)) = (
            remap_guest_non_internal(ops, hc_va),
            remap_guest_non_internal(ops, hd_va),
        ) else {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        };
        if hc_va != 0 {
            let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(12), rh_c);
        }
        if hd_va != 0 {
            let _ = wr_u32(tx_slice, ctrl_hdr.saturating_add(16), rh_d);
        }

        if icmd == 0x2080_1207
            || icmd == 0x2080_1208
            || icmd == 0x2080_1209
            || icmd == 0x2080_120a
            || icmd == 0x2080_123a
        {
            if blen < 4 {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let bhc = rd_u32(tx_slice, def_body).unwrap_or(0);
            saved_def_bhc = bhc;
            let Some(rh) = remap_guest_non_internal(ops, bhc) else {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            if bhc != 0 {
                let _ = wr_u32(tx_slice, def_body, rh);
            }
        } else if icmd == 0x2080_1211 {
            if blen < 8 {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let bhc = rd_u32(tx_slice, def_body.saturating_add(4)).unwrap_or(0);
            saved_def_bhc = bhc;
            let Some(rh) = remap_guest_non_internal(ops, bhc) else {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            if bhc != 0 {
                let _ = wr_u32(tx_slice, def_body.saturating_add(4), rh);
            }
        } else if icmd == 0x2080_012b || icmd == 0x2080_012c || icmd == 0x2080_012d {
            let req_blen = if icmd == 0x2080_012b {
                48
            } else if icmd == 0x2080_012d {
                56
            } else {
                16
            };
            if blen < req_blen {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            let bhc = rd_u32(tx_slice, def_body.saturating_add(4)).unwrap_or(0);
            let bchid = rd_u32(tx_slice, def_body.saturating_add(8)).unwrap_or(0);
            let bchc = rd_u32(tx_slice, def_body.saturating_add(12)).unwrap_or(0);
            saved_def_bhc = bhc;
            saved_def_chid = bchid;
            saved_def_bchc = bchc;
            let (Some(r1), Some(r2)) = (
                remap_guest_non_internal(ops, bhc),
                remap_guest_non_internal(ops, bchc),
            ) else {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            if bhc != 0 {
                let _ = wr_u32(tx_slice, def_body.saturating_add(4), r1);
            }
            if bchc != 0 {
                let _ = wr_u32(tx_slice, def_body.saturating_add(12), r2);
            }
            let Some((h_chid, patched)) = remap_chan_chid(bchid, cfg.vm_id) else {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            if patched {
                let _ = wr_u32(tx_slice, def_body.saturating_add(8), h_chid);
                saved_def_chid_off = true;
            }

            if icmd == 0x2080_012b {
                let cnt = rd_u32(tx_slice, def_body.saturating_add(40)).unwrap_or(u32::MAX);
                let def_promote_base = def_body.saturating_add(48);
                if !validate_promote_bounds(tx_slice.len(), def_promote_base, cnt) {
                    ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                }
                let cnt_u = usize::try_from(cnt).unwrap_or(0);
                saved_promote_cnt = cnt_u;
                let inst_cnt = ops.snapshot_insts(inst_snap);
                let mut k = 0usize;
                while k < cnt_u {
                    let off = def_promote_base.saturating_add(k.saturating_mul(32));
                    let gpa = rd_u64(tx_slice, off).unwrap_or(0);
                    let esz = rd_u64(tx_slice, off.saturating_add(16)).unwrap_or(0);
                    let pattr = rd_u32(tx_slice, off.saturating_add(24)).unwrap_or(0);
                    if let Some(s) = saved_promote_pa.get_mut(k) {
                        *s = gpa;
                    }
                    if gpa != 0 && esz != 0 {
                        let Some((host_pa, _)) =
                            translate_ctx_buf(cfg, ops, inst_snap, inst_cnt, gpa, esz, pattr)
                        else {
                            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                            return;
                        };
                        let _ = wr_u64(tx_slice, off, host_pa);
                    }
                    k = k.saturating_add(1);
                }
                ops.ctrl_sync_vas(false);
            } else if icmd == 0x2080_012d {
                let gpa = rd_u64(tx_slice, def_body.saturating_add(24)).unwrap_or(0);
                let pattr = rd_u32(tx_slice, def_body.saturating_add(32)).unwrap_or(0);
                let esz = rd_u64(tx_slice, def_body.saturating_add(48)).unwrap_or(0);
                saved_init_pa = gpa;
                if gpa != 0 && esz != 0 {
                    let inst_cnt = ops.snapshot_insts(inst_snap);
                    let Some((host_pa, _)) =
                        translate_ctx_buf(cfg, ops, inst_snap, inst_cnt, gpa, esz, pattr)
                    else {
                        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                        return;
                    };
                    let _ = wr_u64(tx_slice, def_body.saturating_add(24), host_pa);
                }
                ops.ctrl_sync_vas(false);
            }
        }
    }

    // 5. INIT_USER_SHARED_DATA (0x20800afe) -> host-owned DMA page (Astra M1)
    // R570: { u64 physAddr } @ ctrl_hdr+0; R580: { u8 bInit, pad[7], u64 physAddr } @ ctrl_hdr+8.
    let rusd_off: usize = if cfg.profile == SupportedProfile::Gb10DgxSpark {
        ctrl_hdr.saturating_add(8)
    } else {
        ctrl_hdr
    };
    if cmd == 0x2080_0afe {
        if !cfg.has_rusd || tx_slice.len() < rusd_off.saturating_add(8) {
            if sgl_claimed {
                ops.ctrl_singleton_finish(cmd, true, NV_ERR_GENERIC);
            }
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        let g_pa = rd_u64(tx_slice, rusd_off).unwrap_or(0);
        saved_rusd_pa = g_pa;
        if g_pa != 0 {
            let _ = wr_u64(tx_slice, rusd_off, cfg.rusd_dma);
        }
    }

    // 6. PROMOTE_FAULT_METHOD_BUFFERS (0xa06c010a, Astra C2)
    if cmd == 0xa06c_010a {
        if tx_slice.len() < ctrl_hdr.saturating_add(64) {
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
            return;
        }
        let inst_cnt = ops.snapshot_insts(inst_snap);
        let mut k = 0usize;
        while k < 2 {
            let off = ctrl_hdr.saturating_add(k.saturating_mul(32));
            let gpa = rd_u64(tx_slice, off).unwrap_or(0);
            let esz = rd_u64(tx_slice, off.saturating_add(8)).unwrap_or(0);
            let asp = rd_u32(tx_slice, off.saturating_add(24)).unwrap_or(0);
            if let Some(s) = saved_fault_pa.get_mut(k) {
                *s = gpa;
            }
            if gpa == 0 && esz == 0 {
                k = k.saturating_add(1);
                continue;
            }
            if gpa == 0 || esz == 0 || gpa.checked_add(esz).is_none() {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            if asp == 2 {
                let Some(hfb) = validate_rpc_fb_buf(cfg.slice, gpa, esz, true, inst_snap, inst_cnt)
                else {
                    ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                let _ = wr_u64(tx_slice, off, hfb);
            } else if asp == 1 {
                let Some(hdma) = ops.pin_contig_or_dma(gpa, esz) else {
                    ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                    return;
                };
                let _ = wr_u64(tx_slice, off, hdma);
            } else {
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
                return;
            }
            k = k.saturating_add(1);
        }
        saved_fault_set = true;
    }

    if matches!(
        cmd,
        0xa06f_0104
            | 0xa06f_0103
            | 0xa06c_0107
            | 0x2080_1207
            | 0x2080_1208
            | 0x2080_1209
            | 0x2080_120a
            | 0x2080_1211
            | 0x2080_123a
            | 0x5080_0101
            | 0x5080_0102
    ) {
        ops.ctrl_sync_vas(true);
    }

    let Some((rpc_res, rsp_len_raw)) = ops.host_raw_rpc(RPC_FN_GSP_RM_CONTROL, tx_slice, rsp)
    else {
        if cmd == 0x2080_012b {
            ops.ctrl_golden_promote_abort(true);
        }
        if sgl_claimed {
            ops.ctrl_singleton_finish(cmd, false, 0xdead);
        }
        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let rsp_len = rsp_len_raw.min(rsp.len());
    let Some(rsp_slice) = rsp.get_mut(..rsp_len) else {
        ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let ctrl_st = rd_u32(rsp_slice, 12).unwrap_or(0xdead);
    let ctrl_ok = rpc_confirmed_ok(rpc_res, rsp_slice, 12);

    if cmd == 0x2080_012b && !ctrl_ok {
        ops.ctrl_golden_promote_abort(true);
    }
    if sgl_claimed {
        let sgl_st = if ctrl_ok {
            0
        } else if ctrl_st != 0 {
            ctrl_st
        } else {
            rpc_res.max(1)
        };
        ops.ctrl_singleton_finish(cmd, rpc_res == 0 && rsp_slice.len() >= 16, sgl_st);
    }

    // Restore guest-visible handles and addresses in response.
    if rsp_slice.len() >= 12 {
        let _ = wr_u32(rsp_slice, 0, hc);
        let _ = wr_u32(rsp_slice, 4, ho);
    }
    if cmd == 0x0080_1813 && saved_spd_slot >= 0 {
        if ctrl_ok {
            ops.set_pd_commit(
                saved_spd_slot,
                hc,
                ho,
                saved_spd_hvas,
                saved_spd_gpa,
                saved_spd_sys,
                saved_spd_mirror,
            );
        }
        if rsp_slice.len() >= ctrl_hdr.saturating_add(32) {
            let _ = wr_u64(rsp_slice, ctrl_hdr, saved_spd_gpa);
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(12), saved_spd_flags);
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(28), saved_spd_pasid);
        }
    } else if cmd == 0x0080_1814 && ctrl_ok {
        ops.unset_pd_commit(hc, saved_unset_hvas);
    }
    if saved_gr_hc != 0 {
        let _ = wr_u32(
            rsp_slice,
            ctrl_hdr.saturating_add(saved_gr_hc_off),
            saved_gr_hc,
        );
    }
    if cmd == 0x90f1_0106 && saved_vas_cnt > 0 {
        let vas_base = ctrl_hdr.saturating_add(40);
        let mut k = 0usize;
        while k < saved_vas_cnt {
            let off = vas_base.saturating_add(k.saturating_mul(24));
            if let Some(sv) = saved_vas.get(k) {
                let _ = wr_u64(rsp_slice, off, sv.pa);
                if let Some(&ss) = saved_vas_sz.get(k) {
                    let _ = wr_u64(rsp_slice, off.saturating_add(8), ss);
                }
                let _ = wr_u32(rsp_slice, off.saturating_add(16), sv.ap);
            }
            k = k.saturating_add(1);
        }
    }
    if (cmd == 0x2080_012b || cmd == 0x2080_012c || cmd == 0x2080_012d)
        && rsp_slice.len() >= ctrl_hdr.saturating_add(16)
    {
        let promote_base = ctrl_hdr.saturating_add(48);
        if saved_p_hc != 0 {
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(4), saved_p_hc);
        }
        if saved_p_chid_off {
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(8), saved_p_chid);
        }
        if saved_p_chc != 0 {
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(12), saved_p_chc);
        }
        let mut k = 0usize;
        while k < saved_promote_cnt {
            if let Some(&gpa) = saved_promote_pa.get(k) {
                let _ = wr_u64(rsp_slice, promote_base.saturating_add(k.saturating_mul(32)), gpa);
            }
            k = k.saturating_add(1);
        }
        if cmd == 0x2080_012d && saved_init_pa != 0 {
            let _ = wr_u64(rsp_slice, ctrl_hdr.saturating_add(24), saved_init_pa);
        }
    }
    if cmd == 0x2080_1803 {
        if cfg.profile == SupportedProfile::Gb10DgxSpark {
            // Single-BAR 0FB GB10 (R580 40-byte control header): synthesize guest BAR0
            // (64 MiB, offset 0) so PF BAR0 physical address is never leaked to the guest.
            if rsp_slice.len() >= ctrl_hdr.saturating_add(32) && rd_u32(rsp_slice, 12) == Some(0) {
                let _ = wr_u32(rsp_slice, ctrl_hdr, 1);
                let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(8), 0);
                let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(12), 64);
                let _ = wr_u64(rsp_slice, ctrl_hdr.saturating_add(16), 64u64 << 20);
                let _ = wr_u64(rsp_slice, ctrl_hdr.saturating_add(24), 0);
            }
        } else {
            let _ = patch_pci_bar1_info(rsp_slice, cfg.guest_bar1_bytes);
        }
    }
    if cmd == 0x2080_0afe && saved_rusd_pa != 0 {
        let _ = wr_u64(rsp_slice, rusd_off, saved_rusd_pa);
    }
    if cmd == 0xa06c_010a && saved_fault_set {
        if let Some(&p0) = saved_fault_pa.first() {
            let _ = wr_u64(rsp_slice, ctrl_hdr, p0);
        }
        if let Some(&p1) = saved_fault_pa.get(1) {
            let _ = wr_u64(rsp_slice, ctrl_hdr.saturating_add(32), p1);
        }
    }
    if (cmd == 0x5080_0101 || cmd == 0x5080_0102) && rsp_slice.len() >= ctrl_hdr.saturating_add(48) {
        if saved_def_hc_va != 0 {
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(12), saved_def_hc_va);
        }
        if saved_def_hd_va != 0 {
            let _ = wr_u32(rsp_slice, ctrl_hdr.saturating_add(16), saved_def_hd_va);
        }
        if matches!(
            saved_def_icmd,
            0x2080_1207 | 0x2080_1208 | 0x2080_1209 | 0x2080_120a | 0x2080_123a
        ) && saved_def_bhc != 0
        {
            let _ = wr_u32(rsp_slice, def_body, saved_def_bhc);
        } else if saved_def_icmd == 0x2080_1211 && saved_def_bhc != 0 {
            let _ = wr_u32(rsp_slice, def_body.saturating_add(4), saved_def_bhc);
        } else if matches!(saved_def_icmd, 0x2080_012b..=0x2080_012d) {
            let def_promote_base = def_body.saturating_add(48);
            if saved_def_bhc != 0 {
                let _ = wr_u32(rsp_slice, def_body.saturating_add(4), saved_def_bhc);
            }
            if saved_def_chid_off {
                let _ = wr_u32(rsp_slice, def_body.saturating_add(8), saved_def_chid);
            }
            if saved_def_bchc != 0 {
                let _ = wr_u32(rsp_slice, def_body.saturating_add(12), saved_def_bchc);
            }
            if saved_def_icmd == 0x2080_012b {
                let mut k = 0usize;
                while k < saved_promote_cnt {
                    if let Some(&gpa) = saved_promote_pa.get(k) {
                        let _ = wr_u64(
                            rsp_slice,
                            def_promote_base.saturating_add(k.saturating_mul(32)),
                            gpa,
                        );
                    }
                    k = k.saturating_add(1);
                }
            } else if saved_def_icmd == 0x2080_012d && saved_init_pa != 0 {
                let _ = wr_u64(rsp_slice, def_body.saturating_add(24), saved_init_pa);
            }
        }
    }

    if matches!(cmd, 0xa06f_0103 | 0xa06f_0104 | 0xa06c_0107) && ctrl_ok {
        ops.ctrl_query_unbound_tokens();
    }
    if cmd == 0xc36f_0108 || cmd == 0xc36f_0301 {
        if ctrl_ok {
            if let Some(host_tok) = rd_u32(rsp_slice, ctrl_hdr) {
                if let Some(guest_tok) = ops.ctrl_bind_work_token(hc, ho, host_tok) {
                    if guest_tok != host_tok {
                        let _ = wr_u32(rsp_slice, ctrl_hdr, guest_tok);
                    }
                } else {
                    let _ = wr_u32(rsp_slice, 12, NV_ERR_GENERIC);
                    let _ = wr_u32(rsp_slice, ctrl_hdr, 0);
                }
            } else {
                let _ = wr_u32(rsp_slice, 12, NV_ERR_GENERIC);
                ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, rsp_slice);
                return;
            }
        } else if rpc_res == 0 && rsp_slice.len() < 16 {
            // Outer rpc_res == 0 but reply truncated before inner status word (16 B): fail closed.
            ops.post_reply(RPC_FN_GSP_RM_CONTROL, NV_ERR_GENERIC, rpc_seq, rsp_slice);
            return;
        }
    }

    ops.post_reply(RPC_FN_GSP_RM_CONTROL, rpc_res, rpc_seq, rsp_slice);
}

fn handle_dup_object<O: RpcMedOps>(
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    if req.len() < 20 {
        ops.post_reply(RPC_FN_DUP_OBJECT, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let (Some(hc), Some(hp), Some(hcs)) = (rd_u32(req, 0), rd_u32(req, 4), rd_u32(req, 12)) else {
        ops.post_reply(RPC_FN_DUP_OBJECT, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let (Some(r_hc), Some(r_hp), Some(r_hcs)) = (
        remap_guest_non_internal(ops, hc),
        remap_guest_non_internal(ops, hp),
        remap_guest_non_internal(ops, hcs),
    ) else {
        ops.post_reply(RPC_FN_DUP_OBJECT, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if !copy_slice(tx, req) {
        ops.post_reply(RPC_FN_DUP_OBJECT, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_DUP_OBJECT, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let _ = wr_u32(tx_slice, 0, r_hc);
    let _ = wr_u32(tx_slice, 4, r_hp);
    let _ = wr_u32(tx_slice, 12, r_hcs);

    let Some((rpc_res, rsp_len_raw)) = ops.host_raw_rpc(RPC_FN_DUP_OBJECT, tx_slice, rsp) else {
        ops.post_reply(RPC_FN_DUP_OBJECT, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let rsp_len = rsp_len_raw.min(rsp.len());
    if let Some(rsp_slice) = rsp.get_mut(..rsp_len) {
        if rsp_slice.len() >= 20 {
            let _ = wr_u32(rsp_slice, 0, hc);
            let _ = wr_u32(rsp_slice, 4, hp);
            let _ = wr_u32(rsp_slice, 12, hcs);
        }
        ops.post_reply(RPC_FN_DUP_OBJECT, rpc_res, rpc_seq, rsp_slice);
    }
}

fn handle_free<O: RpcMedOps>(
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    let (Some(hr), Some(hp), Some(ho)) = (rd_u32(req, 0), rd_u32(req, 4), rd_u32(req, 8)) else {
        ops.post_reply(RPC_FN_FREE, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let (Some(host_hr), Some(host_hp), Some(host_ho)) = (
        remap_guest_non_internal(ops, hr),
        remap_guest_non_internal(ops, hp),
        remap_guest_non_internal(ops, ho),
    ) else {
        ops.post_reply(RPC_FN_FREE, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };

    if ops.free_check_emul_golden(hr, ho) {
        if let Some(dst) = rsp.get_mut(..req.len().min(rsp.len())) {
            if let Some(src) = req.get(..dst.len()) {
                copy_bytes(dst, src);
                if dst.len() >= 16 {
                    let _ = wr_u32(dst, 12, 0);
                }
                ops.post_reply(RPC_FN_FREE, 0, rpc_seq, dst);
            }
        }
        return;
    }

    if !copy_slice(tx, req) {
        ops.post_reply(RPC_FN_FREE, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_FREE, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let _ = wr_u32(tx_slice, 0, host_hr);
    let _ = wr_u32(tx_slice, 4, host_hp);
    let _ = wr_u32(tx_slice, 8, host_ho);

    let Some((rpc_res, rsp_len_raw)) = ops.host_raw_rpc(RPC_FN_FREE, tx_slice, rsp) else {
        ops.post_reply(RPC_FN_FREE, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let rsp_len = rsp_len_raw.min(rsp.len());
    if let Some(rsp_slice) = rsp.get_mut(..rsp_len) {
        // Only commit ownership teardown when firmware confirms FREE succeeded
        // across transport, outer RPC status, reply length, and inner status
        // (Astra Review Finding #5).
        if rpc_confirmed_ok(rpc_res, rsp_slice, 12) {
            ops.free_commit(hr, hp, ho, host_hr);
        }
        if rsp_slice.len() >= 12 {
            let _ = wr_u32(rsp_slice, 0, hr);
            let _ = wr_u32(rsp_slice, 4, hp);
            let _ = wr_u32(rsp_slice, 8, ho);
        }
        ops.post_reply(RPC_FN_FREE, rpc_res, rpc_seq, rsp_slice);
    }
}

fn handle_set_page_dir<O: RpcMedOps>(
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    if req.len() < 40 {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let (Some(hc), Some(hd), Some(gpa), Some(pflags), Some(hvas)) = (
        rd_u32(req, 0),
        rd_u32(req, 4),
        rd_u64(req, 16),
        rd_u32(req, 28),
        rd_u32(req, 32),
    ) else {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let ap = pflags & 3u32;
    let pdb_sys = ap == 1 || ap == 2;
    let (Some(r_hc), Some(r_hd)) = (
        remap_guest_non_internal(ops, hc),
        remap_guest_non_internal(ops, hd),
    ) else {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if gpa == 0 || (pflags & 0x08u32) == 0u32 {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some((slot_idx, mirror_dma)) = ops.set_pd_prepare_and_mirror(hc, hvas, gpa, pdb_sys) else {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if !copy_slice(tx, req) {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let _ = wr_u32(tx_slice, 0, r_hc);
    let _ = wr_u32(tx_slice, 4, r_hd);
    let _ = wr_u32(tx_slice, 8, 0); // strip guest PASID
    let _ = wr_u64(tx_slice, 16, mirror_dma);
    let _ = wr_u32(tx_slice, 28, (pflags & !0x23u32) | 0x09u32); // SYS_COH + ALL_CHANNELS, no EXTEND_VASPACE/ATS
    let _ = wr_u32(tx_slice, 36, 0); // zero chId
    if tx_slice.len() >= 48 {
        let _ = wr_u32(tx_slice, 44, 0);
    }

    let Some((rpc_res, rsp_len_raw)) = ops.host_raw_rpc(RPC_FN_SET_PAGE_DIR, tx_slice, rsp) else {
        ops.post_reply(RPC_FN_SET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if rpc_res == 0 {
        ops.set_pd_commit(slot_idx, hc, hd, hvas, gpa, pdb_sys, mirror_dma);
    }
    let rsp_len = rsp_len_raw.min(rsp.len());
    if let Some(rsp_slice) = rsp.get_mut(..rsp_len) {
        if rsp_slice.len() >= 40 {
            let _ = wr_u32(rsp_slice, 0, hc);
            let _ = wr_u32(rsp_slice, 4, hd);
            let _ = wr_u64(rsp_slice, 16, gpa);
            let _ = wr_u32(rsp_slice, 28, pflags);
        }
        ops.post_reply(RPC_FN_SET_PAGE_DIR, rpc_res, rpc_seq, rsp_slice);
    }
}

fn handle_unset_page_dir<O: RpcMedOps>(
    ops: &mut O,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    // rpc_unset_page_directory_v1E_05: hClient@0, hDevice@4, hVASpace@8, subDeviceId@12.
    let (Some(hc), Some(hd), Some(hvas), Some(_subdev)) = (
        rd_u32(req, 0),
        rd_u32(req, 4),
        rd_u32(req, 8),
        rd_u32(req, 12),
    ) else {
        ops.post_reply(RPC_FN_UNSET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let (Some(r_hc), Some(r_hd)) = (
        remap_guest_non_internal(ops, hc),
        remap_guest_non_internal(ops, hd),
    ) else {
        ops.post_reply(RPC_FN_UNSET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if !copy_slice(tx, req) {
        ops.post_reply(RPC_FN_UNSET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    }
    let Some(tx_slice) = tx.get_mut(..req.len()) else {
        ops.post_reply(RPC_FN_UNSET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    let _ = wr_u32(tx_slice, 0, r_hc);
    let _ = wr_u32(tx_slice, 4, r_hd);

    let Some((rpc_res, rsp_len_raw)) = ops.host_raw_rpc(RPC_FN_UNSET_PAGE_DIR, tx_slice, rsp)
    else {
        ops.post_reply(RPC_FN_UNSET_PAGE_DIR, NV_ERR_GENERIC, rpc_seq, req);
        return;
    };
    if rpc_res == 0 {
        ops.unset_pd_commit(hc, hvas);
    }
    let rsp_len = rsp_len_raw.min(rsp.len());
    if let Some(rsp_slice) = rsp.get_mut(..rsp_len) {
        if rsp_slice.len() >= 8 {
            let _ = wr_u32(rsp_slice, 0, hc);
            let _ = wr_u32(rsp_slice, 4, hd);
        }
        ops.post_reply(RPC_FN_UNSET_PAGE_DIR, rpc_res, rpc_seq, rsp_slice);
    }
}

/// Current v2 Rust GSP-RM guest RPC mediator enforcing the full 256-entry `inst_snap` contract.
pub fn mdev_handle_rpc_v2<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    inst_snap: &mut [u64; RPC_MAX_CHAN_INSTS],
    fn_num: u32,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    mdev_handle_rpc_slice(cfg, ops, inst_snap.as_mut_slice(), fn_num, rpc_seq, req, tx, rsp);
}

fn mdev_handle_rpc_slice<O: RpcMedOps>(
    cfg: &RpcVmCfg,
    ops: &mut O,
    inst_snap: &mut [u64],
    fn_num: u32,
    rpc_seq: u32,
    req: &[u8],
    tx: &mut [u8],
    rsp: &mut [u8],
) {
    match fn_num {
        RPC_FN_GSP_SET_SYS_INFO | RPC_FN_SET_REGISTRY => {
            // Preboot fire-and-forget: consumed silently with no reply.
        }
        RPC_FN_SET_GUEST_SYS_INFO | RPC_FN_INIT_GSP_TRACE_CRASH_BUFFER => {
            // Guest-local boot/diagnostic trace registration: acknowledge locally
            // without giving a tenant access to shared physical GSP crash buffers.
            ops.post_reply(fn_num, 0, rpc_seq, req);
        }
        RPC_FN_UPDATE_BAR_PDE => {
            let mut res = NV_ERR_GENERIC;
            if let (Some(bt), Some(entry)) = (rd_u32(req, 0), rd_u64(req, 8)) {
                let shift = rd_u64(req, 16).unwrap_or(0);
                if ops.on_update_bar_pde_checked(bt, entry, shift) {
                    res = 0;
                }
            }
            ops.post_reply(fn_num, res, rpc_seq, req);
        }
        RPC_FN_UNLOAD_GUEST => {
            // Propagate checked teardown/drain status to the guest (Astra R8 #4).
            let res = if ops.on_unload_guest() { 0 } else { NV_ERR_GENERIC };
            ops.post_reply(fn_num, res, rpc_seq, req);
        }
        RPC_FN_GET_GSP_STATIC_INFO => {
            handle_static_info(cfg, ops, rpc_seq, req, rsp);
        }
        RPC_FN_ALLOC_MEMORY => {
            handle_alloc_memory(cfg, ops, rpc_seq, req, tx, rsp);
        }
        RPC_FN_GSP_RM_ALLOC => {
            handle_rm_alloc(cfg, ops, rpc_seq, req, tx, rsp);
        }
        RPC_FN_GSP_RM_CONTROL => {
            handle_rm_control(cfg, ops, inst_snap, rpc_seq, req, tx, rsp);
        }
        RPC_FN_DUP_OBJECT => {
            handle_dup_object(ops, rpc_seq, req, tx, rsp);
        }
        RPC_FN_FREE => {
            handle_free(ops, rpc_seq, req, tx, rsp);
        }
        RPC_FN_SET_PAGE_DIR => {
            handle_set_page_dir(ops, rpc_seq, req, tx, rsp);
        }
        RPC_FN_UNSET_PAGE_DIR => {
            handle_unset_page_dir(ops, rpc_seq, req, tx, rsp);
        }
        _ => {
            let dec = decide_rpc_fn(PolicyMode::Enforced, fn_num);
            if dec.action != Action::Forward {
                ops.post_reply(fn_num, NV_ERR_NOT_SUPPORTED, rpc_seq, req);
                return;
            }
            let Some((rpc_res, rsp_len_raw)) = ops.host_raw_rpc(fn_num, req, rsp) else {
                ops.post_reply(fn_num, NV_ERR_GENERIC, rpc_seq, req);
                return;
            };
            let rsp_len = rsp_len_raw.min(rsp.len());
            if let Some(rsp_slice) = rsp.get(..rsp_len) {
                ops.post_reply(fn_num, rpc_res, rpc_seq, rsp_slice);
            }
        }
    }
}

/// Re-export Verus guest work token helper for C callbacks.
#[must_use]
pub fn derive_guest_work_token(flags: u32, host_tok: u32) -> u32 {
    compute_guest_work_token(flags, host_tok)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockRpcOps {
        last_fn: u32,
        last_res: u32,
        last_rsp: [u8; 2048],
        last_len: usize,
        host_calls: usize,
        inst_base: u64,
    }

    impl Default for MockRpcOps {
        fn default() -> Self {
            Self {
                last_fn: 0,
                last_res: 0,
                last_rsp: [0; 2048],
                last_len: 0,
                host_calls: 0,
                inst_base: 0,
            }
        }
    }

    impl RpcMedOps for MockRpcOps {
        fn post_reply(&mut self, fn_num: u32, rpc_res: u32, _rpc_seq: u32, payload: &[u8]) {
            self.last_fn = fn_num;
            self.last_res = rpc_res;
            self.last_len = payload.len().min(self.last_rsp.len());
            if let (Some(d), Some(s)) = (
                self.last_rsp.get_mut(..self.last_len),
                payload.get(..self.last_len),
            ) {
                d.copy_from_slice(s);
            }
        }
        fn host_raw_rpc(&mut self, _fn_num: u32, tx: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
            self.host_calls = self.host_calls.saturating_add(1);
            let n = tx.len().min(rsp.len());
            if let (Some(d), Some(s)) = (rsp.get_mut(..n), tx.get(..n)) {
                d.copy_from_slice(s);
            }
            Some((0, n))
        }
        fn copy_static_info_snapshot(&mut self, rsp: &mut [u8]) -> Option<usize> {
            if rsp.len() < 1656 {
                return None;
            }
            Some(1656)
        }
        fn remap_handle_in(&mut self, guest_h: u32) -> Option<u32> {
            if guest_h == 0xc1d0_0001 {
                Some(0xc1a2_0001)
            } else {
                Some(guest_h)
            }
        }
        fn is_internal_handle(&mut self, h: u32) -> bool {
            h == 0xc1d0_dead
        }
        fn pin_gpa(&mut self, gpa: u64) -> Option<u64> {
            0x2_0000_0000u64.checked_add(gpa)
        }
        fn pin_contig_or_dma(&mut self, gpa: u64, _sz: u64) -> Option<u64> {
            0x2_0000_0000u64.checked_add(gpa)
        }
        fn snapshot_insts(&mut self, out: &mut [u64]) -> usize {
            if self.inst_base != 0 {
                if let Some(s) = out.first_mut() {
                    *s = self.inst_base;
                }
                1
            } else {
                0
            }
        }
        fn on_update_bar_pde(&mut self, _bar_type: u32, _entry: u64, _shift: u64) {}
        fn on_unload_guest(&mut self) -> bool { true }
        fn alloc_root_has_slot(&mut self) -> bool {
            true
        }
        fn alloc_root_commit(&mut self, _guest_hc: u32, _host_hc: u32, _hcls: u32) -> bool {
            true
        }
        fn alloc_chan_has_slot(&mut self) -> bool {
            true
        }
        fn alloc_chan_commit(&mut self, _info: &ChanAllocCommit) {}
        fn alloc_tsg_commit(&mut self, _hc: u32, _hp: u32, _ho: u32, _eng_type: u32) {}
        fn alloc_engine_pre(&mut self, _hc: u32, _hp: u32, _ho: u32, _hcls: u32) -> EnginePreAction {
            EnginePreAction::Forward
        }
        fn alloc_engine_post(&mut self, _hc: u32, _hp: u32, _host_hc: u32, _hcls: u32) {}
        fn ctrl_singleton_acquire(&mut self, _cmd: u32) -> SingletonClaim {
            SingletonClaim::Claimed
        }
        fn ctrl_singleton_finish(&mut self, _cmd: u32, _transport_ok: bool, _ctrl_status: u32) {}
        fn ctrl_vas_copy_reserved_pdes(&mut self, _va_lo: u64, _levels: &mut [VasReserveLevel]) -> bool {
            true
        }
        fn ctrl_golden_promote_try(
            &mut self,
            _ch_ho: u32,
            _entries: &[PromoteEntryMeta],
        ) -> GoldenPromoteAction {
            GoldenPromoteAction::ProceedForward
        }
        fn ctrl_golden_promote_record(
            &mut self,
            _bid: u16,
            _is_sys: bool,
            _gpa: u64,
            _hdma: u64,
            _sz: u64,
        ) -> Option<u64> {
            Some(0)
        }
        fn ctrl_golden_promote_abort(&mut self, _fw_vis: bool) {}
        fn ctrl_sync_vas(&mut self, _mark_bar1_pts_dirty: bool) {}
        fn ctrl_query_unbound_tokens(&mut self) {}
        fn ctrl_bind_work_token(&mut self, _hc: u32, _ho: u32, host_tok: u32) -> Option<u32> {
            Some(host_tok)
        }
        fn free_check_emul_golden(&mut self, _hr: u32, _ho: u32) -> bool {
            false
        }
        fn free_commit(&mut self, _hr: u32, _hp: u32, _ho: u32, _host_hr: u32) {}
        fn set_pd_prepare_and_mirror(
            &mut self,
            _hc: u32,
            _hvas: u32,
            _gpa: u64,
            _pdb_sys: bool,
        ) -> Option<(i32, u64)> {
            Some((0, 0x3_0000_0000))
        }
        fn set_pd_commit(
            &mut self,
            _slot_idx: i32,
            _hc: u32,
            _hd: u32,
            _hvas: u32,
            _gpa: u64,
            _pdb_sys: bool,
            _mirror_dma: u64,
        ) {
        }
        fn unset_pd_commit(&mut self, _hc: u32, _hvas: u32) {}
    }

    fn test_cfg() -> RpcVmCfg {
        RpcVmCfg {
            profile: SupportedProfile::Ga102Rtx3090,
            vm_id: 2,
            handle_prefix: 0xc1a2_0000,
            slice: VramSlice {
                base: 0x1_0000_0000,
                size: 0x8000_0000, // 2 GiB
            },
            guest_bar1_bytes: 0x1000_0000, // 256 MiB
            has_rusd: true,
            rusd_dma: 0x4_0000_0000,
        }
    }

    #[test]
    fn static_info_and_rebar_pci_bar_clamp() {
        let cfg = test_cfg();
        let mut ops = MockRpcOps::default();
        let mut insts = [0u64; RPC_MAX_CHAN_INSTS];
        let mut tx = [0u8; 2048];
        let mut rsp = [0u8; 2048];

        // 1. GET_GSP_STATIC_INFO patches slice fb_length & carveouts.
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GET_GSP_STATIC_INFO, 1, &[], &mut tx, &mut rsp);
        assert_eq!(ops.last_res, 0);
        assert_eq!(ops.last_len, 1656);
        assert_eq!(rd_u64(&ops.last_rsp, 1224), Some(0x8000_0000));
        assert_eq!(rd_u64(&ops.last_rsp, 1536), Some(0x8000_0000 - 0x20_0000));

        // 2. BUS_GET_PCI_BAR_INFO (0x20801803) clamps ReBAR 8 GiB -> guest 256 MiB.
        let mut req = [0u8; 80];
        let _ = wr_u32(&mut req, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut req, 4, 0x1111);
        let _ = wr_u32(&mut req, 8, 0x2080_1803);
        let _ = wr_u32(&mut req, 12, 0);
        let _ = wr_u32(&mut req, 24, 3); // bar_cnt = 3
        let _ = wr_u32(&mut req, 60, 8192); // host 8 GiB MiB
        let _ = wr_u64(&mut req, 64, 8192u64 << 20);
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 2, &req, &mut tx, &mut rsp);
        assert_eq!(ops.last_res, 0);
        assert_eq!(rd_u32(&ops.last_rsp, 60), Some(256));
        assert_eq!(rd_u64(&ops.last_rsp, 64), Some(0x1000_0000));
    }

    #[test]
    fn blocks_forged_root_prefix_and_promote_inst_overlap() {
        let cfg = test_cfg();
        let mut ops = MockRpcOps {
            inst_base: 0x0010_0000,
            ..Default::default()
        };
        let mut insts = [0u64; RPC_MAX_CHAN_INSTS];
        let mut tx = [0u8; 256];
        let mut rsp = [0u8; 256];

        // Forged cross-VM root handle 0xc1a1_0001 MUST be rejected before host_raw_rpc.
        let mut req = [0u8; 36];
        let _ = wr_u32(&mut req, 0, 0xc1a1_0001);
        let _ = wr_u32(&mut req, 12, 0x0000);
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 3, &req, &mut tx, &mut rsp);
        assert_eq!(ops.last_res, NV_ERR_GENERIC);
        assert_eq!(ops.host_calls, 0);

        // PROMOTE_CTX FBMEM buffer overlapping channel inst_base MUST be rejected (Astra C1/C3).
        let mut preq = [0u8; 24 + 48 + 32];
        let _ = wr_u32(&mut preq, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut preq, 4, 0x2222);
        let _ = wr_u32(&mut preq, 8, 0x2080_012b);
        let _ = wr_u32(&mut preq, 24 + 8, 1); // chid = 1
        let _ = wr_u32(&mut preq, 24 + 40, 1); // cnt = 1
        let _ = wr_u64(&mut preq, 72, 0x0010_0000); // overlaps inst_base!
        let _ = wr_u64(&mut preq, 72 + 16, 0x1000);
        let _ = wr_u32(&mut preq, 72 + 24, 0); // FBMEM
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 4, &preq, &mut tx, &mut rsp);
        assert_eq!(ops.last_res, NV_ERR_GENERIC);
        assert_eq!(ops.host_calls, 0);
    }

    struct StatusRpcOps {
        outer_res: u32,
        inner_st: u32,
        reply_len: usize,
        free_commits: usize,
        engine_posts: usize,
        sgl_finishes: usize,
        last_sgl_ok: bool,
        last_sgl_st: u32,
    }

    impl RpcMedOps for StatusRpcOps {
        fn post_reply(&mut self, _fn_id: u32, _res: u32, _seq: u32, _payload: &[u8]) {}
        fn host_raw_rpc(&mut self, fn_id: u32, req: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
            let n = self.reply_len.min(rsp.len());
            let copy_n = n.min(req.len());
            if let (Some(d), Some(s)) = (rsp.get_mut(..copy_n), req.get(..copy_n)) {
                copy_bytes(d, s);
            }
            let st_off: usize = match fn_id {
                RPC_FN_GSP_RM_ALLOC => 16,
                _ => 12,
            };
            if n >= st_off.saturating_add(4) {
                let _ = wr_u32(rsp, st_off, self.inner_st);
            }
            Some((self.outer_res, n))
        }
        fn copy_static_info_snapshot(&mut self, _rsp: &mut [u8]) -> Option<usize> {
            None
        }
        fn is_internal_handle(&mut self, _h: u32) -> bool {
            false
        }
        fn remap_handle_in(&mut self, h: u32) -> Option<u32> {
            Some(h)
        }
        fn pin_gpa(&mut self, gpa: u64) -> Option<u64> {
            Some(gpa)
        }
        fn pin_contig_or_dma(&mut self, gpa: u64, _size: u64) -> Option<u64> {
            Some(gpa)
        }
        fn snapshot_insts(&mut self, _out: &mut [u64]) -> usize {
            0
        }
        fn on_update_bar_pde(&mut self, _bar_type: u32, _entry: u64, _shift: u64) {}
        fn on_unload_guest(&mut self) -> bool { true }
        fn alloc_root_has_slot(&mut self) -> bool {
            true
        }
        fn alloc_root_commit(&mut self, _g: u32, _h: u32, _cls: u32) -> bool {
            true
        }
        fn alloc_chan_has_slot(&mut self) -> bool {
            true
        }
        fn alloc_chan_commit(&mut self, _info: &ChanAllocCommit) {}
        fn alloc_tsg_commit(&mut self, _hc: u32, _hp: u32, _ho: u32, _eng_type: u32) {}
        fn alloc_engine_pre(&mut self, _hc: u32, _hp: u32, _ho: u32, _hcls: u32) -> EnginePreAction {
            EnginePreAction::Forward
        }
        fn alloc_engine_post(&mut self, _hc: u32, _hp: u32, _host_hc: u32, _hcls: u32) {
            self.engine_posts = self.engine_posts.saturating_add(1);
        }
        fn ctrl_singleton_acquire(&mut self, _cmd: u32) -> SingletonClaim {
            SingletonClaim::Claimed
        }
        fn ctrl_singleton_finish(&mut self, _cmd: u32, ok: bool, ctrl_st: u32) {
            self.sgl_finishes = self.sgl_finishes.saturating_add(1);
            self.last_sgl_ok = ok;
            self.last_sgl_st = ctrl_st;
        }
        fn ctrl_vas_copy_reserved_pdes(&mut self, _va_lo: u64, _levels: &mut [VasReserveLevel]) -> bool {
            true
        }
        fn ctrl_golden_promote_try(
            &mut self,
            _ch_ho: u32,
            _entries: &[PromoteEntryMeta],
        ) -> GoldenPromoteAction {
            GoldenPromoteAction::ProceedForward
        }
        fn ctrl_golden_promote_record(
            &mut self,
            _b: u16,
            _s: bool,
            _g: u64,
            _d: u64,
            _z: u64,
        ) -> Option<u64> {
            Some(0)
        }
        fn ctrl_golden_promote_abort(&mut self, _fw_vis: bool) {}
        fn ctrl_sync_vas(&mut self, _force_dirty: bool) {}
        fn ctrl_query_unbound_tokens(&mut self) {}
        fn ctrl_bind_work_token(&mut self, _hc: u32, _ho: u32, _tok: u32) -> Option<u32> {
            None
        }
        fn free_check_emul_golden(&mut self, _hr: u32, _ho: u32) -> bool {
            false
        }
        fn free_commit(&mut self, _hr: u32, _hp: u32, _ho: u32, _host_hr: u32) {
            self.free_commits = self.free_commits.saturating_add(1);
        }
        fn set_pd_prepare_and_mirror(
            &mut self,
            _hc: u32,
            _hvas: u32,
            _gpa: u64,
            _pdb_sys: bool,
        ) -> Option<(i32, u64)> {
            None
        }
        fn set_pd_commit(
            &mut self,
            _slot_idx: i32,
            _hc: u32,
            _hd: u32,
            _hvas: u32,
            _gpa: u64,
            _pdb_sys: bool,
            _mirror_dma: u64,
        ) {
        }
        fn unset_pd_commit(&mut self, _hc: u32, _hvas: u32) {}
    }

    #[test]
    fn free_singleton_and_engine_alloc_require_confirmed_firmware_success() {
        let cfg = test_cfg();
        let mut insts = [0u64; RPC_MAX_CHAN_INSTS];
        let mut tx = [0u8; 256];
        let mut rsp = [0u8; 256];

        // 1. FREE: outer failure, inner failure, and short reply MUST NOT call free_commit (Astra #5).
        let mut free_req = [0u8; 16];
        let _ = wr_u32(&mut free_req, 0, 0x0001_0001);
        let _ = wr_u32(&mut free_req, 4, 0x0001_0001);
        let _ = wr_u32(&mut free_req, 8, 0x0001_0001);
        for &(outer, inner, rlen, expect_commit) in &[
            (0x1fu32, 0u32, 16usize, 0usize), // outer fail
            (0u32, 0x1fu32, 16usize, 0usize), // inner fail
            (0u32, 0u32, 12usize, 0usize),    // short reply (< 16)
            (0u32, 0u32, 16usize, 1usize),    // confirmed success
        ] {
            let mut ops = StatusRpcOps {
                outer_res: outer,
                inner_st: inner,
                reply_len: rlen,
                free_commits: 0,
                engine_posts: 0,
                sgl_finishes: 0,
                last_sgl_ok: false,
                last_sgl_st: 0,
            };
            mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_FREE, 10, &free_req, &mut tx, &mut rsp);
            assert_eq!(ops.free_commits, expect_commit);
        }

        // 2. Engine ALLOC (0xc7b5 CE): outer or inner failure MUST NOT invoke alloc_engine_post (Astra #12).
        let mut eng_req = [0u8; 36];
        let _ = wr_u32(&mut eng_req, 0, 0x0001_0001);
        let _ = wr_u32(&mut eng_req, 4, 0x0002_0001);
        let _ = wr_u32(&mut eng_req, 8, 0x0003_0001);
        let _ = wr_u32(&mut eng_req, 12, 0xc7b5);
        for &(outer, inner, expect_post) in &[
            (0x1fu32, 0u32, 0usize),
            (0u32, 0x1fu32, 0usize),
            (0u32, 0u32, 1usize),
        ] {
            let mut ops = StatusRpcOps {
                outer_res: outer,
                inner_st: inner,
                reply_len: 36,
                free_commits: 0,
                engine_posts: 0,
                sgl_finishes: 0,
                last_sgl_ok: false,
                last_sgl_st: 0,
            };
            mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 11, &eng_req, &mut tx, &mut rsp);
            assert_eq!(ops.engine_posts, expect_post);
        }

        // 3. Singleton CTRL (0x20800afe): outer failure MUST NOT report ok/0 to singleton_finish (Astra #5).
        let mut sgl_req = [0u8; 32];
        let _ = wr_u32(&mut sgl_req, 0, 0x0001_0001);
        let _ = wr_u32(&mut sgl_req, 4, 0x0002_0001);
        let _ = wr_u32(&mut sgl_req, 8, 0x2080_0afe);
        let mut ops = StatusRpcOps {
            outer_res: 0x1f,
            inner_st: 0,
            reply_len: 32,
            free_commits: 0,
            engine_posts: 0,
            sgl_finishes: 0,
            last_sgl_ok: true,
            last_sgl_st: 0,
        };
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 12, &sgl_req, &mut tx, &mut rsp);
        assert_eq!(ops.sgl_finishes, 1);
        assert!(!ops.last_sgl_ok);
        assert_ne!(ops.last_sgl_st, 0);

        // 4. Astra R2 #11: PROMOTE_CTX with an invalid VID buffer overlapping a channel's
        //    inst_base MUST be rejected BEFORE ctrl_golden_promote_try is ever called!
        {
            struct GoldenOrderOps {
                golden_tries: usize,
                golden_recs: usize,
                golden_aborts: usize,
                last_abort_fw_vis: bool,
                try_action: GoldenPromoteAction,
                inst_base: u64,
                replied_res: u32,
            }
            impl RpcMedOps for GoldenOrderOps {
                fn post_reply(&mut self, _f: u32, r: u32, _s: u32, _p: &[u8]) {
                    self.replied_res = r;
                }
                fn host_raw_rpc(
                    &mut self,
                    _f: u32,
                    _tx: &[u8],
                    _rsp: &mut [u8],
                ) -> Option<(u32, usize)> {
                    None
                }
                fn copy_static_info_snapshot(&mut self, _r: &mut [u8]) -> Option<usize> {
                    None
                }
                fn remap_handle_in(&mut self, g: u32) -> Option<u32> {
                    Some(g)
                }
                fn is_internal_handle(&mut self, _h: u32) -> bool {
                    false
                }
                fn pin_gpa(&mut self, g: u64) -> Option<u64> {
                    Some(g)
                }
                fn pin_contig_or_dma(&mut self, g: u64, _s: u64) -> Option<u64> {
                    Some(g)
                }
                fn snapshot_insts(&mut self, out: &mut [u64]) -> usize {
                    if let Some(slot) = out.first_mut() {
                        *slot = self.inst_base;
                        1
                    } else {
                        0
                    }
                }
                fn on_update_bar_pde(&mut self, _t: u32, _e: u64, _s: u64) {}
                fn on_unload_guest(&mut self) -> bool { true }
                fn alloc_root_has_slot(&mut self) -> bool {
                    false
                }
                fn alloc_root_commit(&mut self, _g: u32, _h: u32, _c: u32) -> bool {
                    false
                }
                fn alloc_chan_has_slot(&mut self) -> bool {
                    false
                }
                fn alloc_chan_commit(&mut self, _i: &ChanAllocCommit) {}
                fn alloc_tsg_commit(&mut self, _hc: u32, _hp: u32, _ho: u32, _eng_type: u32) {}
                fn alloc_engine_pre(
                    &mut self,
                    _hc: u32,
                    _hp: u32,
                    _ho: u32,
                    _c: u32,
                ) -> EnginePreAction {
                    EnginePreAction::Forward
                }
                fn alloc_engine_post(&mut self, _hc: u32, _hp: u32, _hhc: u32, _c: u32) {}
                fn ctrl_singleton_acquire(&mut self, _c: u32) -> SingletonClaim {
                    SingletonClaim::FailBusy
                }
                fn ctrl_singleton_finish(&mut self, _c: u32, _ok: bool, _st: u32) {}
                fn ctrl_vas_copy_reserved_pdes(
                    &mut self,
                    _v: u64,
                    _l: &mut [VasReserveLevel],
                ) -> bool {
                    false
                }
                fn ctrl_golden_promote_try(
                    &mut self,
                    _h: u32,
                    _e: &[PromoteEntryMeta],
                ) -> GoldenPromoteAction {
                    self.golden_tries += 1;
                    self.try_action
                }
                fn ctrl_golden_promote_record(
                    &mut self,
                    _b: u16,
                    _s: bool,
                    _g: u64,
                    _d: u64,
                    _z: u64,
                ) -> Option<u64> {
                    self.golden_recs += 1;
                    Some(0xfeed_0000)
                }
                fn ctrl_golden_promote_abort(&mut self, fw_vis: bool) {
                    self.golden_aborts += 1;
                    self.last_abort_fw_vis = fw_vis;
                }
                fn ctrl_sync_vas(&mut self, _m: bool) {}
                fn ctrl_query_unbound_tokens(&mut self) {}
                fn ctrl_bind_work_token(&mut self, _hc: u32, _ho: u32, _ht: u32) -> Option<u32> {
                    None
                }
                fn free_check_emul_golden(&mut self, _hr: u32, _ho: u32) -> bool {
                    false
                }
                fn free_commit(&mut self, _hr: u32, _hp: u32, _ho: u32, _hhr: u32) {}
                fn set_pd_prepare_and_mirror(
                    &mut self,
                    _hc: u32,
                    _hv: u32,
                    _g: u64,
                    _s: bool,
                ) -> Option<(i32, u64)> {
                    None
                }
                fn set_pd_commit(
                    &mut self,
                    _idx: i32,
                    _hc: u32,
                    _hd: u32,
                    _hv: u32,
                    _g: u64,
                    _s: bool,
                    _d: u64,
                ) {
                }
                fn unset_pd_commit(&mut self, _hc: u32, _hv: u32) {}
            }
            let mut prom_req = [0u8; 72 + 64];
            let _ = wr_u32(&mut prom_req, 0, 0x0001_0001);
            let _ = wr_u32(&mut prom_req, 4, 0x0002_0001);
            let _ = wr_u32(&mut prom_req, 8, 0x2080_012b);
            let _ = wr_u32(&mut prom_req, 24 + 16, 0xbaba_0045); // ch_ho = golden GR channel
            let _ = wr_u32(&mut prom_req, 24 + 40, 2); // entry_count = 2
            // Entry 0: bid=10, VID overlapping inst_base = 0x0005_0000!
            let _ = wr_u64(&mut prom_req, 72, 0x0005_0000);
            let _ = wr_u64(&mut prom_req, 72 + 16, 0x1000);
            let _ = wr_u32(&mut prom_req, 72 + 24, 0); // VID
            let _ = wr_u32(&mut prom_req, 72 + 28, 10);
            // Entry 1: bid=11, valid VID
            let _ = wr_u64(&mut prom_req, 104, 0x0006_0000);
            let _ = wr_u64(&mut prom_req, 104 + 16, 0x1000);
            let _ = wr_u32(&mut prom_req, 104 + 24, 0);
            let _ = wr_u32(&mut prom_req, 104 + 28, 11);
            let mut gops = GoldenOrderOps {
                golden_tries: 0,
                golden_recs: 0,
                golden_aborts: 0,
                last_abort_fw_vis: false,
                try_action: GoldenPromoteAction::EmulatedOk,
                inst_base: 0x0005_0000,
                replied_res: 0,
            };
            mdev_handle_rpc_v2(
                &cfg,
                &mut gops,
                &mut insts,
                RPC_FN_GSP_RM_CONTROL,
                13,
                &prom_req,
                &mut tx,
                &mut rsp,
            );
            assert_eq!(
                gops.golden_tries, 0,
                "golden replay MUST NOT run before destination validation"
            );
            assert_ne!(gops.replied_res, 0);

            // 5. Astra R3 #11: duplicate bid=10 in first-capture PROMOTE_CTX MUST be rejected
            //    BEFORE allocating or recording any PF capture buffer (preventing DMA UAF)!
            let mut dup_req = [0u8; 72 + 96];
            let _ = wr_u32(&mut dup_req, 0, 0x0001_0001);
            let _ = wr_u32(&mut dup_req, 4, 0x0002_0001);
            let _ = wr_u32(&mut dup_req, 8, 0x2080_012b);
            let _ = wr_u32(&mut dup_req, 24 + 16, 0xbaba_0045);
            let _ = wr_u32(&mut dup_req, 24 + 40, 3);
            for (idx, &(gpa, bid)) in [(0x10000u64, 10u32), (0x20000u64, 10u32), (0x30000u64, 11u32)].iter().enumerate() {
                let o = 72 + idx * 32;
                let _ = wr_u64(&mut dup_req, o, gpa);
                let _ = wr_u64(&mut dup_req, o + 16, 0x1000);
                let _ = wr_u32(&mut dup_req, o + 24, 1); // SYS
                let _ = wr_u32(&mut dup_req, o + 28, bid);
            }
            let mut dops = GoldenOrderOps {
                golden_tries: 0,
                golden_recs: 0,
                golden_aborts: 0,
                last_abort_fw_vis: false,
                try_action: GoldenPromoteAction::ProceedForward,
                inst_base: 0x0009_0000,
                replied_res: 0,
            };
            mdev_handle_rpc_v2(&cfg, &mut dops, &mut insts, RPC_FN_GSP_RM_CONTROL, 14, &dup_req, &mut tx, &mut rsp);
            assert_eq!(dops.golden_tries, 0);
            assert_eq!(dops.golden_recs, 0);
            assert_ne!(dops.replied_res, 0);

            // 6. Astra R3 #11: valid first-capture PROMOTE_CTX whose host_raw_rpc returns None
            //    (ambiguous transport failure) MUST invoke ctrl_golden_promote_abort(true) so
            //    firmware-visible buffers are quarantined rather than freed!
            let mut cap_req = [0u8; 72 + 64];
            let _ = wr_u32(&mut cap_req, 0, 0x0001_0001);
            let _ = wr_u32(&mut cap_req, 4, 0x0002_0001);
            let _ = wr_u32(&mut cap_req, 8, 0x2080_012b);
            let _ = wr_u32(&mut cap_req, 24 + 16, 0xbaba_0045);
            let _ = wr_u32(&mut cap_req, 24 + 40, 2);
            let _ = wr_u64(&mut cap_req, 72, 0x10000);
            let _ = wr_u64(&mut cap_req, 72 + 16, 0x1000);
            let _ = wr_u32(&mut cap_req, 72 + 24, 1);
            let _ = wr_u32(&mut cap_req, 72 + 28, 10);
            let _ = wr_u64(&mut cap_req, 104, 0x20000);
            let _ = wr_u64(&mut cap_req, 104 + 16, 0x1000);
            let _ = wr_u32(&mut cap_req, 104 + 24, 1);
            let _ = wr_u32(&mut cap_req, 104 + 28, 11);
            let mut cops = GoldenOrderOps {
                golden_tries: 0,
                golden_recs: 0,
                golden_aborts: 0,
                last_abort_fw_vis: false,
                try_action: GoldenPromoteAction::ProceedForward,
                inst_base: 0x0009_0000,
                replied_res: 0,
            };
            mdev_handle_rpc_v2(&cfg, &mut cops, &mut insts, RPC_FN_GSP_RM_CONTROL, 15, &cap_req, &mut tx, &mut rsp);
            assert_eq!(cops.golden_recs, 2);
            assert_eq!(cops.golden_aborts, 1);
            assert!(cops.last_abort_fw_vis, "ambiguous transport failure must mark golden buffers firmware-visible/quarantined");
        }

        // 7. Astra R8 #4 & #10: failed RPC 47 unload must post NV_ERR_GENERIC, and
        //    malformed short success channel ALLOC (< 328B) must post NV_ERR_GENERIC
        //    instead of forwarding success without committing channel ownership!
        {
            struct R8Ops {
                unload_ok: bool,
                replied_res: u32,
                replied_inner: u32,
                replied_desc0_addr: u64,
                chan_commits: u32,
                host_rpc_calls: u32,
                rsp_len: usize,
                outer_res: u32,
                inner_status: u32,
            }
            impl RpcMedOps for R8Ops {
                fn post_reply(&mut self, _: u32, res: u32, _: u32, payload: &[u8]) {
                    self.replied_res = res;
                    self.replied_inner = rd_u32(payload, 16).unwrap_or(0);
                    self.replied_desc0_addr = rd_u64(payload, 32 + 40).unwrap_or(0);
                }
                fn host_raw_rpc(&mut self, _: u32, tx: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
                    self.host_rpc_calls += 1;
                    let n = self.rsp_len.min(rsp.len());
                    if let Some(s) = rsp.get_mut(..n) {
                        s.fill(0);
                        // Simulate firmware echoing translated tx bytes (including host-translated desc0!)
                        let cp = n.min(tx.len());
                        if let (Some(dst), Some(src)) = (s.get_mut(..cp), tx.get(..cp)) {
                            copy_bytes(dst, src);
                        }
                    }
                    if n >= 20 {
                        let _ = wr_u32(rsp, 16, self.inner_status);
                    }
                    Some((self.outer_res, n))
                }
                fn copy_static_info_snapshot(&mut self, _: &mut [u8]) -> Option<usize> { None }
                fn remap_handle_in(&mut self, g: u32) -> Option<u32> { Some(g) }
                fn is_internal_handle(&mut self, _: u32) -> bool { false }
                fn pin_gpa(&mut self, g: u64) -> Option<u64> { Some(0x8000_0000 + g) }
                fn pin_contig_or_dma(&mut self, g: u64, _: u64) -> Option<u64> { Some(0x8000_0000 + g) }
                fn snapshot_insts(&mut self, _: &mut [u64]) -> usize { 0 }
                fn on_update_bar_pde(&mut self, _: u32, _: u64, _: u64) {}
                fn on_unload_guest(&mut self) -> bool { self.unload_ok }
                fn alloc_root_has_slot(&mut self) -> bool { true }
                fn alloc_root_commit(&mut self, _: u32, _: u32, _: u32) -> bool { true }
                fn alloc_chan_has_slot(&mut self) -> bool { true }
                fn alloc_chan_commit(&mut self, _: &ChanAllocCommit) { self.chan_commits += 1; }
                fn alloc_tsg_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
                fn alloc_engine_pre(&mut self, _: u32, _: u32, _: u32, _: u32) -> EnginePreAction { EnginePreAction::Forward }
                fn alloc_engine_post(&mut self, _: u32, _: u32, _: u32, _: u32) {}
                fn ctrl_singleton_acquire(&mut self, _: u32) -> SingletonClaim { SingletonClaim::FailBusy }
                fn ctrl_singleton_finish(&mut self, _: u32, _: bool, _: u32) {}
                fn ctrl_vas_copy_reserved_pdes(&mut self, _: u64, _: &mut [VasReserveLevel]) -> bool { false }
                fn ctrl_golden_promote_try(&mut self, _: u32, _: &[PromoteEntryMeta]) -> GoldenPromoteAction { GoldenPromoteAction::ProceedForward }
                fn ctrl_golden_promote_record(&mut self, _: u16, _: bool, _: u64, _: u64, _: u64) -> Option<u64> { None }
                fn ctrl_golden_promote_abort(&mut self, _: bool) {}
                fn ctrl_sync_vas(&mut self, _: bool) {}
                fn ctrl_query_unbound_tokens(&mut self) {}
                fn ctrl_bind_work_token(&mut self, _: u32, _: u32, t: u32) -> Option<u32> { Some(t) }
                fn free_check_emul_golden(&mut self, _: u32, _: u32) -> bool { false }
                fn free_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
                fn set_pd_prepare_and_mirror(&mut self, _: u32, _: u32, _: u64, _: bool) -> Option<(i32, u64)> { None }
                fn set_pd_commit(&mut self, _: i32, _: u32, _: u32, _: u32, _: u64, _: bool, _: u64) {}
                fn unset_pd_commit(&mut self, _: u32, _: u32) {}
            }
            let mut ch_tx = [0u8; 512];
            let mut ch_rsp = [0u8; 512];
            let mut uops = R8Ops { unload_ok: false, replied_res: 0, replied_inner: 0, replied_desc0_addr: 0, chan_commits: 0, host_rpc_calls: 0, rsp_len: 0, outer_res: 0, inner_status: 0 };
            let req47 = [0u8; 32];
            mdev_handle_rpc_v2(&cfg, &mut uops, &mut insts, RPC_FN_UNLOAD_GUEST, 20, &req47, &mut ch_tx, &mut ch_rsp);
            assert_eq!(uops.replied_res, NV_ERR_GENERIC, "failed RPC 47 unload must return NV_ERR_GENERIC");

            let mut ch_req = [0u8; 32 + 296];
            let _ = wr_u32(&mut ch_req, 0, 0x0001_0001);
            let _ = wr_u32(&mut ch_req, 4, 0x0002_0001);
            let _ = wr_u32(&mut ch_req, 8, 0x0003_0001);
            let _ = wr_u32(&mut ch_req, 12, 0xc56f);
            let _ = wr_u32(&mut ch_req, 20, 296);
            // Populate desc0 (inst_base) as SYSMEM gpa=0x4000, size=0x1000 so host translates to 0x8000_4000!
            let _ = wr_u64(&mut ch_req, 32 + 40, 0x4000);
            let _ = wr_u64(&mut ch_req, 32 + 48, 0x1000);
            let _ = wr_u32(&mut ch_req, 32 + 56, 1);

            // Cover lengths 0, 19, 20 (ok), 64, 327 -> all MUST reach host_raw_rpc and reject with NV_ERR_GENERIC + 0 commits (Astra R9 #10).
            for &bad_len in &[0usize, 19, 20, 64, 327] {
                let mut chops = R8Ops { unload_ok: true, replied_res: 0, replied_inner: 0, replied_desc0_addr: 0, chan_commits: 0, host_rpc_calls: 0, rsp_len: bad_len, outer_res: 0, inner_status: 0 };
                mdev_handle_rpc_v2(&cfg, &mut chops, &mut insts, RPC_FN_GSP_RM_ALLOC, 21, &ch_req, &mut ch_tx, &mut ch_rsp);
                assert_eq!(chops.host_rpc_calls, 1, "short channel ALLOC len={bad_len} must reach host_raw_rpc");
                assert_eq!(chops.chan_commits, 0);
                assert_eq!(chops.replied_res, NV_ERR_GENERIC, "short channel ALLOC len={bad_len} must reject");
                assert_eq!(chops.replied_desc0_addr, 0x4000, "must never leak host-translated desc0 on short rejection");
            }
            // Inner error (0x1f): preserves outer=0 / inner=0x1f with 0 commits AND original guest desc0=0x4000 (no host DMA leak!).
            let mut rej_ops = R8Ops { unload_ok: true, replied_res: 99, replied_inner: 0, replied_desc0_addr: 0, chan_commits: 0, host_rpc_calls: 0, rsp_len: 328, outer_res: 0, inner_status: 0x1f };
            mdev_handle_rpc_v2(&cfg, &mut rej_ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 22, &ch_req, &mut ch_tx, &mut ch_rsp);
            assert_eq!(rej_ops.host_rpc_calls, 1);
            assert_eq!(rej_ops.chan_commits, 0);
            assert_eq!(rej_ops.replied_res, 0);
            assert_eq!(rej_ops.replied_inner, 0x1f);
            assert_eq!(rej_ops.replied_desc0_addr, 0x4000, "inner error must not leak host-translated desc0");
            // Outer error (0x1f): preserves outer=0x1f with 0 commits AND original guest desc0=0x4000 (no host DMA leak!).
            let mut outer_ops = R8Ops { unload_ok: true, replied_res: 99, replied_inner: 0, replied_desc0_addr: 0, chan_commits: 0, host_rpc_calls: 0, rsp_len: 328, outer_res: 0x1f, inner_status: 0x1f };
            mdev_handle_rpc_v2(&cfg, &mut outer_ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 23, &ch_req, &mut ch_tx, &mut ch_rsp);
            assert_eq!(outer_ops.host_rpc_calls, 1);
            assert_eq!(outer_ops.chan_commits, 0);
            assert_eq!(outer_ops.replied_res, 0x1f);
            assert_eq!(outer_ops.replied_desc0_addr, 0x4000, "outer error must not leak host-translated desc0");
            // Length 328 with inner=0: commits cleanly and forwards success with restored guest desc0=0x4000!
            let mut ok_ops = R8Ops { unload_ok: true, replied_res: 99, replied_inner: 0, replied_desc0_addr: 0, chan_commits: 0, host_rpc_calls: 0, rsp_len: 328, outer_res: 0, inner_status: 0 };
            mdev_handle_rpc_v2(&cfg, &mut ok_ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 24, &ch_req, &mut ch_tx, &mut ch_rsp);
            assert_eq!(ok_ops.host_rpc_calls, 1);
            assert_eq!(ok_ops.chan_commits, 1);
            assert_eq!(ok_ops.replied_res, 0);
            assert_eq!(ok_ops.replied_desc0_addr, 0x4000);
        }
    }

    #[test]
    fn channel_shadow_policy_and_ambiguous_retention() {
        struct ShOps {
            tx_flags: u32,
            tx_gp_off: u64,
            tx_gp_ent: u32,
            tx_userd_dma: u64,
            rsp_flags: u32,
            rsp_gp_off: u64,
            rsp_gp_ent: u32,
            replied_res: u32,
            prep_calls: u32,
            raw_calls: u32,
            abort_calls: u32,
            last_abort_def_rej: bool,
            commits: u32,
            last_commit_shadowed: bool,
            tsg_eng: u32,
            tsg_commits: u32,
            tsg_has_slot: bool,
            raw_mode: u8, // 0=ok, 1=SubmittedUnknown, 2=NeverSubmitted
            inner_st: u32,
            rsp_len: usize,
            shadow_chan_ho: u32,
            vas_cb_calls: u32,
            vas_cb_ok: bool,
        }
        impl ShOps {
            fn base() -> Self {
                Self {
                    tx_flags: 0,
                    tx_gp_off: 0,
                    tx_gp_ent: 0,
                    tx_userd_dma: 0,
                    rsp_flags: 0,
                    rsp_gp_off: 0,
                    rsp_gp_ent: 0,
                    replied_res: 99,
                    prep_calls: 0,
                    raw_calls: 0,
                    abort_calls: 0,
                    last_abort_def_rej: false,
                    commits: 0,
                    last_commit_shadowed: false,
                    tsg_eng: 0,
                    tsg_commits: 0,
                    tsg_has_slot: true,
                    raw_mode: 0,
                    inner_st: 0,
                    rsp_len: 328,
                    shadow_chan_ho: 0x3002,
                    vas_cb_calls: 0,
                    vas_cb_ok: false,
                }
            }
        }
        impl RpcMedOps for ShOps {
            fn post_reply(&mut self, _: u32, r: u32, _: u32, p: &[u8]) {
                self.replied_res = r;
                if p.len() >= 32 + 24 {
                    self.rsp_gp_off = rd_u64(p, 32 + 8).unwrap_or(0);
                    self.rsp_gp_ent = rd_u32(p, 32 + 16).unwrap_or(0);
                    self.rsp_flags = rd_u32(p, 32 + 20).unwrap_or(0);
                }
            }
            fn host_raw_rpc(&mut self, _: u32, tx: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
                self.raw_calls += 1;
                if tx.len() >= 32 + 192 {
                    self.tx_gp_off = rd_u64(tx, 32 + 8).unwrap_or(0);
                    self.tx_gp_ent = rd_u32(tx, 32 + 16).unwrap_or(0);
                    self.tx_flags = rd_u32(tx, 32 + 20).unwrap_or(0);
                    self.tx_userd_dma = rd_u64(tx, 32 + 168).unwrap_or(0);
                }
                if self.raw_mode != 0 {
                    return None;
                }
                let n = self.rsp_len.min(tx.len()).min(rsp.len());
                if let (Some(dst), Some(src)) = (rsp.get_mut(..n), tx.get(..n)) {
                    copy_bytes(dst, src);
                    if n >= 20 {
                        let _ = wr_u32(dst, 16, self.inner_st);
                    }
                }
                Some((0, n))
            }
            fn host_raw_rpc_ex(&mut self, fn_num: u32, tx: &[u8], rsp: &mut [u8]) -> RpcRawResult {
                if self.raw_mode == 2 {
                    return RpcRawResult::NeverSubmitted;
                }
                match self.host_raw_rpc(fn_num, tx, rsp) {
                    Some((res, len)) => RpcRawResult::Replied(res, len),
                    None => RpcRawResult::SubmittedUnknown,
                }
            }
            fn copy_static_info_snapshot(&mut self, _: &mut [u8]) -> Option<usize> { None }
            fn remap_handle_in(&mut self, g: u32) -> Option<u32> { Some(g) }
            fn is_internal_handle(&mut self, _: u32) -> bool { false }
            fn pin_gpa(&mut self, g: u64) -> Option<u64> { Some(0x8000_0000 + g) }
            fn pin_contig_or_dma(&mut self, g: u64, _: u64) -> Option<u64> { Some(0x8000_0000 + g) }
            fn snapshot_insts(&mut self, _: &mut [u64]) -> usize { 0 }
            fn on_update_bar_pde(&mut self, _: u32, _: u64, _: u64) {}
            fn on_unload_guest(&mut self) -> bool { true }
            fn alloc_root_has_slot(&mut self) -> bool { true }
            fn alloc_root_commit(&mut self, _: u32, _: u32, _: u32) -> bool { true }
            fn alloc_chan_has_slot(&mut self) -> bool { true }
            fn alloc_chan_prep_shadow(&mut self, _: u32, _: u64, _: bool, mthd_sz: u64) -> Option<ChanShadowPrep> {
                self.prep_calls += 1;
                let has_mthd = mthd_sz > 0 && mthd_sz <= 256 * 1024;
                Some(ChanShadowPrep {
                    shadow_hdl: 0xdead_beef,
                    gp_offset: 0x00ff_e000_0000,
                    gp_entries: 2048,
                    userd_dma: 0x9999_0000,
                    userd_size: 4096,
                    mthdbuf_dma: if has_mthd { 0x999a_0000 } else { 0 },
                    mthdbuf_size: if has_mthd { 256 * 1024 } else { 0 },
                    inst_dma: 0x999b_0000,
                    inst_size: 4096,
                    gpfifo_bytes: 2048 * 8,
                })
            }
            fn alloc_chan_abort_shadow(&mut self, hdl: u64, def_rej: bool) {
                assert_eq!(hdl, 0xdead_beef);
                self.abort_calls += 1;
                self.last_abort_def_rej = def_rej;
            }
            fn is_shadowed_chan(&mut self, _: u32, ho: u32) -> bool {
                ho == self.shadow_chan_ho
            }
            fn lookup_tsg_eng_type(&mut self, _: u32, hp: u32) -> u32 {
                if hp == 0x5c00_0039 { self.tsg_eng } else { 0 }
            }
            fn alloc_tsg_has_slot(&mut self) -> bool {
                self.tsg_has_slot
            }
            fn alloc_chan_commit(&mut self, info: &ChanAllocCommit) {
                self.commits += 1;
                self.last_commit_shadowed = info.is_shadowed;
                assert_eq!(info.gp_offset, 0x1200_64000);
                assert_eq!(info.gp_entries, 4096);
            }
            fn alloc_tsg_commit(&mut self, _: u32, _: u32, _: u32, eng_type: u32) {
                self.tsg_eng = eng_type;
                self.tsg_commits += 1;
            }
            fn alloc_engine_pre(&mut self, _: u32, _: u32, _: u32, _: u32) -> EnginePreAction { EnginePreAction::Forward }
            fn alloc_engine_post(&mut self, _: u32, _: u32, _: u32, _: u32) {}
            fn ctrl_singleton_acquire(&mut self, _: u32) -> SingletonClaim { SingletonClaim::FailBusy }
            fn ctrl_singleton_finish(&mut self, _: u32, _: bool, _: u32) {}
            fn ctrl_vas_copy_reserved_pdes(&mut self, _: u64, lvls: &mut [VasReserveLevel]) -> bool {
                self.vas_cb_calls += 1;
                if !self.vas_cb_ok {
                    return false;
                }
                for (idx, l) in lvls.iter_mut().enumerate() {
                    let idx_u64 = u64::try_from(idx).unwrap_or(0);
                    l.pa = 0x9000_0000u64.saturating_add(idx_u64.saturating_mul(0x1000u64));
                    l.ap = 4;
                }
                true
            }
            fn ctrl_golden_promote_try(&mut self, _: u32, _: &[PromoteEntryMeta]) -> GoldenPromoteAction { GoldenPromoteAction::ProceedForward }
            fn ctrl_golden_promote_record(&mut self, _: u16, _: bool, _: u64, _: u64, _: u64) -> Option<u64> { None }
            fn ctrl_golden_promote_abort(&mut self, _: bool) {}
            fn ctrl_sync_vas(&mut self, _: bool) {}
            fn ctrl_query_unbound_tokens(&mut self) {}
            fn ctrl_bind_work_token(&mut self, _: u32, _: u32, t: u32) -> Option<u32> { Some(t) }
            fn free_check_emul_golden(&mut self, _: u32, _: u32) -> bool { false }
            fn free_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
            fn set_pd_prepare_and_mirror(&mut self, _: u32, _: u32, _: u64, _: bool) -> Option<(i32, u64)> { None }
            fn set_pd_commit(&mut self, _: i32, _: u32, _: u32, _: u32, _: u64, _: bool, _: u64) {}
            fn unset_pd_commit(&mut self, _: u32, _: u32) {}
        }

        let cfg = RpcVmCfg {
            profile: SupportedProfile::Ga102Rtx3090,
            vm_id: 1,
            handle_prefix: 0xc1a1_0000,
            slice: VramSlice { base: 0x1000_0000, size: 0x4000_0000 },
            guest_bar1_bytes: 256 << 20,
            has_rusd: false,
            rusd_dma: 0,
        };
        let mut insts = [0u64; RPC_MAX_CHAN_INSTS];
        let mut tx = [0u8; 512];
        let mut rsp = [0u8; 512];

        // 1. Unshadowed COPY1 (eng=0xc) forces DENY_PHYSICAL_MODE_CE | DENY_AUTH_LEVEL_PRIV.
        let mut req = [0u8; 32 + 296];
        let _ = wr_u32(&mut req, 0, 0x1001);
        let _ = wr_u32(&mut req, 4, 0x2001);
        let _ = wr_u32(&mut req, 8, 0x3001);
        let _ = wr_u32(&mut req, 12, 0xc56f);
        let _ = wr_u64(&mut req, 32 + 8, 0x1200_64000);
        let _ = wr_u32(&mut req, 32 + 16, 4096);
        let _ = wr_u32(&mut req, 32 + 20, 0x0020_0120);
        let _ = wr_u32(&mut req, 32 + 128, 0x0c); // COPY1 -> unshadowed
        let mut ops = ShOps::base();
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 1, &req, &mut tx, &mut rsp);
        assert_eq!(ops.tx_flags & 0x0040_0080, 0x0040_0080);
        assert_eq!(ops.rsp_flags, 0x0020_0120);
        assert!(!ops.last_commit_shadowed);

        // 2. Shadowed COPY0 (eng=0xb): substitutes host GPFIFO/USERD, remaps VM UPG bank, restores guest fields on reply.
        let mut cfg_vm2 = cfg;
        cfg_vm2.vm_id = 2;
        let _ = wr_u32(&mut req, 8, 0x3002);
        let _ = wr_u32(&mut req, 32 + 128, 0x0b); // COPY0 -> shadowed
        let mut ops2 = ShOps::base();
        mdev_handle_rpc_v2(&cfg_vm2, &mut ops2, &mut insts, RPC_FN_GSP_RM_ALLOC, 2, &req, &mut tx, &mut rsp);
        assert_eq!(ops2.tx_gp_off, 0x00ff_e000_0000);
        assert_eq!(ops2.tx_gp_ent, 2048);
        assert_eq!(ops2.tx_userd_dma, 0x9999_0000);
        // VM 2 remaps upg 0 -> 16 (0x10 << 12 = 0x10000), preserving ChID bank isolation!
        assert_eq!(ops2.tx_flags, 0x0021_0120);
        assert_eq!(ops2.rsp_gp_off, 0x1200_64000);
        assert_eq!(ops2.rsp_gp_ent, 4096);
        assert_eq!(ops2.rsp_flags, 0x0020_0120);
        assert!(ops2.last_commit_shadowed);
        assert_eq!(ops2.abort_calls, 0);

        // 3. Definite firmware rejection frees shadow immediately (definitely_rejected=true).
        let mut ops3 = ShOps { inner_st: 0x1f, ..ShOps::base() };
        mdev_handle_rpc_v2(&cfg, &mut ops3, &mut insts, RPC_FN_GSP_RM_ALLOC, 3, &req, &mut tx, &mut rsp);
        assert_eq!(ops3.abort_calls, 1);
        assert!(ops3.last_abort_def_rej);

        // 4a. Ambiguous transport failure retains shadow (definitely_rejected=false).
        let mut ops4 = ShOps { raw_mode: 1, last_abort_def_rej: true, ..ShOps::base() };
        mdev_handle_rpc_v2(&cfg, &mut ops4, &mut insts, RPC_FN_GSP_RM_ALLOC, 4, &req, &mut tx, &mut rsp);
        assert_eq!(ops4.abort_calls, 1);
        assert!(!ops4.last_abort_def_rej);

        // 4b. Pre-submit cancellation (NeverSubmitted) frees shadow immediately with ZERO ambiguity!
        let mut ops4b = ShOps { raw_mode: 2, ..ShOps::base() };
        mdev_handle_rpc_v2(&cfg, &mut ops4b, &mut insts, RPC_FN_GSP_RM_ALLOC, 4, &req, &mut tx, &mut rsp);
        assert_eq!(ops4b.abort_calls, 1);
        assert!(ops4b.last_abort_def_rej);
        assert_eq!(ops4b.raw_calls, 0);

        // 5. Default-deny child allocation on shadowed channel 0x3002 (BEFORE class dispatch!):
        //    Device (0x0080), ReturnClient (0xc574), Channel (0xc56f), Tsg (0xa06c), EngineGr (0xc797),
        //    and unknown class (0xbeef) MUST all reject with ZERO shadow preps and ZERO firmware calls!
        for &(cls, expect_ok) in &[
            (0x0080u32, false), // Device
            (0xc574u32, false), // ReturnClient
            (0xc56fu32, false), // Channel (nested under shadowed chan!)
            (0xa06cu32, false), // Tsg
            (0xc797u32, false), // EngineGr
            (0xbeefu32, false), // Other
            (0xc6b5u32, true),  // EngineCe
            (0x0079u32, true),  // Event
            (0x5080u32, true),  // Mediated NV50_DEFERRED_API
            (0xc076u32, true),  // Linux UVM init GP100_UVM_SW
        ] {
            let mut eng_req = req;
            let _ = wr_u32(&mut eng_req, 0, 0x1001);
            let _ = wr_u32(&mut eng_req, 4, 0x3002); // parent = shadowed COPY0 channel!
            let _ = wr_u32(&mut eng_req, 8, 0x4001);
            let _ = wr_u32(&mut eng_req, 12, cls);
            let mut ops5 = ShOps { rsp_len: 64, ..ShOps::base() };
            mdev_handle_rpc_v2(&cfg, &mut ops5, &mut insts, RPC_FN_GSP_RM_ALLOC, 5, &eng_req, &mut tx, &mut rsp);
            if expect_ok {
                assert_eq!(ops5.replied_res, 0, "class 0x{cls:x} should be allowed on shadowed chan");
                assert_eq!(ops5.raw_calls, 1);
            } else {
                assert_eq!(ops5.replied_res, NV_ERR_GENERIC, "class 0x{cls:x} MUST be rejected on shadowed chan");
                assert_eq!(ops5.prep_calls, 0, "denied class 0x{cls:x} must do ZERO shadow preps");
                assert_eq!(ops5.raw_calls, 0, "denied class 0x{cls:x} must issue ZERO firmware calls");
            }
        }

        // 5b. Unsupported GPFIFO channel classes (0xc76f, 0xc86f, 0xb06f) under an ORDINARY parent
        //     MUST be explicitly denied with ZERO shadow preps and ZERO firmware calls!
        for &bad_chan_cls in &[0xc76fu32, 0xc86fu32, 0xc96fu32, 0xb06fu32] {
            let mut bad_ch_req = req;
            let _ = wr_u32(&mut bad_ch_req, 4, 0x2001); // ordinary parent
            let _ = wr_u32(&mut bad_ch_req, 12, bad_chan_cls);
            let mut ops5b = ShOps::base();
            mdev_handle_rpc_v2(&cfg, &mut ops5b, &mut insts, RPC_FN_GSP_RM_ALLOC, 5, &bad_ch_req, &mut tx, &mut rsp);
            assert_eq!(ops5b.replied_res, NV_ERR_GENERIC, "unsupported channel 0x{bad_chan_cls:x} must reject");
            assert_eq!(ops5b.prep_calls, 0);
            assert_eq!(ops5b.raw_calls, 0);
        }

        // 6. Over-capacity shadowed channel descriptors (instanceMem > 4 KiB, userdMem > 4 KiB,
        //    methodBuf > 256 KiB) MUST abort shadow immediately and reject with ZERO firmware calls!
        for &(desc_off, bad_sz) in &[(144usize, 8192u64), (168usize, 8192u64), (216usize, 512 * 1024u64)] {
            let mut bad_req = req;
            let _ = wr_u64(&mut bad_req, 32 + desc_off, 0x1000_0000);
            let _ = wr_u64(&mut bad_req, 32 + desc_off + 8, bad_sz);
            let _ = wr_u32(&mut bad_req, 32 + desc_off + 16, 1); // SYSMEM
            let mut ops6 = ShOps::base();
            mdev_handle_rpc_v2(&cfg, &mut ops6, &mut insts, RPC_FN_GSP_RM_ALLOC, 6, &bad_req, &mut tx, &mut rsp);
            assert_eq!(ops6.replied_res, NV_ERR_GENERIC, "over-capacity desc @{desc_off} sz={bad_sz} must reject");
            assert_eq!(rd_u32(&rsp, 16), Some(NV_ERR_GENERIC), "inner status must also be stamped on desc reject");
            assert_eq!(ops6.raw_calls, 0, "over-capacity desc @{desc_off} must issue ZERO firmware calls");
            assert_eq!(ops6.abort_calls, 1);
            assert!(ops6.last_abort_def_rej);
        }

        // 7. COPY_SERVER_RESERVED_PDES (0x90f1_0106) rejects shadow-hole overlaps,
        //    endpoints >= (1 << 49), high-bit apertures, skipped levels, oversized
        //    descriptors, and unaligned VA ranges with ZERO callback/firmware calls
        //    and stamped inner status (Astra PR #4 R3 #8 & R5 #4)!
        {
            let mk_vas_req = |page_sz: u64, va_lo: u64, va_hi: u64, lvls: &[(u64, u64, u32, u8)]| -> [u8; 256] {
                let mut r = [0u8; 256];
                let _ = wr_u32(&mut r, 0, 0x1001);
                let _ = wr_u32(&mut r, 4, 0x2001);
                let _ = wr_u32(&mut r, 8, 0x90f1_0106);
                let _ = wr_u32(&mut r, 16, 184);
                let _ = wr_u64(&mut r, 24 + 8, page_sz);
                let _ = wr_u64(&mut r, 24 + 16, va_lo);
                let _ = wr_u64(&mut r, 24 + 24, va_hi);
                let _ = wr_u32(&mut r, 24 + 32, u32::try_from(lvls.len()).unwrap_or(0));
                for (i, &(pa, sz, ap, ps)) in lvls.iter().enumerate() {
                    let off = 64usize.saturating_add(i.saturating_mul(24));
                    let _ = wr_u64(&mut r, off, pa);
                    let _ = wr_u64(&mut r, off.saturating_add(8), sz);
                    let _ = wr_u32(&mut r, off.saturating_add(16), ap);
                    if let Some(slot) = r.get_mut(off.saturating_add(20)) {
                        *slot = ps;
                    }
                }
                r
            };

            let bad_cases: [(&str, [u8; 256]); 10] = [
                ("shadow hole", mk_vas_req(0x20_0000, 0x00ff_e000_0000, 0x00ff_e01f_ffff, &[(0x1000, 32, 4, 47)])),
                ("lo >= 49b", mk_vas_req(0x1000, 1u64 << 49, (1u64 << 49) + 0xfff, &[(0x1000, 32, 4, 47)])),
                ("hi >= 49b", mk_vas_req(0x1000, 0x0001_0000_0000, 1u64 << 49, &[(0x1000, 32, 4, 47)])),
                ("unaligned va_lo", mk_vas_req(0x20_0000, 0x1000, 0x001f_ffff, &[(0x1000, 32, 4, 47)])),
                ("high-bit aperture", mk_vas_req(0x20_0000, 0x0020_0000, 0x003f_ffff, &[(0x1000, 32, 0x0001_0004, 47)])),
                ("skipped level 47->29", mk_vas_req(0x20_0000, 0x0020_0000, 0x003f_ffff, &[(0x1000, 32, 4, 47), (0x2000, 4096, 4, 29)])),
                ("oversized level > 4096", mk_vas_req(0x20_0000, 0x0020_0000, 0x003f_ffff, &[(0x1000, 8192, 4, 47)])),
                ("non-canonical empty range", mk_vas_req(0x1000, 2, 0, &[(0x0, 4096, 1, 29)])),
                ("sys pa=0", mk_vas_req(0x1000, 1, 0, &[(0x0, 4096, 4, 29)])),
                ("vid pa out of slice", mk_vas_req(0x1000, 1, 0, &[(cfg.slice.size, 4096, 1, 29)])),
            ];
            for (name, ctrl_req) in bad_cases {
                let mut ops7 = ShOps { vas_cb_ok: true, ..ShOps::base() };
                mdev_handle_rpc_v2(&cfg, &mut ops7, &mut insts, RPC_FN_GSP_RM_CONTROL, 7, &ctrl_req, &mut tx, &mut rsp);
                assert_eq!(ops7.replied_res, NV_ERR_GENERIC, "0x90f1_0106 {name} must reject");
                assert_eq!(rd_u32(&rsp, 12), Some(NV_ERR_GENERIC), "inner CONTROL status must be stamped for {name}");
                assert_eq!(ops7.vas_cb_calls, 0, "{name} must NOT invoke mirror callback");
                assert_eq!(ops7.raw_calls, 0, "{name} must issue ZERO firmware calls");
            }

            // Valid strictly-adjacent 47->38->29->21 descriptor succeeds, bounds wire size <= 4096,
            // and restores original guest PA/size/aperture in the reply!
            let good_req = mk_vas_req(
                0x20_0000,
                0x0020_0000,
                0x003f_ffff,
                &[
                    (0x1000, 32, 4, 47),
                    (0x2000, 4096, 4, 38),
                    (0x3000, 4096, 1, 29),
                    (0x4000, 4096, 5, 21),
                ],
            );
            let mut ops7_ok = ShOps { rsp_len: 256, vas_cb_ok: true, ..ShOps::base() };
            mdev_handle_rpc_v2(&cfg, &mut ops7_ok, &mut insts, RPC_FN_GSP_RM_CONTROL, 8, &good_req, &mut tx, &mut rsp);
            assert_eq!(ops7_ok.replied_res, 0);
            assert_eq!(ops7_ok.vas_cb_calls, 1);
            assert_eq!(ops7_ok.raw_calls, 1);
            // Wire buffer sent host mirror addresses and bounded sizes <= 4096:
            assert_eq!(rd_u64(&tx, 64), Some(0x9000_0000));
            assert_eq!(rd_u64(&tx, 64 + 8), Some(32));
            assert_eq!(rd_u64(&tx, 64 + 24 + 8), Some(4096));
            // Guest reply restored original guest PAs, sizes, and apertures:
            assert_eq!(rd_u64(&rsp, 64), Some(0x1000));
            assert_eq!(rd_u64(&rsp, 64 + 8), Some(32));
            assert_eq!(rd_u32(&rsp, 64 + 16), Some(4));
            assert_eq!(rd_u64(&rsp, 64 + 72), Some(0x4000));
            assert_eq!(rd_u32(&rsp, 64 + 72 + 16), Some(5));

            // Windows WDDM 572.83 canonical empty-range PDE update (`lo=1, hi=0`, `ap=1`, `pa=0` in slice):
            let wddm_req = mk_vas_req(0x1000, 1, 0, &[(0x0, 4096, 1, 29)]);
            let mut ops7_wddm = ShOps { rsp_len: 256, vas_cb_ok: true, ..ShOps::base() };
            mdev_handle_rpc_v2(&cfg, &mut ops7_wddm, &mut insts, RPC_FN_GSP_RM_CONTROL, 9, &wddm_req, &mut tx, &mut rsp);
            assert_eq!(ops7_wddm.replied_res, 0);
            assert_eq!(ops7_wddm.vas_cb_calls, 1);
            assert_eq!(ops7_wddm.raw_calls, 1);
            assert_eq!(rd_u64(&tx, 64), Some(0x9000_0000));
            assert_eq!(rd_u64(&rsp, 64), Some(0x0));
            assert_eq!(rd_u32(&rsp, 64 + 16), Some(1));
        }

        // 8. KEPLER_CHANNEL_GROUP_A (0xa06c) extracts NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.engineType (+12)
        //    so child channels inherit COPY4/COPY5 engine type on GB202 per-runlist ChRAM,
        //    AND a child channel with engineType==0 under a CE parent TSG inherits the CE engine
        //    BEFORE shadow allocation so it takes the shadowed physical-CE path cleanly.
        {
            let mut tsg_req = [0u8; 64];
            let _ = wr_u32(&mut tsg_req, 0, 0xc1d0_0001);
            let _ = wr_u32(&mut tsg_req, 4, 0x0000_000a);
            let _ = wr_u32(&mut tsg_req, 8, 0x5c00_0039);
            let _ = wr_u32(&mut tsg_req, 12, 0xa06c); // KEPLER_CHANNEL_GROUP_A
            let _ = wr_u32(&mut tsg_req, 32 + 12, 0x0d); // NV2080_ENGINE_TYPE_COPY4
            let mut tops = ShOps { rsp_len: 64, ..ShOps::base() };
            let mut gb_cfg = cfg;
            gb_cfg.profile = SupportedProfile::Gb202Rtx5090;
            mdev_handle_rpc_v2(&gb_cfg, &mut tops, &mut insts, RPC_FN_GSP_RM_ALLOC, 10, &tsg_req, &mut tx, &mut rsp);
            assert_eq!(tops.tsg_commits, 1);
            assert_eq!(tops.tsg_eng, 0x0d);

            // Child channel (BLACKWELL_CHANNEL_GPFIFO_A = 0xc96f) under TSG 0x5c00_0039 with
            // engineType==0 and DENY_PHYSICAL_MODE_CE==0 MUST inherit COPY4 and shadow!
            let mut inh_req = [0u8; 32 + 296];
            let _ = wr_u32(&mut inh_req, 0, 0xc1d0_0001);
            let _ = wr_u32(&mut inh_req, 4, 0x5c00_0039); // parent TSG
            let _ = wr_u32(&mut inh_req, 8, 0x5c00_003a);
            let _ = wr_u32(&mut inh_req, 12, 0xc96f); // BLACKWELL_CHANNEL_GPFIFO_A
            let _ = wr_u64(&mut inh_req, 32 + 8, 0x1200_64000);
            let _ = wr_u32(&mut inh_req, 32 + 16, 4096);
            let _ = wr_u32(&mut inh_req, 32 + 20, 0x0020_0520); // bit 7 = 0 (phys-CE permitted)
            let _ = wr_u32(&mut inh_req, 32 + 128, 0); // engineType == 0 (inherit from TSG!)
            let _ = wr_u64(&mut inh_req, 32 + 144, 0x10_0000);
            let _ = wr_u64(&mut inh_req, 32 + 152, 0x1000);
            let _ = wr_u32(&mut inh_req, 32 + 160, 0);
            let _ = wr_u64(&mut inh_req, 32 + 168, 0x20_0000);
            let _ = wr_u64(&mut inh_req, 32 + 176, 0x200);
            let _ = wr_u32(&mut inh_req, 32 + 184, 0);
            let mut inh_ops = ShOps { tsg_eng: 0x0d, ..ShOps::base() };
            mdev_handle_rpc_v2(&gb_cfg, &mut inh_ops, &mut insts, RPC_FN_GSP_RM_ALLOC, 11, &inh_req, &mut tx, &mut rsp);
            assert_eq!(inh_ops.replied_res, 0);
            assert_eq!(inh_ops.prep_calls, 1, "TSG-inherited CE channel must prepare shadow");
            assert_eq!(inh_ops.commits, 1);
            assert!(inh_ops.last_commit_shadowed, "TSG-inherited CE channel must commit shadowed");
            assert_eq!(inh_ops.tx_flags & (1u32 << 7), 0, "shadowed CE channel keeps phys-CE enabled");

            // Full TSG tracking table MUST reject 0xa06c before forwarding to firmware,
            // stamping BOTH outer RPC result and inner RM status at offset 16.
            let mut full_tops = ShOps { rsp_len: 64, tsg_has_slot: false, ..ShOps::base() };
            mdev_handle_rpc_v2(&gb_cfg, &mut full_tops, &mut insts, RPC_FN_GSP_RM_ALLOC, 12, &tsg_req, &mut tx, &mut rsp);
            assert_eq!(full_tops.replied_res, NV_ERR_GENERIC);
            assert_eq!(rd_u32(&rsp, 16), Some(NV_ERR_GENERIC), "inner RM status at +16 must also be NV_ERR_GENERIC");
            assert_eq!(full_tops.raw_calls, 0, "full TSG table must fail closed with zero firmware calls");
            assert_eq!(full_tops.tsg_commits, 0);
        }

        // 9. Work-submit-token query (0xc36f0108) must NOT bind on outer rpc_res != 0
        //    even if inner status == 0, and must fail closed on a truncated < 28 B success reply.
        {
            struct TokCtrlOps {
                rpc_res: u32,
                rsp_len: usize,
                bind_calls: u32,
                replied_res: u32,
                replied_inner: u32,
            }
            impl RpcMedOps for TokCtrlOps {
                fn post_reply(&mut self, _: u32, res: u32, _: u32, payload: &[u8]) {
                    self.replied_res = res;
                    self.replied_inner = rd_u32(payload, 12).unwrap_or(0xdead);
                }
                fn host_raw_rpc(&mut self, _: u32, _: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
                    let n = self.rsp_len.min(rsp.len());
                    for b in rsp.iter_mut().take(n) {
                        *b = 0;
                    }
                    if n >= 28 {
                        let _ = wr_u32(rsp, 24, 0x4000_0007);
                    }
                    Some((self.rpc_res, n))
                }
                fn copy_static_info_snapshot(&mut self, _: &mut [u8]) -> Option<usize> { None }
                fn remap_handle_in(&mut self, gh: u32) -> Option<u32> { Some(gh) }
                fn is_internal_handle(&mut self, _: u32) -> bool { false }
                fn pin_gpa(&mut self, _: u64) -> Option<u64> { None }
                fn pin_contig_or_dma(&mut self, _: u64, _: u64) -> Option<u64> { None }
                fn snapshot_insts(&mut self, _: &mut [u64]) -> usize { 0 }
                fn on_update_bar_pde(&mut self, _: u32, _: u64, _: u64) {}
                fn on_unload_guest(&mut self) -> bool { true }
                fn alloc_root_has_slot(&mut self) -> bool { true }
                fn alloc_root_commit(&mut self, _: u32, _: u32, _: u32) -> bool { true }
                fn alloc_chan_has_slot(&mut self) -> bool { true }
                fn alloc_chan_commit(&mut self, _: &ChanAllocCommit) {}
                fn alloc_tsg_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
                fn alloc_engine_pre(&mut self, _: u32, _: u32, _: u32, _: u32) -> EnginePreAction { EnginePreAction::Forward }
                fn alloc_engine_post(&mut self, _: u32, _: u32, _: u32, _: u32) {}
                fn ctrl_singleton_acquire(&mut self, _: u32) -> SingletonClaim { SingletonClaim::EmulateOk }
                fn ctrl_singleton_finish(&mut self, _: u32, _: bool, _: u32) {}
                fn ctrl_vas_copy_reserved_pdes(&mut self, _: u64, _: &mut [VasReserveLevel]) -> bool { false }
                fn ctrl_golden_promote_try(&mut self, _: u32, _: &[PromoteEntryMeta]) -> GoldenPromoteAction { GoldenPromoteAction::ProceedForward }
                fn ctrl_golden_promote_record(&mut self, _: u16, _: bool, _: u64, _: u64, _: u64) -> Option<u64> { None }
                fn ctrl_golden_promote_abort(&mut self, _: bool) {}
                fn ctrl_sync_vas(&mut self, _: bool) {}
                fn ctrl_query_unbound_tokens(&mut self) {}
                fn ctrl_bind_work_token(&mut self, _: u32, _: u32, tok: u32) -> Option<u32> {
                    self.bind_calls += 1;
                    Some(tok)
                }
                fn free_check_emul_golden(&mut self, _: u32, _: u32) -> bool { false }
                fn free_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
                fn set_pd_prepare_and_mirror(&mut self, _: u32, _: u32, _: u64, _: bool) -> Option<(i32, u64)> { None }
                fn set_pd_commit(&mut self, _: i32, _: u32, _: u32, _: u32, _: u64, _: bool, _: u64) {}
                fn unset_pd_commit(&mut self, _: u32, _: u32) {}
            }

            let mut creq = [0u8; 28];
            let _ = wr_u32(&mut creq, 0, 0xc1d0_0001);
            let _ = wr_u32(&mut creq, 4, 0x5c00_0001);
            let _ = wr_u32(&mut creq, 8, 0xc36f_0108);
            let _ = wr_u32(&mut creq, 16, 4);

            // Outer rpc_res != 0 with inner status == 0 MUST NOT bind token!
            let mut fail_ops = TokCtrlOps { rpc_res: NV_ERR_GENERIC, rsp_len: 28, bind_calls: 0, replied_res: 0, replied_inner: 0 };
            mdev_handle_rpc_v2(&cfg, &mut fail_ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 13, &creq, &mut tx, &mut rsp);
            assert_eq!(fail_ops.bind_calls, 0, "failed outer RPC must never mutate TokenMap");
            assert_eq!(fail_ops.replied_res, NV_ERR_GENERIC);

            // Truncated < 28 B reply (24 B) with both statuses 0 MUST fail closed!
            let mut short_ops = TokCtrlOps { rpc_res: 0, rsp_len: 24, bind_calls: 0, replied_res: 0, replied_inner: 0 };
            mdev_handle_rpc_v2(&cfg, &mut short_ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 14, &creq, &mut tx, &mut rsp);
            assert_eq!(short_ops.bind_calls, 0);
            assert_eq!(short_ops.replied_res, NV_ERR_GENERIC);
            assert_eq!(short_ops.replied_inner, NV_ERR_GENERIC);

            // Truncated 15 B (< 16 B) and 16 B (inner status present, token missing) replies
            // with outer rpc_res == 0 MUST BOTH fail closed with NV_ERR_GENERIC!
            let mut short15 = TokCtrlOps { rpc_res: 0, rsp_len: 15, bind_calls: 0, replied_res: 0, replied_inner: 0 };
            mdev_handle_rpc_v2(&cfg, &mut short15, &mut insts, RPC_FN_GSP_RM_CONTROL, 15, &creq, &mut tx, &mut rsp);
            assert_eq!(short15.bind_calls, 0);
            assert_eq!(short15.replied_res, NV_ERR_GENERIC);

            let mut short16 = TokCtrlOps { rpc_res: 0, rsp_len: 16, bind_calls: 0, replied_res: 0, replied_inner: 0 };
            mdev_handle_rpc_v2(&cfg, &mut short16, &mut insts, RPC_FN_GSP_RM_CONTROL, 16, &creq, &mut tx, &mut rsp);
            assert_eq!(short16.bind_calls, 0);
            assert_eq!(short16.replied_res, NV_ERR_GENERIC);
            assert_eq!(short16.replied_inner, NV_ERR_GENERIC);
        }
    }

    #[test]
    fn r580_static_info_zeroes_pf_bar_pdes_and_alloc_memory_translates_pfns() {
        struct MemOps {
            replied_res: u32,
            replied_len: usize,
            replied: [u8; 2048],
            tx_seen: [u8; 256],
            tx_len: usize,
            pinned: u32,
            contig_sys: bool,
        }
        impl RpcMedOps for MemOps {
            fn post_reply(&mut self, _: u32, res: u32, _: u32, payload: &[u8]) {
                self.replied_res = res;
                self.replied_len = payload.len();
                let n = payload.len().min(self.replied.len());
                if let (Some(d), Some(s)) = (self.replied.get_mut(..n), payload.get(..n)) {
                    copy_bytes(d, s);
                }
            }
            fn host_raw_rpc(&mut self, _: u32, req: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
                let n = req.len().min(self.tx_seen.len()).min(rsp.len());
                if let (Some(d), Some(s)) = (self.tx_seen.get_mut(..n), req.get(..n)) {
                    copy_bytes(d, s);
                }
                self.tx_len = req.len();
                if let (Some(d), Some(s)) = (rsp.get_mut(..n), req.get(..n)) {
                    copy_bytes(d, s);
                }
                Some((0, req.len()))
            }
            fn copy_static_info_snapshot(&mut self, dst: &mut [u8]) -> Option<usize> {
                let sz = crate::rm_client::GSP_STATIC_INFO_R580_SIZE;
                if let Some(d) = dst.get_mut(..sz) {
                    d.fill(0);
                }
                let _ = wr_u64(dst, 1664, 0x0000_0000_c100_0000);
                let _ = wr_u64(dst, 1672, 0x0000_0000_c121_c000);
                Some(sz)
            }
            fn remap_handle_in(&mut self, gh: u32) -> Option<u32> { Some(gh) }
            fn is_internal_handle(&mut self, _: u32) -> bool { false }
            fn pin_gpa(&mut self, gpa: u64) -> Option<u64> {
                self.pinned += 1;
                if self.contig_sys {
                    Some(gpa + 0x1_0000_0000)
                } else {
                    // Break contiguity on second page to prove contiguous sysmem fails closed.
                    if self.pinned == 2 {
                        Some(gpa + 0x2_0000_0000)
                    } else {
                        Some(gpa + 0x1_0000_0000)
                    }
                }
            }
            fn pin_contig_or_dma(&mut self, gpa: u64, sz: u64) -> Option<u64> {
                self.pinned = self.pinned.saturating_add(u32::try_from(sz >> 12).unwrap_or(0));
                if self.contig_sys {
                    Some(0x1_0000_0000 + gpa)
                } else {
                    None
                }
            }
            fn snapshot_insts(&mut self, _: &mut [u64]) -> usize { 0 }
            fn on_update_bar_pde(&mut self, _: u32, _: u64, _: u64) {}
            fn on_unload_guest(&mut self) -> bool { true }
            fn alloc_root_has_slot(&mut self) -> bool { true }
            fn alloc_root_commit(&mut self, _: u32, _: u32, _: u32) -> bool { true }
            fn alloc_chan_has_slot(&mut self) -> bool { true }
            fn alloc_chan_commit(&mut self, _: &ChanAllocCommit) {}
            fn alloc_tsg_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
            fn alloc_engine_pre(&mut self, _: u32, _: u32, _: u32, _: u32) -> EnginePreAction { EnginePreAction::Forward }
            fn alloc_engine_post(&mut self, _: u32, _: u32, _: u32, _: u32) {}
            fn ctrl_singleton_acquire(&mut self, _: u32) -> SingletonClaim { SingletonClaim::EmulateOk }
            fn ctrl_singleton_finish(&mut self, _: u32, _: bool, _: u32) {}
            fn ctrl_vas_copy_reserved_pdes(&mut self, _: u64, _: &mut [VasReserveLevel]) -> bool { false }
            fn ctrl_golden_promote_try(&mut self, _: u32, _: &[PromoteEntryMeta]) -> GoldenPromoteAction { GoldenPromoteAction::ProceedForward }
            fn ctrl_golden_promote_record(&mut self, _: u16, _: bool, _: u64, _: u64, _: u64) -> Option<u64> { None }
            fn ctrl_golden_promote_abort(&mut self, _: bool) {}
            fn ctrl_sync_vas(&mut self, _: bool) {}
            fn ctrl_query_unbound_tokens(&mut self) {}
            fn ctrl_bind_work_token(&mut self, _: u32, _: u32, tok: u32) -> Option<u32> { Some(tok) }
            fn free_check_emul_golden(&mut self, _: u32, _: u32) -> bool { false }
            fn free_commit(&mut self, _: u32, _: u32, _: u32, _: u32) {}
            fn set_pd_prepare_and_mirror(&mut self, _: u32, _: u32, _: u64, _: bool) -> Option<(i32, u64)> { None }
            fn set_pd_commit(&mut self, _: i32, _: u32, _: u32, _: u32, _: u64, _: bool, _: u64) {}
            fn unset_pd_commit(&mut self, _: u32, _: u32) {}
        }

        let cfg = RpcVmCfg {
            vm_id: 1,
            handle_prefix: 0x1000_0000,
            slice: VramSlice { base: 0, size: 0 },
            guest_bar1_bytes: 0,
            rusd_dma: 0,
            has_rusd: false,
            profile: SupportedProfile::Gb10DgxSpark,
        };
        let mut tx = [0u8; 256];
        let mut rsp = [0u8; 2048];
        let mut insts = [0u64; RPC_MAX_CHAN_INSTS];

        // 1. R580 0FB static info zeroes PF bar1PdeBase (1664) & bar2PdeBase (1672).
        let mut ops = MemOps { replied_res: 99, replied_len: 0, replied: [0; 2048], tx_seen: [0; 256], tx_len: 0, pinned: 0, contig_sys: true };
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GET_GSP_STATIC_INFO, 1, &[], &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0);
        assert_eq!(ops.replied_len, crate::rm_client::GSP_STATIC_INFO_R580_SIZE);
        assert_eq!(rd_u64(&ops.replied, 1664), Some(0));
        assert_eq!(rd_u64(&ops.replied, 1672), Some(0));

        // 2. ALLOC_MEMORY (NV01_MEMORY_LIST_SYSTEM, 2 non-contiguous pages): translates PFNs
        //    (>> 12) cleanly and restores guest PFNs in the echoed reply.
        let mut req = [0u8; 72];
        let _ = wr_u32(&mut req, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut req, 12, 0x81);
        let _ = wr_u32(&mut req, 16, 1u32 << 4);  // NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS
        let _ = wr_u64(&mut req, 32, 0x2000);
        let _ = wr_u32(&mut req, 40, 2);
        let _ = wr_u32(&mut req, 48, 2u32 << 16); // idr=0, rsvd=0, len=2
        let _ = wr_u64(&mut req, 56, 0x100);      // GPA 0x100_000
        let _ = wr_u64(&mut req, 64, 0x200);      // GPA 0x200_000
        ops.pinned = 0;
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_ALLOC_MEMORY, 2, &req, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0);
        assert_eq!(rd_u64(&ops.tx_seen, 56), Some(0x10_0100));
        assert_eq!(rd_u64(&ops.tx_seen, 64), Some(0x10_0200));
        assert_eq!(rd_u64(&ops.replied, 56), Some(0x100));
        assert_eq!(rd_u64(&ops.replied, 64), Some(0x200));

        // Contradictory PHYSICALITY_CONTIGUOUS (0) with 2 PFNs MUST be rejected!
        let _ = wr_u32(&mut req, 16, 0u32);
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_ALLOC_MEMORY, 20, &req, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, NV_ERR_GENERIC);

        // 3. Contiguous 2-page SYSMEM (1 PFN) succeeds when host-contiguous, fails closed when discontiguous.
        let mut creq = [0u8; 64];
        let _ = wr_u32(&mut creq, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut creq, 12, 0x81);
        let _ = wr_u32(&mut creq, 16, 0u32); // NVOS02_FLAGS_PHYSICALITY_CONTIGUOUS
        let _ = wr_u64(&mut creq, 32, 0x2000);
        let _ = wr_u32(&mut creq, 40, 1);
        let _ = wr_u32(&mut creq, 48, 1u32 << 16);
        let _ = wr_u64(&mut creq, 56, 0x300);
        ops.pinned = 0;
        ops.contig_sys = true;
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_ALLOC_MEMORY, 3, &creq, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0);
        assert_eq!(ops.pinned, 2);
        assert_eq!(rd_u64(&ops.tx_seen, 56), Some(0x10_0300));
        assert_eq!(rd_u64(&ops.replied, 56), Some(0x300));

        ops.pinned = 0;
        ops.contig_sys = false;
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_ALLOC_MEMORY, 4, &creq, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, NV_ERR_GENERIC);

        // 4. R580 INIT_GSP_TRACE_CRASH_BUFFER (228) is acknowledged locally without forwarding.
        ops.tx_len = 0;
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_INIT_GSP_TRACE_CRASH_BUFFER, 5, &[1, 2, 3, 4], &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0);
        assert_eq!(ops.tx_len, 0);

        // 5. R580 40-byte rpc_gsp_rm_control_v03_00 header: BUS_GET_PCI_BAR_INFO writes
        //    barCount=1 at offset 40 and 64 MiB BAR0 at offset 48..72.
        let mut bar_req = [0u8; 72];
        let _ = wr_u32(&mut bar_req, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut bar_req, 4, 0x1111);
        let _ = wr_u32(&mut bar_req, 8, 0x2080_1803);
        let _ = wr_u32(&mut bar_req, 12, 0);
        let _ = wr_u32(&mut bar_req, 16, 32);
        let _ = wr_u32(&mut bar_req, 40, 3);
        let _ = wr_u64(&mut bar_req, 64, 0xdead_beef_0000);
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 6, &bar_req, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0);
        assert_eq!(rd_u32(&ops.replied, 40), Some(1));
        assert_eq!(rd_u32(&ops.replied, 52), Some(64));
        assert_eq!(rd_u64(&ops.replied, 56), Some(64u64 << 20));
        assert_eq!(rd_u64(&ops.replied, 64), Some(0));

        // 6. NV2080_CTRL_CMD_FB_GET_CARVEOUT_REGION_INFO (0x20801360) returns NV_OK
        //    locally with zeroed body (numRegions=0) without forwarding to host GSP-RM.
        let mut co_req = [0xaa_u8; 240];
        let _ = wr_u32(&mut co_req, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut co_req, 4, 0x1111);
        let _ = wr_u32(&mut co_req, 8, 0x2080_1360);
        let _ = wr_u32(&mut co_req, 12, 0x56);
        ops.tx_len = 0;
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 7, &co_req, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0);
        assert_eq!(ops.tx_len, 0, "0x20801360 must not be forwarded to host GSP-RM");
        assert_eq!(rd_u32(&ops.replied, 12), Some(0));
        assert!(ops.replied[40..240].iter().all(|&b| b == 0), "carveout body must be zeroed");

        // 7. Contiguous 32 MiB FBMEM (0x82) succeeds within slice on discrete GPU,
        //    while 32 MiB SYSMEM (0x81) remains rejected by ALLOC_MEM_MAX_PAGES.
        let cfg_fb = RpcVmCfg {
            vm_id: 1,
            handle_prefix: 0x1000_0000,
            slice: VramSlice { base: 0x4000_0000, size: 0x0400_0000 }, // 64 MiB
            guest_bar1_bytes: 0x1000_0000,
            rusd_dma: 0,
            has_rusd: false,
            profile: SupportedProfile::Ga102Rtx3090,
        };
        let mut big_fb = [0u8; 64];
        let _ = wr_u32(&mut big_fb, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut big_fb, 12, 0x82); // NV01_MEMORY_LIST_FBMEM
        let _ = wr_u32(&mut big_fb, 16, 0u32); // PHYSICALITY_CONTIGUOUS
        let _ = wr_u64(&mut big_fb, 32, 32u64 << 20); // 32 MiB (> 16 MiB ALLOC_MEM_MAX_PAGES)
        let _ = wr_u32(&mut big_fb, 40, 1);
        let _ = wr_u32(&mut big_fb, 48, 1u32 << 16);
        let _ = wr_u64(&mut big_fb, 56, 0x0010_0000 >> 12); // +1 MiB inside slice
        mdev_handle_rpc_v2(&cfg_fb, &mut ops, &mut insts, RPC_FN_ALLOC_MEMORY, 8, &big_fb, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, 0, "32 MiB contiguous FBMEM inside slice must succeed");
        assert_eq!(rd_u64(&ops.tx_seen, 56), Some((0x4000_0000u64 + 0x0010_0000u64) >> 12));

        let _ = wr_u32(&mut big_fb, 12, 0x81); // NV01_MEMORY_LIST_SYSTEM
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_ALLOC_MEMORY, 9, &big_fb, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, NV_ERR_GENERIC, "32 MiB contiguous SYSMEM must stay rejected");

        // 8. SET_PAGE_DIRECTORY (0x00801813) without ALL_CHANNELS (bit 3 = 0x08) is rejected fail-closed.
        let mut spd_req = [0u8; 72];
        let _ = wr_u32(&mut spd_req, 0, 0xc1d0_0001);
        let _ = wr_u32(&mut spd_req, 4, 0x1111);
        let _ = wr_u32(&mut spd_req, 8, 0x0080_1813);
        let _ = wr_u32(&mut spd_req, 12, 0);
        let _ = wr_u32(&mut spd_req, 16, 32);
        let _ = wr_u64(&mut spd_req, 40, 0x1000_0000); // physAddress
        let _ = wr_u32(&mut spd_req, 48, 64);          // numEntries
        let _ = wr_u32(&mut spd_req, 52, 0x01);        // SYSMEM_COH, ALL_CHANNELS=0!
        let _ = wr_u32(&mut spd_req, 60, 7);           // forged raw chId=7
        ops.tx_len = 0;
        mdev_handle_rpc_v2(&cfg, &mut ops, &mut insts, RPC_FN_GSP_RM_CONTROL, 10, &spd_req, &mut tx, &mut rsp);
        assert_eq!(ops.replied_res, NV_ERR_GENERIC, "SET_PAGE_DIRECTORY without ALL_CHANNELS must be rejected");
        assert_eq!(ops.tx_len, 0);
    }
}
