//! Audited `#![no_std]` C ABI exports for Phase 5 GSP-RM RPC mediation
//! (`vgpu_mdev_handle_rpc_v1` and Verus-proved RPC primitives).

#![allow(unsafe_code, missing_docs)]

use core::ffi::c_void;
use core::ptr;
use core::slice;

use vgpu_core::arch::{
    profile_classify_alloc_kind, profile_from_id, profile_is_tracked_alloc_class,
};
use vgpu_core::rpc_med::{
    AllocClassKind, chan_requests_phys_ce, compute_guest_work_token, enforce_chan_alloc_flags,
    is_tracked_alloc_class, patch_gsp_static_info, patch_pci_bar1_info, remap_chan_chid,
    remap_chan_upg, validate_guest_root_alloc_handle, validate_rpc_fb_buf,
};
use vgpu_core::types::VramSlice;
use vgpu_hw::mdev_rpc::{
    ChanAllocCommit, ChanShadowPrep, EnginePreAction, GoldenPromoteAction, PromoteEntryMeta,
    RPC_MAX_CHAN_INSTS, RPC_MAX_CHAN_INSTS_V1, RpcMedOps, RpcRawResult, RpcVmCfg, SingletonClaim,
    VasReserveLevel, mdev_handle_rpc_v1, mdev_handle_rpc_v2,
};

use crate::{VGPU_ERR_DENIED, VGPU_ERR_INVAL, VGPU_OK};

pub const VGPU_RPC_ENGINE_FORWARD: u32 = 0;
pub const VGPU_RPC_ENGINE_EMULATED_GOLDEN: u32 = 1;

pub const VGPU_RPC_SGL_EMULATE_OK: u32 = 0;
pub const VGPU_RPC_SGL_CLAIMED: u32 = 1;
pub const VGPU_RPC_SGL_FAIL_BUSY: u32 = 2;

pub const VGPU_RPC_GOLDEN_PROCEED: u32 = 0;
pub const VGPU_RPC_GOLDEN_EMULATED_OK: u32 = 1;
pub const VGPU_RPC_GOLDEN_TIMEOUT: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VgpuRpcVmCfgC {
    pub vm_id: u32,
    pub handle_prefix: u32,
    pub slice_base: u64,
    pub slice_size: u64,
    pub guest_bar1_bytes: u64,
    pub rusd_dma: u64,
    pub has_rusd: u32,
    pub profile_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VgpuChanShadowPrepC {
    pub shadow_hdl: u64,
    pub gp_offset: u64,
    pub gp_entries: u32,
    pub pad: u32,
    pub userd_dma: u64,
    pub userd_size: u64,
    pub mthdbuf_dma: u64,
    pub mthdbuf_size: u64,
    pub inst_dma: u64,
    pub inst_size: u64,
    pub gpfifo_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VgpuChanAllocCommitC {
    pub hc: u32,
    pub hp: u32,
    pub ho: u32,
    pub host_hc: u32,
    pub flags: u32,
    pub h_vaspace: u32,
    pub cid: u32,
    pub gp_entries: u32,
    pub eng_type: u32,
    pub inst_is_sys: u32,
    pub errn_is_sys: u32,
    pub userd_is_sys: u32,
    pub gp_offset: u64,
    pub inst_base: u64,
    pub errn_base: u64,
    pub userd_base: u64,
    pub is_shadowed: u32,
    pub pad2: u32,
    pub shadow_hdl: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VgpuVasReserveLevelC {
    pub pa: u64,
    pub ap: u32,
    pub page_shift: u8,
    pub pad: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VgpuPromoteEntryMetaC {
    pub gpa: u64,
    pub esz: u64,
    pub pattr: u32,
    pub bid: u16,
    pub pad: u16,
}

pub type VgpuRpcPostReplyFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    fn_num: u32,
    rpc_res: u32,
    rpc_seq: u32,
    payload: *const u8,
    len: usize,
);
pub type VgpuRpcHostRawFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    fn_num: u32,
    tx: *const u8,
    tx_len: usize,
    rsp: *mut u8,
    rsp_cap: usize,
    out_rpc_res: *mut u32,
    out_rsp_len: *mut usize,
) -> i32;
pub type VgpuRpcStaticSnapFn =
    unsafe extern "C" fn(ctx: *mut c_void, rsp: *mut u8, rsp_cap: usize, out_len: *mut usize) -> i32;
pub type VgpuRpcRemapHandleFn = unsafe extern "C" fn(ctx: *mut c_void, guest_h: u32) -> u32;
pub type VgpuRpcIsInternalFn = unsafe extern "C" fn(ctx: *mut c_void, h: u32) -> u32;
pub type VgpuRpcPinGpaFn =
    unsafe extern "C" fn(ctx: *mut c_void, gpa: u64, out_hdma: *mut u64) -> i32;
pub type VgpuRpcPinContigFn =
    unsafe extern "C" fn(ctx: *mut c_void, gpa: u64, sz: u64, out_hdma: *mut u64) -> i32;
pub type VgpuRpcSnapInstsFn =
    unsafe extern "C" fn(ctx: *mut c_void, out_insts: *mut u64, cap: u32) -> u32;
pub type VgpuRpcUpdateBarPdeFn =
    unsafe extern "C" fn(ctx: *mut c_void, bar_type: u32, entry: u64, shift: u64);
pub type VgpuRpcUpdateBarPdeCheckedFn =
    unsafe extern "C" fn(ctx: *mut c_void, bar_type: u32, entry: u64, shift: u64) -> u32;
pub type VgpuRpcSimpleVoidFn = unsafe extern "C" fn(ctx: *mut c_void);
pub type VgpuRpcSimpleBoolFn = unsafe extern "C" fn(ctx: *mut c_void) -> u32;
pub type VgpuRpcAllocRootCommitFn =
    unsafe extern "C" fn(ctx: *mut c_void, guest_hc: u32, host_hc: u32, hcls: u32) -> u32;
pub type VgpuRpcAllocChanCommitFn =
    unsafe extern "C" fn(ctx: *mut c_void, info: *const VgpuChanAllocCommitC);
pub type VgpuRpcAllocChanPrepShadowFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    guest_gp_entries: u32,
    guest_inst_base: u64,
    guest_inst_is_sys: u32,
    guest_mthdbuf_sz: u64,
    out_prep: *mut VgpuChanShadowPrepC,
) -> i32;
pub type VgpuRpcAllocChanAbortShadowFn =
    unsafe extern "C" fn(ctx: *mut c_void, shadow_hdl: u64, definitely_rejected: u32);
pub type VgpuRpcTripleU32Fn =
    unsafe extern "C" fn(ctx: *mut c_void, a: u32, b: u32, c: u32);
pub type VgpuRpcEnginePreFn =
    unsafe extern "C" fn(ctx: *mut c_void, hc: u32, hp: u32, ho: u32, hcls: u32) -> u32;
pub type VgpuRpcQuadU32Fn =
    unsafe extern "C" fn(ctx: *mut c_void, a: u32, b: u32, c: u32, d: u32);
pub type VgpuRpcSglAcqFn = unsafe extern "C" fn(ctx: *mut c_void, cmd: u32) -> u32;
pub type VgpuRpcSglFinFn =
    unsafe extern "C" fn(ctx: *mut c_void, cmd: u32, transport_ok: u32, ctrl_status: u32);
pub type VgpuRpcVasCopyFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    va_lo: u64,
    levels: *mut VgpuVasReserveLevelC,
    cnt: u32,
) -> u32;
pub type VgpuRpcGoldenTryFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    ch_ho: u32,
    entries: *const VgpuPromoteEntryMetaC,
    cnt: u32,
) -> u32;
pub type VgpuRpcGoldenRecFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    bid: u16,
    is_sys: u32,
    gpa: u64,
    hdma: u64,
    sz: u64,
    out_pf_pa: *mut u64,
) -> i32;
pub type VgpuRpcGoldenAbortFn = unsafe extern "C" fn(ctx: *mut c_void, firmware_visible: u32);
pub type VgpuRpcSyncVasFn = unsafe extern "C" fn(ctx: *mut c_void, mark_bar1_pts_dirty: u32);
pub type VgpuRpcBindTokFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    hc: u32,
    ho: u32,
    host_tok: u32,
    out_guest_tok: *mut u32,
) -> u32;
pub type VgpuRpcPairBoolFn = unsafe extern "C" fn(ctx: *mut c_void, a: u32, b: u32) -> u32;
pub type VgpuRpcPairVoidFn = unsafe extern "C" fn(ctx: *mut c_void, a: u32, b: u32);
pub type VgpuRpcSetPdPrepFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    hc: u32,
    hvas: u32,
    gpa: u64,
    pdb_sys: u32,
    out_slot: *mut i32,
    out_mirror_dma: *mut u64,
) -> i32;
pub type VgpuRpcSetPdCommitFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    slot_idx: i32,
    hc: u32,
    hd: u32,
    hvas: u32,
    gpa: u64,
    pdb_sys: u32,
    mirror_dma: u64,
);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VgpuRpcMedOpsC {
    pub ctx: *mut c_void,
    pub post_reply: Option<VgpuRpcPostReplyFn>,
    pub host_raw_rpc: Option<VgpuRpcHostRawFn>,
    pub copy_static_info_snapshot: Option<VgpuRpcStaticSnapFn>,
    pub remap_handle_in: Option<VgpuRpcRemapHandleFn>,
    pub is_internal_handle: Option<VgpuRpcIsInternalFn>,
    pub pin_gpa: Option<VgpuRpcPinGpaFn>,
    pub pin_contig_or_dma: Option<VgpuRpcPinContigFn>,
    pub snapshot_insts: Option<VgpuRpcSnapInstsFn>,
    pub on_update_bar_pde: Option<VgpuRpcUpdateBarPdeFn>,
    pub on_unload_guest: Option<VgpuRpcSimpleBoolFn>,
    pub alloc_root_has_slot: Option<VgpuRpcSimpleBoolFn>,
    pub alloc_root_commit: Option<VgpuRpcAllocRootCommitFn>,
    pub alloc_chan_has_slot: Option<VgpuRpcSimpleBoolFn>,
    pub alloc_chan_commit: Option<VgpuRpcAllocChanCommitFn>,
    pub alloc_tsg_commit: Option<VgpuRpcQuadU32Fn>,
    pub alloc_engine_pre: Option<VgpuRpcEnginePreFn>,
    pub alloc_engine_post: Option<VgpuRpcQuadU32Fn>,
    pub ctrl_singleton_acquire: Option<VgpuRpcSglAcqFn>,
    pub ctrl_singleton_finish: Option<VgpuRpcSglFinFn>,
    pub ctrl_vas_copy_reserved_pdes: Option<VgpuRpcVasCopyFn>,
    pub ctrl_golden_promote_try: Option<VgpuRpcGoldenTryFn>,
    pub ctrl_golden_promote_record: Option<VgpuRpcGoldenRecFn>,
    pub ctrl_golden_promote_abort: Option<VgpuRpcGoldenAbortFn>,
    pub ctrl_sync_vas: Option<VgpuRpcSyncVasFn>,
    pub ctrl_query_unbound_tokens: Option<VgpuRpcSimpleVoidFn>,
    pub ctrl_bind_work_token: Option<VgpuRpcBindTokFn>,
    pub free_check_emul_golden: Option<VgpuRpcPairBoolFn>,
    pub free_commit: Option<VgpuRpcQuadU32Fn>,
    pub set_pd_prepare_and_mirror: Option<VgpuRpcSetPdPrepFn>,
    pub set_pd_commit: Option<VgpuRpcSetPdCommitFn>,
    pub unset_pd_commit: Option<VgpuRpcPairVoidFn>,
    pub alloc_chan_prep_shadow: Option<VgpuRpcAllocChanPrepShadowFn>,
    pub alloc_chan_abort_shadow: Option<VgpuRpcAllocChanAbortShadowFn>,
    pub is_shadowed_chan: Option<VgpuRpcPairBoolFn>,
    pub lookup_tsg_eng_type: Option<VgpuRpcPairBoolFn>,
    pub alloc_tsg_has_slot: Option<VgpuRpcSimpleBoolFn>,
}

struct CRpcOps {
    ctx: *mut c_void,
    post_reply: VgpuRpcPostReplyFn,
    host_raw_rpc: VgpuRpcHostRawFn,
    copy_static_info_snapshot: VgpuRpcStaticSnapFn,
    remap_handle_in: VgpuRpcRemapHandleFn,
    is_internal_handle: VgpuRpcIsInternalFn,
    pin_gpa: VgpuRpcPinGpaFn,
    pin_contig_or_dma: VgpuRpcPinContigFn,
    snapshot_insts: VgpuRpcSnapInstsFn,
    on_update_bar_pde: VgpuRpcUpdateBarPdeFn,
    on_update_bar_pde_checked: Option<VgpuRpcUpdateBarPdeCheckedFn>,
    on_unload_guest: VgpuRpcSimpleBoolFn,
    alloc_root_has_slot: VgpuRpcSimpleBoolFn,
    alloc_root_commit: VgpuRpcAllocRootCommitFn,
    alloc_chan_has_slot: VgpuRpcSimpleBoolFn,
    alloc_chan_commit: VgpuRpcAllocChanCommitFn,
    alloc_tsg_commit: VgpuRpcQuadU32Fn,
    alloc_engine_pre: VgpuRpcEnginePreFn,
    alloc_engine_post: VgpuRpcQuadU32Fn,
    ctrl_singleton_acquire: VgpuRpcSglAcqFn,
    ctrl_singleton_finish: VgpuRpcSglFinFn,
    ctrl_vas_copy_reserved_pdes: VgpuRpcVasCopyFn,
    ctrl_golden_promote_try: VgpuRpcGoldenTryFn,
    ctrl_golden_promote_record: VgpuRpcGoldenRecFn,
    ctrl_golden_promote_abort: VgpuRpcGoldenAbortFn,
    ctrl_sync_vas: VgpuRpcSyncVasFn,
    ctrl_query_unbound_tokens: VgpuRpcSimpleVoidFn,
    ctrl_bind_work_token: VgpuRpcBindTokFn,
    free_check_emul_golden: VgpuRpcPairBoolFn,
    free_commit: VgpuRpcQuadU32Fn,
    set_pd_prepare_and_mirror: VgpuRpcSetPdPrepFn,
    set_pd_commit: VgpuRpcSetPdCommitFn,
    unset_pd_commit: VgpuRpcPairVoidFn,
    alloc_chan_prep_shadow: Option<VgpuRpcAllocChanPrepShadowFn>,
    alloc_chan_abort_shadow: Option<VgpuRpcAllocChanAbortShadowFn>,
    is_shadowed_chan: Option<VgpuRpcPairBoolFn>,
    lookup_tsg_eng_type: Option<VgpuRpcPairBoolFn>,
    alloc_tsg_has_slot: Option<VgpuRpcSimpleBoolFn>,
}

impl RpcMedOps for CRpcOps {
    fn post_reply(&mut self, fn_num: u32, rpc_res: u32, rpc_seq: u32, payload: &[u8]) {
        // SAFETY: Caller guarantees callbacks and `ctx` remain valid for the RPC call.
        unsafe {
            (self.post_reply)(
                self.ctx,
                fn_num,
                rpc_res,
                rpc_seq,
                payload.as_ptr(),
                payload.len(),
            );
        }
    }
    fn host_raw_rpc(&mut self, fn_num: u32, tx: &[u8], rsp: &mut [u8]) -> Option<(u32, usize)> {
        match self.host_raw_rpc_ex(fn_num, tx, rsp) {
            RpcRawResult::Replied(res, rlen) => Some((res, rlen)),
            RpcRawResult::NeverSubmitted | RpcRawResult::SubmittedUnknown => None,
        }
    }
    fn host_raw_rpc_ex(&mut self, fn_num: u32, tx: &[u8], rsp: &mut [u8]) -> RpcRawResult {
        let mut res: u32 = 0;
        let mut rlen: usize = 0;
        // SAFETY: Caller guarantees callbacks and `ctx` remain valid; `tx`/`rsp` are valid slices.
        let rc = unsafe {
            (self.host_raw_rpc)(
                self.ctx,
                fn_num,
                tx.as_ptr(),
                tx.len(),
                rsp.as_mut_ptr(),
                rsp.len(),
                &raw mut res,
                &raw mut rlen,
            )
        };
        if rc == 0 {
            RpcRawResult::Replied(res, rlen)
        } else if rc == crate::VGPU_ERR_PRE_SUBMIT_CANCELED {
            // Dedicated pre-submit cancellation code (-ECANCELED): C host_raw_rpc
            // aborted strictly before submitting to firmware.
            RpcRawResult::NeverSubmitted
        } else {
            RpcRawResult::SubmittedUnknown
        }
    }
    fn copy_static_info_snapshot(&mut self, rsp: &mut [u8]) -> Option<usize> {
        let mut len: usize = 0;
        // SAFETY: `rsp` is a valid writable slice.
        let rc = unsafe {
            (self.copy_static_info_snapshot)(self.ctx, rsp.as_mut_ptr(), rsp.len(), &raw mut len)
        };
        if rc == 0 { Some(len) } else { None }
    }
    fn remap_handle_in(&mut self, guest_h: u32) -> Option<u32> {
        // SAFETY: Valid C callback.
        let rh = unsafe { (self.remap_handle_in)(self.ctx, guest_h) };
        if rh != 0 || guest_h == 0 {
            Some(rh)
        } else {
            None
        }
    }
    fn is_internal_handle(&mut self, h: u32) -> bool {
        // SAFETY: Valid C callback.
        unsafe { (self.is_internal_handle)(self.ctx, h) != 0 }
    }
    fn pin_gpa(&mut self, gpa: u64) -> Option<u64> {
        let mut hdma: u64 = 0;
        // SAFETY: Valid C callback.
        let rc = unsafe { (self.pin_gpa)(self.ctx, gpa, &raw mut hdma) };
        if rc == 0 { Some(hdma) } else { None }
    }
    fn pin_contig_or_dma(&mut self, gpa: u64, sz: u64) -> Option<u64> {
        let mut hdma: u64 = 0;
        // SAFETY: Valid C callback.
        let rc = unsafe { (self.pin_contig_or_dma)(self.ctx, gpa, sz, &raw mut hdma) };
        if rc == 0 { Some(hdma) } else { None }
    }
    fn snapshot_insts(&mut self, out: &mut [u64]) -> usize {
        let cap = u32::try_from(out.len()).unwrap_or(0);
        // SAFETY: `out` points to `cap` writable `u64`s.
        let n = unsafe { (self.snapshot_insts)(self.ctx, out.as_mut_ptr(), cap) };
        usize::try_from(n).unwrap_or(0).min(out.len())
    }
    fn on_update_bar_pde(&mut self, bar_type: u32, entry: u64, shift: u64) {
        // SAFETY: Valid C callback.
        unsafe { (self.on_update_bar_pde)(self.ctx, bar_type, entry, shift) };
    }
    fn on_update_bar_pde_checked(&mut self, bar_type: u32, entry: u64, shift: u64) -> bool {
        if let Some(cb) = self.on_update_bar_pde_checked {
            // SAFETY: Valid C callback.
            unsafe { cb(self.ctx, bar_type, entry, shift) != 0 }
        } else {
            self.on_update_bar_pde(bar_type, entry, shift);
            true
        }
    }
    fn on_unload_guest(&mut self) -> bool {
        // SAFETY: Valid C callback.
        unsafe { (self.on_unload_guest)(self.ctx) != 0 }
    }
    fn alloc_root_has_slot(&mut self) -> bool {
        // SAFETY: Valid C callback.
        unsafe { (self.alloc_root_has_slot)(self.ctx) != 0 }
    }
    fn alloc_root_commit(&mut self, guest_hc: u32, host_hc: u32, hcls: u32) -> bool {
        // SAFETY: Valid C callback.
        unsafe { (self.alloc_root_commit)(self.ctx, guest_hc, host_hc, hcls) != 0 }
    }
    fn alloc_chan_has_slot(&mut self) -> bool {
        // SAFETY: Valid C callback.
        unsafe { (self.alloc_chan_has_slot)(self.ctx) != 0 }
    }
    fn alloc_chan_prep_shadow(
        &mut self,
        guest_gp_entries: u32,
        guest_inst_base: u64,
        guest_inst_is_sys: bool,
        guest_mthdbuf_sz: u64,
    ) -> Option<ChanShadowPrep> {
        let f = self.alloc_chan_prep_shadow?;
        let mut out = VgpuChanShadowPrepC::default();
        // SAFETY: Valid C callback; `out` is aligned and writable.
        let rc = unsafe {
            f(
                self.ctx,
                guest_gp_entries,
                guest_inst_base,
                u32::from(guest_inst_is_sys),
                guest_mthdbuf_sz,
                &raw mut out,
            )
        };
        if rc == 0 {
            Some(ChanShadowPrep {
                shadow_hdl: out.shadow_hdl,
                gp_offset: out.gp_offset,
                gp_entries: out.gp_entries,
                userd_dma: out.userd_dma,
                userd_size: out.userd_size,
                mthdbuf_dma: out.mthdbuf_dma,
                mthdbuf_size: out.mthdbuf_size,
                inst_dma: out.inst_dma,
                inst_size: out.inst_size,
                gpfifo_bytes: out.gpfifo_bytes,
            })
        } else {
            None
        }
    }
    fn alloc_chan_abort_shadow(&mut self, shadow_hdl: u64, definitely_rejected: bool) {
        if let Some(f) = self.alloc_chan_abort_shadow {
            // SAFETY: Valid C callback.
            unsafe { f(self.ctx, shadow_hdl, u32::from(definitely_rejected)) };
        }
    }
    fn is_shadowed_chan(&mut self, hc: u32, chan_ho: u32) -> bool {
        if let Some(f) = self.is_shadowed_chan {
            // SAFETY: Valid C callback.
            unsafe { f(self.ctx, hc, chan_ho) != 0 }
        } else {
            false
        }
    }
    fn lookup_tsg_eng_type(&mut self, hc: u32, hp: u32) -> u32 {
        if let Some(f) = self.lookup_tsg_eng_type {
            // SAFETY: Valid C callback.
            unsafe { f(self.ctx, hc, hp) }
        } else {
            0
        }
    }
    fn alloc_tsg_has_slot(&mut self) -> bool {
        if let Some(f) = self.alloc_tsg_has_slot {
            // SAFETY: Valid C callback.
            unsafe { f(self.ctx) != 0 }
        } else {
            true
        }
    }
    fn alloc_chan_commit(&mut self, info: &ChanAllocCommit) {
        let c = VgpuChanAllocCommitC {
            hc: info.hc,
            hp: info.hp,
            ho: info.ho,
            host_hc: info.host_hc,
            flags: info.flags,
            h_vaspace: info.h_vaspace,
            cid: info.cid,
            gp_entries: info.gp_entries,
            eng_type: info.eng_type,
            inst_is_sys: u32::from(info.inst_is_sys),
            errn_is_sys: u32::from(info.errn_is_sys),
            userd_is_sys: u32::from(info.userd_is_sys),
            gp_offset: info.gp_offset,
            inst_base: info.inst_base,
            errn_base: info.errn_base,
            userd_base: info.userd_base,
            is_shadowed: u32::from(info.is_shadowed),
            pad2: 0,
            shadow_hdl: info.shadow_hdl,
        };
        // SAFETY: `&raw const c` is valid for the duration of the callback.
        unsafe { (self.alloc_chan_commit)(self.ctx, &raw const c) };
    }
    fn alloc_tsg_commit(&mut self, hc: u32, hp: u32, ho: u32, eng_type: u32) {
        // SAFETY: Valid C callback.
        unsafe { (self.alloc_tsg_commit)(self.ctx, hc, hp, ho, eng_type) };
    }
    fn alloc_engine_pre(&mut self, hc: u32, hp: u32, ho: u32, hcls: u32) -> EnginePreAction {
        // SAFETY: Valid C callback.
        let r = unsafe { (self.alloc_engine_pre)(self.ctx, hc, hp, ho, hcls) };
        if r == VGPU_RPC_ENGINE_EMULATED_GOLDEN {
            EnginePreAction::EmulatedGoldenOk
        } else {
            EnginePreAction::Forward
        }
    }
    fn alloc_engine_post(&mut self, hc: u32, hp: u32, host_hc: u32, hcls: u32) {
        // SAFETY: Valid C callback.
        unsafe { (self.alloc_engine_post)(self.ctx, hc, hp, host_hc, hcls) };
    }
    fn ctrl_singleton_acquire(&mut self, cmd: u32) -> SingletonClaim {
        // SAFETY: Valid C callback.
        match unsafe { (self.ctrl_singleton_acquire)(self.ctx, cmd) } {
            VGPU_RPC_SGL_EMULATE_OK => SingletonClaim::EmulateOk,
            VGPU_RPC_SGL_CLAIMED => SingletonClaim::Claimed,
            _ => SingletonClaim::FailBusy,
        }
    }
    fn ctrl_singleton_finish(&mut self, cmd: u32, transport_ok: bool, ctrl_status: u32) {
        // SAFETY: Valid C callback.
        unsafe {
            (self.ctrl_singleton_finish)(self.ctx, cmd, u32::from(transport_ok), ctrl_status);
        }
    }
    fn ctrl_vas_copy_reserved_pdes(&mut self, va_lo: u64, levels: &mut [VasReserveLevel]) -> bool {
        let mut c_lvls = [VgpuVasReserveLevelC::default(); 6];
        let n = levels.len().min(6);
        let mut i = 0usize;
        while i < n {
            if let (Some(dst), Some(src)) = (c_lvls.get_mut(i), levels.get(i)) {
                *dst = VgpuVasReserveLevelC {
                    pa: src.pa,
                    ap: src.ap,
                    page_shift: src.page_shift,
                    pad: [0; 3],
                };
            }
            i = i.saturating_add(1);
        }
        let cnt_u32 = u32::try_from(n).unwrap_or(0);
        // SAFETY: `c_lvls` has at least `n` elements.
        let ok = unsafe {
            (self.ctrl_vas_copy_reserved_pdes)(self.ctx, va_lo, c_lvls.as_mut_ptr(), cnt_u32) != 0
        };
        if !ok {
            return false;
        }
        i = 0;
        while i < n {
            if let (Some(dst), Some(src)) = (levels.get_mut(i), c_lvls.get(i)) {
                dst.pa = src.pa;
                dst.ap = src.ap;
                dst.page_shift = src.page_shift;
            }
            i = i.saturating_add(1);
        }
        true
    }
    fn ctrl_golden_promote_try(
        &mut self,
        ch_ho: u32,
        entries: &[PromoteEntryMeta],
    ) -> GoldenPromoteAction {
        let mut c_ents = [VgpuPromoteEntryMetaC::default(); 16];
        let n = entries.len().min(16);
        let mut i = 0usize;
        while i < n {
            if let (Some(dst), Some(src)) = (c_ents.get_mut(i), entries.get(i)) {
                *dst = VgpuPromoteEntryMetaC {
                    gpa: src.gpa,
                    esz: src.esz,
                    pattr: src.pattr,
                    bid: src.bid,
                    pad: 0,
                };
            }
            i = i.saturating_add(1);
        }
        let cnt_u32 = u32::try_from(n).unwrap_or(0);
        // SAFETY: `c_ents` has at least `n` readable elements.
        match unsafe { (self.ctrl_golden_promote_try)(self.ctx, ch_ho, c_ents.as_ptr(), cnt_u32) } {
            VGPU_RPC_GOLDEN_PROCEED => GoldenPromoteAction::ProceedForward,
            VGPU_RPC_GOLDEN_EMULATED_OK => GoldenPromoteAction::EmulatedOk,
            _ => GoldenPromoteAction::TimeoutFail,
        }
    }
    fn ctrl_golden_promote_record(
        &mut self,
        bid: u16,
        is_sys: bool,
        gpa: u64,
        hdma: u64,
        sz: u64,
    ) -> Option<u64> {
        let mut pf_pa: u64 = 0;
        // SAFETY: Valid C callback and writable `pf_pa` pointer.
        let rc = unsafe {
            (self.ctrl_golden_promote_record)(
                self.ctx,
                bid,
                u32::from(is_sys),
                gpa,
                hdma,
                sz,
                &raw mut pf_pa,
            )
        };
        (rc == 0).then_some(pf_pa)
    }
    fn ctrl_golden_promote_abort(&mut self, firmware_visible: bool) {
        // SAFETY: Valid C callback.
        unsafe { (self.ctrl_golden_promote_abort)(self.ctx, u32::from(firmware_visible)) };
    }
    fn ctrl_sync_vas(&mut self, mark_bar1_pts_dirty: bool) {
        // SAFETY: Valid C callback.
        unsafe { (self.ctrl_sync_vas)(self.ctx, u32::from(mark_bar1_pts_dirty)) };
    }
    fn ctrl_query_unbound_tokens(&mut self) {
        // SAFETY: Valid C callback.
        unsafe { (self.ctrl_query_unbound_tokens)(self.ctx) };
    }
    fn ctrl_bind_work_token(&mut self, hc: u32, ho: u32, host_tok: u32) -> Option<u32> {
        let mut out_gt: u32 = host_tok;
        // SAFETY: Valid C callback.
        let found = unsafe {
            (self.ctrl_bind_work_token)(self.ctx, hc, ho, host_tok, &raw mut out_gt) != 0
        };
        if found { Some(out_gt) } else { None }
    }
    fn free_check_emul_golden(&mut self, hr: u32, ho: u32) -> bool {
        // SAFETY: Valid C callback.
        unsafe { (self.free_check_emul_golden)(self.ctx, hr, ho) != 0 }
    }
    fn free_commit(&mut self, hr: u32, hp: u32, ho: u32, host_hr: u32) {
        // SAFETY: Valid C callback.
        unsafe { (self.free_commit)(self.ctx, hr, hp, ho, host_hr) };
    }
    fn set_pd_prepare_and_mirror(
        &mut self,
        hc: u32,
        hvas: u32,
        gpa: u64,
        pdb_sys: bool,
    ) -> Option<(i32, u64)> {
        let mut slot: i32 = -1;
        let mut dma: u64 = 0;
        // SAFETY: Valid C callback.
        let rc = unsafe {
            (self.set_pd_prepare_and_mirror)(
                self.ctx,
                hc,
                hvas,
                gpa,
                u32::from(pdb_sys),
                &raw mut slot,
                &raw mut dma,
            )
        };
        if rc == 0 { Some((slot, dma)) } else { None }
    }
    fn set_pd_commit(
        &mut self,
        slot_idx: i32,
        hc: u32,
        hd: u32,
        hvas: u32,
        gpa: u64,
        pdb_sys: bool,
        mirror_dma: u64,
    ) {
        // SAFETY: Valid C callback.
        unsafe {
            (self.set_pd_commit)(
                self.ctx,
                slot_idx,
                hc,
                hd,
                hvas,
                gpa,
                u32::from(pdb_sys),
                mirror_dma,
            );
        }
    }
    fn unset_pd_commit(&mut self, hc: u32, hvas: u32) {
        // SAFETY: Valid C callback.
        unsafe { (self.unset_pd_commit)(self.ctx, hc, hvas) };
    }
}

/// Legacy v1 GSP-RM RPC mediator preserving the original 128-entry `inst_snap` ABI contract.
/// Callers supporting >128 channels MUST use [`vgpu_mdev_handle_rpc_v2`] with explicit `inst_cap`.
///
/// # Safety
/// `cfg`, `ops`, `inst_snap` (128 `u64`s), `req` (`req_len` bytes),
/// `tx` (`tx_cap` bytes), and `rsp` (`rsp_cap` bytes) must be valid pointers
/// with disjoint `tx` and `rsp` buffers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_mdev_handle_rpc_v1(
    cfg: *const VgpuRpcVmCfgC,
    ops: *const VgpuRpcMedOpsC,
    inst_snap: *mut u64,
    fn_num: u32,
    rpc_seq: u32,
    req: *const u8,
    req_len: usize,
    tx: *mut u8,
    tx_cap: usize,
    rsp: *mut u8,
    rsp_cap: usize,
) -> i32 {
    // SAFETY: Caller upholds the legacy v1 128-entry `inst_snap` contract.
    unsafe {
        mdev_handle_rpc_inner(
            cfg,
            ops,
            None,
            inst_snap,
            false,
            fn_num,
            rpc_seq,
            req,
            req_len,
            tx,
            tx_cap,
            rsp,
            rsp_cap,
        )
    }
}

/// Top-level Rust GSP-RM RPC mediator requiring full `RPC_MAX_CHAN_INSTS` (`256`) `inst_snap` capacity
/// and an optional checked `UPDATE_BAR_PDE` callback to propagate BAR1 rejection errors to the guest.
///
/// # Safety
/// `cfg`, `ops`, `inst_snap` (`256` `u64`s), `req` (`req_len` bytes),
/// `tx` (`tx_cap` bytes), and `rsp` (`rsp_cap` bytes) must be valid pointers
/// with disjoint `tx` and `rsp` buffers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_mdev_handle_rpc_v2(
    cfg: *const VgpuRpcVmCfgC,
    ops: *const VgpuRpcMedOpsC,
    on_update_bar_pde_checked: Option<VgpuRpcUpdateBarPdeCheckedFn>,
    inst_snap: *mut u64,
    inst_cap: u32,
    fn_num: u32,
    rpc_seq: u32,
    req: *const u8,
    req_len: usize,
    tx: *mut u8,
    tx_cap: usize,
    rsp: *mut u8,
    rsp_cap: usize,
) -> i32 {
    let Ok(icap) = usize::try_from(inst_cap) else {
        return VGPU_ERR_INVAL;
    };
    if icap != RPC_MAX_CHAN_INSTS {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: `icap == RPC_MAX_CHAN_INSTS` validated above.
    unsafe {
        mdev_handle_rpc_inner(
            cfg,
            ops,
            on_update_bar_pde_checked,
            inst_snap,
            true,
            fn_num,
            rpc_seq,
            req,
            req_len,
            tx,
            tx_cap,
            rsp,
            rsp_cap,
        )
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
unsafe fn mdev_handle_rpc_inner(
    cfg: *const VgpuRpcVmCfgC,
    ops: *const VgpuRpcMedOpsC,
    on_update_bar_pde_checked: Option<VgpuRpcUpdateBarPdeCheckedFn>,
    inst_snap: *mut u64,
    use_v2_256: bool,
    fn_num: u32,
    rpc_seq: u32,
    req: *const u8,
    req_len: usize,
    tx: *mut u8,
    tx_cap: usize,
    rsp: *mut u8,
    rsp_cap: usize,
) -> i32 {
    if cfg.is_null()
        || !cfg.is_aligned()
        || ops.is_null()
        || !ops.is_aligned()
        || inst_snap.is_null()
        || !inst_snap.is_aligned()
        || tx.is_null()
        || rsp.is_null()
    {
        return VGPU_ERR_INVAL;
    }
    if req_len > 0 && req.is_null() {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: `cfg` and `ops` validated non-null and aligned.
    let c_cfg = unsafe { ptr::read(cfg) };
    // SAFETY: `ops` validated non-null and aligned.
    let c_ops = unsafe { ptr::read(ops) };

    let (
        Some(post_reply),
        Some(host_raw_rpc),
        Some(copy_static_info_snapshot),
        Some(remap_handle_in),
        Some(is_internal_handle),
        Some(pin_gpa),
        Some(pin_contig_or_dma),
        Some(snapshot_insts),
        Some(on_update_bar_pde),
        Some(on_unload_guest),
        Some(alloc_root_has_slot),
        Some(alloc_root_commit),
        Some(alloc_chan_has_slot),
        Some(alloc_chan_commit),
        Some(alloc_tsg_commit),
        Some(alloc_engine_pre),
        Some(alloc_engine_post),
        Some(ctrl_singleton_acquire),
        Some(ctrl_singleton_finish),
        Some(ctrl_vas_copy_reserved_pdes),
        Some(ctrl_golden_promote_try),
        Some(ctrl_golden_promote_record),
        Some(ctrl_golden_promote_abort),
        Some(ctrl_sync_vas),
        Some(ctrl_query_unbound_tokens),
        Some(ctrl_bind_work_token),
        Some(free_check_emul_golden),
        Some(free_commit),
        Some(set_pd_prepare_and_mirror),
        Some(set_pd_commit),
        Some(unset_pd_commit),
    ) = (
        c_ops.post_reply,
        c_ops.host_raw_rpc,
        c_ops.copy_static_info_snapshot,
        c_ops.remap_handle_in,
        c_ops.is_internal_handle,
        c_ops.pin_gpa,
        c_ops.pin_contig_or_dma,
        c_ops.snapshot_insts,
        c_ops.on_update_bar_pde,
        c_ops.on_unload_guest,
        c_ops.alloc_root_has_slot,
        c_ops.alloc_root_commit,
        c_ops.alloc_chan_has_slot,
        c_ops.alloc_chan_commit,
        c_ops.alloc_tsg_commit,
        c_ops.alloc_engine_pre,
        c_ops.alloc_engine_post,
        c_ops.ctrl_singleton_acquire,
        c_ops.ctrl_singleton_finish,
        c_ops.ctrl_vas_copy_reserved_pdes,
        c_ops.ctrl_golden_promote_try,
        c_ops.ctrl_golden_promote_record,
        c_ops.ctrl_golden_promote_abort,
        c_ops.ctrl_sync_vas,
        c_ops.ctrl_query_unbound_tokens,
        c_ops.ctrl_bind_work_token,
        c_ops.free_check_emul_golden,
        c_ops.free_commit,
        c_ops.set_pd_prepare_and_mirror,
        c_ops.set_pd_commit,
        c_ops.unset_pd_commit,
    )
    else {
        return VGPU_ERR_INVAL;
    };

    let req_slice: &[u8] = if req_len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `req` points to `req_len` readable bytes.
        unsafe { slice::from_raw_parts(req, req_len) }
    };
    // SAFETY: Caller guarantees `tx` points to `tx_cap` writable bytes disjoint from `req`/`rsp`.
    let tx_slice = unsafe { slice::from_raw_parts_mut(tx, tx_cap) };
    // SAFETY: Caller guarantees `rsp` points to `rsp_cap` writable bytes disjoint from `req`/`tx`.
    let rsp_slice = unsafe { slice::from_raw_parts_mut(rsp, rsp_cap) };

    let Some(profile) = profile_from_id(c_cfg.profile_id) else {
        return VGPU_ERR_DENIED;
    };
    let vm_cfg = RpcVmCfg {
        profile,
        vm_id: c_cfg.vm_id,
        handle_prefix: c_cfg.handle_prefix,
        slice: VramSlice {
            base: c_cfg.slice_base,
            size: c_cfg.slice_size,
        },
        guest_bar1_bytes: c_cfg.guest_bar1_bytes,
        has_rusd: c_cfg.has_rusd != 0,
        rusd_dma: c_cfg.rusd_dma,
    };

    let mut rust_ops = CRpcOps {
        ctx: c_ops.ctx,
        post_reply,
        host_raw_rpc,
        copy_static_info_snapshot,
        remap_handle_in,
        is_internal_handle,
        pin_gpa,
        pin_contig_or_dma,
        snapshot_insts,
        on_update_bar_pde,
        on_update_bar_pde_checked,
        on_unload_guest,
        alloc_root_has_slot,
        alloc_root_commit,
        alloc_chan_has_slot,
        alloc_chan_commit,
        alloc_tsg_commit,
        alloc_engine_pre,
        alloc_engine_post,
        ctrl_singleton_acquire,
        ctrl_singleton_finish,
        ctrl_vas_copy_reserved_pdes,
        ctrl_golden_promote_try,
        ctrl_golden_promote_record,
        ctrl_golden_promote_abort,
        ctrl_sync_vas,
        ctrl_query_unbound_tokens,
        ctrl_bind_work_token,
        free_check_emul_golden,
        free_commit,
        set_pd_prepare_and_mirror,
        set_pd_commit,
        unset_pd_commit,
        alloc_chan_prep_shadow: c_ops.alloc_chan_prep_shadow,
        alloc_chan_abort_shadow: c_ops.alloc_chan_abort_shadow,
        is_shadowed_chan: c_ops.is_shadowed_chan,
        lookup_tsg_eng_type: c_ops.lookup_tsg_eng_type,
        alloc_tsg_has_slot: c_ops.alloc_tsg_has_slot,
    };

    if use_v2_256 {
        // SAFETY: Caller guarantees `inst_snap` points to `RPC_MAX_CHAN_INSTS` (256) writable `u64`s.
        let inst_arr = unsafe { &mut *inst_snap.cast::<[u64; RPC_MAX_CHAN_INSTS]>() };
        mdev_handle_rpc_v2(
            &vm_cfg, &mut rust_ops, inst_arr, fn_num, rpc_seq, req_slice, tx_slice, rsp_slice,
        );
    } else {
        // SAFETY: Caller guarantees `inst_snap` points to `RPC_MAX_CHAN_INSTS_V1` (128) writable `u64`s.
        let inst_arr = unsafe { &mut *inst_snap.cast::<[u64; RPC_MAX_CHAN_INSTS_V1]>() };
        mdev_handle_rpc_v1(
            &vm_cfg, &mut rust_ops, inst_arr, fn_num, rpc_seq, req_slice, tx_slice, rsp_slice,
        );
    }
    VGPU_OK
}

/// Verus-proved guest work submit token derivation.
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_rpc_guest_work_token_v1(flags: u32, host_tok: u32) -> u32 {
    compute_guest_work_token(flags, host_tok)
}

/// Verus-proved `GET_GSP_STATIC_INFO` slice patcher.
///
/// # Safety
/// `buf` must point to `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_rpc_patch_static_info_v1(
    buf: *mut u8,
    len: usize,
    slice_size: u64,
) -> i32 {
    if buf.is_null() || len == 0 {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: Caller guarantees `buf` points to `len` writable bytes.
    let s = unsafe { slice::from_raw_parts_mut(buf, len) };
    if patch_gsp_static_info(s, slice_size) {
        VGPU_OK
    } else {
        VGPU_ERR_INVAL
    }
}

/// Verus-proved `BUS_GET_PCI_BAR_INFO` (`0x20801803`) BAR1 clamp.
///
/// # Safety
/// `buf` must point to `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_rpc_patch_pci_bar1_v1(
    buf: *mut u8,
    len: usize,
    guest_bar1_bytes: u64,
) -> u32 {
    if buf.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `buf` points to `len` writable bytes.
    let s = unsafe { slice::from_raw_parts_mut(buf, len) };
    u32::from(patch_pci_bar1_info(s, guest_bar1_bytes))
}

/// Verus-proved guest `ALLOC_ROOT` handle validation & prefix rewrite.
///
/// # Safety
/// `out_host_hc` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_rpc_validate_root_handle_v1(
    hc: u32,
    handle_prefix: u32,
    is_internal: u32,
    out_host_hc: *mut u32,
) -> i32 {
    if out_host_hc.is_null() || !out_host_hc.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    if let Some(h) = validate_guest_root_alloc_handle(hc, handle_prefix, is_internal != 0) {
        // SAFETY: `out_host_hc` validated non-null and aligned.
        unsafe { ptr::write(out_host_hc, h) };
        VGPU_OK
    } else {
        // SAFETY: `out_host_hc` validated non-null and aligned.
        unsafe { ptr::write(out_host_hc, 0) };
        VGPU_ERR_DENIED
    }
}

/// Verus-proved per-VM USERD page bank remapping.
///
/// # Safety
/// `out_host_cflags` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_rpc_remap_chan_upg_v1(
    cflags: u32,
    vm_id: u32,
    out_host_cflags: *mut u32,
) -> i32 {
    if out_host_cflags.is_null() || !out_host_cflags.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    if let Some((hc, _)) = remap_chan_upg(cflags, vm_id) {
        // SAFETY: `out_host_cflags` validated non-null and aligned.
        unsafe { ptr::write(out_host_cflags, hc) };
        VGPU_OK
    } else {
        VGPU_ERR_DENIED
    }
}

/// Verus-proved per-VM ChID bank remapping.
///
/// # Safety
/// `out_host_chid` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_rpc_remap_chan_chid_v1(
    chid: u32,
    vm_id: u32,
    out_host_chid: *mut u32,
) -> i32 {
    if out_host_chid.is_null() || !out_host_chid.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    if let Some((hc, _)) = remap_chan_chid(chid, vm_id) {
        // SAFETY: `out_host_chid` validated non-null and aligned.
        unsafe { ptr::write(out_host_chid, hc) };
        VGPU_OK
    } else {
        VGPU_ERR_DENIED
    }
}

/// Verus-proved RPC FBMEM buffer validation + Astra C1 `inst_base` exclusion.
///
/// # Safety
/// If `inst_cnt > 0`, `insts` must point to `inst_cnt` readable `u64`s.
/// `out_hfb` must be non-null and aligned.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_rpc_validate_fb_buf_v1(
    slice_base: u64,
    slice_size: u64,
    gpa: u64,
    esz: u64,
    check_inst: u32,
    insts: *const u64,
    inst_cnt: u32,
    out_hfb: *mut u64,
) -> i32 {
    if out_hfb.is_null() || !out_hfb.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    let Ok(ic) = usize::try_from(inst_cnt) else {
        return VGPU_ERR_INVAL;
    };
    let inst_slice: &[u64] = if ic == 0 {
        &[]
    } else if insts.is_null() || !insts.is_aligned() {
        return VGPU_ERR_INVAL;
    } else {
        // SAFETY: Caller guarantees `insts` points to `ic` readable `u64`s.
        unsafe { slice::from_raw_parts(insts, ic) }
    };
    let sl = VramSlice {
        base: slice_base,
        size: slice_size,
    };
    if let Some(h) = validate_rpc_fb_buf(sl, gpa, esz, check_inst != 0, inst_slice, ic) {
        // SAFETY: `out_hfb` validated non-null and aligned.
        unsafe { ptr::write(out_hfb, h) };
        VGPU_OK
    } else {
        // SAFETY: `out_hfb` validated non-null and aligned.
        unsafe { ptr::write(out_hfb, 0) };
        VGPU_ERR_DENIED
    }
}

/// Verus-proved physical-CE capability request predicate (`NVOS04_FLAGS_CHANNEL_DENY_PHYSICAL_MODE_CE`).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_rpc_chan_requests_phys_ce_v1(guest_flags: u32, eng_type: u32) -> u32 {
    u32::from(chan_requests_phys_ce(guest_flags, eng_type))
}

/// Verus-proved host channel privilege enforcement (`DENY_PHYSICAL_MODE_CE` + `DENY_AUTH_LEVEL_PRIV`).
///
/// # Safety
/// `out_host_flags` and `out_phys_ce_allowed` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_rpc_enforce_chan_flags_v1(
    guest_flags: u32,
    is_shadowed: u32,
    out_host_flags: *mut u32,
    out_phys_ce_allowed: *mut u32,
) -> i32 {
    if out_host_flags.is_null()
        || !out_host_flags.is_aligned()
        || out_phys_ce_allowed.is_null()
        || !out_phys_ce_allowed.is_aligned()
    {
        return VGPU_ERR_INVAL;
    }
    let dec = enforce_chan_alloc_flags(guest_flags, is_shadowed != 0);
    // SAFETY: `out_host_flags` validated non-null and aligned.
    unsafe {
        ptr::write(out_host_flags, dec.host_flags);
    }
    // SAFETY: `out_phys_ce_allowed` validated non-null and aligned.
    unsafe {
        ptr::write(out_phys_ce_allowed, u32::from(dec.phys_ce_allowed));
    }
    VGPU_OK
}

/// Canonical Verus-proved predicate: `1` iff `hcls` is a tracked root or supported
/// channel allocation class (Astra PR #4 Round-2 #1 single source of truth).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_rpc_is_tracked_alloc_class_v1(hcls: u32) -> u32 {
    u32::from(is_tracked_alloc_class(hcls))
}

/// Profile-gated Verus-proved tracked `GSP_RM_ALLOC` class predicate (`Root` or
/// supported `Channel` for `profile_id`; fail-closed `0` for unknown profiles).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_profile_is_tracked_alloc_v1(profile_id: u32, hcls: u32) -> u32 {
    u32::from(profile_is_tracked_alloc_class(
        profile_from_id(profile_id),
        hcls,
    ))
}

/// Profile-gated Verus-proved engine/object `GSP_RM_ALLOC` class kind tag:
/// `0` = other/denied, `1` = `EngineGr`, `2` = `EngineCe`, `3` = `EngineNvdec`,
/// `4` = `EngineNvenc`, `5` = `Root`, `6` = `Channel`.
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_profile_alloc_kind_v1(profile_id: u32, hcls: u32) -> u32 {
    match profile_classify_alloc_kind(profile_from_id(profile_id), hcls) {
        Some(AllocClassKind::EngineGr) => 1,
        Some(AllocClassKind::EngineCe) => 2,
        Some(AllocClassKind::EngineNvdec) => 3,
        Some(AllocClassKind::EngineNvenc) => 4,
        Some(AllocClassKind::Root) => 5,
        Some(AllocClassKind::Channel) => 6,
        _ => 0,
    }
}
