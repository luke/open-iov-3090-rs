//! Phase A in-the-chain transparent 1-VM passthrough proxy and Phase B
//! deny-by-default enforcement hook point.
//!
//! [`PassthroughProxy`] sits directly between the guest RPC queue and the host
//! GSP-RM transport ([`ProxyHostTransport`]):
//!
//! * In [`ProxyMode::RecordPassthrough`] (Phase A): forwards guest RPCs straight
//!   through to real GSP-RM with GPA->HPA translation hooks and 1:1 VRAM,
//!   recording every request, reply, alloc class, control command, BAR PDE,
//!   page directory, doorbell, and MMU invalidate via
//!   [`ProxyHostTransport::on_trace_event`].
//! * In [`ProxyMode::Enforced`] (Phase B): enforces the Inventory B §5
//!   deny-by-default allow-list for RPC functions, RM_ALLOC classes, and
//!   RM_CONTROL commands (returning `NV_ERR_NOT_SUPPORTED = 0x56` for denied
//!   calls) plus `VramSlice` bounds checks and `vgpu_core::rpc::control`
//!   `paramsSize` validation.

use vgpu_core::allowlist::{
    Action, PolicyMode, classify_alloc_class, classify_rm_control, decide_alloc_class,
    decide_rm_control, decide_rpc_fn,
};
use vgpu_core::range::range_ok;
use vgpu_core::rpc::control::ctrl_accept;
use vgpu_core::types::{OwnerKey, VramSlice, slice_ok};

use crate::rpc_codec::{ALLOC_HDR_SIZE, CTRL_HDR_SIZE, GspRmAllocMeta, GspRmControlMeta};
use crate::traits::HwError;

/// `NV_OK` status code.
pub const NV_OK: u32 = 0x0000_0000;
/// `NV_ERR_INVALID_ARGUMENT` status code.
pub const NV_ERR_INVALID_ARGUMENT: u32 = 0x0000_001f;
/// `NV_ERR_NOT_SUPPORTED` status code (deny-by-default refusal).
pub const NV_ERR_NOT_SUPPORTED: u32 = 0x0000_0056;

/// `NV_VGPU_MSG_FUNCTION_SET_GUEST_SYSTEM_INFO`.
pub const RPC_FN_SET_GUEST_SYSTEM_INFO: u32 = 1;
/// `NV_VGPU_MSG_FUNCTION_FREE`.
pub const RPC_FN_FREE: u32 = 10;
/// `NV_VGPU_MSG_FUNCTION_DUP_OBJECT`.
pub const RPC_FN_DUP_OBJECT: u32 = 21;
/// `NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER`.
pub const RPC_FN_UNLOADING_GUEST_DRIVER: u32 = 47;
/// `NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY`.
pub const RPC_FN_SET_PAGE_DIRECTORY: u32 = 54;
/// `NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO`.
pub const RPC_FN_GET_GSP_STATIC_INFO: u32 = 65;
/// `NV_VGPU_MSG_FUNCTION_UPDATE_BAR_PDE`.
pub const RPC_FN_UPDATE_BAR_PDE: u32 = 70;
/// `NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD` (guest->host request tail).
pub const RPC_FN_CONTINUATION_RECORD: u32 = 71;
/// `NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO`.
pub const RPC_FN_GSP_SET_SYSTEM_INFO: u32 = 72;
/// `NV_VGPU_MSG_FUNCTION_SET_REGISTRY`.
pub const RPC_FN_SET_REGISTRY: u32 = 73;
/// `NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL`.
pub const RPC_FN_GSP_RM_CONTROL: u32 = 76;
/// `NV_VGPU_MSG_FUNCTION_UNSET_PAGE_DIRECTORY`.
pub const RPC_FN_UNSET_PAGE_DIRECTORY: u32 = 79;
/// `NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC`.
pub const RPC_FN_GSP_RM_ALLOC: u32 = 103;

/// VGX protocol major version returned by `SET_GUEST_SYSTEM_INFO` (`0x29`).
pub const VGX_VERSION_MAJOR: u32 = 0x29;
/// VGX protocol minor version returned by `SET_GUEST_SYSTEM_INFO` (`0x0C`).
pub const VGX_VERSION_MINOR: u32 = 0x0c;

/// Byte length of the GA102 `570.144` `GspStaticConfigInfo` payload.
pub const STATIC_INFO_LEN: usize = 1656;

/// Operating mode of [`PassthroughProxy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyMode {
    /// Phase A: transparent 1-VM passthrough recording every request/reply/trap.
    RecordPassthrough,
    /// Phase B: deny-by-default allow-list and VRAM slice enforcement.
    Enforced,
}

/// How the proxy handled an intercepted guest operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyDisposition {
    /// Forwarded to real GSP-RM via [`ProxyHostTransport::forward_rpc`].
    Forwarded,
    /// Handled locally by the proxy and replied to the guest.
    Emulated,
    /// Consumed silently with no reply (fns 71, 72, 73).
    Consumed,
    /// Rejected by policy or validation (`NV_ERR_NOT_SUPPORTED` / `NV_ERR_INVALID_ARGUMENT`).
    Denied,
}

/// Category of trace event emitted to [`ProxyHostTransport::on_trace_event`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyTraceKind {
    /// Guest RPC request/reply.
    Rpc,
    /// Guest channel doorbell trap (`0x810090` / `0xBB0090`).
    Doorbell,
    /// Guest `MMU_INVALIDATE` trap (`0x30b0` / `0xB830b0`).
    MmuInvalidate,
    /// Guest `UPDATE_BAR_PDE` root update.
    BarPde,
    /// Guest `SET_PAGE_DIRECTORY` / `UNSET_PAGE_DIRECTORY` PDB update.
    PageDirectory,
}

/// Structured trace record passed to [`ProxyHostTransport::on_trace_event`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProxyTraceEvent {
    /// Event category.
    pub kind: ProxyTraceKind,
    /// RPC function number (or `0` for non-RPC traps).
    pub fn_num: u32,
    /// Alloc `hClass`, control `cmd`, doorbell `token`, or `0`.
    pub class_or_cmd: u32,
    /// NV status code (`0` = `NV_OK`, `0x56` = `NV_ERR_NOT_SUPPORTED`).
    pub status: u32,
    /// Request byte length (or `0` for traps).
    pub req_len: u32,
    /// Reply byte length (or `0` for no-reply / traps).
    pub reply_len: u32,
    /// Disposition taken by the proxy.
    pub how: ProxyDisposition,
}

/// Reply returned by [`ProxyHostTransport::forward_rpc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardedReply {
    /// NV status returned by host GSP-RM.
    pub status: u32,
    /// Number of payload bytes written into `reply_buf`.
    pub len: usize,
}

/// Reply produced by [`PassthroughProxy::handle_guest_rpc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyRpcReply {
    /// Do not enqueue a status-queue reply (fns 71, 72, 73).
    NoReply,
    /// Enqueue a status-queue reply with `status` and `len` payload bytes in `reply_buf`.
    Reply {
        /// NV status code to write into `rpc_result`.
        status: u32,
        /// Number of payload bytes written into `reply_buf`.
        len: usize,
    },
}

/// Live traffic counters tracked by [`PassthroughProxy`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProxyStats {
    /// Total guest RPC requests received.
    pub total_guest_reqs: u64,
    /// Guest RPC requests forwarded to host GSP-RM.
    pub forwarded_count: u64,
    /// Guest RPC requests emulated or consumed locally.
    pub emulated_count: u64,
    /// Guest RPC requests denied by allow-list or validation.
    pub denied_count: u64,
    /// Guest doorbell traps observed.
    pub doorbell_count: u64,
    /// Guest `MMU_INVALIDATE` traps observed.
    pub mmu_invalidate_count: u64,
}

/// Byte offsets of the 64-bit FB geometry fields inside a captured
/// `GspStaticConfigInfo` (`fn 65`) payload that must be rewritten to the
/// guest's VRAM slice size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticInfoFbOffsets {
    /// Byte offset of the 64-bit total framebuffer length field.
    pub fb_length_off: usize,
    /// Byte offset of the 64-bit usable framebuffer size field.
    pub fb_usable_off: usize,
}

impl StaticInfoFbOffsets {
    /// Default offsets for the proxy's built-in GA102 template layout.
    pub const DEFAULT: Self = Self { fb_length_off: 0x0000, fb_usable_off: 0x0008 };
}

/// Host transport and trace sink decoupled from kernel FFI and `gtrace`.
pub trait ProxyHostTransport {
    /// Forward a guest RPC payload to real GSP-RM, writing the host reply into `reply_buf`.
    fn forward_rpc(
        &mut self,
        fn_num: u32,
        req_payload: &[u8],
        reply_buf: &mut [u8],
    ) -> Result<ForwardedReply, HwError>;

    /// Pin and translate a guest physical address range `[gpa, gpa + len)` to a
    /// host physical / DMA IOVA address for `owner`.
    fn pin_guest_gpa(&mut self, owner: OwnerKey, gpa: u64, len: u64) -> Result<u64, HwError>;

    /// Record a structured trace event (e.g. into a golden trace ring).
    fn on_trace_event(&mut self, event: ProxyTraceEvent);
}

/// Phase A transparent 1-VM passthrough proxy / Phase B enforcing dispatcher.
#[derive(Debug)]
pub struct PassthroughProxy<T: ProxyHostTransport> {
    owner: OwnerKey,
    slice: VramSlice,
    mode: ProxyMode,
    transport: T,
    stats: ProxyStats,
    bar2_root_pde: Option<u64>,
    last_guest_pdb: Option<u64>,
    events_quiesced: bool,
    static_info: [u8; STATIC_INFO_LEN],
    static_info_len: usize,
    fb_offsets: StaticInfoFbOffsets,
}

impl<T: ProxyHostTransport> PassthroughProxy<T> {
    /// Create a new proxy for `(owner, slice)` in `mode` backed by `transport`.
    ///
    /// Fails with [`HwError::InvalidParam`] if `owner.vm.0 == 0` or `slice`
    /// violates [`slice_ok`].
    pub fn new(
        owner: OwnerKey,
        slice: VramSlice,
        mode: ProxyMode,
        transport: T,
    ) -> Result<Self, HwError> {
        if owner.vm.0 == 0 || !slice_ok(slice) {
            return Err(HwError::InvalidParam);
        }
        let mut static_info = [0u8; STATIC_INFO_LEN];
        patch_static_info_fb(&mut static_info, StaticInfoFbOffsets::DEFAULT, slice.size);
        Ok(Self {
            owner,
            slice,
            mode,
            transport,
            stats: ProxyStats::default(),
            bar2_root_pde: None,
            last_guest_pdb: None,
            events_quiesced: false,
            static_info,
            static_info_len: STATIC_INFO_LEN,
            fb_offsets: StaticInfoFbOffsets::DEFAULT,
        })
    }

    /// Load a captured GA102 `GET_GSP_STATIC_INFO` blob and the byte offsets of
    /// its FB geometry fields so every guest `fn 65` reply rewrites FB size to
    /// `self.slice.size`.
    pub fn load_captured_static_info(
        &mut self,
        blob: &[u8],
        fb_offsets: StaticInfoFbOffsets,
    ) -> Result<(), HwError> {
        if blob.is_empty() || blob.len() > STATIC_INFO_LEN {
            return Err(HwError::BufferTooSmall);
        }
        self.static_info = [0u8; STATIC_INFO_LEN];
        let Some(dst) = self.static_info.get_mut(..blob.len()) else {
            return Err(HwError::BufferTooSmall);
        };
        dst.copy_from_slice(blob);
        self.static_info_len = blob.len();
        self.fb_offsets = fb_offsets;
        Ok(())
    }

    /// Current operating mode.
    #[must_use]
    pub fn mode(&self) -> ProxyMode {
        self.mode
    }

    /// Switch between [`ProxyMode::RecordPassthrough`] and [`ProxyMode::Enforced`].
    pub fn set_mode(&mut self, mode: ProxyMode) {
        self.mode = mode;
    }

    /// Owning VM key.
    #[must_use]
    pub fn owner(&self) -> OwnerKey {
        self.owner
    }

    /// Assigned VRAM slice.
    #[must_use]
    pub fn slice(&self) -> VramSlice {
        self.slice
    }

    /// Live traffic statistics.
    #[must_use]
    pub fn stats(&self) -> ProxyStats {
        self.stats
    }

    /// Most recently recorded BAR2 root PDE from `fn 70` (`UPDATE_BAR_PDE`).
    #[must_use]
    pub fn bar2_root_pde(&self) -> Option<u64> {
        self.bar2_root_pde
    }

    /// Most recently recorded guest page-directory base from `fn 54` (`SET_PAGE_DIRECTORY`).
    #[must_use]
    pub fn last_guest_pdb(&self) -> Option<u64> {
        self.last_guest_pdb
    }

    /// Returns `true` while host->guest event posts are permitted (cleared by `fn 47`).
    #[must_use]
    pub fn events_enabled(&self) -> bool {
        !self.events_quiesced
    }

    /// Borrow the underlying host transport.
    #[must_use]
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Mutably borrow the underlying host transport.
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Translate and pin a guest physical address range via the transport hook.
    pub fn translate_guest_gpa(&mut self, gpa: u64, len: u64) -> Result<u64, HwError> {
        self.transport.pin_guest_gpa(self.owner, gpa, len)
    }

    /// Relocate a guest VRAM offset `[guest_off, guest_off + len)` into the VM's
    /// physical VRAM slice with wrap-safe bounds checking.
    pub fn translate_guest_vram(&self, guest_off: u64, len: u64) -> Result<u64, HwError> {
        if !range_ok(guest_off, len, self.slice.size) {
            return Err(HwError::InvalidParam);
        }
        self.slice
            .base
            .checked_add(guest_off)
            .ok_or(HwError::InvalidParam)
    }

    /// Record a guest channel doorbell trap (`0x810090` / `0xBB0090`).
    pub fn on_doorbell(&mut self, token: u32) {
        self.stats.doorbell_count = self.stats.doorbell_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::Doorbell,
            fn_num: 0,
            class_or_cmd: token,
            status: NV_OK,
            req_len: 0,
            reply_len: 0,
            how: ProxyDisposition::Forwarded,
        });
    }

    /// Record a guest `MMU_INVALIDATE` trap (`0x30b0` / `0xB830b0`).
    pub fn on_mmu_invalidate(&mut self, pdb_reg: u32) {
        self.stats.mmu_invalidate_count = self.stats.mmu_invalidate_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::MmuInvalidate,
            fn_num: 0,
            class_or_cmd: pdb_reg,
            status: NV_OK,
            req_len: 0,
            reply_len: 0,
            how: ProxyDisposition::Emulated,
        });
    }

    fn policy_mode(&self) -> PolicyMode {
        match self.mode {
            ProxyMode::RecordPassthrough => PolicyMode::PassthroughRecord,
            ProxyMode::Enforced => PolicyMode::Enforced,
        }
    }

    /// Process one guest GSP-RM RPC request payload and populate `reply_buf`.
    pub fn handle_guest_rpc(
        &mut self,
        fn_num: u32,
        req_payload: &[u8],
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        self.stats.total_guest_reqs = self.stats.total_guest_reqs.saturating_add(1);
        let req_len = u32::try_from(req_payload.len()).unwrap_or(u32::MAX);

        let fn_dec = decide_rpc_fn(self.policy_mode(), fn_num);
        if fn_dec.action == Action::Deny {
            return Ok(self.deny_rpc(fn_num, 0, req_len, NV_ERR_NOT_SUPPORTED));
        }

        match fn_num {
            RPC_FN_GSP_SET_SYSTEM_INFO | RPC_FN_SET_REGISTRY | RPC_FN_CONTINUATION_RECORD => {
                self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
                self.transport.on_trace_event(ProxyTraceEvent {
                    kind: ProxyTraceKind::Rpc,
                    fn_num,
                    class_or_cmd: 0,
                    status: NV_OK,
                    req_len,
                    reply_len: 0,
                    how: ProxyDisposition::Consumed,
                });
                Ok(ProxyRpcReply::NoReply)
            }
            RPC_FN_SET_GUEST_SYSTEM_INFO => self.handle_set_guest_system_info(req_len, reply_buf),
            RPC_FN_GET_GSP_STATIC_INFO => self.handle_get_static_info(req_len, reply_buf),
            RPC_FN_UPDATE_BAR_PDE => Ok(self.handle_update_bar_pde(req_payload, req_len)),
            RPC_FN_SET_PAGE_DIRECTORY | RPC_FN_UNSET_PAGE_DIRECTORY => {
                self.handle_page_directory(fn_num, req_payload, req_len, reply_buf)
            }
            RPC_FN_GSP_RM_ALLOC => self.handle_rm_alloc(req_payload, req_len, reply_buf),
            RPC_FN_GSP_RM_CONTROL => self.handle_rm_control(req_payload, req_len, reply_buf),
            RPC_FN_FREE | RPC_FN_DUP_OBJECT => {
                self.forward_and_trace(fn_num, 0, req_payload, req_len, reply_buf)
            }
            RPC_FN_UNLOADING_GUEST_DRIVER => {
                self.handle_unloading(fn_dec.action, req_payload, req_len, reply_buf)
            }
            _ => self.forward_and_trace(fn_num, 0, req_payload, req_len, reply_buf),
        }
    }

    fn handle_set_guest_system_info(
        &mut self,
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        write_le_u32(reply_buf, 0, VGX_VERSION_MAJOR)?;
        write_le_u32(reply_buf, 4, VGX_VERSION_MINOR)?;
        self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::Rpc,
            fn_num: RPC_FN_SET_GUEST_SYSTEM_INFO,
            class_or_cmd: 0,
            status: NV_OK,
            req_len,
            reply_len: 8,
            how: ProxyDisposition::Emulated,
        });
        Ok(ProxyRpcReply::Reply { status: NV_OK, len: 8 })
    }

    fn handle_get_static_info(
        &mut self,
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        let len = self.static_info_len;
        let Some(src) = self.static_info.get(..len) else {
            return Err(HwError::BufferTooSmall);
        };
        let Some(dst) = reply_buf.get_mut(..len) else {
            return Err(HwError::BufferTooSmall);
        };
        dst.copy_from_slice(src);
        patch_static_info_fb(dst, self.fb_offsets, self.slice.size);

        self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::Rpc,
            fn_num: RPC_FN_GET_GSP_STATIC_INFO,
            class_or_cmd: 0,
            status: NV_OK,
            req_len,
            reply_len: u32::try_from(len).unwrap_or(u32::MAX),
            how: ProxyDisposition::Emulated,
        });
        Ok(ProxyRpcReply::Reply { status: NV_OK, len })
    }

    fn handle_update_bar_pde(&mut self, req_payload: &[u8], req_len: u32) -> ProxyRpcReply {
        // `rpc_update_bar_pde_v15_00`: barType @0 (u32), entryValue @8 (u64).
        let entry_value = read_le_u64(req_payload, 8)
            .or_else(|| read_le_u64(req_payload, 0))
            .unwrap_or(0);
        let bar_type = read_le_u32(req_payload, 0).unwrap_or(0);
        self.bar2_root_pde = Some(entry_value);

        self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::BarPde,
            fn_num: RPC_FN_UPDATE_BAR_PDE,
            class_or_cmd: bar_type,
            status: NV_OK,
            req_len,
            reply_len: 0,
            how: ProxyDisposition::Emulated,
        });
        ProxyRpcReply::Reply { status: NV_OK, len: 0 }
    }

    fn handle_page_directory(
        &mut self,
        fn_num: u32,
        req_payload: &[u8],
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        // `rpc_set_page_directory`: hClient @0, hDevice @4, pasid @8, physAddress @16.
        if fn_num == RPC_FN_SET_PAGE_DIRECTORY {
            let pdb = read_le_u64(req_payload, 16)
                .or_else(|| read_le_u64(req_payload, 8))
                .unwrap_or(0);
            self.last_guest_pdb = Some(pdb);
        } else {
            self.last_guest_pdb = None;
        }

        let fwd = self.transport.forward_rpc(fn_num, req_payload, reply_buf)?;
        self.stats.forwarded_count = self.stats.forwarded_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::PageDirectory,
            fn_num,
            class_or_cmd: 0,
            status: fwd.status,
            req_len,
            reply_len: u32::try_from(fwd.len).unwrap_or(u32::MAX),
            how: ProxyDisposition::Forwarded,
        });
        Ok(ProxyRpcReply::Reply { status: fwd.status, len: fwd.len })
    }

    fn handle_rm_alloc(
        &mut self,
        req_payload: &[u8],
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        // `rpc_gsp_rm_alloc_v03_00`: 32-byte header (`hClass @12`, `paramsSize @20`).
        // Reject truncated payloads rather than defaulting missing fields to 0.
        let Some(meta) = GspRmAllocMeta::decode(req_payload) else {
            return Ok(self.deny_rpc(
                RPC_FN_GSP_RM_ALLOC,
                0,
                req_len,
                NV_ERR_INVALID_ARGUMENT,
            ));
        };
        let declared_total = usize::try_from(meta.params_size)
            .ok()
            .and_then(|psz| ALLOC_HDR_SIZE.checked_add(psz));
        if declared_total.is_none_or(|total| total > req_payload.len()) {
            return Ok(self.deny_rpc(
                RPC_FN_GSP_RM_ALLOC,
                meta.h_class,
                req_len,
                NV_ERR_INVALID_ARGUMENT,
            ));
        }

        let dec = decide_alloc_class(self.policy_mode(), meta.h_class);
        match dec.action {
            Action::Deny => Ok(self.deny_rpc(
                RPC_FN_GSP_RM_ALLOC,
                meta.h_class,
                req_len,
                NV_ERR_NOT_SUPPORTED,
            )),
            Action::Emulate => {
                self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
                self.transport.on_trace_event(ProxyTraceEvent {
                    kind: ProxyTraceKind::Rpc,
                    fn_num: RPC_FN_GSP_RM_ALLOC,
                    class_or_cmd: meta.h_class,
                    status: NV_OK,
                    req_len,
                    reply_len: 0,
                    how: ProxyDisposition::Emulated,
                });
                Ok(ProxyRpcReply::Reply { status: NV_OK, len: 0 })
            }
            Action::Forward => self.forward_and_trace(
                RPC_FN_GSP_RM_ALLOC,
                meta.h_class,
                req_payload,
                req_len,
                reply_buf,
            ),
        }
    }

    fn handle_rm_control(
        &mut self,
        req_payload: &[u8],
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        // `rpc_gsp_rm_control_v03_00`: 24-byte header (`cmd @8`, `paramsSize @16`)
        // followed by `paramsSize` parameter bytes.
        let Some(meta) = GspRmControlMeta::decode(req_payload) else {
            return Ok(self.deny_rpc(
                RPC_FN_GSP_RM_CONTROL,
                0,
                req_len,
                NV_ERR_INVALID_ARGUMENT,
            ));
        };
        let declared_total = usize::try_from(meta.params_size)
            .ok()
            .and_then(|psz| CTRL_HDR_SIZE.checked_add(psz));
        if !ctrl_accept(meta.params_size)
            || declared_total.is_none_or(|total| total > req_payload.len())
        {
            return Ok(self.deny_rpc(
                RPC_FN_GSP_RM_CONTROL,
                meta.cmd,
                req_len,
                NV_ERR_INVALID_ARGUMENT,
            ));
        }

        let dec = decide_rm_control(self.policy_mode(), meta.cmd);
        match dec.action {
            Action::Deny => Ok(self.deny_rpc(
                RPC_FN_GSP_RM_CONTROL,
                meta.cmd,
                req_len,
                NV_ERR_NOT_SUPPORTED,
            )),
            Action::Emulate => {
                self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
                self.transport.on_trace_event(ProxyTraceEvent {
                    kind: ProxyTraceKind::Rpc,
                    fn_num: RPC_FN_GSP_RM_CONTROL,
                    class_or_cmd: meta.cmd,
                    status: NV_OK,
                    req_len,
                    reply_len: 0,
                    how: ProxyDisposition::Emulated,
                });
                Ok(ProxyRpcReply::Reply { status: NV_OK, len: 0 })
            }
            Action::Forward => self.forward_and_trace(
                RPC_FN_GSP_RM_CONTROL,
                meta.cmd,
                req_payload,
                req_len,
                reply_buf,
            ),
        }
    }

    fn handle_unloading(
        &mut self,
        action: Action,
        req_payload: &[u8],
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        self.events_quiesced = true;
        if action == Action::Emulate {
            self.stats.emulated_count = self.stats.emulated_count.saturating_add(1);
            self.transport.on_trace_event(ProxyTraceEvent {
                kind: ProxyTraceKind::Rpc,
                fn_num: RPC_FN_UNLOADING_GUEST_DRIVER,
                class_or_cmd: 0,
                status: NV_OK,
                req_len,
                reply_len: 0,
                how: ProxyDisposition::Emulated,
            });
            return Ok(ProxyRpcReply::Reply { status: NV_OK, len: 0 });
        }
        self.forward_and_trace(
            RPC_FN_UNLOADING_GUEST_DRIVER,
            0,
            req_payload,
            req_len,
            reply_buf,
        )
    }

    fn forward_and_trace(
        &mut self,
        fn_num: u32,
        class_or_cmd: u32,
        req_payload: &[u8],
        req_len: u32,
        reply_buf: &mut [u8],
    ) -> Result<ProxyRpcReply, HwError> {
        let fwd = self.transport.forward_rpc(fn_num, req_payload, reply_buf)?;
        self.stats.forwarded_count = self.stats.forwarded_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::Rpc,
            fn_num,
            class_or_cmd,
            status: fwd.status,
            req_len,
            reply_len: u32::try_from(fwd.len).unwrap_or(u32::MAX),
            how: ProxyDisposition::Forwarded,
        });
        Ok(ProxyRpcReply::Reply { status: fwd.status, len: fwd.len })
    }

    fn deny_rpc(
        &mut self,
        fn_num: u32,
        class_or_cmd: u32,
        req_len: u32,
        status: u32,
    ) -> ProxyRpcReply {
        self.stats.denied_count = self.stats.denied_count.saturating_add(1);
        self.transport.on_trace_event(ProxyTraceEvent {
            kind: ProxyTraceKind::Rpc,
            fn_num,
            class_or_cmd,
            status,
            req_len,
            reply_len: 0,
            how: ProxyDisposition::Denied,
        });
        ProxyRpcReply::Reply { status, len: 0 }
    }
}

/// Phase B deny-by-default allow-list for `GSP_RM_ALLOC` classes (delegates
/// to the Verus-verified [`vgpu_core::allowlist::classify_alloc_class`]).
#[must_use]
pub fn is_allowed_alloc_class(h_class: u32) -> bool {
    classify_alloc_class(h_class) != Action::Deny
}

/// Phase B deny-by-default allow-list for `GSP_RM_CONTROL` commands (delegates
/// to the Verus-verified [`vgpu_core::allowlist::classify_rm_control`]).
#[must_use]
pub fn is_allowed_control_cmd(cmd: u32) -> bool {
    classify_rm_control(cmd) != Action::Deny
}

fn patch_static_info_fb(buf: &mut [u8], offsets: StaticInfoFbOffsets, fb_bytes: u64) {
    let _ = write_le_u64(buf, offsets.fb_length_off, fb_bytes);
    let _ = write_le_u64(buf, offsets.fb_usable_off, fb_bytes);
}

fn read_le_u32(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let slice = buf.get(off..end)?;
    let bytes: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_le_u64(buf: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let slice = buf.get(off..end)?;
    let bytes: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn write_le_u32(buf: &mut [u8], off: usize, val: u32) -> Result<(), HwError> {
    let end = off.checked_add(4).ok_or(HwError::BufferTooSmall)?;
    let dst = buf.get_mut(off..end).ok_or(HwError::BufferTooSmall)?;
    dst.copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn write_le_u64(buf: &mut [u8], off: usize, val: u64) -> Result<(), HwError> {
    let end = off.checked_add(8).ok_or(HwError::BufferTooSmall)?;
    let dst = buf.get_mut(off..end).ok_or(HwError::BufferTooSmall)?;
    dst.copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use vgpu_core::types::{Generation, VmId, WIN_2M};

    struct CountingTransport {
        forwarded: u32,
        last_how: Option<ProxyDisposition>,
    }

    impl CountingTransport {
        fn new() -> Self {
            Self {
                forwarded: 0,
                last_how: None,
            }
        }
    }

    impl ProxyHostTransport for CountingTransport {
        fn forward_rpc(
            &mut self,
            _fn_num: u32,
            _req_payload: &[u8],
            _reply_buf: &mut [u8],
        ) -> Result<ForwardedReply, HwError> {
            self.forwarded = self.forwarded.saturating_add(1);
            Ok(ForwardedReply {
                status: NV_OK,
                len: 0,
            })
        }

        fn pin_guest_gpa(&mut self, _owner: OwnerKey, gpa: u64, _len: u64) -> Result<u64, HwError> {
            Ok(gpa)
        }

        fn on_trace_event(&mut self, event: ProxyTraceEvent) {
            self.last_how = Some(event.how);
        }
    }

    #[test]
    fn enforced_proxy_unified_with_core_allowlist_and_rejects_truncated_payloads() {
        let owner = OwnerKey {
            vm: VmId(1),
            generation: Generation(1),
        };
        let slice = VramSlice {
            base: 2 * WIN_2M,
            size: 4 * WIN_2M,
        };
        let mut proxy =
            PassthroughProxy::new(owner, slice, ProxyMode::Enforced, CountingTransport::new())
                .unwrap();
        let mut reply = [0u8; 64];

        // Truncated RM_ALLOC (< 32 bytes) must be rejected (never default h_class to 0).
        let short_alloc = [0u8; 8];
        assert_eq!(
            proxy
                .handle_guest_rpc(RPC_FN_GSP_RM_ALLOC, &short_alloc, &mut reply)
                .unwrap(),
            ProxyRpcReply::Reply {
                status: NV_ERR_INVALID_ARGUMENT,
                len: 0,
            }
        );
        assert_eq!(proxy.transport().forwarded, 0);

        // RM_CONTROL whose declared paramsSize exceeds payload bytes must be rejected.
        let mut trunc_ctrl = [0u8; 28]; // 24-byte hdr + only 4 bytes of params
        trunc_ctrl[8..12].copy_from_slice(&0x2080_012bu32.to_le_bytes());
        trunc_ctrl[16..20].copy_from_slice(&16u32.to_le_bytes()); // claims 16 bytes
        assert_eq!(
            proxy
                .handle_guest_rpc(RPC_FN_GSP_RM_CONTROL, &trunc_ctrl, &mut reply)
                .unwrap(),
            ProxyRpcReply::Reply {
                status: NV_ERR_INVALID_ARGUMENT,
                len: 0,
            }
        );
        assert_eq!(proxy.transport().forwarded, 0);

        // Unified with core::allowlist: 0xc36f is Forward; 0x0080_1707 is Deny (not in core::allowlist);
        // 0x0041 (NV01_ROOT_CLIENT) is Emulate (not forwarded to host GSP-RM).
        assert!(is_allowed_alloc_class(0xc36f));
        assert!(!is_allowed_control_cmd(0x0080_1707));

        let mut emu_alloc = [0u8; 32];
        emu_alloc[12..16].copy_from_slice(&0x0041u32.to_le_bytes());
        assert_eq!(
            proxy
                .handle_guest_rpc(RPC_FN_GSP_RM_ALLOC, &emu_alloc, &mut reply)
                .unwrap(),
            ProxyRpcReply::Reply {
                status: NV_OK,
                len: 0,
            }
        );
        assert_eq!(proxy.transport().forwarded, 0);
        assert_eq!(proxy.transport().last_how, Some(ProxyDisposition::Emulated));

        let mut fwd_alloc = [0u8; 32];
        fwd_alloc[12..16].copy_from_slice(&0xc36fu32.to_le_bytes());
        assert_eq!(
            proxy
                .handle_guest_rpc(RPC_FN_GSP_RM_ALLOC, &fwd_alloc, &mut reply)
                .unwrap(),
            ProxyRpcReply::Reply {
                status: NV_OK,
                len: 0,
            }
        );
        assert_eq!(proxy.transport().forwarded, 1);
    }
}
