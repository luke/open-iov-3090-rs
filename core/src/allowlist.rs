//! Deny-by-default guest RPC, RM_ALLOC class, and RM_CONTROL allow-list.
//!
//! Proves **SPEC invariant I6 / Inventory B §5** classification and the
//! three-mode bring-up/enforcement policy (`PassthroughRecord`,
//! `ShadowVerify`, `Enforced`):
//!
//! * Every unknown RPC function, class id, or RM control command classifies as
//!   [`Action::Deny`] by default.
//! * In [`PolicyMode::Enforced`], any [`Action::Deny`] classification always
//!   produces [`Action::Deny`] (never forwarded or emulated).
//! * In [`PolicyMode::ShadowVerify`], [`EffectiveDecision::would_deny`] records
//!   whether the strict allow-list classified the call as [`Action::Deny`]
//!   while still permitting bring-up forwarding.
//! * In [`PolicyMode::PassthroughRecord`], every call is forwarded and logged
//!   for Phase A bring-up capture.
#![allow(missing_docs)]

use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------------------
// Allowed RPC function numbers (Inventory B §2a / §5)
// ---------------------------------------------------------------------------

/// `NV_VGPU_MSG_FUNCTION_SET_GUEST_SYSTEM_INFO` (emulated: VGX 0x29.0x0C).
pub const RPC_FN_SET_GUEST_SYSTEM_INFO: u32 = 1;
/// `NV_VGPU_MSG_FUNCTION_ALLOC_MEMORY` (forwarded with VRAM/SYS translation).
pub const RPC_FN_ALLOC_MEMORY: u32 = 4;
/// `NV_VGPU_MSG_FUNCTION_FREE` (forwarded for host twins, emulated otherwise).
pub const RPC_FN_FREE: u32 = 10;
/// `NV_VGPU_MSG_FUNCTION_DUP_OBJECT` (forwarded if source is forwarded).
pub const RPC_FN_DUP_OBJECT: u32 = 21;
/// `NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER` (emulated + teardown).
pub const RPC_FN_UNLOADING_GUEST_DRIVER: u32 = 47;
/// `NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY` (forwarded to host mirror VAS).
pub const RPC_FN_SET_PAGE_DIRECTORY: u32 = 54;
/// `NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO` (emulated from GA102 capture).
pub const RPC_FN_GET_GSP_STATIC_INFO: u32 = 65;
/// `NV_VGPU_MSG_FUNCTION_GET_STATIC_INFO` (forwarded static discovery RPC).
pub const RPC_FN_GET_STATIC_INFO: u32 = 66;
/// `NV_VGPU_MSG_FUNCTION_UPDATE_BAR_PDE` (emulated ACK; BAR2 stays emulated).
pub const RPC_FN_UPDATE_BAR_PDE: u32 = 70;
/// `NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD` (emulated request reassembly).
pub const RPC_FN_CONTINUATION_RECORD: u32 = 71;
/// `NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO` (consumed, no reply).
pub const RPC_FN_GSP_SET_SYSTEM_INFO: u32 = 72;
/// `NV_VGPU_MSG_FUNCTION_SET_REGISTRY` (consumed, no reply).
pub const RPC_FN_SET_REGISTRY: u32 = 73;
/// `NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL` (dispatched via [`classify_rm_control`]).
pub const RPC_FN_GSP_RM_CONTROL: u32 = 76;
/// `NV_VGPU_MSG_FUNCTION_UNSET_PAGE_DIRECTORY` (forwarded to host mirror VAS).
pub const RPC_FN_UNSET_PAGE_DIRECTORY: u32 = 79;
/// `NV_VGPU_MSG_FUNCTION_GSP_INIT_POST_OBJGPU` / post-init RPC (forwarded).
pub const RPC_FN_GSP_INIT_POST_OBJGPU: u32 = 82;
/// `NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC` (dispatched via [`classify_alloc_class`]).
pub const RPC_FN_GSP_RM_ALLOC: u32 = 103;

// ---------------------------------------------------------------------------
// Policy types
// ---------------------------------------------------------------------------

/// Three-mode policy toggle for Phase A bring-up through production enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyMode {
    /// Phase A capture: forward every call and log it.
    PassthroughRecord,
    /// Shadow verification: evaluate strict allow-list, flag `would_deny`, and
    /// permit bring-up forwarding when the strict policy would deny.
    ShadowVerify,
    /// Production isolation: enforce the deny-by-default allow-list strictly.
    Enforced,
}

/// Strict allow-list disposition for a guest RPC, class, or control command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Forward to the VM's host GSP-RM client (with handle/address translation).
    Forward,
    /// Emulate locally on the host (captured GA102 tables or virtualized state).
    Emulate,
    /// Refuse with `NV_ERR_NOT_SUPPORTED` and emit a rate-limited deny log.
    Deny,
}

/// Effective decision combining [`PolicyMode`] with a strict [`Action`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveDecision {
    /// Action the dispatcher executes right now.
    pub action: Action,
    /// Underlying strict allow-list classification.
    pub strict_action: Action,
    /// Whether this call should be recorded to the bring-up / deny log.
    pub log: bool,
    /// True iff the strict allow-list classified this call as [`Action::Deny`].
    pub would_deny: bool,
}

/// Explicit equality check on [`Action`] (Verus-safe without derived `eq` spec).
pub fn action_is_deny(a: Action) -> (r: bool)
    ensures
        r == (a == Action::Deny),
{
    match a {
        Action::Deny => true,
        Action::Forward | Action::Emulate => false,
    }
}

// ---------------------------------------------------------------------------
// Spec classifiers
// ---------------------------------------------------------------------------

/// Exact spec classification of a guest RPC function number (`Inventory B §2a/§5`
/// plus live Linux 570.144 / Windows 572.83 mediated RPCs `fn=4, 66, 82`).
pub open spec fn spec_classify_rpc_fn(fn_id: u32) -> Action {
    match fn_id {
        4 | 10 | 21 | 54 | 66 | 76 | 79 | 82 | 103 => Action::Forward,
        1 | 47 | 65 | 70 | 71 | 72 | 73 => Action::Emulate,
        _ => Action::Deny,
    }
}

/// Exact spec classification of RM_CONTROL commands permitted on GSP-RM's
/// `hInternalClient` (OpenRM 570.144 / Windows 572.83 boot & UVM discovery).
/// Only `NV0000` (`0x0000xxxx`), `NV0080` (`0x0080xxxx`), and `NV2080`
/// (`0x2080xxxx`) classes are permitted; all other classes are denied.
pub open spec fn spec_classify_internal_ctrl(cmd: u32) -> Action {
    let cls = cmd & 0xffff_0000u32;
    if cls == 0x2080_0000u32 || cls == 0x0080_0000u32 || cls == 0x0000_0000u32 {
        Action::Forward
    } else {
        Action::Deny
    }
}

/// Exact spec classification of inner commands allowed inside
/// `NV2080_CTRL_CMD_INTERNAL_DEFERRED_API_V2` (`0x2080_0a74`).
pub open spec fn spec_classify_deferred_icmd(icmd: u32) -> Action {
    match icmd {
        0x2080_012bu32
        | 0x2080_012cu32
        | 0x2080_012du32
        | 0x2080_1207u32
        | 0x2080_1208u32
        | 0x2080_1209u32
        | 0x2080_120au32
        | 0x2080_1211u32
        | 0x2080_123au32 => Action::Forward,
        _ => Action::Deny,
    }
}

/// Exact spec predicate: is guest-supplied handle `gh` a forged foreign root
/// prefix (`0xc1a1xxxx..0xc1b8xxxx`, `0xc1d1xxxx..0xc1dfxxxx`, or unowned
/// `host_client`)?
pub open spec fn spec_is_foreign_root_handle(
    gh: u32,
    is_internal: bool,
    host_client: u32,
    owned_in_map: bool,
) -> bool {
    if gh == 0 || is_internal {
        false
    } else {
        let pfx = gh & 0xffff_0000u32;
        if (pfx >= 0xc1a1_0000u32 && pfx <= 0xc1b8_0000u32)
            || (pfx >= 0xc1d1_0000u32 && pfx <= 0xc1df_0000u32)
        {
            true
        } else {
            gh == host_client && !owned_in_map
        }
    }
}

/// Exact spec GA102 per-engine hardware runlist allowlist (Astra C4):
/// - GR channels: runlist 0 only (when unbound)
/// - Async CE (LCE3/4) without GR object: runlist 1 or 2
/// - NVDEC channels: runlist 3 or 4
/// - NVENC channels: runlist 4 or 6 (GA102 NVENC0 = 6)
/// - Everything else (including `req_runlist > 6`): denied.
pub open spec fn spec_engine_runlist_allowed(
    req_runlist: u32,
    has_work_token: bool,
    is_ce: bool,
    has_gr: bool,
    is_nvdec: bool,
    is_nvenc: bool,
) -> bool {
    if req_runlist == 0u32 {
        !has_work_token
    } else if (req_runlist == 1u32 || req_runlist == 2u32) && is_ce && !has_gr {
        true
    } else if (req_runlist == 3u32 || req_runlist == 4u32) && is_nvdec {
        true
    } else if (req_runlist == 4u32 || req_runlist == 6u32) && is_nvenc {
        true
    } else {
        false
    }
}

/// Exact spec classification of a guest `GSP_RM_ALLOC` class id (`Inventory B §2c/§5`).
pub open spec fn spec_classify_alloc_class(class_id: u32) -> Action {
    match class_id {
        // Forwarded: device, subdevice, VAS, TSG, ctxshare, channels, compute,
        // copy engine, vidmem/sysmem descriptors, virtual memory reservations.
        0x0080 | 0x2080 | 0x90f1 | 0xa06c | 0x9067 | 0xc56f | 0xc36f | 0xc7c0 | 0xc7b5
        | 0x0040 | 0x003e | 0x0070 | 0x50a0 => Action::Forward,
        // Emulated: root/client, usermode doorbell, fault/access buffers,
        // UVM_SW, events, user shared data.
        0x0000 | 0x0041 | 0xc561 | 0xc369 | 0xc365 | 0xc076 | 0x0079 | 0x007e | 0x0078
        | 0x00de => Action::Emulate,
        // Deny everything else (display, 2D, 3D, I2M, BINAPI, video, unknown).
        _ => Action::Deny,
    }
}

/// Exact spec classification of a guest `GSP_RM_CONTROL` command id (`Inventory B §2b/§5`).
pub open spec fn spec_classify_rm_control(cmd: u32) -> Action {
    match cmd {
        // Forwarded controls (with handle/PA translation on real GSP-RM):
        // L2_INVALIDATE_EVICT, COPY_SERVER_RESERVED_PDES, GPU_PROMOTE_CTX,
        // PROMOTE_FAULT_METHOD_BUFFERS, TSG/channel GPFIFO_SCHEDULE, BIND,
        // GET_WORK_SUBMIT_TOKEN.
        0x2080_0a6c | 0x90f1_0106 | 0x2080_012b | 0xa06c_010a | 0xa06c_0101 | 0xc36f_0101
        | 0xa06f_0103 | 0xa06f_0104 | 0xc36f_0108 => Action::Forward,
        // Emulated controls (static GA102 capture + slice-rewritten queries +
        // host-virtualized control tables):
        // - DEVICE_INFO_TABLE / INTERNAL_GET_DEVICE_INFO_TABLE
        0x2080_0a40 | 0x2080_1112
        // - INTR_GET_KERNEL_TABLE
        | 0x2080_0a5c
        // - CONSTRUCTED_FALCON_INFO, FIFO_GET_NUM_CHANNELS, MEMSYS_GET_STATIC_CONFIG
        | 0x2080_01b0 | 0x2080_0a61 | 0x2080_0a1c
        // - GMMU_GET_STATIC_INFO
        | 0x2080_0a59
        // - CE static caps / PCE masks / HUB_PCE_MASK(_V2)
        | 0x2080_2a02 | 0x2080_2a07 | 0x2080_2a08 | 0x2080_2a09 | 0x2080_2a0a | 0x2080_2a0b
        | 0x2080_2a0e
        // - STATIC_KGR_* queries (7 GPC / 41 TPC / 82 SM, SM 8.6)
        | 0x2080_0a1f | 0x2080_0a22 | 0x2080_0a26 | 0x2080_0a2a | 0x2080_0a2c | 0x2080_0a2e
        | 0x2080_0a30 | 0x2080_0a32 | 0x2080_0a34 | 0x2080_0a38 | 0x2080_0a3d | 0x2080_0a3f
        | 0x2080_0a48
        // - BUS PCI_BAR_INFO, BUS_INFO_V2, FB_INFO_V2 (rewritten to mdev BARs & slice)
        | 0x2080_1803 | 0x2080_1823 | 0x2080_1303
        // - USER_REGISTER_ACCESS_MAP
        | 0x2080_0a41
        // - CLASSLIST_V2 (trimmed to allow-list), VIRT_MODE
        | 0x0080_0292 | 0x0080_0289
        // - CLK domains
        | 0x2080_9001 | 0x2080_9009 | 0x2080_9064
        // - INIT_USER_SHARED_DATA
        | 0x2080_0afe => Action::Emulate,
        // Deny everything else (BINAPI, display, GL, I2C, unknown).
        _ => Action::Deny,
    }
}

/// Exact spec policy evaluation combining [`PolicyMode`] and strict [`Action`].
pub open spec fn spec_decide(mode: PolicyMode, strict_action: Action) -> EffectiveDecision {
    let would_deny = strict_action == Action::Deny;
    match mode {
        PolicyMode::PassthroughRecord => EffectiveDecision {
            action: Action::Forward,
            strict_action,
            log: true,
            would_deny,
        },
        PolicyMode::ShadowVerify => EffectiveDecision {
            action: match strict_action {
                Action::Deny | Action::Forward => Action::Forward,
                Action::Emulate => Action::Emulate,
            },
            strict_action,
            log: would_deny,
            would_deny,
        },
        PolicyMode::Enforced => EffectiveDecision {
            action: strict_action,
            strict_action,
            log: would_deny,
            would_deny,
        },
    }
}

// ---------------------------------------------------------------------------
// Exec classifiers
// ---------------------------------------------------------------------------

/// Classify a guest RPC function number against the strict allow-list.
///
/// Only `{1, 4, 10, 21, 47, 54, 65, 66, 70, 71, 72, 73, 76, 79, 82, 103}` are
/// permitted; every other function id returns [`Action::Deny`].
pub fn classify_rpc_fn(fn_id: u32) -> (r: Action)
    ensures
        r == spec_classify_rpc_fn(fn_id),
        (r != Action::Deny) <==> (fn_id == 1 || fn_id == 4 || fn_id == 10 || fn_id == 21
            || fn_id == 47 || fn_id == 54 || fn_id == 65 || fn_id == 66 || fn_id == 70
            || fn_id == 71 || fn_id == 72 || fn_id == 73 || fn_id == 76 || fn_id == 79
            || fn_id == 82 || fn_id == 103),
{
    match fn_id {
        RPC_FN_ALLOC_MEMORY | RPC_FN_FREE | RPC_FN_DUP_OBJECT | RPC_FN_SET_PAGE_DIRECTORY
        | RPC_FN_GET_STATIC_INFO | RPC_FN_GSP_RM_CONTROL | RPC_FN_UNSET_PAGE_DIRECTORY
        | RPC_FN_GSP_INIT_POST_OBJGPU | RPC_FN_GSP_RM_ALLOC => Action::Forward,
        RPC_FN_SET_GUEST_SYSTEM_INFO | RPC_FN_UNLOADING_GUEST_DRIVER
        | RPC_FN_GET_GSP_STATIC_INFO | RPC_FN_UPDATE_BAR_PDE | RPC_FN_CONTINUATION_RECORD
        | RPC_FN_GSP_SET_SYSTEM_INFO | RPC_FN_SET_REGISTRY => Action::Emulate,
        _ => Action::Deny,
    }
}

/// Classify a guest RM_CONTROL issued against GSP-RM's `hInternalClient`.
pub fn classify_internal_ctrl(cmd: u32) -> (r: Action)
    ensures
        r == spec_classify_internal_ctrl(cmd),
{
    let cls = cmd & 0xffff_0000u32;
    if cls == 0x2080_0000u32 || cls == 0x0080_0000u32 || cls == 0x0000_0000u32 {
        Action::Forward
    } else {
        Action::Deny
    }
}

/// Classify an inner command carried inside `DEFERRED_API_V2`.
pub fn classify_deferred_icmd(icmd: u32) -> (r: Action)
    ensures
        r == spec_classify_deferred_icmd(icmd),
{
    match icmd {
        0x2080_012bu32
        | 0x2080_012cu32
        | 0x2080_012du32
        | 0x2080_1207u32
        | 0x2080_1208u32
        | 0x2080_1209u32
        | 0x2080_120au32
        | 0x2080_1211u32
        | 0x2080_123au32 => Action::Forward,
        _ => Action::Deny,
    }
}

/// Determine whether guest-supplied handle `gh` is a forged foreign root prefix.
#[allow(clippy::manual_range_contains)]
pub fn is_foreign_root_handle(
    gh: u32,
    is_internal: bool,
    host_client: u32,
    owned_in_map: bool,
) -> (r: bool)
    ensures
        r == spec_is_foreign_root_handle(gh, is_internal, host_client, owned_in_map),
        (!is_internal && (gh & 0xffff_0000u32) >= 0xc1a1_0000u32
            && (gh & 0xffff_0000u32) <= 0xc1b8_0000u32) ==> r,
        (!is_internal && (gh & 0xffff_0000u32) >= 0xc1d1_0000u32
            && (gh & 0xffff_0000u32) <= 0xc1df_0000u32) ==> r,
        (!is_internal && gh != 0 && gh == host_client && !owned_in_map) ==> r,
{
    if gh == 0 || is_internal {
        proof {
            assert(gh == 0u32 ==> (gh & 0xffff_0000u32) == 0u32) by (bit_vector);
        }
        return false;
    }
    let pfx = gh & 0xffff_0000u32;
    if (pfx >= 0xc1a1_0000u32 && pfx <= 0xc1b8_0000u32)
        || (pfx >= 0xc1d1_0000u32 && pfx <= 0xc1df_0000u32)
    {
        return true;
    }
    gh == host_client && !owned_in_map
}

/// Check whether `req_runlist` is permitted for a channel with the given engine
/// capabilities (Astra C4).
#[allow(clippy::fn_params_excessive_bools)]
pub fn engine_runlist_allowed(
    req_runlist: u32,
    has_work_token: bool,
    is_ce: bool,
    has_gr: bool,
    is_nvdec: bool,
    is_nvenc: bool,
) -> (r: bool)
    ensures
        r == spec_engine_runlist_allowed(
            req_runlist,
            has_work_token,
            is_ce,
            has_gr,
            is_nvdec,
            is_nvenc,
        ),
        req_runlist > 6u32 ==> !r,
        (req_runlist == 5u32) ==> !r,
{
    match req_runlist {
        0u32 => !has_work_token,
        1u32 | 2u32 => is_ce && !has_gr,
        3u32 => is_nvdec,
        4u32 => is_nvdec || is_nvenc,
        6u32 => is_nvenc,
        _ => false,
    }
}

/// Classify a guest `GSP_RM_ALLOC` class id against the strict allow-list.
pub fn classify_alloc_class(class_id: u32) -> (r: Action)
    ensures
        r == spec_classify_alloc_class(class_id),
{
    match class_id {
        0x0080 | 0x2080 | 0x90f1 | 0xa06c | 0x9067 | 0xc56f | 0xc36f | 0xc7c0 | 0xc7b5
        | 0x0040 | 0x003e | 0x0070 | 0x50a0 => Action::Forward,
        0x0000 | 0x0041 | 0xc561 | 0xc369 | 0xc365 | 0xc076 | 0x0079 | 0x007e | 0x0078
        | 0x00de => Action::Emulate,
        _ => Action::Deny,
    }
}

/// Classify a guest `GSP_RM_CONTROL` command id against the strict allow-list.
pub fn classify_rm_control(cmd: u32) -> (r: Action)
    ensures
        r == spec_classify_rm_control(cmd),
{
    match cmd {
        0x2080_0a6c | 0x90f1_0106 | 0x2080_012b | 0xa06c_010a | 0xa06c_0101 | 0xc36f_0101
        | 0xa06f_0103 | 0xa06f_0104 | 0xc36f_0108 => Action::Forward,
        0x2080_0a40 | 0x2080_1112 | 0x2080_0a5c | 0x2080_01b0 | 0x2080_0a61 | 0x2080_0a1c
        | 0x2080_0a59 | 0x2080_2a02 | 0x2080_2a07 | 0x2080_2a08 | 0x2080_2a09 | 0x2080_2a0a
        | 0x2080_2a0b | 0x2080_2a0e | 0x2080_0a1f | 0x2080_0a22 | 0x2080_0a26 | 0x2080_0a2a
        | 0x2080_0a2c | 0x2080_0a2e | 0x2080_0a30 | 0x2080_0a32 | 0x2080_0a34 | 0x2080_0a38
        | 0x2080_0a3d | 0x2080_0a3f | 0x2080_0a48 | 0x2080_1803 | 0x2080_1823 | 0x2080_1303
        | 0x2080_0a41 | 0x0080_0292 | 0x0080_0289 | 0x2080_9001 | 0x2080_9009 | 0x2080_9064
        | 0x2080_0afe => Action::Emulate,
        _ => Action::Deny,
    }
}

/// Combine a [`PolicyMode`] with a strict [`Action`].
///
/// Guarantees:
/// * In [`PolicyMode::Enforced`], `strict_action == Action::Deny` **always**
///   yields `action == Action::Deny`.
/// * In [`PolicyMode::ShadowVerify`], `would_deny == (strict_action == Action::Deny)`
///   and `log == would_deny`, while bring-up forwarding remains enabled.
/// * In [`PolicyMode::PassthroughRecord`], `action == Action::Forward` and
///   `log == true`.
pub fn decide(mode: PolicyMode, strict_action: Action) -> (r: EffectiveDecision)
    ensures
        r == spec_decide(mode, strict_action),
        r.strict_action == strict_action,
        r.would_deny == (strict_action == Action::Deny),
        (mode == PolicyMode::Enforced && strict_action == Action::Deny)
            ==> r.action == Action::Deny,
        mode == PolicyMode::Enforced ==> r.action == strict_action,
        mode == PolicyMode::ShadowVerify ==> (r.would_deny == (strict_action == Action::Deny)
            && r.action != Action::Deny),
        mode == PolicyMode::PassthroughRecord ==> (r.action == Action::Forward && r.log),
{
    let would_deny = action_is_deny(strict_action);
    match mode {
        PolicyMode::PassthroughRecord => EffectiveDecision {
            action: Action::Forward,
            strict_action,
            log: true,
            would_deny,
        },
        PolicyMode::ShadowVerify => EffectiveDecision {
            action: match strict_action {
                Action::Deny | Action::Forward => Action::Forward,
                Action::Emulate => Action::Emulate,
            },
            strict_action,
            log: would_deny,
            would_deny,
        },
        PolicyMode::Enforced => EffectiveDecision {
            action: strict_action,
            strict_action,
            log: would_deny,
            would_deny,
        },
    }
}

/// Convenience helper: classify `fn_id` and apply `mode`.
pub fn decide_rpc_fn(mode: PolicyMode, fn_id: u32) -> (r: EffectiveDecision)
    ensures
        r == spec_decide(mode, spec_classify_rpc_fn(fn_id)),
{
    decide(mode, classify_rpc_fn(fn_id))
}

/// Convenience helper: classify `class_id` and apply `mode`.
pub fn decide_alloc_class(mode: PolicyMode, class_id: u32) -> (r: EffectiveDecision)
    ensures
        r == spec_decide(mode, spec_classify_alloc_class(class_id)),
{
    decide(mode, classify_alloc_class(class_id))
}

/// Convenience helper: classify `cmd` and apply `mode`.
pub fn decide_rm_control(mode: PolicyMode, cmd: u32) -> (r: EffectiveDecision)
    ensures
        r == spec_decide(mode, spec_classify_rm_control(cmd)),
{
    decide(mode, classify_rm_control(cmd))
}

// ---------------------------------------------------------------------------
// Policy proofs
// ---------------------------------------------------------------------------

/// In [`PolicyMode::Enforced`], `Action::Deny` is never bypassed.
pub proof fn lemma_enforced_deny_never_passes(strict_action: Action)
    ensures
        spec_decide(PolicyMode::Enforced, Action::Deny).action == Action::Deny,
        spec_decide(PolicyMode::Enforced, Action::Deny).log,
        spec_decide(PolicyMode::Enforced, strict_action).action == strict_action,
{
}

/// In [`PolicyMode::ShadowVerify`], `would_deny` and `log` match strict denial
/// exactly while forwarding remains permitted for bring-up.
pub proof fn lemma_shadow_records_all_denies(strict_action: Action)
    ensures
        spec_decide(PolicyMode::ShadowVerify, strict_action).would_deny
            == (strict_action == Action::Deny),
        spec_decide(PolicyMode::ShadowVerify, strict_action).log
            == (strict_action == Action::Deny),
        spec_decide(PolicyMode::ShadowVerify, strict_action).action != Action::Deny,
{
}

/// In [`PolicyMode::PassthroughRecord`], every call forwards and logs.
pub proof fn lemma_passthrough_forwards_and_logs(strict_action: Action)
    ensures
        spec_decide(PolicyMode::PassthroughRecord, strict_action).action == Action::Forward,
        spec_decide(PolicyMode::PassthroughRecord, strict_action).log,
{
}

/// Sanity proof: display, 2D, 3D, I2M, BINAPI, and I2C surfaces are all denied.
pub proof fn lemma_deny_by_default_surfaces()
    ensures
        spec_classify_rpc_fn(0) == Action::Deny,
        spec_classify_rpc_fn(45) == Action::Deny,
        spec_classify_rpc_fn(46) == Action::Deny,
        spec_classify_alloc_class(0x902d) == Action::Deny,
        spec_classify_alloc_class(0xa140) == Action::Deny,
        spec_classify_alloc_class(0xc797) == Action::Deny,
        spec_classify_alloc_class(0x2081) == Action::Deny,
        spec_classify_rm_control(0x2081_0001) == Action::Deny,
        spec_classify_rm_control(0x2080_a097) == Action::Deny,
        spec_classify_rm_control(0x9096_0100) == Action::Deny,
        spec_classify_rm_control(0x0073_0101) == Action::Deny,
        spec_classify_rm_control(0x402c_0105) == Action::Deny,
        spec_classify_internal_ctrl(0x2080_1803) == Action::Forward,
        spec_classify_internal_ctrl(0xc56f_0100) == Action::Deny,
        spec_classify_deferred_icmd(0x2080_012b) == Action::Forward,
        spec_classify_deferred_icmd(0x2080_0a6c) == Action::Deny,
        spec_is_foreign_root_handle(0xc1a2_0001, false, 0xc1d0_0001, false),
        spec_is_foreign_root_handle(0xc1d0_0001, false, 0xc1d0_0001, false),
        !spec_is_foreign_root_handle(0xc1d0_0001, false, 0xc1d0_0001, true),
        !spec_engine_runlist_allowed(7, false, true, false, true, true),
        !spec_engine_runlist_allowed(1, false, true, true, false, false),
{
    assert(
        (0x2080_1803u32 & 0xffff_0000u32) == 0x2080_0000u32
            && (0xc56f_0100u32 & 0xffff_0000u32) == 0xc56f_0000u32
            && (0xc1a2_0001u32 & 0xffff_0000u32) == 0xc1a2_0000u32
            && (0xc1d0_0001u32 & 0xffff_0000u32) == 0xc1d0_0000u32
    ) by (bit_vector);
}

} // verus!
