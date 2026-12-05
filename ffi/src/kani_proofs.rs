//! Kani bounded model-checking proofs for every pure C ABI export in `vgpu-ffi`.
//!
//! Covers:
//! - Null and uninitialized pointer safety on every pointer-taking FFI symbol
//! - Out-of-slice VID leaf refusal and slice containment (SPEC I1)
//! - Host reserved VA hole `[4 GiB, 4.5 GiB)` refusal (SPEC I2)
//! - Kind sanitization total range `0x00..=0x06`
//! - PBDMA CE guard physical-launch refusal & physical CE relocation bounds (SPEC I4)
//! - Allow-list `Enforced` / `ShadowVerify` / `PassthroughRecord` policy guarantees (SPEC I6)

#![allow(unsafe_code)]
#![allow(clippy::arithmetic_side_effects, clippy::as_conversions)]

use core::ptr;

use super::{
    VGPU_ACTION_DENY, VGPU_ACTION_FORWARD, VGPU_ALLOW_KIND_ALLOC_CLASS, VGPU_ALLOW_KIND_RM_CONTROL,
    VGPU_ALLOW_KIND_RPC_FN, VGPU_BOOT_STATE_INVALID, VGPU_CE_VERDICT_BAD_HEADER,
    VGPU_CE_VERDICT_PHYS_LAUNCH, VGPU_ERR_DENIED, VGPU_ERR_INVAL, VGPU_OK, VGPU_POLICY_ENFORCED,
    VGPU_POLICY_PASSTHROUGH_RECORD, VGPU_POLICY_SHADOW_VERIFY, VGPU_VOL_FORCE0, VGPU_VOL_FORCE1,
    VGPU_VOL_GUEST, VgpuAllowlistDecision, VgpuCeGuard, VgpuCeHit, VgpuHostBoot, VgpuPhysCePlan,
    VgpuWprLayout, vgpu_allowlist_decide, vgpu_boot_booter_load, vgpu_boot_check_clean,
    vgpu_boot_fwsec_frts, vgpu_boot_init, vgpu_boot_preboot_rpcs, vgpu_boot_state,
    vgpu_boot_teardown, vgpu_boot_wait_init_done, vgpu_boot_wpr_layout, vgpu_ce_guard_init,
    vgpu_ce_guard_step, vgpu_phys_ce_plan, vgpu_range_ok, vgpu_sanitize_kind, vgpu_slice_ok,
    vgpu_vid_leaf_build, vgpu_vid_leaf_in_slice, vgpu_window_in_host_va_hole,
};
use vgpu_core::ce_guard::{LAUNCH_DST_PHYS, LAUNCH_SRC_PHYS, M_LAUNCH_DMA};
use vgpu_core::kind::KIND_GENERIC;
use vgpu_core::types::{FB_MAX_ADDR, HOST_VA_HOLE_END, HOST_VA_HOLE_START, WIN_2M, WIN_2M_MASK};

#[kani::proof]
fn prove_range_ok_no_overflow() {
    let off: u64 = kani::any();
    let len: u64 = kani::any();
    let cap: u64 = kani::any();
    let ok = vgpu_range_ok(off, len, cap);
    let exact = u128::from(off) + u128::from(len) <= u128::from(cap);
    assert_eq!(ok, exact);
}

#[kani::proof]
fn prove_slice_ok_valid_bounds() {
    let base: u64 = kani::any();
    let size: u64 = kani::any();
    let ok = vgpu_slice_ok(base, size);
    if ok {
        assert_ne!(base, 0);
        assert_ne!(size, 0);
        assert_eq!(base & WIN_2M_MASK, 0);
        assert_eq!(size & WIN_2M_MASK, 0);
        assert!(u128::from(base) + u128::from(size) <= u128::from(FB_MAX_ADDR));
    }
}

#[kani::proof]
fn prove_window_in_host_va_hole() {
    let va_2m: u64 = kani::any();
    let in_hole = vgpu_window_in_host_va_hole(va_2m);
    if va_2m >= HOST_VA_HOLE_START && va_2m < HOST_VA_HOLE_END {
        assert!(in_hole);
    }
    if (va_2m & WIN_2M_MASK) == 0 && va_2m <= u64::MAX - WIN_2M {
        let overlaps = va_2m < HOST_VA_HOLE_END && va_2m + WIN_2M > HOST_VA_HOLE_START;
        assert_eq!(in_hole, overlaps);
    }
}

#[kani::proof]
fn prove_vid_leaf_build_null_and_isolation() {
    let base: u64 = kani::any();
    let size: u64 = kani::any();
    let gpte: u64 = kani::any();
    let policy: u32 = kani::any();

    // Null output pointer must always return VGPU_ERR_INVAL.
    let rc_null = unsafe { vgpu_vid_leaf_build(base, size, gpte, policy, ptr::null_mut()) };
    assert_eq!(rc_null, VGPU_ERR_INVAL);

    // Valid output pointer: every VGPU_OK result MUST satisfy vgpu_vid_leaf_in_slice,
    // carry sanitized kind <= KIND_GENERIC, and never be PEER.
    let mut hpte: u64 = 0;
    let rc = unsafe { vgpu_vid_leaf_build(base, size, gpte, policy, &raw mut hpte) };
    if rc == VGPU_OK {
        assert!(
            policy == VGPU_VOL_GUEST || policy == VGPU_VOL_FORCE1 || policy == VGPU_VOL_FORCE0
        );
        assert!(vgpu_slice_ok(base, size));
        assert!(vgpu_vid_leaf_in_slice(base, size, hpte));
        assert_eq!((hpte >> 1) & 3, 0); // VIDEO aperture only
        assert!(((hpte >> 56) & 0xff) <= u64::from(KIND_GENERIC));
    } else if policy > VGPU_VOL_FORCE0 {
        assert_eq!(rc, VGPU_ERR_INVAL);
    } else {
        assert_eq!(rc, VGPU_ERR_DENIED);
    }
}

#[kani::proof]
fn prove_vid_leaf_rejects_out_of_slice_and_peer() {
    let base: u64 = 4 * WIN_2M;
    let size: u64 = 2 * WIN_2M;
    let off_4k_idx: u64 = kani::any();
    kani::assume(off_4k_idx >= size / 4096 && off_4k_idx <= 0x01ff_ffff);
    let gpte_oob = 1u64 | (off_4k_idx << 8);
    let mut out = 0u64;
    let rc = unsafe { vgpu_vid_leaf_build(base, size, gpte_oob, VGPU_VOL_FORCE1, &raw mut out) };
    assert_eq!(rc, VGPU_ERR_DENIED);

    let gpte_peer = 1u64 | (1u64 << 1) | (1u64 << 8);
    let rc_peer =
        unsafe { vgpu_vid_leaf_build(base, size, gpte_peer, VGPU_VOL_FORCE1, &raw mut out) };
    assert_eq!(rc_peer, VGPU_ERR_DENIED);
}

#[kani::proof]
fn prove_sanitize_kind_bounded_and_null_safe() {
    let raw: u8 = kani::any();
    let k_null = unsafe { vgpu_sanitize_kind(raw, ptr::null_mut(), ptr::null_mut()) };
    assert!(k_null <= KIND_GENERIC);

    let mut changed: u8 = 0xff;
    let mut unknown: u8 = 0xff;
    let k = unsafe { vgpu_sanitize_kind(raw, &raw mut changed, &raw mut unknown) };
    assert_eq!(k, k_null);
    assert!(k <= KIND_GENERIC);
    assert!(changed <= 1);
    assert!(unknown <= 1);
}

#[kani::proof]
fn prove_ce_guard_step_null_and_phys_launch() {
    let d: u32 = kani::any();
    assert_eq!(unsafe { vgpu_ce_guard_init(ptr::null_mut()) }, VGPU_ERR_INVAL);
    assert_eq!(
        unsafe { vgpu_ce_guard_step(ptr::null_mut(), d, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );

    // Invalid guard state (subch >= 8) rejected cleanly.
    let mut bad_guard = VgpuCeGuard {
        left: 0,
        addr: 0,
        subch: 8,
        mode: 0,
        maybe_ce: 0xff,
        seg_end: 0,
    };
    assert_eq!(
        unsafe { vgpu_ce_guard_step(&raw mut bad_guard, d, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );

    // Fresh guard refuses physical-mode LAUNCH_DMA via inline op 4 on any subchannel.
    let mut g = VgpuCeGuard {
        left: 0,
        addr: 0,
        subch: 0,
        mode: 0,
        maybe_ce: 0,
        seg_end: 0,
    };
    assert_eq!(unsafe { vgpu_ce_guard_init(&raw mut g) }, VGPU_OK);
    let subch: u32 = kani::any();
    kani::assume(subch < 8);
    let phys_bits: u32 = if kani::any() {
        LAUNCH_SRC_PHYS
    } else {
        LAUNCH_DST_PHYS
    };
    // Note: LAUNCH_SRC_PHYS = 1<<12 fits in 13-bit inline count; LAUNCH_DST_PHYS = 1<<13 does not,
    // so test both INC (1 data word) for SRC_PHYS|DST_PHYS!
    let hdr_inc = (1u32 << 29) | (1u32 << 16) | (subch << 13) | (M_LAUNCH_DMA >> 2);
    let mut hit = VgpuCeHit {
        verdict: 0,
        subch: 0,
        reserved: [0; 3],
        addr: 0,
        data: 0,
    };
    assert_eq!(
        unsafe { vgpu_ce_guard_step(&raw mut g, hdr_inc, &raw mut hit) },
        VGPU_OK
    );
    let rc = unsafe { vgpu_ce_guard_step(&raw mut g, phys_bits, &raw mut hit) };
    assert_eq!(rc, VGPU_ERR_DENIED);
    assert_eq!(hit.verdict, VGPU_CE_VERDICT_PHYS_LAUNCH);

    // Reserved header opcode 6 refused with BadHeader.
    assert_eq!(unsafe { vgpu_ce_guard_init(&raw mut g) }, VGPU_OK);
    let bad_hdr = (6u32 << 29) | (1u32 << 16);
    let rc_bad = unsafe { vgpu_ce_guard_step(&raw mut g, bad_hdr, &raw mut hit) };
    assert_eq!(rc_bad, VGPU_ERR_DENIED);
    assert_eq!(hit.verdict, VGPU_CE_VERDICT_BAD_HEADER);
}

#[kani::proof]
fn prove_phys_ce_plan_null_and_bounds() {
    let base: u64 = kani::any();
    let size: u64 = kani::any();
    let src: u64 = kani::any();
    let dst: u64 = kani::any();
    let len: u64 = kani::any();

    assert_eq!(
        unsafe { vgpu_phys_ce_plan(base, size, src, dst, len, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );

    let mut plan = VgpuPhysCePlan {
        host_src: 0,
        host_dst: 0,
    };
    let rc = unsafe { vgpu_phys_ce_plan(base, size, src, dst, len, &raw mut plan) };
    if rc == VGPU_OK {
        assert!(vgpu_slice_ok(base, size));
        let slice_end = u128::from(base) + u128::from(size);
        assert!(u128::from(plan.host_src) >= u128::from(base));
        assert!(u128::from(plan.host_src) + u128::from(len) <= slice_end);
        assert!(u128::from(plan.host_dst) >= u128::from(base));
        assert!(u128::from(plan.host_dst) + u128::from(len) <= slice_end);
        assert!(slice_end <= u128::from(FB_MAX_ADDR));
    } else {
        assert_eq!(rc, VGPU_ERR_DENIED);
    }
}

#[kani::proof]
fn prove_allowlist_decide_null_and_enforced_deny() {
    let mode: u32 = kani::any();
    let kind: u32 = kani::any();
    let id: u32 = kani::any();

    assert_eq!(
        unsafe { vgpu_allowlist_decide(mode, kind, id, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );

    let mut dec = VgpuAllowlistDecision {
        action: 0,
        strict_action: 0,
        log: 0,
        would_deny: 0,
    };
    let rc = unsafe { vgpu_allowlist_decide(mode, kind, id, &raw mut dec) };
    if mode <= VGPU_POLICY_ENFORCED && kind <= VGPU_ALLOW_KIND_RM_CONTROL {
        assert_eq!(rc, VGPU_OK);
        assert_eq!(dec.would_deny == 1, dec.strict_action == VGPU_ACTION_DENY);
        if mode == VGPU_POLICY_ENFORCED {
            assert_eq!(dec.action, dec.strict_action);
            if dec.strict_action == VGPU_ACTION_DENY {
                assert_eq!(dec.action, VGPU_ACTION_DENY);
                assert_eq!(dec.log, 1);
            }
        } else if mode == VGPU_POLICY_SHADOW_VERIFY {
            assert_ne!(dec.action, VGPU_ACTION_DENY);
            assert_eq!(dec.log, dec.would_deny);
        } else {
            assert_eq!(mode, VGPU_POLICY_PASSTHROUGH_RECORD);
            assert_eq!(dec.action, VGPU_ACTION_FORWARD);
            assert_eq!(dec.log, 1);
        }
    } else {
        assert_eq!(rc, VGPU_ERR_INVAL);
    }

    // Spot-check known-denied RPC / alloc / control in Enforced mode.
    let mut d_rpc = dec;
    assert_eq!(
        unsafe {
            vgpu_allowlist_decide(VGPU_POLICY_ENFORCED, VGPU_ALLOW_KIND_RPC_FN, 45, &raw mut d_rpc)
        },
        VGPU_OK
    );
    assert_eq!(d_rpc.action, VGPU_ACTION_DENY);

    let mut d_cls = dec;
    assert_eq!(
        unsafe {
            vgpu_allowlist_decide(
                VGPU_POLICY_ENFORCED,
                VGPU_ALLOW_KIND_ALLOC_CLASS,
                0xc797,
                &raw mut d_cls,
            )
        },
        VGPU_OK
    );
    assert_eq!(d_cls.action, VGPU_ACTION_DENY);
}

#[kani::proof]
fn prove_boot_ffi_null_and_uninit_safety() {
    assert_eq!(unsafe { vgpu_boot_init(ptr::null_mut()) }, VGPU_ERR_INVAL);
    assert_eq!(
        unsafe { vgpu_boot_state(ptr::null()) },
        VGPU_BOOT_STATE_INVALID
    );

    // Zeroed (uninitialized) VgpuHostBoot is rejected safely across all boot entry points.
    let mut uninit = VgpuHostBoot {
        magic: 0,
        storage: [0; 32],
    };
    assert_eq!(
        unsafe { vgpu_boot_state(&raw const uninit) },
        VGPU_BOOT_STATE_INVALID
    );
    assert_eq!(
        unsafe { vgpu_boot_check_clean(&raw mut uninit, ptr::null(), ptr::null_mut()) },
        VGPU_ERR_INVAL
    );
    assert_eq!(
        unsafe { vgpu_boot_fwsec_frts(&raw mut uninit, ptr::null(), ptr::null(), 1, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );
    assert_eq!(
        unsafe {
            vgpu_boot_preboot_rpcs(
                &raw mut uninit,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
            )
        },
        VGPU_ERR_INVAL
    );
    assert_eq!(
        unsafe {
            vgpu_boot_booter_load(
                &raw mut uninit,
                ptr::null(),
                ptr::null(),
                0,
                0,
                1,
                ptr::null_mut(),
            )
        },
        VGPU_ERR_INVAL
    );
    assert_eq!(
        unsafe {
            vgpu_boot_wait_init_done(
                &raw mut uninit,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                0,
                ptr::null_mut(),
                0,
            )
        },
        VGPU_ERR_INVAL
    );
    assert_eq!(
        unsafe { vgpu_boot_teardown(&raw mut uninit, ptr::null(), ptr::null(), ptr::null()) },
        VGPU_ERR_INVAL
    );

    // Pure WPR layout computation with both pointers null fails cleanly; valid out_layout succeeds.
    assert_eq!(
        unsafe { vgpu_boot_wpr_layout(ptr::null_mut(), 0, 0, 0, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );
    let mut layout = VgpuWprLayout {
        fb_bytes: 0,
        non_wpr_heap_offset: 0,
        non_wpr_heap_size: 0,
        wpr_start: 0,
        wpr_end: 0,
        wpr_heap_offset: 0,
        wpr_heap_size: 0,
        fwimage_offset: 0,
        fwimage_size: 0,
        bootloader_offset: 0,
        bootloader_size: 0,
        frts_offset: 0,
        frts_size: 0,
        vga_workspace_offset: 0,
        vga_workspace_size: 0,
    };
    let rc_wpr = unsafe {
        vgpu_boot_wpr_layout(
            ptr::null_mut(),
            24u64 << 30,
            0x20_0000,
            0x300_0000,
            &raw mut layout,
        )
    };
    assert_eq!(rc_wpr, VGPU_OK);
    assert!(layout.non_wpr_heap_offset < layout.wpr_start);
    assert!(layout.wpr_start < layout.wpr_end);
    assert!(layout.wpr_end <= layout.vga_workspace_offset);
}
