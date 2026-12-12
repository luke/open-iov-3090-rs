//! Kani bounded model-checking proofs for every pure C ABI export in `vgpu-ffi`.
//!
//! Covers:
//! - Null and uninitialized pointer safety on every pointer-taking FFI symbol
//! - Out-of-slice VID leaf refusal and slice containment (SPEC I1)
//! - Host reserved VA hole `[4 GiB, 4.5 GiB)` refusal (SPEC I2)
//! - Kind sanitization total range `0x00..=0x06`
//! - CE precopy / shadow pushbuffer isolation & bounds (SPEC I4)
//! - Allow-list `Enforced` / `ShadowVerify` / `PassthroughRecord` policy guarantees (SPEC I6)

#![allow(unsafe_code)]
#![allow(clippy::arithmetic_side_effects, clippy::as_conversions)]

use core::ffi::c_void;
use core::mem::{MaybeUninit, size_of};
use core::ptr;

use super::ce_ffi::{
    VgpuCeBatchSummaryC, VgpuCeChanRegsC, VgpuCeScanOpsC, VgpuCeShadowReservationC,
    VgpuCeShadowRetireC, VgpuCeShadowStatsC, vgpu_ce_batch_carry_skip_v1,
    vgpu_ce_batch_finish_v1, vgpu_ce_batch_init_v1, vgpu_ce_batch_set_profile_v1,
    vgpu_ce_batch_size_v1, vgpu_ce_batch_try_skip_dw_v1, vgpu_ce_precopy_monotonic_valid_v1,
    vgpu_ce_scan_pb_v1, vgpu_ce_shadow_abort_unpublished_v1,
    vgpu_ce_shadow_build_comp_pb_slot_v1, vgpu_ce_shadow_build_restore_pb_v1,
    vgpu_ce_shadow_init_v1, vgpu_ce_shadow_publish_v1, vgpu_ce_shadow_rebuild_gpe_slot_v1,
    vgpu_ce_shadow_reserve_v1, vgpu_ce_shadow_reset_isolated_v1, vgpu_ce_shadow_retire_v1,
    vgpu_ce_shadow_seal_v1, vgpu_ce_shadow_size_v1, vgpu_ce_shadow_stats_v1,
};
use super::chip_ffi::{
    VGPU_CHIP_PROFILE_AD102_RTX4090, VGPU_CHIP_PROFILE_GA102_RTX3090,
    VGPU_CHIP_PROFILE_GB10_DGX_SPARK, VGPU_CHIP_PROFILE_GB202_RTX5090, VGPU_CHIP_PROFILE_NONE,
    VGPU_CHIP_PROFILE_TU102_RTX2080TI, VGPU_FW_MANIFEST_AD102_570_144,
    VGPU_FW_MANIFEST_GA102_570_144, VGPU_FW_MANIFEST_GB202_570_144, VGPU_FW_MANIFEST_GB20B_580,
    VGPU_FW_MANIFEST_TU102_570_144, VGPU_FW_MANIFEST_TU116_570_144, VGPU_MEM_MODEL_UNIFIED_0FB,
    VGPU_REG_STATE_VALID, VgpuChipFwPathsV1, VgpuChipInfoV1, VgpuChipProbeV1, vgpu_chip_detect_v1,
    vgpu_chip_fw_paths_v1, vgpu_pci_candidate_v1,
};
use super::heap_ffi::{
    VgpuFbHeap, VgpuScrubTicket, VgpuSliceHandle, vgpu_fbheap_alloc_slice,
    vgpu_fbheap_avail_slices_v1, vgpu_fbheap_build, vgpu_fbheap_in_slice, vgpu_fbheap_init,
    vgpu_fbheap_note_rm_alloc, vgpu_fbheap_release_slice, vgpu_fbheap_scrub_begin,
    vgpu_fbheap_scrub_done, vgpu_fbheap_scrub_submit, vgpu_fbheap_storage_size,
};
use super::mdev_ffi::{
    VgpuHandleMap, vgpu_handlemap_init, vgpu_handlemap_insert, vgpu_handlemap_lookup,
    vgpu_handlemap_purge_owner, vgpu_handlemap_remove, vgpu_handlemap_storage_size,
    vgpu_tokenmap_purge_owner, vgpu_tokenmap_storage_size,
};
use super::mmu_ffi::{
    VGPU_WALK_ROOT_CHAN_PDB, VGPU_WALK_ROOT_SINGLE_PD3E, VGPU_WALK_ROOT_SINGLE_PD4E,
    VgpuBar1MirrorOpsC, VgpuBar1MirrorStatsC, VgpuBar1Scratch, VgpuVasMirrorOpsC,
    VgpuVasMirrorResultC, VgpuVasPtInfoC, VgpuVasScratch, VgpuWalkResultC,
    vgpu_bar1_mirror_pd0_v1, vgpu_bar1_mirror_pd0_v3_ept, vgpu_bar1_scratch_size,
    vgpu_gmmu_decode_pde_v1, vgpu_gmmu_decode_pde_v3, vgpu_gmmu_encode_vram_pde_big_v3,
    vgpu_gmmu_encode_vram_pde4k_v3, vgpu_gmmu_walk_v1, vgpu_gmmu_walk_v3,
    vgpu_vas_mirror_node_level_v1, vgpu_vas_mirror_node_level_v3, vgpu_vas_mirror_pd3_v1,
    vgpu_vas_mirror_pd4_v3, vgpu_vas_scratch_size,
};
use super::rpc_ffi::{
    VgpuChanAllocCommitC, VgpuPromoteEntryMetaC, VgpuRpcMedOpsC, VgpuRpcVmCfgC,
    VgpuVasReserveLevelC, vgpu_mdev_handle_rpc_v2, vgpu_profile_alloc_kind_v1,
    vgpu_profile_is_tracked_alloc_v1, vgpu_rpc_guest_work_token_v1,
};
use super::tcb_ffi::{
    VGPU_BAR1_MODE_CAP_FULL, VGPU_BAR1_MODE_CAP_LEGACY, VGPU_CHAN_LC_ACTIVE, VGPU_CHAN_LC_INACTIVE,
    VGPU_CHAN_LC_QUARANTINED, VGPU_FENCE_UNKNOWN, VGPU_REL_OP_CLOSE_ADMISSION,
    VGPU_REL_OP_CONFIRM_INVALIDATE, VGPU_REL_OP_CONFIRM_PREEMPT, VGPU_REL_OP_CONFIRM_SCRUB,
    VGPU_REL_OP_CONFIRM_VAS_FREED, VGPU_REL_OP_MARK_LEAVES_CLEARED,
    VGPU_REL_OP_MARK_SYS_UNPINNED, VgpuBar1LayoutC, VgpuBar1SlotC, VgpuBar1SyncState,
    VgpuChanSubmitState, VgpuDoorbellTicket, VgpuFenceQueue, VgpuPendingFenceC, VgpuReleaseFsm,
    vgpu_bar1_layout_v1, vgpu_bar1_slot_v1, vgpu_bar1_sync_begin, vgpu_bar1_sync_finish,
    vgpu_bar1_sync_init, vgpu_bar1_sync_mark_dirty, vgpu_bar1_sync_mark_revoked,
    vgpu_bar1_sync_needs, vgpu_chan_submit_begin_prepare, vgpu_chan_submit_commit_doorbell,
    vgpu_chan_submit_deactivate, vgpu_chan_submit_note_flushed, vgpu_chan_submit_publish_active,
    vgpu_chan_submit_quarantine, vgpu_fence_eval_progress, vgpu_fence_queue_capacity,
    vgpu_fence_queue_get, vgpu_fence_queue_has_free_slot, vgpu_fence_queue_has_pending,
    vgpu_fence_queue_init, vgpu_fence_queue_push, vgpu_fence_queue_reset,
    vgpu_fence_queue_retire, vgpu_fence_queue_storage_size, vgpu_fence_queue_take_overflow,
    vgpu_policy_foreign_root_v1, vgpu_profile_engine_runlist_v1,
    vgpu_release_can_restart_same_owner, vgpu_release_init, vgpu_release_init_zero_fb,
    vgpu_release_is_quarantined, vgpu_release_is_reusable, vgpu_release_state, vgpu_release_step,
    vgpu_release_storage_size,
};
use super::{
    VGPU_ACTION_DENY, VGPU_ACTION_FORWARD, VGPU_ALLOW_KIND_ALLOC_CLASS, VGPU_ALLOW_KIND_RM_CONTROL,
    VGPU_ALLOW_KIND_RPC_FN, VGPU_BOOT_STATE_INVALID, VGPU_ERR_AGAIN, VGPU_ERR_BUF_TOO_SMALL,
    VGPU_ERR_DENIED, VGPU_ERR_INVAL, VGPU_ERR_NOT_FOUND, VGPU_ERR_QUARANTINE, VGPU_ERR_UNSUPPORTED,
    VGPU_OK, VGPU_POLICY_ENFORCED, VGPU_POLICY_PASSTHROUGH_RECORD, VGPU_POLICY_SHADOW_VERIFY,
    VGPU_VOL_FORCE0, VGPU_VOL_FORCE1, VGPU_VOL_GUEST, VgpuAllowlistDecision, VgpuHostBoot,
    VgpuTokenMap, VgpuWprLayout, vgpu_allowlist_decide, vgpu_boot_booter_load,
    vgpu_boot_check_clean, vgpu_boot_fwsec_frts, vgpu_boot_init, vgpu_boot_preboot_rpcs,
    vgpu_boot_state, vgpu_boot_teardown, vgpu_boot_wait_init_done, vgpu_boot_wpr_layout,
    vgpu_page_span_count, vgpu_range_ok, vgpu_sanitize_kind, vgpu_slice_ok, vgpu_tokenmap_init,
    vgpu_tokenmap_insert, vgpu_tokenmap_lookup, vgpu_tokenmap_remove,
    vgpu_tokenmap_remove_by_host, vgpu_vid_leaf_build, vgpu_vid_leaf_in_slice,
    vgpu_window_in_host_va_hole,
};
use vgpu_core::fbheap::{BLOCK_SIZE, BlockState, FbHeap};
use vgpu_core::kind::KIND_GENERIC;
use vgpu_core::types::{
    FB_MAX_ADDR, Generation, HOST_VA_HOLE_END, HOST_VA_HOLE_START, OwnerKey, VmId, WIN_2M,
    WIN_2M_MASK,
};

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

#[kani::proof]
fn prove_tokenmap_remove() {
    assert_eq!(
        unsafe { vgpu_tokenmap_remove(ptr::null_mut(), 1, 1, 0x10) },
        VGPU_ERR_INVAL
    );

    let mut storage = VgpuTokenMap::uninit_for_kani();
    let map_ptr = &raw mut storage;
    assert_eq!(unsafe { vgpu_tokenmap_init(map_ptr) }, VGPU_OK);

    // Distinct concrete VM IDs avoid symbolic path forks across 256-slot array
    // updates in CBMC symex while keeping generations, guest tokens, and host
    // tokens fully symbolic.
    let gen1: u64 = kani::any();
    let gen2: u64 = kani::any();
    let gt1: u32 = kani::any();
    let gt2: u32 = kani::any();
    let ht1: u32 = kani::any();
    let ht2: u32 = kani::any();

    assert_eq!(
        unsafe { vgpu_tokenmap_insert(map_ptr, 1, gen1, gt1, ht1) },
        VGPU_OK
    );
    assert_eq!(
        unsafe { vgpu_tokenmap_insert(map_ptr, 2, gen2, gt2, ht2) },
        VGPU_OK
    );

    // Removing VM 1's token leaves VM 2's token intact.
    assert_eq!(
        unsafe { vgpu_tokenmap_remove(map_ptr, 1, gen1, gt1) },
        VGPU_OK
    );
    let mut out: u32 = 0;
    assert_eq!(
        unsafe { vgpu_tokenmap_lookup(map_ptr, 1, gen1, gt1, &raw mut out) },
        VGPU_ERR_NOT_FOUND
    );
    assert_eq!(
        unsafe { vgpu_tokenmap_lookup(map_ptr, 2, gen2, gt2, &raw mut out) },
        VGPU_OK
    );
    assert_eq!(out, ht2);
}

#[kani::proof]
fn prove_tokenmap_remove_by_host() {
    assert_eq!(
        unsafe { vgpu_tokenmap_remove_by_host(ptr::null_mut(), 0x42) },
        0
    );

    let mut storage = VgpuTokenMap::uninit_for_kani();
    let map_ptr = &raw mut storage;
    assert_eq!(unsafe { vgpu_tokenmap_init(map_ptr) }, VGPU_OK);

    let gen1: u64 = kani::any();
    let gen2: u64 = kani::any();
    let gt_other: u32 = kani::any();
    let freed_host_tok: u32 = kani::any();
    let other_host_tok: u32 = kani::any();
    kani::assume(freed_host_tok != other_host_tok);

    // Insert two distinct guest aliases for the SAME VM/generation (plus a
    // third cross-VM alias) pointing to `freed_host_tok`, and one unrelated
    // channel entry pointing to `other_host_tok`.
    assert_eq!(
        unsafe { vgpu_tokenmap_insert(map_ptr, 1, gen1, 0x10, freed_host_tok) },
        VGPU_OK
    );
    assert_eq!(
        unsafe { vgpu_tokenmap_insert(map_ptr, 1, gen1, 0x20, freed_host_tok) },
        VGPU_OK
    );
    assert_eq!(
        unsafe { vgpu_tokenmap_insert(map_ptr, 2, gen2, gt_other, other_host_tok) },
        VGPU_OK
    );

    // Freeing the channel purges EVERY alias pointing to `freed_host_tok`.
    let purged = unsafe { vgpu_tokenmap_remove_by_host(map_ptr, freed_host_tok) };
    assert_eq!(purged, 2);

    // No arbitrary symbolic (probe_vm, probe_gen, probe_gt) can still resolve
    // to `freed_host_tok`, neither alias resolves, and VM 2's channel remains intact.
    let probe_vm: u32 = kani::any();
    let probe_gen: u64 = kani::any();
    let probe_gt: u32 = kani::any();
    let mut probe_out: u32 = 0;
    let rc = unsafe {
        vgpu_tokenmap_lookup(map_ptr, probe_vm, probe_gen, probe_gt, &raw mut probe_out)
    };
    if rc == VGPU_OK {
        assert_ne!(probe_out, freed_host_tok);
    }
    if probe_vm == 1 && probe_gen == gen1 && (probe_gt == 0x10 || probe_gt == 0x20) {
        assert_eq!(rc, VGPU_ERR_NOT_FOUND);
    }
    if probe_vm == 2 && probe_gen == gen2 && probe_gt == gt_other {
        assert_eq!(rc, VGPU_OK);
        assert_eq!(probe_out, other_host_tok);
    }
}

#[kani::proof]
fn prove_fbheap_in_slice_false_after_rm_overlap_and_poison() {
    let mut heap = FbHeap::init();
    let mut bstate = [BlockState::Reserved; 6];
    let mut bowner = [0u8; 6];

    assert!(
        heap.build_from_usable_range(
            &mut bstate,
            &mut bowner,
            6 * BLOCK_SIZE,
            BLOCK_SIZE,
            5 * BLOCK_SIZE,
        )
        .is_ok()
    );

    let ticket = heap.scrub_begin(&mut bstate, &mut bowner, 1, 4).unwrap();
    let fence = heap.scrub_submit(ticket).unwrap();
    assert!(
        heap.scrub_done(&mut bstate, &mut bowner, ticket, fence, 4, true, true)
            .is_ok()
    );

    let vm1 = OwnerKey {
        vm: VmId(1),
        generation: Generation(1),
    };
    let vm2 = OwnerKey {
        vm: VmId(2),
        generation: Generation(1),
    };
    let h1 = heap.alloc_slice(&mut bstate, &mut bowner, vm1, 2).unwrap();
    let h2 = heap.alloc_slice(&mut bstate, &mut bowner, vm2, 2).unwrap();

    assert!(heap.in_slice(h1, h1.slice.base, h1.slice.size));
    assert!(heap.in_slice_with_blocks(&bstate, &bowner, h1, h1.slice.base, h1.slice.size));

    // A GSP-RM allocation overlapping a block of h1 quarantines that block and poisons the heap.
    let hit_blk: u64 = if kani::any() { 1 } else { 2 };
    let off_in_blk: u64 = kani::any();
    kani::assume(off_in_blk < BLOCK_SIZE);
    let rm_size: u64 = kani::any();
    kani::assume(rm_size > 0 && rm_size <= BLOCK_SIZE - off_in_blk);
    assert!(
        heap.note_rm_alloc(
            &mut bstate,
            &mut bowner,
            hit_blk * BLOCK_SIZE + off_in_blk,
            rm_size,
        )
        .is_ok()
    );
    assert!(heap.poisoned);
    assert_eq!(bstate[hit_blk as usize], BlockState::Quarantined);

    // Both in_slice and in_slice_with_blocks MUST return false for any (addr, len).
    let addr: u64 = kani::any();
    let len: u64 = kani::any();
    assert!(!heap.in_slice(h1, addr, len));
    assert!(!heap.in_slice_with_blocks(&bstate, &bowner, h1, addr, len));
    assert!(!heap.in_slice(h2, addr, len));
    assert!(!heap.in_slice_with_blocks(&bstate, &bowner, h2, addr, len));
}

#[kani::proof]
fn prove_page_span_count_unaligned_and_overflow() {
    let gpa: u64 = kani::any();
    let size: u64 = kani::any();

    // Null output pointers rejected cleanly.
    let mut tmp: u64 = 0;
    assert_eq!(
        unsafe { vgpu_page_span_count(gpa, size, ptr::null_mut(), &raw mut tmp) },
        VGPU_ERR_INVAL
    );
    assert_eq!(
        unsafe { vgpu_page_span_count(gpa, size, &raw mut tmp, ptr::null_mut()) },
        VGPU_ERR_INVAL
    );

    let mut first_page: u64 = 0xaaaa;
    let mut page_count: u64 = 0xbbbb;
    let rc = unsafe { vgpu_page_span_count(gpa, size, &raw mut first_page, &raw mut page_count) };

    let sum_u128 = u128::from(gpa) + u128::from(size);
    let overflows = sum_u128 > u128::from(u64::MAX);
    if size == 0 || overflows {
        assert_eq!(rc, VGPU_ERR_INVAL);
        assert_eq!(first_page, 0);
        assert_eq!(page_count, 0);
    } else {
        assert_eq!(rc, VGPU_OK);
        assert_eq!(first_page & 0x0fff, 0);
        assert!(first_page <= gpa);
        assert!(u128::from(gpa) < u128::from(first_page) + 4096u128);
        assert!(page_count >= 1);

        let covered_end = u128::from(first_page) + u128::from(page_count) * 4096u128;
        let last_page_start = u128::from(first_page) + (u128::from(page_count) - 1) * 4096u128;
        let last_byte = sum_u128 - 1;

        // Every byte in [gpa, gpa + size) including the final byte is covered,
        // and the final page actually contains the final byte.
        assert!(covered_end >= sum_u128);
        assert!(last_page_start <= last_byte);
        assert!(last_byte < covered_end);
        assert!(last_page_start <= u128::from(u64::MAX));

        // Explicitly check unaligned descriptor spanning a page boundary (e.g. gpa=0x1800, size=0x1000 => 2 pages).
        let mut fp2: u64 = 0;
        let mut pc2: u64 = 0;
        assert_eq!(
            unsafe { vgpu_page_span_count(0x1800, 0x1000, &raw mut fp2, &raw mut pc2) },
            VGPU_OK
        );
        assert_eq!(fp2, 0x1000);
        assert_eq!(pc2, 2);
    }
}

#[kani::proof]
fn prove_rebar_bar1_layout_and_slot_isolation() {
    use vgpu_core::bar1_rebar::{
        bar1_slot_hw_offset, compute_bar1_layout, rebar_slot_pd0_location,
        rebar_slot_pt_pool_offsets, BAR1_FULL_PD0_HALF_BYTES, BAR1_FULL_SLOT_BYTES,
        BAR1_LEGACY_SLOT_BYTES, BAR1_PD0_SPAN_BYTES, BAR1_REBAR_PD0_POOL_OFF,
        BAR1_REBAR_POOL_BYTES, BAR1_REBAR_PT_BIG_BYTES, BAR1_REBAR_PT_SMALL_BYTES,
        BAR1_REBAR_SCRATCH_OFF, BAR1_REBAR_SLOT_PT_STRIDE,
    };

    let bar1_len: u64 = kani::any();
    let pool_bytes: u64 = kani::any();
    let layout = compute_bar1_layout(bar1_len, pool_bytes);

    let s1: u32 = kani::any();
    let s2: u32 = kani::any();

    let o1 = bar1_slot_hw_offset(layout, s1);
    let o2 = bar1_slot_hw_offset(layout, s2);
    assert_eq!(o1.is_some(), s1 < layout.max_slots);
    assert_eq!(o2.is_some(), s2 < layout.max_slots);

    if let (Some(a), Some(b)) = (o1, o2) {
        let gsp_reserved = if layout.rebar_mode {
            BAR1_PD0_SPAN_BYTES
        } else {
            BAR1_LEGACY_SLOT_BYTES
        };
        assert!(a >= gsp_reserved);
        assert!(b >= gsp_reserved);
        assert!(a.checked_add(layout.mmap_size).unwrap() <= bar1_len);
        assert!(b.checked_add(layout.mmap_size).unwrap() <= bar1_len);
        if s1 != s2 {
            assert!(a + layout.mmap_size <= b || b + layout.mmap_size <= a);
        }
    }

    if layout.rebar_mode && s1 < layout.max_slots && s2 < layout.max_slots {
        assert_eq!(layout.mmap_size, BAR1_FULL_SLOT_BYTES);
        assert!(layout.pd1_count >= 1 && layout.pd1_count <= 12);
        assert_eq!(layout.max_slots, layout.pd1_count * 2);

        let (pd1_a, pd0_a) = rebar_slot_pd0_location(layout, s1).unwrap();
        let (pd1_b, pd0_b) = rebar_slot_pd0_location(layout, s2).unwrap();
        assert!(pd1_a >= 1 && pd1_a <= layout.pd1_count);
        assert!(pd1_b >= 1 && pd1_b <= layout.pd1_count);
        assert!(pd0_a >= BAR1_REBAR_PD0_POOL_OFF);
        assert!(pd0_a + BAR1_FULL_PD0_HALF_BYTES <= BAR1_REBAR_SCRATCH_OFF);

        let (pts_a, ptb_a) = rebar_slot_pt_pool_offsets(layout, s1).unwrap();
        let (pts_b, _ptb_b) = rebar_slot_pt_pool_offsets(layout, s2).unwrap();
        assert_eq!(pts_a % 4096, 0);
        assert_eq!(ptb_a % 256, 0);
        assert_eq!(ptb_a, pts_a + BAR1_REBAR_PT_SMALL_BYTES);
        assert!(ptb_a + BAR1_REBAR_PT_BIG_BYTES <= BAR1_REBAR_PD0_POOL_OFF);
        assert!(BAR1_REBAR_SCRATCH_OFF < BAR1_REBAR_POOL_BYTES);
        assert!(BAR1_REBAR_POOL_BYTES <= pool_bytes);

        if s1 != s2 {
            assert!(pd0_a + BAR1_FULL_PD0_HALF_BYTES <= pd0_b || pd0_b + BAR1_FULL_PD0_HALF_BYTES <= pd0_a);
            assert!(pts_a + BAR1_REBAR_SLOT_PT_STRIDE <= pts_b || pts_b + BAR1_REBAR_SLOT_PT_STRIDE <= pts_a);
        }
    }
}

#[kani::proof]
fn prove_stale_ticket_cannot_commit() {
    let mut st = VgpuChanSubmitState {
        lifecycle: 0,
        reserved: 0,
        incarnation: 0,
        mirror_epoch: 0,
        last_committed_seq: 0,
    };
    unsafe {
        let inc: u64 = kani::any();
        kani::assume(inc > 0 && inc < u64::MAX - 2);
        assert_eq!(vgpu_chan_submit_begin_prepare(&mut st, inc), VGPU_OK);

        // Ticket while still Preparing must NEVER commit.
        let t_prep = VgpuDoorbellTicket {
            incarnation: inc,
            seq: 1,
            required_mirror_epoch: 0,
            pre_sync_ok: 1,
            vm_quarantined: 0,
        };
        assert_eq!(vgpu_chan_submit_commit_doorbell(&mut st, &t_prep), 0);

        // Publish Active after protection + mirror + flush succeed.
        assert_eq!(vgpu_chan_submit_publish_active(&mut st, 1, 1, 1), VGPU_OK);
        let epoch: u64 = kani::any();
        assert_eq!(vgpu_chan_submit_note_flushed(&mut st, epoch), VGPU_OK);

        // Arbitrary ticket: commit iff all invariants hold.
        let ticket = VgpuDoorbellTicket {
            incarnation: kani::any(),
            seq: kani::any(),
            required_mirror_epoch: kani::any(),
            pre_sync_ok: kani::any(),
            vm_quarantined: kani::any(),
        };
        let committed = vgpu_chan_submit_commit_doorbell(&mut st, &ticket);
        let expected = ticket.pre_sync_ok != 0
            && ticket.vm_quarantined == 0
            && ticket.incarnation == inc
            && epoch >= ticket.required_mirror_epoch
            && ticket.seq > 0;
        assert_eq!(committed != 0, expected);
        // Replay of the exact same ticket must NEVER commit a second time.
        if committed != 0 {
            assert_eq!(vgpu_chan_submit_commit_doorbell(&mut st, &ticket), 0);
        }
    }
}

#[kani::proof]
fn prove_two_pending_fences_survive_and_unknown_never_completes() {
    let mut q_storage = core::mem::MaybeUninit::<VgpuFenceQueue>::uninit();
    unsafe {
        let qp = q_storage.as_mut_ptr();
        assert_eq!(vgpu_fence_queue_init(qp), VGPU_OK);

        let f1 = VgpuPendingFenceC {
            active: 1,
            chan_idx: 1,
            chan_incarnation: 10,
            uaddr: 0x1000,
            userd_is_sys: 1,
            gp_entries: 1024,
            put_target: 5,
            sem_valid: 1,
            sem_pa: 0x2000,
            sem_is_sys: 1,
            sem_val: 42,
            dirty_full: 0,
            dirty_cnt: 1,
            dirty_pages: [0x3000, 0, 0, 0, 0, 0, 0, 0],
            age: 0,
            reserved: 0,
        };
        let mut f2 = f1;
        f2.chan_idx = 2;
        f2.chan_incarnation = 20;
        f2.put_target = 9;
        f2.sem_val = 99;
        f2.dirty_pages[0] = 0x4000;

        let mut s1 = 99u32;
        let mut s2 = 99u32;
        assert_eq!(vgpu_fence_queue_push(qp, &f1, &mut s1), VGPU_OK);
        assert_eq!(vgpu_fence_queue_push(qp, &f2, &mut s2), VGPU_OK);
        assert_ne!(s1, s2);

        let mut out1 = f1;
        let mut out2 = f2;
        assert_eq!(vgpu_fence_queue_get(qp, s1, &mut out1), 1);
        assert_eq!(vgpu_fence_queue_get(qp, s2, &mut out2), 1);
        assert_eq!(out1.chan_idx, 1);
        assert_eq!(out1.sem_val, 42);
        assert_eq!(out2.chan_idx, 2);
        assert_eq!(out2.sem_val, 99);

        // Failed GP read or failed semaphore read MUST return Unknown (never Completed).
        let gp_get: u32 = kani::any();
        let sem_cur: u32 = kani::any();
        assert_eq!(
            vgpu_fence_eval_progress(1, 0, gp_get, 5, 1024, 1, 1, sem_cur, 42),
            VGPU_FENCE_UNKNOWN
        );
        assert_eq!(
            vgpu_fence_eval_progress(1, 1, gp_get, 5, 1024, 1, 0, sem_cur, 42),
            VGPU_FENCE_UNKNOWN
        );
        assert_eq!(
            vgpu_fence_eval_progress(0, 0, gp_get, 5, 1024, 0, 0, sem_cur, 42),
            VGPU_FENCE_UNKNOWN
        );
    }
}

#[kani::proof]
fn prove_bar1_sync_and_release_quarantine_fail_closed() {
    let mut b1 = VgpuBar1SyncState {
        dirty_gen: 0,
        synced_gen: 0,
        synced: 0,
        quarantined: 0,
    };
    unsafe {
        assert_eq!(vgpu_bar1_sync_init(&mut b1), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_needs(&b1), 1);
        let mut g = 0u64;
        assert_eq!(vgpu_bar1_sync_begin(&b1, &mut g), VGPU_OK);
        // Alloc or PD0 read failure must NOT disarm pending dirty work.
        assert_ne!(vgpu_bar1_sync_finish(&mut b1, g, 0, 1, 1), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_needs(&b1), 1);
        assert_eq!(b1.synced, 0);
        // Flush failure must permanently quarantine without marking synced.
        assert_eq!(vgpu_bar1_sync_finish(&mut b1, g, 1, 1, 0), VGPU_ERR_QUARANTINE);
        assert_eq!(b1.quarantined, 1);
        assert_eq!(b1.synced, 0);
        // Once quarantined, subsequent finish cannot recover.
        assert_eq!(vgpu_bar1_sync_finish(&mut b1, g, 1, 1, 1), VGPU_ERR_QUARANTINE);
        assert_eq!(b1.synced, 0);
    }

    // Release FSM: failed step transitions permanently to Quarantined, never reusable.
    let mut rel_storage = core::mem::MaybeUninit::<VgpuReleaseFsm>::uninit();
    unsafe {
        let rp = rel_storage.as_mut_ptr();
        assert_eq!(vgpu_release_init(rp, 1, 1, 0x2000_0000, 0x8000_0000), VGPU_OK);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CLOSE_ADMISSION, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CONFIRM_PREEMPT, 0), VGPU_ERR_QUARANTINE);
        assert_eq!(vgpu_release_is_quarantined(rp), 1);
        assert_eq!(vgpu_release_is_reusable(rp), 0);
    }

    // Zero-FB Release FSM: null/misaligned refused, full 7-step release reaches Reusable,
    // and any failed step permanently quarantines.
    let mut zrel_storage = core::mem::MaybeUninit::<VgpuReleaseFsm>::uninit();
    unsafe {
        assert_eq!(vgpu_release_init_zero_fb(ptr::null_mut(), 1, 1), VGPU_ERR_INVAL);
        let bad = 1usize as *mut VgpuReleaseFsm;
        assert_eq!(vgpu_release_init_zero_fb(bad, 1, 1), VGPU_ERR_INVAL);
        let zrp = zrel_storage.as_mut_ptr();
        assert_eq!(vgpu_release_init_zero_fb(zrp, 2, 7), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CLOSE_ADMISSION, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CONFIRM_PREEMPT, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_MARK_LEAVES_CLEARED, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CONFIRM_INVALIDATE, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CONFIRM_VAS_FREED, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_MARK_SYS_UNPINNED, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CONFIRM_SCRUB, 1), VGPU_OK);
        assert_eq!(vgpu_release_is_quarantined(zrp), 0);
        assert_eq!(vgpu_release_is_reusable(zrp), 1);

        assert_eq!(vgpu_release_init_zero_fb(zrp, 3, 9), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CLOSE_ADMISSION, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(zrp, VGPU_REL_OP_CONFIRM_PREEMPT, 0), VGPU_ERR_QUARANTINE);
        assert_eq!(vgpu_release_is_quarantined(zrp), 1);
        assert_eq!(vgpu_release_is_reusable(zrp), 0);
    }
}

#[kani::proof]
fn prove_bar1_layout_v1_forced_fallback_and_slot_overflow() {
    let mut l = VgpuBar1LayoutC {
        bar1_phys_len: 0,
        pool_bytes: 0,
        rebar_mode: 0,
        pd1_count: 0,
        max_slots: 0,
        pd0_slots_per_vm: 0,
        mmap_size_per_vm: 0,
        gsp_reserved_bytes: 0,
        pd0_pool_off: 0,
        scratch_off: 0,
    };
    let mut slot = VgpuBar1SlotC {
        hw_bar1_off: 0,
        mmap_size: 0,
        pd0_pa: 0,
        pd0_bytes: 0,
        pt_small_pa: 0,
        pt_big_pa: 0,
        pt_big_stride: 0,
        pd1_index: 0,
        pd0_slots: 0,
    };
    unsafe {
        // Forced legacy fallback on an 8 GiB BAR1 produces 3 x 64 MiB.
        assert_eq!(
            vgpu_bar1_layout_v1(8u64 << 30, 16u64 << 20, VGPU_BAR1_MODE_CAP_LEGACY, &mut l),
            VGPU_OK
        );
        assert_eq!(l.rebar_mode, 0);
        assert_eq!(l.max_slots, 3);
        assert_eq!(l.mmap_size_per_vm, 64u64 << 20);
        assert_eq!(l.scratch_off & 0x1f_ffff, 0);
        assert!(l.scratch_off + 0x0010_0000 + 0x1000 <= l.pool_bytes);

        // Full 8 GiB layout + overflow base address must be rejected cleanly.
        assert_eq!(
            vgpu_bar1_layout_v1(8u64 << 30, 16u64 << 20, VGPU_BAR1_MODE_CAP_FULL, &mut l),
            VGPU_OK
        );
        assert_eq!(l.rebar_mode, 1);
        assert_eq!(l.max_slots, 24);
        let bad_base: u64 = u64::MAX - 0x100;
        let s: u32 = kani::any();
        kani::assume(s < 24);
        assert_eq!(vgpu_bar1_slot_v1(&l, s, bad_base, 0x5_ef40_0000, &mut slot), VGPU_ERR_INVAL);
        assert_eq!(vgpu_bar1_slot_v1(&l, s, 0x5_f010_0000, bad_base, &mut slot), VGPU_ERR_INVAL);
        assert_eq!(vgpu_bar1_slot_v1(&l, s, 0x5_f010_0000, 0x5_ef40_0000, &mut slot), VGPU_OK);
        assert!(slot.hw_bar1_off >= 512u64 << 20);
        assert_eq!(slot.mmap_size, 256u64 << 20);
    }
}

#[kani::proof]
fn prove_policy_roles_and_unknowns() {
    let gh: u32 = kani::any();
    let pfx = gh & 0xffff_0000;
    if (pfx >= 0xc1a1_0000 && pfx <= 0xc1b8_0000) || (pfx >= 0xc1d1_0000 && pfx <= 0xc1df_0000) {
        assert_eq!(vgpu_policy_foreign_root_v1(gh, 0, 0xc1d0_0001, 1), 1);
    }
    assert_eq!(vgpu_policy_foreign_root_v1(0xc1d0_0001, 0, 0xc1d0_0001, 0), 1);
    assert_eq!(vgpu_policy_foreign_root_v1(0xc1d0_0001, 0, 0xc1d0_0001, 1), 0);

    let rl: u32 = kani::any();
    if rl > 6 || rl == 5 {
        assert_eq!(
            vgpu_profile_engine_runlist_v1(VGPU_CHIP_PROFILE_GA102_RTX3090, rl, 0, 1, 0, 1, 1),
            0
        );
    }
    // TU102 SEC2 runlist 3 and >10 are unconditionally denied; async LCE runlists 8..10 allowed for CE.
    assert_eq!(
        vgpu_profile_engine_runlist_v1(VGPU_CHIP_PROFILE_TU102_RTX2080TI, 3, 0, 1, 1, 1, 1),
        0
    );
    assert_eq!(
        vgpu_profile_engine_runlist_v1(VGPU_CHIP_PROFILE_TU102_RTX2080TI, 8, 0, 1, 0, 0, 0),
        1
    );
    // GB202 SEC2 runlist 4 is unconditionally denied.
    assert_eq!(
        vgpu_profile_engine_runlist_v1(VGPU_CHIP_PROFILE_GB202_RTX5090, 4, 1, 1, 1, 1, 1),
        0
    );
    // Unknown profile fails closed.
    assert_eq!(
        vgpu_profile_engine_runlist_v1(VGPU_CHIP_PROFILE_NONE, rl, 1, 1, 1, 1, 1),
        0
    );
}

#[kani::proof]
fn prove_gmmu_decode_pde_v1_alignment() {
    unsafe {
        let entry: u64 = kani::any();
        let mut pa: u64 = 0;
        let tag = vgpu_gmmu_decode_pde_v1(entry, 0, &mut pa);
        if tag == 2 || tag == 3 {
            assert_eq!(entry & 1, 0);
            assert_eq!(pa & 0xfff, 0);
        }
        let big_tag = vgpu_gmmu_decode_pde_v1(entry, 1, &mut pa);
        if big_tag == 2 || big_tag == 3 {
            assert_eq!(entry & 1, 0);
            assert_eq!(pa & 0xff, 0);
        }
    }
}

#[kani::proof]
fn prove_precopy_log_blocks_mixed_copy_fill_overlap() {
    use vgpu_core::ce_precopy::{PreCopyRangeLog, precopy_remap_fill_kind};

    let mut log = PreCopyRangeLog::new();
    let a: u64 = kani::any();
    let alen: u64 = kani::any();
    let b: u64 = kani::any();
    let blen: u64 = kani::any();
    kani::assume(alen >= 8 && alen <= 0x4_0000 && (alen & 7) == 0);
    kani::assume(blen >= 8 && blen <= 0x4_0000 && (blen & 7) == 0);
    kani::assume((a & 7) == 0 && a <= u64::MAX - alen);
    kani::assume((b & 7) == 0 && b <= u64::MAX - blen);

    assert!(log.check_and_record(a, alen));
    let second_ok = log.check_and_record(b, blen);
    let overlaps = a < b + blen && b < a + alen;
    assert_eq!(second_ok, !overlaps);

    // REMAP fill kind MUST reject remap_ca with low 3 bits == 0 (0x0 invalid or 0x8 sparse).
    let rc_comp: u32 = kani::any();
    let rc_ca: u32 = kani::any();
    let dspan: u64 = kani::any();
    let kind = precopy_remap_fill_kind(rc_comp, rc_ca, dspan);
    if (rc_ca & 7) == 0 {
        assert!(kind.is_none());
    }
    if let Some(k) = kind {
        assert!(k == 1 || k == 2);
        assert!(dspan >= 8 && (dspan & 7) == 0);
    }
}

/// Kani harness #32 (Astra Review Critical #1): symbolic `PD0.big` discrimination
/// proves a non-leaf with valid PDE aperture and `VOL=1` NEVER decodes as `Sparse`.
#[kani::proof]
fn prove_pd0_big_vol_dir_never_sparse() {
    use vgpu_core::gmmu_ga102::{CANONICAL_SPARSE, Pd0BigEntry, decode_ga102_pd0_big};

    let raw: u64 = kani::any();
    let d = decode_ga102_pd0_big(raw);
    let is_leaf = (raw & 1) != 0;
    let ap = (raw >> 1) & 3;
    if !is_leaf && ap != 0 {
        assert!(!matches!(d, Pd0BigEntry::Sparse));
        if ap == 1 {
            assert!(matches!(d, Pd0BigEntry::DirVid(_)));
        } else {
            assert!(matches!(d, Pd0BigEntry::DirSys(_)));
        }
    }
    if matches!(d, Pd0BigEntry::Sparse) {
        assert!(!is_leaf && ap == 0 && (raw & 8) != 0);
        assert_eq!(CANONICAL_SPARSE, 0x8);
    }
}

/// Kani harness #33 (Astra Review High #8 + monotonic PD0): proves
/// `vgpu_ce_precopy_monotonic_valid_v1` rejects any `0x8` sparse entry or
/// clearing of a non-zero slot, and `PreCopyRangeLog` rejects unaligned
/// destinations and overlaps with earlier deferred writes.
#[kani::proof]
fn prove_ce_monotonic_precopy_and_deferred_log() {
    use vgpu_core::ce_precopy::PreCopyRangeLog;

    let old_b: [u8; 16] = kani::any();
    let new_b: [u8; 16] = kani::any();
    let ok = unsafe { vgpu_ce_precopy_monotonic_valid_v1(old_b.as_ptr(), new_b.as_ptr(), 16) };
    if ok == 1 {
        assert!((new_b[0] & 7) != 0 || (new_b[8] & 7) != 0);
        if (new_b[0] & 7) == 0 {
            assert_eq!(new_b[0..8], [0u8; 8]);
            assert_eq!(old_b[0..8], [0u8; 8]);
        }
        if (new_b[8] & 7) == 0 {
            assert_eq!(new_b[8..16], [0u8; 8]);
            assert_eq!(old_b[8..16], [0u8; 8]);
        }
    }

    let mut log = PreCopyRangeLog::new();
    let h_pa: u64 = kani::any();
    kani::assume(h_pa < (1u64 << 40));
    if (h_pa & 7) != 0 {
        assert!(!log.can_record(h_pa, 16));
    } else {
        log.record_deferred(h_pa, 16);
        assert!(!log.can_record(h_pa, 16));
        assert!(!log.check_and_record(h_pa, 16));
    }
}

/// Kani harness #34 (Astra Review Medium #14): proves `vgpu_ce_batch_finish_v1`
/// rejects null output arrays when capacity > 0 and never reports more copied
/// entries than capacity.
#[kani::proof]
#[kani::unwind(5)]
fn prove_ce_batch_finish_ffi_contract() {
    let mut storage = [0u64; 1024];
    let regs = VgpuCeChanRegsC {
        carry_non_ce_skip: 0,
        subch_mask: 0x10,
        addr_domain_flags: 0,
        pad: [0; 2],
        src_pm: 1,
        dst_pm: 0,
        in_hi: 0,
        in_lo: 0,
        out_hi: 0,
        out_lo: 0,
        pitch_in: 0,
        pitch_out: 0,
        line_len: 16,
        line_cnt: 1,
        remap_ca: 0,
        remap_cb: 0,
        remap_comp: 0,
        ce_sem_hi: 0,
        ce_sem_lo: 0,
        ce_sem_pay: 0,
        host_sem_hi: 0,
        host_sem_lo: 0,
        host_sem_pay: 0,
        host_sem_pay_hi: 0,
        host_sem_hi2: 0,
        host_sem_lo2: 0,
        host_sem_pay2: 0,
        dst_blk_size: 0,
        dst_width: 0,
        dst_height: 0,
        dst_depth: 0,
        dst_layer: 0,
        dst_origin: 0,
        src_blk_size: 0,
        src_width: 0,
        src_height: 0,
        src_depth: 0,
        src_layer: 0,
        src_origin: 0,
    };
    let mut sum = core::mem::MaybeUninit::<VgpuCeBatchSummaryC>::uninit();
    let mut dirty_out = [0u64; 2];
    let mut miss_out = [0u64; 2];

    unsafe {
        assert!(vgpu_ce_batch_size_v1() <= core::mem::size_of_val(&storage));
        let st_ptr = storage.as_mut_ptr().cast::<core::ffi::c_void>();
        assert_eq!(
            vgpu_ce_batch_init_v1(st_ptr, &regs, 1, 0, 0x1_0000_0000, 0x1000_0000, ptr::null(), 0),
            VGPU_OK
        );
        // Seed nonempty dirty_pages and miss_vas lists so truncation at zero, short,
        // and exact capacities is actually exercised (Astra Round-2 #14).
        let st_mut = &mut *st_ptr.cast::<vgpu_hw::mdev_ce::CeBatchState>();
        st_mut.dirty_pages[0] = 0x1000;
        st_mut.dirty_pages[1] = 0x2000;
        st_mut.dirty_cnt = 2;
        st_mut.miss_vas[0] = 0x0020_0000;
        st_mut.miss_vas[1] = 0x0040_0000;
        st_mut.miss_va_cnt = 2;

        assert_eq!(
            vgpu_ce_batch_finish_v1(st_ptr, sum.as_mut_ptr(), ptr::null_mut(), 2, miss_out.as_mut_ptr(), 2),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_ce_batch_finish_v1(st_ptr, sum.as_mut_ptr(), dirty_out.as_mut_ptr(), 2, ptr::null_mut(), 2),
            VGPU_ERR_INVAL
        );
        let dcap: u32 = kani::any();
        let mcap: u32 = kani::any();
        kani::assume(dcap <= 2 && mcap <= 2);
        let rc = vgpu_ce_batch_finish_v1(
            st_ptr,
            sum.as_mut_ptr(),
            dirty_out.as_mut_ptr(),
            dcap,
            miss_out.as_mut_ptr(),
            mcap,
        );
        assert_eq!(rc, VGPU_OK);
        let s = sum.assume_init();
        assert_eq!(s.dirty_cnt, dcap.min(2));
        assert_eq!(s.miss_va_cnt, mcap.min(2));
        if dcap >= 1 {
            assert_eq!(dirty_out[0], 0x1000);
        }
        if dcap >= 2 {
            assert_eq!(dirty_out[1], 0x2000);
        }
        if mcap >= 1 {
            assert_eq!(miss_out[0], 0x0020_0000);
        }
        if mcap >= 2 {
            assert_eq!(miss_out[1], 0x0040_0000);
        }
        assert_eq!(s.batch_dirty_full, u32::from(dcap < 2 || mcap < 2));
    }
}

#[kani::proof]
fn prove_ce_shadow_zero_max_wrap_and_abort_unpublished() {
    let mut storage = [0u64; 512];
    let mut res = VgpuCeShadowReservationC {
        res_id: 0,
        pb_start_dw: 0,
        pb_len_dw: 0,
        pb_consumed_dw: 0,
        gpe_start: 0,
        gpe_cnt: 0,
        guest_put_after: 0,
    };
    let mut hw_put = 0u32;
    let mut stats = VgpuCeShadowStatsC {
        pb_used_dw: 0,
        gpe_used: 0,
        lease_count: 0,
        peak_pb_used_dw: 0,
        peak_gpe_used: 0,
        guest_gp_get: 0,
        total_stalls: 0,
        total_copied_bytes: 0,
    };

    unsafe {
        assert!(vgpu_ce_shadow_size_v1() <= core::mem::size_of_val(&storage));
        let st = storage.as_mut_ptr().cast::<core::ffi::c_void>();
        assert_eq!(vgpu_ce_shadow_init_v1(ptr::null_mut(), 64, 8, 8), VGPU_ERR_INVAL);
        assert_eq!(vgpu_ce_shadow_init_v1(st, 0, 8, 8), VGPU_ERR_INVAL);
        assert_eq!(vgpu_ce_shadow_init_v1(st, 64, 1, 8), VGPU_ERR_INVAL);
        assert_eq!(vgpu_ce_shadow_init_v1(st, 64, 8, 8), VGPU_OK);

        // Zero and over-capacity batches rejected deterministically with BUF_TOO_SMALL.
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 0, 1, 1, &mut res), VGPU_ERR_BUF_TOO_SMALL);
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 65, 1, 1, &mut res), VGPU_ERR_BUF_TOO_SMALL);
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 4, 8, 1, &mut res), VGPU_ERR_BUF_TOO_SMALL);

        // Reserve -> seal -> abort_unpublished (e.g. final GPE failure) leaves entire batch unpublished.
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 40, 2, 3, &mut res), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_abort_unpublished_v1(st), VGPU_OK);
        // No second abort when Idle.
        assert_eq!(vgpu_ce_shadow_abort_unpublished_v1(st), VGPU_ERR_INVAL);
        assert_eq!(vgpu_ce_shadow_stats_v1(st, &mut stats), VGPU_OK);
        assert_eq!(stats.lease_count, 0);
        assert_eq!(stats.pb_used_dw, 0);
        assert_eq!(stats.gpe_used, 0);

        // Publish batch 1 (40 dw at 0..40), then batch 2 (30 dw wraps to 0 -> RetryFull because 24+30 > 24 free).
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 40, 2, 1, &mut res), VGPU_OK);
        assert_eq!(res.pb_start_dw, 0);
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_publish_v1(st, 1, 1, 1, &mut hw_put), VGPU_OK);
        // Post-publication abort is impossible.
        assert_eq!(vgpu_ce_shadow_abort_unpublished_v1(st), VGPU_ERR_INVAL);
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 30, 2, 2, &mut res), VGPU_ERR_AGAIN);
        assert_eq!(vgpu_ce_shadow_stats_v1(st, &mut stats), VGPU_OK);
        assert_eq!(stats.lease_count, 1);
        assert_eq!(stats.total_stalls, 1);
    }
}

#[kani::proof]
#[kani::unwind(8)]
fn prove_ce_shadow_stale_duplicate_and_isolation_reset() {
    let mut storage = [0u64; 512];
    let mut res = VgpuCeShadowReservationC {
        res_id: 0,
        pb_start_dw: 0,
        pb_len_dw: 0,
        pb_consumed_dw: 0,
        gpe_start: 0,
        gpe_cnt: 0,
        guest_put_after: 0,
    };
    let mut ret = VgpuCeShadowRetireC {
        retired_count: 0,
        new_guest_gp_get: 0,
        remaining_leases: 0,
        pad: 0,
    };
    let mut hw_put = 0u32;

    unsafe {
        let st = storage.as_mut_ptr().cast::<core::ffi::c_void>();
        assert_eq!(vgpu_ce_shadow_init_v1(st, 64, 8, 8), VGPU_OK);

        // Publish 2 leases: seq=10 (pb 0..32) and seq=20 (pb 32..56).
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 32, 2, 2, &mut res), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_publish_v1(st, 7, 3, 10, &mut hw_put), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 24, 2, 5, &mut res), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_publish_v1(st, 7, 3, 20, &mut hw_put), VGPU_OK);

        // Wrong vm_gen / wrong chan_inc / stale seq retire 0 leases.
        assert_eq!(vgpu_ce_shadow_retire_v1(st, 8, 3, 20, &mut ret), VGPU_OK);
        assert_eq!(ret.retired_count, 0);
        assert_eq!(ret.remaining_leases, 2);
        assert_eq!(vgpu_ce_shadow_retire_v1(st, 7, 4, 20, &mut ret), VGPU_OK);
        assert_eq!(ret.retired_count, 0);
        assert_eq!(vgpu_ce_shadow_retire_v1(st, 7, 3, 9, &mut ret), VGPU_OK);
        assert_eq!(ret.retired_count, 0);

        // Unconfirmed isolation refuses reset; live leases stay protected.
        assert_eq!(vgpu_ce_shadow_reset_isolated_v1(st, 0), VGPU_ERR_DENIED);

        // Retire seq=10 cleanly, then duplicate completion retires 0.
        assert_eq!(vgpu_ce_shadow_retire_v1(st, 7, 3, 10, &mut ret), VGPU_OK);
        assert_eq!(ret.retired_count, 1);
        assert_eq!(ret.new_guest_gp_get, 2);
        assert_eq!(ret.remaining_leases, 1);
        assert_eq!(vgpu_ce_shadow_retire_v1(st, 7, 3, 10, &mut ret), VGPU_OK);
        assert_eq!(ret.retired_count, 0);

        // Wrap-around reservation (20 dw > 8 tail_rem, 8+20 <= 40 avail) lands contiguously at 0..20!
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 20, 2, 7, &mut res), VGPU_OK);
        assert_eq!(res.pb_start_dw, 0);
        assert_eq!(res.pb_consumed_dw, 28);
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        // Sequence exhaustion (u64::MAX) rejected fail-closed!
        assert_eq!(vgpu_ce_shadow_publish_v1(st, 7, 3, u64::MAX, &mut hw_put), VGPU_ERR_DENIED);
        assert_eq!(vgpu_ce_shadow_publish_v1(st, 7, 3, 30, &mut hw_put), VGPU_OK);

        // Confirmed hardware isolation reclaims all remaining leases cleanly.
        assert_eq!(vgpu_ce_shadow_reset_isolated_v1(st, 1), VGPU_OK);
    }
}

#[kani::proof]
fn prove_ce_shadow_rebuild_gpe_and_comp_pb_v1() {
    let mut storage = [0u64; 512];
    let mut res = VgpuCeShadowReservationC {
        res_id: 0,
        pb_start_dw: 0,
        pb_len_dw: 0,
        pb_consumed_dw: 0,
        gpe_start: 0,
        gpe_cnt: 0,
        guest_put_after: 0,
    };
    let g0: u32 = kani::any();
    let g1: u32 = kani::any();
    let need_dw: u32 = kani::any();
    let rel_off_dw: u32 = kani::any();
    let dw: u32 = kani::any();
    let mut hg0: u32 = 0;
    let mut hg1: u32 = 0;

    const SHADOW_PB_VA: u64 = 0x00FF_E001_0000u64;
    const SHADOW_COMP_VA: u64 = 0x00FF_E01F_F000u64;
    const RING_PB_CAP: u32 = 256u32;

    kani::assume(need_dw >= 1 && need_dw <= RING_PB_CAP);

    unsafe {
        let st = storage.as_mut_ptr().cast::<core::ffi::c_void>();
        assert_eq!(vgpu_ce_shadow_init_v1(st, RING_PB_CAP, 8, 8), VGPU_OK);
        // Idle ring (no active reservation) must reject GPE rebuild.
        assert_eq!(
            vgpu_ce_shadow_rebuild_gpe_slot_v1(st, 1, 0, 0, 0, 0, 1, &mut hg0, &mut hg1),
            VGPU_ERR_DENIED
        );

        assert_eq!(vgpu_ce_shadow_reserve_v1(st, need_dw, 2, 1, &mut res), VGPU_OK);
        assert!(res.res_id > 0);
        // Stale/wrong reservation id must be rejected even for an in-bounds span!
        assert_eq!(
            vgpu_ce_shadow_rebuild_gpe_slot_v1(
                st,
                res.res_id + 1,
                0,
                0,
                0,
                0,
                1,
                &mut hg0,
                &mut hg1
            ),
            VGPU_ERR_DENIED
        );

        let rc = vgpu_ce_shadow_rebuild_gpe_slot_v1(
            st,
            res.res_id,
            0,
            g0,
            g1,
            rel_off_dw,
            dw,
            &mut hg0,
            &mut hg1,
        );
        let cond_or_rsvd = (g0 & 3u32) != 0 || (g1 & (1u32 << 8)) != 0;
        let bad_span = dw == 0
            || dw > 65536
            || rel_off_dw.checked_add(dw).is_none_or(|end| end > res.pb_len_dw);
        if cond_or_rsvd || bad_span {
            assert_eq!(rc, VGPU_ERR_DENIED);
        } else {
            assert_eq!(rc, VGPU_OK);
            assert_eq!(hg0 & 3u32, 0); // unconditional only
            assert_eq!(hg1 & (1u32 << 8), 0); // reserved bit clear
            assert_eq!((hg1 >> 10) & 0x1f_ffffu32, dw);
            assert_eq!(hg1 & ((1u32 << 31) | (1u32 << 9)), g1 & ((1u32 << 31) | (1u32 << 9))); // SYNC + LEVEL preserved
            let decoded_va = (u64::from(hg1 & 0xffu32) << 32) | u64::from(hg0 & !3u32);
            let res_start_va = SHADOW_PB_VA + u64::from(res.pb_start_dw) * 4u64;
            let res_end_va = res_start_va + u64::from(res.pb_len_dw) * 4u64;
            let expected_va = res_start_va + u64::from(rel_off_dw) * 4u64;
            let expected_end = expected_va + u64::from(dw) * 4u64;
            assert_eq!(decoded_va, expected_va);
            // Strictly confined inside the ACTIVE reservation (cannot escape into adjacent pool or completion page).
            assert!(decoded_va >= res_start_va);
            assert!(expected_end <= res_end_va);
            assert!(expected_end <= SHADOW_COMP_VA);
        }

        // Once sealed, GPE rebuild against the old reservation must be denied!
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        assert_eq!(
            vgpu_ce_shadow_rebuild_gpe_slot_v1(st, res.res_id, 0, 0, 0, 0, 1, &mut hg0, &mut hg1),
            VGPU_ERR_DENIED
        );

        let seq: u64 = kani::any();
        let r_lo: u32 = kani::any();
        let r_hi: u32 = kani::any();
        let r_pay_lo: u32 = kani::any();
        let r_pay_hi: u32 = kani::any();
        let mut pb = [0u32; 9];
        let mut written: u32 = 0;
        let crc = vgpu_ce_shadow_build_comp_pb_slot_v1(pb.as_mut_ptr(), 9, seq, 0, &mut written);
        if seq == 0 {
            assert_eq!(crc, VGPU_ERR_DENIED);
        } else {
            assert_eq!(crc, VGPU_OK);
            assert_eq!(written, 9);
            assert_eq!(pb[3], 0x2005_0017u32);
            assert_eq!(pb[4], (SHADOW_COMP_VA & 0xffff_fffcu64) as u32);
            assert_eq!(pb[5], ((SHADOW_COMP_VA >> 32) & 0xffu64) as u32);
            assert_eq!((u64::from(pb[7]) << 32) | u64::from(pb[6]), seq);
            // SEM_EXECUTE MUST be the final word of the completion PB (zero trailing commands).
            assert_eq!(pb[8], 0x0110_0001u32); // RELEASE | WFI | 64BIT
        }
        let mut rpb = [0u32; 5];
        let mut rwritten: u32 = 0;
        assert_eq!(
            vgpu_ce_shadow_build_restore_pb_v1(
                rpb.as_mut_ptr(),
                5,
                r_lo,
                r_hi,
                r_pay_lo,
                r_pay_hi,
                &mut rwritten,
            ),
            VGPU_OK
        );
        assert_eq!(rwritten, 5);
        assert_eq!(rpb[0], 0x2004_0017u32);
        assert_eq!(rpb[1], r_lo);
        assert_eq!(rpb[2], r_hi);
        assert_eq!(rpb[3], r_pay_lo);
        assert_eq!(rpb[4], r_pay_hi);
    }
}

#[kani::proof]
#[kani::unwind(8)]
fn prove_ce_shadow_final_gpe_abort_leaves_batch_unpublished() {
    let mut storage = [0u64; 1024];
    let mut res = VgpuCeShadowReservationC {
        res_id: 0,
        pb_start_dw: 0,
        pb_len_dw: 0,
        pb_consumed_dw: 0,
        gpe_start: 0,
        gpe_cnt: 0,
        guest_put_after: 0,
    };
    let mut st_before = VgpuCeShadowStatsC {
        pb_used_dw: 0,
        gpe_used: 0,
        lease_count: 0,
        peak_pb_used_dw: 0,
        peak_gpe_used: 0,
        guest_gp_get: 0,
        total_stalls: 0,
        total_copied_bytes: 0,
    };
    let mut st_after = st_before;
    let mut hw_put = 0u32;

    unsafe {
        let st = storage.as_mut_ptr().cast::<core::ffi::c_void>();
        assert_eq!(vgpu_ce_shadow_init_v1(st, 64, 8, 8), VGPU_OK);
        // Seed nonempty live lease.
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, 16, 2, 2, &mut res), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_publish_v1(st, 3, 1, 1, &mut hw_put), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_stats_v1(st, &mut st_before), VGPU_OK);

        // Reserve a second batch, simulate failure on final GPE (before or after seal) -> abort.
        let need_dw: u32 = kani::any();
        kani::assume(need_dw >= 1 && need_dw <= 48);
        assert_eq!(vgpu_ce_shadow_reserve_v1(st, need_dw, 3, 5, &mut res), VGPU_OK);
        if kani::any() {
            assert_eq!(vgpu_ce_shadow_seal_v1(st), VGPU_OK);
        }
        assert_eq!(vgpu_ce_shadow_abort_unpublished_v1(st), VGPU_OK);
        assert_eq!(vgpu_ce_shadow_stats_v1(st, &mut st_after), VGPU_OK);

        // Entire aborted batch remains unpublished; live state is completely unchanged!
        assert_eq!(st_after.pb_used_dw, st_before.pb_used_dw);
        assert_eq!(st_after.gpe_used, st_before.gpe_used);
        assert_eq!(st_after.lease_count, st_before.lease_count);
        assert_eq!(st_after.guest_gp_get, st_before.guest_gp_get);
        assert_eq!(st_after.total_copied_bytes, st_before.total_copied_bytes);
    }
}

#[kani::proof]
fn prove_pci_candidate_and_chip_detect_v1() {
    use vgpu_hw::chip::{ChipId, pci_expected_chip};

    let ven: u16 = kani::any();
    let dev: u16 = kani::any();
    let expected_chip = pci_expected_chip(dev);
    let cand = vgpu_pci_candidate_v1(ven, dev);
    if ven == 0x10de && expected_chip.is_some() {
        assert_eq!(cand, VGPU_OK);
    } else {
        assert_eq!(cand, VGPU_ERR_UNSUPPORTED);
    }

    // Null and misaligned pointers fail closed without UB.
    let mut info = VgpuChipInfoV1 {
        profile_id: 0xdead_beef,
        ..VgpuChipInfoV1::default()
    };
    let probe = VgpuChipProbeV1 {
        pci_vendor: ven,
        pci_device: dev,
        boot0_state: kani::any(),
        boot0_raw: kani::any(),
        boot42_state: kani::any(),
        boot42_raw: kani::any(),
    };
    unsafe {
        assert_eq!(vgpu_chip_detect_v1(ptr::null(), &mut info), VGPU_ERR_INVAL);
        assert_eq!(info.profile_id, VGPU_CHIP_PROFILE_NONE);
        assert_eq!(vgpu_chip_detect_v1(&probe, ptr::null_mut()), VGPU_ERR_INVAL);
        let bad_in = 1usize as *const VgpuChipProbeV1;
        let bad_out = 1usize as *mut VgpuChipInfoV1;
        assert_eq!(vgpu_chip_detect_v1(bad_in, &mut info), VGPU_ERR_INVAL);
        assert_eq!(info.profile_id, VGPU_CHIP_PROFILE_NONE);
        assert_eq!(vgpu_chip_detect_v1(&probe, bad_out), VGPU_ERR_INVAL);

        let rc = vgpu_chip_detect_v1(&probe, &mut info);
        if rc == VGPU_OK {
            assert_eq!(probe.pci_vendor, 0x10de);
            assert_eq!(probe.boot0_state, VGPU_REG_STATE_VALID);
            assert_eq!(probe.boot42_state, VGPU_REG_STATE_VALID);
            let boot0_10b = ((probe.boot0_raw >> 20) & 0x1ff) | (((probe.boot0_raw >> 8) & 1) << 9);
            let boot42_10b = (probe.boot42_raw >> 20) & 0x3ff;
            assert_eq!(boot0_10b, boot42_10b);
            let exp = expected_chip.unwrap();
            assert_eq!(boot0_10b, exp as u32);
            assert_eq!(info.chip_id, exp as u32);
            assert_eq!(info.guest_pci_vendor, 0x10de);
            assert_eq!(info.guest_pci_device, probe.pci_device);
            assert_eq!(info.reg_vf_doorbell, 0x00bb_0090);
            assert_eq!(info.reg_mmu_inv_trigger, 0x00b8_30b0);
            if info.profile_id == VGPU_CHIP_PROFILE_GA102_RTX3090 {
                assert!(matches!(
                    exp,
                    ChipId::Ga102
                        | ChipId::Ga103
                        | ChipId::Ga104
                        | ChipId::Ga106
                        | ChipId::Ga107
                ));
                assert_eq!(info.gpu_va_bits, 49);
                assert_eq!(info.gpfifo_va_bits, 40);
                assert_eq!(info.dma_mask_bits, 40);
            } else if info.profile_id == VGPU_CHIP_PROFILE_TU102_RTX2080TI {
                assert!(matches!(
                    exp,
                    ChipId::Tu102
                        | ChipId::Tu104
                        | ChipId::Tu106
                        | ChipId::Tu116
                        | ChipId::Tu117
                ));
                assert_eq!(info.gpu_va_bits, 49);
                assert_eq!(info.gpfifo_va_bits, 40);
                assert_eq!(info.dma_mask_bits, 40);
            } else if info.profile_id == VGPU_CHIP_PROFILE_AD102_RTX4090 {
                assert!(matches!(
                    exp,
                    ChipId::Ad102
                        | ChipId::Ad103
                        | ChipId::Ad104
                        | ChipId::Ad106
                        | ChipId::Ad107
                ));
                assert_eq!(info.gpu_va_bits, 49);
                assert_eq!(info.gpfifo_va_bits, 40);
                assert_eq!(info.dma_mask_bits, 40);
            } else if info.profile_id == VGPU_CHIP_PROFILE_GB202_RTX5090 {
                assert!(matches!(exp, ChipId::Gb202 | ChipId::Gb203 | ChipId::Gb205));
                assert_eq!(info.gpu_va_bits, 57);
                assert_eq!(info.gpfifo_va_bits, 40);
                assert_eq!(info.dma_mask_bits, 52);
            } else {
                assert_eq!(info.profile_id, VGPU_CHIP_PROFILE_GB10_DGX_SPARK);
                assert_eq!(probe.pci_device, 0x2e12);
                assert_eq!(boot0_10b, 0x1bb);
                assert_eq!(boot42_10b, 0x1bb);
                assert_eq!(info.gpu_va_bits, 57);
                assert_eq!(info.gpfifo_va_bits, 40);
                assert_eq!(info.dma_mask_bits, 40);
                assert_eq!(info.memory_model, VGPU_MEM_MODEL_UNIFIED_0FB);
            }
        } else {
            // Every non-OK result MUST leave zero executable authority.
            assert_eq!(info.profile_id, VGPU_CHIP_PROFILE_NONE);
            assert_eq!(info.fw_manifest_id, 0);
        }
    }
}

#[kani::proof]
fn prove_chip_fw_paths_v1() {
    let manifest_id: u32 = kani::any();
    let mut paths = VgpuChipFwPathsV1::default();
    unsafe {
        assert_eq!(vgpu_chip_fw_paths_v1(manifest_id, ptr::null_mut()), VGPU_ERR_INVAL);
        let bad_out = 1usize as *mut VgpuChipFwPathsV1;
        assert_eq!(vgpu_chip_fw_paths_v1(manifest_id, bad_out), VGPU_ERR_INVAL);

        let rc = vgpu_chip_fw_paths_v1(manifest_id, &mut paths);
        if manifest_id == VGPU_FW_MANIFEST_GA102_570_144
            || manifest_id == VGPU_FW_MANIFEST_AD102_570_144
            || manifest_id == VGPU_FW_MANIFEST_TU102_570_144
            || manifest_id == VGPU_FW_MANIFEST_TU116_570_144
        {
            assert_eq!(rc, VGPU_OK);
            assert_eq!(paths.has_booter_load, 1);
            assert_eq!(paths.has_booter_unload, 1);
            assert_eq!(paths.gsp[63], 0);
            assert_eq!(paths.bootloader[63], 0);
            assert_eq!(paths.booter_load[63], 0);
            assert_eq!(paths.booter_unload[63], 0);
        } else if manifest_id == VGPU_FW_MANIFEST_GB202_570_144
            || manifest_id == VGPU_FW_MANIFEST_GB20B_580
        {
            assert_eq!(rc, VGPU_OK);
            assert_eq!(paths.has_booter_load, 0);
            assert_eq!(paths.has_booter_unload, 0);
            assert_eq!(paths.gsp[63], 0);
            assert_eq!(paths.bootloader[63], 0);
            assert_eq!(paths.booter_load[0], 0);
            assert_eq!(paths.booter_unload[0], 0);
        } else {
            assert_eq!(rc, VGPU_ERR_UNSUPPORTED);
            assert_eq!(paths.has_booter_load, 0);
            assert_eq!(paths.has_booter_unload, 0);
            assert_eq!(paths.gsp[0], 0);
        }
    }
}

// ---------------------------------------------------------------------------
// Issue #44: Full TCB_SYMS + FbHeap + HandleMap Kani FFI Boundary Proofs
// ---------------------------------------------------------------------------

#[kani::proof]
fn prove_tcb_release_chan_fence_bar1_complete() {
    // 1. Release FSM storage size, numeric state codes, and same-owner restart boundary.
    assert_eq!(vgpu_release_storage_size(), size_of::<VgpuReleaseFsm>());
    unsafe {
        assert_eq!(vgpu_release_state(ptr::null()), 8); // fail-closed Quarantined
        assert_eq!(vgpu_release_can_restart_same_owner(ptr::null()), 0);
        let mut rel_storage = MaybeUninit::<VgpuReleaseFsm>::uninit();
        let rp = rel_storage.as_mut_ptr();
        assert_eq!(vgpu_release_init(rp, 1, 1, 2 * WIN_2M, 4 * WIN_2M), VGPU_OK);
        assert_eq!(vgpu_release_state(rp), 0);
        assert_eq!(vgpu_release_can_restart_same_owner(rp), 0);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CLOSE_ADMISSION, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CONFIRM_PREEMPT, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_MARK_LEAVES_CLEARED, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CONFIRM_INVALIDATE, 1), VGPU_OK);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CONFIRM_VAS_FREED, 1), VGPU_OK);
        assert_eq!(vgpu_release_can_restart_same_owner(rp), 0);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_MARK_SYS_UNPINNED, 1), VGPU_OK);
        assert_eq!(vgpu_release_state(rp), 6); // SysUnpinned
        assert_eq!(vgpu_release_can_restart_same_owner(rp), 1);
        assert_eq!(vgpu_release_step(rp, VGPU_REL_OP_CONFIRM_SCRUB, 1), VGPU_OK);
        assert_eq!(vgpu_release_state(rp), 7); // Scrubbed
        assert_eq!(vgpu_release_can_restart_same_owner(rp), 0);
    }

    // 2. Channel deactivate & terminal quarantine.
    let mut cst = VgpuChanSubmitState {
        lifecycle: VGPU_CHAN_LC_INACTIVE,
        reserved: 0,
        incarnation: 0,
        mirror_epoch: 0,
        last_committed_seq: 0,
    };
    unsafe {
        assert_eq!(vgpu_chan_submit_deactivate(ptr::null_mut()), VGPU_ERR_INVAL);
        assert_eq!(vgpu_chan_submit_quarantine(ptr::null_mut()), VGPU_ERR_INVAL);
        assert_eq!(vgpu_chan_submit_begin_prepare(&mut cst, 1), VGPU_OK);
        assert_eq!(vgpu_chan_submit_publish_active(&mut cst, 1, 1, 1), VGPU_OK);
        assert_eq!(cst.lifecycle, VGPU_CHAN_LC_ACTIVE);
        assert_eq!(vgpu_chan_submit_deactivate(&mut cst), VGPU_OK);
        assert_eq!(cst.lifecycle, VGPU_CHAN_LC_INACTIVE);
        assert_eq!(vgpu_chan_submit_quarantine(&mut cst), VGPU_OK);
        assert_eq!(cst.lifecycle, VGPU_CHAN_LC_QUARANTINED);
        // Deactivate and begin_prepare cannot escape quarantine.
        assert_eq!(vgpu_chan_submit_deactivate(&mut cst), VGPU_OK);
        assert_eq!(cst.lifecycle, VGPU_CHAN_LC_QUARANTINED);
        assert_eq!(vgpu_chan_submit_begin_prepare(&mut cst, 2), VGPU_ERR_INVAL);
    }

    // 3. FenceQueue storage/capacity/retire/reset/has_pending/has_free_slot/take_overflow.
    assert_eq!(vgpu_fence_queue_storage_size(), size_of::<VgpuFenceQueue>());
    assert_eq!(vgpu_fence_queue_capacity(), 16);
    unsafe {
        // Null fails closed: pending=1, free_slot=0, overflow=1.
        assert_eq!(vgpu_fence_queue_has_pending(ptr::null()), 1);
        assert_eq!(vgpu_fence_queue_has_free_slot(ptr::null()), 0);
        assert_eq!(vgpu_fence_queue_take_overflow(ptr::null_mut(), 1), 1);
        assert_eq!(vgpu_fence_queue_retire(ptr::null_mut(), 0), VGPU_ERR_INVAL);
        assert_eq!(vgpu_fence_queue_reset(ptr::null_mut()), VGPU_ERR_INVAL);

        let mut fq_storage = MaybeUninit::<VgpuFenceQueue>::uninit();
        let qp = fq_storage.as_mut_ptr();
        assert_eq!(vgpu_fence_queue_init(qp), VGPU_OK);
        assert_eq!(vgpu_fence_queue_has_pending(qp), 0);
        assert_eq!(vgpu_fence_queue_has_free_slot(qp), 1);
        assert_eq!(vgpu_fence_queue_take_overflow(qp, 0), 0);

        let f = VgpuPendingFenceC {
            active: 1,
            chan_idx: 0,
            chan_incarnation: 1,
            uaddr: 0x1000,
            userd_is_sys: 1,
            gp_entries: 64,
            put_target: 4,
            sem_valid: 0,
            sem_pa: 0,
            sem_is_sys: 0,
            sem_val: 0,
            dirty_full: 0,
            dirty_cnt: 0,
            dirty_pages: [0; 8],
            age: 0,
            reserved: 0,
        };
        let mut slot = 99u32;
        assert_eq!(vgpu_fence_queue_push(qp, &f, &mut slot), VGPU_OK);
        assert_eq!(slot, 0);
        assert_eq!(vgpu_fence_queue_has_pending(qp), 1);
        assert_eq!(vgpu_fence_queue_retire(qp, 16), VGPU_ERR_INVAL); // OOB slot
        assert_eq!(vgpu_fence_queue_retire(qp, slot), VGPU_OK);
        assert_eq!(vgpu_fence_queue_has_pending(qp), 0);
        assert_eq!(vgpu_fence_queue_push(qp, &f, &mut slot), VGPU_OK);
        assert_eq!(vgpu_fence_queue_reset(qp), VGPU_OK);
        assert_eq!(vgpu_fence_queue_has_pending(qp), 0);
    }

    // 4. BAR1 sync mark_dirty & mark_revoked (clean vs failed flush quarantine).
    let mut b1 = VgpuBar1SyncState {
        dirty_gen: 0,
        synced_gen: 0,
        synced: 0,
        quarantined: 0,
    };
    unsafe {
        assert_eq!(vgpu_bar1_sync_mark_dirty(ptr::null_mut()), VGPU_ERR_INVAL);
        assert_eq!(vgpu_bar1_sync_mark_revoked(ptr::null_mut(), 1), VGPU_ERR_INVAL);
        assert_eq!(vgpu_bar1_sync_init(&mut b1), VGPU_OK);
        let mut g = 0u64;
        assert_eq!(vgpu_bar1_sync_begin(&b1, &mut g), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_finish(&mut b1, g, 1, 1, 1), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_needs(&b1), 0);
        assert_eq!(vgpu_bar1_sync_mark_dirty(&mut b1), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_needs(&b1), 1);
        assert_eq!(vgpu_bar1_sync_begin(&b1, &mut g), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_finish(&mut b1, g, 1, 1, 1), VGPU_OK);
        assert_eq!(vgpu_bar1_sync_mark_revoked(&mut b1, 1), VGPU_OK);
        assert_eq!(b1.synced, 0);
        assert_eq!(b1.quarantined, 0);
        assert_eq!(vgpu_bar1_sync_mark_revoked(&mut b1, 0), VGPU_ERR_QUARANTINE);
        assert_eq!(b1.quarantined, 1);
        assert_eq!(vgpu_bar1_sync_needs(&b1), 0);
    }
}

#[kani::proof]
fn prove_rpc_profile_helpers_and_work_token() {
    let flags: u32 = kani::any();
    let host_tok: u32 = kani::any();
    let gtok = vgpu_rpc_guest_work_token_v1(flags, host_tok);
    // Work token is deterministic and preserves low 16 bits of host token when flags==0 or matches spec.
    assert_eq!(gtok, vgpu_core::rpc_med::compute_guest_work_token(flags, host_tok));

    let pid: u32 = kani::any();
    let hcls: u32 = kani::any();
    let tracked = vgpu_profile_is_tracked_alloc_v1(pid, hcls);
    let kind = vgpu_profile_alloc_kind_v1(pid, hcls);
    assert!(tracked <= 1);
    assert!(kind <= 6);
    // Unknown profile MUST fail closed on both exports.
    if pid == VGPU_CHIP_PROFILE_NONE || pid > 5 {
        assert_eq!(tracked, 0);
        assert_eq!(kind, 0);
    }
    // Tracked alloc iff kind is Root(5) or Channel(6).
    assert_eq!(tracked == 1, kind == 5 || kind == 6);
}

struct KaniRpcMock {
    reply_cnt: u32,
    last_rpc_res: u32,
    host_raw_cnt: u32,
}

unsafe extern "C" fn kani_rpc_post_reply(
    ctx: *mut c_void,
    _fn_num: u32,
    rpc_res: u32,
    _rpc_seq: u32,
    _payload: *const u8,
    _len: usize,
) {
    let m = unsafe { &mut *ctx.cast::<KaniRpcMock>() };
    m.reply_cnt = m.reply_cnt.wrapping_add(1);
    m.last_rpc_res = rpc_res;
}

unsafe extern "C" fn kani_rpc_host_raw(
    ctx: *mut c_void,
    _fn_num: u32,
    _tx: *const u8,
    _tx_len: usize,
    _rsp: *mut u8,
    _rsp_cap: usize,
    _out_res: *mut u32,
    _out_len: *mut usize,
) -> i32 {
    let m = unsafe { &mut *ctx.cast::<KaniRpcMock>() };
    m.host_raw_cnt = m.host_raw_cnt.wrapping_add(1);
    -1
}

unsafe extern "C" fn kani_rpc_static_snap(
    _ctx: *mut c_void,
    _rsp: *mut u8,
    _rsp_cap: usize,
    _out_len: *mut usize,
) -> i32 {
    -1
}

unsafe extern "C" fn kani_rpc_remap(_ctx: *mut c_void, h: u32) -> u32 {
    h
}
unsafe extern "C" fn kani_rpc_is_internal(_ctx: *mut c_void, _h: u32) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_pin_gpa(_ctx: *mut c_void, _gpa: u64, _out: *mut u64) -> i32 {
    -1
}
unsafe extern "C" fn kani_rpc_pin_contig(
    _ctx: *mut c_void,
    _gpa: u64,
    _sz: u64,
    _out: *mut u64,
) -> i32 {
    -1
}
unsafe extern "C" fn kani_rpc_snap_insts(_ctx: *mut c_void, _out: *mut u64, _cap: u32) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_update_bar(_ctx: *mut c_void, _t: u32, _e: u64, _s: u64) {}
unsafe extern "C" fn kani_rpc_simple_bool(_ctx: *mut c_void) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_simple_void(_ctx: *mut c_void) {}
unsafe extern "C" fn kani_rpc_alloc_root_commit(
    _ctx: *mut c_void,
    _g: u32,
    _h: u32,
    _c: u32,
) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_alloc_chan_commit(_ctx: *mut c_void, _i: *const VgpuChanAllocCommitC) {
}
unsafe extern "C" fn kani_rpc_quad(_ctx: *mut c_void, _a: u32, _b: u32, _c: u32, _d: u32) {}
unsafe extern "C" fn kani_rpc_eng_pre(
    _ctx: *mut c_void,
    _a: u32,
    _b: u32,
    _c: u32,
    _d: u32,
) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_sgl_acq(_ctx: *mut c_void, _cmd: u32) -> u32 {
    2
}
unsafe extern "C" fn kani_rpc_sgl_fin(_ctx: *mut c_void, _cmd: u32, _ok: u32, _st: u32) {}
unsafe extern "C" fn kani_rpc_vas_copy(
    _ctx: *mut c_void,
    _va: u64,
    _lvls: *mut VgpuVasReserveLevelC,
    _cnt: u32,
) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_golden_try(
    _ctx: *mut c_void,
    _ho: u32,
    _e: *const VgpuPromoteEntryMetaC,
    _cnt: u32,
) -> u32 {
    2
}
unsafe extern "C" fn kani_rpc_golden_rec(
    _ctx: *mut c_void,
    _bid: u16,
    _is_sys: u32,
    _gpa: u64,
    _hdma: u64,
    _sz: u64,
    _out_pa: *mut u64,
) -> i32 {
    -1
}
unsafe extern "C" fn kani_rpc_golden_abort(_ctx: *mut c_void, _fv: u32) {}
unsafe extern "C" fn kani_rpc_sync_vas(_ctx: *mut c_void, _dirty: u32) {}
unsafe extern "C" fn kani_rpc_bind_tok(
    _ctx: *mut c_void,
    _hc: u32,
    _ho: u32,
    _ht: u32,
    _out_gt: *mut u32,
) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_pair_bool(_ctx: *mut c_void, _a: u32, _b: u32) -> u32 {
    0
}
unsafe extern "C" fn kani_rpc_pair_void(_ctx: *mut c_void, _a: u32, _b: u32) {}
unsafe extern "C" fn kani_rpc_set_pd_prep(
    _ctx: *mut c_void,
    _hc: u32,
    _hvas: u32,
    _gpa: u64,
    _sys: u32,
    _out_slot: *mut i32,
    _out_dma: *mut u64,
) -> i32 {
    -1
}
unsafe extern "C" fn kani_rpc_set_pd_commit(
    _ctx: *mut c_void,
    _slot: i32,
    _hc: u32,
    _hd: u32,
    _hvas: u32,
    _gpa: u64,
    _sys: u32,
    _dma: u64,
) {
}

#[kani::proof]
fn prove_mdev_handle_rpc_v2_abi_and_fail_closed() {
    let mut mock = KaniRpcMock {
        reply_cnt: 0,
        last_rpc_res: 0,
        host_raw_cnt: 0,
    };
    let mut ops = VgpuRpcMedOpsC {
        ctx: (&raw mut mock).cast::<c_void>(),
        post_reply: Some(kani_rpc_post_reply),
        host_raw_rpc: Some(kani_rpc_host_raw),
        copy_static_info_snapshot: Some(kani_rpc_static_snap),
        remap_handle_in: Some(kani_rpc_remap),
        is_internal_handle: Some(kani_rpc_is_internal),
        pin_gpa: Some(kani_rpc_pin_gpa),
        pin_contig_or_dma: Some(kani_rpc_pin_contig),
        snapshot_insts: Some(kani_rpc_snap_insts),
        on_update_bar_pde: Some(kani_rpc_update_bar),
        on_unload_guest: Some(kani_rpc_simple_bool),
        alloc_root_has_slot: Some(kani_rpc_simple_bool),
        alloc_root_commit: Some(kani_rpc_alloc_root_commit),
        alloc_chan_has_slot: Some(kani_rpc_simple_bool),
        alloc_chan_commit: Some(kani_rpc_alloc_chan_commit),
        alloc_tsg_commit: Some(kani_rpc_quad),
        alloc_engine_pre: Some(kani_rpc_eng_pre),
        alloc_engine_post: Some(kani_rpc_quad),
        ctrl_singleton_acquire: Some(kani_rpc_sgl_acq),
        ctrl_singleton_finish: Some(kani_rpc_sgl_fin),
        ctrl_vas_copy_reserved_pdes: Some(kani_rpc_vas_copy),
        ctrl_golden_promote_try: Some(kani_rpc_golden_try),
        ctrl_golden_promote_record: Some(kani_rpc_golden_rec),
        ctrl_golden_promote_abort: Some(kani_rpc_golden_abort),
        ctrl_sync_vas: Some(kani_rpc_sync_vas),
        ctrl_query_unbound_tokens: Some(kani_rpc_simple_void),
        ctrl_bind_work_token: Some(kani_rpc_bind_tok),
        free_check_emul_golden: Some(kani_rpc_pair_bool),
        free_commit: Some(kani_rpc_quad),
        set_pd_prepare_and_mirror: Some(kani_rpc_set_pd_prep),
        set_pd_commit: Some(kani_rpc_set_pd_commit),
        unset_pd_commit: Some(kani_rpc_pair_void),
        alloc_chan_prep_shadow: None,
        alloc_chan_abort_shadow: None,
        is_shadowed_chan: None,
        lookup_tsg_eng_type: None,
        alloc_tsg_has_slot: None,
        alloc_host_inst: None,
    };
    let mut cfg = VgpuRpcVmCfgC {
        vm_id: 1,
        handle_prefix: 0xc1a1_0000,
        slice_base: 4 * WIN_2M,
        slice_size: 8 * WIN_2M,
        guest_bar1_bytes: 256 << 20,
        rusd_dma: 0,
        has_rusd: 0,
        profile_id: VGPU_CHIP_PROFILE_GA102_RTX3090,
    };
    let mut insts = [0u64; 256];
    let req = [0u8; 32];
    let mut tx = [0u8; 64];
    let mut rsp = [0u8; 64];

    unsafe {
        // Wrong inst_cap, null pointers, missing callback, unknown profile all fail closed.
        assert_eq!(
            vgpu_mdev_handle_rpc_v2(
                &cfg, &ops, None, insts.as_mut_ptr(), 128, 999, 1,
                req.as_ptr(), req.len(), tx.as_mut_ptr(), tx.len(), rsp.as_mut_ptr(), rsp.len()
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_mdev_handle_rpc_v2(
                ptr::null(), &ops, None, insts.as_mut_ptr(), 256, 999, 1,
                req.as_ptr(), req.len(), tx.as_mut_ptr(), tx.len(), rsp.as_mut_ptr(), rsp.len()
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_mdev_handle_rpc_v2(
                &cfg, &ops, None, insts.as_mut_ptr(), 256, 999, 1,
                ptr::null(), 4, tx.as_mut_ptr(), tx.len(), rsp.as_mut_ptr(), rsp.len()
            ),
            VGPU_ERR_INVAL
        );
        ops.post_reply = None;
        assert_eq!(
            vgpu_mdev_handle_rpc_v2(
                &cfg, &ops, None, insts.as_mut_ptr(), 256, 999, 1,
                req.as_ptr(), req.len(), tx.as_mut_ptr(), tx.len(), rsp.as_mut_ptr(), rsp.len()
            ),
            VGPU_ERR_INVAL
        );
        ops.post_reply = Some(kani_rpc_post_reply);

        cfg.profile_id = VGPU_CHIP_PROFILE_NONE;
        assert_eq!(
            vgpu_mdev_handle_rpc_v2(
                &cfg, &ops, None, insts.as_mut_ptr(), 256, 999, 1,
                req.as_ptr(), req.len(), tx.as_mut_ptr(), tx.len(), rsp.as_mut_ptr(), rsp.len()
            ),
            VGPU_ERR_DENIED
        );
        assert_eq!(mock.host_raw_cnt, 0);

        // Denied/unknown RPC function on valid profile returns error reply without hitting host GSP.
        cfg.profile_id = VGPU_CHIP_PROFILE_GA102_RTX3090;
        assert_eq!(
            vgpu_mdev_handle_rpc_v2(
                &cfg, &ops, None, insts.as_mut_ptr(), 256, 999, 7,
                req.as_ptr(), req.len(), tx.as_mut_ptr(), tx.len(), rsp.as_mut_ptr(), rsp.len()
            ),
            VGPU_OK
        );
        assert_eq!(mock.host_raw_cnt, 0);
        assert_eq!(mock.reply_cnt, 1);
        assert_ne!(mock.last_rpc_res, 0);
    }
}

unsafe extern "C" fn kani_ce_pin_gpa(_ctx: *mut c_void, _gpa: u64, _out: *mut u64) -> i32 {
    -1
}
unsafe extern "C" fn kani_ce_wait_acq(_ctx: *mut c_void, _sva: u64, _want: u32) -> u32 {
    0
}
unsafe extern "C" fn kani_ce_walk_va(
    _ctx: *mut c_void,
    _va: u64,
    _out_pa: *mut u64,
    _out_sys: *mut u32,
) -> i32 {
    -2
}
unsafe extern "C" fn kani_ce_test_bloom(_ctx: *mut c_void, _gpa: u64) -> u32 {
    0
}
unsafe extern "C" fn kani_ce_vram_zero(_ctx: *mut c_void, _hpa: u64, _len: usize) -> u32 {
    0
}
unsafe extern "C" fn kani_ce_stage_sys(_ctx: *mut c_void, _src: u64, _hpa: u64, _len: usize) -> u32 {
    0
}
unsafe extern "C" fn kani_ce_stage_va(_ctx: *mut c_void, _va: u64, _hpa: u64, _len: usize) -> u32 {
    0
}
unsafe extern "C" fn kani_ce_stage_fill(
    _ctx: *mut c_void,
    _kind: u8,
    _ca: u32,
    _cb: u32,
    _hpa: u64,
    _len: usize,
) -> u32 {
    0
}

#[kani::proof]
fn prove_ce_batch_profile_and_carry_skip() {
    let mut storage = [0u64; 1024];
    assert!(vgpu_ce_batch_size_v1() <= storage.len() * 8);
    let mut regs = unsafe { MaybeUninit::<VgpuCeChanRegsC>::zeroed().assume_init() };
    let carry: u32 = kani::any();
    let dw_req: u32 = kani::any();
    regs.carry_non_ce_skip = carry;

    let st_ptr = storage.as_mut_ptr().cast::<c_void>();
    unsafe {
        assert_eq!(
            vgpu_ce_batch_set_profile_v1(ptr::null_mut(), VGPU_CHIP_PROFILE_GA102_RTX3090),
            VGPU_ERR_INVAL
        );
        assert_eq!(vgpu_ce_batch_carry_skip_v1(ptr::null()), 0);
        assert_eq!(vgpu_ce_batch_try_skip_dw_v1(ptr::null_mut(), 4), 0);

        assert_eq!(
            vgpu_ce_batch_init_v1(st_ptr, &regs, 1, 0, 2 * WIN_2M, 4 * WIN_2M, ptr::null(), 0),
            VGPU_OK
        );
        // Unknown profile denied; valid profile accepted.
        let pid: u32 = kani::any();
        let prc = vgpu_ce_batch_set_profile_v1(st_ptr, pid);
        if (1..=5).contains(&pid) {
            assert_eq!(prc, VGPU_OK);
        } else {
            assert_eq!(prc, VGPU_ERR_DENIED);
        }

        // carry_skip / try_skip_dw exact arithmetic.
        assert_eq!(vgpu_ce_batch_carry_skip_v1(st_ptr), carry);
        let skipped = vgpu_ce_batch_try_skip_dw_v1(st_ptr, dw_req);
        if carry >= dw_req {
            assert_eq!(skipped, 1);
            assert_eq!(vgpu_ce_batch_carry_skip_v1(st_ptr), carry - dw_req);
        } else {
            assert_eq!(skipped, 0);
            assert_eq!(vgpu_ce_batch_carry_skip_v1(st_ptr), carry);
        }
    }
}

#[kani::proof]
fn prove_ce_scan_pb_v1_abi_and_skip() {
    let mut storage = [0u64; 1024];
    let mut regs = unsafe { MaybeUninit::<VgpuCeChanRegsC>::zeroed().assume_init() };
    regs.carry_non_ce_skip = 1;
    let st_ptr = storage.as_mut_ptr().cast::<c_void>();
    let mut ops = VgpuCeScanOpsC {
        ctx: ptr::null_mut(),
        pin_gpa: Some(kani_ce_pin_gpa),
        wait_acquire_sem: Some(kani_ce_wait_acq),
        walk_chan_va: Some(kani_ce_walk_va),
        test_bloom: Some(kani_ce_test_bloom),
        is_host_vram_zero: Some(kani_ce_vram_zero),
        stage_precopy_sys: Some(kani_ce_stage_sys),
        stage_precopy_va: Some(kani_ce_stage_va),
        stage_precopy_fill: Some(kani_ce_stage_fill),
    };
    let mut dirty: u32 = 99;

    unsafe {
        assert_eq!(
            vgpu_ce_batch_init_v1(st_ptr, &regs, 1, 0, 2 * WIN_2M, 4 * WIN_2M, ptr::null(), 0),
            VGPU_OK
        );
        // Null storage / null pb with dw > 0 / missing callback / null out_dirty all fail closed.
        assert_eq!(
            vgpu_ce_scan_pb_v1(ptr::null_mut(), &ops, ptr::null_mut(), 0, &mut dirty),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_ce_scan_pb_v1(st_ptr, &ops, ptr::null_mut(), 1, &mut dirty),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_ce_scan_pb_v1(st_ptr, &ops, ptr::null_mut(), 0, ptr::null_mut()),
            VGPU_ERR_INVAL
        );
        ops.pin_gpa = None;
        assert_eq!(
            vgpu_ce_scan_pb_v1(st_ptr, &ops, ptr::null_mut(), 0, &mut dirty),
            VGPU_ERR_INVAL
        );
        ops.pin_gpa = Some(kani_ce_pin_gpa);

        // Zero-length PB succeeds cleanly without marking dirty.
        assert_eq!(
            vgpu_ce_scan_pb_v1(st_ptr, &ops, ptr::null_mut(), 0, &mut dirty),
            VGPU_OK
        );
        assert_eq!(dirty, 0);
    }
}

#[kani::proof]
fn prove_gmmu_v3_pde_encode_decode_and_node_levels() {
    assert_eq!(vgpu_bar1_scratch_size(), size_of::<VgpuBar1Scratch>());
    assert_eq!(vgpu_vas_scratch_size(), size_of::<VgpuVasScratch>());

    // Decode V3 PDE null & alignment guarantees.
    let entry: u64 = kani::any();
    unsafe {
        assert_eq!(vgpu_gmmu_decode_pde_v3(entry, 0, ptr::null_mut()), 0);
        let mut pa = 0u64;
        let tag = vgpu_gmmu_decode_pde_v3(entry, 0, &mut pa);
        if tag == 2 || tag == 3 {
            assert_eq!(pa & 0xfff, 0);
        }
        let btag = vgpu_gmmu_decode_pde_v3(entry, 1, &mut pa);
        if btag == 2 || btag == 3 {
            assert_eq!(pa & 0xff, 0);
        }
    }

    // Encode V3 VRAM PDE 4K & BIG roundtrip and fail-closed on misaligned/OOB PA.
    let vpa: u64 = kani::any();
    let e4 = vgpu_gmmu_encode_vram_pde4k_v3(vpa);
    if e4 != 0 {
        let mut dec_pa = 0u64;
        let tag = unsafe { vgpu_gmmu_decode_pde_v3(e4, 0, &mut dec_pa) };
        assert_eq!(tag, 2);
        assert_eq!(dec_pa, vpa);
        assert_eq!(vpa & 0xfff, 0);
    }
    let eb = vgpu_gmmu_encode_vram_pde_big_v3(vpa);
    if eb != 0 {
        let mut dec_pa = 0u64;
        let tag = unsafe { vgpu_gmmu_decode_pde_v3(eb, 1, &mut dec_pa) };
        assert_eq!(tag, 2);
        assert_eq!(dec_pa, vpa);
        assert_eq!(vpa & 0xff, 0);
    }

    // Node level canonicalizer tags stay bounded for both V1 and V3.
    let va: u64 = kani::any();
    let lvl: u8 = kani::any();
    let l1 = vgpu_vas_mirror_node_level_v1(va, lvl);
    let l3 = vgpu_vas_mirror_node_level_v3(va, lvl);
    assert!(l1 == lvl || l1 == (lvl | 0x80));
    assert!(l3 == lvl || l3 == (lvl | 0x80));
}

unsafe extern "C" fn kani_read_guest_fail(
    _ctx: *mut c_void,
    _pa: u64,
    _is_sys: u32,
    _dst: *mut u8,
    _len: usize,
) -> i32 {
    -1
}

#[kani::proof]
fn prove_gmmu_walk_v1_and_v3_abi() {
    let mut res = VgpuWalkResultC {
        found: 9,
        is_sys: 9,
        all_pt_vid: 9,
        vid_pt_cnt: 9,
        is_msg_kind: 9,
        pad_msg: 0,
        pa_pg: 9,
        vid_pt_pages: [0; 8],
    };
    let va: u64 = kani::any();
    unsafe {
        // Null out_res, missing callback, invalid root_kind refused cleanly.
        assert_eq!(
            vgpu_gmmu_walk_v1(
                VGPU_WALK_ROOT_SINGLE_PD3E, 0, 0, va, 0, ptr::null_mut(),
                Some(kani_read_guest_fail), ptr::null_mut()
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_gmmu_walk_v1(
                VGPU_WALK_ROOT_SINGLE_PD3E, 0, 0, va, 0, ptr::null_mut(), None, &mut res
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_gmmu_walk_v1(
                VGPU_WALK_ROOT_SINGLE_PD4E, 0, 0, va, 0, ptr::null_mut(),
                Some(kani_read_guest_fail), &mut res
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_gmmu_walk_v1(
                VGPU_WALK_ROOT_SINGLE_PD3E, 0, 0, va, 0, ptr::null_mut(),
                Some(kani_read_guest_fail), &mut res
            ),
            VGPU_OK
        );
        assert_eq!(res.found, 0);

        assert_eq!(
            vgpu_gmmu_walk_v3(
                VGPU_WALK_ROOT_SINGLE_PD4E, 0, 0, va, 0, ptr::null_mut(),
                Some(kani_read_guest_fail), ptr::null_mut()
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_gmmu_walk_v3(
                VGPU_WALK_ROOT_SINGLE_PD3E, 0, 0, va, 0, ptr::null_mut(),
                Some(kani_read_guest_fail), &mut res
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_gmmu_walk_v3(
                VGPU_WALK_ROOT_CHAN_PDB, 0x1000, 0, va, 0, ptr::null_mut(),
                Some(kani_read_guest_fail), &mut res
            ),
            VGPU_OK
        );
        assert_eq!(res.found, 0);
    }
}

unsafe extern "C" fn kani_bar1_write_vram(
    _ctx: *mut c_void,
    _vram_pa: u64,
    _src: *const u8,
    _len: usize,
) -> i32 {
    0
}
unsafe extern "C" fn kani_bar1_note(_ctx: *mut c_void, _addr: u64) {}

unsafe extern "C" fn kani_vas_acquire(
    _ctx: *mut c_void,
    _guest_pa: u64,
    _is_sys: u32,
    _level: u8,
    _parent_hdl: u64,
    out_info: *mut VgpuVasPtInfoC,
) -> i32 {
    unsafe {
        ptr::write(
            out_info,
            VgpuVasPtInfoC {
                hdl: 1,
                host_dma: 0x2000_0000,
                dirty: 1,
                child_dirty: 0,
                has_sys_desc: 0,
                gcopy_valid: 0,
                hash_valid: 0,
                reserved_slot: -1,
                last_hash: 0,
            },
        );
    }
    0
}
unsafe extern "C" fn kani_vas_read_guest(
    _ctx: *mut c_void,
    _hdl: u64,
    _dst: *mut u64,
    _cnt: usize,
) -> i32 {
    -1
}
unsafe extern "C" fn kani_vas_read_host(_ctx: *mut c_void, _hdl: u64, _idx: usize) -> u64 {
    0
}
unsafe extern "C" fn kani_vas_write_host(_ctx: *mut c_void, _hdl: u64, _idx: usize, _val: u64) {}
unsafe extern "C" fn kani_vas_finish(
    _ctx: *mut c_void,
    _hdl: u64,
    _parent: u64,
    _is_sys: u32,
    _has_sys: u32,
    _set_h: u32,
    _new_h: u64,
    _h_valid: u32,
    _clr_cd: u32,
    _bar: u32,
) {
}
unsafe extern "C" fn kani_vas_pin_gpa(
    _ctx: *mut c_void,
    _gpa: u64,
    _out_dma: *mut u64,
    _out_2m: *mut u32,
) -> i32 {
    -1
}
unsafe extern "C" fn kani_vas_resched(_ctx: *mut c_void) {}

#[kani::proof]
fn prove_bar1_and_vas_mirror_v1_v3_abi() {
    let mut b_ops = VgpuBar1MirrorOpsC {
        ctx: ptr::null_mut(),
        read_guest: Some(kani_read_guest_fail),
        write_vram: Some(kani_bar1_write_vram),
        note_pt_bloom: Some(kani_bar1_note),
        note_mapped_4k: Some(kani_bar1_note),
        note_mapped_2m: Some(kani_bar1_note),
    };
    let g_pd0 = [0u64; 2];
    let mut pd0_cache = [0u64; 2];
    let mut pt_hash = [0u64; 2];
    let mut b_stats = VgpuBar1MirrorStatsC {
        changed: 9,
        has_mapped_vram: 9,
        vid_cnt: 9,
        sys_cnt: 9,
    };
    let mut b_scr = unsafe { MaybeUninit::<VgpuBar1Scratch>::zeroed().assume_init() };

    unsafe {
        // Null / OOB pd0_slots / OOB inst_cnt / invalid ept range / missing callback rejected.
        assert_eq!(
            vgpu_bar1_mirror_pd0_v1(
                ptr::null(), 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_bar1_mirror_pd0_v1(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 257, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_bar1_mirror_pd0_v1(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 1, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_ERR_INVAL
        );
        // Empty 1-slot BAR1 PD0 mirror succeeds cleanly with zero mappings.
        assert_eq!(
            vgpu_bar1_mirror_pd0_v1(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_OK
        );
        assert_eq!(b_stats.vid_cnt, 0);
        assert_eq!(b_stats.sys_cnt, 0);

        // V3 EPT: ept_slot_lo > ept_slot_hi and pd0_slots > 128 rejected.
        assert_eq!(
            vgpu_bar1_mirror_pd0_v3_ept(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 1, 2, 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_bar1_mirror_pd0_v3_ept(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 129, 0, 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_ERR_INVAL
        );
        b_ops.write_vram = None;
        assert_eq!(
            vgpu_bar1_mirror_pd0_v3_ept(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 1, 0, 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_ERR_INVAL
        );
        b_ops.write_vram = Some(kani_bar1_write_vram);
        assert_eq!(
            vgpu_bar1_mirror_pd0_v3_ept(
                &b_ops, 4 * WIN_2M, 8 * WIN_2M, g_pd0.as_ptr(), 1, 0, 1, 0x10000, 0x20000, 0x100,
                ptr::null(), 0, pd0_cache.as_mut_ptr(), pt_hash.as_mut_ptr(), &mut b_scr, &mut b_stats
            ),
            VGPU_OK
        );
        assert_eq!(b_stats.vid_cnt, 0);
        assert_eq!(b_stats.sys_cnt, 0);
    }

    // VAS V1 PD3 and V3 PD4 mirror ABI & empty-root behavior.
    let v_ops = VgpuVasMirrorOpsC {
        ctx: ptr::null_mut(),
        pt_acquire: Some(kani_vas_acquire),
        pt_read_guest: Some(kani_vas_read_guest),
        pt_read_host: Some(kani_vas_read_host),
        pt_write_host: Some(kani_vas_write_host),
        pt_finish: Some(kani_vas_finish),
        pin_gpa: Some(kani_vas_pin_gpa),
        cond_resched: Some(kani_vas_resched),
    };
    let g_pd3 = [0u64; 4];
    let g_pd4 = [0u64; 2];
    let mut v_scr = unsafe { MaybeUninit::<VgpuVasScratch>::zeroed().assume_init() };
    let mut v_res = VgpuVasMirrorResultC {
        ok: 9,
        vid_cnt: 9,
        sys_cnt: 9,
        reserved: 0,
        pd3_dma: 0,
    };

    unsafe {
        assert_eq!(
            vgpu_vas_mirror_pd3_v1(
                ptr::null(), 4 * WIN_2M, 8 * WIN_2M, 0x1000, 0, g_pd3.as_ptr(),
                ptr::null(), 0, &mut v_scr, &mut v_res
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_vas_mirror_pd3_v1(
                &v_ops, 4 * WIN_2M, 8 * WIN_2M, 0x1000, 0, g_pd3.as_ptr(),
                ptr::null(), 257, &mut v_scr, &mut v_res
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_vas_mirror_pd3_v1(
                &v_ops, 4 * WIN_2M, 8 * WIN_2M, 0x1000, 0, g_pd3.as_ptr(),
                ptr::null(), 0, &mut v_scr, &mut v_res
            ),
            VGPU_OK
        );
        assert_eq!(v_res.ok, 1);
        assert_eq!(v_res.vid_cnt, 0);
        assert_eq!(v_res.sys_cnt, 0);

        assert_eq!(
            vgpu_vas_mirror_pd4_v3(
                ptr::null(), 4 * WIN_2M, 8 * WIN_2M, 0x1000, 0, g_pd4.as_ptr(),
                ptr::null(), 0, &mut v_scr, &mut v_res
            ),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_vas_mirror_pd4_v3(
                &v_ops, 4 * WIN_2M, 8 * WIN_2M, 0x1000, 0, g_pd4.as_ptr(),
                ptr::null(), 0, &mut v_scr, &mut v_res
            ),
            VGPU_OK
        );
        assert_eq!(v_res.ok, 1);
        assert_eq!(v_res.vid_cnt, 0);
        assert_eq!(v_res.sys_cnt, 0);
    }
}

#[kani::proof]
fn prove_handlemap_abi_and_purge_isolation() {
    assert_eq!(vgpu_handlemap_storage_size(), size_of::<VgpuHandleMap>());

    let mut hm = VgpuHandleMap::uninit_for_kani();
    let gh: u32 = kani::any();
    let hh1: u32 = kani::any();
    let hh2: u32 = kani::any();
    let cls: u32 = kani::any();
    let mut out_h = 0u32;
    let mut out_c = 0u32;

    unsafe {
        // Null and uninitialized refused cleanly.
        assert_eq!(vgpu_handlemap_init(ptr::null_mut()), VGPU_ERR_INVAL);
        assert_eq!(vgpu_handlemap_insert(&mut hm, 1, 1, gh, hh1, cls), VGPU_ERR_INVAL);
        assert_eq!(vgpu_handlemap_purge_owner(ptr::null_mut(), 1, 1), 0);

        assert_eq!(vgpu_handlemap_init(&mut hm), VGPU_OK);
        // vm_id == 0 rejected.
        assert_eq!(vgpu_handlemap_insert(&mut hm, 0, 1, gh, hh1, cls), VGPU_ERR_INVAL);
        assert_eq!(vgpu_handlemap_insert(&mut hm, 1, 1, gh, hh1, cls), VGPU_OK);
        assert_eq!(vgpu_handlemap_insert(&mut hm, 2, 1, gh, hh2, cls), VGPU_OK);
        assert_eq!(vgpu_handlemap_lookup(&hm, 1, 1, gh, &mut out_h, &mut out_c), VGPU_OK);
        assert_eq!(out_h, hh1);
        assert_eq!(out_c, cls);
        // Purging owner (1,1) removes VM 1 without touching VM 2.
        assert_eq!(vgpu_handlemap_purge_owner(&mut hm, 1, 1), 1);
        assert_eq!(vgpu_handlemap_lookup(&hm, 1, 1, gh, &mut out_h, &mut out_c), VGPU_ERR_NOT_FOUND);
        assert_eq!(vgpu_handlemap_remove(&mut hm, 2, 1, gh, &mut out_h), VGPU_OK);
        assert_eq!(out_h, hh2);
    }
}

#[kani::proof]
fn prove_tokenmap_storage_and_purge_isolation() {
    assert_eq!(vgpu_tokenmap_storage_size(), size_of::<VgpuTokenMap>());

    let mut tm = VgpuTokenMap::uninit_for_kani();
    let gt: u32 = kani::any();
    let ht1: u32 = kani::any();
    let ht2: u32 = kani::any();
    let mut out_h = 0u32;

    unsafe {
        assert_eq!(vgpu_tokenmap_purge_owner(ptr::null_mut(), 1, 1), 0);
        assert_eq!(vgpu_tokenmap_init(&mut tm), VGPU_OK);
        assert_eq!(vgpu_tokenmap_insert(&mut tm, 1, 1, gt, ht1), VGPU_OK);
        assert_eq!(vgpu_tokenmap_insert(&mut tm, 2, 1, gt, ht2), VGPU_OK);
        assert_eq!(vgpu_tokenmap_purge_owner(&mut tm, 1, 1), 1);
        assert_eq!(vgpu_tokenmap_lookup(&tm, 1, 1, gt, &mut out_h), VGPU_ERR_NOT_FOUND);
        assert_eq!(vgpu_tokenmap_lookup(&tm, 2, 1, gt, &mut out_h), VGPU_OK);
        assert_eq!(out_h, ht2);
    }
}

#[kani::proof]
#[kani::unwind(17)]
fn prove_fbheap_ffi_init_build_and_avail() {
    assert_eq!(vgpu_fbheap_storage_size(), size_of::<VgpuFbHeap>());
    unsafe {
        assert_eq!(vgpu_fbheap_init(ptr::null_mut()), VGPU_ERR_INVAL);
        assert_eq!(vgpu_fbheap_avail_slices_v1(ptr::null(), 2 * BLOCK_SIZE), 0);
        let mut h = VgpuFbHeap::uninit_for_kani();
        assert_eq!(vgpu_fbheap_avail_slices_v1(&h, 2 * BLOCK_SIZE), 0);
        let hp = &raw mut h;
        assert_eq!(vgpu_fbheap_init(hp), VGPU_OK);
        assert_eq!(vgpu_fbheap_note_rm_alloc(hp, 2 * BLOCK_SIZE, BLOCK_SIZE), VGPU_OK);
        assert_eq!(vgpu_fbheap_build(hp, 8 * BLOCK_SIZE, 0, 8 * BLOCK_SIZE), VGPU_OK);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 2 * BLOCK_SIZE), 0);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 0), 0);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 4096), 0);
    }
}

#[kani::proof]
#[kani::unwind(17)]
fn prove_fbheap_ffi_scrub_and_avail() {
    unsafe {
        let mut h = VgpuFbHeap::built_for_kani();
        let hp = &raw mut h;

        // Scrub blocks [3..7) (4 blocks = 8 MiB) -> 2 x 4 MiB slices available.
        let mut ticket = VgpuScrubTicket {
            slot: 0,
            first_block: 0,
            block_count: 0,
            reserved: 0,
            ticket: 0,
            epoch: 0,
        };
        let mut fence = 0u64;
        assert_eq!(vgpu_fbheap_scrub_begin(hp, 3, 4, &mut ticket), VGPU_OK);
        assert_eq!(vgpu_fbheap_scrub_submit(hp, &ticket, &mut fence), VGPU_OK);
        assert_eq!(vgpu_fbheap_scrub_done(hp, &ticket, fence, 1, 1), VGPU_OK);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 2 * BLOCK_SIZE), 2);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 4 * BLOCK_SIZE), 1);
    }
}

#[kani::proof]
#[kani::unwind(17)]
fn prove_fbheap_ffi_alloc_and_in_slice() {
    unsafe {
        assert_eq!(vgpu_fbheap_in_slice(ptr::null(), ptr::null(), 0, 4096), 0);
        let mut h = VgpuFbHeap::clean_for_kani();
        let hp = &raw mut h;

        let mut sh = VgpuSliceHandle {
            slot: 0,
            vm_id: 0,
            generation: 0,
            epoch: 0,
            base: 0,
            size: 0,
        };
        assert_eq!(vgpu_fbheap_alloc_slice(hp, 1, 1, 2 * BLOCK_SIZE, &mut sh), VGPU_OK);
        assert_eq!(sh.base, 3 * BLOCK_SIZE);
        assert_eq!(sh.size, 2 * BLOCK_SIZE);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 2 * BLOCK_SIZE), 1);

        let addr: u64 = kani::any();
        let len: u64 = kani::any();
        let inside = vgpu_fbheap_in_slice(hp, &sh, addr, len);
        let expected = addr >= sh.base
            && (addr - sh.base) <= sh.size
            && len <= sh.size - (addr - sh.base);
        assert_eq!(inside == 1, expected);
    }
}

#[kani::proof]
#[kani::unwind(17)]
fn prove_fbheap_ffi_release_slice() {
    unsafe {
        let (mut h, sh) = VgpuFbHeap::assigned_for_kani();
        let hp = &raw mut h;
        assert_eq!(vgpu_fbheap_in_slice(hp, &sh, sh.base, sh.size), 1);
        assert_eq!(vgpu_fbheap_release_slice(hp, &sh, 1), VGPU_OK);
        assert_eq!(vgpu_fbheap_in_slice(hp, &sh, sh.base, 4096), 0);
        assert_eq!(vgpu_fbheap_avail_slices_v1(hp, 2 * BLOCK_SIZE), 1);
    }
}
