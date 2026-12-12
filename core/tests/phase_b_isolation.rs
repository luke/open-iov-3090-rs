//! Integration tests for Phase B Verus-verified isolation modules in `vgpu-core`:
//! `leaf`, `fbheap`, `mirror`, `handles`, `allowlist`, `release`, and `ce_guard`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::HashMap;
use vgpu_core::allowlist::{
    Action, PolicyMode, RPC_FN_FREE, RPC_FN_GET_GSP_STATIC_INFO, RPC_FN_GSP_RM_ALLOC,
    RPC_FN_GSP_RM_CONTROL, classify_alloc_class, classify_rm_control, classify_rpc_fn,
    decide_alloc_class, decide_rm_control, decide_rpc_fn,
};
use vgpu_core::ce_guard::{
    CeGuard, CeVerdict, LAUNCH_DST_PHYS, LAUNCH_SRC_PHYS, M_LAUNCH_DMA, M_SET_OBJECT, PhysCeOp,
    plan_phys_ce_op, plan_phys_ce_vid_copy, plan_phys_ce_vid_fill,
};
use vgpu_core::fbheap::{BLOCK_SIZE, BlockState, FbHeap, FbHeapError};
use vgpu_core::gmmu::{Ap, PTE_SPARSE, addr4k, pte_ap, pte_kind};
use vgpu_core::handles::{HandleMap, MapError, TokenMap};
use vgpu_core::kind::{KIND_GENERIC, KIND_PITCH};
use vgpu_core::leaf::{
    PTE_AP_SYS_COH, PTE_AP_VIDEO, PTE_GUEST_BITS, PTE_VALID, PTE_VOL, PinnedSysPage, VolPolicy,
    build_sys_leaf, build_vid_leaf, build_vid_leaf_64k, keep_inflight, vid_leaf_64k_in_slice,
    vid_leaf_in_slice, win_revoke,
};
use vgpu_core::mirror::{
    HostWindow4K, HostWindow64K, LEAVES_4K, LEAVES_64K, MirrorError, SysPinResolver,
    diff_window_4k, diff_window_64k, expand_huge_2m_to_64k, revoke_window_4k, revoke_window_64k,
};
use vgpu_core::release::{ReleaseError, ReleaseMachine, ReleaseState};
use vgpu_core::types::{
    Generation, HOST_VA_HOLE_END, HOST_VA_HOLE_START, OwnerKey, PAGE_4K, PAGE_64K, VmId,
    VramSlice, WIN_2M,
};

fn owner(vm: u32, generation: u64) -> OwnerKey {
    OwnerKey {
        vm: VmId(vm),
        generation: Generation(generation),
    }
}

fn mk_gpte_vid(off: u64, kind: u8, flags: u64) -> u64 {
    PTE_VALID | PTE_AP_VIDEO | ((off >> 12) << 8) | (u64::from(kind) << 56) | flags
}

fn mk_gpte_sys(gpa: u64, kind: u8, flags: u64) -> u64 {
    PTE_VALID | PTE_AP_SYS_COH | ((gpa >> 12) << 8) | (u64::from(kind) << 56) | flags
}

fn mk_gpte_peer(off: u64) -> u64 {
    // APERTURE = 1 (PEER)
    PTE_VALID | (1 << 1) | ((off >> 12) << 8)
}

fn mk_hdr(op: u32, count: u32, subch: u32, maddr: u32) -> u32 {
    ((op & 7) << 29) | ((count & 0x1fff) << 16) | ((subch & 7) << 13) | ((maddr >> 2) & 0x0fff)
}

#[derive(Default)]
struct TestPins {
    map: HashMap<(OwnerKey, u64), PinnedSysPage>,
}

impl TestPins {
    fn pin(&mut self, own: OwnerKey, gpa: u64, hpa: u64) {
        self.map
            .insert((own, gpa), PinnedSysPage { hpa, owner: own });
    }

    fn pin_wrong_owner(&mut self, query_own: OwnerKey, gpa: u64, actual_own: OwnerKey, hpa: u64) {
        self.map.insert(
            (query_own, gpa),
            PinnedSysPage {
                hpa,
                owner: actual_own,
            },
        );
    }
}

impl SysPinResolver for TestPins {
    fn resolve_pin(&self, own: OwnerKey, gpa: u64) -> Option<PinnedSysPage> {
        self.map.get(&(own, gpa)).copied()
    }
}

#[test]
fn leaf_vid_and_sys_isolation() {
    let sl = VramSlice {
        base: 4 * WIN_2M,
        size: 2 * WIN_2M,
    };

    // Valid VID 4K leaf with compressed kind 0x08 -> sanitized to 0x06, forbidden bits stripped
    let gpte = mk_gpte_vid(0x2000, 0x08, PTE_GUEST_BITS | (1u64 << 40));
    let hpte_force1 = build_vid_leaf(sl, gpte, VolPolicy::Force1).unwrap();
    assert!(vid_leaf_in_slice(sl, hpte_force1));
    assert_eq!(addr4k(hpte_force1, true), sl.base + 0x2000);
    assert_eq!(pte_kind(hpte_force1), KIND_GENERIC);
    assert_ne!(hpte_force1 & PTE_VOL, 0);
    assert_eq!(hpte_force1 & (1u64 << 40), 0);

    let hpte_force0 = build_vid_leaf(sl, gpte | PTE_VOL, VolPolicy::Force0).unwrap();
    assert_eq!(hpte_force0 & PTE_VOL, 0);

    let hpte_guest = build_vid_leaf(sl, gpte | PTE_VOL, VolPolicy::Guest).unwrap();
    assert_ne!(hpte_guest & PTE_VOL, 0);

    // Out-of-slice VID leaf refused
    assert!(build_vid_leaf(sl, mk_gpte_vid(sl.size, KIND_PITCH, 0), VolPolicy::Force1).is_none());
    // PEER leaf refused
    assert!(build_vid_leaf(sl, mk_gpte_peer(0x1000), VolPolicy::Force1).is_none());
    // Invalid slice refused
    assert!(
        build_vid_leaf(
            VramSlice {
                base: 0,
                size: WIN_2M
            },
            gpte,
            VolPolicy::Force1
        )
        .is_none()
    );

    // 64K VID leaf alignment & bounds
    let g64_ok = mk_gpte_vid(PAGE_64K, 0x0d, 0);
    let h64 = build_vid_leaf_64k(sl, g64_ok, VolPolicy::Force1).unwrap();
    assert!(vid_leaf_64k_in_slice(sl, h64));
    assert_eq!(addr4k(h64, true), sl.base + PAGE_64K);
    assert_eq!(pte_kind(h64), 0x04);
    assert!(
        build_vid_leaf_64k(sl, mk_gpte_vid(PAGE_4K, KIND_PITCH, 0), VolPolicy::Force1).is_none()
    );
    assert!(
        build_vid_leaf_64k(
            sl,
            mk_gpte_vid(sl.size - PAGE_4K, KIND_PITCH, 0),
            VolPolicy::Force1
        )
        .is_none()
    );

    // SYS leaf construction: owner match required, VOL=1 & SYS_COH forced
    let vm1 = owner(1, 1);
    let vm2 = owner(2, 1);
    let page = PinnedSysPage {
        hpa: 0x0001_2345_0000,
        owner: vm1,
    };
    let sys_gpte = mk_gpte_sys(0x8000, 0x08, 0x20);
    let hsys = build_sys_leaf(page, vm1, sys_gpte).unwrap();
    assert_eq!(pte_ap(hsys), Some(Ap::Sys));
    assert_eq!((hsys >> 1) & 3, 2);
    assert_ne!(hsys & PTE_VOL, 0);
    assert_eq!(addr4k(hsys, false), page.hpa);
    assert_eq!(pte_kind(hsys), KIND_GENERIC);

    // Owner mismatch, misaligned HPA, PEER, and VID guest PTE all refused
    assert!(build_sys_leaf(page, vm2, sys_gpte).is_none());
    assert!(
        build_sys_leaf(
            PinnedSysPage {
                hpa: 0x1001,
                owner: vm1
            },
            vm1,
            sys_gpte
        )
        .is_none()
    );
    assert!(build_sys_leaf(page, vm1, mk_gpte_peer(0x1000)).is_none());
    assert!(build_sys_leaf(page, vm1, gpte).is_none());

    // Council S4 helpers
    assert!(keep_inflight(true, true, false));
    assert!(!keep_inflight(true, true, true));
    assert!(win_revoke(true, true, 0));
    assert!(win_revoke(false, false, 1));
    assert!(!win_revoke(false, false, 0));
}

#[test]
fn fbheap_lifecycle_scrub_disjoint_and_quarantine() {
    let mut heap = FbHeap::init();
    let nblocks = 16usize;
    let mut bstate = [BlockState::Reserved; 16];
    let mut bowner = [0u8; 16];

    // Pre-record an RM allocation covering block 2 before build
    heap.note_rm_alloc(&mut bstate, &mut bowner, 2 * BLOCK_SIZE, BLOCK_SIZE)
        .unwrap();
    heap.build_from_usable_range(
        &mut bstate,
        &mut bowner,
        (nblocks as u64) * BLOCK_SIZE,
        0,
        (nblocks as u64) * BLOCK_SIZE,
    )
    .unwrap();

    // Block 0 is always Reserved; block 2 is pre-quarantined; others FreeDirty
    assert_eq!(bstate[0], BlockState::Reserved);
    assert_eq!(bstate[1], BlockState::FreeDirty);
    assert_eq!(bstate[2], BlockState::Quarantined);
    assert_eq!(bstate[3], BlockState::FreeDirty);

    // Allocation fails before scrubbing
    let vm1 = owner(1, 1);
    let vm2 = owner(2, 1);
    assert_eq!(
        heap.alloc_slice(&mut bstate, &mut bowner, vm1, 2),
        Err(FbHeapError::NoSpace)
    );

    // Scrub abort works before submit, refused after submit
    let t_abort = heap.scrub_begin(&mut bstate, &mut bowner, 3, 2).unwrap();
    assert_eq!(bstate[3], BlockState::Scrubbing);
    heap.scrub_abort(&mut bstate, &mut bowner, t_abort).unwrap();
    assert_eq!(bstate[3], BlockState::FreeDirty);

    // Scrub blocks [3..9) and complete with trusted ok -> FreeClean
    let t1 = heap.scrub_begin(&mut bstate, &mut bowner, 3, 6).unwrap();
    let fence1 = heap.scrub_submit(t1).unwrap();
    assert_eq!(
        heap.scrub_abort(&mut bstate, &mut bowner, t1),
        Err(FbHeapError::Busy)
    );
    // Wrong fence rejected
    assert_eq!(
        heap.scrub_done(&mut bstate, &mut bowner, t1, fence1 + 1, 6, true, true),
        Err(FbHeapError::Inval)
    );
    heap.scrub_done(&mut bstate, &mut bowner, t1, fence1, 6, true, true)
        .unwrap();
    for state in &bstate[3..9] {
        assert_eq!(*state, BlockState::FreeClean);
    }

    // Allocate two disjoint slices for vm1 and vm2
    let h1 = heap.alloc_slice(&mut bstate, &mut bowner, vm1, 3).unwrap();
    let h2 = heap.alloc_slice(&mut bstate, &mut bowner, vm2, 3).unwrap();
    assert_eq!(h1.slice.base, 3 * BLOCK_SIZE);
    assert_eq!(h1.slice.size, 3 * BLOCK_SIZE);
    assert_eq!(h2.slice.base, 6 * BLOCK_SIZE);
    assert_eq!(h2.slice.size, 3 * BLOCK_SIZE);
    assert!(heap.in_slice(h1, h1.slice.base, h1.slice.size));
    assert!(!heap.in_slice(h1, h2.slice.base, PAGE_4K));

    // Clean release returns blocks to FreeDirty (NOT immediately reallocatable)
    heap.begin_release(&mut bstate, &mut bowner, h1).unwrap();
    assert!(!heap.in_slice(h1, h1.slice.base, PAGE_4K));
    heap.finish_release(&mut bstate, &mut bowner, h1, true)
        .unwrap();
    for state in &bstate[3..6] {
        assert_eq!(*state, BlockState::FreeDirty);
    }
    assert_eq!(
        heap.alloc_slice(&mut bstate, &mut bowner, vm1, 1),
        Err(FbHeapError::NoSpace)
    );

    // Dirty release quarantines blocks permanently
    heap.begin_release(&mut bstate, &mut bowner, h2).unwrap();
    heap.finish_release(&mut bstate, &mut bowner, h2, false)
        .unwrap();
    for state in &bstate[6..9] {
        assert_eq!(*state, BlockState::Quarantined);
    }

    // Untrusted scrub completion quarantines blocks
    let t_bad = heap.scrub_begin(&mut bstate, &mut bowner, 10, 2).unwrap();
    let f_bad = heap.scrub_submit(t_bad).unwrap();
    heap.scrub_done(&mut bstate, &mut bowner, t_bad, f_bad, 2, true, false)
        .unwrap();
    assert_eq!(bstate[10], BlockState::Quarantined);
    assert_eq!(bstate[11], BlockState::Quarantined);

    // Post-build RM alloc hitting usable block quarantines and poisons heap
    heap.note_rm_alloc(&mut bstate, &mut bowner, 12 * BLOCK_SIZE, BLOCK_SIZE)
        .unwrap();
    assert_eq!(bstate[12], BlockState::Quarantined);
    assert!(heap.poisoned);
    assert_eq!(
        heap.scrub_begin(&mut bstate, &mut bowner, 13, 1),
        Err(FbHeapError::Io)
    );
}

#[test]
fn mirror_va_hole_leaf_isolation_and_s4_revocation() {
    let vm1 = owner(1, 7);
    let vm2 = owner(2, 1);
    let sl = VramSlice {
        base: 8 * WIN_2M,
        size: 4 * WIN_2M,
    };
    let mut pins = TestPins::default();
    pins.pin(vm1, 0x0010_0000, 0x0002_0000_0000);
    pins.pin_wrong_owner(vm1, 0x0020_0000, vm2, 0x0003_0000_0000);

    let mut win4k = HostWindow4K::empty(HOST_VA_HOLE_END, 7);
    let mut snap4k = [0u64; LEAVES_4K];

    // Host VA hole refused without mutating window
    assert_eq!(
        diff_window_4k(
            vm1,
            sl,
            HOST_VA_HOLE_START,
            &snap4k,
            &mut win4k,
            &pins,
            VolPolicy::Force1,
            false,
            true,
            false
        ),
        Err(MirrorError::HostVaHole)
    );
    // Misaligned VA refused
    assert_eq!(
        diff_window_4k(
            vm1,
            sl,
            HOST_VA_HOLE_END + PAGE_4K,
            &snap4k,
            &mut win4k,
            &pins,
            VolPolicy::Force1,
            false,
            true,
            false
        ),
        Err(MirrorError::MisalignedVa)
    );

    // Populate mixed guest entries:
    // [0] valid VID (compressed kind 0x08 -> 0x06)
    // [1] out-of-slice VID -> dropped (0)
    // [2] PEER -> dropped (0)
    // [3] valid SYS owned by vm1 -> installed
    // [4] SYS pinned to wrong owner vm2 -> dropped (0)
    // [5] sparse -> preserved as PTE_SPARSE
    snap4k[0] = mk_gpte_vid(0x3000, 0x08, 0);
    snap4k[1] = mk_gpte_vid(sl.size + PAGE_4K, KIND_PITCH, 0);
    snap4k[2] = mk_gpte_peer(0x1000);
    snap4k[3] = mk_gpte_sys(0x0010_0000, KIND_PITCH, 0);
    snap4k[4] = mk_gpte_sys(0x0020_0000, KIND_PITCH, 0);
    snap4k[5] = PTE_SPARSE;

    let sum = diff_window_4k(
        vm1,
        sl,
        HOST_VA_HOLE_END,
        &snap4k,
        &mut win4k,
        &pins,
        VolPolicy::Force1,
        false,
        true,
        false,
    )
    .unwrap();
    assert!(sum.changed);
    assert_eq!(sum.n_vid, 1);
    assert_eq!(sum.n_sys, 1);
    assert!(vid_leaf_in_slice(sl, win4k.leaves[0]));
    assert_eq!(pte_kind(win4k.leaves[0]), KIND_GENERIC);
    assert_eq!(win4k.leaves[1], 0);
    assert_eq!(win4k.leaves[2], 0);
    assert_eq!(pte_ap(win4k.leaves[3]), Some(Ap::Sys));
    assert_eq!((win4k.leaves[3] >> 1) & 3, 2);
    assert_eq!(addr4k(win4k.leaves[3], false), 0x0002_0000_0000);
    assert_eq!(win4k.leaves[4], 0);
    assert_eq!(win4k.leaves[5], PTE_SPARSE);

    // Council S4: defer_unmap keeps live non-stale leaves when guest clears snapshot
    let empty_snap = [0u64; LEAVES_4K];
    let kept = diff_window_4k(
        vm1,
        sl,
        HOST_VA_HOLE_END,
        &empty_snap,
        &mut win4k,
        &pins,
        VolPolicy::Force1,
        true,
        true,
        false,
    )
    .unwrap();
    assert_eq!(kept.kept_inflight_count, 2);
    assert_eq!(kept.n_vid, 1);
    assert_eq!(kept.n_sys, 1);

    // Council S4: when !slice_live, revoke_window_4k clears VID but preserves SYS
    let rev_vid = revoke_window_4k(&mut win4k, false, false);
    assert!(rev_vid.changed);
    assert!(rev_vid.needs_invalidate);
    assert_eq!(rev_vid.n_vid, 0);
    assert_eq!(rev_vid.n_sys, 1);
    assert_eq!(win4k.leaves[0], 0);
    assert_ne!(win4k.leaves[3], 0);

    // Council S4: old_gen clears everything and counts retired SYS pins
    let rev_all = revoke_window_4k(&mut win4k, true, false);
    assert!(rev_all.changed);
    assert_eq!(rev_all.retired_sys_count, 1);
    assert_eq!(rev_all.n_sys, 0);
    assert_eq!(win4k.leaves[3], 0);

    // 64K + Huge2M expansion path
    let huge_vid = mk_gpte_vid(0, KIND_PITCH, 0);
    let snap64 = expand_huge_2m_to_64k(huge_vid);
    let mut win64 = HostWindow64K::empty(HOST_VA_HOLE_END + WIN_2M, 7);
    let sum64 = diff_window_64k(
        vm1,
        sl,
        HOST_VA_HOLE_END + WIN_2M,
        &snap64,
        &mut win64,
        &pins,
        VolPolicy::Force1,
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(sum64.n_vid, LEAVES_64K as u32);
    for leaf in win64.leaves {
        assert!(vid_leaf_64k_in_slice(sl, leaf));
    }
    let rev64 = revoke_window_64k(&mut win64, true, false);
    assert_eq!(rev64.n_vid, 0);
    assert!(win64.leaves.iter().all(|&x| x == 0));
}

#[test]
fn handles_and_tokens_cross_vm_and_aba_isolation() {
    let vm1_g1 = owner(1, 1);
    let vm1_g2 = owner(1, 2);
    let vm2_g1 = owner(2, 1);
    let zero = owner(0, 1);

    let mut hmap = HandleMap::new();
    assert_eq!(
        hmap.insert(zero, 0x100, 0x200, 0xc7c0),
        Err(MapError::InvalidOwner)
    );
    hmap.insert(vm1_g1, 0x100, 0xaaa1, 0xc7c0).unwrap();
    assert_eq!(
        hmap.insert(vm1_g1, 0x100, 0xbbb2, 0xc7c0),
        Err(MapError::Duplicate)
    );
    // Same guest handle under different VM or new generation is distinct and isolated
    hmap.insert(vm2_g1, 0x100, 0xccc3, 0xc7b5).unwrap();
    hmap.insert(vm1_g2, 0x100, 0xddd4, 0xc7c0).unwrap();

    assert_eq!(hmap.lookup(vm1_g1, 0x100), Some((0xaaa1, 0xc7c0)));
    assert_eq!(hmap.lookup(vm2_g1, 0x100), Some((0xccc3, 0xc7b5)));
    assert_eq!(hmap.lookup(vm1_g2, 0x100), Some((0xddd4, 0xc7c0)));
    assert_eq!(hmap.lookup(owner(1, 3), 0x100), None);

    // Purge vm1_g1 leaves vm2_g1 and vm1_g2 untouched
    assert_eq!(hmap.purge_owner(vm1_g1), 1);
    assert_eq!(hmap.lookup(vm1_g1, 0x100), None);
    assert_eq!(hmap.lookup(vm2_g1, 0x100), Some((0xccc3, 0xc7b5)));
    assert_eq!(hmap.lookup(vm1_g2, 0x100), Some((0xddd4, 0xc7c0)));

    let mut tmap = TokenMap::new();
    assert_eq!(tmap.insert(zero, 1, 2), Err(MapError::InvalidOwner));
    tmap.insert(vm1_g1, 7, 0x701).unwrap();
    tmap.insert(vm2_g1, 7, 0x702).unwrap();
    assert_eq!(tmap.lookup(vm1_g1, 7), Some(0x701));
    assert_eq!(tmap.lookup(vm2_g1, 7), Some(0x702));
    assert_eq!(tmap.lookup(vm1_g2, 7), None);
    assert_eq!(tmap.remove(vm1_g1, 7), Some(0x701));
    assert_eq!(tmap.lookup(vm1_g1, 7), None);
    assert_eq!(tmap.lookup(vm2_g1, 7), Some(0x702));
}

#[test]
fn allowlist_all_three_policy_modes() {
    // Strict classifications
    assert_eq!(classify_rpc_fn(RPC_FN_GSP_RM_ALLOC), Action::Forward);
    assert_eq!(classify_rpc_fn(RPC_FN_GSP_RM_CONTROL), Action::Forward);
    assert_eq!(classify_rpc_fn(RPC_FN_FREE), Action::Forward);
    assert_eq!(classify_rpc_fn(RPC_FN_GET_GSP_STATIC_INFO), Action::Emulate);
    assert_eq!(classify_rpc_fn(45), Action::Deny);

    assert_eq!(classify_alloc_class(0xc7c0), Action::Forward);
    assert_eq!(classify_alloc_class(0x0000), Action::Emulate);
    assert_eq!(classify_alloc_class(0xc797), Action::Deny); // 3D denied

    assert_eq!(classify_rm_control(0x2080_0a6c), Action::Forward);
    assert_eq!(classify_rm_control(0x2080_1303), Action::Emulate);
    assert_eq!(classify_rm_control(0x2081_0001), Action::Deny); // BINAPI denied

    // Mode 1: PassthroughRecord always forwards and logs, preserving would_deny
    let pt_deny = decide_rpc_fn(PolicyMode::PassthroughRecord, 999);
    assert_eq!(pt_deny.action, Action::Forward);
    assert_eq!(pt_deny.strict_action, Action::Deny);
    assert!(pt_deny.log);
    assert!(pt_deny.would_deny);

    let pt_emul = decide_alloc_class(PolicyMode::PassthroughRecord, 0x0000);
    assert_eq!(pt_emul.action, Action::Forward);
    assert!(pt_emul.log);
    assert!(!pt_emul.would_deny);

    // Mode 2: ShadowVerify forwards strict Deny with would_deny+log=true, emulates Emulate
    let sh_deny = decide_rm_control(PolicyMode::ShadowVerify, 0x0073_0101);
    assert_eq!(sh_deny.action, Action::Forward);
    assert_eq!(sh_deny.strict_action, Action::Deny);
    assert!(sh_deny.would_deny);
    assert!(sh_deny.log);

    let sh_emul = decide_rm_control(PolicyMode::ShadowVerify, 0x2080_1303);
    assert_eq!(sh_emul.action, Action::Emulate);
    assert!(!sh_emul.would_deny);
    assert!(!sh_emul.log);

    // Mode 3: Enforced strictly denies unknown/forbidden calls
    let en_deny = decide_alloc_class(PolicyMode::Enforced, 0x902d);
    assert_eq!(en_deny.action, Action::Deny);
    assert!(en_deny.would_deny);
    assert!(en_deny.log);

    let en_fwd = decide_alloc_class(PolicyMode::Enforced, 0xc7b5);
    assert_eq!(en_fwd.action, Action::Forward);
    assert!(!en_fwd.would_deny);
    assert!(!en_fwd.log);
}

#[test]
fn release_happy_path_and_quarantine_terminal() {
    let sl = VramSlice {
        base: 2 * WIN_2M,
        size: 4 * WIN_2M,
    };
    assert!(ReleaseMachine::new(owner(0, 1), sl).is_none());
    assert!(
        ReleaseMachine::new(
            owner(1, 1),
            VramSlice {
                base: 0,
                size: WIN_2M
            }
        )
        .is_none()
    );

    // Happy path in exact SPEC I7 order
    let mut m = ReleaseMachine::new(owner(1, 1), sl).unwrap();
    assert!(!m.can_reuse_slice());
    // Out-of-order steps refused
    assert_eq!(m.mark_sys_unpinned(), Err(ReleaseError::WrongState));
    assert_eq!(m.confirm_scrub(true), Err(ReleaseError::WrongState));

    m.close_admission().unwrap();
    m.confirm_preempt(true).unwrap();
    m.mark_leaves_cleared().unwrap();
    m.confirm_invalidate(true).unwrap();
    // Unpin still refused before VAS is freed
    assert_eq!(m.mark_sys_unpinned(), Err(ReleaseError::WrongState));
    m.confirm_vas_freed(true).unwrap();
    m.mark_sys_unpinned().unwrap();
    assert!(!m.can_reuse_slice());
    m.confirm_scrub(true).unwrap();

    assert_eq!(m.state, ReleaseState::Scrubbed);
    assert!(m.can_reuse_slice());
    assert!(
        m.closed
            && m.preempted
            && m.leaves_cleared
            && m.invalidated
            && m.vas_freed
            && m.unpinned
            && m.scrubbed
    );

    // Unconfirmed step permanently quarantines
    let mut q = ReleaseMachine::new(owner(2, 1), sl).unwrap();
    q.close_admission().unwrap();
    assert_eq!(q.confirm_preempt(false), Err(ReleaseError::StepUnconfirmed));
    assert_eq!(q.state, ReleaseState::Quarantined);
    assert!(!q.can_reuse_slice());
    assert_eq!(q.close_admission(), Err(ReleaseError::Quarantined));
    assert_eq!(q.confirm_preempt(true), Err(ReleaseError::Quarantined));
    assert_eq!(q.mark_leaves_cleared(), Err(ReleaseError::Quarantined));
    assert_eq!(q.confirm_invalidate(true), Err(ReleaseError::Quarantined));
    assert_eq!(q.confirm_vas_freed(true), Err(ReleaseError::Quarantined));
    assert_eq!(q.mark_sys_unpinned(), Err(ReleaseError::Quarantined));
    assert_eq!(q.confirm_scrub(true), Err(ReleaseError::Quarantined));
    assert!(!q.can_reuse_slice());

    // Explicit quarantine from Scrubbed is also terminal
    m.quarantine();
    assert_eq!(m.state, ReleaseState::Quarantined);
    assert!(!m.can_reuse_slice());
}

#[test]
fn ce_guard_scanner_and_phys_ce_planner() {
    let mut g = CeGuard::new();

    // Subchannel 4 starts maybe_ce=1; virtual LAUNCH_DMA is allowed
    let words_ok = [mk_hdr(1, 1, 4, M_LAUNCH_DMA), 0x0000_0001];
    g.step_words(&words_ok).unwrap();
    g.check_tail_closed().unwrap();

    // Physical LAUNCH_DMA (SRC_PHYS) refused on maybe_ce subchannel 4
    let words_phys_src = [mk_hdr(1, 1, 4, M_LAUNCH_DMA), LAUNCH_SRC_PHYS];
    let hit = g.step_words(&words_phys_src).unwrap_err();
    assert_eq!(hit.verdict, CeVerdict::PhysLaunch);
    assert_eq!(hit.subch, 4);

    // Binding non-CE compute class 0xc7c0 clears maybe_ce on subch 1
    g.reset();
    let bind_compute = [
        mk_hdr(1, 1, 1, M_SET_OBJECT),
        0x0000_c7c0,
        mk_hdr(1, 1, 1, M_LAUNCH_DMA),
        LAUNCH_DST_PHYS,
    ];
    g.step_words(&bind_compute).unwrap();

    // Binding CE class 0xc7b5 re-enables guard on subch 1, catching INLINE op 4 too
    let bind_ce_inline = [
        mk_hdr(1, 1, 1, M_SET_OBJECT),
        0x0000_c7b5,
        mk_hdr(4, LAUNCH_SRC_PHYS, 1, M_LAUNCH_DMA),
    ];
    let hit2 = g.step_words(&bind_ce_inline).unwrap_err();
    assert_eq!(hit2.verdict, CeVerdict::PhysLaunch);

    // Reserved opcode 6 refused as BadHeader
    g.reset();
    let bad_op = g.step_dword(mk_hdr(6, 1, 0, 0)).unwrap_err();
    assert_eq!(bad_op.verdict, CeVerdict::BadHeader);

    // Open run refused at tail and at conditional merge
    g.reset();
    g.step_dword(mk_hdr(1, 2, 0, M_LAUNCH_DMA)).unwrap();
    assert_eq!(g.check_tail_closed().unwrap_err().verdict, CeVerdict::TailOpen);
    let clean = CeGuard::new();
    assert_eq!(
        g.merge_conditional(clean).unwrap_err().verdict,
        CeVerdict::CondOpen
    );

    // Conditional merge unions maybe_ce across fetched/skipped branches
    let mut before = CeGuard::new();
    before
        .step_words(&[mk_hdr(1, 1, 2, M_SET_OBJECT), 0x0000_c7c0])
        .unwrap();
    assert_eq!(before.maybe_ce & (1 << 2), 0);
    let mut after = before;
    after
        .step_words(&[mk_hdr(1, 1, 2, M_SET_OBJECT), 0x0000_c7b5])
        .unwrap();
    before.merge_conditional(after).unwrap();
    assert_ne!(before.maybe_ce & (1 << 2), 0);

    // Physical CE relocation planner
    let sl = VramSlice {
        base: 10 * WIN_2M,
        size: 4 * WIN_2M,
    };
    let (hsrc, hdst) = plan_phys_ce_vid_copy(sl, 0x1000, 0x2000, 0x4000).unwrap();
    assert_eq!(hsrc, sl.base + 0x1000);
    assert_eq!(hdst, sl.base + 0x2000);

    let (hsrc2, hdst2) = plan_phys_ce_op(
        sl,
        PhysCeOp {
            guest_src: 0,
            guest_dst: WIN_2M,
            len: WIN_2M,
        },
    )
    .unwrap();
    assert_eq!(hsrc2, sl.base);
    assert_eq!(hdst2, sl.base + WIN_2M);

    // Out-of-bounds and wraparound refused
    assert!(plan_phys_ce_vid_copy(sl, sl.size, 0, PAGE_4K).is_none());
    assert!(plan_phys_ce_vid_copy(sl, 0, u64::MAX - 0x10, 0x100).is_none());
    assert_eq!(plan_phys_ce_vid_fill(sl, 0x4000, 0x1000), Some(sl.base + 0x4000));
    assert!(plan_phys_ce_vid_fill(sl, sl.size - 0x100, 0x200).is_none());
}

#[test]
fn rebar_bar1_multi_pd0_partition_and_fallback() {
    use vgpu_core::bar1_rebar::{
        bar1_slot_hw_offset, compute_bar1_layout, rebar_slot_pd0_location,
        rebar_slot_pt_pool_offsets, BAR1_FULL_PD0_HALF_BYTES, BAR1_FULL_SLOT_BYTES,
        BAR1_LEGACY_POOL_BYTES, BAR1_LEGACY_SLOT_BYTES, BAR1_PD0_SPAN_BYTES,
        BAR1_REBAR_PD0_POOL_OFF, BAR1_REBAR_POOL_BYTES, BAR1_REBAR_SCRATCH_OFF,
        BAR1_REBAR_SLOT_PT_STRIDE,
    };

    // 8 GiB Native PF ReBAR -> 24 x 256 MiB slots across PD1[1..=12]
    let l8 = compute_bar1_layout(8 << 30, BAR1_REBAR_POOL_BYTES);
    assert!(l8.rebar_mode);
    assert_eq!(l8.pd1_count, 12);
    assert_eq!(l8.max_slots, 24);
    assert_eq!(l8.mmap_size, BAR1_FULL_SLOT_BYTES);
    assert_eq!(bar1_slot_hw_offset(l8, 0), Some(BAR1_PD0_SPAN_BYTES));
    assert_eq!(bar1_slot_hw_offset(l8, 23), Some((512 << 20) + 23 * (256 << 20)));
    assert_eq!(bar1_slot_hw_offset(l8, 24), None);

    // Every pair of slots is strictly disjoint in BAR1 VA, PD0 half, and PT pool
    for s in 0..24u32 {
        let (pd1, pd0_off) = rebar_slot_pd0_location(l8, s).unwrap();
        assert!((1..=12).contains(&pd1));
        assert!(pd0_off >= BAR1_REBAR_PD0_POOL_OFF);
        assert!(pd0_off + BAR1_FULL_PD0_HALF_BYTES <= BAR1_REBAR_SCRATCH_OFF);
        let (pts, ptb) = rebar_slot_pt_pool_offsets(l8, s).unwrap();
        assert_eq!(pts % 4096, 0);
        assert_eq!(ptb % 256, 0);
        assert!(pts + BAR1_REBAR_SLOT_PT_STRIDE <= BAR1_REBAR_PD0_POOL_OFF);
    }

    // 4 GiB fallback -> 14 x 256 MiB slots across PD1[1..=7]
    let l4 = compute_bar1_layout(4 << 30, BAR1_REBAR_POOL_BYTES);
    assert!(l4.rebar_mode);
    assert_eq!(l4.pd1_count, 7);
    assert_eq!(l4.max_slots, 14);
    assert_eq!(bar1_slot_hw_offset(l4, 13), Some((512 << 20) + 13 * (256 << 20)));
    assert_eq!(bar1_slot_hw_offset(l4, 14), None);

    // 256 MiB legacy fallback -> 3 x 64 MiB slots inside PD1[0]
    let l256 = compute_bar1_layout(256 << 20, BAR1_LEGACY_POOL_BYTES);
    assert!(!l256.rebar_mode);
    assert_eq!(l256.pd1_count, 0);
    assert_eq!(l256.max_slots, 3);
    assert_eq!(l256.mmap_size, BAR1_LEGACY_SLOT_BYTES);
    assert_eq!(bar1_slot_hw_offset(l256, 0), Some(64 << 20));
    assert_eq!(bar1_slot_hw_offset(l256, 2), Some(192 << 20));
    assert_eq!(bar1_slot_hw_offset(l256, 3), None);
    assert_eq!(rebar_slot_pd0_location(l256, 0), None);
    assert_eq!(rebar_slot_pt_pool_offsets(l256, 0), None);
}

#[test]
fn ce_shadow_ring_and_channel_priv_policy() {
    use vgpu_core::ce_shadow::{CeShadowRing, ReserveStatus, ShadowPhase};
    use vgpu_core::rpc_med::{
        NVOS04_FLAGS_DENY_AUTH_LEVEL_PRIV, NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE,
        NVOS04_FLAGS_SKIP_SCRUBBER, NVOS04_FLAGS_USERD_INDEX_MASK, chan_requests_phys_ce,
        enforce_chan_alloc_flags,
    };

    // Unshadowed channels ALWAYS force DENY_PHYSICAL_MODE_CE + DENY_AUTH_LEVEL_PRIV
    // regardless of bit 23 (SKIP_SCRUBBER) or guest-cleared bit 7.
    let d_unsh = enforce_chan_alloc_flags(NVOS04_FLAGS_SKIP_SCRUBBER, false);
    assert!(!d_unsh.phys_ce_allowed);
    assert_ne!(d_unsh.host_flags & NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE, 0);
    assert_ne!(d_unsh.host_flags & NVOS04_FLAGS_DENY_AUTH_LEVEL_PRIV, 0);

    // Shadowed channel preserves VM-remapped USERD/ChID bank bits and allows phys CE iff bit 7 == 0.
    let d_sh = enforce_chan_alloc_flags(NVOS04_FLAGS_USERD_INDEX_MASK, true);
    assert!(d_sh.phys_ce_allowed);
    assert_eq!(d_sh.host_flags, NVOS04_FLAGS_USERD_INDEX_MASK);

    assert!(chan_requests_phys_ce(0, 0x0b));
    assert!(!chan_requests_phys_ce(NVOS04_FLAGS_DENY_PHYSICAL_MODE_CE, 0x0b));
    assert!(!chan_requests_phys_ce(0, 0x0c)); // COPY1 is unshadowed / denied phys CE
    assert!(!chan_requests_phys_ce(0, 0x01)); // GR0 is not CE
    assert!(!chan_requests_phys_ce(0, 0x00)); // untyped compute is denied phys CE

    // CeShadowRing wrap, backpressure, stale/duplicate rejection, and isolation reset.
    let mut ring = CeShadowRing::init(128, 16, 16).unwrap();
    assert_eq!(ring.reserve(0, 1, 1).0, ReserveStatus::TooLarge);
    assert_eq!(ring.reserve(129, 1, 1).0, ReserveStatus::TooLarge);

    // Batch 1: 80 dw at [0..80), 3 gpes -> publish seq=1.
    let (st1, r1) = ring.reserve(80, 3, 2);
    assert_eq!(st1, ReserveStatus::Ok);
    assert_eq!(r1.pb_start_dw, 0);
    assert_eq!(ring.phase, ShadowPhase::Reserved);
    assert!(ring.seal());
    let hw1 = ring.publish(1, 2, 1).unwrap();
    assert_eq!(hw1, 3);
    assert!(!ring.abort_unpublished()); // no post-publication abort!

    // Batch 2: 60 dw needs wrap (tail_rem=48 < 60; total 48+60=108 > 48 avail) -> RetryFull.
    assert_eq!(ring.reserve(60, 2, 4).0, ReserveStatus::RetryFull);
    assert_eq!(ring.total_stalls, 1);

    // Wrong vm_gen/chan_inc/stale seq retire nothing.
    assert_eq!(ring.retire_up_to(9, 2, 1).retired_count, 0);
    assert_eq!(ring.retire_up_to(1, 9, 1).retired_count, 0);
    assert_eq!(ring.retire_up_to(1, 2, 0).retired_count, 0);
    assert!(!ring.reset_after_confirmed_isolation(false));

    // Retire seq=1 -> ring becomes empty so PB cursor normalizes to 0 (no wasted tail padding!).
    let ret1 = ring.retire_up_to(1, 2, 1);
    assert_eq!(ret1.retired_count, 1);
    assert_eq!(ret1.new_guest_gp_get, 2);
    assert_eq!(ret1.remaining_leases, 0);
    // Full-capacity reservation fits immediately on empty ring even after nonzero previous tail!
    let (st_full, r_full) = ring.reserve(128, 2, 3);
    assert_eq!(st_full, ReserveStatus::Ok);
    assert_eq!(r_full.pb_start_dw, 0);
    assert_eq!(r_full.pb_consumed_dw, 128);
    assert!(ring.abort_unpublished());

    // Non-empty wrap accounting: publish 80 dw (tail=80), publish 20 dw (tail=100), retire first 80 dw
    // (head=80, tail=100, used=20, tail_rem=28), then reserve 40 dw -> wraps to 0 (consumed = 28 + 40 = 68)!
    let (st2a, _) = ring.reserve(80, 2, 4);
    assert_eq!(st2a, ReserveStatus::Ok);
    assert!(ring.seal());
    assert_eq!(ring.publish(1, 2, 2), Some(5));
    let (st2b, _) = ring.reserve(20, 2, 6);
    assert_eq!(st2b, ReserveStatus::Ok);
    assert!(ring.seal());
    assert_eq!(ring.publish(1, 2, 3), Some(7));
    assert_eq!(ring.retire_up_to(1, 2, 2).retired_count, 1);
    let (st2c, r2c) = ring.reserve(40, 2, 8);
    assert_eq!(st2c, ReserveStatus::Ok);
    assert_eq!(r2c.pb_start_dw, 0);
    assert_eq!(r2c.pb_consumed_dw, 68);
    assert!(ring.seal());
    assert!(ring.publish(1, 2, u64::MAX).is_none()); // sequence exhaustion fail-closed
    assert_eq!(ring.publish(1, 2, 4), Some(9));
    assert!(ring.reset_after_confirmed_isolation(true));
    assert_eq!(ring.in_flight_count(), 0);
}

#[test]
fn release_zero_fb_happy_path_and_quarantine() {
    assert!(ReleaseMachine::new_zero_fb(owner(0, 1)).is_none());
    let mut m = ReleaseMachine::new_zero_fb(owner(3, 1)).unwrap();
    assert_eq!(m.slice.base, 0);
    assert_eq!(m.slice.size, 0);
    assert_ne!(m.state, ReleaseState::Scrubbed);
    m.close_admission().unwrap();
    m.confirm_preempt(true).unwrap();
    m.mark_leaves_cleared().unwrap();
    m.confirm_invalidate(true).unwrap();
    m.confirm_vas_freed(true).unwrap();
    m.mark_sys_unpinned().unwrap();
    assert!(m.can_restart_same_owner());
    m.confirm_scrub(true).unwrap();
    assert_eq!(m.state, ReleaseState::Scrubbed);

    // Failure during preempt permanently quarantines 0FB release too.
    let mut bad = ReleaseMachine::new_zero_fb(owner(4, 1)).unwrap();
    bad.close_admission().unwrap();
    assert_eq!(bad.confirm_preempt(false), Err(ReleaseError::StepUnconfirmed));
    assert_eq!(bad.state, ReleaseState::Quarantined);
    assert_ne!(bad.state, ReleaseState::Scrubbed);
}
