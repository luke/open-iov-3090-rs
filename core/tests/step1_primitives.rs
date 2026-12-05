//! Unit tests for Step 1 foundational primitives in `vgpu-core`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::panic
)]

use std::collections::HashMap;
use vgpu_core::gmmu::{
    self, Ap, PTE_SPARSE, pte_is_peer, pte_is_sparse, pte_kind, synth_4k_from_large,
};
use vgpu_core::kind::{KIND_GENERIC, KIND_INVALID, KIND_PITCH, sanitize_kind};
use vgpu_core::range::{RangeError, copy_from, copy_to, range_ok};
use vgpu_core::rpc::{control, irq, queue};
use vgpu_core::types::{
    FB_MAX_ADDR, HOST_VA_HOLE_END, HOST_VA_HOLE_START, VramSlice, WIN_2M, slice_ok,
    touches_host_va_hole, window_in_host_va_hole,
};
use vgpu_core::walk::{GuestMem, Tr, WindowSnapshot, snapshot_window_2m, walk_pd3_root};

#[derive(Default)]
struct MapMem {
    fb: HashMap<u64, u64>,
    sys: HashMap<u64, u64>,
}

impl MapMem {
    fn set_fb(&mut self, addr: u64, val: u64) {
        self.fb.insert(addr, val);
    }
}

impl GuestMem for MapMem {
    fn read8(&self, ap: Ap, pa: u64) -> Option<u64> {
        match ap {
            Ap::Fb => self.fb.get(&pa).copied(),
            Ap::Sys => self.sys.get(&pa).copied(),
        }
    }

    fn read16(&self, ap: Ap, pa: u64) -> Option<(u64, u64)> {
        let lo = self.read8(ap, pa)?;
        let hi = self.read8(ap, pa + 8)?;
        Some((lo, hi))
    }
}

fn mk_pde_fb(pa: u64) -> u64 {
    // valid=0, ap=1 (FB), addr4k at [32:8]
    (1 << 1) | ((pa >> 12) << 8)
}

fn mk_big_pde_fb(pa: u64) -> u64 {
    // valid=0, ap=1 (FB), big_addr at [32:4]
    (1 << 1) | ((pa >> 8) << 4)
}

fn mk_pte_vid(pa: u64, kind: u8) -> u64 {
    // valid=1, ap=0 (VID), addr4k at [32:8], kind at [63:56]
    1 | ((pa >> 12) << 8) | (u64::from(kind) << 56)
}

#[test]
fn range_and_copy_guards() {
    assert!(!range_ok(0xFFFF_FFFF_FFFF_FE00, 0x200, 0x2_0000_0000));
    assert!(range_ok(0x1000, 0x1000, 0x2000));
    assert!(!range_ok(0x1001, 0x1000, 0x2000));

    let mut buf = [0u8; 16];
    copy_to(&mut buf, 4, &[1, 2, 3, 4]).unwrap();
    let mut out = [0u8; 4];
    copy_from(&buf, 4, &mut out).unwrap();
    assert_eq!(out, [1, 2, 3, 4]);
    assert_eq!(copy_from(&buf, 14, &mut out), Err(RangeError::OutOfRange));
}

#[test]
fn kind_sanitization_exhaustive() {
    for k in 0u8..=u8::MAX {
        let r = sanitize_kind(k);
        assert!(r.kind <= KIND_GENERIC, "kind {k:#x} produced {:#x}", r.kind);
        assert_ne!(r.kind, KIND_INVALID);
        // Idempotent
        let r2 = sanitize_kind(r.kind);
        assert_eq!(r2.kind, r.kind);
        assert!(!r2.changed);
        assert!(!r2.unknown);
    }
    assert_eq!(sanitize_kind(KIND_PITCH).kind, KIND_PITCH);
    assert_eq!(sanitize_kind(0x08).kind, 0x06);
    assert_eq!(sanitize_kind(0x0d).kind, 0x04);
    assert!(sanitize_kind(0x07).unknown);
    assert!(sanitize_kind(0x0f).unknown);
}

#[test]
fn gmmu_sparse_peer_and_synth_4k() {
    assert!(pte_is_sparse(PTE_SPARSE));
    assert!(!pte_is_sparse(PTE_SPARSE | 1));
    assert!(pte_is_peer(1 | (1 << 1)));
    assert!(!pte_is_peer(1));

    let huge = mk_pte_vid(0x0040_0000, 0x06) | 0x28; // VOL + PRIV
    assert_eq!(pte_kind(huge), 0x06);
    let sub = synth_4k_from_large(huge, 17).unwrap();
    assert_eq!(gmmu::addr4k(sub, true), 0x0040_0000 + 17 * 4096);
    assert_eq!(pte_kind(sub), 0x06);
    assert_eq!(sub & 0x7f, huge & 0x7f);

    // Overflow of 25-bit VID address field is refused
    let max_vid = mk_pte_vid(gmmu::VID_ADDR_MAX, 0x00);
    assert!(synth_4k_from_large(max_vid, 1).is_none());
}

#[test]
fn slice_and_va_hole_checks() {
    assert!(slice_ok(VramSlice { base: WIN_2M, size: 8 * WIN_2M }));
    assert!(!slice_ok(VramSlice { base: 0, size: WIN_2M }));
    assert!(!slice_ok(VramSlice { base: WIN_2M + 0x1000, size: WIN_2M }));
    assert!(!slice_ok(VramSlice { base: FB_MAX_ADDR, size: WIN_2M }));

    assert!(!touches_host_va_hole(HOST_VA_HOLE_START - WIN_2M, WIN_2M));
    assert!(window_in_host_va_hole(HOST_VA_HOLE_START));
    assert!(window_in_host_va_hole(HOST_VA_HOLE_END - WIN_2M));
    assert!(!window_in_host_va_hole(HOST_VA_HOLE_END));
    assert!(touches_host_va_hole(u64::MAX - 0x100, 0x200));
}

#[test]
fn window_snapshot_respects_pd0_precedence() {
    let mut mem = MapMem::default();
    let pd3 = 0x10000;
    let pd2 = 0x20000;
    let pd1 = 0x30000;
    let pd0 = 0x40000;
    let pt_small = 0x50000;
    let pt_big = 0x60000;

    // VA = 0x1_2000_0000 (4.5 GiB, index: i3=0, i2=0, i1=9, i0=0)
    let va_2m = HOST_VA_HOLE_END;
    mem.set_fb(pd3, mk_pde_fb(pd2));
    mem.set_fb(pd2, mk_pde_fb(pd1));
    mem.set_fb(pd1 + 9 * 8, mk_pde_fb(pd0));

    // Both small PT and big PT present: small slot 0 overrides big slot 0
    mem.set_fb(pd0, mk_big_pde_fb(pt_big));
    mem.set_fb(pd0 + 8, mk_pde_fb(pt_small));

    mem.set_fb(pt_small, mk_pte_vid(0x0080_0000, 0x00));
    mem.set_fb(pt_big, mk_pte_vid(0x00a0_0000, 0x06));

    let fb = 0x1000_0000;
    assert_eq!(walk_pd3_root(&mem, fb, pd3, Ap::Fb, 256, va_2m), Tr::Vid(0x0080_0000));
    assert_eq!(
        walk_pd3_root(&mem, fb, pd3, Ap::Fb, 256, va_2m + 0x1000),
        Tr::Vid(0x00a0_1000)
    );

    let snap = snapshot_window_2m(&mem, pd3, Ap::Fb, 256, va_2m);
    let WindowSnapshot::Small4K(entries) = snap else {
        panic!("expected Small4K snapshot");
    };
    assert_eq!(gmmu::addr4k(entries[0], true), 0x0080_0000);
    assert_eq!(gmmu::addr4k(entries[1], true), 0x00a0_1000);
    assert_eq!(gmmu::addr4k(entries[15], true), 0x00a0_f000);
    assert_eq!(entries[16], 0);
}

#[test]
fn rpc_primitives_smoke() {
    assert!(control::ctrl_accept(control::PARAMS_MAX));
    assert!(!control::ctrl_accept(control::PARAMS_MAX + 1));
    assert_eq!(queue::pend0(64, 5, 62), Some(7));
    assert!(!irq::set_irqs_ok(0, u32::MAX, 1, 24));
    assert!(irq::set_irqs_ok(0, 0, 1, 24));
}
