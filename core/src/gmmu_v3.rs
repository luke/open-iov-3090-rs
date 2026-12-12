//! Verus-verified GMMU VER3 (Hopper/Blackwell, 57-bit 6-level) page-table
//! entry decoders, VA index decomposition, leaf builders, and slice-containment
//! proofs.
//!
//! Bitfield layout matches OpenRM `570.144`:
//! - `src/common/inc/swref/published/hopper/gh100/dev_mmu.h` (`NV_MMU_VER3_*`)
//! - `src/common/inc/swref/published/blackwell/gb202/dev_mmu.h` (`NV_MMU_PTE_KIND_*`)
//! - `src/nvidia/src/kernel/gpu/mmu/arch/blackwell/kern_gmmu_fmt_gb10x.c`
//!
//! 6-level 57-bit VA split:
//!   `PD4[56] -> PD3[55:47] -> PD2[46:38] (256G) -> PD1[37:29] (512M)`
//!   `-> PD0[28:21] (2M / Dual PDE 16B) -> PT_BIG[20:16] (64K) | PT_SMALL[20:12] (4K)`
#![allow(
    missing_docs,
    clippy::cast_lossless,
    clippy::missing_errors_doc,
    clippy::result_unit_err
)]

use vstd::prelude::*;
use crate::gmmu::Ap;
use crate::gmmu_ga102::overlaps_any_inst;
#[cfg(verus_keep_ghost)]
use crate::gmmu_ga102::spec_overlaps_any_inst;
use crate::kind::sanitize_kind;
#[cfg(verus_keep_ghost)]
use crate::kind::{is_uncompressed_kind, spec_sanitize_kind};
use crate::leaf::VolPolicy;
#[cfg(verus_keep_ghost)]
use crate::leaf::spec_leaf_size_ok;
use crate::range::range_ok;
use crate::types::{PAGE_4K, PAGE_64K, VramSlice, WIN_2M, slice_ok};
#[cfg(verus_keep_ghost)]
use crate::types::spec_slice_ok;

verus! {

// ---------------------------------------------------------------------------
// GMMU VER3 Hardware Bitfield Constants
// ---------------------------------------------------------------------------

/// Mask for VID 4 KiB physical address in VER3 PTE (`bits [39:12]`, `< 2^40`).
pub const V3_VID_ADDR_MASK: u64 = 0x0000_00ff_ffff_f000;

/// Mask for SYS / PDE 4 KiB physical address in VER3 (`bits [51:12]`, `< 2^52`).
pub const V3_SYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;

/// Mask for VID 256-byte aligned 64 KiB PT address in Dual PDE lo (`bits [39:8]`).
pub const V3_VID_BIG_MASK: u64 = 0x0000_00ff_ffff_ff00;

/// Mask for SYS 256-byte aligned 64 KiB PT address in Dual PDE lo (`bits [51:8]`).
pub const V3_SYS_BIG_MASK: u64 = 0x000f_ffff_ffff_ff00;

/// 5-bit `NV_MMU_VER3_PTE_PCF` field mask (`bits [7:3]`).
pub const V3_PTE_PCF_MASK: u64 = 0x1fu64 << 3;

/// `NV_MMU_VER3_PTE_PCF_SPARSE` (`0x1 << 3`, valid only when `VALID == 0`).
pub const V3_PTE_PCF_SPARSE: u64 = 0x1u64 << 3;

/// Bit 3 of VER3 valid PTE PCF (`PCF[0] == 1` => UNCACHED, analogous to V2 `VOL`).
pub const V3_PTE_PCF_UNCACHED_BIT: u64 = 0x1u64 << 3;

/// Bit 4 of VER3 valid PTE PCF (`PCF[1] == 1` => PRIVILEGE). Cleared on guest SYS leaves.
pub const V3_PTE_PCF_PRIV_BIT: u64 = 0x1u64 << 4;

/// Bit 5 of VER3 valid PTE PCF (`PCF[2] == 1` => READ_ONLY). Forced on VAS `inst_base` overlap.
pub const V3_PTE_PCF_RO_BIT: u64 = 0x1u64 << 5;

/// Canonical VER3 sparse PTE (`VALID=0, AP=0, PCF=1 SPARSE`, zero address bits).
pub const V3_CANONICAL_SPARSE_PTE: u64 = 0x08u64;

/// Canonical VER3 sparse PDE (`IS_PTE=0, AP=0, PCF=3 SPARSE_ATS_NOT_ALLOWED`, zero address bits).
pub const V3_CANONICAL_SPARSE_PDE: u64 = 0x18u64;

/// 4-bit `NV_MMU_VER3_PTE_KIND` field mask (`bits [11:8]`).
pub const V3_PTE_KIND_MASK: u64 = 0x0fu64 << 8;

/// Maximum 57-bit virtual address domain (`1 << 57`).
pub const V3_VA_LIMIT: u64 = 1u64 << 57;

// ---------------------------------------------------------------------------
// Spec functions
// ---------------------------------------------------------------------------

pub open spec fn v3_bit0(e: u64) -> bool {
    (e & 1u64) != 0
}

pub open spec fn v3_ap_bits(e: u64) -> u64 {
    (e >> 1u64) & 3u64
}

pub open spec fn spec_v3_pde_ap(e: u64) -> Option<Ap> {
    let a = v3_ap_bits(e);
    if a == 1 { Some(Ap::Fb) } else if a == 2 || a == 3 { Some(Ap::Sys) } else { None }
}

pub open spec fn spec_v3_pte_ap(e: u64) -> Option<Ap> {
    let a = v3_ap_bits(e);
    if a == 0 { Some(Ap::Fb) } else if a == 2 || a == 3 { Some(Ap::Sys) } else { None }
}

pub open spec fn spec_v3_pte_is_sparse(e: u64) -> bool {
    !v3_bit0(e) && ((e >> 3u64) & 0x1fu64) == 1u64
}

pub open spec fn spec_v3_pte_is_peer(e: u64) -> bool {
    v3_bit0(e) && v3_ap_bits(e) == 1u64
}

pub open spec fn spec_v3_pte_kind(e: u64) -> u8 {
    ((e >> 8u64) & 0x0fu64) as u8
}

pub open spec fn spec_v3_addr4k(e: u64, vid: bool) -> u64 {
    if vid {
        e & V3_VID_ADDR_MASK
    } else {
        e & V3_SYS_ADDR_MASK
    }
}

pub open spec fn spec_v3_big_addr(e: u64, vid: bool) -> u64 {
    if vid {
        e & V3_VID_BIG_MASK
    } else {
        e & V3_SYS_BIG_MASK
    }
}

pub open spec fn spec_v3_vid_leaf_in_slice(slice_base: u64, slice_size: u64, hpte: u64) -> bool {
    spec_v3_vid_leaf_in_slice_sized(slice_base, slice_size, hpte, PAGE_4K)
}

pub open spec fn spec_v3_vid_leaf_in_slice_sized(
    slice_base: u64,
    slice_size: u64,
    hpte: u64,
    leaf_bytes: u64,
) -> bool {
    spec_slice_ok(VramSlice { base: slice_base, size: slice_size })
        && spec_leaf_size_ok(leaf_bytes)
        && v3_bit0(hpte)
        && spec_v3_pte_ap(hpte) == Some(Ap::Fb)
        && spec_v3_addr4k(hpte, true) >= slice_base
        && (spec_v3_addr4k(hpte, true) as int) + (leaf_bytes as int)
            <= (slice_base as int) + (slice_size as int)
        && (spec_v3_addr4k(hpte, true) & ((leaf_bytes - 1u64) as u64)) == 0u64
}

// ---------------------------------------------------------------------------
// Lemmas
// ---------------------------------------------------------------------------

pub proof fn lemma_v3_addr4k(e: u64, vid: bool)
    ensures
        vid ==> spec_v3_addr4k(e, vid) <= V3_VID_ADDR_MASK,
        spec_v3_addr4k(e, vid) <= V3_SYS_ADDR_MASK,
        (spec_v3_addr4k(e, vid) & 0xfffu64) == 0,
{
    assert((e & 0x0000_00ff_ffff_f000u64) <= 0x0000_00ff_ffff_f000u64) by (bit_vector);
    assert((e & 0x0000_00ff_ffff_f000u64) <= 0x000f_ffff_ffff_f000u64) by (bit_vector);
    assert((e & 0x000f_ffff_ffff_f000u64) <= 0x000f_ffff_ffff_f000u64) by (bit_vector);
    assert(((e & 0x0000_00ff_ffff_f000u64) & 0xfffu64) == 0) by (bit_vector);
    assert(((e & 0x000f_ffff_ffff_f000u64) & 0xfffu64) == 0) by (bit_vector);
}

pub proof fn lemma_v3_big_addr(e: u64, vid: bool)
    ensures
        vid ==> spec_v3_big_addr(e, vid) <= V3_VID_BIG_MASK,
        spec_v3_big_addr(e, vid) <= V3_SYS_BIG_MASK,
        (spec_v3_big_addr(e, vid) & 0xffu64) == 0,
{
    assert((e & 0x0000_00ff_ffff_ff00u64) <= 0x0000_00ff_ffff_ff00u64) by (bit_vector);
    assert((e & 0x0000_00ff_ffff_ff00u64) <= 0x000f_ffff_ffff_ff00u64) by (bit_vector);
    assert((e & 0x000f_ffff_ffff_ff00u64) <= 0x000f_ffff_ffff_ff00u64) by (bit_vector);
    assert(((e & 0x0000_00ff_ffff_ff00u64) & 0xffu64) == 0) by (bit_vector);
    assert(((e & 0x000f_ffff_ffff_ff00u64) & 0xffu64) == 0) by (bit_vector);
}

proof fn lemma_v3_vid_leaf_bits(base_bits: u64, hpa: u64, sk: u8)
    requires
        (base_bits & 1u64) != 0,
        ((base_bits >> 1u64) & 3u64) == 0,
        (base_bits & 0x000f_ffff_ffff_ff00u64) == 0,
        (hpa & 0xfffu64) == 0,
        hpa <= V3_VID_ADDR_MASK,
    ensures
        ({
            let k = ((sk as u64) & 0x0fu64) << 8u64;
            let hpte = base_bits | k | hpa;
            v3_bit0(hpte)
                && spec_v3_pte_ap(hpte) == Some(Ap::Fb)
                && spec_v3_addr4k(hpte, true) == hpa
                && spec_v3_pte_kind(hpte) == (sk & 0x0fu8)
        }),
{
    let k = ((sk as u64) & 0x0fu64) << 8u64;
    let hpte = base_bits | k | hpa;
    assert(
        (base_bits & 1u64) != 0
            && ((base_bits >> 1u64) & 3u64) == 0
            && (base_bits & 0x000f_ffff_ffff_ff00u64) == 0
            && (hpa & 0xfffu64) == 0
            && hpa <= 0x0000_00ff_ffff_f000u64
        ==> (
            ((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) & 1u64) != 0
            && (((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) >> 1u64) & 3u64) == 0
            && ((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) & 0x0000_00ff_ffff_f000u64) == hpa
            && ((((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) >> 8u64) & 0x0fu64) == ((sk as u64) & 0x0fu64))
        )
    ) by (bit_vector);
    assert(v3_bit0(hpte));
    assert(spec_v3_pte_ap(hpte) == Some(Ap::Fb));
    assert(spec_v3_addr4k(hpte, true) == hpa);
    assert(spec_v3_pte_kind(hpte) == (sk & 0x0fu8));
}

proof fn lemma_v3_sys_leaf_bits(base_bits: u64, hpa: u64, sk: u8)
    requires
        (base_bits & 1u64) != 0,
        (((base_bits >> 1u64) & 3u64) == 2u64 || ((base_bits >> 1u64) & 3u64) == 3u64),
        (base_bits & 0x000f_ffff_ffff_ff00u64) == 0,
        (hpa & 0xfffu64) == 0,
        hpa <= V3_SYS_ADDR_MASK,
    ensures
        ({
            let k = ((sk as u64) & 0x0fu64) << 8u64;
            let hpte = base_bits | k | hpa;
            v3_bit0(hpte)
                && spec_v3_pte_ap(hpte) == Some(Ap::Sys)
                && spec_v3_addr4k(hpte, false) == hpa
                && spec_v3_pte_kind(hpte) == (sk & 0x0fu8)
        }),
{
    let k = ((sk as u64) & 0x0fu64) << 8u64;
    let hpte = base_bits | k | hpa;
    assert(
        (base_bits & 1u64) != 0
            && (((base_bits >> 1u64) & 3u64) == 2u64 || ((base_bits >> 1u64) & 3u64) == 3u64)
            && (base_bits & 0x000f_ffff_ffff_ff00u64) == 0
            && (hpa & 0xfffu64) == 0
            && hpa <= 0x000f_ffff_ffff_f000u64
        ==> (
            ((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) & 1u64) != 0
            && ((((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) >> 1u64) & 3u64) == 2u64
                || (((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) >> 1u64) & 3u64) == 3u64)
            && ((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) & 0x000f_ffff_ffff_f000u64) == hpa
            && ((((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) >> 8u64) & 0x0fu64) == ((sk as u64) & 0x0fu64))
        )
    ) by (bit_vector);
    assert(v3_bit0(hpte));
    assert(spec_v3_pte_ap(hpte) == Some(Ap::Sys));
    assert(spec_v3_addr4k(hpte, false) == hpa);
    assert(spec_v3_pte_kind(hpte) == (sk & 0x0fu8));
}

// ---------------------------------------------------------------------------
// Decoders
// ---------------------------------------------------------------------------

pub fn v3_entry_valid(e: u64) -> (r: bool)
    ensures
        r == v3_bit0(e),
{
    (e & 1) != 0
}

pub fn v3_pde_ap(e: u64) -> (r: Option<Ap>)
    ensures
        r == spec_v3_pde_ap(e),
{
    let a = (e >> 1) & 3;
    if a == 1 {
        Some(Ap::Fb)
    } else if a == 2 || a == 3 {
        Some(Ap::Sys)
    } else {
        None
    }
}

pub fn v3_pte_ap(e: u64) -> (r: Option<Ap>)
    ensures
        r == spec_v3_pte_ap(e),
{
    let a = (e >> 1) & 3;
    if a == 0 {
        Some(Ap::Fb)
    } else if a == 2 || a == 3 {
        Some(Ap::Sys)
    } else {
        None
    }
}

pub fn v3_pte_is_sparse(e: u64) -> (r: bool)
    ensures
        r == spec_v3_pte_is_sparse(e),
{
    (e & 1) == 0 && ((e >> 3) & 0x1f) == 1
}

pub fn v3_pte_is_peer(e: u64) -> (r: bool)
    ensures
        r == spec_v3_pte_is_peer(e),
{
    (e & 1) != 0 && ((e >> 1) & 3) == 1
}

pub fn v3_pte_kind(e: u64) -> (r: u8)
    ensures
        r == spec_v3_pte_kind(e),
{
    ((e >> 8) & 0x0f) as u8
}

pub fn v3_addr4k(e: u64, vid: bool) -> (r: u64)
    ensures
        r == spec_v3_addr4k(e, vid),
        vid ==> r <= V3_VID_ADDR_MASK,
        r <= V3_SYS_ADDR_MASK,
        (r & 0xfffu64) == 0,
{
    proof { lemma_v3_addr4k(e, vid); }
    if vid {
        e & V3_VID_ADDR_MASK
    } else {
        e & V3_SYS_ADDR_MASK
    }
}

pub fn v3_big_addr(e: u64, vid: bool) -> (r: u64)
    ensures
        r == spec_v3_big_addr(e, vid),
        vid ==> r <= V3_VID_BIG_MASK,
        r <= V3_SYS_BIG_MASK,
        (r & 0xffu64) == 0,
{
    proof { lemma_v3_big_addr(e, vid); }
    if vid {
        e & V3_VID_BIG_MASK
    } else {
        e & V3_SYS_BIG_MASK
    }
}

/// 6-level 57-bit VA index breakdown for Hopper/Blackwell GMMU VER3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V3VaIndices {
    pub pd4: u32,
    pub pd3: u32,
    pub pd2: u32,
    pub pd1: u32,
    pub pd0: u32,
    pub pt_big: u32,
    pub pt_small: u32,
}

pub fn v3_va_indices(va: u64) -> (r: V3VaIndices)
    ensures
        r.pd4 < 2,
        r.pd3 < 512,
        r.pd2 < 512,
        r.pd1 < 512,
        r.pd0 < 256,
        r.pt_big < 32,
        r.pt_small < 512,
{
    let pd4_u64 = (va >> 56) & 0x1;
    let pd3_u64 = (va >> 47) & 0x1ff;
    let pd2_u64 = (va >> 38) & 0x1ff;
    let pd1_u64 = (va >> 29) & 0x1ff;
    let pd0_u64 = (va >> 21) & 0xff;
    let pt_big_u64 = (va >> 16) & 0x1f;
    let pt_small_u64 = (va >> 12) & 0x1ff;
    proof {
        assert(((va >> 56u64) & 0x1u64) < 2u64) by (bit_vector);
        assert(((va >> 47u64) & 0x1ffu64) < 512u64) by (bit_vector);
        assert(((va >> 38u64) & 0x1ffu64) < 512u64) by (bit_vector);
        assert(((va >> 29u64) & 0x1ffu64) < 512u64) by (bit_vector);
        assert(((va >> 21u64) & 0xffu64) < 256u64) by (bit_vector);
        assert(((va >> 16u64) & 0x1fu64) < 32u64) by (bit_vector);
        assert(((va >> 12u64) & 0x1ffu64) < 512u64) by (bit_vector);
    }
    V3VaIndices {
        pd4: pd4_u64 as u32,
        pd3: pd3_u64 as u32,
        pd2: pd2_u64 as u32,
        pd1: pd1_u64 as u32,
        pd0: pd0_u64 as u32,
        pt_big: pt_big_u64 as u32,
        pt_small: pt_small_u64 as u32,
    }
}

// ---------------------------------------------------------------------------
// Leaf Builders & Containment Proofs
// ---------------------------------------------------------------------------

pub fn v3_vid_leaf_in_slice(slice_base: u64, slice_size: u64, hpte: u64) -> (r: bool)
    ensures
        r == spec_v3_vid_leaf_in_slice(slice_base, slice_size, hpte),
{
    let sl = VramSlice { base: slice_base, size: slice_size };
    if !slice_ok(sl) {
        return false;
    }
    if !v3_entry_valid(hpte) {
        return false;
    }
    match v3_pte_ap(hpte) {
        Some(Ap::Fb) => {}
        _ => return false,
    }
    let pa = v3_addr4k(hpte, true);
    proof {
        assert(slice_size != 0 && (slice_size & 0x1f_ffffu64) == 0 ==> slice_size >= 4096u64) by (bit_vector);
    }
    pa >= slice_base && pa - slice_base <= slice_size - 4096
}

/// Builds a host VER3 VID leaf PTE from a guest VER3 VID leaf PTE, proving that
/// the resulting host physical address stays strictly inside `[slice_base, slice_base + slice_size)`
/// and that compressible kinds are stripped.
pub fn v3_build_vid_leaf(
    slice_base: u64,
    slice_size: u64,
    gpte: u64,
    vol_policy: VolPolicy,
) -> (r: Result<u64, ()>)
    ensures
        match r {
            Ok(hpte) => spec_v3_vid_leaf_in_slice(slice_base, slice_size, hpte)
                && spec_v3_pte_kind(hpte) == (spec_sanitize_kind(spec_v3_pte_kind(gpte)).kind & 0x0fu8),
            Err(()) => true,
        },
{
    let sl = VramSlice { base: slice_base, size: slice_size };
    if !slice_ok(sl) {
        return Err(());
    }
    if !v3_entry_valid(gpte) {
        return Err(());
    }
    match v3_pte_ap(gpte) {
        Some(Ap::Fb) => {}
        _ => return Err(()),
    }
    let gva = v3_addr4k(gpte, true);
    if !range_ok(gva, 4096, slice_size) {
        return Err(());
    }
    let hpa = slice_base + gva;
    if hpa > V3_VID_ADDR_MASK || (hpa & 0xfff) != 0 {
        return Err(());
    }

    let raw_kind = v3_pte_kind(gpte);
    let sk = sanitize_kind(raw_kind).kind;
    let base_bits = match vol_policy {
        VolPolicy::Guest => gpte & 0xffu64,
        VolPolicy::Force1 => (gpte & 0xffu64) | V3_PTE_PCF_UNCACHED_BIT,
        VolPolicy::Force0 => (gpte & 0xffu64) & !V3_PTE_PCF_UNCACHED_BIT,
    };
    proof {
        assert(
            (gpte & 1u64) != 0 && ((gpte >> 1u64) & 3u64) == 0
            ==> (
                ((gpte & 0xffu64) & 1u64) != 0
                && (((gpte & 0xffu64) >> 1u64) & 3u64) == 0
                && ((gpte & 0xffu64) & 0x000f_ffff_ffff_ff00u64) == 0
                && (((gpte & 0xffu64) | 8u64) & 1u64) != 0
                && ((((gpte & 0xffu64) | 8u64) >> 1u64) & 3u64) == 0
                && (((gpte & 0xffu64) | 8u64) & 0x000f_ffff_ffff_ff00u64) == 0
                && (((gpte & 0xffu64) & !8u64) & 1u64) != 0
                && ((((gpte & 0xffu64) & !8u64) >> 1u64) & 3u64) == 0
                && (((gpte & 0xffu64) & !8u64) & 0x000f_ffff_ffff_ff00u64) == 0
            )
        ) by (bit_vector);
        assert(V3_PTE_PCF_UNCACHED_BIT == 8u64) by (bit_vector);
        assert((base_bits & 1u64) != 0);
        assert(((base_bits >> 1u64) & 3u64) == 0);
        assert((base_bits & 0x000f_ffff_ffff_ff00u64) == 0);
        lemma_v3_vid_leaf_bits(base_bits, hpa, sk);
    }
    let k = ((sk as u64) & 0x0fu64) << 8u64;
    let hpte = base_bits | k | hpa;
    Ok(hpte)
}

/// Builds a host VER3 SYS leaf PTE from a guest VER3 SYS leaf PTE and a
/// VFIO-pinned host physical address `hpa`.
pub fn v3_build_sys_leaf(
    gpte: u64,
    hpa: u64,
    hpa_valid: bool,
    vol_policy: VolPolicy,
) -> (r: Result<u64, ()>)
    ensures
        match r {
            Ok(hpte) => v3_bit0(hpte)
                && spec_v3_pte_ap(hpte) == Some(Ap::Sys)
                && spec_v3_addr4k(hpte, false) == hpa
                && spec_v3_pte_kind(hpte) == (spec_sanitize_kind(spec_v3_pte_kind(gpte)).kind & 0x0fu8),
            Err(()) => true,
        },
{
    if !hpa_valid || !v3_entry_valid(gpte) {
        return Err(());
    }
    match v3_pte_ap(gpte) {
        Some(Ap::Sys) => {}
        _ => return Err(()),
    }
    if (hpa & 0xfff) != 0 || hpa > V3_SYS_ADDR_MASK {
        return Err(());
    }
    let raw_kind = v3_pte_kind(gpte);
    let sk = sanitize_kind(raw_kind).kind;
    let base_bits = match vol_policy {
        VolPolicy::Guest => gpte & 0xffu64,
        VolPolicy::Force1 => (gpte & 0xffu64) | V3_PTE_PCF_UNCACHED_BIT,
        VolPolicy::Force0 => (gpte & 0xffu64) & !V3_PTE_PCF_UNCACHED_BIT,
    };
    proof {
        assert(
            (gpte & 1u64) != 0 && (((gpte >> 1u64) & 3u64) == 2u64 || ((gpte >> 1u64) & 3u64) == 3u64)
            ==> (
                ((gpte & 0xffu64) & 1u64) != 0
                && ((((gpte & 0xffu64) >> 1u64) & 3u64) == 2u64 || (((gpte & 0xffu64) >> 1u64) & 3u64) == 3u64)
                && ((gpte & 0xffu64) & 0x000f_ffff_ffff_ff00u64) == 0
                && (((gpte & 0xffu64) | 8u64) & 1u64) != 0
                && (((((gpte & 0xffu64) | 8u64) >> 1u64) & 3u64) == 2u64 || ((((gpte & 0xffu64) | 8u64) >> 1u64) & 3u64) == 3u64)
                && (((gpte & 0xffu64) | 8u64) & 0x000f_ffff_ffff_ff00u64) == 0
                && (((gpte & 0xffu64) & !8u64) & 1u64) != 0
                && (((((gpte & 0xffu64) & !8u64) >> 1u64) & 3u64) == 2u64 || ((((gpte & 0xffu64) & !8u64) >> 1u64) & 3u64) == 3u64)
                && (((gpte & 0xffu64) & !8u64) & 0x000f_ffff_ffff_ff00u64) == 0
            )
        ) by (bit_vector);
        assert(V3_PTE_PCF_UNCACHED_BIT == 8u64) by (bit_vector);
        assert((base_bits & 1u64) != 0);
        assert(((base_bits >> 1u64) & 3u64) == 2u64 || ((base_bits >> 1u64) & 3u64) == 3u64);
        assert((base_bits & 0x000f_ffff_ffff_ff00u64) == 0);
        lemma_v3_sys_leaf_bits(base_bits, hpa, sk);
    }
    let k = ((sk as u64) & 0x0fu64) << 8u64;
    let hpte = base_bits | k | hpa;
    Ok(hpte)
}

/// Synthesizes a 4 KiB VER3 PTE from a large-page VER3 PTE (64 KiB, 2 MiB,
/// or 512 MiB) by adding `sub_4k_idx * 4096` to the base address.
pub fn v3_synth_4k_from_large(large_pte: u64, sub_4k_idx: u64) -> (r: Option<u64>)
    ensures
        r matches Some(hpte) ==> (
            v3_bit0(hpte)
                && spec_v3_pte_ap(hpte) == spec_v3_pte_ap(large_pte)
                && spec_v3_pte_kind(hpte) == spec_v3_pte_kind(large_pte)
                && match spec_v3_pte_ap(large_pte) {
                    Some(Ap::Fb) => spec_v3_addr4k(hpte, true)
                        == spec_v3_addr4k(large_pte, true) + (sub_4k_idx << 12u64),
                    Some(Ap::Sys) => spec_v3_addr4k(hpte, false)
                        == spec_v3_addr4k(large_pte, false) + (sub_4k_idx << 12u64),
                    None => false,
                }
        ),
{
    if !v3_entry_valid(large_pte) {
        return None;
    }
    let is_vid = match v3_pte_ap(large_pte) {
        Some(Ap::Fb) => true,
        Some(Ap::Sys) => false,
        None => return None,
    };
    if sub_4k_idx >= (1u64 << 20) {
        return None;
    }
    let base_pa = v3_addr4k(large_pte, is_vid);
    let delta = sub_4k_idx << 12;
    let max_pa = if is_vid { V3_VID_ADDR_MASK } else { V3_SYS_ADDR_MASK };
    if delta > max_pa || base_pa > max_pa - delta {
        return None;
    }
    let new_pa = base_pa + delta;
    let attr = large_pte & 0x0fffu64;
    let out = attr | new_pa;
    proof {
        assert(((sub_4k_idx << 12u64) & 0xfffu64) == 0) by (bit_vector);
        assert(
            (base_pa & 0xfffu64) == 0 && (delta & 0xfffu64) == 0 && base_pa <= max_pa - delta
            ==> (add(base_pa, delta) & 0xfffu64) == 0
        ) by (bit_vector);
        assert(
            (large_pte & 1u64) != 0 && (new_pa & 0xfffu64) == 0
            ==> (((large_pte & 0x0fffu64) | new_pa) & 1u64) != 0
        ) by (bit_vector);
        assert(
            (new_pa & 0xfffu64) == 0 ==> (
                ((((large_pte & 0x0fffu64) | new_pa) >> 1u64) & 3u64) == ((large_pte >> 1u64) & 3u64)
                && ((((large_pte & 0x0fffu64) | new_pa) >> 8u64) & 0x0fu64) == ((large_pte >> 8u64) & 0x0fu64)
            )
        ) by (bit_vector);
        assert(
            is_vid && (new_pa & 0xfffu64) == 0 && new_pa <= 0x0000_00ff_ffff_f000u64
            ==> (((large_pte & 0x0fffu64) | new_pa) & 0x0000_00ff_ffff_f000u64) == new_pa
        ) by (bit_vector);
        assert(
            !is_vid && (new_pa & 0xfffu64) == 0 && new_pa <= 0x000f_ffff_ffff_f000u64
            ==> (((large_pte & 0x0fffu64) | new_pa) & 0x000f_ffff_ffff_f000u64) == new_pa
        ) by (bit_vector);
    }
    Some(out)
}

/// Builds a VER3 8-byte PDE pointing to a 4 KiB-aligned child directory.
/// Uses `PCF = 0x2` (`VALID_CACHED_ATS_NOT_ALLOWED`) or `0x3` (`UNCACHED_ATS_NOT_ALLOWED`).
pub fn v3_make_pde(ap: Ap, pa: u64, uncached: bool) -> (r: Option<u64>)
    ensures
        r matches Some(pde) ==> (
            !v3_bit0(pde)
                && spec_v3_pde_ap(pde) == Some(ap)
                && spec_v3_addr4k(pde, ap == Ap::Fb) == pa
        ),
{
    if (pa & 0xfff) != 0 {
        return None;
    }
    let max_pa = match ap {
        Ap::Fb => V3_VID_ADDR_MASK,
        Ap::Sys => V3_SYS_ADDR_MASK,
    };
    if pa > max_pa {
        return None;
    }
    let ap_bits: u64 = match ap {
        Ap::Fb => 1u64 << 1,
        Ap::Sys => 2u64 << 1,
    };
    let pcf_bits: u64 = if uncached { 3u64 << 3 } else { 2u64 << 3 };
    let out = ap_bits | pcf_bits | pa;
    proof {
        assert((1u64 << 1u64) == 2u64 && (2u64 << 1u64) == 4u64) by (bit_vector);
        assert((2u64 << 3u64) == 16u64 && (3u64 << 3u64) == 24u64) by (bit_vector);
        assert(
            (pa & 0xfffu64) == 0u64 && pa <= 0x0000_00ff_ffff_f000u64 && (pcf_bits == 16u64 || pcf_bits == 24u64)
            ==> ({
                let o = 2u64 | pcf_bits | pa;
                (o & 1u64) == 0u64 && ((o >> 1u64) & 3u64) == 1u64 && (o & 0x0000_00ff_ffff_f000u64) == pa
            })
        ) by (bit_vector);
        assert(
            (pa & 0xfffu64) == 0u64 && pa <= 0x000f_ffff_ffff_f000u64 && (pcf_bits == 16u64 || pcf_bits == 24u64)
            ==> ({
                let o = 4u64 | pcf_bits | pa;
                (o & 1u64) == 0u64 && ((o >> 1u64) & 3u64) == 2u64 && (o & 0x000f_ffff_ffff_f000u64) == pa
            })
        ) by (bit_vector);
    }
    Some(out)
}

/// Builds a VER3 16-byte Dual PDE (`[lo, hi]`) with small-only (4 KiB PT) pointer
/// in `hi` and invalid big PT in `lo` (matching host mirror convention).
pub fn v3_make_dual_pde_small_only(small_ap: Ap, small_pa: u64, uncached: bool) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some((lo, hi)) ==> (
            lo == 0u64
                && !v3_bit0(hi)
                && spec_v3_pde_ap(hi) == Some(small_ap)
                && spec_v3_addr4k(hi, small_ap == Ap::Fb) == small_pa
        ),
{
    let hi = v3_make_pde(small_ap, small_pa, uncached)?;
    Some((0u64, hi))
}

// ---------------------------------------------------------------------------
// High-Level Decoders, Host PDE Encoders, & Astra C1 Translators
// ---------------------------------------------------------------------------

/// Decoded GMMU VER3 non-leaf PDE target (`PD4`/`PD3`/`PD2`/`PD1`/`PD0.small`/`PD0.big`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V3PdeTarget {
    Invalid,
    Sparse,
    Vid(u64),
    Sys(u64),
}

/// Decoded GMMU VER3 leaf PTE target (strictly refusing `PEER` aperture `ap == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V3LeafTarget {
    Invalid,
    Sparse,
    Vid(u64),
    Sys(u64),
}

/// Decoded GMMU VER3 `PD0` big half entry (discriminating 2 MiB leaf vs 64 KiB PT dir).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V3Pd0BigEntry {
    Invalid,
    Sparse,
    LeafVid(u64),
    LeafSys(u64),
    DirVid(u64),
    DirSys(u64),
}

/// Decode a VER3 non-leaf PDE (`IS_PTE == 0`).
pub fn decode_v3_pde(entry: u64, is_big_pt: bool) -> (r: V3PdeTarget)
    ensures
        v3_bit0(entry) ==> matches!(r, V3PdeTarget::Invalid),
        (r == V3PdeTarget::Sparse) <==> (
            !v3_bit0(entry)
                && spec_v3_pde_ap(entry).is_none()
                && ((entry >> 3u64) & 1u64) != 0u64
        ),
        (r == V3PdeTarget::Invalid) <==> (
            v3_bit0(entry)
                || (spec_v3_pde_ap(entry).is_none() && ((entry >> 3u64) & 1u64) == 0u64)
        ),
        r matches V3PdeTarget::Vid(pa) ==> (
            !v3_bit0(entry)
                && spec_v3_pde_ap(entry) == Some(Ap::Fb)
                && pa == (if is_big_pt { spec_v3_big_addr(entry, true) } else { spec_v3_addr4k(entry, true) })
                && ((!is_big_pt && (pa & 0xfffu64) == 0u64 && pa <= V3_VID_ADDR_MASK)
                    || (is_big_pt && (pa & 0xffu64) == 0u64 && pa <= V3_VID_BIG_MASK))
        ),
        r matches V3PdeTarget::Sys(pa) ==> (
            !v3_bit0(entry)
                && spec_v3_pde_ap(entry) == Some(Ap::Sys)
                && pa == (if is_big_pt { spec_v3_big_addr(entry, false) } else { spec_v3_addr4k(entry, false) })
                && ((!is_big_pt && (pa & 0xfffu64) == 0u64 && pa <= V3_SYS_ADDR_MASK)
                    || (is_big_pt && (pa & 0xffu64) == 0u64 && pa <= V3_SYS_BIG_MASK))
        ),
{
    if v3_entry_valid(entry) {
        return V3PdeTarget::Invalid;
    }
    match v3_pde_ap(entry) {
        None => {
            // PCF bits [5:3]: 1 (SPARSE_ATS_ALLOWED) or 3 (SPARSE_ATS_NOT_ALLOWED)
            if ((entry >> 3) & 1) != 0 {
                V3PdeTarget::Sparse
            } else {
                V3PdeTarget::Invalid
            }
        }
        Some(Ap::Fb) => {
            let pa = if is_big_pt {
                v3_big_addr(entry, true)
            } else {
                v3_addr4k(entry, true)
            };
            V3PdeTarget::Vid(pa)
        }
        Some(Ap::Sys) => {
            let pa = if is_big_pt {
                v3_big_addr(entry, false)
            } else {
                v3_addr4k(entry, false)
            };
            V3PdeTarget::Sys(pa)
        }
    }
}

/// Decode a VER3 leaf PTE (4 KiB / 64 KiB / 2 MiB), always refusing PEER (`ap == 1`).
pub fn decode_v3_leaf(entry: u64) -> (r: V3LeafTarget)
    ensures
        spec_v3_pte_is_sparse(entry) ==> matches!(r, V3LeafTarget::Sparse),
        spec_v3_pte_is_peer(entry) ==> matches!(r, V3LeafTarget::Invalid),
        (v3_bit0(entry) && !matches!(r, V3LeafTarget::Vid(_)) && !matches!(r, V3LeafTarget::Sys(_)))
            ==> (r == V3LeafTarget::Invalid && spec_v3_pte_ap(entry).is_none()),
        r matches V3LeafTarget::Vid(pa) ==> (
            v3_bit0(entry)
                && spec_v3_pte_ap(entry) == Some(Ap::Fb)
                && pa == spec_v3_addr4k(entry, true)
                && (pa & 0xfffu64) == 0u64
                && pa <= V3_VID_ADDR_MASK
        ),
        r matches V3LeafTarget::Sys(pa) ==> (
            v3_bit0(entry)
                && spec_v3_pte_ap(entry) == Some(Ap::Sys)
                && pa == spec_v3_addr4k(entry, false)
                && (pa & 0xfffu64) == 0u64
                && pa <= V3_SYS_ADDR_MASK
        ),
{
    if !v3_entry_valid(entry) {
        if v3_pte_is_sparse(entry) {
            return V3LeafTarget::Sparse;
        }
        return V3LeafTarget::Invalid;
    }
    match v3_pte_ap(entry) {
        Some(Ap::Fb) => V3LeafTarget::Vid(v3_addr4k(entry, true)),
        Some(Ap::Sys) => V3LeafTarget::Sys(v3_addr4k(entry, false)),
        None => V3LeafTarget::Invalid,
    }
}

/// Decode a VER3 `PD0` big half entry, strictly discriminating 2 MiB leaf (`bit 0 == 1`)
/// from 64 KiB `PT_BIG` directory (`bit 0 == 0`).
pub fn decode_v3_pd0_big(entry: u64) -> (r: V3Pd0BigEntry)
    ensures
        v3_bit0(entry) ==> (
            (r matches V3Pd0BigEntry::LeafVid(pa) && spec_v3_pte_ap(entry) == Some(Ap::Fb) && pa == spec_v3_addr4k(entry, true))
            || (r matches V3Pd0BigEntry::LeafSys(pa) && spec_v3_pte_ap(entry) == Some(Ap::Sys) && pa == spec_v3_addr4k(entry, false))
            || (r == V3Pd0BigEntry::Invalid && spec_v3_pte_ap(entry).is_none())
        ),
        !v3_bit0(entry) ==> (
            (r matches V3Pd0BigEntry::DirVid(pa) && spec_v3_pde_ap(entry) == Some(Ap::Fb) && pa == spec_v3_big_addr(entry, true))
            || (r matches V3Pd0BigEntry::DirSys(pa) && spec_v3_pde_ap(entry) == Some(Ap::Sys) && pa == spec_v3_big_addr(entry, false))
            || (r == V3Pd0BigEntry::Sparse && spec_v3_pde_ap(entry).is_none() && ((entry >> 3u64) & 1u64) != 0u64)
            || (r == V3Pd0BigEntry::Invalid && spec_v3_pde_ap(entry).is_none() && ((entry >> 3u64) & 1u64) == 0u64)
        ),
{
    if v3_entry_valid(entry) {
        match decode_v3_leaf(entry) {
            V3LeafTarget::Vid(pa) => V3Pd0BigEntry::LeafVid(pa),
            V3LeafTarget::Sys(pa) => V3Pd0BigEntry::LeafSys(pa),
            V3LeafTarget::Invalid | V3LeafTarget::Sparse => V3Pd0BigEntry::Invalid,
        }
    } else {
        match decode_v3_pde(entry, true) {
            V3PdeTarget::Vid(pa) => V3Pd0BigEntry::DirVid(pa),
            V3PdeTarget::Sys(pa) => V3Pd0BigEntry::DirSys(pa),
            V3PdeTarget::Sparse => V3Pd0BigEntry::Sparse,
            V3PdeTarget::Invalid => V3Pd0BigEntry::Invalid,
        }
    }
}

/// Encode a host VER3 `SYS_COH` (`AP=2`, `PCF=3` uncached ATS-not-allowed) 4 KiB PDE.
/// Returns `0` (invalid) if `child_dma` is misaligned or out of 52-bit range.
pub fn v3_encode_sys_pde4k(child_dma: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        r != 0u64 ==> (
            spec_v3_pde_ap(r) == Some(Ap::Sys)
                && spec_v3_addr4k(r, false) == child_dma
        ),
{
    if (child_dma & 0xfffu64) != 0u64 || child_dma > V3_SYS_ADDR_MASK {
        proof { assert((0u64 & 1u64) == 0u64) by (bit_vector); }
        return 0u64;
    }
    // AP = 2 (SYS_COH -> 0x4), PCF = 3 (UNCACHED_ATS_NOT_ALLOWED -> 0x18)
    let out = 0x1cu64 | child_dma;
    proof {
        assert(
            (child_dma & 0xfffu64) == 0u64 && child_dma <= 0x000f_ffff_ffff_f000u64
            ==> (
                ((0x1cu64 | child_dma) & 1u64) == 0u64
                && (((0x1cu64 | child_dma) >> 1u64) & 3u64) == 2u64
                && ((0x1cu64 | child_dma) & 0x000f_ffff_ffff_f000u64) == child_dma
            )
        ) by (bit_vector);
    }
    out
}

/// Encode a host VER3 `SYS_COH` (`AP=2`, `PCF=3` uncached ATS-not-allowed) 256 B `PT_BIG` PDE.
pub fn v3_encode_sys_pde_big(child_dma: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        r != 0u64 ==> (
            spec_v3_pde_ap(r) == Some(Ap::Sys)
                && spec_v3_big_addr(r, false) == child_dma
        ),
{
    if (child_dma & 0xffu64) != 0u64 || child_dma > V3_SYS_BIG_MASK {
        proof { assert((0u64 & 1u64) == 0u64) by (bit_vector); }
        return 0u64;
    }
    let out = 0x1cu64 | child_dma;
    proof {
        assert(
            (child_dma & 0xffu64) == 0u64 && child_dma <= 0x000f_ffff_ffff_ff00u64
            ==> (
                ((0x1cu64 | child_dma) & 1u64) == 0u64
                && (((0x1cu64 | child_dma) >> 1u64) & 3u64) == 2u64
                && ((0x1cu64 | child_dma) & 0x000f_ffff_ffff_ff00u64) == child_dma
            )
        ) by (bit_vector);
    }
    out
}

/// Encode a host VER3 `VID_MEM` (`AP=1`, `PCF=3` uncached ATS-not-allowed) 4 KiB PDE for BAR1 pool.
pub fn v3_encode_vram_pde4k(vram_pa: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        r != 0u64 ==> (
            spec_v3_pde_ap(r) == Some(Ap::Fb)
                && spec_v3_addr4k(r, true) == vram_pa
        ),
{
    if (vram_pa & 0xfffu64) != 0u64 || vram_pa > V3_VID_ADDR_MASK {
        proof { assert((0u64 & 1u64) == 0u64) by (bit_vector); }
        return 0u64;
    }
    // AP = 1 (VID_MEM -> 0x2), PCF = 3 (UNCACHED_ATS_NOT_ALLOWED -> 0x18)
    let out = 0x1au64 | vram_pa;
    proof {
        assert(
            (vram_pa & 0xfffu64) == 0u64 && vram_pa <= 0x0000_00ff_ffff_f000u64
            ==> (
                ((0x1au64 | vram_pa) & 1u64) == 0u64
                && (((0x1au64 | vram_pa) >> 1u64) & 3u64) == 1u64
                && ((0x1au64 | vram_pa) & 0x0000_00ff_ffff_f000u64) == vram_pa
            )
        ) by (bit_vector);
    }
    out
}

/// Encode a host VER3 `VID_MEM` (`AP=1`, `PCF=3` uncached ATS-not-allowed) 256 B `PT_BIG` PDE for BAR1 pool.
pub fn v3_encode_vram_pde_big(vram_pa: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        r != 0u64 ==> (
            spec_v3_pde_ap(r) == Some(Ap::Fb)
                && spec_v3_big_addr(r, true) == vram_pa
        ),
{
    if (vram_pa & 0xffu64) != 0u64 || vram_pa > V3_VID_BIG_MASK {
        proof { assert((0u64 & 1u64) == 0u64) by (bit_vector); }
        return 0u64;
    }
    let out = 0x1au64 | vram_pa;
    proof {
        assert(
            (vram_pa & 0xffu64) == 0u64 && vram_pa <= 0x0000_00ff_ffff_ff00u64
            ==> (
                ((0x1au64 | vram_pa) & 1u64) == 0u64
                && (((0x1au64 | vram_pa) >> 1u64) & 3u64) == 1u64
                && ((0x1au64 | vram_pa) & 0x0000_00ff_ffff_ff00u64) == vram_pa
            )
        ) by (bit_vector);
    }
    out
}

/// Builds a host VER3 VID leaf PTE (`4 KiB`, `64 KiB`, or `2 MiB`) inside `sl`,
/// proving full `[gva, gva + leaf_bytes)` slice containment, alignment,
/// uncompressed `KIND` sanitization, and `force_ro ==> READ_ONLY (PCF bit 2 = bit 5)`.
pub fn v3_build_vid_leaf_aligned(
    sl: VramSlice,
    gpte: u64,
    leaf_bytes: u64,
    force_ro: bool,
    vol_policy: VolPolicy,
) -> (r: Option<u64>)
    ensures
        !spec_leaf_size_ok(leaf_bytes) ==> r.is_none(),
        r matches Some(hpte) ==> (
            spec_v3_vid_leaf_in_slice_sized(sl.base, sl.size, hpte, leaf_bytes)
                && spec_v3_addr4k(hpte, true) == sl.base + spec_v3_addr4k(gpte, true)
                && is_uncompressed_kind(spec_v3_pte_kind(hpte))
                && (force_ro ==> (hpte & V3_PTE_PCF_RO_BIT) != 0u64)
        ),
{
    if leaf_bytes != PAGE_4K && leaf_bytes != PAGE_64K && leaf_bytes != WIN_2M {
        return None;
    }
    if !slice_ok(sl) || !v3_entry_valid(gpte) {
        return None;
    }
    match v3_pte_ap(gpte) {
        Some(Ap::Fb) => {}
        _ => return None,
    }
    let gva = v3_addr4k(gpte, true);
    let align_mask = match leaf_bytes.checked_sub(1) {
        Some(m) => m,
        None => return None,
    };
    if (gva & align_mask) != 0 {
        return None;
    }
    if !range_ok(gva, leaf_bytes, sl.size) {
        return None;
    }
    let hpa = sl.base + gva;
    if hpa > V3_VID_ADDR_MASK || (hpa & align_mask) != 0 {
        return None;
    }
    let sk = sanitize_kind(v3_pte_kind(gpte)).kind;
    let ro_bit: u64 = if force_ro { V3_PTE_PCF_RO_BIT } else { 0u64 };
    let base_bits = match vol_policy {
        VolPolicy::Guest => (gpte & 0xffu64) | ro_bit,
        VolPolicy::Force1 => (gpte & 0xffu64) | V3_PTE_PCF_UNCACHED_BIT | ro_bit,
        VolPolicy::Force0 => ((gpte & 0xffu64) & !V3_PTE_PCF_UNCACHED_BIT) | ro_bit,
    };
    proof {
        assert(V3_PTE_PCF_UNCACHED_BIT == 8u64 && V3_PTE_PCF_RO_BIT == 0x20u64) by (bit_vector);
        assert((hpa & 0xfffu64) == 0u64) by (bit_vector)
            requires
                (leaf_bytes == 0x1000u64 || leaf_bytes == 0x10000u64 || leaf_bytes == 0x200000u64),
                align_mask == sub(leaf_bytes, 1u64),
                (hpa & align_mask) == 0u64;
        assert(
            (gpte & 1u64) != 0u64
                && ((gpte >> 1u64) & 3u64) == 0u64
                && (ro_bit == 0u64 || ro_bit == 0x20u64)
            ==> (
                (((gpte & 0xffu64) | ro_bit) & 1u64) != 0u64
                && ((((gpte & 0xffu64) | ro_bit) >> 1u64) & 3u64) == 0u64
                && (((gpte & 0xffu64) | ro_bit) & 0x000f_ffff_ffff_ff00u64) == 0u64
                && ((((gpte & 0xffu64) | 8u64) | ro_bit) & 1u64) != 0u64
                && (((((gpte & 0xffu64) | 8u64) | ro_bit) >> 1u64) & 3u64) == 0u64
                && ((((gpte & 0xffu64) | 8u64) | ro_bit) & 0x000f_ffff_ffff_ff00u64) == 0u64
                && ((((gpte & 0xffu64) & !8u64) | ro_bit) & 1u64) != 0u64
                && (((((gpte & 0xffu64) & !8u64) | ro_bit) >> 1u64) & 3u64) == 0u64
                && ((((gpte & 0xffu64) & !8u64) | ro_bit) & 0x000f_ffff_ffff_ff00u64) == 0u64
            )
        ) by (bit_vector);
        lemma_v3_vid_leaf_bits(base_bits, hpa, sk);
        assert(sk <= 6u8);
        assert((sk & 0x0fu8) == sk) by (bit_vector) requires sk <= 6u8;
        assert(
            (ro_bit == 0x20u64) ==> (
                (((gpte & 0xffu64) | ro_bit) & 0x20u64) != 0u64
                && ((((gpte & 0xffu64) | 8u64) | ro_bit) & 0x20u64) != 0u64
                && ((((gpte & 0xffu64) & !8u64) | ro_bit) & 0x20u64) != 0u64
            )
        ) by (bit_vector);
        assert(
            (ro_bit == 0x20u64) ==> (((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hpa) & 0x20u64) != 0u64)
        ) by (bit_vector)
            requires
                (ro_bit == 0x20u64) ==> (base_bits & 0x20u64) != 0u64;
    }
    let k = ((sk as u64) & 0x0fu64) << 8u64;
    Some(base_bits | k | hpa)
}

/// Sanitize a guest VER3 `SYS_MEM` leaf (`SYS_COH` or `SYS_NCOH`) targeting
/// IOMMU-mapped host DMA address `hdma`.
///
/// Proves:
/// - Accepts only valid `SYS_COH (2)` or `SYS_NCOH (3)` leaves (PEER refused).
/// - Requires `leaf_bytes ∈ {4K, 64K, 2M}`, `hdma` aligned to `leaf_bytes`, and
///   `hdma <= V3_SYS_ADDR_MASK`.
/// - ALWAYS clears `PRIV` (`V3_PTE_PCF_PRIV_BIT`, bit 4) and sanitizes `KIND`.
pub fn v3_build_sys_leaf_sanitized(
    gpte: u64,
    hdma: u64,
    leaf_bytes: u64,
) -> (r: Option<u64>)
    ensures
        !spec_leaf_size_ok(leaf_bytes) ==> r.is_none(),
        r matches Some(hpte) ==> (
            spec_leaf_size_ok(leaf_bytes)
                && v3_bit0(hpte)
                && spec_v3_pte_ap(hpte) == Some(Ap::Sys)
                && (hpte & V3_PTE_PCF_PRIV_BIT) == 0u64
                && spec_v3_addr4k(hpte, false) == hdma
                && is_uncompressed_kind(spec_v3_pte_kind(hpte))
        ),
{
    if leaf_bytes != PAGE_4K && leaf_bytes != PAGE_64K && leaf_bytes != WIN_2M {
        return None;
    }
    if !v3_entry_valid(gpte) {
        return None;
    }
    match v3_pte_ap(gpte) {
        Some(Ap::Sys) => {}
        _ => return None,
    }
    let align_mask = match leaf_bytes.checked_sub(1) {
        Some(m) => m,
        None => return None,
    };
    if (hdma & align_mask) != 0 || hdma > V3_SYS_ADDR_MASK {
        return None;
    }
    let sk = sanitize_kind(v3_pte_kind(gpte)).kind;
    // Preserve VALID, AP, UNCACHED, RO, NO_ATOMIC, ACD; unconditionally clear PRIV (bit 4)!
    let base_bits = (gpte & 0xffu64) & !V3_PTE_PCF_PRIV_BIT;
    proof {
        assert(V3_PTE_PCF_PRIV_BIT == 0x10u64) by (bit_vector);
        assert((hdma & 0xfffu64) == 0u64) by (bit_vector)
            requires
                (leaf_bytes == 0x1000u64 || leaf_bytes == 0x10000u64 || leaf_bytes == 0x200000u64),
                align_mask == sub(leaf_bytes, 1u64),
                (hdma & align_mask) == 0u64;
        assert(
            (gpte & 1u64) != 0u64
                && (((gpte >> 1u64) & 3u64) == 2u64 || ((gpte >> 1u64) & 3u64) == 3u64)
            ==> (
                (((gpte & 0xffu64) & !0x10u64) & 1u64) != 0u64
                && (((((gpte & 0xffu64) & !0x10u64) >> 1u64) & 3u64) == 2u64
                    || ((((gpte & 0xffu64) & !0x10u64) >> 1u64) & 3u64) == 3u64)
                && (((gpte & 0xffu64) & !0x10u64) & 0x000f_ffff_ffff_ff00u64) == 0u64
                && (((gpte & 0xffu64) & !0x10u64) & 0x10u64) == 0u64
            )
        ) by (bit_vector);
        lemma_v3_sys_leaf_bits(base_bits, hdma, sk);
        assert(sk <= 6u8);
        assert((sk & 0x0fu8) == sk) by (bit_vector) requires sk <= 6u8;
        assert(
            (base_bits & 0x10u64) == 0u64 && (hdma & 0xfffu64) == 0u64
            ==> (((base_bits | (((sk as u64) & 0x0fu64) << 8u64) | hdma) & 0x10u64) == 0u64)
        ) by (bit_vector);
    }
    let k = ((sk as u64) & 0x0fu64) << 8u64;
    Some(base_bits | k | hdma)
}

/// **Astra C1 (BAR1 EPT — GMMU VER3) Theorem**: Translate a single guest VER3 VID
/// leaf (`4 KiB`, `64 KiB`, or `2 MiB`) for physical BAR1 VRAM-PT mirroring.
///
/// Proves:
/// - If `[gpa, gpa + leaf_bytes)` overlaps ANY active channel `inst_base`, ALWAYS returns `0`.
/// - Never emits a `SYS_MEM` or `PEER` leaf into physical BAR1.
/// - Every non-zero returned leaf is strictly contained in `sl` with uncompressed `KIND`.
pub fn v3_translate_bar1_vid_leaf(
    sl: VramSlice,
    gpte: u64,
    leaf_bytes: u64,
    insts: &[u64],
    inst_cnt: usize,
) -> (hpte: u64)
    requires
        inst_cnt <= insts@.len(),
    ensures
        hpte != 0u64 ==> (
            spec_v3_vid_leaf_in_slice_sized(sl.base, sl.size, hpte, leaf_bytes)
                && !spec_overlaps_any_inst(spec_v3_addr4k(gpte, true), leaf_bytes, insts@, inst_cnt as int)
        ),
        (v3_bit0(gpte)
            && spec_v3_pte_ap(gpte) == Some(Ap::Fb)
            && spec_overlaps_any_inst(spec_v3_addr4k(gpte, true), leaf_bytes, insts@, inst_cnt as int))
            ==> hpte == 0u64,
{
    if !v3_entry_valid(gpte) || ((gpte >> 1) & 3) != 0 {
        return 0;
    }
    let gpa = v3_addr4k(gpte, true);
    if overlaps_any_inst(gpa, leaf_bytes, insts, inst_cnt) {
        return 0;
    }
    match v3_build_vid_leaf_aligned(sl, gpte, leaf_bytes, false, VolPolicy::Guest) {
        Some(nv) => nv,
        None => 0,
    }
}

/// **Astra C1 (VAS — GMMU VER3) Theorem**: Translate a single guest VER3 VID
/// leaf (`4 KiB`, `64 KiB`, or `2 MiB`) for a channel VAS mirror.
///
/// Proves:
/// - If `[gpa, gpa + leaf_bytes)` overlaps ANY active channel `inst_base`, the
///   emitted host leaf ALWAYS has `READ_ONLY` (`V3_PTE_PCF_RO_BIT`, bit 5) set!
pub fn v3_translate_vas_vid_leaf(
    sl: VramSlice,
    gpte: u64,
    leaf_bytes: u64,
    insts: &[u64],
    inst_cnt: usize,
) -> (hpte: u64)
    requires
        inst_cnt <= insts@.len(),
    ensures
        hpte != 0u64 ==> spec_v3_vid_leaf_in_slice_sized(sl.base, sl.size, hpte, leaf_bytes),
        (hpte != 0u64
            && spec_overlaps_any_inst(spec_v3_addr4k(gpte, true), leaf_bytes, insts@, inst_cnt as int))
            ==> (hpte & V3_PTE_PCF_RO_BIT) != 0u64,
{
    if !v3_entry_valid(gpte) || ((gpte >> 1) & 3) != 0 {
        return 0;
    }
    let gpa = v3_addr4k(gpte, true);
    let force_ro = overlaps_any_inst(gpa, leaf_bytes, insts, inst_cnt);
    match v3_build_vid_leaf_aligned(sl, gpte, leaf_bytes, force_ro, VolPolicy::Guest) {
        Some(nv) => nv,
        None => 0,
    }
}

} // verus!
