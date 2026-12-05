//! GMMU VER2 page-table entry decoders and 4 KiB leaf synthesis.
//!
//! Provenance: base decoders copied from `open-iov-lab/rust-core/vgsp-core/src/gmmu.rs`
//! (commit `0eb349c`), extended with `pte_is_sparse`, `pte_is_peer`, `pte_kind`,
//! and `synth_4k_from_large` for the VRAM-only mirror engine.
//!
//! C: `gmmu_v2_pde_ap`, `gmmu_v2_pte_ap`, `gmmu_v2_addr_4k`,
//! `gmmu_v2_dual_pde_big_addr` (bar1_mmu.c:92-131). `gsp_phys_verbatim.c`
//! carries byte-identical copies (`verbatim_*`).
#![allow(missing_docs)]

use vstd::prelude::*;

verus! {

/// Where an entry points: the guest's emulated vidmem (the per-mdev
/// `bars[1].vaddr` buffer) or guest system memory (a guest physical address).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ap {
    /// Emulated vidmem (`BAR1_AP_FB`).
    Fb,
    /// Guest system memory (`BAR1_AP_SYS`).
    Sys,
}

/// Largest address the VID decoder can return: 25 bits << 12.
pub const VID_ADDR_MAX: u64 = 0x1f_ffff_f000;
/// Largest address the SYS decoder can return: 46 bits << 12 = 2^58 - 4096.
pub const SYS_ADDR_MAX: u64 = 0x03ff_ffff_ffff_f000;
/// Largest VID 64 KiB-table address: 29 bits << 8.
pub const VID_BIG_MAX: u64 = 0x1f_ffff_ff00;
/// Largest SYS 64 KiB-table address: 50 bits << 8 = 2^58 - 256.
pub const SYS_BIG_MAX: u64 = 0x3ff_ffff_ffff_ff00;

pub open spec fn bit0(e: u64) -> bool {
    e & 1u64 != 0
}

pub open spec fn ap_bits(e: u64) -> u64 {
    (e >> 1u64) & 3u64
}

/// PDE aperture: 1 = VID, 2/3 = SYS, 0 = invalid.
pub open spec fn spec_pde_ap(e: u64) -> Option<Ap> {
    let a = ap_bits(e);
    if a == 1 { Some(Ap::Fb) } else if a == 2 || a == 3 { Some(Ap::Sys) } else { None }
}

/// PTE aperture: 0 = VID, 2/3 = SYS, 1 = PEER (refused).
pub open spec fn spec_pte_ap(e: u64) -> Option<Ap> {
    let a = ap_bits(e);
    if a == 0 { Some(Ap::Fb) } else if a == 2 || a == 3 { Some(Ap::Sys) } else { None }
}

pub open spec fn spec_addr4k(e: u64, vid: bool) -> u64 {
    if vid {
        ((e >> 8u64) & 0x01ff_ffffu64) << 12u64
    } else {
        ((e >> 8u64) & 0x3fff_ffff_ffffu64) << 12u64
    }
}

pub open spec fn spec_big_addr(e: u64, vid: bool) -> u64 {
    if vid {
        ((e >> 4u64) & 0x1fff_ffffu64) << 8u64
    } else {
        ((e >> 4u64) & 0x3_ffff_ffff_ffffu64) << 8u64
    }
}

pub open spec fn is_fb(a: Ap) -> bool {
    a == Ap::Fb
}

/// `e & 1`.
pub fn entry_valid(e: u64) -> (r: bool)
    ensures
        r == bit0(e),
{
    e & 1 != 0
}

/// `gmmu_v2_pde_ap`.
pub fn pde_ap(e: u64) -> (r: Option<Ap>)
    ensures
        r == spec_pde_ap(e),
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

/// `gmmu_v2_pte_ap`.
pub fn pte_ap(e: u64) -> (r: Option<Ap>)
    ensures
        r == spec_pte_ap(e),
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

/// `ap == BAR1_AP_FB`.
pub fn ap_is_fb(a: Ap) -> (r: bool)
    ensures
        r == is_fb(a),
{
    match a {
        Ap::Fb => true,
        Ap::Sys => false,
    }
}

/// `gmmu_v2_addr_4k`. Always 4 KiB aligned; below 2^37 for VID and below
/// 2^58 for SYS, whatever the 64 entry bits are.
pub fn addr4k(e: u64, vid: bool) -> (r: u64)
    ensures
        r == spec_addr4k(e, vid),
        vid ==> r <= VID_ADDR_MAX,
        r <= SYS_ADDR_MAX,
        r & 0xfffu64 == 0,
{
    proof { lemma_addr4k(e, vid); }
    if vid {
        ((e >> 8) & 0x01ff_ffff) << 12
    } else {
        ((e >> 8) & 0x3fff_ffff_ffff) << 12
    }
}

/// `gmmu_v2_dual_pde_big_addr`: 256-byte aligned 64 KiB page table.
pub fn big_addr(e: u64, vid: bool) -> (r: u64)
    ensures
        r == spec_big_addr(e, vid),
        vid ==> r <= VID_BIG_MAX,
        r <= SYS_BIG_MAX,
        r & 0xffu64 == 0,
{
    proof { lemma_big_addr(e, vid); }
    if vid {
        ((e >> 4) & 0x1fff_ffff) << 8
    } else {
        ((e >> 4) & 0x3_ffff_ffff_ffff) << 8
    }
}

/// Decoder range and alignment facts (Lean: `addr4k_vid_lt`,
/// `addr4k_sys_lt`, `addr4k_aligned`).
pub proof fn lemma_addr4k(e: u64, vid: bool)
    ensures
        vid ==> spec_addr4k(e, vid) <= VID_ADDR_MAX,
        spec_addr4k(e, vid) <= SYS_ADDR_MAX,
        spec_addr4k(e, vid) & 0xfffu64 == 0,
{
    assert(((e >> 8u64) & 0x01ff_ffffu64) << 12u64 <= 0x1f_ffff_f000u64) by (bit_vector);
    assert(((e >> 8u64) & 0x3fff_ffff_ffffu64) << 12u64 <= 0x03ff_ffff_ffff_f000u64) by (bit_vector);
    assert((((e >> 8u64) & 0x01ff_ffffu64) << 12u64) & 0xfffu64 == 0) by (bit_vector);
    assert((((e >> 8u64) & 0x3fff_ffff_ffffu64) << 12u64) & 0xfffu64 == 0) by (bit_vector);
}

/// Lean: `bigAddr_vid_lt`. 64 KiB tables are 256-byte aligned.
pub proof fn lemma_big_addr(e: u64, vid: bool)
    ensures
        vid ==> spec_big_addr(e, vid) <= VID_BIG_MAX,
        spec_big_addr(e, vid) <= SYS_BIG_MAX,
        spec_big_addr(e, vid) & 0xffu64 == 0,
{
    assert((((e >> 4u64) & 0x1fff_ffffu64) << 8u64) & 0xffu64 == 0) by (bit_vector);
    assert((((e >> 4u64) & 0x3_ffff_ffff_ffffu64) << 8u64) & 0xffu64 == 0) by (bit_vector);
    assert(((e >> 4u64) & 0x1fff_ffffu64) << 8u64 <= 0x1f_ffff_ff00u64) by (bit_vector);
    assert(((e >> 4u64) & 0x3_ffff_ffff_ffffu64) << 8u64 <= 0x3ff_ffff_ffff_ff00u64) by (bit_vector);
}

/// The decoder ceilings as plain powers of two (Lean `addr4k_vid_lt`,
/// `addr4k_sys_lt`), so a wrong named constant can't weaken them.
pub proof fn lemma_decoder_pow2(e: u64)
    ensures
        (spec_addr4k(e, true) as int) < 0x20_0000_0000int, // 2^37
        (spec_addr4k(e, false) as int) < 0x400_0000_0000_0000int, // 2^58
        (spec_big_addr(e, true) as int) < 0x20_0000_0000int,
        (spec_big_addr(e, false) as int) < 0x400_0000_0000_0000int,
{
    lemma_addr4k(e, true);
    lemma_addr4k(e, false);
    lemma_big_addr(e, true);
    lemma_big_addr(e, false);
}

/// `x & m <= m`, used for every table index.
pub proof fn lemma_and_le(x: u64, m: u64)
    ensures
        x & m <= m,
{
    assert(x & m <= m) by (bit_vector);
}

/// GMMU VER2 sparse PTE bit (`VOL = 1` while `VALID = 0`).
pub const PTE_SPARSE: u64 = 0x8;
/// Mask covering `ADDRESS_VID` bits `[32:8]`.
pub const PTE_VID_ADDR_FIELD: u64 = 0x01ff_ffffu64 << 8;
/// Mask covering `ADDRESS_SYS` bits `[53:8]`.
pub const PTE_SYS_ADDR_FIELD: u64 = 0x3fff_ffff_ffffu64 << 8;

/// Spec: entry is an explicit sparse PTE (`VALID == 0 && VOL == 1`).
pub open spec fn spec_pte_is_sparse(e: u64) -> bool {
    !bit0(e) && (e & PTE_SPARSE) != 0
}

/// Spec: entry is a valid PEER PTE (`VALID == 1 && aperture == 1`).
pub open spec fn spec_pte_is_peer(e: u64) -> bool {
    bit0(e) && ap_bits(e) == 1
}

/// Spec: raw 8-bit `KIND` field `[63:56]` of a GMMU VER2 PTE.
pub open spec fn spec_pte_kind(e: u64) -> u8 {
    ((e >> 56u64) & 0xffu64) as u8
}

/// Returns `true` iff `e` is an explicit sparse PTE (`VALID == 0 && VOL == 1`).
pub fn pte_is_sparse(e: u64) -> (r: bool)
    ensures
        r == spec_pte_is_sparse(e),
{
    (e & 1) == 0 && (e & PTE_SPARSE) != 0
}

/// Returns `true` iff `e` is a valid PEER-aperture PTE (always refused by mirror).
pub fn pte_is_peer(e: u64) -> (r: bool)
    ensures
        r == spec_pte_is_peer(e),
{
    (e & 1) != 0 && ((e >> 1) & 3) == 1
}

/// Extracts the raw 8-bit `KIND` field `[63:56]` from a PTE.
pub fn pte_kind(e: u64) -> (r: u8)
    ensures
        r == spec_pte_kind(e),
{
    ((e >> 56) & 0xff) as u8
}

/// Synthesizes a 4 KiB guest PTE for 4 KiB sub-page `sub_4k` inside a valid
/// 64 KiB (`sub_4k < 16`) or 2 MiB (`sub_4k < 512`) guest leaf PTE.
///
/// Preserves aperture, flags, and kind; replaces the 4 KiB page frame with
/// `base_frame + sub_4k` (refusing if the sum would overflow the aperture's
/// address field width: 25 bits for VID, 46 bits for SYS).
pub fn synth_4k_from_large(large_pte: u64, sub_4k: u64) -> (r: Option<u64>)
    requires
        sub_4k < 512,
    ensures
        match r {
            None => !bit0(large_pte)
                || spec_pte_ap(large_pte).is_none()
                || (match spec_pte_ap(large_pte) {
                    Some(Ap::Fb) => ((large_pte >> 8u64) & 0x01ff_ffffu64) + sub_4k > 0x01ff_ffffu64,
                    Some(Ap::Sys) => ((large_pte >> 8u64) & 0x3fff_ffff_ffffu64) + sub_4k > 0x3fff_ffff_ffffu64,
                    None => true,
                }),
            Some(out) => bit0(out)
                && spec_pte_ap(out) == spec_pte_ap(large_pte)
                && spec_pte_kind(out) == spec_pte_kind(large_pte)
                && (out & 0x7fu64) == (large_pte & 0x7fu64)
                && match spec_pte_ap(large_pte) {
                    Some(ap) => spec_addr4k(out, is_fb(ap))
                        == (spec_addr4k(large_pte, is_fb(ap)) + sub_4k * 4096u64) as u64,
                    None => false,
                },
        },
{
    if !entry_valid(large_pte) {
        return None;
    }
    let ap = match pte_ap(large_pte) {
        Some(a) => a,
        None => return None,
    };
    let vid = ap_is_fb(ap);
    if vid {
        let frame = (large_pte >> 8) & 0x01ff_ffff;
        if frame > 0x01ff_ffff - sub_4k {
            return None;
        }
        let new_frame = frame + sub_4k;
        let out = (large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8);
        proof {
            lemma_synth_vid_bits(large_pte, new_frame, frame, sub_4k);
        }
        Some(out)
    } else {
        let frame = (large_pte >> 8) & 0x3fff_ffff_ffff;
        if frame > 0x3fff_ffff_ffff - sub_4k {
            return None;
        }
        let new_frame = frame + sub_4k;
        let out = (large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8);
        proof {
            lemma_synth_sys_bits(large_pte, new_frame, frame, sub_4k);
        }
        Some(out)
    }
}

proof fn lemma_synth_vid_bits(large_pte: u64, new_frame: u64, frame: u64, sub_4k: u64)
    requires
        bit0(large_pte),
        ap_bits(large_pte) == 0,
        frame == ((large_pte >> 8u64) & 0x01ff_ffffu64),
        sub_4k < 512,
        frame <= 0x01ff_ffffu64 - sub_4k,
        new_frame == frame + sub_4k,
    ensures
        ({
            let out = (large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64);
            bit0(out)
                && ap_bits(out) == 0
                && spec_pte_kind(out) == spec_pte_kind(large_pte)
                && (out & 0x7fu64) == (large_pte & 0x7fu64)
                && spec_addr4k(out, true) == (spec_addr4k(large_pte, true) + sub_4k * 4096u64) as u64
        }),
{
    let out = (large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64);
    assert(new_frame <= 0x01ff_ffffu64);
    assert(
        (((large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64)) & 0x7fu64)
            == (large_pte & 0x7fu64)
    ) by (bit_vector);
    assert(
        ((((large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64)) & 1u64) != 0)
            && (((((large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64)) >> 1u64) & 3u64) == 0)
    ) by (bit_vector)
        requires
            (large_pte & 1u64) != 0,
            ((large_pte >> 1u64) & 3u64) == 0;
    assert(
        ((((large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64)) >> 56u64) & 0xffu64)
            == ((large_pte >> 56u64) & 0xffu64)
    ) by (bit_vector)
        requires
            new_frame <= 0x01ff_ffffu64;
    assert(
        ((((large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64)) >> 8u64) & 0x01ff_ffffu64)
            == new_frame
    ) by (bit_vector)
        requires
            new_frame <= 0x01ff_ffffu64;
    assert((new_frame << 12u64) == ((frame << 12u64) + (sub_4k << 12u64))) by (bit_vector)
        requires
            frame <= 0x01ff_ffffu64,
            sub_4k < 512u64,
            frame <= 0x01ff_ffffu64 - sub_4k,
            new_frame == frame + sub_4k;
    assert((sub_4k << 12u64) == sub_4k * 4096u64) by (bit_vector)
        requires
            sub_4k < 512u64;
    assert(out == ((large_pte & !PTE_VID_ADDR_FIELD) | (new_frame << 8u64)));
}

proof fn lemma_synth_sys_bits(large_pte: u64, new_frame: u64, frame: u64, sub_4k: u64)
    requires
        bit0(large_pte),
        ap_bits(large_pte) == 2 || ap_bits(large_pte) == 3,
        frame == ((large_pte >> 8u64) & 0x3fff_ffff_ffffu64),
        sub_4k < 512,
        frame <= 0x3fff_ffff_ffffu64 - sub_4k,
        new_frame == frame + sub_4k,
    ensures
        ({
            let out = (large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64);
            bit0(out)
                && ap_bits(out) == ap_bits(large_pte)
                && spec_pte_kind(out) == spec_pte_kind(large_pte)
                && (out & 0x7fu64) == (large_pte & 0x7fu64)
                && spec_addr4k(out, false) == (spec_addr4k(large_pte, false) + sub_4k * 4096u64) as u64
        }),
{
    let out = (large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64);
    assert(new_frame <= 0x3fff_ffff_ffffu64);
    assert(
        (((large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64)) & 0x7fu64)
            == (large_pte & 0x7fu64)
    ) by (bit_vector);
    assert(
        ((((large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64)) & 1u64) != 0)
            && (((((large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64)) >> 1u64) & 3u64)
                == ((large_pte >> 1u64) & 3u64))
    ) by (bit_vector)
        requires
            (large_pte & 1u64) != 0;
    assert(
        ((((large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64)) >> 56u64) & 0xffu64)
            == ((large_pte >> 56u64) & 0xffu64)
    ) by (bit_vector)
        requires
            new_frame <= 0x3fff_ffff_ffffu64;
    assert(
        ((((large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64)) >> 8u64) & 0x3fff_ffff_ffffu64)
            == new_frame
    ) by (bit_vector)
        requires
            new_frame <= 0x3fff_ffff_ffffu64;
    assert((new_frame << 12u64) == ((frame << 12u64) + (sub_4k << 12u64))) by (bit_vector)
        requires
            frame <= 0x3fff_ffff_ffffu64,
            sub_4k < 512u64,
            frame <= 0x3fff_ffff_ffffu64 - sub_4k,
            new_frame == frame + sub_4k;
    assert((sub_4k << 12u64) == sub_4k * 4096u64) by (bit_vector)
        requires
            sub_4k < 512u64;
    assert(out == ((large_pte & !PTE_SYS_ADDR_FIELD) | (new_frame << 8u64)));
}

} // verus!
