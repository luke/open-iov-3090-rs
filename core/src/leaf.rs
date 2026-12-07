//! Host GMMU VER2 leaf PTE constructors and slice-isolation guards (SPEC I1).
//!
//! Provenance: VID leaf constructor and Council S4 helpers ported from
//! `open-iov-lab/trees/rvv-f2280e4.tgz` (`kernel/vgsp_vidleaf.h`), extended
//! with 64 KiB VID leaf construction and pinned-page SYS leaf construction.
//!
//! Every host leaf installed in VM `g`'s mirror comes from [`build_vid_leaf`],
//! [`build_vid_leaf_64k`], or [`build_sys_leaf`]:
//! * VID leaves are relocated to `sl.base + off` after checking the whole page
//!   fits inside `[sl.base, sl.base + sl.size)` with `spec_slice_ok(sl)`.
//! * SYS leaves bind a host-pinned [`PinnedSysPage`] whose `owner` matches the
//!   expected `(VmId, Generation)`, force `APERTURE = SYS_COH (2)` and `VOL = 1`.
//! * Guest bits reach ONLY `PRIV|RO` (`0x60`), `VOL` (per [`VolPolicy`] on VID
//!   only), and the sanitized uncompressed `KIND` (`0x00..=0x06`). Never PEER.
#![allow(missing_docs)]
#![allow(clippy::cast_lossless)]

#[allow(clippy::wildcard_imports)]
use crate::gmmu::*;
#[allow(clippy::wildcard_imports)]
use crate::kind::*;
#[allow(clippy::wildcard_imports)]
use crate::types::*;
use vstd::prelude::*;

verus! {

/// GMMU VER2 PTE VALID bit (`bit 0`).
pub const PTE_VALID: u64 = 0x1;
/// GMMU VER2 PTE APERTURE field mask (`bits [2:1]`: 0=VID, 1=PEER, 2=SYS_COH, 3=SYS_NCOH).
pub const PTE_AP_MASK: u64 = 0x6;
/// GMMU VER2 PTE VIDEO aperture (`0 << 1`).
pub const PTE_AP_VIDEO: u64 = 0x0;
/// GMMU VER2 PTE SYS_COH aperture (`2 << 1`).
pub const PTE_AP_SYS_COH: u64 = 0x4;
/// GMMU VER2 PTE VOL bit (`bit 3`).
pub const PTE_VOL: u64 = 0x8;
/// Guest-controllable low flag bits: `PRIVILEGE (bit 5) | READ_ONLY (bit 6)`.
pub const PTE_GUEST_BITS: u64 = 0x60;
/// 25-bit 4 KiB frame mask for `ADDRESS_VID` (`bits [32:8]`).
pub const PTE_VID_ADDR_MASK: u64 = 0x01ff_ffff;
/// 46-bit 4 KiB frame mask for `ADDRESS_SYS` (`bits [53:8]`).
pub const PTE_SYS_ADDR_MASK: u64 = 0x3fff_ffff_ffff;
/// Bit shift of the 4 KiB page frame field in a GMMU VER2 PTE.
pub const PTE_ADDR_SHIFT: u64 = 8;
/// Bit shift of the 8-bit `KIND` field in a GMMU VER2 PTE.
pub const PTE_KIND_SHIFT: u64 = 56;

/// Exact bitmask of bits a host VID leaf constructed here may ever carry.
///
/// Clears APERTURE (`0 = VIDEO`), ENCRYPTED, ATOMIC_DISABLE, COMPTAGLINE, and
/// all reserved bits `[55:33]`.
pub const VID_PTE_ALLOWED: u64 = PTE_VALID
    | PTE_VOL
    | PTE_GUEST_BITS
    | (PTE_VID_ADDR_MASK << PTE_ADDR_SHIFT)
    | (0xffu64 << PTE_KIND_SHIFT);

/// Exact bitmask of bits a host SYS_COH leaf constructed here may ever carry.
///
/// Restricts APERTURE to `SYS_COH (2)`, clears ENCRYPTED, ATOMIC_DISABLE, and
/// reserved bits `[55:54]`.
pub const SYS_PTE_ALLOWED: u64 = PTE_VALID
    | PTE_AP_SYS_COH
    | PTE_VOL
    | PTE_GUEST_BITS
    | (PTE_SYS_ADDR_MASK << PTE_ADDR_SHIFT)
    | (0xffu64 << PTE_KIND_SHIFT);

/// Policy controlling the `VOL` bit on constructed host VID leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolPolicy {
    /// Preserve the guest PTE's `VOL` bit.
    Guest,
    /// Force `VOL = 1` on every host VID leaf.
    Force1,
    /// Force `VOL = 0` on every host VID leaf.
    Force0,
}

/// A host-pinned 4 KiB guest system-memory page owned by one VM incarnation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedSysPage {
    /// 4 KiB-aligned host physical address (`<= SYS_ADDR_MAX`).
    pub hpa: u64,
    /// Owning `(VmId, Generation)` for which this page is pinned.
    pub owner: OwnerKey,
}

/// Spec: `hpte` is a valid VIDEO leaf whose whole 4 KiB page lies inside `sl`
/// and carries no bits outside [`VID_PTE_ALLOWED`].
pub open spec fn spec_vid_leaf_in_slice(sl: VramSlice, hpte: u64) -> bool {
    spec_slice_ok(sl)
        && (hpte & PTE_VALID) != 0
        && (hpte & PTE_AP_MASK) == PTE_AP_VIDEO
        && (hpte & !VID_PTE_ALLOWED) == 0
        && ({
            let addr = spec_addr4k(hpte, true);
            sl.base <= addr && addr - sl.base <= sl.size - PAGE_4K
        })
}

/// Spec: `hpte` is a valid 64 KiB-aligned VIDEO leaf whose whole 64 KiB page
/// lies inside `sl` and carries no bits outside [`VID_PTE_ALLOWED`].
pub open spec fn spec_vid_leaf_64k_in_slice(sl: VramSlice, hpte: u64) -> bool {
    spec_slice_ok(sl)
        && (hpte & PTE_VALID) != 0
        && (hpte & PTE_AP_MASK) == PTE_AP_VIDEO
        && (hpte & !VID_PTE_ALLOWED) == 0
        && ({
            let addr = spec_addr4k(hpte, true);
            (addr & PAGE_64K_MASK) == 0
                && sl.base <= addr
                && addr - sl.base <= sl.size - PAGE_64K
        })
}

/// Spec: `hpte` is a valid `SYS_COH` leaf pointing at `page.hpa` for
/// `expected_owner`, with `VOL = 1`, no forbidden bits, and uncompressed kind.
pub open spec fn spec_sys_leaf_for_page(
    page: PinnedSysPage,
    expected_owner: OwnerKey,
    hpte: u64,
) -> bool {
    page.owner == expected_owner
        && (page.hpa & PAGE_4K_MASK) == 0
        && page.hpa <= SYS_ADDR_MAX
        && (hpte & PTE_VALID) != 0
        && ap_bits(hpte) == 2
        && (hpte & PTE_VOL) != 0
        && (hpte & !SYS_PTE_ALLOWED) == 0
        && spec_addr4k(hpte, false) == page.hpa
        && is_uncompressed_kind(spec_pte_kind(hpte))
}

/// Spec: expected `VOL` bit value on a VID leaf under `vol_policy`.
pub open spec fn spec_vid_vol_bit(gpte: u64, vol_policy: VolPolicy) -> u64 {
    match vol_policy {
        VolPolicy::Guest => gpte & PTE_VOL,
        VolPolicy::Force1 => PTE_VOL,
        VolPolicy::Force0 => 0u64,
    }
}

/// Spec: Council S4 rule for keeping a live leaf mapped for in-flight lanes.
pub open spec fn spec_keep_inflight(defer_unmap: bool, slot_live: bool, stale: bool) -> bool {
    defer_unmap && slot_live && !stale
}

/// Spec: Council S4 rule for revoking an unwalked mirror window.
pub open spec fn spec_win_revoke(old_gen: bool, slice_live: bool, n_vid: u32) -> bool {
    old_gen || (!slice_live && n_vid != 0)
}

/// Any valid 2 MiB-aligned non-zero slice has size at least `WIN_2M` (`>= PAGE_64K >= PAGE_4K`).
pub proof fn lemma_slice_size_ge_win(sl: VramSlice)
    requires
        spec_slice_ok(sl),
    ensures
        sl.size >= WIN_2M,
        sl.base >= WIN_2M,
{
    let s = sl.size;
    let b = sl.base;
    assert(s != 0u64 && (s & 0x1f_ffffu64) == 0u64 ==> s >= 0x20_0000u64) by (bit_vector);
    assert(b != 0u64 && (b & 0x1f_ffffu64) == 0u64 ==> b >= 0x20_0000u64) by (bit_vector);
}

proof fn lemma_vid_leaf_bits(gpte: u64, pa: u64, vol_bit: u64, kind: u8)
    requires
        (pa & 0xfffu64) == 0u64,
        pa <= VID_ADDR_MAX,
        vol_bit == 0u64 || vol_bit == PTE_VOL,
        kind <= KIND_GENERIC,
    ensures
        ({
            let hpte: u64 = PTE_VALID
                | (gpte & PTE_GUEST_BITS)
                | vol_bit
                | ((pa >> 12u64) << PTE_ADDR_SHIFT)
                | ((kind as u64) << PTE_KIND_SHIFT);
            (hpte & PTE_VALID) != 0u64
                && (hpte & PTE_AP_MASK) == PTE_AP_VIDEO
                && (hpte & !VID_PTE_ALLOWED) == 0u64
                && spec_addr4k(hpte, true) == pa
                && (hpte & PTE_GUEST_BITS) == (gpte & PTE_GUEST_BITS)
                && (hpte & PTE_VOL) == vol_bit
                && spec_pte_kind(hpte) == kind
        }),
{
    let k: u64 = kind as u64;
    assert(k <= 6u64);
    assert(VID_PTE_ALLOWED == 0xff00_0001_ffff_ff69u64) by (bit_vector);
    assert(
        (pa & 0xfffu64) == 0u64
            && pa <= 0x1f_ffff_f000u64
            && (vol_bit == 0u64 || vol_bit == 0x8u64)
            && k <= 6u64
            ==> ({
                let hpte: u64 = 0x1u64
                    | (gpte & 0x60u64)
                    | vol_bit
                    | ((pa >> 12u64) << 8u64)
                    | (k << 56u64);
                (hpte & 0x1u64) != 0u64
                    && (hpte & 0x6u64) == 0u64
                    && (hpte & !0xff00_0001_ffff_ff69u64) == 0u64
                    && (((hpte >> 8u64) & 0x01ff_ffffu64) << 12u64) == pa
                    && (hpte & 0x60u64) == (gpte & 0x60u64)
                    && (hpte & 0x8u64) == vol_bit
                    && ((hpte >> 56u64) & 0xffu64) == k
            })
    ) by (bit_vector);
}

proof fn lemma_sys_leaf_bits(gpte: u64, hpa: u64, kind: u8)
    requires
        (hpa & 0xfffu64) == 0u64,
        hpa <= SYS_ADDR_MAX,
        kind <= KIND_GENERIC,
    ensures
        ({
            let hpte: u64 = PTE_VALID
                | PTE_AP_SYS_COH
                | PTE_VOL
                | (gpte & PTE_GUEST_BITS)
                | ((hpa >> 12u64) << PTE_ADDR_SHIFT)
                | ((kind as u64) << PTE_KIND_SHIFT);
            (hpte & PTE_VALID) != 0u64
                && ap_bits(hpte) == 2u64
                && (hpte & PTE_VOL) != 0u64
                && (hpte & !SYS_PTE_ALLOWED) == 0u64
                && spec_addr4k(hpte, false) == hpa
                && (hpte & PTE_GUEST_BITS) == (gpte & PTE_GUEST_BITS)
                && spec_pte_kind(hpte) == kind
        }),
{
    let k: u64 = kind as u64;
    assert(k <= 6u64);
    assert(SYS_PTE_ALLOWED == 0xff3f_ffff_ffff_ff6du64) by (bit_vector);
    assert(
        (hpa & 0xfffu64) == 0u64
            && hpa <= 0x03ff_ffff_ffff_f000u64
            && k <= 6u64
            ==> ({
                let hpte: u64 = 0x1u64
                    | 0x4u64
                    | 0x8u64
                    | (gpte & 0x60u64)
                    | ((hpa >> 12u64) << 8u64)
                    | (k << 56u64);
                (hpte & 0x1u64) != 0u64
                    && ((hpte >> 1u64) & 3u64) == 2u64
                    && (hpte & 0x8u64) != 0u64
                    && (hpte & !0xff3f_ffff_ffff_ff6du64) == 0u64
                    && (((hpte >> 8u64) & 0x3fff_ffff_ffffu64) << 12u64) == hpa
                    && (hpte & 0x60u64) == (gpte & 0x60u64)
                    && ((hpte >> 56u64) & 0xffu64) == k
            })
    ) by (bit_vector);
}

/// Runtime verifier matching [`spec_vid_leaf_in_slice`] (`vgsp_vl_leaf_in_slice`).
pub fn vid_leaf_in_slice(sl: VramSlice, hpte: u64) -> (r: bool)
    ensures
        r == spec_vid_leaf_in_slice(sl, hpte),
{
    if !slice_ok(sl) {
        return false;
    }
    proof { lemma_slice_size_ge_win(sl); }
    if (hpte & PTE_VALID) == 0 || (hpte & PTE_AP_MASK) != PTE_AP_VIDEO {
        return false;
    }
    if (hpte & !VID_PTE_ALLOWED) != 0 {
        return false;
    }
    let addr = addr4k(hpte, true);
    let max_off = match sl.size.checked_sub(PAGE_4K) {
        Some(v) => v,
        None => return false,
    };
    match addr.checked_sub(sl.base) {
        Some(off) => off <= max_off,
        None => false,
    }
}

/// Runtime verifier matching [`spec_vid_leaf_64k_in_slice`].
pub fn vid_leaf_64k_in_slice(sl: VramSlice, hpte: u64) -> (r: bool)
    ensures
        r == spec_vid_leaf_64k_in_slice(sl, hpte),
        r ==> spec_vid_leaf_in_slice(sl, hpte),
{
    if !slice_ok(sl) {
        return false;
    }
    proof { lemma_slice_size_ge_win(sl); }
    if (hpte & PTE_VALID) == 0 || (hpte & PTE_AP_MASK) != PTE_AP_VIDEO {
        return false;
    }
    if (hpte & !VID_PTE_ALLOWED) != 0 {
        return false;
    }
    let addr = addr4k(hpte, true);
    if (addr & PAGE_64K_MASK) != 0 {
        return false;
    }
    let max_off = match sl.size.checked_sub(PAGE_64K) {
        Some(v) => v,
        None => return false,
    };
    match addr.checked_sub(sl.base) {
        Some(off) => off <= max_off,
        None => false,
    }
}

/// Construct a host 4 KiB VIDEO leaf relocated into `sl` from guest PTE `gpte`
/// (`vgsp_vl_build`, SPEC I1).
///
/// Guarantees that every `Some(hpte)` satisfies [`spec_vid_leaf_in_slice`],
/// carries a sanitized uncompressed kind (`0x00..=0x06`), copies only `PRIV|RO`
/// from the guest, and applies `vol_policy`.
pub fn build_vid_leaf(sl: VramSlice, gpte: u64, vol_policy: VolPolicy) -> (r: Option<u64>)
    ensures
        r matches Some(hpte) ==> (
            spec_vid_leaf_in_slice(sl, hpte)
                && is_uncompressed_kind(spec_pte_kind(hpte))
                && spec_pte_kind(hpte) == spec_sanitize_kind(spec_pte_kind(gpte)).kind
                && spec_addr4k(hpte, true) == (sl.base + spec_addr4k(gpte, true)) as u64
                && (hpte & PTE_GUEST_BITS) == (gpte & PTE_GUEST_BITS)
                && (hpte & PTE_VOL) == spec_vid_vol_bit(gpte, vol_policy)
        ),
{
    if !slice_ok(sl) {
        return None;
    }
    proof { lemma_slice_size_ge_win(sl); }
    if !entry_valid(gpte) || (gpte & PTE_AP_MASK) != PTE_AP_VIDEO {
        return None;
    }
    let off = addr4k(gpte, true);
    let max_off = match sl.size.checked_sub(PAGE_4K) {
        Some(v) => v,
        None => return None,
    };
    if off > max_off {
        return None;
    }
    let pa = match sl.base.checked_add(off) {
        Some(v) => v,
        None => return None,
    };
    let sk = sanitize_kind(pte_kind(gpte));
    let vol_bit: u64 = match vol_policy {
        VolPolicy::Guest => gpte & PTE_VOL,
        VolPolicy::Force1 => PTE_VOL,
        VolPolicy::Force0 => 0,
    };
    let hpte: u64 = PTE_VALID
        | (gpte & PTE_GUEST_BITS)
        | vol_bit
        | ((pa >> 12) << PTE_ADDR_SHIFT)
        | ((sk.kind as u64) << PTE_KIND_SHIFT);
    proof {
        let b = sl.base;
        assert(
            (b & 0x1f_ffffu64) == 0u64
                && (off & 0xfffu64) == 0u64
                && b <= 0x20_0000_0000u64
                && off <= 0x20_0000_0000u64
                ==> ((add(b, off) & 0xfffu64) == 0u64)
        ) by (bit_vector);
        assert((gpte & PTE_VOL) == 0u64 || (gpte & PTE_VOL) == PTE_VOL) by (bit_vector);
        assert(pa == add(b, off));
        assert(FB_MAX_ADDR == 0x20_0000_0000u64) by (bit_vector);
        assert(pa <= VID_ADDR_MAX);
        lemma_vid_leaf_bits(gpte, pa, vol_bit, sk.kind);
    }
    Some(hpte)
}

/// Construct a host 64 KiB VIDEO leaf relocated into `sl` from guest 64 KiB
/// PTE `gpte` (SPEC I1).
///
/// Requires the guest offset to be 64 KiB aligned and the full 64 KiB page to
/// fit inside `sl`.
pub fn build_vid_leaf_64k(sl: VramSlice, gpte: u64, vol_policy: VolPolicy) -> (r: Option<u64>)
    ensures
        r matches Some(hpte) ==> (
            spec_vid_leaf_64k_in_slice(sl, hpte)
                && spec_vid_leaf_in_slice(sl, hpte)
                && is_uncompressed_kind(spec_pte_kind(hpte))
                && spec_pte_kind(hpte) == spec_sanitize_kind(spec_pte_kind(gpte)).kind
                && spec_addr4k(hpte, true) == (sl.base + spec_addr4k(gpte, true)) as u64
                && (hpte & PTE_GUEST_BITS) == (gpte & PTE_GUEST_BITS)
                && (hpte & PTE_VOL) == spec_vid_vol_bit(gpte, vol_policy)
        ),
{
    if !slice_ok(sl) {
        return None;
    }
    proof { lemma_slice_size_ge_win(sl); }
    if !entry_valid(gpte) || (gpte & PTE_AP_MASK) != PTE_AP_VIDEO {
        return None;
    }
    let off = addr4k(gpte, true);
    let max_off = match sl.size.checked_sub(PAGE_64K) {
        Some(v) => v,
        None => return None,
    };
    if (off & PAGE_64K_MASK) != 0 || off > max_off {
        return None;
    }
    let pa = match sl.base.checked_add(off) {
        Some(v) => v,
        None => return None,
    };
    let sk = sanitize_kind(pte_kind(gpte));
    let vol_bit: u64 = match vol_policy {
        VolPolicy::Guest => gpte & PTE_VOL,
        VolPolicy::Force1 => PTE_VOL,
        VolPolicy::Force0 => 0,
    };
    let hpte: u64 = PTE_VALID
        | (gpte & PTE_GUEST_BITS)
        | vol_bit
        | ((pa >> 12) << PTE_ADDR_SHIFT)
        | ((sk.kind as u64) << PTE_KIND_SHIFT);
    proof {
        let b = sl.base;
        assert(
            (b & 0x1f_ffffu64) == 0u64
                && (off & 0xffffu64) == 0u64
                && b <= 0x20_0000_0000u64
                && off <= 0x20_0000_0000u64
                ==> ((add(b, off) & 0xffffu64) == 0u64 && (add(b, off) & 0xfffu64) == 0u64)
        ) by (bit_vector);
        assert((gpte & PTE_VOL) == 0u64 || (gpte & PTE_VOL) == PTE_VOL) by (bit_vector);
        assert(pa == add(b, off));
        assert(FB_MAX_ADDR == 0x20_0000_0000u64) by (bit_vector);
        assert(pa <= VID_ADDR_MAX);
        lemma_vid_leaf_bits(gpte, pa, vol_bit, sk.kind);
    }
    Some(hpte)
}

/// Construct a host `SYS_COH` leaf pointing at pinned guest RAM `page` for
/// `expected_owner` (SPEC I1).
///
/// Refuses owner mismatch, misaligned or out-of-range HPA, invalid guest PTE,
/// and non-SYS guest apertures (including PEER). Forces `APERTURE = SYS_COH`
/// and `VOL = 1`, copies only `PRIV|RO` from the guest, and sanitizes `KIND`.
pub fn build_sys_leaf(
    page: PinnedSysPage,
    expected_owner: OwnerKey,
    gpte: u64,
) -> (r: Option<u64>)
    ensures
        r matches Some(hpte) ==> (
            spec_sys_leaf_for_page(page, expected_owner, hpte)
                && spec_pte_kind(hpte) == spec_sanitize_kind(spec_pte_kind(gpte)).kind
                && (hpte & PTE_GUEST_BITS) == (gpte & PTE_GUEST_BITS)
        ),
{
    if !owner_eq(page.owner, expected_owner) {
        return None;
    }
    if (page.hpa & PAGE_4K_MASK) != 0 || page.hpa > SYS_ADDR_MAX {
        return None;
    }
    if !entry_valid(gpte) {
        return None;
    }
    match pte_ap(gpte) {
        Some(Ap::Sys) => {},
        Some(Ap::Fb) | None => return None,
    }
    let sk = sanitize_kind(pte_kind(gpte));
    let hpte: u64 = PTE_VALID
        | PTE_AP_SYS_COH
        | PTE_VOL
        | (gpte & PTE_GUEST_BITS)
        | ((page.hpa >> 12) << PTE_ADDR_SHIFT)
        | ((sk.kind as u64) << PTE_KIND_SHIFT);
    proof {
        lemma_sys_leaf_bits(gpte, page.hpa, sk.kind);
    }
    Some(hpte)
}

/// Safe attribute mask for mediated GA102 SYS_MEM leaves (`mdev_sanitize_sys_pte`):
/// preserves `VALID(0)`, `AP(1..2)`, `VOL(3)`, `RO(6)`, `ATOMIC_DIS(7)` while
/// clearing `PRIV(5)` and all reserved bits. `KIND(56..63)` is always replaced
/// by `sanitize_kind`.
pub const SYS_SAFE_ATTR_MASK: u64 = 0x0000_0000_0000_00cfu64;

/// GA102 44-bit SYS PFN mask (56-bit physical address space, 4 KiB aligned).
pub const SYS_44BIT_PFN_MASK: u64 = 0x0fff_ffff_ffffu64;

/// Valid GA102 leaf page size predicate (`4 KiB`, `64 KiB`, or `2 MiB`).
pub open spec fn spec_leaf_size_ok(leaf_bytes: u64) -> bool {
    leaf_bytes == PAGE_4K || leaf_bytes == PAGE_64K || leaf_bytes == WIN_2M
}

/// Build an aligned 4 KiB / 64 KiB / 2 MiB VID_MEM host leaf inside `sl`,
/// optionally forcing `READ_ONLY` (bit 6) when the leaf overlaps a channel
/// instance block (Astra C1).
///
/// Guarantees:
/// - Rejects invalid/non-VID PTEs, unsupported `leaf_bytes`, misaligned guest
///   offsets, or any leaf whose `[sl.base + off, sl.base + off + leaf_bytes)`
///   escapes `[sl.base, sl.base + sl.size)`.
/// - Always outputs an uncompressed sanitized `KIND` (`0x00..=0x06`) and sets
///   `READ_ONLY` (bit 6) whenever `force_ro` is true.
pub fn build_vid_leaf_aligned(
    sl: VramSlice,
    gpte: u64,
    leaf_bytes: u64,
    force_ro: bool,
    vol_policy: VolPolicy,
) -> (r: Option<u64>)
    ensures
        r matches Some(hpte) ==> (
            spec_leaf_size_ok(leaf_bytes)
                && spec_vid_leaf_in_slice(sl, hpte)
                && is_uncompressed_kind(spec_pte_kind(hpte))
                && spec_pte_kind(hpte) == spec_sanitize_kind(spec_pte_kind(gpte)).kind
                && (spec_addr4k(gpte, true) & ((leaf_bytes - 1u64) as u64)) == 0u64
                && spec_addr4k(hpte, true) == (sl.base + spec_addr4k(gpte, true)) as u64
                && (spec_addr4k(gpte, true) as int) + (leaf_bytes as int) <= (sl.size as int)
                && (force_ro ==> (hpte & (1u64 << 6u64)) != 0u64)
        ),
        !spec_leaf_size_ok(leaf_bytes) ==> r.is_none(),
{
    if leaf_bytes != PAGE_4K && leaf_bytes != PAGE_64K && leaf_bytes != WIN_2M {
        return None;
    }
    if !slice_ok(sl) {
        return None;
    }
    proof { lemma_slice_size_ge_win(sl); }
    if !entry_valid(gpte) || (gpte & PTE_AP_MASK) != PTE_AP_VIDEO {
        return None;
    }
    let off = addr4k(gpte, true);
    let align_mask = match leaf_bytes.checked_sub(1) {
        Some(m) => m,
        None => return None,
    };
    if (off & align_mask) != 0 {
        return None;
    }
    let max_off = match sl.size.checked_sub(leaf_bytes) {
        Some(v) => v,
        None => return None,
    };
    if off > max_off {
        return None;
    }
    let pa = match sl.base.checked_add(off) {
        Some(v) => v,
        None => return None,
    };
    let sk = sanitize_kind(pte_kind(gpte));
    let vol_bit: u64 = match vol_policy {
        VolPolicy::Guest => gpte & PTE_VOL,
        VolPolicy::Force1 => PTE_VOL,
        VolPolicy::Force0 => 0,
    };
    let ro_bit: u64 = if force_ro { 1u64 << 6 } else { 0 };
    let guest_bits: u64 = (gpte & PTE_GUEST_BITS) | ro_bit;
    let hpte: u64 = PTE_VALID
        | guest_bits
        | vol_bit
        | ((pa >> 12) << PTE_ADDR_SHIFT)
        | ((sk.kind as u64) << PTE_KIND_SHIFT);
    proof {
        let b = sl.base;
        assert(
            (b & 0x1f_ffffu64) == 0u64
                && (off & 0xfffu64) == 0u64
                && b <= 0x20_0000_0000u64
                && off <= 0x20_0000_0000u64
                ==> ((add(b, off) & 0xfffu64) == 0u64)
        ) by (bit_vector);
        assert((gpte & PTE_VOL) == 0u64 || (gpte & PTE_VOL) == PTE_VOL) by (bit_vector);
        assert(pa == add(b, off));
        assert(FB_MAX_ADDR == 0x20_0000_0000u64) by (bit_vector);
        assert(pa <= VID_ADDR_MAX);
        assert(off <= sl.size - PAGE_4K);
        let gpte_ro: u64 = gpte | ro_bit;
        assert(PTE_VALID == 0x1u64 && PTE_GUEST_BITS == 0x60u64 && PTE_ADDR_SHIFT == 8u64 && PTE_KIND_SHIFT == 56u64) by (bit_vector);
        assert((1u64 << 6u64) == 0x40u64) by (bit_vector);
        assert(
            (ro_bit == 0u64 || ro_bit == 0x40u64)
                ==> (((gpte | ro_bit) & 0x60u64) == ((gpte & 0x60u64) | ro_bit))
        ) by (bit_vector);
        assert((gpte_ro & PTE_GUEST_BITS) == ((gpte & PTE_GUEST_BITS) | ro_bit));
        lemma_vid_leaf_bits(gpte_ro, pa, vol_bit, sk.kind);
        let k: u64 = sk.kind as u64;
        assert(
            (ro_bit == 0x40u64) ==> (((0x1u64 | ((gpte & 0x60u64) | ro_bit) | vol_bit | ((pa >> 12u64) << 8u64) | (k << 56u64)) & 0x40u64) != 0u64)
        ) by (bit_vector);
        assert(force_ro ==> (hpte & (1u64 << 6u64)) != 0u64);
    }
    Some(hpte)
}

/// Sanitize a guest GA102 SYS_MEM leaf (`SYS_COH` or `SYS_NCOH`) targeting
/// IOMMU-mapped host DMA address `hdma` (replaces C `mdev_sanitize_sys_pte`).
///
/// Guarantees:
/// - Accepts only valid `SYS_COH (2)` or `SYS_NCOH (3)` leaves (`PEER` refused).
/// - Requires `leaf_bytes ∈ {4K, 64K, 2M}`, `hdma` aligned to `leaf_bytes`,
///   and `hdma` representable in 44-bit PFN (`hdma >> 56 == 0`).
/// - Preserves ONLY `VALID(0)`, `AP(1..2)`, `VOL(3)`, `RO(6)`, `ATOMIC_DIS(7)`
///   and sanitized `KIND(56..63)`; ALWAYS clears `PRIV(5)` and reserved bits.
pub fn build_sys_leaf_sanitized(
    gpte: u64,
    hdma: u64,
    leaf_bytes: u64,
) -> (r: Option<u64>)
    ensures
        !spec_leaf_size_ok(leaf_bytes) ==> r.is_none(),
        r matches Some(hpte) ==> (
            spec_leaf_size_ok(leaf_bytes)
                && (hpte & PTE_VALID) != 0u64
                && (ap_bits(hpte) == 2u64 || ap_bits(hpte) == 3u64)
                && (hpte & (1u64 << 5u64)) == 0u64
                && (hdma & ((leaf_bytes - 1u64) as u64)) == 0u64
                && (hdma >> 56u64) == 0u64
                && is_uncompressed_kind(spec_pte_kind(hpte))
                && spec_pte_kind(hpte) == spec_sanitize_kind(spec_pte_kind(gpte)).kind
                && (((hpte >> 8u64) & SYS_44BIT_PFN_MASK) << 12u64) == hdma
        ),
{
    if leaf_bytes != PAGE_4K && leaf_bytes != PAGE_64K && leaf_bytes != WIN_2M {
        return None;
    }
    if !entry_valid(gpte) {
        return None;
    }
    let ap = (gpte >> 1) & 3;
    if ap != 2 && ap != 3 {
        return None;
    }
    let align_mask = match leaf_bytes.checked_sub(1) {
        Some(m) => m,
        None => return None,
    };
    if (hdma & align_mask) != 0 || (hdma >> 56) != 0 {
        return None;
    }
    let sk = sanitize_kind(pte_kind(gpte));
    let hpte: u64 = (gpte & SYS_SAFE_ATTR_MASK)
        | (((hdma >> 12) & SYS_44BIT_PFN_MASK) << PTE_ADDR_SHIFT)
        | ((sk.kind as u64) << PTE_KIND_SHIFT);
    proof {
        let k: u64 = sk.kind as u64;
        assert(k <= 6u64);
        assert((1u64 << 5u64) == 0x20u64) by (bit_vector);
        assert(PTE_VALID == 0x1u64 && PTE_ADDR_SHIFT == 8u64 && PTE_KIND_SHIFT == 56u64) by (bit_vector);
        assert(SYS_SAFE_ATTR_MASK == 0x0000_0000_0000_00cfu64 && SYS_44BIT_PFN_MASK == 0x0fff_ffff_ffffu64) by (bit_vector);
        assert((hdma & 0xfffu64) == 0u64) by (bit_vector)
            requires
                (leaf_bytes == 0x1000u64 || leaf_bytes == 0x10000u64 || leaf_bytes == 0x200000u64),
                align_mask == sub(leaf_bytes, 1u64),
                (hdma & align_mask) == 0u64;
        assert(
            (gpte & 1u64) != 0u64
                && (((gpte >> 1u64) & 3u64) == 2u64 || ((gpte >> 1u64) & 3u64) == 3u64)
                && (hdma & 0xfffu64) == 0u64
                && (hdma >> 56u64) == 0u64
                && k <= 6u64
                ==> ({
                    let h: u64 = (gpte & 0x0000_0000_0000_00cfu64)
                        | (((hdma >> 12u64) & 0x0fff_ffff_ffffu64) << 8u64)
                        | (k << 56u64);
                    (h & 1u64) != 0u64
                        && (((h >> 1u64) & 3u64) == 2u64 || ((h >> 1u64) & 3u64) == 3u64)
                        && (h & 0x20u64) == 0u64
                        && ((h >> 56u64) & 0xffu64) == k
                        && (((h >> 8u64) & 0x0fff_ffff_ffffu64) << 12u64) == hdma
                })
        ) by (bit_vector);
        assert(hpte == ((gpte & 0x0000_0000_0000_00cfu64)
            | (((hdma >> 12u64) & 0x0fff_ffff_ffffu64) << 8u64)
            | (k << 56u64)));
        assert(spec_pte_kind(hpte) == sk.kind);
        assert((hpte & (1u64 << 5u64)) == 0u64);
        assert((((hpte >> 8u64) & SYS_44BIT_PFN_MASK) << 12u64) == hdma);
    }
    Some(hpte)
}

/// Council S4 (`vgsp_vl_keep_inflight`): may a live host leaf whose guest PTE
/// changed or disappeared stay mapped for in-flight lanes?
///
/// Never keeps a stale leaf: stale leaves are always removed and invalidated
/// immediately.
#[allow(clippy::fn_params_excessive_bools)]
pub fn keep_inflight(defer_unmap: bool, slot_live: bool, stale: bool) -> (r: bool)
    ensures
        r == spec_keep_inflight(defer_unmap, slot_live, stale),
        stale ==> !r,
{
    defer_unmap && slot_live && !stale
}

/// Council S4 (`vgsp_vl_win_revoke`): must an unwalked mirror window's leaves
/// be revoked now?
///
/// Returns `true` if the window belongs to an older lifecycle generation or
/// still holds VID leaves while the slice is not live.
pub fn win_revoke(old_gen: bool, slice_live: bool, n_vid: u32) -> (r: bool)
    ensures
        r == spec_win_revoke(old_gen, slice_live, n_vid),
        (!slice_live && n_vid != 0) ==> r,
{
    old_gen || (!slice_live && n_vid != 0)
}

} // verus!
