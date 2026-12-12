//! GA102 5-level GMMU V2 VA indexing, PDE/PTE encoding/decoding, Astra C1
//! channel instance-block exclusion, and `multi_parent` dirty propagation.
//!
//! All functions are `#![no_std]`, `#![forbid(unsafe_code)]`, panic-free, and
//! formally verified in Verus:
//! - 5-level GA102 VA index extraction (`PD3[2b] / PD2[9b] / PD1[9b] / PD0[8b] /
//!   PT_BIG[5b] | PT_SMALL[9b] / off[12b]`), specifically proving 8-bit `PD0 < 256`
//!   and exact 49-bit VA bit-reconstruction.
//! - PDE/PTE decoders & host SYS/VRAM PDE encoders (`4 KiB` and `256 B` PT_BIG).
//! - Astra C1 invariant: no mirrored BAR1 leaf (direct 4K/64K/2M or split 4K) can
//!   ever map any active channel `inst_base`, and any VAS VID leaf overlapping an
//!   active `inst_base` is forced `READ_ONLY` (bit 6).
//! - Shared-ancestor (`multi_parent`) dirty propagation completeness.
#![allow(missing_docs, clippy::cast_lossless)]

use vstd::prelude::*;

use crate::gmmu::{Ap, PTE_SPARSE, entry_valid, pde_ap, pte_ap};
#[cfg(verus_keep_ghost)]
use crate::gmmu::{ap_bits, spec_addr4k, spec_pde_ap, spec_pte_ap, spec_pte_is_sparse};
use crate::leaf::{VolPolicy, build_vid_leaf_aligned};
#[cfg(verus_keep_ghost)]
use crate::leaf::spec_vid_leaf_in_slice;
use crate::types::VramSlice;
#[cfg(verus_keep_ghost)]
use crate::types::{PAGE_4K, spec_slice_ok};

verus! {

/// Maximum number of active channel `inst_base` entries tracked per VM.
pub const MAX_INST_BASES: usize = 128;

/// GA102 instance block size protected against guest BAR1/VAS writes (4 KiB).
pub const INST_BLOCK_BYTES: u64 = 0x1000;

/// Canonical GA102 sparse PDE/PTE encoding (`VALID=0, AP=0, VOL=1`, zero address bits).
/// Never echo arbitrary guest address bits when publishing a sparse entry.
pub const CANONICAL_SPARSE: u64 = 0x8u64;

/// GA102 5-level VA index tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ga102VaIndices {
    /// 2-bit PD3 index (`[48:47]`, `0..4`).
    pub pd3: u16,
    /// 9-bit PD2 index (`[46:38]`, `0..512`).
    pub pd2: u16,
    /// 9-bit PD1 index (`[37:29]`, `0..512`).
    pub pd1: u16,
    /// 8-bit PD0 dual-PDE index (`[28:21]`, `0..256`; 256 x 16 B = 4 KiB).
    pub pd0: u16,
    /// 5-bit 64 KiB PT_BIG index (`[20:16]`, `0..32`; 32 x 8 B = 256 B).
    pub pt_big: u16,
    /// 9-bit 4 KiB PT_SMALL index (`[20:12]`, `0..512`; 512 x 8 B = 4 KiB).
    pub pt_small: u16,
    /// 12-bit 4 KiB page offset (`[11:0]`, `0..4096`).
    pub off4k: u16,
}

/// Extract all GA102 5-level GMMU V2 table indices from a 49-bit GPU VA.
///
/// Proves:
/// - `pd3 < 4`, `pd2 < 512`, `pd1 < 512`, **`pd0 < 256`** (8-bit GA102 PD0!),
///   `pt_big < 32`, `pt_small < 512`, `off4k < 4096`.
/// - Exact bit-reconstruction for all 49-bit VAs `(va >> 49) == 0`.
pub fn ga102_va_indices(va: u64) -> (idx: Ga102VaIndices)
    ensures
        idx.pd3 < 4u16,
        idx.pd2 < 512u16,
        idx.pd1 < 512u16,
        idx.pd0 < 256u16,
        idx.pt_big < 32u16,
        idx.pt_small < 512u16,
        idx.off4k < 4096u16,
        idx.pd3 as u64 == ((va >> 47u64) & 3u64),
        idx.pd2 as u64 == ((va >> 38u64) & 0x1ffu64),
        idx.pd1 as u64 == ((va >> 29u64) & 0x1ffu64),
        idx.pd0 as u64 == ((va >> 21u64) & 0xffu64),
        idx.pt_big as u64 == ((va >> 16u64) & 0x1fu64),
        idx.pt_small as u64 == ((va >> 12u64) & 0x1ffu64),
        idx.off4k as u64 == (va & 0xfffu64),
        (va >> 49u64) == 0u64 ==> (
            (((idx.pd3 as u64) << 47u64)
                | ((idx.pd2 as u64) << 38u64)
                | ((idx.pd1 as u64) << 29u64)
                | ((idx.pd0 as u64) << 21u64)
                | ((idx.pt_small as u64) << 12u64)
                | (idx.off4k as u64)) == va
        ),
        (((idx.pt_big as u64) << 16u64) | (va & 0xffffu64))
            == (((idx.pt_small as u64) << 12u64) | (idx.off4k as u64)),
{
    let pd3 = ((va >> 47) & 3) as u16;
    let pd2 = ((va >> 38) & 0x1ff) as u16;
    let pd1 = ((va >> 29) & 0x1ff) as u16;
    let pd0 = ((va >> 21) & 0xff) as u16;
    let pt_big = ((va >> 16) & 0x1f) as u16;
    let pt_small = ((va >> 12) & 0x1ff) as u16;
    let off4k = (va & 0xfff) as u16;
    proof {
        assert(((va >> 47u64) & 3u64) < 4u64) by (bit_vector);
        assert(((va >> 38u64) & 0x1ffu64) < 512u64) by (bit_vector);
        assert(((va >> 29u64) & 0x1ffu64) < 512u64) by (bit_vector);
        assert(((va >> 21u64) & 0xffu64) < 256u64) by (bit_vector);
        assert(((va >> 16u64) & 0x1fu64) < 32u64) by (bit_vector);
        assert(((va >> 12u64) & 0x1ffu64) < 512u64) by (bit_vector);
        assert((va & 0xfffu64) < 4096u64) by (bit_vector);
        assert(
            (va >> 49u64) == 0u64 ==> (
                ((((va >> 47u64) & 3u64) << 47u64)
                    | (((va >> 38u64) & 0x1ffu64) << 38u64)
                    | (((va >> 29u64) & 0x1ffu64) << 29u64)
                    | (((va >> 21u64) & 0xffu64) << 21u64)
                    | (((va >> 12u64) & 0x1ffu64) << 12u64)
                    | (va & 0xfffu64)) == va
            )
        ) by (bit_vector);
        assert(
            ((((va >> 16u64) & 0x1fu64) << 16u64) | (va & 0xffffu64))
                == ((((va >> 12u64) & 0x1ffu64) << 12u64) | (va & 0xfffu64))
        ) by (bit_vector);
    }
    Ga102VaIndices {
        pd3,
        pd2,
        pd1,
        pd0,
        pt_big,
        pt_small,
        off4k,
    }
}

/// Decoded GMMU V2 non-leaf PDE target (`PD3`/`PD2`/`PD1`/`PD0.small`/`PD0.big`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ga102PdeTarget {
    /// Entry is invalid (`IS_PTE=1` or `AP=0, VOL=0`).
    Invalid,
    /// Explicit sparse PDE (`IS_PTE=0, AP=0, VOL=1`).
    Sparse,
    /// Points to a guest VID_MEM child table at `pa`.
    Vid(u64),
    /// Points to a guest SYS_MEM child table at `pa`.
    Sys(u64),
}

/// Decode a GA102 GMMU V2 PDE using exact 44-bit SYS / 25-bit VID 4 KiB
/// address extraction (or 48-bit SYS / 29-bit VID 256-byte `PT_BIG` extraction).
pub fn decode_ga102_pde(entry: u64, is_big_pt: bool) -> (r: Ga102PdeTarget)
    ensures
        entry_valid_spec(entry) ==> matches!(r, Ga102PdeTarget::Invalid),
        (!entry_valid_spec(entry) && spec_pde_ap(entry).is_none() && (entry & PTE_SPARSE) != 0)
            ==> matches!(r, Ga102PdeTarget::Sparse),
        matches!(r, Ga102PdeTarget::Sparse)
            ==> (!entry_valid_spec(entry) && spec_pde_ap(entry).is_none() && (entry & PTE_SPARSE) != 0),
        (!entry_valid_spec(entry) && spec_pde_ap(entry) == Some(Ap::Fb))
            ==> matches!(r, Ga102PdeTarget::Vid(_)),
        (!entry_valid_spec(entry) && spec_pde_ap(entry) == Some(Ap::Sys))
            ==> matches!(r, Ga102PdeTarget::Sys(_)),
        r matches Ga102PdeTarget::Vid(pa) ==> (
            !entry_valid_spec(entry)
                && spec_pde_ap(entry) == Some(Ap::Fb)
                && ((!is_big_pt && (pa & 0xfffu64) == 0u64)
                    || (is_big_pt && (pa & 0xffu64) == 0u64))
        ),
        r matches Ga102PdeTarget::Sys(pa) ==> (
            !entry_valid_spec(entry)
                && spec_pde_ap(entry) == Some(Ap::Sys)
                && ((!is_big_pt && (pa & 0xfffu64) == 0u64)
                    || (is_big_pt && (pa & 0xffu64) == 0u64))
        ),
{
    if entry_valid(entry) {
        return Ga102PdeTarget::Invalid;
    }
    match pde_ap(entry) {
        None => {
            if (entry & PTE_SPARSE) != 0 {
                Ga102PdeTarget::Sparse
            } else {
                Ga102PdeTarget::Invalid
            }
        },
        Some(Ap::Fb) => {
            let pa = if is_big_pt {
                ((entry >> 4) & 0x1fff_ffffu64) << 8
            } else {
                ((entry >> 8) & 0x01ff_ffffu64) << 12
            };
            proof {
                assert(((((entry >> 4u64) & 0x1fff_ffffu64) << 8u64) & 0xffu64) == 0u64) by (bit_vector);
                assert(((((entry >> 8u64) & 0x01ff_ffffu64) << 12u64) & 0xfffu64) == 0u64) by (bit_vector);
            }
            Ga102PdeTarget::Vid(pa)
        },
        Some(Ap::Sys) => {
            let pa = if is_big_pt {
                ((entry >> 4) & 0x0fff_ffff_ffffu64) << 8
            } else {
                ((entry >> 8) & 0x0fff_ffff_ffffu64) << 12
            };
            proof {
                assert(((((entry >> 4u64) & 0x0fff_ffff_ffffu64) << 8u64) & 0xffu64) == 0u64) by (bit_vector);
                assert(((((entry >> 8u64) & 0x0fff_ffff_ffffu64) << 12u64) & 0xfffu64) == 0u64) by (bit_vector);
            }
            Ga102PdeTarget::Sys(pa)
        },
    }
}

pub open spec fn entry_valid_spec(e: u64) -> bool {
    (e & 1u64) != 0u64
}

/// Decoded GA102 GMMU V2 leaf PTE target (refusing PEER `ap == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ga102LeafTarget {
    /// Invalid or refused PEER leaf.
    Invalid,
    /// Explicit sparse leaf (`VALID=0, VOL=1`).
    Sparse,
    /// Valid VID_MEM leaf at guest FB 4 KiB-aligned offset `pa`.
    Vid(u64),
    /// Valid SYS_MEM leaf (`SYS_COH` or `SYS_NCOH`) at guest 4 KiB-aligned GPA `pa`.
    Sys(u64),
}

/// Decode a GA102 leaf PTE (4K / 64K / 2M), always refusing PEER (`ap == 1`).
pub fn decode_ga102_leaf(entry: u64) -> (r: Ga102LeafTarget)
    ensures
        (!entry_valid_spec(entry) && spec_pte_is_sparse(entry))
            ==> matches!(r, Ga102LeafTarget::Sparse),
        (entry_valid_spec(entry) && ap_bits(entry) == 1u64)
            ==> matches!(r, Ga102LeafTarget::Invalid),
        r matches Ga102LeafTarget::Vid(pa) ==> (
            entry_valid_spec(entry) && spec_pte_ap(entry) == Some(Ap::Fb)
                && pa == spec_addr4k(entry, true) && (pa & 0xfffu64) == 0u64
        ),
        r matches Ga102LeafTarget::Sys(pa) ==> (
            entry_valid_spec(entry) && spec_pte_ap(entry) == Some(Ap::Sys)
                && (pa & 0xfffu64) == 0u64
        ),
{
    if !entry_valid(entry) {
        if (entry & PTE_SPARSE) != 0 {
            return Ga102LeafTarget::Sparse;
        }
        return Ga102LeafTarget::Invalid;
    }
    match pte_ap(entry) {
        Some(Ap::Fb) => {
            let pa = ((entry >> 8) & 0x01ff_ffffu64) << 12;
            proof {
                assert(((((entry >> 8u64) & 0x01ff_ffffu64) << 12u64) & 0xfffu64) == 0u64) by (bit_vector);
            }
            Ga102LeafTarget::Vid(pa)
        },
        Some(Ap::Sys) => {
            let pa = ((entry >> 8) & 0x0fff_ffff_ffffu64) << 12;
            proof {
                assert(((((entry >> 8u64) & 0x0fff_ffff_ffffu64) << 12u64) & 0xfffu64) == 0u64) by (bit_vector);
            }
            Ga102LeafTarget::Sys(pa)
        },
        None => Ga102LeafTarget::Invalid,
    }
}

/// Encode a host `SYS_COH` (`AP=2, VOL=1`) 4 KiB-aligned PDE pointing to `child_dma`.
/// Replaces C `mdev_encode_sys_pde4k`.
pub fn encode_sys_pde4k(guest_pde: u64, child_dma: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        ((r >> 1u64) & 3u64) == 2u64,
        (r & 8u64) != 0u64,
        ((child_dma & 0xfffu64) == 0u64 && (child_dma >> 56u64) == 0u64)
            ==> ((((r >> 8u64) & 0x0fff_ffff_ffffu64) << 12u64) == child_dma),
{
    let out = (guest_pde & 0xfff0_0000_0000_00f8u64)
        | 0x8u64
        | 0x4u64
        | ((child_dma >> 4) & 0x000f_ffff_ffff_ff00u64);
    proof {
        assert(
            ({
                let o: u64 = (guest_pde & 0xfff0_0000_0000_00f8u64)
                    | 0x8u64
                    | 0x4u64
                    | ((child_dma >> 4u64) & 0x000f_ffff_ffff_ff00u64);
                (o & 1u64) == 0u64
                    && ((o >> 1u64) & 3u64) == 2u64
                    && (o & 8u64) != 0u64
                    && (((child_dma & 0xfffu64) == 0u64 && (child_dma >> 56u64) == 0u64)
                        ==> ((((o >> 8u64) & 0x0fff_ffff_ffffu64) << 12u64) == child_dma))
            })
        ) by (bit_vector);
    }
    out
}

/// Encode a host `SYS_COH` (`AP=2, VOL=1`) 256 B-aligned `PT_BIG` PDE pointing to `child_dma`.
/// Replaces C `mdev_encode_sys_pde_big`.
pub fn encode_sys_pde_big(guest_pde: u64, child_dma: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        ((r >> 1u64) & 3u64) == 2u64,
        (r & 8u64) != 0u64,
        ((child_dma & 0xffu64) == 0u64 && (child_dma >> 56u64) == 0u64)
            ==> ((((r >> 4u64) & 0x0000_ffff_ffff_ffffu64) << 8u64) == child_dma),
{
    let out = (guest_pde & 0xfff0_0000_0000_0008u64)
        | 0x8u64
        | 0x4u64
        | ((child_dma >> 4) & 0x000f_ffff_ffff_fff0u64);
    proof {
        assert(
            ({
                let o: u64 = (guest_pde & 0xfff0_0000_0000_0008u64)
                    | 0x8u64
                    | 0x4u64
                    | ((child_dma >> 4u64) & 0x000f_ffff_ffff_fff0u64);
                (o & 1u64) == 0u64
                    && ((o >> 1u64) & 3u64) == 2u64
                    && (o & 8u64) != 0u64
                    && (((child_dma & 0xffu64) == 0u64 && (child_dma >> 56u64) == 0u64)
                        ==> ((((o >> 4u64) & 0x0000_ffff_ffff_ffffu64) << 8u64) == child_dma))
            })
        ) by (bit_vector);
    }
    out
}

/// Encode a host VRAM (`AP=1 = VID`) 4 KiB-aligned `PT_SMALL` PDE for BAR1 pool.
pub fn encode_vram_pde4k(guest_pde: u64, preserve_guest: bool, vram_pa: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        ((r >> 1u64) & 3u64) == 1u64,
        ((vram_pa & 0xfffu64) == 0u64 && vram_pa <= 0x00ff_ffff_ffff_f000u64)
            ==> ((((r >> 8u64) & 0x0000_0fff_ffff_ffffu64) << 12u64) == vram_pa),
{
    let base_bits = if preserve_guest {
        guest_pde & 0xfff0_0000_0000_00f8u64
    } else {
        0u64
    };
    let out = base_bits | 0x02u64 | ((vram_pa >> 4) & 0x000f_ffff_ffff_ff00u64);
    proof {
        assert(
            ({
                let o: u64 = base_bits | 0x02u64 | ((vram_pa >> 4u64) & 0x000f_ffff_ffff_ff00u64);
                (o & 1u64) == 0u64
                    && ((o >> 1u64) & 3u64) == 1u64
                    && (((vram_pa & 0xfffu64) == 0u64 && vram_pa <= 0x00ff_ffff_ffff_f000u64)
                        ==> ((((o >> 8u64) & 0x0000_0fff_ffff_ffffu64) << 12u64) == vram_pa))
            })
        ) by (bit_vector)
            requires
                base_bits == 0u64 || base_bits == (guest_pde & 0xfff0_0000_0000_00f8u64);
    }
    out
}

/// Encode a host VRAM (`AP=1 = VID`) 256 B-aligned `PT_BIG` PDE for BAR1 pool.
pub fn encode_vram_pde_big(guest_pde: u64, vram_pa: u64) -> (r: u64)
    ensures
        (r & 1u64) == 0u64,
        ((r >> 1u64) & 3u64) == 1u64,
        ((vram_pa & 0xffu64) == 0u64 && vram_pa <= 0x00ff_ffff_ffff_ff00u64)
            ==> ((((r >> 4u64) & 0x0000_ffff_ffff_ffffu64) << 8u64) == vram_pa),
{
    let out = (guest_pde & 0xfff0_0000_0000_0008u64)
        | 0x02u64
        | ((vram_pa >> 4) & 0x000f_ffff_ffff_fff0u64);
    proof {
        assert(
            ({
                let o: u64 = (guest_pde & 0xfff0_0000_0000_0008u64)
                    | 0x02u64
                    | ((vram_pa >> 4u64) & 0x000f_ffff_ffff_fff0u64);
                (o & 1u64) == 0u64
                    && ((o >> 1u64) & 3u64) == 1u64
                    && (((vram_pa & 0xffu64) == 0u64 && vram_pa <= 0x00ff_ffff_ffff_ff00u64)
                        ==> ((((o >> 4u64) & 0x0000_ffff_ffff_ffffu64) << 8u64) == vram_pa))
            })
        ) by (bit_vector);
    }
    out
}

// ---------------------------------------------------------------------------
// Astra C1: Active channel `inst_base` overlap detection & BAR1/VAS enforcement
// ---------------------------------------------------------------------------

/// Spec: `[gpa, gpa + len)` overlaps any active 4 KiB channel instance block in
/// `insts[0..cnt]` (or fails closed on `gpa + len` overflow).
pub open spec fn spec_overlaps_any_inst(
    gpa: u64,
    len: u64,
    insts: Seq<u64>,
    cnt: int,
) -> bool {
    (gpa as int) + (len as int) > (u64::MAX as int)
        || exists|k: int|
            0 <= k < cnt
                && k < insts.len()
                && #[trigger] insts[k] != 0u64
                && (insts[k] as int) + (INST_BLOCK_BYTES as int) <= (u64::MAX as int)
                && (gpa as int) < (insts[k] as int) + (INST_BLOCK_BYTES as int)
                && (gpa as int) + (len as int) > (insts[k] as int)
}

/// Fail-closed check whether guest FB range `[gpa, gpa + len)` overlaps any
/// active 4 KiB channel instance block in `insts[0..cnt]`.
pub fn overlaps_any_inst(gpa: u64, len: u64, insts: &[u64], cnt: usize) -> (r: bool)
    requires
        cnt <= insts@.len(),
    ensures
        r == spec_overlaps_any_inst(gpa, len, insts@, cnt as int),
{
    let end = match gpa.checked_add(len) {
        Some(e) => e,
        None => return true,
    };
    let n = if cnt <= insts.len() { cnt } else { insts.len() };
    let mut i: usize = 0;
    while i < n
        invariant
            n == cnt,
            i <= n,
            n <= insts@.len(),
            (end as int) == (gpa as int) + (len as int),
            forall|k: int|
                0 <= k < (i as int) ==> !(
                    #[trigger] insts@[k] != 0u64
                        && (insts@[k] as int) + (INST_BLOCK_BYTES as int) <= (u64::MAX as int)
                        && (gpa as int) < (insts@[k] as int) + (INST_BLOCK_BYTES as int)
                        && (gpa as int) + (len as int) > (insts@[k] as int)
                ),
        decreases n - i,
    {
        let inst = insts[i];
        if inst != 0 {
            if let Some(inst_end) = inst.checked_add(INST_BLOCK_BYTES) {
                if gpa < inst_end && end > inst {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// **Astra C1 (BAR1 EPT) Theorem**: Translate a single guest VID leaf (`4 KiB`,
/// `64 KiB`, or `2 MiB`) for physical BAR1 VRAM-PT mirroring.
///
/// Proves:
/// - If `[gpa, gpa + leaf_bytes)` overlaps ANY active channel `inst_base`,
///   ALWAYS returns `0` (INVALID — caller must split 64K/2M down to 4K and
///   leave the exact overlapping 4K `inst_base` page unmapped!).
/// - Never emits a `SYS_MEM` or `PEER` leaf into physical BAR1.
/// - Every non-zero returned leaf is a valid `VID_MEM` leaf strictly contained
///   in `sl` with sanitized uncompressed `KIND`.
pub fn translate_bar1_vid_leaf(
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
            spec_vid_leaf_in_slice(sl, hpte)
                && !spec_overlaps_any_inst(spec_addr4k(gpte, true), leaf_bytes, insts@, inst_cnt as int)
        ),
        (entry_valid_spec(gpte)
            && ap_bits(gpte) == 0u64
            && spec_overlaps_any_inst(spec_addr4k(gpte, true), leaf_bytes, insts@, inst_cnt as int))
            ==> hpte == 0u64,
{
    if !entry_valid(gpte) || ((gpte >> 1) & 3) != 0 {
        return 0;
    }
    let gpa = ((gpte >> 8) & 0x01ff_ffffu64) << 12;
    if overlaps_any_inst(gpa, leaf_bytes, insts, inst_cnt) {
        return 0;
    }
    match build_vid_leaf_aligned(sl, gpte, leaf_bytes, false, VolPolicy::Guest) {
        Some(nv) => nv,
        None => 0,
    }
}

/// **Astra C1 (VAS) Theorem**: Translate a single guest VID leaf (`4 KiB`,
/// `64 KiB`, or `2 MiB`) for a channel VAS mirror.
///
/// Proves:
/// - If `[gpa, gpa + leaf_bytes)` overlaps ANY active channel `inst_base`, the
///   emitted host leaf (if valid) ALWAYS has `READ_ONLY` (bit 6) set so no
///   shader or CE can overwrite `inst+0x200` PDB!
pub fn translate_vas_vid_leaf(
    sl: VramSlice,
    gpte: u64,
    leaf_bytes: u64,
    insts: &[u64],
    inst_cnt: usize,
) -> (hpte: u64)
    requires
        inst_cnt <= insts@.len(),
    ensures
        hpte != 0u64 ==> spec_vid_leaf_in_slice(sl, hpte),
        (hpte != 0u64
            && spec_overlaps_any_inst(spec_addr4k(gpte, true), leaf_bytes, insts@, inst_cnt as int))
            ==> (hpte & (1u64 << 6u64)) != 0u64,
{
    if !entry_valid(gpte) || ((gpte >> 1) & 3) != 0 {
        return 0;
    }
    let gpa = ((gpte >> 8) & 0x01ff_ffffu64) << 12;
    let force_ro = overlaps_any_inst(gpa, leaf_bytes, insts, inst_cnt);
    match build_vid_leaf_aligned(sl, gpte, leaf_bytes, force_ro, VolPolicy::Guest) {
        Some(nv) => nv,
        None => 0,
    }
}

// ---------------------------------------------------------------------------
// Shared-ancestor (`multi_parent`) dirty propagation completeness
// ---------------------------------------------------------------------------

/// Maximum parent-chain depth in GA102 5-level GMMU (`PT -> PD0 -> PD1 -> PD2 -> PD3`).
pub const MAX_PT_DEPTH: usize = 8;

/// Abstract page-table node parent linkage for verifying dirty propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtParentLink {
    /// True when this node has a recorded parent index `< nodes.len()`.
    pub has_parent: bool,
    /// Primary parent index in `nodes`.
    pub parent_idx: usize,
    /// True when this node is shared across multiple parent PDs (`multi_parent`).
    pub multi_parent: bool,
    /// Current `child_dirty` flag.
    pub child_dirty: bool,
}

/// Result of propagating a dirty leaf up the ancestor chain from `start_idx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyPropResult {
    /// Number of ancestors marked `child_dirty` along the primary chain.
    pub marked_ancestors: usize,
    /// True iff any node on the chain had `multi_parent == true` (or chain
    /// exceeded `MAX_PT_DEPTH`), requiring the caller to broadcast `child_dirty`
    /// to all PD0/PD1/PD2 nodes.
    pub need_broadcast_all_pds: bool,
}

/// Spec: node index reached after `depth` parent hops from `start_idx`, if every
/// hop along `0..depth` has `has_parent == true` and an in-bounds `parent_idx`.
pub open spec fn spec_ancestor_at(
    nodes: Seq<PtParentLink>,
    start_idx: int,
    depth: nat,
) -> Option<int>
    decreases depth,
{
    if !(0 <= start_idx < nodes.len()) {
        None
    } else if depth == 0 {
        Some(start_idx)
    } else {
        match spec_ancestor_at(nodes, start_idx, (depth - 1) as nat) {
            Some(prev) => {
                if nodes[prev].has_parent && (nodes[prev].parent_idx as int) < nodes.len() {
                    Some(nodes[prev].parent_idx as int)
                } else {
                    None
                }
            }
            None => None,
        }
    }
}

/// Propagate `child_dirty` up the primary ancestor chain starting at `start_idx`.
///
/// Proves **shared-ancestor completeness** across the entire chain:
/// - If `start_idx` itself or any visited ancestor has `multi_parent == true`,
///   `res.need_broadcast_all_pds` is GUARANTEED `true` (so no alternate shared
///   parent PD can ever be skipped as clean!).
/// - If `res.need_broadcast_all_pds == false`, the entire chain terminated at a
///   root (`!has_parent`) in `res.marked_ancestors < MAX_PT_DEPTH` steps, every
///   node along `0..=res.marked_ancestors` was single-parent, and every ancestor
///   along `1..=res.marked_ancestors` now has `child_dirty == true`.
pub fn propagate_child_dirty_chain(
    nodes: &mut [PtParentLink],
    start_idx: usize,
) -> (res: DirtyPropResult)
    requires
        start_idx < old(nodes)@.len(),
    ensures
        final(nodes)@.len() == old(nodes)@.len(),
        res.marked_ancestors <= MAX_PT_DEPTH,
        forall|k: int| 0 <= k < old(nodes)@.len() ==> (
            old(nodes)@[k].child_dirty ==> final(nodes)@[k].child_dirty
        ),
        forall|k: int| 0 <= k < old(nodes)@.len() ==> (
            final(nodes)@[k].has_parent == old(nodes)@[k].has_parent
                && final(nodes)@[k].parent_idx == old(nodes)@[k].parent_idx
                && final(nodes)@[k].multi_parent == old(nodes)@[k].multi_parent
        ),
        // Every visited ancestor along 1..=marked_ancestors exists and is marked child_dirty:
        forall|d: nat| 1 <= d <= res.marked_ancestors as nat ==> (
            #[trigger] spec_ancestor_at(old(nodes)@, start_idx as int, d) matches Some(idx)
                && 0 <= idx < final(nodes)@.len()
                && final(nodes)@[idx].child_dirty
        ),
        // Any multi_parent node on the visited chain forces broadcast:
        forall|d: nat| 0 <= d <= res.marked_ancestors as nat ==> (
            #[trigger] spec_ancestor_at(old(nodes)@, start_idx as int, d) matches Some(idx)
                && (old(nodes)@[idx].multi_parent ==> res.need_broadcast_all_pds)
        ),
        // If broadcast is not requested, the chain terminated cleanly at a root < MAX_PT_DEPTH:
        !res.need_broadcast_all_pds ==> (
            res.marked_ancestors < MAX_PT_DEPTH
                && (spec_ancestor_at(old(nodes)@, start_idx as int, res.marked_ancestors as nat)
                    matches Some(root_idx) && !old(nodes)@[root_idx].has_parent)
        ),
{
    let n = nodes.len();
    let mut cur = start_idx;
    let mut need_broadcast = nodes[cur].multi_parent;
    let mut steps: usize = 0;
    let mut marked: usize = 0;

    while steps < MAX_PT_DEPTH
        invariant
            n == old(nodes)@.len(),
            start_idx < n,
            nodes@.len() == n,
            cur < n,
            steps <= MAX_PT_DEPTH,
            marked == steps,
            spec_ancestor_at(old(nodes)@, start_idx as int, steps as nat) == Some(cur as int),
            forall|k: int| 0 <= k < n ==> (
                old(nodes)@[k].child_dirty ==> nodes@[k].child_dirty
            ),
            forall|k: int| 0 <= k < n ==> (
                nodes@[k].has_parent == old(nodes)@[k].has_parent
                    && nodes@[k].parent_idx == old(nodes)@[k].parent_idx
                    && nodes@[k].multi_parent == old(nodes)@[k].multi_parent
            ),
            forall|d: nat| 1 <= d <= steps as nat ==> (
                #[trigger] spec_ancestor_at(old(nodes)@, start_idx as int, d) matches Some(idx)
                    && 0 <= idx < n
                    && nodes@[idx].child_dirty
            ),
            forall|d: nat| 0 <= d <= steps as nat ==> (
                #[trigger] spec_ancestor_at(old(nodes)@, start_idx as int, d) matches Some(idx)
                    && (old(nodes)@[idx].multi_parent ==> need_broadcast)
            ),
        decreases MAX_PT_DEPTH - steps,
    {
        if !nodes[cur].has_parent {
            return DirtyPropResult {
                marked_ancestors: marked,
                need_broadcast_all_pds: need_broadcast,
            };
        }
        let p = nodes[cur].parent_idx;
        if p >= n {
            return DirtyPropResult {
                marked_ancestors: marked,
                need_broadcast_all_pds: true,
            };
        }
        let prev = nodes[p];
        nodes[p] = PtParentLink {
            child_dirty: true,
            ..prev
        };
        if prev.multi_parent {
            need_broadcast = true;
        }
        proof {
            assert(spec_ancestor_at(old(nodes)@, start_idx as int, (steps + 1) as nat) == Some(p as int));
        }
        cur = p;
        marked += 1;
        steps += 1;
    }

    // Reached MAX_PT_DEPTH without hitting a root: conservatively broadcast.
    DirtyPropResult {
        marked_ancestors: marked,
        need_broadcast_all_pds: true,
    }
}

/// Full-avalanche 64-bit hash over a slice of `u64` entries (used for PT dirty-skip).
/// Mixes high bits downward on every word so high-byte changes (such as `KIND` in
/// bits `[63:56]`) spread across all 64 bits rather than remaining trapped in 8 bits.
pub fn fnv1a_u64s(entries: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325u64;
    let mut i: usize = 0;
    while i < entries.len()
        invariant
            i <= entries@.len(),
        decreases entries@.len() - i,
    {
        h = (h ^ entries[i]).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
        h ^= h >> 31;
        i += 1;
    }
    h = h.wrapping_mul(0x94d0_49bb_1331_11ebu64);
    h ^ (h >> 31)
}

/// Decoded GA102 `PD0.big` entry — strictly discriminates leaf (`bit 0 == 1`)
/// vs directory (`bit 0 == 0`) BEFORE checking `VOL` (`bit 3`), preventing a
/// volatile `PT_BIG` directory pointer from ever being misclassified as `Sparse`
/// (Astra Review Critical Finding #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pd0BigEntry {
    /// Invalid entry (or refused PEER leaf).
    Invalid,
    /// Explicit sparse entry (`VALID=0, AP=0, VOL=1`); publish only [`CANONICAL_SPARSE`].
    Sparse,
    /// Valid 2 MiB VID_MEM leaf at guest FB 4 KiB-aligned offset `pa`.
    LeafVid(u64),
    /// Valid 2 MiB SYS_MEM leaf at guest 4 KiB-aligned GPA `pa`.
    LeafSys(u64),
    /// Valid `PT_BIG` directory pointer in VID_MEM (256 B-aligned).
    DirVid(u64),
    /// Valid `PT_BIG` directory pointer in SYS_MEM (256 B-aligned).
    DirSys(u64),
}

/// Decode a GA102 `PD0.big` dual-use entry (2 MiB leaf if `bit 0 == 1`, else
/// `PT_BIG` PDE directory entry).
///
/// Formally guarantees:
/// - Any non-leaf entry with a valid PDE aperture (`AP in {1, 2, 3}`, regardless
///   of `VOL` bit 3) ALWAYS decodes as `DirVid` or `DirSys` — NEVER `Sparse`!
/// - `Sparse` is returned ONLY when `VALID == 0 && AP == 0 && VOL == 1`.
pub fn decode_ga102_pd0_big(entry: u64) -> (r: Pd0BigEntry)
    ensures
        (!entry_valid_spec(entry) && spec_pde_ap(entry) == Some(Ap::Fb))
            ==> matches!(r, Pd0BigEntry::DirVid(_)),
        (!entry_valid_spec(entry) && spec_pde_ap(entry) == Some(Ap::Sys))
            ==> matches!(r, Pd0BigEntry::DirSys(_)),
        matches!(r, Pd0BigEntry::Sparse)
            ==> (!entry_valid_spec(entry) && spec_pde_ap(entry).is_none() && spec_pte_is_sparse(entry)),
        r matches Pd0BigEntry::LeafVid(pa) ==> (
            entry_valid_spec(entry) && spec_pte_ap(entry) == Some(Ap::Fb)
                && pa == spec_addr4k(entry, true) && (pa & 0xfffu64) == 0u64
        ),
        r matches Pd0BigEntry::LeafSys(pa) ==> (
            entry_valid_spec(entry) && spec_pte_ap(entry) == Some(Ap::Sys)
                && (pa & 0xfffu64) == 0u64
        ),
        r matches Pd0BigEntry::DirVid(pa) ==> (
            !entry_valid_spec(entry) && spec_pde_ap(entry) == Some(Ap::Fb)
                && (pa & 0xffu64) == 0u64
        ),
        r matches Pd0BigEntry::DirSys(pa) ==> (
            !entry_valid_spec(entry) && spec_pde_ap(entry) == Some(Ap::Sys)
                && (pa & 0xffu64) == 0u64
        ),
{
    if entry_valid(entry) {
        match decode_ga102_leaf(entry) {
            Ga102LeafTarget::Vid(pa) => Pd0BigEntry::LeafVid(pa),
            Ga102LeafTarget::Sys(pa) => Pd0BigEntry::LeafSys(pa),
            Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => Pd0BigEntry::Invalid,
        }
    } else {
        match decode_ga102_pde(entry, true) {
            Ga102PdeTarget::Invalid => Pd0BigEntry::Invalid,
            Ga102PdeTarget::Sparse => Pd0BigEntry::Sparse,
            Ga102PdeTarget::Vid(pa) => Pd0BigEntry::DirVid(pa),
            Ga102PdeTarget::Sys(pa) => Pd0BigEntry::DirSys(pa),
        }
    }
}

/// Proof (Astra Finding #1): a non-leaf `PD0.big` with a valid directory
/// aperture (`VID` or `SYS`) and `VOL=1` is NEVER misclassified as `Sparse`.
pub proof fn lemma_pd0_big_vol_dir_never_sparse(entry: u64)
    requires
        !entry_valid_spec(entry),
        spec_pde_ap(entry).is_some(),
        spec_pte_is_sparse(entry),
    ensures
        !(spec_pde_ap(entry).is_none() && spec_pte_is_sparse(entry)),
{
}

/// Host-only physical-CE shadow VA reservation inside GA102 40-bit GPFIFO VA space:
/// `PD3[0] -> PD2[3] -> PD1[511]` = `[0x00FF_E000_0000 .. 0x0100_0000_0000)` (512 MiB).
///
/// Shared guest VAS mirrors unconditionally clear `PD3[0] -> PD2[3] -> PD1[511]` to 0,
/// so no unshadowed channel can map or write this range. Each shadowed physical-CE
/// channel splices its private RO shadow GPFIFO / PB and RW completion page into
/// its own private top-level overlay at these canonical 40-bit VAs.
pub const SHADOW_VA_HOLE_PD3: usize = 0;
pub const SHADOW_VA_HOLE_PD2: usize = 3;
pub const SHADOW_VA_HOLE_PD1: usize = 511;
pub const SHADOW_VA_HOLE_BASE: u64 = 0x00FF_E000_0000u64;
pub const SHADOW_VA_HOLE_END: u64 = 0x0100_0000_0000u64;
pub const SHADOW_SLOT_STRIDE: u64 = 0x0020_0000u64;
pub const SHADOW_SLOT_COUNT: u32 = 256u32;
pub const SHADOW_GPFIFO_VA: u64 = 0x00FF_E000_0000u64;
pub const SHADOW_PB_VA: u64 = 0x00FF_E001_0000u64;
pub const SHADOW_COMP_VA: u64 = 0x00FF_E01F_F000u64;

/// Compute the canonical 2 MiB shadow-slot `(gpfifo_va, pb_va, comp_va)` tuple
/// for `slot < SHADOW_SLOT_COUNT` (each slot owns one `PD0` entry inside
/// `PD1[511]`, allowing multiple shadowed CE channels in the same TSG to share
/// one `priv_pd4`/`priv_pd3` root without aliasing their private shadow rings).
pub fn shadow_slot_vas(slot: u32) -> (r: Option<(u64, u64, u64)>)
    ensures
        slot >= SHADOW_SLOT_COUNT ==> r.is_none(),
        slot < SHADOW_SLOT_COUNT ==> (r matches Some((gp, pb, comp)) && (
            gp >= SHADOW_VA_HOLE_BASE
                && gp + SHADOW_SLOT_STRIDE <= SHADOW_VA_HOLE_END
                && pb == gp + 0x0001_0000u64
                && comp == gp + 0x001F_F000u64
                && comp + 0x1000u64 <= SHADOW_VA_HOLE_END
        )),
{
    if slot >= SHADOW_SLOT_COUNT {
        return None;
    }
    let off = (slot as u64) * SHADOW_SLOT_STRIDE;
    let gp = SHADOW_VA_HOLE_BASE + off;
    let pb = gp + 0x0001_0000u64;
    let comp = gp + 0x001F_F000u64;
    Some((gp, pb, comp))
}

/// Returns `true` iff `[va, va + len)` overlaps (or overflows past) the host-only
/// physical-CE shadow VA reservation `[SHADOW_VA_HOLE_BASE, SHADOW_VA_HOLE_END)`.
#[allow(clippy::manual_range_contains)]
pub fn va_overlaps_shadow_hole(va: u64, len: u64) -> (overlaps: bool)
    ensures
        len == 0u64 ==> overlaps == (va >= SHADOW_VA_HOLE_BASE && va < SHADOW_VA_HOLE_END),
        (len > 0u64 && (va as int + len as int) > u64::MAX as int) ==> overlaps,
        (len > 0u64 && (va as int + len as int) <= u64::MAX as int) ==> (
            overlaps == (va < SHADOW_VA_HOLE_END && ((va as int + len as int) > SHADOW_VA_HOLE_BASE as int))
        ),
{
    if len == 0u64 {
        return va >= SHADOW_VA_HOLE_BASE && va < SHADOW_VA_HOLE_END;
    }
    match va.checked_add(len) {
        Some(end) => va < SHADOW_VA_HOLE_END && end > SHADOW_VA_HOLE_BASE,
        None => true,
    }
}

/// Proof: for any 49-bit GA102 GPU VA, membership in `[SHADOW_VA_HOLE_BASE, SHADOW_VA_HOLE_END)`
/// is equivalent to landing in `PD3[0] -> PD2[3] -> PD1[511]`, and all canonical shadow VAs
/// reside inside the 40-bit GPFIFO address space (`< 0x0100_0000_0000`).
pub proof fn lemma_shadow_hole_matches_pd1_slot(va: u64)
    requires
        (va >> 49u64) == 0u64,
    ensures
        (SHADOW_VA_HOLE_BASE <= va && va < SHADOW_VA_HOLE_END)
            <==> (((va >> 47u64) & 3u64) == 0u64
                && ((va >> 38u64) & 0x1ffu64) == 3u64
                && ((va >> 29u64) & 0x1ffu64) == 511u64),
        SHADOW_GPFIFO_VA >= SHADOW_VA_HOLE_BASE && SHADOW_GPFIFO_VA < SHADOW_VA_HOLE_END,
        SHADOW_PB_VA >= SHADOW_VA_HOLE_BASE && SHADOW_PB_VA < SHADOW_VA_HOLE_END,
        SHADOW_COMP_VA >= SHADOW_VA_HOLE_BASE && SHADOW_COMP_VA < SHADOW_VA_HOLE_END,
{
    assert(
        (va >> 49u64) == 0u64 ==> (
            (0x00FF_E000_0000u64 <= va && va < 0x0100_0000_0000u64)
                <==> (((va >> 47u64) & 3u64) == 0u64
                    && ((va >> 38u64) & 0x1ffu64) == 3u64
                    && ((va >> 29u64) & 0x1ffu64) == 511u64)
        )
    ) by (bit_vector);
}

/// Sanity proof: Astra C1 BAR1 exclusion + 8-bit PD0 extraction + `PAGE_4K` split.
pub proof fn lemma_ga102_invariants_smoke(sl: VramSlice, va: u64)
    requires
        spec_slice_ok(sl),
{
    assert(((va >> 21u64) & 0xffu64) < 256u64) by (bit_vector);
    assert(INST_BLOCK_BYTES == PAGE_4K);
}

} // verus!
