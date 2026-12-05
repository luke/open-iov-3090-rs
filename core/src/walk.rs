//! Host-side GMMU VER2 walk of guest page tables and 2 MiB window snapshotting.
//!
//! Provenance: base walk copied from `open-iov-lab/rust-core/vgsp-core/src/walk.rs`
//! (commit `0eb349c`), extended with variable-size PD3 root walk (`walk_pd3_root`)
//! and 2 MiB window snapshotting (`snapshot_window_2m`) for the mirror diff engine.
//!
//! C: `bar1_walk_pd2` and `nv_vgpu_gmmu_v2_translate` (bar1_mmu.c:550-711),
//! used for guest BAR1 (CPU mmap/fault, VFIO read/write) and BAR2
//! (`vram_model.c`). Every entry the walk reads is guest data, so the
//! postconditions below hold for every possible page-table content: bad or
//! PEER apertures, IS_PTE bits at the wrong level, huge addresses, garbage.
#![allow(missing_docs)]

#[allow(clippy::wildcard_imports)] // spec items only exist under Verus
use crate::gmmu::*;
#[allow(clippy::wildcard_imports)]
use crate::range::*;
use vstd::prelude::*;

verus! {

/// Largest SYS address a walk can return: decoded SYS base (< 2^58) plus a
/// 2 MiB in-page offset.
pub const SYS_LEAF_MAX: u64 = 0x0400_0000_001f_efff;

/// `struct bar1_translation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tr {
    /// Unmapped (`BAR1_TGT_SPARSE`).
    Sparse,
    /// Offset into this guest's emulated vidmem (`BAR1_TGT_VIDMEM`).
    Vid(u64),
    /// Guest physical address (`BAR1_TGT_SYSMEM`).
    Sys(u64),
}

/// What the walk may read: `bar1_read_mem(vgpu, pa, ap, buf, 8 or 16)`.
/// `None` means the read failed (out of the guest's buffer, unmapped GPA).
///
/// Two levels of trust:
/// * If `stable()` holds, every read returns the fixed memory `r8`/`r16`
///   (a snapshot, or a test image). Only then is "the walk equals the
///   model" claimed.
/// * Isolation needs nothing from the reads. The walk's isolation
///   postconditions hold for *every* implementation, including one whose
///   `stable()` is false and whose reads return arbitrary values (a guest
///   rewriting its tables mid-walk). The C-callback adapter in
///   `vgsp-core-ffi` is such an implementation.
pub trait GuestMem {
    spec fn stable(&self) -> bool;

    spec fn r8(&self, ap: Ap, pa: u64) -> Option<u64>;

    spec fn r16(&self, ap: Ap, pa: u64) -> Option<(u64, u64)>;

    /// Read one 8-byte entry.
    fn read8(&self, ap: Ap, pa: u64) -> (r: Option<u64>)
        ensures
            self.stable() ==> r == self.r8(ap, pa),
    ;

    /// Read a 16-byte DUAL_PDE (big half first).
    fn read16(&self, ap: Ap, pa: u64) -> (r: Option<(u64, u64)>)
        ensures
            self.stable() ==> r == self.r16(ap, pa),
    ;
}

// ---------------------------------------------------------------------------
// The model (spec). Same shape as lean/OpenIov/Walk.lean.
// ---------------------------------------------------------------------------

/// A leaf: VID results are kept only below the FB size (C: `if (pa < fb_size)`).
pub open spec fn spec_leaf(fb: u64, lap: Ap, x: u64) -> Tr {
    match lap {
        Ap::Fb => if x < fb { Tr::Vid(x) } else { Tr::Sparse },
        Ap::Sys => Tr::Sys(x),
    }
}

/// Intermediate PDE: `if (!e || (e & 1)) return; ap = pde_ap(e); pa = addr; if (!pa) return;`
pub open spec fn spec_pde_next(e: u64) -> Option<(Ap, u64)> {
    if e == 0 || bit0(e) {
        None
    } else {
        match spec_pde_ap(e) {
            None => None,
            Some(ap) => {
                let pa = spec_addr4k(e, is_fb(ap));
                if pa == 0 { None } else { Some((ap, pa)) }
            },
        }
    }
}

/// A valid leaf PTE `pte` plus the in-page offset mask.
pub open spec fn spec_pte_leaf(pte: u64, off_in_page: u64) -> Option<(Ap, u64)> {
    if !bit0(pte) {
        None
    } else {
        match spec_pte_ap(pte) {
            None => None,
            Some(lap) => Some((lap, (spec_addr4k(pte, is_fb(lap)) + off_in_page) as u64)),
        }
    }
}

/// Step 1: 4 KiB PT_SMALL.
pub open spec fn spec_small<M: GuestMem>(m: &M, small: u64, off: u64) -> Option<(Ap, u64)> {
    if bit0(small) {
        None
    } else {
        match spec_pde_ap(small) {
            None => None,
            Some(sap) => {
                let pt = spec_addr4k(small, is_fb(sap));
                if pt == 0 {
                    None
                } else {
                    match m.r8(sap, (pt + ((off >> 12u64) & 0x1ffu64) * 8) as u64) {
                        None => None,
                        Some(pte) => spec_pte_leaf(pte, off & 0xfffu64),
                    }
                }
            },
        }
    }
}

/// Step 2: 2 MiB leaf in the big half.
pub open spec fn spec_huge(big: u64, off: u64) -> Option<(Ap, u64)> {
    spec_pte_leaf(big, off & 0x1f_ffffu64)
}

/// Step 3: 64 KiB PT_BIG.
pub open spec fn spec_bigpt<M: GuestMem>(m: &M, big: u64, off: u64) -> Option<(Ap, u64)> {
    if bit0(big) {
        None
    } else {
        match spec_pde_ap(big) {
            None => None,
            Some(bap) => {
                let pt = spec_big_addr(big, is_fb(bap));
                if pt == 0 {
                    None
                } else {
                    match m.r8(bap, (pt + ((off >> 16u64) & 0x1fu64) * 8) as u64) {
                        None => None,
                        Some(pte) => spec_pte_leaf(pte, off & 0xffffu64),
                    }
                }
            },
        }
    }
}

pub open spec fn spec_pd0<M: GuestMem>(m: &M, big: u64, small: u64, off: u64) -> Option<(Ap, u64)> {
    match spec_small(m, small, off) {
        Some(x) => Some(x),
        None => match spec_huge(big, off) {
            Some(x) => Some(x),
            None => spec_bigpt(m, big, off),
        },
    }
}

/// Table walk to a leaf, before the `pa < fb_size` filter.
///
/// One intended difference from C: if the *root* index `pd2 + idx * 8`
/// would wrap past 2^64, C wraps to a low address and reads there; Rust
/// stops (sparse). Lower levels cannot wrap (decoded addresses are < 2^58).
pub open spec fn spec_walk_raw<M: GuestMem>(m: &M, pd2: u64, ap2: Ap, off: u64) -> Option<(Ap, u64)> {
    if pd2 == 0 {
        None
    } else if pd2 as int + ((off >> 38u64) & 0x1ffu64) * 8 > u64::MAX as int {
        None
    } else {
        match m.r8(ap2, (pd2 + ((off >> 38u64) & 0x1ffu64) * 8) as u64) {
            None => None,
            Some(e2) => match spec_pde_next(e2) {
                None => None,
                Some((ap1, pd1)) => match m.r8(ap1, (pd1 + ((off >> 29u64) & 0x1ffu64) * 8) as u64) {
                    None => None,
                    Some(e1) => match spec_pde_next(e1) {
                        None => None,
                        Some((ap0, pd0)) => match m.r16(ap0, (pd0 + ((off >> 21u64) & 0xffu64) * 16) as u64) {
                            None => None,
                            Some((big, small)) => spec_pd0(m, big, small, off),
                        },
                    },
                },
            },
        }
    }
}

/// `bar1_walk_pd2`.
pub open spec fn spec_walk_pd2<M: GuestMem>(m: &M, fb: u64, pd2: u64, ap2: Ap, off: u64) -> Tr {
    match spec_walk_raw(m, pd2, ap2, off) {
        Some((lap, x)) => spec_leaf(fb, lap, x),
        None => Tr::Sparse,
    }
}

/// `nv_vgpu_gmmu_v2_translate`, by PDE3.
pub open spec fn spec_translate<M: GuestMem>(m: &M, fb: u64, pd3e: u64, va: u64) -> Tr {
    if pd3e == 0 || bit0(pd3e) || (va >> 47u64) != 0 {
        Tr::Sparse
    } else {
        match spec_pde_ap(pd3e) {
            None => Tr::Sparse,
            Some(ap) => spec_walk_pd2(m, fb, spec_addr4k(pd3e, is_fb(ap)), ap, va),
        }
    }
}

/// Isolation, stated on the model alone: for every memory, every root and
/// every offset, a VID result is inside this guest's FB and a SYS result is
/// a bounded guest physical address.
pub open spec fn isolated(t: Tr, fb: u64) -> bool {
    match t {
        Tr::Vid(pa) => pa < fb,
        Tr::Sys(pa) => pa <= SYS_LEAF_MAX,
        Tr::Sparse => true,
    }
}

pub open spec fn leaf_bounded(r: Option<(Ap, u64)>) -> bool {
    match r {
        Some((lap, x)) => x <= SYS_LEAF_MAX,
        None => true,
    }
}

proof fn lemma_pte_leaf_bounded(pte: u64, o: u64)
    requires
        o <= 0x1f_ffff,
    ensures
        leaf_bounded(spec_pte_leaf(pte, o)),
{
    crate::gmmu::lemma_addr4k(pte, true);
    crate::gmmu::lemma_addr4k(pte, false);
}

/// Each PD0 step's leaf is bounded, for any big/small entries and memory.
pub proof fn lemma_pd0_bounded<M: GuestMem>(m: &M, big: u64, small: u64, off: u64)
    ensures
        leaf_bounded(spec_pd0(m, big, small, off)),
{
    lemma_and_le(off, 0xfffu64);
    lemma_and_le(off, 0xffffu64);
    lemma_and_le(off, 0x1f_ffffu64);
    lemma_pte_leaf_bounded(big, off & 0x1f_ffffu64);
    if !bit0(small) {
        if let Some(sap) = spec_pde_ap(small) {
            let pt = spec_addr4k(small, is_fb(sap));
            if let Some(pte) = m.r8(sap, (pt + ((off >> 12u64) & 0x1ffu64) * 8) as u64) {
                lemma_pte_leaf_bounded(pte, off & 0xfffu64);
            }
        }
    }
    if !bit0(big) {
        if let Some(bap) = spec_pde_ap(big) {
            let pt = spec_big_addr(big, is_fb(bap));
            if let Some(pte) = m.r8(bap, (pt + ((off >> 16u64) & 0x1fu64) * 8) as u64) {
                lemma_pte_leaf_bounded(pte, off & 0xffffu64);
            }
        }
    }
}

/// Model-level isolation theorem (Lean: `walkPd2_vid_in_fb`, `leaf_sys`):
/// for every memory, root and offset.
pub proof fn lemma_walk_isolated<M: GuestMem>(m: &M, fb: u64, pd2: u64, ap2: Ap, off: u64)
    ensures
        isolated(spec_walk_pd2(m, fb, pd2, ap2, off), fb),
{
    if pd2 != 0 && pd2 as int + ((off >> 38u64) & 0x1ffu64) * 8 <= u64::MAX as int {
        if let Some(e2) = m.r8(ap2, (pd2 + ((off >> 38u64) & 0x1ffu64) * 8) as u64) {
            if let Some((ap1, pd1)) = spec_pde_next(e2) {
                if let Some(e1) = m.r8(ap1, (pd1 + ((off >> 29u64) & 0x1ffu64) * 8) as u64) {
                    if let Some((ap0, pd0)) = spec_pde_next(e1) {
                        if let Some((big, small)) = m.r16(ap0, (pd0 + ((off >> 21u64) & 0xffu64) * 16) as u64) {
                            lemma_pd0_bounded(m, big, small, off);
                        }
                    }
                }
            }
        }
    }
}

pub proof fn lemma_translate_isolated<M: GuestMem>(m: &M, fb: u64, pd3e: u64, va: u64)
    ensures
        isolated(spec_translate(m, fb, pd3e, va), fb),
{
    if !(pd3e == 0 || bit0(pd3e) || (va >> 47u64) != 0) {
        if let Some(ap) = spec_pde_ap(pd3e) {
            lemma_walk_isolated(m, fb, spec_addr4k(pd3e, is_fb(ap)), ap, va);
        }
    }
}

// ---------------------------------------------------------------------------
// The code (exec), proved equal to the model and panic/overflow-free.
// ---------------------------------------------------------------------------

/// Decode a valid leaf PTE and add the in-page offset (cannot wrap).
fn pte_leaf(pte: u64, off_in_page: u64) -> (r: Option<(Ap, u64)>)
    requires
        off_in_page <= 0x1f_ffff,
    ensures
        r == spec_pte_leaf(pte, off_in_page),
        leaf_bounded(r),
{
    if !entry_valid(pte) {
        return None;
    }
    match pte_ap(pte) {
        None => None,
        Some(lap) => {
            let base = addr4k(pte, ap_is_fb(lap));
            Some((lap, base + off_in_page))
        },
    }
}

fn pde_next(e: u64) -> (r: Option<(Ap, u64)>)
    ensures
        r == spec_pde_next(e),
        r matches Some((ap, pa)) ==> pa <= SYS_ADDR_MAX,
{
    if e == 0 || entry_valid(e) {
        return None;
    }
    match pde_ap(e) {
        None => None,
        Some(ap) => {
            let pa = addr4k(e, ap_is_fb(ap));
            if pa == 0 { None } else { Some((ap, pa)) }
        },
    }
}

fn small_step<M: GuestMem>(m: &M, small: u64, off: u64) -> (r: Option<(Ap, u64)>)
    ensures
        m.stable() ==> r == spec_small(m, small, off),
        leaf_bounded(r),
{
    if entry_valid(small) {
        return None;
    }
    match pde_ap(small) {
        None => None,
        Some(sap) => {
            let pt = addr4k(small, ap_is_fb(sap));
            if pt == 0 {
                return None;
            }
            let i = (off >> 12) & 0x1ff;
            proof { lemma_and_le(off >> 12u64, 0x1ffu64); }
            match m.read8(sap, pt + i * 8) {
                None => None,
                Some(pte) => {
                    proof { lemma_and_le(off, 0xfffu64); }
                    pte_leaf(pte, off & 0xfff)
                },
            }
        },
    }
}

fn big_step<M: GuestMem>(m: &M, big: u64, off: u64) -> (r: Option<(Ap, u64)>)
    ensures
        m.stable() ==> r == spec_bigpt(m, big, off),
        leaf_bounded(r),
{
    if entry_valid(big) {
        return None;
    }
    match pde_ap(big) {
        None => None,
        Some(bap) => {
            let pt = big_addr(big, ap_is_fb(bap));
            if pt == 0 {
                return None;
            }
            let i = (off >> 16) & 0x1f;
            proof { lemma_and_le(off >> 16u64, 0x1fu64); }
            match m.read8(bap, pt + i * 8) {
                None => None,
                Some(pte) => {
                    proof { lemma_and_le(off, 0xffffu64); }
                    pte_leaf(pte, off & 0xffff)
                },
            }
        },
    }
}

/// The three PD0 steps in C's order: PT_SMALL, 2 MiB leaf, PT_BIG.
fn pd0_step<M: GuestMem>(m: &M, big: u64, small: u64, off: u64) -> (r: Option<(Ap, u64)>)
    ensures
        m.stable() ==> r == spec_pd0(m, big, small, off),
        leaf_bounded(r),
{
    if let Some(x) = small_step(m, small, off) {
        return Some(x);
    }
    proof { lemma_and_le(off, 0x1f_ffffu64); }
    if let Some(x) = pte_leaf(big, off & 0x1f_ffff) {
        return Some(x);
    }
    big_step(m, big, off)
}

fn walk_raw<M: GuestMem>(m: &M, pd2: u64, ap2: Ap, off: u64) -> (r: Option<(Ap, u64)>)
    ensures
        m.stable() ==> r == spec_walk_raw(m, pd2, ap2, off),
        leaf_bounded(r),
{
    if pd2 == 0 {
        return None;
    }
    let i2 = (off >> 38) & 0x1ff;
    proof { lemma_and_le(off >> 38u64, 0x1ffu64); }
    let a2 = pd2.checked_add(i2 * 8)?;
    let e2 = m.read8(ap2, a2)?;
    let (ap1, pd1) = pde_next(e2)?;
    let i1 = (off >> 29) & 0x1ff;
    proof { lemma_and_le(off >> 29u64, 0x1ffu64); }
    let e1 = m.read8(ap1, pd1 + i1 * 8)?;
    let (ap0, pd0) = pde_next(e1)?;
    let i0 = (off >> 21) & 0xff;
    proof { lemma_and_le(off >> 21u64, 0xffu64); }
    let (big, small) = m.read16(ap0, pd0 + i0 * 16)?;
    pd0_step(m, big, small, off)
}

/// `bar1_walk_pd2(vgpu, pd2, ap, off, ...)` with `fb = fb_emul_size(vgpu)`.
///
/// For every guest memory and every input: never panics, never overflows,
/// a VID result is inside `[0, fb)` and a SYS result is below 2^58 + 2^21,
/// whatever the reads return. With stable memory it also equals the model.
pub fn walk_pd2<M: GuestMem>(m: &M, fb: u64, pd2: u64, ap2: Ap, off: u64) -> (r: Tr)
    ensures
        m.stable() ==> r == spec_walk_pd2(m, fb, pd2, ap2, off),
        isolated(r, fb),
        r matches Tr::Vid(pa) ==> pa < fb,
        r matches Tr::Sys(pa) ==> (pa as int) < 0x400_0000_0020_0000int,
{
    match walk_raw(m, pd2, ap2, off) {
        None => Tr::Sparse,
        Some((lap, x)) => match lap {
            Ap::Fb => if x < fb { Tr::Vid(x) } else { Tr::Sparse },
            Ap::Sys => Tr::Sys(x),
        },
    }
}

/// `nv_vgpu_gmmu_v2_translate(vgpu, pd3e, va, ...)` (BAR2 and any VER2 tree).
pub fn translate<M: GuestMem>(m: &M, fb: u64, pd3e: u64, va: u64) -> (r: Tr)
    ensures
        m.stable() ==> r == spec_translate(m, fb, pd3e, va),
        isolated(r, fb),
        r matches Tr::Vid(pa) ==> pa < fb,
        r matches Tr::Sys(pa) ==> (pa as int) < 0x400_0000_0020_0000int,
{
    if pd3e == 0 || entry_valid(pd3e) || (va >> 47) != 0 {
        return Tr::Sparse;
    }
    match pde_ap(pd3e) {
        None => Tr::Sparse,
        Some(ap) => walk_pd2(m, fb, addr4k(pd3e, ap_is_fb(ap)), ap, va),
    }
}

/// What one BAR1 VFIO chunk touches (bar1_mmu.c:1176-1192).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Nothing (sparse or refused).
    Nothing,
    /// `len` bytes at offset `pa` of this guest's FB buffer.
    Fb { pa: u64, len: u64 },
    /// `len` bytes at guest physical address `gpa`, resolved through this
    /// guest's own RAM record or VFIO container (trusted, see README).
    Sys { gpa: u64, len: u64 },
}

/// Exact meaning of one chunk (bar1_mmu.c:1176-1192): VID inside the FB
/// buffer becomes an FB access of exactly `chunk` bytes, VID that would run
/// past the buffer is refused, SYS is handed on as a GPA access of exactly
/// `chunk` bytes (its resolver checks the GPA against the guest's RAM),
/// sparse touches nothing.
pub open spec fn spec_chunk(t: Tr, fb: u64, chunk: u64) -> Access {
    match t {
        Tr::Vid(pa) => if in_range(pa, chunk, fb) { Access::Fb { pa, len: chunk } } else { Access::Nothing },
        Tr::Sys(gpa) => Access::Sys { gpa, len: chunk },
        Tr::Sparse => Access::Nothing,
    }
}

/// One chunk of a guest BAR1 access after translation.
pub fn bar1_chunk(t: Tr, fb: u64, chunk: u64) -> (r: Access)
    ensures
        r == spec_chunk(t, fb, chunk),
        r matches Access::Fb { pa, len } ==> in_range(pa, len, fb) && t == Tr::Vid(pa),
{
    match t {
        Tr::Vid(pa) => if range_ok(pa, chunk, fb) { Access::Fb { pa, len: chunk } } else { Access::Nothing },
        Tr::Sys(gpa) => Access::Sys { gpa, len: chunk },
        Tr::Sparse => Access::Nothing,
    }
}

/// One BAR1 VFIO chunk, translate + classify (Lean: `bar1Chunk_fb_in_range`):
/// any FB byte range it returns is inside the guest's FB buffer, whatever
/// the guest's page tables say. This describes the access; the copy itself
/// and the VFIO loop around it stay in C.
pub fn bar1_access<M: GuestMem>(m: &M, fb: u64, pd2: u64, ap2: Ap, cur: u64, chunk: u64) -> (r: Access)
    ensures
        m.stable() ==> r == spec_chunk(spec_walk_pd2(m, fb, pd2, ap2, cur), fb, chunk),
        r matches Access::Fb { pa, len } ==> in_range(pa, len, fb) && pa < fb,
        r matches Access::Sys { gpa, len } ==> len == chunk && (gpa as int) < 0x400_0000_0020_0000int,
{
    let t = walk_pd2(m, fb, pd2, ap2, cur);
    bar1_chunk(t, fb, chunk)
}

/// Maximum number of entries in a GMMU VER2 PD3 root table (bits `[55:47]`,
/// 9-bit index => 512 entries = 256 TiB VAS; GA102 uses up to 256 entries = 128 TiB).
pub const PD3_MAX_ENTRIES: u64 = 512;

/// Walk a variable-size PD3 root (`1 <= pdb_entries <= 512`, each entry covers 512 GiB).
///
/// Isolation holds for every memory (stable or hostile/racy) and every root geometry.
pub fn walk_pd3_root<M: GuestMem>(
    m: &M,
    fb: u64,
    pd3_root: u64,
    pd3_ap: Ap,
    pdb_entries: u64,
    va: u64,
) -> (r: Tr)
    ensures
        isolated(r, fb),
        r matches Tr::Vid(pa) ==> pa < fb,
        r matches Tr::Sys(pa) ==> (pa as int) < 0x400_0000_0020_0000int,
{
    if pd3_root == 0 || pdb_entries == 0 || pdb_entries > PD3_MAX_ENTRIES {
        return Tr::Sparse;
    }
    let i3 = va >> 47;
    if i3 >= pdb_entries {
        return Tr::Sparse;
    }
    let a3 = match pd3_root.checked_add(i3 * 8) {
        Some(a) => a,
        None => return Tr::Sparse,
    };
    let e3 = match m.read8(pd3_ap, a3) {
        Some(e) => e,
        None => return Tr::Sparse,
    };
    let (ap2, pd2) = match pde_next(e3) {
        Some(x) => x,
        None => return Tr::Sparse,
    };
    walk_pd2(m, fb, pd2, ap2, va)
}

/// Resolved single-snapshot view of one guest 2 MiB window (PD0 dual-entry).
///
/// Built by reading each guest page-table word **at most once** into private
/// host storage so the mirror diff engine never suffers a TOCTOU against guest
/// memory writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum WindowSnapshot {
    /// Window has no valid mapping (empty / unmapped PDE or unreadable table).
    Empty,
    /// Single 2 MiB huge leaf PTE (valid, non-PEER; 64 KiB/4 KiB tables absent).
    Huge2M(u64),
    /// 32 guest 64 KiB leaf PTEs (small 4 KiB PT absent, huge 2 MiB absent).
    Big64K([u64; 32]),
    /// 512 effective 4 KiB guest leaf PTEs (with GMMU VER2 PD0 precedence
    /// `PT_SMALL > HUGE_2M > PT_BIG` already resolved per 4 KiB slot).
    Small4K([u64; 512]),
}

/// Walk PD3 -> PD2 -> PD1 -> PD0 for the 2 MiB window at `va_2m` and return
/// the raw `(big, small)` DUAL_PDE pair, or `None` if any intermediate PDE is
/// absent/invalid.
pub fn resolve_pd0_pair<M: GuestMem>(
    m: &M,
    pd3_root: u64,
    pd3_ap: Ap,
    pdb_entries: u64,
    va_2m: u64,
) -> Option<(u64, u64)> {
    if pd3_root == 0 || pdb_entries == 0 || pdb_entries > PD3_MAX_ENTRIES {
        return None;
    }
    let i3 = va_2m >> 47;
    if i3 >= pdb_entries {
        return None;
    }
    let a3 = pd3_root.checked_add(i3 * 8)?;
    let e3 = m.read8(pd3_ap, a3)?;
    let (ap2, pd2) = pde_next(e3)?;
    let i2 = (va_2m >> 38) & 0x1ff;
    proof { lemma_and_le(va_2m >> 38u64, 0x1ffu64); }
    let e2 = m.read8(ap2, pd2 + i2 * 8)?;
    let (ap1, pd1) = pde_next(e2)?;
    let i1 = (va_2m >> 29) & 0x1ff;
    proof { lemma_and_le(va_2m >> 29u64, 0x1ffu64); }
    let e1 = m.read8(ap1, pd1 + i1 * 8)?;
    let (ap0, pd0) = pde_next(e1)?;
    let i0 = (va_2m >> 21) & 0xff;
    proof { lemma_and_le(va_2m >> 21u64, 0xffu64); }
    m.read16(ap0, pd0 + i0 * 16)
}

/// Read 32 64 KiB entries from a guest `PT_BIG` table once into a private array.
fn snapshot_big_table<M: GuestMem>(m: &M, bap: Ap, bpt: u64) -> [u64; 32]
    requires
        bpt <= SYS_BIG_MAX,
{
    let mut entries = [0u64; 32];
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            bpt <= SYS_BIG_MAX,
        decreases 32 - i,
    {
        let off = (i as u64) * 8;
        entries[i] = match m.read8(bap, bpt + off) {
            Some(v) => v,
            None => 0,
        };
        i += 1;
    }
    entries
}

/// Snapshot all effective guest leaf PTEs of one 2 MiB window at `va_2m`.
///
/// * If neither `PT_SMALL`, `HUGE_2M`, nor `PT_BIG` is valid, returns `Empty`.
/// * If only `HUGE_2M` is valid (no `PT_SMALL`), returns `Huge2M(big)`.
/// * If only `PT_BIG` is valid (no `PT_SMALL`, no `HUGE_2M`), snapshots the 32
///   64 KiB entries once into `Big64K`.
/// * If `PT_SMALL` is present, snapshots its 512 entries once and fills any
///   invalid small slot from `HUGE_2M` or `PT_BIG` (synthesized via
///   [`synth_4k_from_large`]) so PD0 precedence `PT_SMALL > HUGE_2M > PT_BIG`
///   matches [`walk_pd2`] on every 4 KiB page.
pub fn snapshot_window_2m<M: GuestMem>(
    m: &M,
    pd3_root: u64,
    pd3_ap: Ap,
    pdb_entries: u64,
    va_2m: u64,
) -> WindowSnapshot {
    let (big, small) = match resolve_pd0_pair(m, pd3_root, pd3_ap, pdb_entries, va_2m) {
        Some(pair) => pair,
        None => return WindowSnapshot::Empty,
    };

    let small_pt: Option<(Ap, u64)> = if entry_valid(small) {
        None
    } else {
        match pde_ap(small) {
            None => None,
            Some(sap) => {
                let pt = addr4k(small, ap_is_fb(sap));
                if pt == 0 { None } else { Some((sap, pt)) }
            },
        }
    };

    let huge_valid = entry_valid(big) && pte_ap(big).is_some();
    let big_pt: Option<(Ap, u64)> = if entry_valid(big) {
        None
    } else {
        match pde_ap(big) {
            None => None,
            Some(bap) => {
                let pt = big_addr(big, ap_is_fb(bap));
                if pt == 0 { None } else { Some((bap, pt)) }
            },
        }
    };

    let (sap, spt) = match small_pt {
        Some(x) => x,
        None => {
            if huge_valid {
                return WindowSnapshot::Huge2M(big);
            }
            if let Some((bap, bpt)) = big_pt {
                return WindowSnapshot::Big64K(snapshot_big_table(m, bap, bpt));
            }
            return WindowSnapshot::Empty;
        },
    };

    let (has_big_cache, big_cache) = if huge_valid {
        (false, [0u64; 32])
    } else {
        match big_pt {
            Some((bap, bpt)) => (true, snapshot_big_table(m, bap, bpt)),
            None => (false, [0u64; 32]),
        }
    };

    let mut out = [0u64; 512];
    let mut k: usize = 0;
    while k < 512
        invariant
            k <= 512,
            spt <= SYS_ADDR_MAX,
        decreases 512 - k,
    {
        let off = (k as u64) * 8;
        let spte = match m.read8(sap, spt + off) {
            Some(v) => v,
            None => 0,
        };
        if entry_valid(spte) && pte_ap(spte).is_some() {
            out[k] = spte;
        } else if huge_valid {
            out[k] = match synth_4k_from_large(big, k as u64) {
                Some(v) => v,
                None => 0,
            };
        } else if has_big_cache {
            let bpte = big_cache[k >> 4];
            if entry_valid(bpte) && pte_ap(bpte).is_some() {
                out[k] = match synth_4k_from_large(bpte, (k & 0xf) as u64) {
                    Some(v) => v,
                    None => 0,
                };
            } else if pte_is_sparse(spte) || pte_is_sparse(bpte) {
                out[k] = PTE_SPARSE;
            } else {
                out[k] = 0;
            }
        } else if pte_is_sparse(spte) {
            out[k] = PTE_SPARSE;
        } else {
            out[k] = 0;
        }
        k += 1;
    }
    WindowSnapshot::Small4K(out)
}

} // verus!
