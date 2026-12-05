//! Pure snapshot-based 2 MiB window mirror diff engine (SPEC I1 & I2).
//!
//! Operates exclusively on host-private page-table snapshots ([`WindowSnapshot`],
//! `[u64; 512]` for 4 KiB tables or `[u64; 32]` for 64 KiB big-page tables) so
//! guest page-table writes cannot cause TOCTOU races.
//!
//! Proved invariants (Verus, zero `assume`/`admit`/`external_body`):
//! * **SPEC I2 (Host VA hole):** every 2 MiB window overlapping
//!   `[HOST_VA_HOLE_START, HOST_VA_HOLE_END)` (`[4 GiB, 4.5 GiB)`) is refused
//!   with [`MirrorError::HostVaHole`].
//! * **SPEC I1 (Leaf isolation):** every resulting host leaf is `0`,
//!   [`PTE_SPARSE`], a validated VID leaf wholly inside `slice` with sanitized
//!   uncompressed kind, or a validated `SYS_COH` leaf (`VOL = 1`) backed by a
//!   host-pinned page owned by `owner`. Never PEER.
//! * **Council S4:** stale leaves (or VID leaves when `!slice_live`) are never
//!   retained by `defer_unmap`; unwalked windows are revoked via [`win_revoke`].
#![allow(missing_docs)]
#![allow(clippy::cast_lossless)]
#![allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines,
    clippy::similar_names
)]

#[allow(clippy::wildcard_imports)]
use crate::gmmu::*;
#[allow(clippy::wildcard_imports)]
use crate::kind::*;
#[allow(clippy::wildcard_imports)]
use crate::leaf::*;
#[allow(clippy::wildcard_imports)]
use crate::types::*;
use vstd::prelude::*;

verus! {

/// Number of 4 KiB leaf entries in one 2 MiB window.
pub const LEAVES_4K: usize = 512;
/// Number of 64 KiB big-page leaf entries in one 2 MiB window.
pub const LEAVES_64K: usize = 32;

/// Host-owned 4 KiB leaf table mirroring one 2 MiB guest window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostWindow4K {
    /// 2 MiB-aligned GPU virtual address of this window.
    pub va_2m: u64,
    /// Current host GMMU VER2 4 KiB leaves.
    pub leaves: [u64; LEAVES_4K],
    /// Mirror lifecycle generation when this window was last synced.
    pub generation: u64,
    /// Number of currently valid VID leaves in `leaves`.
    pub n_vid: u32,
    /// Number of currently valid SYS leaves in `leaves`.
    pub n_sys: u32,
}

/// Host-owned 64 KiB big-page leaf table mirroring one 2 MiB guest window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostWindow64K {
    /// 2 MiB-aligned GPU virtual address of this window.
    pub va_2m: u64,
    /// Current host GMMU VER2 64 KiB leaves.
    pub leaves: [u64; LEAVES_64K],
    /// Mirror lifecycle generation when this window was last synced.
    pub generation: u64,
    /// Number of currently valid VID leaves in `leaves`.
    pub n_vid: u32,
    /// Number of currently valid SYS leaves in `leaves`.
    pub n_sys: u32,
}

impl HostWindow4K {
    /// Create an empty (all-invalid) 4 KiB mirror window.
    pub fn empty(va_2m: u64, generation: u64) -> (r: Self)
        ensures
            r.va_2m == va_2m,
            r.generation == generation,
            r.n_vid == 0,
            r.n_sys == 0,
            forall|k: int| 0 <= k < LEAVES_4K as int ==> r.leaves@[k] == 0u64,
    {
        Self {
            va_2m,
            leaves: [0u64; LEAVES_4K],
            generation,
            n_vid: 0,
            n_sys: 0,
        }
    }
}

impl HostWindow64K {
    /// Create an empty (all-invalid) 64 KiB mirror window.
    pub fn empty(va_2m: u64, generation: u64) -> (r: Self)
        ensures
            r.va_2m == va_2m,
            r.generation == generation,
            r.n_vid == 0,
            r.n_sys == 0,
            forall|k: int| 0 <= k < LEAVES_64K as int ==> r.leaves@[k] == 0u64,
    {
        Self {
            va_2m,
            leaves: [0u64; LEAVES_64K],
            generation,
            n_vid: 0,
            n_sys: 0,
        }
    }
}

/// Hardware / runtime actions emitted by the mirror engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorOp {
    /// Commit or update the host SHARED_MANAGEMENT VAS PDE2 for `va_2m`.
    CommitPde2 { va_2m: u64, is_64k: bool },
    /// Issue a host MMU TLB invalidate for the 2 MiB window at `va_2m`.
    InvalidateTlb { va_2m: u64 },
    /// Retire a previously installed SYS leaf after TLB invalidation completes.
    RetireSysPin { old_leaf: u64 },
}

/// Error returned when a mirror diff request violates placement or slice guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorError {
    /// Window VA overlaps `[HOST_VA_HOLE_START, HOST_VA_HOLE_END)` (SPEC I2).
    HostVaHole,
    /// Window VA is not 2 MiB aligned or overflows `u64`.
    MisalignedVa,
    /// Guest VRAM slice failed `slice_ok`.
    InvalidSlice,
}

/// Summary of one 2 MiB window mirror diff or revocation pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorSummary {
    /// True if at least one leaf slot changed.
    pub changed: bool,
    /// True if any previously-valid leaf was removed or modified (must invalidate TLB).
    pub needs_invalidate: bool,
    /// Number of previously-valid SYS leaves removed or replaced.
    pub retired_sys_count: u32,
    /// Number of non-stale valid leaves kept for in-flight lanes under Council S4.
    pub kept_inflight_count: u32,
    /// Resulting count of valid VID leaves in this window.
    pub n_vid: u32,
    /// Resulting count of valid SYS leaves in this window.
    pub n_sys: u32,
}

impl MirrorSummary {
    /// Derive the commit and TLB-invalidate [`MirrorOp`]s implied by this summary.
    pub fn planned_ops(self, va_2m: u64, is_64k: bool) -> (Option<MirrorOp>, Option<MirrorOp>) {
        let commit = if self.changed {
            Some(MirrorOp::CommitPde2 { va_2m, is_64k })
        } else {
            None
        };
        let inv = if self.needs_invalidate {
            Some(MirrorOp::InvalidateTlb { va_2m })
        } else {
            None
        };
        (commit, inv)
    }
}

/// Resolver mapping a VM's guest physical address (GPA) to its host-pinned page.
///
/// Note: [`build_sys_leaf`] re-verifies `owner`, 4 KiB alignment, and `<= SYS_ADDR_MAX`
/// on every returned [`PinnedSysPage`], so isolation does not rely on the resolver
/// upholding those checks.
pub trait SysPinResolver {
    /// Ghost specification of the pinned page for `(owner, gpa)`.
    spec fn spec_resolve(&self, owner: OwnerKey, gpa: u64) -> Option<PinnedSysPage>;

    /// Resolve 4 KiB-aligned `gpa` for `owner`.
    fn resolve_pin(&self, owner: OwnerKey, gpa: u64) -> (r: Option<PinnedSysPage>)
        ensures
            r == self.spec_resolve(owner, gpa),
    ;
}

// ---------------------------------------------------------------------------
// Isolation specifications (SPEC I1 & I2)
// ---------------------------------------------------------------------------

/// Spec: `hpte` is a syntactically valid host `SYS_COH` leaf with `VOL = 1`,
/// no forbidden bits, and a sanitized uncompressed kind.
pub open spec fn spec_leaf_is_valid_sys(hpte: u64) -> bool {
    (hpte & PTE_VALID) != 0
        && ap_bits(hpte) == 2
        && (hpte & PTE_VOL) != 0
        && (hpte & !SYS_PTE_ALLOWED) == 0
        && is_uncompressed_kind(spec_pte_kind(hpte))
}

/// Spec: `hpte` is an isolated 4 KiB host leaf (invalid, sparse, in-slice VID,
/// or well-formed `SYS_COH`; never PEER, never out-of-slice VID).
pub open spec fn spec_host_leaf_4k_ok(sl: VramSlice, hpte: u64) -> bool {
    hpte == 0
        || hpte == PTE_SPARSE
        || (spec_vid_leaf_in_slice(sl, hpte) && is_uncompressed_kind(spec_pte_kind(hpte)))
        || spec_leaf_is_valid_sys(hpte)
}

/// Spec: `hpte` is an isolated 4 KiB host leaf AND any SYS leaf is backed by a
/// pinned page returned by `pins` for `owner` (full SPEC I1).
pub open spec fn spec_host_leaf_4k_pinned<P: SysPinResolver>(
    sl: VramSlice,
    owner: OwnerKey,
    pins: &P,
    hpte: u64,
) -> bool {
    hpte == 0
        || hpte == PTE_SPARSE
        || (spec_vid_leaf_in_slice(sl, hpte) && is_uncompressed_kind(spec_pte_kind(hpte)))
        || exists|gpa: u64, page: PinnedSysPage|
            pins.spec_resolve(owner, gpa) == Some(page)
                && spec_sys_leaf_for_page(page, owner, hpte)
}

/// Spec: `hpte` is an isolated 64 KiB host leaf (invalid, sparse, 64 KiB
/// in-slice VID, or 64 KiB-aligned `SYS_COH`; never PEER).
pub open spec fn spec_host_leaf_64k_ok(sl: VramSlice, hpte: u64) -> bool {
    hpte == 0
        || hpte == PTE_SPARSE
        || (spec_vid_leaf_64k_in_slice(sl, hpte) && is_uncompressed_kind(spec_pte_kind(hpte)))
        || (spec_leaf_is_valid_sys(hpte) && (spec_addr4k(hpte, false) & PAGE_64K_MASK) == 0)
}

/// Spec: `hpte` is an isolated 64 KiB host leaf AND any SYS leaf is backed by
/// 16 contiguous 4 KiB pinned pages returned by `pins` for `owner`.
pub open spec fn spec_host_leaf_64k_pinned<P: SysPinResolver>(
    sl: VramSlice,
    owner: OwnerKey,
    pins: &P,
    hpte: u64,
) -> bool {
    hpte == 0
        || hpte == PTE_SPARSE
        || (spec_vid_leaf_64k_in_slice(sl, hpte) && is_uncompressed_kind(spec_pte_kind(hpte)))
        || exists|gpa: u64, p0: PinnedSysPage|
            pins.spec_resolve(owner, gpa) == Some(p0)
                && (p0.hpa & PAGE_64K_MASK) == 0
                && p0.hpa <= SYS_ADDR_MAX - (PAGE_64K - PAGE_4K)
                && spec_sys_leaf_for_page(p0, owner, hpte)
                && (forall|j: u64| 0 <= j < 16 ==> (
                    exists|pj: PinnedSysPage|
                        #[trigger] pins.spec_resolve(owner, (gpa + j * PAGE_4K) as u64) == Some(pj)
                            && pj.owner == owner
                            && pj.hpa == (p0.hpa + j * PAGE_4K) as u64
                ))
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn arr_set<T: Copy, const N: usize>(a: &mut [T; N], i: usize, v: T)
    ensures
        i < N ==> final(a)@ == old(a)@.update(i as int, v),
        i >= N ==> final(a)@ == old(a)@,
{
    if i < N {
        a[i] = v;
    }
}

fn sys_leaf_syntax_ok(hpte: u64) -> (r: bool)
    ensures
        r == spec_leaf_is_valid_sys(hpte),
{
    (hpte & PTE_VALID) != 0
        && ((hpte >> 1) & 3) == 2
        && (hpte & PTE_VOL) != 0
        && (hpte & !SYS_PTE_ALLOWED) == 0
        && pte_kind(hpte) <= KIND_GENERIC
}

fn sys_leaf_64k_syntax_ok(hpte: u64) -> (r: bool)
    ensures
        r == (spec_leaf_is_valid_sys(hpte) && (spec_addr4k(hpte, false) & PAGE_64K_MASK) == 0),
{
    sys_leaf_syntax_ok(hpte) && (addr4k(hpte, false) & PAGE_64K_MASK) == 0
}

fn check_window_placement(va_2m: u64, slice: VramSlice) -> (r: Result<(), MirrorError>)
    ensures
        r.is_ok() ==> (
            (va_2m & WIN_2M_MASK) == 0
                && va_2m <= u64::MAX - WIN_2M
                && !spec_in_host_va_hole(va_2m, WIN_2M)
                && spec_slice_ok(slice)
        ),
{
    if (va_2m & WIN_2M_MASK) != 0 || va_2m > u64::MAX - WIN_2M {
        return Err(MirrorError::MisalignedVa);
    }
    if window_in_host_va_hole(va_2m) {
        return Err(MirrorError::HostVaHole);
    }
    if !slice_ok(slice) {
        return Err(MirrorError::InvalidSlice);
    }
    Ok(())
}

proof fn lemma_zero_and_sparse_not_vid()
    ensures
        !bit0(0u64),
        !bit0(PTE_SPARSE),
{
    assert(!bit0(0u64)) by (bit_vector);
    assert(!bit0(PTE_SPARSE)) by (bit_vector);
}

/// Build the desired 4 KiB host leaf for one guest 4 KiB PTE `gpte`.
fn translate_guest_leaf_4k<P: SysPinResolver>(
    owner: OwnerKey,
    slice: VramSlice,
    gpte: u64,
    pins: &P,
    vol_policy: VolPolicy,
    slice_live: bool,
) -> (r: u64)
    requires
        spec_slice_ok(slice),
    ensures
        spec_host_leaf_4k_ok(slice, r),
        spec_host_leaf_4k_pinned(slice, owner, pins, r),
        !slice_live ==> !(bit0(r) && (r & PTE_AP_MASK) == PTE_AP_VIDEO),
{
    proof { lemma_zero_and_sparse_not_vid(); }
    if entry_valid(gpte) {
        match pte_ap(gpte) {
            Some(Ap::Fb) => {
                if slice_live {
                    match build_vid_leaf(slice, gpte, vol_policy) {
                        Some(hpte) => hpte,
                        None => 0,
                    }
                } else {
                    0
                }
            },
            Some(Ap::Sys) => {
                let gpa = addr4k(gpte, false);
                match pins.resolve_pin(owner, gpa) {
                    Some(page) => match build_sys_leaf(page, owner, gpte) {
                        Some(hpte) => {
                            proof {
                                assert((hpte & PTE_AP_MASK) != PTE_AP_VIDEO) by (bit_vector)
                                    requires ((hpte >> 1u64) & 3u64) == 2u64;
                            }
                            hpte
                        },
                        None => {
                            proof { assert(!bit0(0u64)) by (bit_vector); }
                            0
                        },
                    },
                    None => {
                        proof { assert(!bit0(0u64)) by (bit_vector); }
                        0
                    },
                }
            },
            None => {
                proof { assert(!bit0(0u64)) by (bit_vector); }
                0
            },
        }
    } else if pte_is_sparse(gpte) {
        proof { assert(!bit0(PTE_SPARSE)) by (bit_vector); }
        PTE_SPARSE
    } else {
        proof { assert(!bit0(0u64)) by (bit_vector); }
        0
    }
}

/// Verify that 16 consecutive 4 KiB pages `[gpa, gpa + 64 KiB)` are all pinned
/// for `owner` and physically contiguous starting at a 64 KiB-aligned HPA.
#[verifier::loop_isolation(false)]
fn resolve_sys_pin_64k<P: SysPinResolver>(
    pins: &P,
    owner: OwnerKey,
    gpa: u64,
) -> (r: Option<PinnedSysPage>)
    ensures
        r matches Some(p0) ==> (
            p0.owner == owner
                && (p0.hpa & PAGE_64K_MASK) == 0
                && (p0.hpa & PAGE_4K_MASK) == 0
                && p0.hpa <= SYS_ADDR_MAX - (PAGE_64K - PAGE_4K)
                && pins.spec_resolve(owner, gpa) == Some(p0)
                && forall|j: u64| 0 <= j < 16 ==> (
                    exists|pj: PinnedSysPage|
                        #[trigger] pins.spec_resolve(owner, (gpa + j * PAGE_4K) as u64) == Some(pj)
                            && pj.owner == owner
                            && pj.hpa == (p0.hpa + j * PAGE_4K) as u64
                )
        ),
{
    if (gpa & PAGE_64K_MASK) != 0 || gpa > SYS_ADDR_MAX - (PAGE_64K - PAGE_4K) {
        return None;
    }
    let p0 = match pins.resolve_pin(owner, gpa) {
        Some(p) => p,
        None => return None,
    };
    if !owner_eq(p0.owner, owner)
        || (p0.hpa & PAGE_64K_MASK) != 0
        || p0.hpa > SYS_ADDR_MAX - (PAGE_64K - PAGE_4K)
    {
        return None;
    }
    proof {
        let h0 = p0.hpa;
        assert((h0 & 0xffffu64) == 0u64 ==> (h0 & 0xfffu64) == 0u64) by (bit_vector);
    }
    let mut j: u64 = 1;
    while j < 16
        invariant
            1 <= j <= 16,
            p0.owner == owner,
            (p0.hpa & PAGE_64K_MASK) == 0,
            (p0.hpa & PAGE_4K_MASK) == 0,
            p0.hpa <= SYS_ADDR_MAX - (PAGE_64K - PAGE_4K),
            gpa <= SYS_ADDR_MAX - (PAGE_64K - PAGE_4K),
            pins.spec_resolve(owner, gpa) == Some(p0),
            forall|k: u64| 0 <= k < j ==> (
                exists|pk: PinnedSysPage|
                    #[trigger] pins.spec_resolve(owner, (gpa + k * PAGE_4K) as u64) == Some(pk)
                        && pk.owner == owner
                        && pk.hpa == (p0.hpa + k * PAGE_4K) as u64
            ),
        decreases 16 - j,
    {
        let off = j * PAGE_4K;
        let pj = match pins.resolve_pin(owner, gpa + off) {
            Some(p) => p,
            None => return None,
        };
        if !owner_eq(pj.owner, owner) || pj.hpa != p0.hpa + off {
            return None;
        }
        j += 1;
    }
    Some(p0)
}

/// Build the desired 64 KiB host leaf for one guest 64 KiB PTE `gpte`.
fn translate_guest_leaf_64k<P: SysPinResolver>(
    owner: OwnerKey,
    slice: VramSlice,
    gpte: u64,
    pins: &P,
    vol_policy: VolPolicy,
    slice_live: bool,
) -> (r: u64)
    requires
        spec_slice_ok(slice),
    ensures
        spec_host_leaf_64k_ok(slice, r),
        spec_host_leaf_64k_pinned(slice, owner, pins, r),
        !slice_live ==> !(bit0(r) && (r & PTE_AP_MASK) == PTE_AP_VIDEO),
{
    proof { lemma_zero_and_sparse_not_vid(); }
    if entry_valid(gpte) {
        match pte_ap(gpte) {
            Some(Ap::Fb) => {
                if slice_live {
                    match build_vid_leaf_64k(slice, gpte, vol_policy) {
                        Some(hpte) => hpte,
                        None => 0,
                    }
                } else {
                    0
                }
            },
            Some(Ap::Sys) => {
                let gpa = addr4k(gpte, false);
                match resolve_sys_pin_64k(pins, owner, gpa) {
                    Some(p0) => match build_sys_leaf(p0, owner, gpte) {
                        Some(hpte) => {
                            proof {
                                assert((hpte & PTE_AP_MASK) != PTE_AP_VIDEO) by (bit_vector)
                                    requires ((hpte >> 1u64) & 3u64) == 2u64;
                            }
                            hpte
                        },
                        None => 0,
                    },
                    None => 0,
                }
            },
            None => 0,
        }
    } else if pte_is_sparse(gpte) {
        PTE_SPARSE
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Public mirror diff & revocation entry points
// ---------------------------------------------------------------------------

/// Expand a single 2 MiB guest leaf PTE (`WindowSnapshot::Huge2M`) into 32
/// consecutive 64 KiB guest leaf PTEs for [`diff_window_64k`].
#[verifier::loop_isolation(false)]
pub fn expand_huge_2m_to_64k(huge_pte: u64) -> [u64; LEAVES_64K] {
    let mut out = [0u64; LEAVES_64K];
    if pte_is_sparse(huge_pte) {
        let mut i: usize = 0;
        while i < LEAVES_64K
            invariant
                i <= LEAVES_64K,
            decreases LEAVES_64K - i,
        {
            out[i] = PTE_SPARSE;
            i += 1;
        }
        return out;
    }
    if !entry_valid(huge_pte) || pte_ap(huge_pte).is_none() {
        return out;
    }
    let mut i: usize = 0;
    while i < LEAVES_64K
        invariant
            i <= LEAVES_64K,
        decreases LEAVES_64K - i,
    {
        let sub_4k = (i as u64) * 16;
        out[i] = match synth_4k_from_large(huge_pte, sub_4k) {
            Some(v) => v,
            None => 0,
        };
        i += 1;
    }
    out
}

/// Diff a 512-entry 4 KiB guest snapshot against `prev`, updating `prev` in
/// place and enforcing SPEC I1, SPEC I2, and Council S4.
///
/// # Errors
/// Returns [`MirrorError::HostVaHole`] if `va_2m` overlaps `[4 GiB, 4.5 GiB)`,
/// [`MirrorError::MisalignedVa`] if `va_2m` is not 2 MiB aligned or overflows,
/// or [`MirrorError::InvalidSlice`] if `slice` fails `slice_ok`.
#[verifier::loop_isolation(false)]
pub fn diff_window_4k<P: SysPinResolver>(
    owner: OwnerKey,
    slice: VramSlice,
    va_2m: u64,
    snap_4k: &[u64; LEAVES_4K],
    prev: &mut HostWindow4K,
    pins: &P,
    vol_policy: VolPolicy,
    defer_unmap: bool,
    slice_live: bool,
    stale_gen: bool,
) -> (r: Result<MirrorSummary, MirrorError>)
    ensures
        r matches Ok(sum) ==> (
            !spec_in_host_va_hole(va_2m, WIN_2M)
                && spec_slice_ok(slice)
                && final(prev).va_2m == va_2m
                && final(prev).n_vid == sum.n_vid
                && final(prev).n_sys == sum.n_sys
                && sum.n_vid <= LEAVES_4K as u32
                && sum.n_sys <= LEAVES_4K as u32
                && (forall|k: int| 0 <= k < LEAVES_4K as int ==>
                    spec_host_leaf_4k_ok(slice, #[trigger] final(prev).leaves@[k]))
                && ((!slice_live) ==> forall|k: int| 0 <= k < LEAVES_4K as int ==>
                    !(bit0(#[trigger] final(prev).leaves@[k])
                        && (final(prev).leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO))
                && (((!defer_unmap || stale_gen)
                    || forall|k: int| 0 <= k < LEAVES_4K as int ==>
                        spec_host_leaf_4k_pinned(slice, owner, pins, #[trigger] old(prev).leaves@[k]))
                    ==> forall|k: int| 0 <= k < LEAVES_4K as int ==>
                        spec_host_leaf_4k_pinned(slice, owner, pins, #[trigger] final(prev).leaves@[k]))
        ),
        r.is_err() ==> *final(prev) == *old(prev),
{
    match check_window_placement(va_2m, slice) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }

    proof { lemma_zero_and_sparse_not_vid(); }
    let mut changed = false;
    let mut needs_invalidate = false;
    let mut retired_sys_count: u32 = 0;
    let mut kept_inflight_count: u32 = 0;
    let mut n_vid: u32 = 0;
    let mut n_sys: u32 = 0;

    let mut i: usize = 0;
    while i < LEAVES_4K
        invariant
            i <= LEAVES_4K,
            n_vid <= i as u32,
            n_sys <= i as u32,
            n_vid as usize + n_sys as usize <= i,
            retired_sys_count <= i as u32,
            kept_inflight_count <= i as u32,
            forall|k: int| i as int <= k < LEAVES_4K as int ==>
                #[trigger] prev.leaves@[k] == old(prev).leaves@[k],
            forall|k: int| 0 <= k < i as int ==>
                spec_host_leaf_4k_ok(slice, #[trigger] prev.leaves@[k]),
            (!slice_live) ==> forall|k: int| 0 <= k < i as int ==>
                !(bit0(#[trigger] prev.leaves@[k])
                    && (prev.leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO),
            ((!defer_unmap || stale_gen)
                || forall|k: int| 0 <= k < LEAVES_4K as int ==>
                    spec_host_leaf_4k_pinned(slice, owner, pins, #[trigger] old(prev).leaves@[k]))
                ==> forall|k: int| 0 <= k < i as int ==>
                    spec_host_leaf_4k_pinned(slice, owner, pins, #[trigger] prev.leaves@[k]),
        decreases LEAVES_4K - i,
    {
        let desired = translate_guest_leaf_4k(
            owner,
            slice,
            snap_4k[i],
            pins,
            vol_policy,
            slice_live,
        );
        let old_leaf = prev.leaves[i];
        let old_valid = entry_valid(old_leaf);
        let old_is_vid = old_valid && (old_leaf & PTE_AP_MASK) == PTE_AP_VIDEO;
        let old_is_sys = sys_leaf_syntax_ok(old_leaf);
        let old_any_sys = old_valid && match pte_ap(old_leaf) {
            Some(ap) => !ap_is_fb(ap),
            None => false,
        };
        let old_vid_ok = old_is_vid
            && slice_live
            && vid_leaf_in_slice(slice, old_leaf)
            && pte_kind(old_leaf) <= KIND_GENERIC;
        let slot_stale = stale_gen || !(old_vid_ok || old_is_sys);

        let keep = desired != old_leaf && keep_inflight(defer_unmap, old_valid, slot_stale);
        let final_leaf = if keep {
            kept_inflight_count += 1;
            proof {
                if !slice_live {
                    assert(old_is_sys);
                    assert((old_leaf & PTE_AP_MASK) != PTE_AP_VIDEO) by (bit_vector)
                        requires ((old_leaf >> 1u64) & 3u64) == 2u64;
                }
            }
            old_leaf
        } else {
            desired
        };

        if final_leaf != old_leaf {
            changed = true;
            if old_valid {
                needs_invalidate = true;
            }
            if old_any_sys {
                retired_sys_count += 1;
            }
            arr_set(&mut prev.leaves, i, final_leaf);
        }

        if entry_valid(final_leaf) {
            if (final_leaf & PTE_AP_MASK) == PTE_AP_VIDEO {
                n_vid += 1;
            } else {
                n_sys += 1;
            }
        }
        i += 1;
    }

    prev.va_2m = va_2m;
    prev.n_vid = n_vid;
    prev.n_sys = n_sys;

    Ok(MirrorSummary {
        changed,
        needs_invalidate,
        retired_sys_count,
        kept_inflight_count,
        n_vid,
        n_sys,
    })
}

/// Diff a 32-entry 64 KiB big-page guest snapshot against `prev`, updating
/// `prev` in place and enforcing SPEC I1, SPEC I2, and Council S4.
///
/// Use with `WindowSnapshot::Big64K` directly or after [`expand_huge_2m_to_64k`]
/// for `WindowSnapshot::Huge2M` (16x fewer PTEs than a 4 KiB table).
///
/// # Errors
/// Returns [`MirrorError::HostVaHole`] if `va_2m` overlaps `[4 GiB, 4.5 GiB)`,
/// [`MirrorError::MisalignedVa`] if `va_2m` is not 2 MiB aligned or overflows,
/// or [`MirrorError::InvalidSlice`] if `slice` fails `slice_ok`.
#[verifier::loop_isolation(false)]
pub fn diff_window_64k<P: SysPinResolver>(
    owner: OwnerKey,
    slice: VramSlice,
    va_2m: u64,
    snap_64k: &[u64; LEAVES_64K],
    prev: &mut HostWindow64K,
    pins: &P,
    vol_policy: VolPolicy,
    defer_unmap: bool,
    slice_live: bool,
    stale_gen: bool,
) -> (r: Result<MirrorSummary, MirrorError>)
    ensures
        r matches Ok(sum) ==> (
            !spec_in_host_va_hole(va_2m, WIN_2M)
                && spec_slice_ok(slice)
                && final(prev).va_2m == va_2m
                && final(prev).n_vid == sum.n_vid
                && final(prev).n_sys == sum.n_sys
                && sum.n_vid <= LEAVES_64K as u32
                && sum.n_sys <= LEAVES_64K as u32
                && (forall|k: int| 0 <= k < LEAVES_64K as int ==>
                    spec_host_leaf_64k_ok(slice, #[trigger] final(prev).leaves@[k]))
                && ((!slice_live) ==> forall|k: int| 0 <= k < LEAVES_64K as int ==>
                    !(bit0(#[trigger] final(prev).leaves@[k])
                        && (final(prev).leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO))
                && (((!defer_unmap || stale_gen)
                    || forall|k: int| 0 <= k < LEAVES_64K as int ==>
                        spec_host_leaf_64k_pinned(slice, owner, pins, #[trigger] old(prev).leaves@[k]))
                    ==> forall|k: int| 0 <= k < LEAVES_64K as int ==>
                        spec_host_leaf_64k_pinned(slice, owner, pins, #[trigger] final(prev).leaves@[k]))
        ),
        r.is_err() ==> *final(prev) == *old(prev),
{
    match check_window_placement(va_2m, slice) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }

    proof { lemma_zero_and_sparse_not_vid(); }
    let mut changed = false;
    let mut needs_invalidate = false;
    let mut retired_sys_count: u32 = 0;
    let mut kept_inflight_count: u32 = 0;
    let mut n_vid: u32 = 0;
    let mut n_sys: u32 = 0;

    let mut i: usize = 0;
    while i < LEAVES_64K
        invariant
            i <= LEAVES_64K,
            n_vid <= i as u32,
            n_sys <= i as u32,
            n_vid as usize + n_sys as usize <= i,
            retired_sys_count <= i as u32,
            kept_inflight_count <= i as u32,
            forall|k: int| i as int <= k < LEAVES_64K as int ==>
                #[trigger] prev.leaves@[k] == old(prev).leaves@[k],
            forall|k: int| 0 <= k < i as int ==>
                spec_host_leaf_64k_ok(slice, #[trigger] prev.leaves@[k]),
            (!slice_live) ==> forall|k: int| 0 <= k < i as int ==>
                !(bit0(#[trigger] prev.leaves@[k])
                    && (prev.leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO),
            ((!defer_unmap || stale_gen)
                || forall|k: int| 0 <= k < LEAVES_64K as int ==>
                    spec_host_leaf_64k_pinned(slice, owner, pins, #[trigger] old(prev).leaves@[k]))
                ==> forall|k: int| 0 <= k < i as int ==>
                    spec_host_leaf_64k_pinned(slice, owner, pins, #[trigger] prev.leaves@[k]),
        decreases LEAVES_64K - i,
    {
        let desired = translate_guest_leaf_64k(
            owner,
            slice,
            snap_64k[i],
            pins,
            vol_policy,
            slice_live,
        );
        let old_leaf = prev.leaves[i];
        let old_valid = entry_valid(old_leaf);
        let old_is_vid = old_valid && (old_leaf & PTE_AP_MASK) == PTE_AP_VIDEO;
        let old_is_sys = sys_leaf_64k_syntax_ok(old_leaf);
        let old_any_sys = old_valid && match pte_ap(old_leaf) {
            Some(ap) => !ap_is_fb(ap),
            None => false,
        };
        let old_vid_ok = old_is_vid
            && slice_live
            && vid_leaf_64k_in_slice(slice, old_leaf)
            && pte_kind(old_leaf) <= KIND_GENERIC;
        let slot_stale = stale_gen || !(old_vid_ok || old_is_sys);

        let keep = desired != old_leaf && keep_inflight(defer_unmap, old_valid, slot_stale);
        let final_leaf = if keep {
            kept_inflight_count += 1;
            proof {
                if !slice_live {
                    assert(old_is_sys);
                    assert((old_leaf & PTE_AP_MASK) != PTE_AP_VIDEO) by (bit_vector)
                        requires ((old_leaf >> 1u64) & 3u64) == 2u64;
                }
            }
            old_leaf
        } else {
            desired
        };

        if final_leaf != old_leaf {
            changed = true;
            if old_valid {
                needs_invalidate = true;
            }
            if old_any_sys {
                retired_sys_count += 1;
            }
            arr_set(&mut prev.leaves, i, final_leaf);
        }

        if entry_valid(final_leaf) {
            if (final_leaf & PTE_AP_MASK) == PTE_AP_VIDEO {
                n_vid += 1;
            } else {
                n_sys += 1;
            }
        }
        i += 1;
    }

    prev.va_2m = va_2m;
    prev.n_vid = n_vid;
    prev.n_sys = n_sys;

    Ok(MirrorSummary {
        changed,
        needs_invalidate,
        retired_sys_count,
        kept_inflight_count,
        n_vid,
        n_sys,
    })
}

/// Council S4 revocation pass for an unwalked 4 KiB mirror window.
///
/// * If [`win_revoke`] is false, leaves `prev` untouched.
/// * If `old_gen` is true, clears every leaf in the window.
/// * If `!slice_live && prev.n_vid != 0`, clears every valid VID leaf while
///   preserving valid SYS leaves.
#[verifier::loop_isolation(false)]
pub fn revoke_window_4k(
    prev: &mut HostWindow4K,
    old_gen: bool,
    slice_live: bool,
) -> (r: MirrorSummary)
    ensures
        old_gen ==> forall|k: int| 0 <= k < LEAVES_4K as int ==> #[trigger] final(prev).leaves@[k] == 0u64,
        (!slice_live && old(prev).n_vid != 0) ==> (
            final(prev).n_vid == 0
                && forall|k: int| 0 <= k < LEAVES_4K as int ==>
                    !(bit0(#[trigger] final(prev).leaves@[k])
                        && (final(prev).leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO)
        ),
{
    if !win_revoke(old_gen, slice_live, prev.n_vid) {
        return MirrorSummary {
            changed: false,
            needs_invalidate: false,
            retired_sys_count: 0,
            kept_inflight_count: 0,
            n_vid: prev.n_vid,
            n_sys: prev.n_sys,
        };
    }

    proof { lemma_zero_and_sparse_not_vid(); }
    let mut changed = false;
    let mut needs_invalidate = false;
    let mut retired_sys_count: u32 = 0;
    let mut n_sys: u32 = 0;
    let mut i: usize = 0;
    while i < LEAVES_4K
        invariant
            i <= LEAVES_4K,
            retired_sys_count <= i as u32,
            n_sys <= i as u32,
            old_gen ==> forall|k: int| 0 <= k < i as int ==> #[trigger] prev.leaves@[k] == 0u64,
            (!old_gen) ==> forall|k: int| 0 <= k < i as int ==>
                !(bit0(#[trigger] prev.leaves@[k])
                    && (prev.leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO),
        decreases LEAVES_4K - i,
    {
        let old_leaf = prev.leaves[i];
        let old_valid = entry_valid(old_leaf);
        let old_is_vid = old_valid && (old_leaf & PTE_AP_MASK) == PTE_AP_VIDEO;
        let old_is_sys = old_valid && !old_is_vid;
        if old_gen {
            if old_leaf != 0 {
                changed = true;
                if old_valid {
                    needs_invalidate = true;
                }
                if old_is_sys {
                    retired_sys_count += 1;
                }
                arr_set(&mut prev.leaves, i, 0);
            }
        } else if old_is_vid {
            changed = true;
            needs_invalidate = true;
            arr_set(&mut prev.leaves, i, 0);
        } else if old_is_sys {
            n_sys += 1;
        }
        i += 1;
    }

    prev.n_vid = 0;
    prev.n_sys = n_sys;
    MirrorSummary {
        changed,
        needs_invalidate,
        retired_sys_count,
        kept_inflight_count: 0,
        n_vid: 0,
        n_sys,
    }
}

/// Council S4 revocation pass for an unwalked 64 KiB mirror window.
#[verifier::loop_isolation(false)]
pub fn revoke_window_64k(
    prev: &mut HostWindow64K,
    old_gen: bool,
    slice_live: bool,
) -> (r: MirrorSummary)
    ensures
        old_gen ==> forall|k: int| 0 <= k < LEAVES_64K as int ==> #[trigger] final(prev).leaves@[k] == 0u64,
        (!slice_live && old(prev).n_vid != 0) ==> (
            final(prev).n_vid == 0
                && forall|k: int| 0 <= k < LEAVES_64K as int ==>
                    !(bit0(#[trigger] final(prev).leaves@[k])
                        && (final(prev).leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO)
        ),
{
    if !win_revoke(old_gen, slice_live, prev.n_vid) {
        return MirrorSummary {
            changed: false,
            needs_invalidate: false,
            retired_sys_count: 0,
            kept_inflight_count: 0,
            n_vid: prev.n_vid,
            n_sys: prev.n_sys,
        };
    }

    proof { lemma_zero_and_sparse_not_vid(); }
    let mut changed = false;
    let mut needs_invalidate = false;
    let mut retired_sys_count: u32 = 0;
    let mut n_sys: u32 = 0;
    let mut i: usize = 0;
    while i < LEAVES_64K
        invariant
            i <= LEAVES_64K,
            retired_sys_count <= i as u32,
            n_sys <= i as u32,
            old_gen ==> forall|k: int| 0 <= k < i as int ==> #[trigger] prev.leaves@[k] == 0u64,
            (!old_gen) ==> forall|k: int| 0 <= k < i as int ==>
                !(bit0(#[trigger] prev.leaves@[k])
                    && (prev.leaves@[k] & PTE_AP_MASK) == PTE_AP_VIDEO),
        decreases LEAVES_64K - i,
    {
        let old_leaf = prev.leaves[i];
        let old_valid = entry_valid(old_leaf);
        let old_is_vid = old_valid && (old_leaf & PTE_AP_MASK) == PTE_AP_VIDEO;
        let old_is_sys = old_valid && !old_is_vid;
        if old_gen {
            if old_leaf != 0 {
                changed = true;
                if old_valid {
                    needs_invalidate = true;
                }
                if old_is_sys {
                    retired_sys_count += 1;
                }
                arr_set(&mut prev.leaves, i, 0);
            }
        } else if old_is_vid {
            changed = true;
            needs_invalidate = true;
            arr_set(&mut prev.leaves, i, 0);
        } else if old_is_sys {
            n_sys += 1;
        }
        i += 1;
    }

    prev.n_vid = 0;
    prev.n_sys = n_sys;
    MirrorSummary {
        changed,
        needs_invalidate,
        retired_sys_count,
        kept_inflight_count: 0,
        n_vid: 0,
        n_sys,
    }
}

} // verus!
