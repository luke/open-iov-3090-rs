//! Trimmed VRAM-only FB heap allocator and scrub state machine (SPEC I3).
//!
//! Provenance: clean VRAM-only redesign distilled from
//! `open-iov-lab/rust-core/vgsp-core/src/fbheap.rs` (no `FreeDiag`, no shadow
//! memory, no backing map).
//!
//! The usable host framebuffer is divided into 2 MiB blocks (`BLOCK_SIZE`).
//! Block state machine:
//! ```text
//! FreeDirty --scrub_begin--> Scrubbing --scrub_submit + scrub_done(ok,trusted)--> FreeClean
//! FreeClean --alloc_slice--> Assigned --begin_release--> Releasing --finish_release(clean)--> FreeDirty
//! Scrubbing --scrub_abort(unsubmitted)--> FreeDirty
//! {FreeDirty, Scrubbing, FreeClean, Assigned, Releasing} --failure / note_rm_alloc--> Quarantined (terminal)
//! ```
//!
//! Proved properties (Verus, zero `assume`/`admit`/`external_body`):
//! * Block 0 is always `Reserved`; every live slice lies inside `[usable_first, usable_end)`.
//! * Live slices are pairwise disjoint (`lemma_slices_disjoint`).
//! * Every non-`Reserved`, non-`Quarantined` block is disjoint from all recorded GSP-RM allocations.
//! * `Quarantined` is terminal; `Assigned` is only reachable from `FreeClean`;
//!   `FreeClean` is only reachable from `Scrubbing` via a matching submitted fence.
#![allow(missing_docs)]
#![allow(clippy::cast_lossless)]
#![allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::manual_range_contains,
    clippy::many_single_char_names,
    clippy::similar_names
)]

#[allow(clippy::wildcard_imports)]
use crate::range::*;
#[allow(clippy::wildcard_imports)]
use crate::types::*;
use vstd::prelude::*;

verus! {

/// 2 MiB slice block granularity.
pub const BLOCK_SIZE: u64 = WIN_2M;
/// Maximum number of 2 MiB blocks under GMMU VER2 25-bit `ADDRESS_VID` (`2^37 / 2^21`).
pub const MAX_BLOCKS: u32 = 0x1_0000;
/// Fixed capacity of the per-VM live slice table.
pub const MAX_SLICES: usize = 16;
/// Fixed capacity of concurrent in-flight scrub operations.
pub const MAX_SCRUB_OPS: usize = 8;
/// Fixed capacity of the GSP-RM FBMEM allocation ledger.
pub const MAX_RM_ALLOCS: usize = 64;

/// Lifecycle state of one 2 MiB framebuffer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockState {
    /// Block 0, outside usable FB, or reserved by GSP-RM. Never allocated.
    Reserved,
    /// Usable VRAM whose contents have not been scrubbed since last use.
    FreeDirty,
    /// Scrub in flight; `bowner[b]` holds `scrub_slot + 1`.
    Scrubbing,
    /// Scrubbed by a trusted completion; eligible for [`FbHeap::alloc_slice`].
    FreeClean,
    /// Assigned to a live VM slice; `bowner[b]` holds `slice_slot + 1`.
    Assigned,
    /// Slice teardown in progress; `bowner[b]` holds `slice_slot + 1`.
    Releasing,
    /// Failed scrub/release or touched by GSP-RM. Terminal state.
    Quarantined,
}

/// Error returned by an [`FbHeap`] operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FbHeapError {
    /// Invalid argument, alignment, or unbuilt heap.
    Inval,
    /// No free table slot, no contiguous clean run, or counter exhausted.
    NoSpace,
    /// Handle or ticket epoch/owner/id does not match a live entry.
    Stale,
    /// Heap is already built or scrub was already submitted.
    Busy,
    /// Heap is poisoned, RM ledger incomplete, or scrub hit quarantined blocks.
    Io,
}

/// One recorded GSP-RM FBMEM allocation `[base, base + size)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmAlloc {
    /// Physical FB start address.
    pub base: u64,
    /// Byte length (non-zero).
    pub size: u64,
}

/// One slot in the fixed-capacity live slice table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceEntry {
    /// Owning `(VmId, Generation)`.
    pub owner: OwnerKey,
    /// First 2 MiB block index (`>= 1`).
    pub first: u32,
    /// Number of contiguous 2 MiB blocks (`>= 1`).
    pub n: u32,
    /// True while the slice entry is occupied.
    pub live: bool,
    /// True after [`FbHeap::begin_release`] until [`FbHeap::finish_release`].
    pub releasing: bool,
}

/// Handle returned by [`FbHeap::alloc_slice`], keyed by `(owner, epoch)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceHandle {
    /// Slot index in `FbHeap::slices`.
    pub slot: usize,
    /// Validated 2 MiB-aligned VRAM byte slice.
    pub slice: VramSlice,
    /// Owning `(VmId, Generation)`.
    pub owner: OwnerKey,
    /// Heap incarnation epoch in which this handle was issued.
    pub epoch: u64,
}

/// One slot in the fixed-capacity in-flight scrub table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrubOp {
    /// Unique monotonic ticket id (non-zero when live).
    pub ticket: u64,
    /// Submission fence returned by [`FbHeap::scrub_submit`] (0 until submitted).
    pub fence: u64,
    /// First 2 MiB block being scrubbed.
    pub first: u32,
    /// Number of contiguous 2 MiB blocks being scrubbed.
    pub count: u32,
    /// True while the scrub operation is active.
    pub live: bool,
    /// True once [`FbHeap::scrub_submit`] has recorded a hardware submission.
    pub submitted: bool,
}

/// Ticket returned by [`FbHeap::scrub_begin`], keyed by `(ticket, epoch)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrubTicket {
    /// Slot index in `FbHeap::scrubs`.
    pub slot: usize,
    /// Monotonic ticket id.
    pub ticket: u64,
    /// Heap incarnation epoch in which this ticket was issued.
    pub epoch: u64,
    /// First 2 MiB block covered by this scrub.
    pub first: u32,
    /// Number of contiguous 2 MiB blocks covered by this scrub.
    pub count: u32,
}

/// VRAM-only FB heap header. Caller supplies the per-block `bstate` and `bowner`
/// slices so the struct stays compact and stack-safe in `#![no_std]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FbHeap {
    /// Total framebuffer length in bytes (`<= FB_MAX_ADDR`).
    pub fb_length: u64,
    /// Monotonic heap incarnation (`>= 1`).
    pub epoch: u64,
    /// Next scrub ticket id (`>= 1`).
    pub next_ticket: u64,
    /// Next scrub submission fence (`>= 1`).
    pub next_fence: u64,
    /// Total 2 MiB blocks in the framebuffer (`fb_length / BLOCK_SIZE`).
    pub nblocks: u32,
    /// First usable 2 MiB block (`>= 1`, never block 0).
    pub usable_first: u32,
    /// Exclusive upper bound of usable 2 MiB blocks (`<= nblocks`).
    pub usable_end: u32,
    /// Number of valid entries in `rm`.
    pub n_rm: u32,
    /// True after [`FbHeap::build_from_usable_range`] succeeds.
    pub built: bool,
    /// True once an RM allocation collides with a usable block or overflows the ledger.
    pub poisoned: bool,
    /// True if an RM allocation could not be recorded in `rm`.
    pub rm_incomplete: bool,
    /// Fixed-capacity slice table.
    pub slices: [SliceEntry; MAX_SLICES],
    /// Fixed-capacity in-flight scrub table.
    pub scrubs: [ScrubOp; MAX_SCRUB_OPS],
    /// Recorded GSP-RM allocations.
    pub rm: [RmAlloc; MAX_RM_ALLOCS],
}

// ---------------------------------------------------------------------------
// Specifications and transition model
// ---------------------------------------------------------------------------

/// Spec: `[a, a + alen)` and `[b, b + blen)` overlap in unbounded integers.
pub open spec fn spec_overlap(a: int, alen: int, b: int, blen: int) -> bool {
    alen > 0 && blen > 0 && a < b + blen && b < a + alen
}

/// Spec: two block runs `[a_first, a_first + a_n)` and `[b_first, b_first + b_n)`
/// share no block.
pub open spec fn ranges_disjoint(a_first: u32, a_n: u32, b_first: u32, b_n: u32) -> bool {
    (a_first as int + a_n as int <= b_first as int)
        || (b_first as int + b_n as int <= a_first as int)
}

/// Spec: recorded GSP-RM allocation `a` touches block `b`.
pub open spec fn rm_touches(a: RmAlloc, b: int) -> bool {
    spec_overlap(b * (BLOCK_SIZE as int), BLOCK_SIZE as int, a.base as int, a.size as int)
}

/// Spec: wrap-safe hit predicate for `[base, base + size)` mod 2^64 against block `b`.
pub open spec fn rm_hits(base: int, size: int, b: int) -> bool {
    size > 0
        && (((b + 1) * (BLOCK_SIZE as int) > base && b * (BLOCK_SIZE as int) < base + size)
            || b * (BLOCK_SIZE as int) < base + size - 0x1_0000_0000_0000_0000int)
}

/// Spec: no recorded GSP-RM allocation in `rm[0..n_rm]` touches block `b`.
pub open spec fn rm_clear(rm: Seq<RmAlloc>, n_rm: int, b: int) -> bool {
    forall|k: int| 0 <= k < n_rm ==> !rm_touches(#[trigger] rm[k], b)
}

/// Spec: allowed single-operation transitions for one 2 MiB block.
///
/// * `Reserved` never changes after build.
/// * `Quarantined` is terminal.
/// * `Assigned` is reachable ONLY from `FreeClean`.
/// * `FreeClean` is reachable ONLY from `Scrubbing`.
pub open spec fn step_ok(prev: BlockState, next: BlockState) -> bool {
    prev == next
        || match (prev, next) {
            (BlockState::FreeDirty, BlockState::Scrubbing) => true,
            (BlockState::Scrubbing, BlockState::FreeClean) => true,
            (BlockState::Scrubbing, BlockState::FreeDirty) => true,
            (BlockState::FreeClean, BlockState::Assigned) => true,
            (BlockState::Assigned, BlockState::Releasing) => true,
            (BlockState::Releasing, BlockState::FreeDirty) => true,
            (BlockState::FreeDirty, BlockState::Quarantined) => true,
            (BlockState::Scrubbing, BlockState::Quarantined) => true,
            (BlockState::FreeClean, BlockState::Quarantined) => true,
            (BlockState::Assigned, BlockState::Quarantined) => true,
            (BlockState::Releasing, BlockState::Quarantined) => true,
            _ => false,
        }
}

/// Spec: every block in `0..n` moved along [`step_ok`].
pub open spec fn blocks_step_ok(
    old_st: Seq<BlockState>,
    new_st: Seq<BlockState>,
    n: int,
) -> bool {
    old_st.len() >= n
        && new_st.len() >= n
        && forall|b: int| 0 <= b < n ==> step_ok(#[trigger] old_st[b], new_st[b])
}

impl FbHeap {
    /// Well-formedness invariant of the FB heap (SPEC I3).
    pub open spec fn wf(&self, bstate: Seq<BlockState>, bowner: Seq<u8>) -> bool {
        self.epoch > 0
            && self.next_ticket > 0
            && self.next_fence > 0
            && (self.n_rm as usize) <= MAX_RM_ALLOCS
            && (!self.built ==> (
                (forall|i: int| 0 <= i < MAX_SLICES as int ==> !(#[trigger] self.slices[i]).live)
                    && (forall|j: int| 0 <= j < MAX_SCRUB_OPS as int ==> !(#[trigger] self.scrubs[j]).live)
            ))
            && (self.built ==> (
                self.fb_length <= FB_MAX_ADDR
                    && self.nblocks >= 2
                    && self.nblocks <= MAX_BLOCKS
                    && (self.nblocks as u64) * BLOCK_SIZE <= self.fb_length
                    && self.usable_first >= 1
                    && self.usable_first < self.usable_end
                    && self.usable_end <= self.nblocks
                    && bstate.len() >= self.nblocks as int
                    && bowner.len() >= self.nblocks as int
                    && (forall|b: int| 0 <= b < self.nblocks as int
                        && (b < self.usable_first as int || b >= self.usable_end as int)
                        ==> (#[trigger] bstate[b] == BlockState::Reserved && bowner[b] == 0u8))
                    && (forall|b: int| 0 <= b < self.nblocks as int
                        && #[trigger] bstate[b] != BlockState::Reserved
                        && bstate[b] != BlockState::Quarantined
                        ==> rm_clear(self.rm@, self.n_rm as int, b))
                    && (forall|b: int| 0 <= b < self.nblocks as int ==> match #[trigger] bstate[b] {
                        BlockState::Reserved
                        | BlockState::FreeDirty
                        | BlockState::FreeClean
                        | BlockState::Quarantined => bowner[b] == 0u8,
                        BlockState::Assigned => 1u8 <= bowner[b]
                            && (bowner[b] as usize) <= MAX_SLICES
                            && ({
                                let s = self.slices[(bowner[b] - 1) as int];
                                s.live && !s.releasing
                                    && s.first as int <= b
                                    && b < s.first as int + s.n as int
                            }),
                        BlockState::Releasing => 1u8 <= bowner[b]
                            && (bowner[b] as usize) <= MAX_SLICES
                            && ({
                                let s = self.slices[(bowner[b] - 1) as int];
                                s.live && s.releasing
                                    && s.first as int <= b
                                    && b < s.first as int + s.n as int
                            }),
                        BlockState::Scrubbing => 1u8 <= bowner[b]
                            && (bowner[b] as usize) <= MAX_SCRUB_OPS
                            && ({
                                let op = self.scrubs[(bowner[b] - 1) as int];
                                op.live
                                    && op.first as int <= b
                                    && b < op.first as int + op.count as int
                            }),
                    })
                    && (forall|i: int| 0 <= i < MAX_SLICES as int && (#[trigger] self.slices[i]).live ==> (
                        self.slices[i].owner.vm.0 != 0
                            && self.slices[i].first >= self.usable_first
                            && self.slices[i].n > 0
                            && self.slices[i].first as int + self.slices[i].n as int <= self.usable_end as int
                            && (forall|b: int|
                                self.slices[i].first as int <= b < self.slices[i].first as int + self.slices[i].n as int
                                ==> (
                                    (!self.slices[i].releasing
                                        && #[trigger] bstate[b] == BlockState::Assigned
                                        && bowner[b] == (i + 1) as u8)
                                        || (self.slices[i].releasing
                                            && bstate[b] == BlockState::Releasing
                                            && bowner[b] == (i + 1) as u8)
                                        || (self.poisoned
                                            && bstate[b] == BlockState::Quarantined
                                            && bowner[b] == 0u8)
                                ))
                    ))
                    && (forall|j: int| 0 <= j < MAX_SCRUB_OPS as int && (#[trigger] self.scrubs[j]).live ==> (
                        self.scrubs[j].ticket > 0
                            && self.scrubs[j].ticket < self.next_ticket
                            && (!self.scrubs[j].submitted
                                || (self.scrubs[j].fence > 0 && self.scrubs[j].fence < self.next_fence))
                            && self.scrubs[j].first >= self.usable_first
                            && self.scrubs[j].count > 0
                            && self.scrubs[j].first as int + self.scrubs[j].count as int <= self.usable_end as int
                            && (forall|b: int|
                                self.scrubs[j].first as int <= b < self.scrubs[j].first as int + self.scrubs[j].count as int
                                ==> (
                                    (#[trigger] bstate[b] == BlockState::Scrubbing
                                        && bowner[b] == (j + 1) as u8)
                                        || (self.poisoned
                                            && bstate[b] == BlockState::Quarantined
                                            && bowner[b] == 0u8)
                                ))
                    ))
                    && (forall|i: int, j: int|
                        0 <= i < MAX_SLICES as int
                            && 0 <= j < MAX_SLICES as int
                            && i != j
                            && (#[trigger] self.slices[i]).live
                            && (#[trigger] self.slices[j]).live
                            ==> ranges_disjoint(
                                self.slices[i].first,
                                self.slices[i].n,
                                self.slices[j].first,
                                self.slices[j].n,
                            ))
                    && (forall|i: int, j: int|
                        0 <= i < MAX_SCRUB_OPS as int
                            && 0 <= j < MAX_SCRUB_OPS as int
                            && i != j
                            && (#[trigger] self.scrubs[i]).live
                            && (#[trigger] self.scrubs[j]).live
                            ==> ranges_disjoint(
                                self.scrubs[i].first,
                                self.scrubs[i].count,
                                self.scrubs[j].first,
                                self.scrubs[j].count,
                            ))
                    && (forall|i: int, j: int|
                        0 <= i < MAX_SLICES as int
                            && 0 <= j < MAX_SCRUB_OPS as int
                            && (#[trigger] self.slices[i]).live
                            && (#[trigger] self.scrubs[j]).live
                            ==> ranges_disjoint(
                                self.slices[i].first,
                                self.slices[i].n,
                                self.scrubs[j].first,
                                self.scrubs[j].count,
                            ))
            ))
    }
}

// ---------------------------------------------------------------------------
// Lemmas proving SPEC I3 structural & transition properties
// ---------------------------------------------------------------------------

/// `Quarantined` is terminal under [`step_ok`].
pub proof fn lemma_quarantine_terminal(next: BlockState)
    requires
        step_ok(BlockState::Quarantined, next),
    ensures
        next == BlockState::Quarantined,
{
}

/// `Assigned` can only be entered from `FreeClean`.
pub proof fn lemma_assigned_only_from_clean(prev: BlockState)
    requires
        prev != BlockState::Assigned,
        step_ok(prev, BlockState::Assigned),
    ensures
        prev == BlockState::FreeClean,
{
}

/// `FreeClean` can only be entered from `Scrubbing`.
pub proof fn lemma_clean_only_from_scrubbing(prev: BlockState)
    requires
        prev != BlockState::FreeClean,
        step_ok(prev, BlockState::FreeClean),
    ensures
        prev == BlockState::Scrubbing,
{
}

/// Released (`FreeDirty` / `Releasing`) blocks cannot be reassigned in one step.
pub proof fn lemma_no_reuse_without_scrub()
    ensures
        !step_ok(BlockState::FreeDirty, BlockState::Assigned),
        !step_ok(BlockState::Releasing, BlockState::Assigned),
{
}

/// Under `wf`, any two distinct live slices are pairwise disjoint in FB bytes.
pub proof fn lemma_slices_disjoint(
    h: &FbHeap,
    bstate: Seq<BlockState>,
    bowner: Seq<u8>,
    i: int,
    j: int,
)
    requires
        h.wf(bstate, bowner),
        h.built,
        0 <= i < MAX_SLICES as int,
        0 <= j < MAX_SLICES as int,
        i != j,
        h.slices[i].live,
        h.slices[j].live,
    ensures
        !spec_overlap(
            (h.slices[i].first as int) * (BLOCK_SIZE as int),
            (h.slices[i].n as int) * (BLOCK_SIZE as int),
            (h.slices[j].first as int) * (BLOCK_SIZE as int),
            (h.slices[j].n as int) * (BLOCK_SIZE as int),
        ),
{
    assert(ranges_disjoint(h.slices[i].first, h.slices[i].n, h.slices[j].first, h.slices[j].n));
}

/// Under `wf` on an unpoisoned heap, every block of a live slice is non-zero,
/// inside the usable range, and clear of all recorded GSP-RM allocations.
pub proof fn lemma_live_slice_clear_of_rm(
    h: &FbHeap,
    bstate: Seq<BlockState>,
    bowner: Seq<u8>,
    i: int,
    b: int,
)
    requires
        h.wf(bstate, bowner),
        h.built,
        !h.poisoned,
        0 <= i < MAX_SLICES as int,
        h.slices[i].live,
        h.slices[i].first as int <= b < h.slices[i].first as int + h.slices[i].n as int,
    ensures
        b >= 1,
        h.usable_first as int <= b < h.usable_end as int,
        rm_clear(h.rm@, h.n_rm as int, b),
{
    assert(bstate[b] == BlockState::Assigned || bstate[b] == BlockState::Releasing);
}

proof fn lemma_block_slice_ok(first: u32, n: u32)
    requires
        first >= 1,
        n >= 1,
        first as u64 + n as u64 <= MAX_BLOCKS as u64,
    ensures
        spec_slice_ok(VramSlice {
            base: ((first as u64) * BLOCK_SIZE) as u64,
            size: ((n as u64) * BLOCK_SIZE) as u64,
        }),
{
    let f: u64 = first as u64;
    let m: u64 = n as u64;
    let base: u64 = (f * BLOCK_SIZE) as u64;
    let size: u64 = (m * BLOCK_SIZE) as u64;
    assert(base == mul(f, 0x20_0000u64));
    assert(size == mul(m, 0x20_0000u64));
    assert(
        f >= 1u64
            && m >= 1u64
            && f <= 0x1_0000u64
            && m <= 0x1_0000u64
            && add(f, m) <= 0x1_0000u64
            ==> (
                mul(f, 0x20_0000u64) != 0u64
                    && mul(m, 0x20_0000u64) != 0u64
                    && (mul(f, 0x20_0000u64) & 0x1f_ffffu64) == 0u64
                    && (mul(m, 0x20_0000u64) & 0x1f_ffffu64) == 0u64
                    && mul(m, 0x20_0000u64) <= (1u64 << 37u64)
                    && mul(f, 0x20_0000u64) <= sub(1u64 << 37u64, mul(m, 0x20_0000u64))
            )
    ) by (bit_vector);
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn state_eq(a: BlockState, b: BlockState) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (BlockState::Reserved, BlockState::Reserved)
        | (BlockState::FreeDirty, BlockState::FreeDirty)
        | (BlockState::Scrubbing, BlockState::Scrubbing)
        | (BlockState::FreeClean, BlockState::FreeClean)
        | (BlockState::Assigned, BlockState::Assigned)
        | (BlockState::Releasing, BlockState::Releasing)
        | (BlockState::Quarantined, BlockState::Quarantined) => true,
        _ => false,
    }
}

fn arr_set<T: Copy, const N: usize>(a: &mut [T; N], i: usize, v: T)
    ensures
        i < N ==> final(a)@ == old(a)@.update(i as int, v),
        i >= N ==> final(a)@ == old(a)@,
{
    if i < N {
        a[i] = v;
    }
}

fn empty_slice_entry() -> (r: SliceEntry)
    ensures
        !r.live,
        !r.releasing,
{
    SliceEntry {
        owner: OwnerKey { vm: VmId(0), generation: Generation(0) },
        first: 0,
        n: 0,
        live: false,
        releasing: false,
    }
}

fn empty_scrub_op() -> (r: ScrubOp)
    ensures
        !r.live,
        !r.submitted,
{
    ScrubOp {
        ticket: 0,
        fence: 0,
        first: 0,
        count: 0,
        live: false,
        submitted: false,
    }
}

fn block_hits_range(base: u64, size: u64, b: u32) -> (r: bool)
    requires
        size > 0,
        b < MAX_BLOCKS,
    ensures
        r == rm_hits(base as int, size as int, b as int),
        base as int + size as int <= u64::MAX as int + 1
            ==> r == rm_touches(RmAlloc { base, size }, b as int),
{
    let b_start: u64 = (b as u64) * BLOCK_SIZE;
    let b_end: u64 = b_start + BLOCK_SIZE;
    match base.checked_add(size) {
        Some(end) => b_end > base && b_start < end,
        None => {
            let wrap_end: u64 = size - (u64::MAX - base) - 1;
            b_end > base || b_start < wrap_end
        },
    }
}

#[verifier::loop_isolation(false)]
fn block_hit_by_rm_ledger(rm: &[RmAlloc; MAX_RM_ALLOCS], n_rm: u32, b: u32) -> (r: bool)
    requires
        (n_rm as usize) <= MAX_RM_ALLOCS,
        b < MAX_BLOCKS,
        forall|k: int| 0 <= k < n_rm as int ==> (
            rm[k].size > 0 && rm[k].base as int + rm[k].size as int <= u64::MAX as int + 1
        ),
    ensures
        r == !rm_clear(rm@, n_rm as int, b as int),
{
    let mut k: usize = 0;
    while k < n_rm as usize
        invariant
            k <= n_rm as usize,
            forall|j: int| 0 <= j < k as int ==> !rm_touches(#[trigger] rm@[j], b as int),
        decreases (n_rm as usize) - k,
    {
        if block_hits_range(rm[k].base, rm[k].size, b) {
            return true;
        }
        k += 1;
    }
    false
}

// ---------------------------------------------------------------------------
// Public operations
// ---------------------------------------------------------------------------

impl FbHeap {
    /// Initialize an unbuilt FB heap at incarnation `epoch = 1`.
    pub fn init() -> (r: Self)
        ensures
            !r.built,
            !r.poisoned,
            r.epoch == 1,
            forall|bs: Seq<BlockState>, bo: Seq<u8>| #[trigger] r.wf(bs, bo),
    {
        Self {
            fb_length: 0,
            epoch: 1,
            next_ticket: 1,
            next_fence: 1,
            nblocks: 0,
            usable_first: 0,
            usable_end: 0,
            n_rm: 0,
            built: false,
            poisoned: false,
            rm_incomplete: false,
            slices: [empty_slice_entry(); MAX_SLICES],
            scrubs: [empty_scrub_op(); MAX_SCRUB_OPS],
            rm: [RmAlloc { base: 0, size: 0 }; MAX_RM_ALLOCS],
        }
    }

    /// Build the 2 MiB block map from `[usable_base, usable_base + usable_size)`
    /// inside an FB of `fb_length` bytes.
    ///
    /// Block 0 is always marked `Reserved`. Any usable block overlapping a
    /// pre-recorded GSP-RM allocation is immediately `Quarantined`; all other
    /// usable blocks start as `FreeDirty` (must be scrubbed before assignment).
    ///
    /// # Errors
    /// Returns [`FbHeapError::Busy`] if already built, [`FbHeapError::Io`] if
    /// the pre-build RM ledger is incomplete or out of range, or
    /// [`FbHeapError::Inval`] on invalid geometry or short caller arrays.
    #[verifier::loop_isolation(false)]
    pub fn build_from_usable_range(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        fb_length: u64,
        usable_base: u64,
        usable_size: u64,
    ) -> (r: Result<(), FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            r.is_ok() ==> final(self).built,
            r.is_err() ==> !final(self).built || old(self).built,
    {
        if self.built {
            return Err(FbHeapError::Busy);
        }
        if self.rm_incomplete {
            return Err(FbHeapError::Io);
        }
        if fb_length == 0 || fb_length > FB_MAX_ADDR {
            return Err(FbHeapError::Inval);
        }
        let nblocks_u64 = fb_length / BLOCK_SIZE;
        if nblocks_u64 < 2 || nblocks_u64 > MAX_BLOCKS as u64 {
            return Err(FbHeapError::Inval);
        }
        let nblocks = nblocks_u64 as u32;
        if bstate.len() < nblocks as usize || bowner.len() < nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if usable_size == 0
            || ((usable_base | usable_size) & (BLOCK_SIZE - 1)) != 0
            || usable_base > fb_length
            || usable_size > fb_length - usable_base
        {
            return Err(FbHeapError::Inval);
        }
        let raw_first = (usable_base / BLOCK_SIZE) as u32;
        let raw_count = (usable_size / BLOCK_SIZE) as u32;
        if raw_first > nblocks || raw_count > nblocks - raw_first {
            return Err(FbHeapError::Inval);
        }
        let usable_end = raw_first + raw_count;
        let usable_first = if raw_first == 0 { 1 } else { raw_first };
        if usable_first >= usable_end {
            return Err(FbHeapError::Inval);
        }

        // Validate every pre-recorded RM allocation fits inside `fb_length`.
        let mut k: usize = 0;
        while k < self.n_rm as usize
            invariant
                k <= self.n_rm as usize,
                forall|j: int| 0 <= j < k as int ==> (
                    self.rm@[j].size > 0
                        && self.rm@[j].base <= fb_length
                        && self.rm@[j].size <= fb_length - self.rm@[j].base
                ),
            decreases (self.n_rm as usize) - k,
        {
            let a = self.rm[k];
            if a.size == 0 || a.base > fb_length || a.size > fb_length - a.base {
                return Err(FbHeapError::Io);
            }
            k += 1;
        }

        let mut b: u32 = 0;
        while b < nblocks
            invariant
                b <= nblocks,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < b as int ==> bowner@[x] == 0u8,
                forall|x: int| 0 <= x < b as int
                    && (x < usable_first as int || x >= usable_end as int)
                    ==> #[trigger] bstate@[x] == BlockState::Reserved,
                forall|x: int| 0 <= x < b as int ==> (
                    #[trigger] bstate@[x] == BlockState::Reserved
                        || bstate@[x] == BlockState::FreeDirty
                        || bstate@[x] == BlockState::Quarantined
                ),
                forall|x: int| 0 <= x < b as int
                    && #[trigger] bstate@[x] != BlockState::Reserved
                    && bstate@[x] != BlockState::Quarantined
                    ==> rm_clear(self.rm@, self.n_rm as int, x),
            decreases nblocks - b,
        {
            let idx = b as usize;
            if b < usable_first || b >= usable_end {
                bstate[idx] = BlockState::Reserved;
            } else if block_hit_by_rm_ledger(&self.rm, self.n_rm, b) {
                bstate[idx] = BlockState::Quarantined;
            } else {
                bstate[idx] = BlockState::FreeDirty;
            }
            bowner[idx] = 0;
            b += 1;
        }

        self.fb_length = fb_length;
        self.nblocks = nblocks;
        self.usable_first = usable_first;
        self.usable_end = usable_end;
        self.built = true;
        Ok(())
    }

    /// Record a GSP-RM FBMEM allocation `[base, base + size)` and immediately
    /// quarantine every non-`Reserved` block it touches.
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if `size == 0` or caller arrays are shorter
    /// than `nblocks` on a built heap.
    #[verifier::loop_isolation(false)]
    pub fn note_rm_alloc(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        base: u64,
        size: u64,
    ) -> (r: Result<(), FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built && r.is_ok() ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            old(self).built && r.is_ok() ==> forall|b: int|
                0 <= b < final(self).nblocks as int
                    && rm_hits(base as int, size as int, b)
                    ==> (#[trigger] final(bstate)@[b] == BlockState::Reserved
                        || final(bstate)@[b] == BlockState::Quarantined),
    {
        if size == 0 {
            return Err(FbHeapError::Inval);
        }
        if self.built && (bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize) {
            return Err(FbHeapError::Inval);
        }

        let fits_u64 = match base.checked_add(size) {
            Some(end) => !self.built || end <= self.fb_length,
            None => false,
        };
        if fits_u64 && (self.n_rm as usize) < MAX_RM_ALLOCS {
            let slot = self.n_rm as usize;
            arr_set(&mut self.rm, slot, RmAlloc { base, size });
            self.n_rm += 1;
        } else {
            self.rm_incomplete = true;
            self.poisoned = true;
        }

        if !self.built {
            return Ok(());
        }

        let nblocks = self.nblocks;
        let mut newly_poisoned = false;
        let mut b: u32 = 0;
        while b < nblocks
            invariant
                b <= nblocks,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < nblocks as int ==> step_ok(old(bstate)@[x], #[trigger] bstate@[x]),
                forall|x: int|
                    #![trigger bstate@[x]]
                    #![trigger bowner@[x]]
                    0 <= x < nblocks as int ==> (
                        if x < b as int {
                            if rm_hits(base as int, size as int, x) && old(bstate)@[x] != BlockState::Reserved {
                                bstate@[x] == BlockState::Quarantined
                                    && bowner@[x] == 0u8
                                    && (self.poisoned || newly_poisoned)
                            } else {
                                bstate@[x] == old(bstate)@[x]
                                    && bowner@[x] == old(bowner)@[x]
                            }
                        } else {
                            bstate@[x] == old(bstate)@[x]
                                && bowner@[x] == old(bowner)@[x]
                        }
                    ),
            decreases nblocks - b,
        {
            if block_hits_range(base, size, b) {
                let idx = b as usize;
                if !state_eq(bstate[idx], BlockState::Reserved) {
                    bstate[idx] = BlockState::Quarantined;
                    bowner[idx] = 0;
                    newly_poisoned = true;
                }
            }
            b += 1;
        }
        if newly_poisoned {
            self.poisoned = true;
        }
        proof {
            assert forall|x: int| 0 <= x < self.nblocks as int
                && #[trigger] bstate@[x] != BlockState::Reserved
                && bstate@[x] != BlockState::Quarantined
                implies rm_clear(self.rm@, self.n_rm as int, x) by {
                assert(bstate@[x] == old(bstate)@[x]);
                assert(!rm_hits(base as int, size as int, x));
                assert(rm_clear(old(self).rm@, old(self).n_rm as int, x));
                assert forall|k: int| 0 <= k < self.n_rm as int implies !rm_touches(#[trigger] self.rm@[k], x) by {
                    if k < old(self).n_rm as int {
                        assert(self.rm@[k] == old(self).rm@[k]);
                    } else {
                        assert(fits_u64);
                        assert(self.rm@[k] == RmAlloc { base, size });
                        assert(base as int + size as int <= u64::MAX as int + 1);
                    }
                };
            };
        }
        Ok(())
    }

    /// Begin scrubbing a contiguous run `[first, first + count)` of `FreeDirty`
    /// blocks, transitioning them to `Scrubbing` and returning a [`ScrubTicket`].
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] for invalid ranges/states, [`FbHeapError::Io`]
    /// if poisoned, or [`FbHeapError::NoSpace`] if all scrub slots or tickets are full.
    #[verifier::loop_isolation(false)]
    pub fn scrub_begin(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        first: u32,
        count: u32,
    ) -> (r: Result<ScrubTicket, FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            r matches Ok(t) ==> (
                t.epoch == final(self).epoch
                    && t.slot < MAX_SCRUB_OPS
                    && t.first == first
                    && t.count == count
                    && final(self).scrubs[t.slot as int].live
                    && !final(self).scrubs[t.slot as int].submitted
                    && final(self).scrubs[t.slot as int].ticket == t.ticket
            ),
    {
        if !self.built || bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if self.poisoned {
            return Err(FbHeapError::Io);
        }
        if count == 0 || first < self.usable_first || first > self.usable_end || count > self.usable_end - first {
            return Err(FbHeapError::Inval);
        }
        if self.next_ticket == u64::MAX {
            return Err(FbHeapError::NoSpace);
        }

        // Verify every block in `[first, first + count)` is currently `FreeDirty`.
        let mut c: u32 = 0;
        while c < count
            invariant
                c <= count,
                forall|k: int| first as int <= k < first as int + c as int ==> (
                    #[trigger] bstate@[k] == BlockState::FreeDirty
                ),
            decreases count - c,
        {
            if !state_eq(bstate[(first + c) as usize], BlockState::FreeDirty) {
                return Err(FbHeapError::Inval);
            }
            c += 1;
        }

        // Find a free scrub slot.
        let mut slot: usize = MAX_SCRUB_OPS;
        let mut s: usize = 0;
        while s < MAX_SCRUB_OPS
            invariant
                s <= MAX_SCRUB_OPS,
                slot == MAX_SCRUB_OPS || (slot < MAX_SCRUB_OPS && !self.scrubs@[slot as int].live),
            decreases MAX_SCRUB_OPS - s,
        {
            if !self.scrubs[s].live {
                slot = s;
                break;
            }
            s += 1;
        }
        if slot == MAX_SCRUB_OPS {
            return Err(FbHeapError::NoSpace);
        }

        let ticket = self.next_ticket;
        self.next_ticket += 1;
        arr_set(
            &mut self.scrubs,
            slot,
            ScrubOp {
                ticket,
                fence: 0,
                first,
                count,
                live: true,
                submitted: false,
            },
        );

        let tag = (slot + 1) as u8;
        let mut i: u32 = 0;
        while i < count
            invariant
                i <= count,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < self.nblocks as int ==> (
                    if first as int <= x < first as int + i as int {
                        #[trigger] bstate@[x] == BlockState::Scrubbing && bowner@[x] == tag
                    } else {
                        #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                    }
                ),
            decreases count - i,
        {
            let idx = (first + i) as usize;
            bstate[idx] = BlockState::Scrubbing;
            bowner[idx] = tag;
            i += 1;
        }

        // Every block in `[first, first + count)` was `FreeDirty`, so it cannot belong
        // to any previously live slice or scrub op, and remains RM-clear.
        proof {
            assert forall|b: int| 0 <= b < self.nblocks as int
                && #[trigger] bstate@[b] != BlockState::Reserved
                && bstate@[b] != BlockState::Quarantined
                implies rm_clear(self.rm@, self.n_rm as int, b) by {
                assert(old(bstate)@[b] != BlockState::Reserved && old(bstate)@[b] != BlockState::Quarantined);
            };
            assert forall|j: int| 0 <= j < MAX_SLICES as int && (#[trigger] self.slices[j]).live implies
                ranges_disjoint(self.slices[j].first, self.slices[j].n, first, count) by {
                if !ranges_disjoint(self.slices[j].first, self.slices[j].n, first, count) {
                    let b: int = if self.slices[j].first as int >= first as int {
                        self.slices[j].first as int
                    } else {
                        first as int
                    };
                    assert(old(bstate)@[b] == BlockState::FreeDirty);
                    assert(old(bstate)@[b] == BlockState::Assigned
                        || old(bstate)@[b] == BlockState::Releasing);
                }
            };
            assert forall|j: int| 0 <= j < MAX_SCRUB_OPS as int && j != slot as int && (#[trigger] self.scrubs[j]).live implies
                ranges_disjoint(self.scrubs[j].first, self.scrubs[j].count, first, count) by {
                if !ranges_disjoint(self.scrubs[j].first, self.scrubs[j].count, first, count) {
                    let b: int = if self.scrubs[j].first as int >= first as int {
                        self.scrubs[j].first as int
                    } else {
                        first as int
                    };
                    assert(old(bstate)@[b] == BlockState::FreeDirty);
                    assert(old(bstate)@[b] == BlockState::Scrubbing);
                }
            };
        }

        Ok(ScrubTicket {
            slot,
            ticket,
            epoch: self.epoch,
            first,
            count,
        })
    }

    /// Record hardware CE submission for `ticket`, returning a unique fence value.
    /// Once submitted, [`FbHeap::scrub_abort`] will refuse this ticket.
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if unbuilt, [`FbHeapError::Stale`] on epoch/ticket
    /// mismatch, [`FbHeapError::Busy`] if already submitted, or [`FbHeapError::NoSpace`]
    /// if the fence counter is exhausted.
    pub fn scrub_submit(&mut self, ticket: ScrubTicket) -> (r: Result<u64, FbHeapError>)
        ensures
            forall|bs: Seq<BlockState>, bo: Seq<u8>| #[trigger] old(self).wf(bs, bo) ==> final(self).wf(bs, bo),
            r matches Ok(fence) ==> (
                fence > 0
                    && ticket.slot < MAX_SCRUB_OPS
                    && final(self).scrubs[ticket.slot as int].submitted
                    && final(self).scrubs[ticket.slot as int].fence == fence
            ),
    {
        if !self.built {
            return Err(FbHeapError::Inval);
        }
        if ticket.epoch != self.epoch || ticket.slot >= MAX_SCRUB_OPS {
            return Err(FbHeapError::Stale);
        }
        let op = self.scrubs[ticket.slot];
        if !op.live || op.ticket != ticket.ticket {
            return Err(FbHeapError::Stale);
        }
        if op.submitted {
            return Err(FbHeapError::Busy);
        }
        if self.next_fence == 0 || self.next_fence == u64::MAX {
            return Err(FbHeapError::NoSpace);
        }
        let fence = self.next_fence;
        self.next_fence += 1;
        arr_set(
            &mut self.scrubs,
            ticket.slot,
            ScrubOp {
                ticket: op.ticket,
                fence,
                first: op.first,
                count: op.count,
                live: true,
                submitted: true,
            },
        );
        Ok(fence)
    }

    /// Complete a scrub operation.
    ///
    /// * When `ok && trusted`: requires matching `ticket`, `epoch`, submitted
    ///   `fence`, and exact `count`; transitions intact `Scrubbing` blocks to
    ///   `FreeClean` (or quarantines them if any block was quarantined mid-scrub).
    /// * When `!ok || !trusted`: quarantines all remaining `Scrubbing` blocks of
    ///   this operation (terminal).
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if unbuilt or fence/count mismatch on a
    /// clean completion, [`FbHeapError::Stale`] on stale ticket/epoch, or
    /// [`FbHeapError::Io`] if mid-scrub RM quarantine forced quarantine.
    #[verifier::loop_isolation(false)]
    pub fn scrub_done(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        ticket: ScrubTicket,
        fence: u64,
        count: u32,
        ok: bool,
        trusted: bool,
    ) -> (r: Result<(), FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            (!ok || !trusted) && r.is_ok() ==> forall|b: int|
                ticket.slot < MAX_SCRUB_OPS
                    && old(self).scrubs[ticket.slot as int].first as int <= b
                    && b < old(self).scrubs[ticket.slot as int].first as int + old(self).scrubs[ticket.slot as int].count as int
                    ==> #[trigger] final(bstate)@[b] == BlockState::Quarantined,
    {
        if !self.built || bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if ticket.epoch != self.epoch || ticket.slot >= MAX_SCRUB_OPS {
            return Err(FbHeapError::Stale);
        }
        let op = self.scrubs[ticket.slot];
        if !op.live || op.ticket != ticket.ticket {
            return Err(FbHeapError::Stale);
        }

        let tag = (ticket.slot + 1) as u8;
        if ok && trusted {
            if !op.submitted || op.fence != fence || op.count != count {
                return Err(FbHeapError::Inval);
            }
            // Check whether every block of the scrub op is still intact (not quarantined by RM).
            let mut all_intact = true;
            let mut c: u32 = 0;
            while c < op.count
                invariant
                    c <= op.count,
                    all_intact ==> forall|k: int| op.first as int <= k < op.first as int + c as int ==> (
                        #[trigger] bstate@[k] == BlockState::Scrubbing && bowner@[k] == tag
                    ),
                decreases op.count - c,
            {
                let idx = (op.first + c) as usize;
                if !state_eq(bstate[idx], BlockState::Scrubbing) || bowner[idx] != tag {
                    all_intact = false;
                }
                c += 1;
            }

            let next_st = if all_intact { BlockState::FreeClean } else { BlockState::Quarantined };
            let mut i: u32 = 0;
            while i < op.count
                invariant
                    i <= op.count,
                    bstate@.len() == old(bstate)@.len(),
                    bowner@.len() == old(bowner)@.len(),
                    forall|x: int| 0 <= x < self.nblocks as int ==> (
                        if op.first as int <= x < op.first as int + i as int {
                            if old(bstate)@[x] == BlockState::Scrubbing && old(bowner)@[x] == tag {
                                #[trigger] bstate@[x] == next_st && bowner@[x] == 0u8
                            } else {
                                #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                            }
                        } else {
                            #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                        }
                    ),
                decreases op.count - i,
            {
                let idx = (op.first + i) as usize;
                if state_eq(bstate[idx], BlockState::Scrubbing) && bowner[idx] == tag {
                    bstate[idx] = next_st;
                    bowner[idx] = 0;
                }
                i += 1;
            }
            arr_set(&mut self.scrubs, ticket.slot, empty_scrub_op());
            if all_intact {
                Ok(())
            } else {
                Err(FbHeapError::Io)
            }
        } else {
            let mut i: u32 = 0;
            while i < op.count
                invariant
                    i <= op.count,
                    bstate@.len() == old(bstate)@.len(),
                    bowner@.len() == old(bowner)@.len(),
                    forall|x: int| 0 <= x < self.nblocks as int ==> (
                        if op.first as int <= x < op.first as int + i as int {
                            if old(bstate)@[x] == BlockState::Scrubbing && old(bowner)@[x] == tag {
                                #[trigger] bstate@[x] == BlockState::Quarantined && bowner@[x] == 0u8
                            } else {
                                #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                            }
                        } else {
                            #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                        }
                    ),
                decreases op.count - i,
            {
                let idx = (op.first + i) as usize;
                if state_eq(bstate[idx], BlockState::Scrubbing) && bowner[idx] == tag {
                    bstate[idx] = BlockState::Quarantined;
                    bowner[idx] = 0;
                }
                i += 1;
            }
            arr_set(&mut self.scrubs, ticket.slot, empty_scrub_op());
            Ok(())
        }
    }

    /// Abort an unsubmitted scrub, returning its `Scrubbing` blocks to `FreeDirty`.
    /// Refused with [`FbHeapError::Busy`] once [`FbHeap::scrub_submit`] has succeeded.
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if unbuilt, [`FbHeapError::Stale`] on stale
    /// ticket/epoch, or [`FbHeapError::Busy`] if the scrub was already submitted.
    #[verifier::loop_isolation(false)]
    pub fn scrub_abort(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        ticket: ScrubTicket,
    ) -> (r: Result<(), FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            ticket.slot < MAX_SCRUB_OPS && old(self).scrubs[ticket.slot as int].submitted
                ==> r.is_err(),
    {
        if !self.built || bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if ticket.epoch != self.epoch || ticket.slot >= MAX_SCRUB_OPS {
            return Err(FbHeapError::Stale);
        }
        let op = self.scrubs[ticket.slot];
        if !op.live || op.ticket != ticket.ticket {
            return Err(FbHeapError::Stale);
        }
        if op.submitted {
            return Err(FbHeapError::Busy);
        }

        let tag = (ticket.slot + 1) as u8;
        let mut i: u32 = 0;
        while i < op.count
            invariant
                i <= op.count,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < self.nblocks as int ==> (
                    if op.first as int <= x < op.first as int + i as int {
                        if old(bstate)@[x] == BlockState::Scrubbing && old(bowner)@[x] == tag {
                            #[trigger] bstate@[x] == BlockState::FreeDirty && bowner@[x] == 0u8
                        } else {
                            #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                        }
                    } else {
                        #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                    }
                ),
            decreases op.count - i,
        {
            let idx = (op.first + i) as usize;
            if state_eq(bstate[idx], BlockState::Scrubbing) && bowner[idx] == tag {
                bstate[idx] = BlockState::FreeDirty;
                bowner[idx] = 0;
            }
            i += 1;
        }
        arr_set(&mut self.scrubs, ticket.slot, empty_scrub_op());
        Ok(())
    }

    /// Allocate a contiguous run of `num_blocks` `FreeClean` 2 MiB blocks for
    /// `owner` (never block 0, never from dirty/quarantined blocks).
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if unbuilt or `owner.vm == 0` or `num_blocks == 0`,
    /// [`FbHeapError::Io`] if poisoned, or [`FbHeapError::NoSpace`] if no slice slot
    /// or contiguous clean run is available.
    #[verifier::loop_isolation(false)]
    pub fn alloc_slice(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        owner: OwnerKey,
        num_blocks: u32,
    ) -> (r: Result<SliceHandle, FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            r matches Ok(h) ==> (
                spec_slice_ok(h.slice)
                    && h.owner == owner
                    && h.epoch == final(self).epoch
                    && h.slot < MAX_SLICES
                    && final(self).slices[h.slot as int].live
                    && !final(self).slices[h.slot as int].releasing
                    && final(self).slices[h.slot as int].owner == owner
                    && forall|b: int|
                        final(self).slices[h.slot as int].first as int <= b
                            && b < final(self).slices[h.slot as int].first as int + final(self).slices[h.slot as int].n as int
                            ==> (old(bstate)@[b] == BlockState::FreeClean
                                && #[trigger] final(bstate)@[b] == BlockState::Assigned)
            ),
    {
        if !self.built || bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if self.poisoned {
            return Err(FbHeapError::Io);
        }
        if owner.vm.0 == 0 || num_blocks == 0 || num_blocks > self.usable_end - self.usable_first {
            return Err(FbHeapError::Inval);
        }

        // Find a free slice slot.
        let mut slot: usize = MAX_SLICES;
        let mut s: usize = 0;
        while s < MAX_SLICES
            invariant
                s <= MAX_SLICES,
                slot == MAX_SLICES || (slot < MAX_SLICES && !self.slices@[slot as int].live),
            decreases MAX_SLICES - s,
        {
            if !self.slices[s].live {
                slot = s;
                break;
            }
            s += 1;
        }
        if slot == MAX_SLICES {
            return Err(FbHeapError::NoSpace);
        }

        // Scan `[usable_first, usable_end)` for a contiguous `FreeClean` run of length `num_blocks`.
        let mut found = false;
        let mut first: u32 = self.usable_first;
        let mut run: u32 = 0;
        let mut b: u32 = self.usable_first;
        while b < self.usable_end && !found
            invariant
                self.usable_first <= b <= self.usable_end,
                run <= num_blocks,
                !found ==> run < num_blocks,
                first >= self.usable_first,
                first as int + run as int == b as int,
                forall|k: int| first as int <= k < first as int + run as int ==> (
                    #[trigger] bstate@[k] == BlockState::FreeClean
                ),
                found ==> (run == num_blocks && first as int + num_blocks as int <= self.usable_end as int),
            decreases self.usable_end - b,
        {
            if state_eq(bstate[b as usize], BlockState::FreeClean) {
                run += 1;
                b += 1;
                if run == num_blocks {
                    found = true;
                }
            } else {
                run = 0;
                b += 1;
                first = b;
            }
        }
        if !found {
            return Err(FbHeapError::NoSpace);
        }

        arr_set(
            &mut self.slices,
            slot,
            SliceEntry {
                owner,
                first,
                n: num_blocks,
                live: true,
                releasing: false,
            },
        );

        let tag = (slot + 1) as u8;
        let mut i: u32 = 0;
        while i < num_blocks
            invariant
                i <= num_blocks,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < self.nblocks as int ==> (
                    if first as int <= x < first as int + i as int {
                        #[trigger] bstate@[x] == BlockState::Assigned && bowner@[x] == tag
                    } else {
                        #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                    }
                ),
            decreases num_blocks - i,
        {
            let idx = (first + i) as usize;
            bstate[idx] = BlockState::Assigned;
            bowner[idx] = tag;
            i += 1;
        }

        proof {
            assert((first as u64) <= MAX_BLOCKS as u64);
            assert((num_blocks as u64) <= MAX_BLOCKS as u64);
            assert((num_blocks as u64) * BLOCK_SIZE <= 0x20_0000_0000u64) by (nonlinear_arith)
                requires
                    num_blocks <= MAX_BLOCKS,
                    MAX_BLOCKS == 0x1_0000u32,
                    BLOCK_SIZE == 0x20_0000u64,
            ;
            lemma_block_slice_ok(first, num_blocks);
            assert forall|b: int| 0 <= b < self.nblocks as int
                && #[trigger] bstate@[b] != BlockState::Reserved
                && bstate@[b] != BlockState::Quarantined
                implies rm_clear(self.rm@, self.n_rm as int, b) by {
                assert(old(bstate)@[b] != BlockState::Reserved && old(bstate)@[b] != BlockState::Quarantined);
            };
            assert forall|j: int| 0 <= j < MAX_SLICES as int && j != slot as int && (#[trigger] self.slices[j]).live implies
                ranges_disjoint(self.slices[j].first, self.slices[j].n, first, num_blocks) by {
                if !ranges_disjoint(self.slices[j].first, self.slices[j].n, first, num_blocks) {
                    let x: int = if self.slices[j].first as int >= first as int {
                        self.slices[j].first as int
                    } else {
                        first as int
                    };
                    assert(old(bstate)@[x] == BlockState::FreeClean);
                    assert(old(bstate)@[x] == BlockState::Assigned
                        || old(bstate)@[x] == BlockState::Releasing);
                }
            };
            assert forall|j: int| 0 <= j < MAX_SCRUB_OPS as int && (#[trigger] self.scrubs[j]).live implies
                ranges_disjoint(first, num_blocks, self.scrubs[j].first, self.scrubs[j].count) by {
                if !ranges_disjoint(first, num_blocks, self.scrubs[j].first, self.scrubs[j].count) {
                    let x: int = if self.scrubs[j].first as int >= first as int {
                        self.scrubs[j].first as int
                    } else {
                        first as int
                    };
                    assert(old(bstate)@[x] == BlockState::FreeClean);
                    assert(old(bstate)@[x] == BlockState::Scrubbing);
                }
            };
        }

        Ok(SliceHandle {
            slot,
            slice: VramSlice {
                base: (first as u64) * BLOCK_SIZE,
                size: (num_blocks as u64) * BLOCK_SIZE,
            },
            owner,
            epoch: self.epoch,
        })
    }

    /// Exact unbounded-integer check that `[addr, addr + len)` lies inside the
    /// live, non-releasing slice named by `handle` on an unpoisoned heap.
    ///
    /// Returns `false` if the heap is unbuilt or `self.poisoned` is set.
    /// Under `self.wf(bstate, bowner)`, `in_slice(...) == true` implies:
    /// * `!self.poisoned`,
    /// * every block in `[s.first .. s.first + s.n)` is `BlockState::Assigned`
    ///   with owner `handle.owner` (`bowner[b] == handle.slot + 1`) and clear of
    ///   all recorded GSP-RM allocations, and
    /// * the slice is pairwise disjoint from every other live slice (and hence
    ///   from all other VMs).
    pub fn in_slice(&self, handle: SliceHandle, addr: u64, len: u64) -> (r: bool)
        ensures
            r ==> (
                self.built
                    && !self.poisoned
                    && handle.epoch == self.epoch
                    && handle.slot < MAX_SLICES
                    && self.slices[handle.slot as int].live
                    && !self.slices[handle.slot as int].releasing
                    && self.slices[handle.slot as int].owner == handle.owner
                    && self.slices[handle.slot as int].first <= MAX_BLOCKS
                    && self.slices[handle.slot as int].n <= MAX_BLOCKS - self.slices[handle.slot as int].first
                    && handle.slice.base as int == (self.slices[handle.slot as int].first as int) * (BLOCK_SIZE as int)
                    && handle.slice.size as int == (self.slices[handle.slot as int].n as int) * (BLOCK_SIZE as int)
                    && handle.slice.base <= addr
                    && (addr as int) + (len as int) <= (handle.slice.base as int) + (handle.slice.size as int)
            ),
            forall|bs: Seq<BlockState>, bo: Seq<u8>|
                (r && #[trigger] self.wf(bs, bo)) ==> (
                    (forall|b: int|
                        self.slices[handle.slot as int].first as int <= b
                            && b < self.slices[handle.slot as int].first as int + self.slices[handle.slot as int].n as int
                            ==> (
                                #[trigger] bs[b] == BlockState::Assigned
                                    && bo[b] == (handle.slot + 1) as u8
                                    && rm_clear(self.rm@, self.n_rm as int, b)
                            ))
                    && (forall|j: int|
                        0 <= j < MAX_SLICES as int
                            && j != handle.slot as int
                            && (#[trigger] self.slices[j]).live
                            ==> ranges_disjoint(
                                self.slices[handle.slot as int].first,
                                self.slices[handle.slot as int].n,
                                self.slices[j].first,
                                self.slices[j].n,
                            ))
                ),
    {
        if !self.built || self.poisoned || handle.epoch != self.epoch || handle.slot >= MAX_SLICES {
            return false;
        }
        let s = self.slices[handle.slot];
        if !s.live || s.releasing || !owner_eq(s.owner, handle.owner) {
            return false;
        }
        if s.first > MAX_BLOCKS || s.n > MAX_BLOCKS - s.first {
            return false;
        }
        let base = (s.first as u64) * BLOCK_SIZE;
        let size = (s.n as u64) * BLOCK_SIZE;
        if handle.slice.base != base || handle.slice.size != size {
            return false;
        }
        addr >= base && range_ok(addr - base, len, size)
    }

    /// Defense-in-depth slice membership check that additionally inspects the
    /// backing `bstate` and `bowner` arrays across `[s.first .. s.first + s.n)`
    /// to verify every underlying 2 MiB block is `BlockState::Assigned` to
    /// `handle.slot + 1` (never quarantined or overlapped by `note_rm_alloc`).
    #[verifier::loop_isolation(false)]
    pub fn in_slice_with_blocks(
        &self,
        bstate: &[BlockState],
        bowner: &[u8],
        handle: SliceHandle,
        addr: u64,
        len: u64,
    ) -> (r: bool)
        ensures
            r ==> (
                self.built
                    && !self.poisoned
                    && handle.epoch == self.epoch
                    && handle.slot < MAX_SLICES
                    && self.slices[handle.slot as int].live
                    && !self.slices[handle.slot as int].releasing
                    && self.slices[handle.slot as int].owner == handle.owner
                    && self.slices[handle.slot as int].first <= MAX_BLOCKS
                    && self.slices[handle.slot as int].n <= MAX_BLOCKS - self.slices[handle.slot as int].first
                    && handle.slice.base as int == (self.slices[handle.slot as int].first as int) * (BLOCK_SIZE as int)
                    && handle.slice.size as int == (self.slices[handle.slot as int].n as int) * (BLOCK_SIZE as int)
                    && handle.slice.base <= addr
                    && (addr as int) + (len as int) <= (handle.slice.base as int) + (handle.slice.size as int)
                    && self.slices[handle.slot as int].first as int + self.slices[handle.slot as int].n as int <= bstate@.len()
                    && self.slices[handle.slot as int].first as int + self.slices[handle.slot as int].n as int <= bowner@.len()
                    && (forall|b: int|
                        self.slices[handle.slot as int].first as int <= b
                            && b < self.slices[handle.slot as int].first as int + self.slices[handle.slot as int].n as int
                            ==> (
                                #[trigger] bstate@[b] == BlockState::Assigned
                                    && bowner@[b] == (handle.slot + 1) as u8
                            ))
            ),
            (r && self.wf(bstate@, bowner@)) ==> (
                (forall|b: int|
                    self.slices[handle.slot as int].first as int <= b
                        && b < self.slices[handle.slot as int].first as int + self.slices[handle.slot as int].n as int
                        ==> rm_clear(self.rm@, self.n_rm as int, b))
                && (forall|j: int|
                    0 <= j < MAX_SLICES as int
                        && j != handle.slot as int
                        && (#[trigger] self.slices[j]).live
                        ==> ranges_disjoint(
                            self.slices[handle.slot as int].first,
                            self.slices[handle.slot as int].n,
                            self.slices[j].first,
                            self.slices[j].n,
                        ))
            ),
    {
        if !self.in_slice(handle, addr, len) {
            return false;
        }
        let s = self.slices[handle.slot];
        let first_usize = s.first as usize;
        let n_usize = s.n as usize;
        if s.n == 0 || first_usize > bstate.len() || n_usize > bstate.len() - first_usize {
            return false;
        }
        if first_usize > bowner.len() || n_usize > bowner.len() - first_usize {
            return false;
        }
        let tag = (handle.slot + 1) as u8;
        let mut i: u32 = 0;
        while i < s.n
            invariant
                i <= s.n,
                s == self.slices[handle.slot as int],
                first_usize == s.first as usize,
                n_usize == s.n as usize,
                first_usize + n_usize <= bstate@.len(),
                first_usize + n_usize <= bowner@.len(),
                forall|b: int|
                    s.first as int <= b < s.first as int + i as int
                        ==> (#[trigger] bstate@[b] == BlockState::Assigned && bowner@[b] == tag),
            decreases s.n - i,
        {
            let idx = (s.first + i) as usize;
            if !state_eq(bstate[idx], BlockState::Assigned) || bowner[idx] != tag {
                return false;
            }
            i += 1;
        }
        proof {
            if self.wf(bstate@, bowner@) {
                assert forall|b: int|
                    s.first as int <= b < s.first as int + s.n as int
                    implies rm_clear(self.rm@, self.n_rm as int, b) by {
                    assert(bstate@[b] == BlockState::Assigned);
                };
                assert(forall|j: int|
                    0 <= j < MAX_SLICES as int
                        && j != handle.slot as int
                        && (#[trigger] self.slices[j]).live
                        ==> ranges_disjoint(
                            s.first,
                            s.n,
                            self.slices[j].first,
                            self.slices[j].n,
                        ));
            }
        }
        true
    }

    /// O(1) defense-in-depth slice membership check for hot-path PTE mirroring:
    /// verifies `in_slice(handle, addr, len)` AND inspects `bstate`/`bowner` across
    /// the exact 2 MiB blocks covered by `[addr, addr + len)` (rather than all blocks
    /// of an 8 GiB slice), proving every accessed block is `BlockState::Assigned` to
    /// `handle.slot + 1` (and `rm_clear` under `self.wf`).
    #[verifier::loop_isolation(false)]
    pub fn in_slice_range_with_blocks(
        &self,
        bstate: &[BlockState],
        bowner: &[u8],
        handle: SliceHandle,
        addr: u64,
        len: u64,
    ) -> (r: bool)
        ensures
            r ==> (
                self.built
                    && !self.poisoned
                    && handle.epoch == self.epoch
                    && handle.slot < MAX_SLICES
                    && self.slices[handle.slot as int].live
                    && !self.slices[handle.slot as int].releasing
                    && self.slices[handle.slot as int].owner == handle.owner
                    && handle.slice.base <= addr
                    && (addr as int) + (len as int) <= (handle.slice.base as int) + (handle.slice.size as int)
                    && (len > 0 ==> (
                        ((addr as int) / (BLOCK_SIZE as int)) <= (((addr as int) + (len as int) - 1) / (BLOCK_SIZE as int))
                        && (((addr as int) + (len as int) - 1) / (BLOCK_SIZE as int)) < bstate@.len()
                        && (((addr as int) + (len as int) - 1) / (BLOCK_SIZE as int)) < bowner@.len()
                        && (forall|b: int|
                            ((addr as int) / (BLOCK_SIZE as int)) <= b
                                && b <= (((addr as int) + (len as int) - 1) / (BLOCK_SIZE as int))
                                ==> (
                                    #[trigger] bstate@[b] == BlockState::Assigned
                                        && bowner@[b] == (handle.slot + 1) as u8
                                ))
                    ))
            ),
            (r && len > 0 && self.wf(bstate@, bowner@)) ==> (
                forall|b: int|
                    ((addr as int) / (BLOCK_SIZE as int)) <= b
                        && b <= (((addr as int) + (len as int) - 1) / (BLOCK_SIZE as int))
                        ==> rm_clear(self.rm@, self.n_rm as int, b)
            ),
    {
        if !self.in_slice(handle, addr, len) {
            return false;
        }
        if len == 0 {
            return true;
        }
        let end = match addr.checked_add(len) {
            Some(e) => e,
            None => return false,
        };
        let last_byte = end - 1u64;
        let b_first_u64 = addr / BLOCK_SIZE;
        let b_last_u64 = last_byte / BLOCK_SIZE;
        if b_last_u64 >= bstate.len() as u64 || b_last_u64 >= bowner.len() as u64 {
            return false;
        }
        let b_first = b_first_u64 as usize;
        let b_last = b_last_u64 as usize;
        let tag = (handle.slot + 1) as u8;
        let mut b: usize = b_first;
        while b <= b_last
            invariant
                b_first <= b,
                b <= b_last + 1,
                b_first as int == (addr as int) / (BLOCK_SIZE as int),
                b_last as int == ((addr as int) + (len as int) - 1) / (BLOCK_SIZE as int),
                b_last < bstate@.len(),
                b_last < bowner@.len(),
                tag == (handle.slot + 1) as u8,
                forall|k: int|
                    b_first as int <= k < b as int
                        ==> (#[trigger] bstate@[k] == BlockState::Assigned && bowner@[k] == tag),
            decreases (b_last + 1) - b,
        {
            if !state_eq(bstate[b], BlockState::Assigned) || bowner[b] != tag {
                return false;
            }
            b += 1;
        }
        proof {
            if self.wf(bstate@, bowner@) {
                let s = self.slices[handle.slot as int];
                assert(s.first as int + s.n as int <= self.nblocks as int);
                assert(handle.slice.base as int == (s.first as int) * (BLOCK_SIZE as int));
                assert(handle.slice.size as int == (s.n as int) * (BLOCK_SIZE as int));
                assert((addr as int) + (len as int) <= ((s.first as int) + (s.n as int)) * (BLOCK_SIZE as int));
                assert(b_last < self.nblocks as usize);
                assert forall|k: int|
                    b_first as int <= k && k <= b_last as int
                    implies rm_clear(self.rm@, self.n_rm as int, k) by {
                    assert(0 <= k < self.nblocks as int);
                    assert(bstate@[k] == BlockState::Assigned);
                };
            }
        }
        true
    }

    /// Begin releasing a live slice (`Assigned -> Releasing`).
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if unbuilt, or [`FbHeapError::Stale`] if
    /// the handle does not match a live, non-releasing slice.
    #[verifier::loop_isolation(false)]
    pub fn begin_release(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        handle: SliceHandle,
    ) -> (r: Result<(), FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            r.is_ok() ==> (
                handle.slot < MAX_SLICES
                    && final(self).slices[handle.slot as int].live
                    && final(self).slices[handle.slot as int].releasing
            ),
    {
        if !self.built || bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if handle.epoch != self.epoch || handle.slot >= MAX_SLICES {
            return Err(FbHeapError::Stale);
        }
        let s = self.slices[handle.slot];
        if !s.live || s.releasing || !owner_eq(s.owner, handle.owner) {
            return Err(FbHeapError::Stale);
        }

        let tag = (handle.slot + 1) as u8;
        let mut i: u32 = 0;
        while i < s.n
            invariant
                i <= s.n,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < self.nblocks as int ==> (
                    if s.first as int <= x < s.first as int + i as int {
                        if old(bstate)@[x] == BlockState::Assigned && old(bowner)@[x] == tag {
                            #[trigger] bstate@[x] == BlockState::Releasing && bowner@[x] == tag
                        } else {
                            #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                        }
                    } else {
                        #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                    }
                ),
            decreases s.n - i,
        {
            let idx = (s.first + i) as usize;
            if state_eq(bstate[idx], BlockState::Assigned) && bowner[idx] == tag {
                bstate[idx] = BlockState::Releasing;
            }
            i += 1;
        }

        arr_set(
            &mut self.slices,
            handle.slot,
            SliceEntry {
                owner: s.owner,
                first: s.first,
                n: s.n,
                live: true,
                releasing: true,
            },
        );
        Ok(())
    }

    /// Finish releasing a slice (`Releasing -> FreeDirty` if `clean`, else
    /// `Releasing -> Quarantined`) and free its slice slot.
    ///
    /// # Errors
    /// Returns [`FbHeapError::Inval`] if unbuilt, or [`FbHeapError::Stale`] if
    /// the handle does not match a live releasing slice.
    #[verifier::loop_isolation(false)]
    pub fn finish_release(
        &mut self,
        bstate: &mut [BlockState],
        bowner: &mut [u8],
        handle: SliceHandle,
        clean: bool,
    ) -> (r: Result<(), FbHeapError>)
        requires
            old(self).wf(old(bstate)@, old(bowner)@),
        ensures
            final(self).wf(final(bstate)@, final(bowner)@),
            old(self).built ==> blocks_step_ok(old(bstate)@, final(bstate)@, old(self).nblocks as int),
            r.is_ok() ==> (
                handle.slot < MAX_SLICES
                    && !final(self).slices[handle.slot as int].live
                    && forall|b: int|
                        old(self).slices[handle.slot as int].first as int <= b
                            && b < old(self).slices[handle.slot as int].first as int + old(self).slices[handle.slot as int].n as int
                            ==> (
                                (!clean ==> #[trigger] final(bstate)@[b] == BlockState::Quarantined)
                                    && (clean ==> (final(bstate)@[b] == BlockState::FreeDirty
                                        || final(bstate)@[b] == BlockState::Quarantined))
                            )
            ),
    {
        if !self.built || bstate.len() < self.nblocks as usize || bowner.len() < self.nblocks as usize {
            return Err(FbHeapError::Inval);
        }
        if handle.epoch != self.epoch || handle.slot >= MAX_SLICES {
            return Err(FbHeapError::Stale);
        }
        let s = self.slices[handle.slot];
        if !s.live || !s.releasing || !owner_eq(s.owner, handle.owner) {
            return Err(FbHeapError::Stale);
        }

        let tag = (handle.slot + 1) as u8;
        let next_st = if clean { BlockState::FreeDirty } else { BlockState::Quarantined };
        let mut i: u32 = 0;
        while i < s.n
            invariant
                i <= s.n,
                bstate@.len() == old(bstate)@.len(),
                bowner@.len() == old(bowner)@.len(),
                forall|x: int| 0 <= x < self.nblocks as int ==> (
                    if s.first as int <= x < s.first as int + i as int {
                        if old(bstate)@[x] == BlockState::Releasing && old(bowner)@[x] == tag {
                            #[trigger] bstate@[x] == next_st && bowner@[x] == 0u8
                        } else {
                            #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                        }
                    } else {
                        #[trigger] bstate@[x] == old(bstate)@[x] && bowner@[x] == old(bowner)@[x]
                    }
                ),
            decreases s.n - i,
        {
            let idx = (s.first + i) as usize;
            if state_eq(bstate[idx], BlockState::Releasing) && bowner[idx] == tag {
                bstate[idx] = next_st;
                bowner[idx] = 0;
            }
            i += 1;
        }

        arr_set(&mut self.slices, handle.slot, empty_slice_entry());
        Ok(())
    }
}

} // verus!
