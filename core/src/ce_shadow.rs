//! Verus-verified host-owned immutable physical-CE shadow command ring & lease
//! state machine (PR #4).
//!
//! Security guarantees (`#![no_std]`, `#![forbid(unsafe_code)]`, zero
//! `assume`/`admit`/`external_body`):
//! - **Disjoint live spans**: Sum of live `pb_consumed_dw` equals `pb_used_dw`,
//!   sum of live `gpe_cnt` equals `gpe_used`, and any pending reservation fits
//!   strictly within remaining unused capacity (`pb_used_dw + pb_consumed_dw <=
//!   pb_cap_dw` and `gpe_used + gpe_cnt < gpe_cap`), guaranteeing zero overlap
//!   with any in-flight GPU pushbuffer or GPFIFO entry and preventing ring-full
//!   `GP_PUT == GP_GET` ambiguity.
//! - **Contiguous PB spans with exact wrap accounting**: Every reserved PB span
//!   lies contiguously in `[pb_start_dw .. pb_start_dw + pb_len_dw) <= pb_cap_dw`;
//!   tail wrap padding is tracked in `pb_consumed_dw` so reclamation restores
//!   exact ring offsets.
//! - **One-way publication**: `abort_unpublished` is permitted ONLY in
//!   `Reserved`/`Sealed` before `publish`; once `publish` commits a lease, it
//!   cannot be aborted and can ONLY be reclaimed by matching
//!   `(vm_gen, chan_inc, submit_seq)` trusted completion or confirmed hardware
//!   isolation (`reset_after_confirmed_isolation(true)`).
//! - **Stale/forged completion rejection & sequence exhaustion fail-closed**:
//!   Completions with mismatched `(vm_gen, chan_inc)` or `completed_seq < oldest`
//!   retire 0 leases; `submit_seq == u64::MAX` or non-monotonic sequences are
//!   rejected fail-closed.

#![allow(
    missing_docs,
    clippy::assign_op_pattern,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::manual_range_contains,
    clippy::must_use_candidate,
    clippy::too_many_lines
)]

use vstd::prelude::*;

verus! {

/// Maximum concurrent in-flight shadowed CE batches tracked per protected channel.
pub const CE_SHADOW_MAX_LEASES: usize = 64;

/// Default host shadow pushbuffer ring size in 32-bit dwords (`1 MiB`).
pub const CE_SHADOW_DEFAULT_PB_DW: u32 = 262_144u32;

/// Upper bound on host shadow pushbuffer ring size in 32-bit dwords (`4 MiB`).
pub const CE_SHADOW_MAX_PB_DW: u32 = 1_048_576u32;

/// Upper bound on host shadow GPFIFO entries supported by the shadow ring.
pub const CE_SHADOW_MAX_GPE_CAP: u32 = 4096u32;

/// Upper bound on guest-visible GPFIFO entries tracked by the cursor model
/// (Windows WDDM paging CE channels allocate 16,384..65,536 guest GPEs).
pub const CE_SHADOW_MAX_GUEST_GPE_CAP: u32 = 65_536u32;

/// Lifecycle phase of the single in-progress (unpublished) transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowPhase {
    /// No active unpublished transaction.
    Idle,
    /// Space reserved in shadow ring; host is copying/validating guest bytes.
    Reserved,
    /// All bytes in the reserved span validated and relocated; ready to publish.
    Sealed,
}

/// Outcome of [`CeShadowRing::reserve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveStatus {
    /// Reservation succeeded; caller may copy into `[pb_start_dw .. pb_start_dw + pb_len_dw)`.
    Ok,
    /// Temporarily out of PB, GPE, or lease capacity while in-flight batches exist; wait & retry.
    RetryFull,
    /// Batch can never fit in this ring's configured capacity (or zero-sized); reject deterministically.
    TooLarge,
    /// Ring already has an open reservation or invalid parameters.
    InvalidState,
}

/// Unpublished reservation metadata owned by the active submission transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowReservation {
    pub res_id: u64,
    pub pb_start_dw: u32,
    pub pb_len_dw: u32,
    pub pb_consumed_dw: u32,
    pub gpe_start: u32,
    pub gpe_cnt: u32,
    pub guest_put_after: u32,
}

impl ShadowReservation {
    pub const fn empty() -> Self {
        Self {
            res_id: 0,
            pb_start_dw: 0,
            pb_len_dw: 0,
            pb_consumed_dw: 0,
            gpe_start: 0,
            gpe_cnt: 0,
            guest_put_after: 0,
        }
    }
}

/// Published in-flight lease guarding one batch of immutable host shadow commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowLease {
    pub active: bool,
    pub vm_gen: u64,
    pub chan_inc: u64,
    pub submit_seq: u64,
    pub pb_start_dw: u32,
    pub pb_len_dw: u32,
    pub pb_consumed_dw: u32,
    pub gpe_start: u32,
    pub gpe_cnt: u32,
    pub guest_put_after: u32,
    pub hw_put_after: u32,
}

impl ShadowLease {
    pub const fn empty() -> (r: Self)
        ensures
            !r.active,
            r.vm_gen == 0,
            r.chan_inc == 0,
            r.submit_seq == 0,
            r.pb_start_dw == 0,
            r.pb_len_dw == 0,
            r.pb_consumed_dw == 0,
            r.gpe_start == 0,
            r.gpe_cnt == 0,
            r.guest_put_after == 0,
            r.hw_put_after == 0,
    {
        Self {
            active: false,
            vm_gen: 0,
            chan_inc: 0,
            submit_seq: 0,
            pb_start_dw: 0,
            pb_len_dw: 0,
            pb_consumed_dw: 0,
            gpe_start: 0,
            gpe_cnt: 0,
            guest_put_after: 0,
            hw_put_after: 0,
        }
    }
}

/// Outcome of [`CeShadowRing::retire_up_to`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetireSummary {
    /// Number of leases retired by this completion observation.
    pub retired_count: u32,
    /// Updated guest-visible `USERD.GP_GET` value after retirement.
    pub new_guest_gp_get: u32,
    /// Number of in-flight leases still remaining after retirement.
    pub remaining_leases: u32,
}

/// Pure linear ring-offset helper for `0 <= base < cap` and `0 <= delta <= cap`.
pub open spec fn ring_add(base: int, delta: int, cap: int) -> int {
    if base + delta >= cap {
        base + delta - cap
    } else {
        base + delta
    }
}

/// Pure linear FIFO slot index for `0 <= head < 64` and `0 <= offset < 64`.
pub open spec fn fifo_slot(head: u32, offset: int) -> int {
    ring_add(head as int, offset, CE_SHADOW_MAX_LEASES as int)
}

/// Trigger-friendly view of the `k`-th FIFO lease starting from `head`.
pub open spec fn lease_at(leases: Seq<ShadowLease>, head: u32, k: int) -> ShadowLease {
    leases[fifo_slot(head, k)]
}

/// Spec helper: sum of `pb_consumed_dw` for the first `n` active leases starting at `head`.
pub open spec fn sum_pb_consumed(
    leases: Seq<ShadowLease>,
    head: u32,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_pb_consumed(leases, head, n - 1)
            + lease_at(leases, head, n - 1).pb_consumed_dw as int
    }
}

/// Spec helper: sum of `gpe_cnt` for the first `n` active leases starting at `head`.
pub open spec fn sum_gpe_cnt(
    leases: Seq<ShadowLease>,
    head: u32,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_gpe_cnt(leases, head, n - 1)
            + lease_at(leases, head, n - 1).gpe_cnt as int
    }
}

/// Spec predicate: lease `l` at FIFO index `k` sits at the exact circular PB/GPE
/// position determined by `sum_pb_consumed(.., k)` and `sum_gpe_cnt(.., k)`.
/// Recursive positional chain invariant tying EVERY live lease `0 .. n` directly
/// to its predecessor's ending PB and GPE ring cursors (zero quantifier trigger
/// overhead, O(1) pop-head preservation).
pub open spec fn leases_chain_ok(
    leases: Seq<ShadowLease>,
    head: u32,
    n: int,
    pb_cur: int,
    pb_cap: int,
    gpe_cur: int,
    gpe_cap: int,
) -> bool
    decreases n,
{
    if n <= 0 {
        true
    } else {
        let l = leases[head as int];
        let next_head = ring_add(head as int, 1, CE_SHADOW_MAX_LEASES as int) as u32;
        &&& (
            (l.pb_start_dw as int == pb_cur && l.pb_consumed_dw == l.pb_len_dw)
            || (l.pb_start_dw == 0
                && l.pb_consumed_dw as int == (pb_cap - pb_cur) + l.pb_len_dw as int)
        )
        &&& l.gpe_start as int == gpe_cur
        &&& leases_chain_ok(
            leases,
            next_head,
            n - 1,
            ring_add(pb_cur, l.pb_consumed_dw as int, pb_cap),
            pb_cap,
            ring_add(gpe_cur, l.gpe_cnt as int, gpe_cap),
            gpe_cap,
        )
    }
}

/// Lemma: `leases_chain_ok` is preserved when slots outside `[0 .. n)` change.
proof fn lemma_chain_unchanged_outside(
    old_leases: Seq<ShadowLease>,
    new_leases: Seq<ShadowLease>,
    head: u32,
    n: int,
    pb_cur: int,
    pb_cap: int,
    gpe_cur: int,
    gpe_cap: int,
)
    requires
        old_leases.len() == CE_SHADOW_MAX_LEASES,
        new_leases.len() == CE_SHADOW_MAX_LEASES,
        0 <= n <= CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
        leases_chain_ok(old_leases, head, n, pb_cur, pb_cap, gpe_cur, gpe_cap),
        forall|k: int| 0 <= k < n ==>
            #[trigger] lease_at(new_leases, head, k) == lease_at(old_leases, head, k),
    ensures
        leases_chain_ok(new_leases, head, n, pb_cur, pb_cap, gpe_cur, gpe_cap),
    decreases n,
{
    if n > 0 {
        let next_head = ring_add(head as int, 1, CE_SHADOW_MAX_LEASES as int) as u32;
        assert(lease_at(new_leases, head, 0) == lease_at(old_leases, head, 0));
        assert(new_leases[head as int] == old_leases[head as int]);
        assert forall|k: int| 0 <= k < n - 1 implies
            #[trigger] lease_at(new_leases, next_head, k) == lease_at(old_leases, next_head, k) by {
            assert(fifo_slot(next_head, k) == fifo_slot(head, k + 1));
            assert(lease_at(new_leases, head, k + 1) == lease_at(old_leases, head, k + 1));
        };
        lemma_chain_unchanged_outside(
            old_leases,
            new_leases,
            next_head,
            n - 1,
            ring_add(pb_cur, old_leases[head as int].pb_consumed_dw as int, pb_cap),
            pb_cap,
            ring_add(gpe_cur, old_leases[head as int].gpe_cnt as int, gpe_cap),
            gpe_cap,
        );
    }
}

/// Lemma: appending a valid lease at `fifo_slot(head, n)` extends `leases_chain_ok` from `n` to `n + 1`.
proof fn lemma_chain_append(
    leases: Seq<ShadowLease>,
    head: u32,
    n: int,
    pb_cur: int,
    pb_cap: int,
    gpe_cur: int,
    gpe_cap: int,
    pb_used_n: int,
    gpe_used_n: int,
)
    requires
        leases.len() == CE_SHADOW_MAX_LEASES,
        0 <= n < CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
        pb_cap >= 1,
        gpe_cap >= 2,
        0 <= pb_cur < pb_cap,
        0 <= gpe_cur < gpe_cap,
        0 <= pb_used_n <= pb_cap,
        0 <= gpe_used_n < gpe_cap,
        sum_pb_consumed(leases, head, n) == pb_used_n,
        sum_gpe_cnt(leases, head, n) == gpe_used_n,
        leases_chain_ok(leases, head, n, pb_cur, pb_cap, gpe_cur, gpe_cap),
        ({
            let last = lease_at(leases, head, n);
            let pb_end = ring_add(pb_cur, pb_used_n, pb_cap);
            let gpe_end = ring_add(gpe_cur, gpe_used_n, gpe_cap);
            &&& (
                (last.pb_start_dw as int == pb_end && last.pb_consumed_dw == last.pb_len_dw)
                || (last.pb_start_dw == 0
                    && last.pb_consumed_dw as int == (pb_cap - pb_end) + last.pb_len_dw as int)
            )
            &&& last.gpe_start as int == gpe_end
        }),
    ensures
        leases_chain_ok(leases, head, n + 1, pb_cur, pb_cap, gpe_cur, gpe_cap),
    decreases n,
{
    if n > 0 {
        let next_head = ring_add(head as int, 1, CE_SHADOW_MAX_LEASES as int) as u32;
        let l0 = leases[head as int];
        assert forall|k: int| 0 <= k < n - 1 implies
            #[trigger] lease_at(leases, next_head, k) == lease_at(leases, head, k + 1) by {
            assert(fifo_slot(next_head, k) == fifo_slot(head, k + 1));
        };
        lemma_sum_pop_head(leases, leases, head, next_head, n);
        lemma_sum_nonneg(leases, next_head, n - 1);
        assert(fifo_slot(next_head, n - 1) == fifo_slot(head, n));
        lemma_ring_add_shift(pb_cur, l0.pb_consumed_dw as int, sum_pb_consumed(leases, next_head, n - 1), pb_cap);
        lemma_ring_add_shift(gpe_cur, l0.gpe_cnt as int, sum_gpe_cnt(leases, next_head, n - 1), gpe_cap);
        lemma_chain_append(
            leases,
            next_head,
            n - 1,
            ring_add(pb_cur, l0.pb_consumed_dw as int, pb_cap),
            pb_cap,
            ring_add(gpe_cur, l0.gpe_cnt as int, gpe_cap),
            gpe_cap,
            sum_pb_consumed(leases, next_head, n - 1),
            sum_gpe_cnt(leases, next_head, n - 1),
        );
    } else {
        let next_head = ring_add(head as int, 1, CE_SHADOW_MAX_LEASES as int) as u32;
        assert(fifo_slot(head, 0) == head as int);
        assert(lease_at(leases, head, 0) == leases[head as int]);
        assert(pb_used_n == 0);
        assert(gpe_used_n == 0);
        assert(ring_add(pb_cur, 0, pb_cap) == pb_cur);
        assert(ring_add(gpe_cur, 0, gpe_cap) == gpe_cur);
        assert(leases_chain_ok(
            leases,
            next_head,
            0,
            ring_add(pb_cur, leases[head as int].pb_consumed_dw as int, pb_cap),
            pb_cap,
            ring_add(gpe_cur, leases[head as int].gpe_cnt as int, gpe_cap),
            gpe_cap,
        ));
    }
}

/// Lemma: `leases_chain_ok` implies every lease `k` sits at `ring_add(pb_cur, prefix_k, pb_cap)`.
proof fn lemma_chain_at(
    leases: Seq<ShadowLease>,
    head: u32,
    n: int,
    k: int,
    pb_cur: int,
    pb_cap: int,
    gpe_cur: int,
    gpe_cap: int,
)
    requires
        leases.len() == CE_SHADOW_MAX_LEASES,
        0 <= k < n <= CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
        pb_cap >= 1,
        gpe_cap >= 2,
        0 <= pb_cur < pb_cap,
        0 <= gpe_cur < gpe_cap,
        sum_pb_consumed(leases, head, n) <= pb_cap,
        sum_gpe_cnt(leases, head, n) < gpe_cap,
        leases_chain_ok(leases, head, n, pb_cur, pb_cap, gpe_cur, gpe_cap),
    ensures
        ({
            let lk = lease_at(leases, head, k);
            let pb_slot = ring_add(pb_cur, sum_pb_consumed(leases, head, k), pb_cap);
            let gpe_slot = ring_add(gpe_cur, sum_gpe_cnt(leases, head, k), gpe_cap);
            &&& (
                (lk.pb_start_dw as int == pb_slot && lk.pb_consumed_dw == lk.pb_len_dw)
                || (lk.pb_start_dw == 0
                    && lk.pb_consumed_dw as int == (pb_cap - pb_slot) + lk.pb_len_dw as int)
            )
            &&& lk.gpe_start as int == gpe_slot
        }),
    decreases k,
{
    if k == 0 {
        assert(fifo_slot(head, 0) == head as int);
        assert(sum_pb_consumed(leases, head, 0) == 0);
        assert(sum_gpe_cnt(leases, head, 0) == 0);
    } else {
        let next_head = ring_add(head as int, 1, CE_SHADOW_MAX_LEASES as int) as u32;
        let l0 = leases[head as int];
        assert forall|m: int| 0 <= m < n - 1 implies
            #[trigger] lease_at(leases, next_head, m) == lease_at(leases, head, m + 1) by {
            assert(fifo_slot(next_head, m) == fifo_slot(head, m + 1));
        };
        lemma_sum_pop_head(leases, leases, head, next_head, n);
        lemma_sum_pop_head(leases, leases, head, next_head, k);
        lemma_sum_nonneg(leases, next_head, k - 1);
        lemma_sum_monotone(leases, next_head, k - 1, n - 1);
        lemma_ring_add_shift(pb_cur, l0.pb_consumed_dw as int, sum_pb_consumed(leases, next_head, k - 1), pb_cap);
        lemma_ring_add_shift(gpe_cur, l0.gpe_cnt as int, sum_gpe_cnt(leases, next_head, k - 1), gpe_cap);
        assert(fifo_slot(next_head, k - 1) == fifo_slot(head, k));
        lemma_chain_at(
            leases,
            next_head,
            n - 1,
            k - 1,
            ring_add(pb_cur, l0.pb_consumed_dw as int, pb_cap),
            pb_cap,
            ring_add(gpe_cur, l0.gpe_cnt as int, gpe_cap),
            gpe_cap,
        );
    }
}

/// Lemma: advancing a circular ring head by `step` shifts `ring_add(head, step + rem, cap)`
/// to `ring_add(new_head, rem, cap)`.
proof fn lemma_ring_add_shift(head: int, step: int, rem: int, cap: int)
    requires
        cap > 0,
        0 <= head < cap,
        0 <= step,
        0 <= rem,
        step + rem <= cap,
    ensures
        ring_add(ring_add(head, step, cap), rem, cap) == ring_add(head, step + rem, cap),
{
}

/// Helper lemma: `sum_pb_consumed` and `sum_gpe_cnt` are monotone in `n`.
proof fn lemma_sum_monotone(leases: Seq<ShadowLease>, head: u32, a: int, b: int)
    requires
        leases.len() == CE_SHADOW_MAX_LEASES,
        0 <= a <= b <= CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
    ensures
        sum_pb_consumed(leases, head, a) <= sum_pb_consumed(leases, head, b),
        sum_gpe_cnt(leases, head, a) <= sum_gpe_cnt(leases, head, b),
    decreases b - a,
{
    if a < b {
        lemma_sum_monotone(leases, head, a, b - 1);
    }
}

/// Helper lemma: `sum_pb_consumed` and `sum_gpe_cnt` are always non-negative.
proof fn lemma_sum_nonneg(leases: Seq<ShadowLease>, head: u32, n: int)
    requires
        leases.len() == CE_SHADOW_MAX_LEASES,
        0 <= n <= CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
    ensures
        sum_pb_consumed(leases, head, n) >= 0,
        sum_gpe_cnt(leases, head, n) >= 0,
    decreases n,
{
    if n > 0 {
        lemma_sum_nonneg(leases, head, n - 1);
    }
}

/// Lemma: updating a slot outside `[0 .. n)` preserves `sum_pb_consumed` and `sum_gpe_cnt`.
proof fn lemma_sum_unchanged_outside(
    old_leases: Seq<ShadowLease>,
    new_leases: Seq<ShadowLease>,
    head: u32,
    n: int,
)
    requires
        old_leases.len() == CE_SHADOW_MAX_LEASES,
        new_leases.len() == CE_SHADOW_MAX_LEASES,
        0 <= n <= CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
        forall|k: int| 0 <= k < n ==>
            #[trigger] lease_at(new_leases, head, k) == lease_at(old_leases, head, k),
    ensures
        sum_pb_consumed(new_leases, head, n) == sum_pb_consumed(old_leases, head, n),
        sum_gpe_cnt(new_leases, head, n) == sum_gpe_cnt(old_leases, head, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_unchanged_outside(old_leases, new_leases, head, n - 1);
    }
}

/// Lemma: popping the head lease subtracts exactly `leases[head].{pb_consumed_dw, gpe_cnt}`.
proof fn lemma_sum_pop_head(
    old_leases: Seq<ShadowLease>,
    new_leases: Seq<ShadowLease>,
    head: u32,
    new_head: u32,
    n: int,
)
    requires
        old_leases.len() == CE_SHADOW_MAX_LEASES,
        new_leases.len() == CE_SHADOW_MAX_LEASES,
        1 <= n <= CE_SHADOW_MAX_LEASES,
        (head as int) < CE_SHADOW_MAX_LEASES,
        new_head as int == ring_add(head as int, 1, CE_SHADOW_MAX_LEASES as int),
        forall|k: int| 0 <= k < n - 1 ==>
            #[trigger] lease_at(new_leases, new_head, k)
                == lease_at(old_leases, head, k + 1),
    ensures
        sum_pb_consumed(old_leases, head, n)
            == old_leases[head as int].pb_consumed_dw as int
                + sum_pb_consumed(new_leases, new_head, n - 1),
        sum_gpe_cnt(old_leases, head, n)
            == old_leases[head as int].gpe_cnt as int
                + sum_gpe_cnt(new_leases, new_head, n - 1),
    decreases n,
{
    if n == 1 {
        assert(fifo_slot(head, 0) == head as int);
        assert(lease_at(old_leases, head, 0) == old_leases[head as int]);
        assert(sum_pb_consumed(old_leases, head, 0) == 0);
        assert(sum_gpe_cnt(old_leases, head, 0) == 0);
        assert(sum_pb_consumed(new_leases, new_head, 0) == 0);
        assert(sum_gpe_cnt(new_leases, new_head, 0) == 0);
    } else {
        lemma_sum_pop_head(old_leases, new_leases, head, new_head, n - 1);
        assert(0 <= n - 2 && n - 2 < n - 1);
        assert(lease_at(new_leases, new_head, n - 2) == lease_at(old_leases, head, n - 1));
    }
}

/// Per-channel bounded host shadow command ring & lease tracker.
pub struct CeShadowRing {
    pub pb_cap_dw: u32,
    pub gpe_cap: u32,
    pub guest_gpe_cap: u32,
    pub pb_head_dw: u32,
    pub pb_tail_dw: u32,
    pub pb_used_dw: u32,
    pub gpe_head: u32,
    pub gpe_tail: u32,
    pub gpe_used: u32,
    pub guest_gp_get: u32,
    pub last_published_seq: u64,
    pub lease_head: u32,
    pub lease_count: u32,
    pub phase: ShadowPhase,
    pub next_res_id: u64,
    pub pending: ShadowReservation,
    pub leases: [ShadowLease; CE_SHADOW_MAX_LEASES],
    pub peak_pb_used_dw: u32,
    pub peak_gpe_used: u32,
    pub total_stalls: u64,
    pub total_copied_bytes: u64,
}

impl CeShadowRing {
    /// Core Verus invariant maintained across every operation (100% linear arithmetic).
    pub open spec fn well_formed(&self) -> bool {
        &&& 1 <= self.pb_cap_dw && self.pb_cap_dw <= CE_SHADOW_MAX_PB_DW
        &&& 2 <= self.gpe_cap && self.gpe_cap <= CE_SHADOW_MAX_GPE_CAP
        &&& 1 <= self.guest_gpe_cap && self.guest_gpe_cap <= CE_SHADOW_MAX_GUEST_GPE_CAP
        &&& self.pb_head_dw < self.pb_cap_dw
        &&& self.pb_tail_dw < self.pb_cap_dw
        &&& self.pb_used_dw <= self.pb_cap_dw
        &&& ring_add(self.pb_head_dw as int, self.pb_used_dw as int, self.pb_cap_dw as int)
            == self.pb_tail_dw as int
        &&& self.gpe_head < self.gpe_cap
        &&& self.gpe_tail < self.gpe_cap
        &&& self.gpe_used < self.gpe_cap
        &&& ring_add(self.gpe_head as int, self.gpe_used as int, self.gpe_cap as int)
            == self.gpe_tail as int
        &&& self.guest_gp_get < self.guest_gpe_cap
        &&& (self.lease_head as int) < CE_SHADOW_MAX_LEASES
        &&& (self.lease_count as int) <= CE_SHADOW_MAX_LEASES
        &&& self.leases@.len() == CE_SHADOW_MAX_LEASES
        &&& (forall|k: int| #![trigger lease_at(self.leases@, self.lease_head, k)]
            0 <= k < self.lease_count as int ==> (
            lease_at(self.leases@, self.lease_head, k).active
            && lease_at(self.leases@, self.lease_head, k).pb_len_dw > 0
            && lease_at(self.leases@, self.lease_head, k).pb_consumed_dw
                >= lease_at(self.leases@, self.lease_head, k).pb_len_dw
            && (lease_at(self.leases@, self.lease_head, k).pb_start_dw as int
                + lease_at(self.leases@, self.lease_head, k).pb_len_dw as int)
                <= self.pb_cap_dw as int
            && lease_at(self.leases@, self.lease_head, k).gpe_cnt > 0
            && lease_at(self.leases@, self.lease_head, k).guest_put_after < self.guest_gpe_cap
            && lease_at(self.leases@, self.lease_head, k).hw_put_after < self.gpe_cap
            && lease_at(self.leases@, self.lease_head, k).submit_seq <= self.last_published_seq
            && lease_at(self.leases@, self.lease_head, k).vm_gen != 0
            && lease_at(self.leases@, self.lease_head, k).chan_inc != 0
        ))
        &&& (forall|k: int| #![trigger lease_at(self.leases@, self.lease_head, k)]
            (self.lease_count as int) <= k < CE_SHADOW_MAX_LEASES ==>
            !lease_at(self.leases@, self.lease_head, k).active)
        &&& (forall|i: int, j: int|
            #![trigger lease_at(self.leases@, self.lease_head, i), lease_at(self.leases@, self.lease_head, j)]
            0 <= i < j < (self.lease_count as int) ==>
            lease_at(self.leases@, self.lease_head, i).submit_seq
                < lease_at(self.leases@, self.lease_head, j).submit_seq)
        &&& sum_pb_consumed(self.leases@, self.lease_head, self.lease_count as int)
            == self.pb_used_dw as int
        &&& sum_gpe_cnt(self.leases@, self.lease_head, self.lease_count as int)
            == self.gpe_used as int
        &&& leases_chain_ok(
            self.leases@,
            self.lease_head,
            self.lease_count as int,
            self.pb_head_dw as int,
            self.pb_cap_dw as int,
            self.gpe_head as int,
            self.gpe_cap as int,
        )
        &&& (self.phase != ShadowPhase::Idle ==> (
            self.pending.res_id > 0
            && self.pending.res_id <= self.next_res_id
            && self.pending.pb_len_dw > 0
            && self.pending.pb_consumed_dw >= self.pending.pb_len_dw
            && (self.pending.pb_start_dw as int + self.pending.pb_len_dw as int)
                <= self.pb_cap_dw as int
            && (self.pb_used_dw as int + self.pending.pb_consumed_dw as int)
                <= self.pb_cap_dw as int
            && self.pending.gpe_cnt > 0
            && (self.gpe_used as int + self.pending.gpe_cnt as int) < self.gpe_cap as int
            && self.pending.gpe_start == self.gpe_tail
            && self.pending.guest_put_after < self.guest_gpe_cap
            && (self.lease_count as int) < CE_SHADOW_MAX_LEASES
            && (
                (self.pending.pb_start_dw == self.pb_tail_dw
                    && self.pending.pb_consumed_dw == self.pending.pb_len_dw)
                || (self.pending.pb_start_dw == 0
                    && self.pending.pb_consumed_dw as int
                        == (self.pb_cap_dw as int - self.pb_tail_dw as int)
                            + self.pending.pb_len_dw as int)
            )
        ))
    }

    /// Proof: any two distinct live leases `i < j` occupy strictly disjoint
    /// physical PB dword spans in `[0 .. pb_cap_dw)`.
    pub proof fn lemma_live_leases_pb_disjoint(&self, i: int, j: int)
        requires
            self.well_formed(),
            0 <= i < j < self.lease_count as int,
        ensures
            lease_at(self.leases@, self.lease_head, i).pb_start_dw as int
                + lease_at(self.leases@, self.lease_head, i).pb_len_dw as int
                <= lease_at(self.leases@, self.lease_head, j).pb_start_dw as int
            || lease_at(self.leases@, self.lease_head, j).pb_start_dw as int
                + lease_at(self.leases@, self.lease_head, j).pb_len_dw as int
                <= lease_at(self.leases@, self.lease_head, i).pb_start_dw as int,
    {
        let cap = self.pb_cap_dw as int;
        let h = self.pb_head_dw as int;
        let li = lease_at(self.leases@, self.lease_head, i);
        let lj = lease_at(self.leases@, self.lease_head, j);
        let pi = sum_pb_consumed(self.leases@, self.lease_head, i);
        let pj = sum_pb_consumed(self.leases@, self.lease_head, j);
        lemma_chain_at(
            self.leases@, self.lease_head, self.lease_count as int, i,
            self.pb_head_dw as int, self.pb_cap_dw as int,
            self.gpe_head as int, self.gpe_cap as int,
        );
        lemma_chain_at(
            self.leases@, self.lease_head, self.lease_count as int, j,
            self.pb_head_dw as int, self.pb_cap_dw as int,
            self.gpe_head as int, self.gpe_cap as int,
        );
        lemma_sum_nonneg(self.leases@, self.lease_head, i);
        lemma_sum_monotone(self.leases@, self.lease_head, i + 1, j);
        lemma_sum_monotone(self.leases@, self.lease_head, j + 1, self.lease_count as int);
        assert(sum_pb_consumed(self.leases@, self.lease_head, i + 1) == pi + li.pb_consumed_dw as int);
        assert(sum_pb_consumed(self.leases@, self.lease_head, j + 1) == pj + lj.pb_consumed_dw as int);
        assert(0 <= pi);
        assert(pi + li.pb_consumed_dw as int <= pj);
        assert(pj + lj.pb_consumed_dw as int <= self.pb_used_dw as int);
        assert(self.pb_used_dw as int <= cap);
    }

    /// Proof: an active unpublished `pending` reservation occupies a physical PB
    /// dword span strictly disjoint from every live lease `0 <= i < lease_count`.
    pub proof fn lemma_pending_pb_disjoint(&self, i: int)
        requires
            self.well_formed(),
            self.phase != ShadowPhase::Idle,
            0 <= i < self.lease_count as int,
        ensures
            lease_at(self.leases@, self.lease_head, i).pb_start_dw as int
                + lease_at(self.leases@, self.lease_head, i).pb_len_dw as int
                <= self.pending.pb_start_dw as int
            || self.pending.pb_start_dw as int + self.pending.pb_len_dw as int
                <= lease_at(self.leases@, self.lease_head, i).pb_start_dw as int,
    {
        let cap = self.pb_cap_dw as int;
        let li = lease_at(self.leases@, self.lease_head, i);
        let pi = sum_pb_consumed(self.leases@, self.lease_head, i);
        lemma_chain_at(
            self.leases@, self.lease_head, self.lease_count as int, i,
            self.pb_head_dw as int, self.pb_cap_dw as int,
            self.gpe_head as int, self.gpe_cap as int,
        );
        lemma_sum_nonneg(self.leases@, self.lease_head, i);
        lemma_sum_monotone(self.leases@, self.lease_head, i + 1, self.lease_count as int);
        assert(sum_pb_consumed(self.leases@, self.lease_head, i + 1) == pi + li.pb_consumed_dw as int);
        assert(0 <= pi);
        assert(pi + li.pb_consumed_dw as int <= self.pb_used_dw as int);
        assert(self.pb_used_dw as int + self.pending.pb_consumed_dw as int <= cap);
    }

    /// Construct a fresh, empty shadow ring for a protected CE channel.
    pub fn init(pb_cap_dw: u32, gpe_cap: u32, guest_gpe_cap: u32) -> (r: Option<Self>)
        ensures
            r matches Some(ring) ==> (
                ring.well_formed()
                && ring.lease_count == 0
                && ring.pb_used_dw == 0
                && ring.gpe_used == 0
                && ring.phase == ShadowPhase::Idle
                && ring.pb_cap_dw == pb_cap_dw
                && ring.gpe_cap == gpe_cap
                && ring.guest_gpe_cap == guest_gpe_cap
            ),
            (pb_cap_dw == 0 || pb_cap_dw > CE_SHADOW_MAX_PB_DW
                || gpe_cap < 2 || gpe_cap > CE_SHADOW_MAX_GPE_CAP
                || guest_gpe_cap == 0 || guest_gpe_cap > CE_SHADOW_MAX_GUEST_GPE_CAP)
                ==> r.is_none(),
    {
        if pb_cap_dw == 0
            || pb_cap_dw > CE_SHADOW_MAX_PB_DW
            || gpe_cap < 2
            || gpe_cap > CE_SHADOW_MAX_GPE_CAP
            || guest_gpe_cap == 0
            || guest_gpe_cap > CE_SHADOW_MAX_GUEST_GPE_CAP
        {
            return None;
        }
        let ring = Self {
            pb_cap_dw,
            gpe_cap,
            guest_gpe_cap,
            pb_head_dw: 0,
            pb_tail_dw: 0,
            pb_used_dw: 0,
            gpe_head: 0,
            gpe_tail: 0,
            gpe_used: 0,
            guest_gp_get: 0,
            last_published_seq: 0,
            lease_head: 0,
            lease_count: 0,
            phase: ShadowPhase::Idle,
            next_res_id: 0,
            pending: ShadowReservation::empty(),
            leases: [ShadowLease::empty(); CE_SHADOW_MAX_LEASES],
            peak_pb_used_dw: 0,
            peak_gpe_used: 0,
            total_stalls: 0,
            total_copied_bytes: 0,
        };
        Some(ring)
    }

    /// Reserve contiguous PB dwords and GPFIFO slots for one unpublished batch.
    pub fn reserve(
        &mut self,
        need_dw: u32,
        need_gpes: u32,
        guest_put_after: u32,
    ) -> (r: (ReserveStatus, ShadowReservation))
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).lease_count == old(self).lease_count,
            final(self).pb_used_dw == old(self).pb_used_dw,
            final(self).gpe_used == old(self).gpe_used,
            r.0 == ReserveStatus::Ok ==> (
                final(self).phase == ShadowPhase::Reserved
                && final(self).pending == r.1
                && r.1.pb_len_dw == need_dw
                && r.1.gpe_cnt == need_gpes
                && r.1.gpe_start == old(self).gpe_tail
                && (r.1.pb_start_dw as int + need_dw as int) <= final(self).pb_cap_dw as int
                && (final(self).pb_used_dw as int + r.1.pb_consumed_dw as int)
                    <= final(self).pb_cap_dw as int
                && (final(self).gpe_used as int + need_gpes as int) < final(self).gpe_cap as int
            ),
            r.0 != ReserveStatus::Ok ==> final(self).phase == old(self).phase,
    {
        if !matches!(self.phase, ShadowPhase::Idle) || guest_put_after >= self.guest_gpe_cap {
            return (ReserveStatus::InvalidState, ShadowReservation::empty());
        }
        // Normalize empty PB ring cursors so tail-wrap padding never stalls an empty ring.
        if self.lease_count == 0 {
            self.pb_head_dw = 0u32;
            self.pb_tail_dw = 0u32;
        }
        if need_dw == 0
            || need_dw > self.pb_cap_dw
            || need_gpes == 0
            || need_gpes >= self.gpe_cap
        {
            return (ReserveStatus::TooLarge, ShadowReservation::empty());
        }
        if (self.lease_count as usize) >= CE_SHADOW_MAX_LEASES
            || self.gpe_cap == 0
            || self.gpe_used > self.gpe_cap.saturating_sub(1).saturating_sub(need_gpes)
        {
            self.total_stalls = self.total_stalls.saturating_add(1);
            return (ReserveStatus::RetryFull, ShadowReservation::empty());
        }

        let pb_avail = self.pb_cap_dw.saturating_sub(self.pb_used_dw);
        let tail_rem = self.pb_cap_dw.saturating_sub(self.pb_tail_dw);
        let (pb_start_dw, pb_consumed_dw) = if need_dw <= tail_rem {
            if need_dw > pb_avail {
                self.total_stalls = self.total_stalls.saturating_add(1);
                return (ReserveStatus::RetryFull, ShadowReservation::empty());
            }
            (self.pb_tail_dw, need_dw)
        } else {
            if tail_rem > pb_avail || need_dw > pb_avail.saturating_sub(tail_rem) {
                self.total_stalls = self.total_stalls.saturating_add(1);
                return (ReserveStatus::RetryFull, ShadowReservation::empty());
            }
            let Some(consumed) = tail_rem.checked_add(need_dw) else {
                return (ReserveStatus::TooLarge, ShadowReservation::empty());
            };
            (0u32, consumed)
        };

        let Some(res_id) = self.next_res_id.checked_add(1u64) else {
            return (ReserveStatus::InvalidState, ShadowReservation::empty());
        };
        self.next_res_id = res_id;
        let res = ShadowReservation {
            res_id,
            pb_start_dw,
            pb_len_dw: need_dw,
            pb_consumed_dw,
            gpe_start: self.gpe_tail,
            gpe_cnt: need_gpes,
            guest_put_after,
        };
        self.pending = res;
        self.phase = ShadowPhase::Reserved;
        proof {
            assert(self.leases@ == old(self).leases@);
        }
        (ReserveStatus::Ok, res)
    }

    /// Resolve a relative dword subspan `(rel_off_dw, len_dw)` against the
    /// active unpublished `Reserved` transaction identified by `res_id`.
    ///
    /// Guarantees on `Some(abs_off_dw)`:
    /// - `self.phase == ShadowPhase::Reserved` and `self.pending.res_id == res_id`
    /// - `[abs_off_dw, abs_off_dw + len_dw)` lies strictly within the active
    ///   reservation `[pending.pb_start_dw, pending.pb_start_dw + pending.pb_len_dw)`
    ///   (and therefore strictly disjoint from every live in-flight lease).
    /// - Rejects stale/mismatched `res_id`, non-`Reserved` phases, zero lengths,
    ///   and any subspan escaping the calling reservation even if inside the pool.
    pub fn resolve_reserved_subspan(
        &self,
        res_id: u64,
        rel_off_dw: u32,
        len_dw: u32,
    ) -> (r: Option<u32>)
        requires
            self.well_formed(),
        ensures
            (!matches!(self.phase, ShadowPhase::Reserved)
                || res_id == 0u64
                || self.pending.res_id != res_id
                || len_dw == 0u32
                || (rel_off_dw as int + len_dw as int) > self.pending.pb_len_dw as int)
                ==> r.is_none(),
            r matches Some(abs_off_dw) ==> (
                matches!(self.phase, ShadowPhase::Reserved)
                && self.pending.res_id == res_id
                && abs_off_dw as int == self.pending.pb_start_dw as int + rel_off_dw as int
                && (abs_off_dw as int + len_dw as int)
                    <= (self.pending.pb_start_dw as int + self.pending.pb_len_dw as int)
                && (abs_off_dw as int + len_dw as int) <= self.pb_cap_dw as int
            ),
    {
        if !matches!(self.phase, ShadowPhase::Reserved)
            || res_id == 0u64
            || self.pending.res_id != res_id
            || len_dw == 0u32
        {
            return None;
        }
        let rel_end = match rel_off_dw.checked_add(len_dw) {
            Some(v) => v,
            None => return None,
        };
        if rel_end > self.pending.pb_len_dw {
            return None;
        }
        let abs_off_dw = match self.pending.pb_start_dw.checked_add(rel_off_dw) {
            Some(v) => v,
            None => return None,
        };
        Some(abs_off_dw)
    }

    /// Mark the active `Reserved` span as sealed after copying/validating/relocating.
    pub fn seal(&mut self) -> (ok: bool)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            ok == (old(self).phase == ShadowPhase::Reserved),
            ok ==> final(self).phase == ShadowPhase::Sealed,
            !ok ==> final(self).phase == old(self).phase,
    {
        if !matches!(self.phase, ShadowPhase::Reserved) {
            return false;
        }
        self.phase = ShadowPhase::Sealed;
        true
    }

    /// Abort an unpublished (`Reserved` or `Sealed`) transaction without touching
    /// any live lease or advancing any producer pointer.
    pub fn abort_unpublished(&mut self) -> (ok: bool)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            ok == (old(self).phase != ShadowPhase::Idle),
            final(self).phase == ShadowPhase::Idle,
            final(self).lease_count == old(self).lease_count,
            final(self).pb_used_dw == old(self).pb_used_dw,
            final(self).gpe_used == old(self).gpe_used,
            final(self).pb_tail_dw == old(self).pb_tail_dw,
            final(self).gpe_tail == old(self).gpe_tail,
    {
        if matches!(self.phase, ShadowPhase::Idle) {
            return false;
        }
        self.phase = ShadowPhase::Idle;
        self.pending = ShadowReservation::empty();
        proof {
            assert(self.leases@ == old(self).leases@);
        }
        true
    }

    /// Atomically publish the active `Sealed` reservation as an irrevocable
    /// in-flight lease keyed by `(vm_gen, chan_inc, submit_seq)`.
    pub fn publish(
        &mut self,
        vm_gen: u64,
        chan_inc: u64,
        submit_seq: u64,
    ) -> (r: Option<u32>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            r.is_some() == (
                old(self).phase == ShadowPhase::Sealed
                && vm_gen != 0
                && chan_inc != 0
                && submit_seq > old(self).last_published_seq
                && submit_seq < u64::MAX
            ),
            r matches Some(hw_put) ==> (
                final(self).phase == ShadowPhase::Idle
                && final(self).lease_count == old(self).lease_count + 1
                && final(self).last_published_seq == submit_seq
                && final(self).pb_used_dw == old(self).pb_used_dw + old(self).pending.pb_consumed_dw
                && final(self).gpe_used == old(self).gpe_used + old(self).pending.gpe_cnt
                && hw_put == final(self).gpe_tail
                && hw_put < final(self).gpe_cap
            ),
            r.is_none() ==> (
                final(self).phase == old(self).phase
                && final(self).lease_count == old(self).lease_count
                && final(self).pb_used_dw == old(self).pb_used_dw
                && final(self).gpe_used == old(self).gpe_used
            ),
    {
        if !matches!(self.phase, ShadowPhase::Sealed)
            || vm_gen == 0
            || chan_inc == 0
            || submit_seq <= self.last_published_seq
            || submit_seq == u64::MAX
        {
            return None;
        }

        let pend = self.pending;
        let ghost old_leases = self.leases@;
        let ghost old_head = self.lease_head;
        let ghost old_cnt = self.lease_count;

        let new_pb_tail = if pend.pb_start_dw == self.pb_tail_dw {
            let sum = self.pb_tail_dw.saturating_add(pend.pb_len_dw);
            if sum == self.pb_cap_dw { 0u32 } else { sum }
        } else if pend.pb_len_dw == self.pb_cap_dw {
            0u32
        } else {
            pend.pb_len_dw
        };
        let new_pb_used = self.pb_used_dw.saturating_add(pend.pb_consumed_dw);

        let gpe_sum = self.gpe_tail.saturating_add(pend.gpe_cnt);
        let new_gpe_tail = if gpe_sum >= self.gpe_cap {
            gpe_sum.saturating_sub(self.gpe_cap)
        } else {
            gpe_sum
        };
        let new_gpe_used = self.gpe_used.saturating_add(pend.gpe_cnt);

        let slot_sum = self.lease_head.saturating_add(self.lease_count);
        let slot = if slot_sum >= CE_SHADOW_MAX_LEASES as u32 {
            slot_sum.saturating_sub(CE_SHADOW_MAX_LEASES as u32) as usize
        } else {
            slot_sum as usize
        };
        if slot >= CE_SHADOW_MAX_LEASES {
            return None;
        }

        let lease = ShadowLease {
            active: true,
            vm_gen,
            chan_inc,
            submit_seq,
            pb_start_dw: pend.pb_start_dw,
            pb_len_dw: pend.pb_len_dw,
            pb_consumed_dw: pend.pb_consumed_dw,
            gpe_start: pend.gpe_start,
            gpe_cnt: pend.gpe_cnt,
            guest_put_after: pend.guest_put_after,
            hw_put_after: new_gpe_tail,
        };
        self.leases[slot] = lease;
        self.pb_tail_dw = new_pb_tail;
        self.pb_used_dw = new_pb_used;
        self.gpe_tail = new_gpe_tail;
        self.gpe_used = new_gpe_used;
        self.lease_count = self.lease_count.saturating_add(1);
        self.last_published_seq = submit_seq;
        self.phase = ShadowPhase::Idle;
        self.pending = ShadowReservation::empty();

        if new_pb_used > self.peak_pb_used_dw {
            self.peak_pb_used_dw = new_pb_used;
        }
        if new_gpe_used > self.peak_gpe_used {
            self.peak_gpe_used = new_gpe_used;
        }
        let copied_bytes = (pend.pb_len_dw as u64).saturating_mul(4u64);
        self.total_copied_bytes = self.total_copied_bytes.saturating_add(copied_bytes);

        proof {
            assert(slot as int == fifo_slot(old_head, old_cnt as int));
            assert forall|k: int| 0 <= k < old_cnt as int implies
                #[trigger] lease_at(self.leases@, old_head, k) == lease_at(old_leases, old_head, k) by {
                assert(fifo_slot(old_head, k) != slot as int);
            };
            assert forall|k: int| (old_cnt as int + 1) <= k < CE_SHADOW_MAX_LEASES implies
                !#[trigger] lease_at(self.leases@, old_head, k).active by {
                assert(fifo_slot(old_head, k) != slot as int);
                assert(!lease_at(old_leases, old_head, k).active);
            };
            assert(lease_at(self.leases@, old_head, old_cnt as int) == lease);
            assert forall|i: int, j: int| 0 <= i < j < (self.lease_count as int) implies
                #[trigger] lease_at(self.leases@, self.lease_head, i).submit_seq
                    < #[trigger] lease_at(self.leases@, self.lease_head, j).submit_seq by {
                if j < old_cnt as int {
                    assert(lease_at(self.leases@, old_head, i) == lease_at(old_leases, old_head, i));
                    assert(lease_at(self.leases@, old_head, j) == lease_at(old_leases, old_head, j));
                } else {
                    assert(j == old_cnt as int);
                    assert(lease_at(self.leases@, old_head, i) == lease_at(old_leases, old_head, i));
                    assert(lease_at(old_leases, old_head, i).submit_seq <= old(self).last_published_seq);
                    assert(old(self).last_published_seq < submit_seq);
                }
            };
            lemma_sum_unchanged_outside(old_leases, self.leases@, old_head, old_cnt as int);
            lemma_chain_unchanged_outside(
                old_leases,
                self.leases@,
                old_head,
                old_cnt as int,
                self.pb_head_dw as int,
                self.pb_cap_dw as int,
                self.gpe_head as int,
                self.gpe_cap as int,
            );
            lemma_chain_append(
                self.leases@,
                old_head,
                old_cnt as int,
                self.pb_head_dw as int,
                self.pb_cap_dw as int,
                self.gpe_head as int,
                self.gpe_cap as int,
                old(self).pb_used_dw as int,
                old(self).gpe_used as int,
            );
            assert(sum_pb_consumed(self.leases@, old_head, self.lease_count as int)
                == self.pb_used_dw as int);
            assert(sum_gpe_cnt(self.leases@, old_head, self.lease_count as int)
                == self.gpe_used as int);
            assert(ring_add(self.pb_head_dw as int, self.pb_used_dw as int, self.pb_cap_dw as int)
                == self.pb_tail_dw as int);
            assert(ring_add(self.gpe_head as int, self.gpe_used as int, self.gpe_cap as int)
                == self.gpe_tail as int);
            assert(self.well_formed());
        }
        Some(new_gpe_tail)
    }

    /// Retire at most one oldest lease if it matches `(vm_gen, chan_inc)` and
    /// `submit_seq <= completed_seq`.
    fn retire_one(
        &mut self,
        vm_gen: u64,
        chan_inc: u64,
        completed_seq: u64,
    ) -> (retired: bool)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            retired ==> (
                old(self).lease_count > 0
                && final(self).lease_count == old(self).lease_count - 1
                && final(self).pb_used_dw <= old(self).pb_used_dw
                && final(self).gpe_used <= old(self).gpe_used
                && final(self).phase == old(self).phase
            ),
            !retired ==> (
                final(self).lease_count == old(self).lease_count
                && final(self).lease_head == old(self).lease_head
                && final(self).leases@ == old(self).leases@
                && final(self).pb_used_dw == old(self).pb_used_dw
                && final(self).gpe_used == old(self).gpe_used
                && final(self).guest_gp_get == old(self).guest_gp_get
                && final(self).phase == old(self).phase
            ),
            (old(self).lease_count > 0 && (
                old(self).leases@[old(self).lease_head as int].vm_gen != vm_gen
                || old(self).leases@[old(self).lease_head as int].chan_inc != chan_inc
                || old(self).leases@[old(self).lease_head as int].submit_seq > completed_seq
            )) ==> !retired,
    {
        if self.lease_count == 0 {
            return false;
        }
        let h_idx = self.lease_head as usize;
        if h_idx >= CE_SHADOW_MAX_LEASES {
            return false;
        }
        let cur = self.leases[h_idx];
        if !cur.active
            || cur.vm_gen != vm_gen
            || cur.chan_inc != chan_inc
            || cur.submit_seq > completed_seq
        {
            return false;
        }

        let ghost prev_leases = self.leases@;
        let ghost prev_head = self.lease_head;
        let ghost prev_cnt = self.lease_count;

        let next_head = self.lease_head.saturating_add(1);
        let new_head: u32 = if next_head == CE_SHADOW_MAX_LEASES as u32 {
            0u32
        } else {
            next_head
        };
        self.leases[h_idx] = ShadowLease::empty();
        proof {
            assert forall|k: int| 0 <= k < prev_cnt as int - 1 implies
                #[trigger] lease_at(self.leases@, new_head, k) == lease_at(prev_leases, prev_head, k + 1) by {
                assert(fifo_slot(new_head, k) == fifo_slot(prev_head, k + 1));
                assert(fifo_slot(new_head, k) != prev_head as int);
            };
            assert forall|k: int| (prev_cnt as int - 1) <= k < CE_SHADOW_MAX_LEASES implies
                !#[trigger] lease_at(self.leases@, new_head, k).active by {
                if k == CE_SHADOW_MAX_LEASES as int - 1 {
                    assert(fifo_slot(new_head, k) == prev_head as int);
                } else {
                    assert(fifo_slot(new_head, k) == fifo_slot(prev_head, k + 1));
                    assert(fifo_slot(new_head, k) != prev_head as int);
                    assert(!lease_at(prev_leases, prev_head, k + 1).active);
                }
            };
            lemma_sum_pop_head(prev_leases, self.leases@, prev_head, new_head, prev_cnt as int);
            lemma_sum_nonneg(self.leases@, new_head, prev_cnt as int - 1);
            assert(lease_at(prev_leases, prev_head, 0) == cur);
        }

        let new_pb_used = self.pb_used_dw.saturating_sub(cur.pb_consumed_dw);
        let pb_rem = self.pb_cap_dw.saturating_sub(self.pb_head_dw);
        let new_pb_head: u32 = if cur.pb_consumed_dw >= pb_rem {
            cur.pb_consumed_dw.saturating_sub(pb_rem)
        } else {
            self.pb_head_dw.saturating_add(cur.pb_consumed_dw)
        };

        let new_gpe_used = self.gpe_used.saturating_sub(cur.gpe_cnt);
        let gpe_rem = self.gpe_cap.saturating_sub(self.gpe_head);
        let new_gpe_head: u32 = if cur.gpe_cnt >= gpe_rem {
            cur.gpe_cnt.saturating_sub(gpe_rem)
        } else {
            self.gpe_head.saturating_add(cur.gpe_cnt)
        };

        self.lease_head = new_head;
        self.lease_count = self.lease_count.saturating_sub(1);
        self.pb_head_dw = new_pb_head;
        self.pb_used_dw = new_pb_used;
        self.gpe_head = new_gpe_head;
        self.gpe_used = new_gpe_used;
        self.guest_gp_get = cur.guest_put_after;
        if self.lease_count == 0 && matches!(self.phase, ShadowPhase::Idle) {
            self.pb_head_dw = 0u32;
            self.pb_tail_dw = 0u32;
        }

        proof {
            assert(ring_add(self.pb_head_dw as int, self.pb_used_dw as int, self.pb_cap_dw as int)
                == self.pb_tail_dw as int);
            assert(ring_add(self.gpe_head as int, self.gpe_used as int, self.gpe_cap as int)
                == self.gpe_tail as int);
            if self.lease_count > 0 {
                assert(self.pb_head_dw == new_pb_head);
                lemma_chain_unchanged_outside(
                    prev_leases,
                    self.leases@,
                    new_head,
                    self.lease_count as int,
                    self.pb_head_dw as int,
                    self.pb_cap_dw as int,
                    self.gpe_head as int,
                    self.gpe_cap as int,
                );
                assert forall|k: int| 0 <= k < self.lease_count as int implies (
                    #[trigger] lease_at(self.leases@, self.lease_head, k).active
                    && lease_at(self.leases@, self.lease_head, k).pb_len_dw > 0
                    && lease_at(self.leases@, self.lease_head, k).pb_consumed_dw
                        >= lease_at(self.leases@, self.lease_head, k).pb_len_dw
                    && (lease_at(self.leases@, self.lease_head, k).pb_start_dw as int
                        + lease_at(self.leases@, self.lease_head, k).pb_len_dw as int)
                        <= self.pb_cap_dw as int
                    && lease_at(self.leases@, self.lease_head, k).gpe_cnt > 0
                    && lease_at(self.leases@, self.lease_head, k).guest_put_after < self.guest_gpe_cap
                    && lease_at(self.leases@, self.lease_head, k).hw_put_after < self.gpe_cap
                    && lease_at(self.leases@, self.lease_head, k).submit_seq <= self.last_published_seq
                    && lease_at(self.leases@, self.lease_head, k).vm_gen != 0
                    && lease_at(self.leases@, self.lease_head, k).chan_inc != 0
                ) by {
                    assert(0 <= k + 1 && k + 1 < old(self).lease_count as int);
                    assert(lease_at(self.leases@, self.lease_head, k)
                        == lease_at(old(self).leases@, old(self).lease_head, k + 1));
                };
            }
            assert forall|i: int, j: int| 0 <= i < j < (self.lease_count as int) implies
                #[trigger] lease_at(self.leases@, self.lease_head, i).submit_seq
                    < #[trigger] lease_at(self.leases@, self.lease_head, j).submit_seq by {
                assert(lease_at(self.leases@, self.lease_head, i)
                    == lease_at(old(self).leases@, old(self).lease_head, i + 1));
                assert(lease_at(self.leases@, self.lease_head, j)
                    == lease_at(old(self).leases@, old(self).lease_head, j + 1));
                assert(lease_at(old(self).leases@, old(self).lease_head, i + 1).submit_seq
                    < lease_at(old(self).leases@, old(self).lease_head, j + 1).submit_seq);
            };
            assert(self.well_formed());
        }
        true
    }

    /// Retire all in-flight leases from `lease_head` forward whose identity matches
    /// `(vm_gen, chan_inc)` and whose `submit_seq <= completed_seq`.
    pub fn retire_up_to(
        &mut self,
        vm_gen: u64,
        chan_inc: u64,
        completed_seq: u64,
    ) -> (r: RetireSummary)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            r.retired_count <= old(self).lease_count,
            final(self).lease_count == old(self).lease_count - r.retired_count,
            r.remaining_leases == final(self).lease_count,
            r.new_guest_gp_get == final(self).guest_gp_get,
            final(self).pb_used_dw <= old(self).pb_used_dw,
            final(self).gpe_used <= old(self).gpe_used,
            final(self).phase == old(self).phase,
            (old(self).lease_count > 0 && (
                old(self).leases@[old(self).lease_head as int].vm_gen != vm_gen
                || old(self).leases@[old(self).lease_head as int].chan_inc != chan_inc
                || old(self).leases@[old(self).lease_head as int].submit_seq > completed_seq
            )) ==> (
                r.retired_count == 0
                && final(self).pb_used_dw == old(self).pb_used_dw
                && final(self).gpe_used == old(self).gpe_used
            ),
    {
        let head_idx = self.lease_head as usize;
        if self.lease_count == 0 || head_idx >= CE_SHADOW_MAX_LEASES {
            return RetireSummary {
                retired_count: 0,
                new_guest_gp_get: self.guest_gp_get,
                remaining_leases: self.lease_count,
            };
        }
        let head_cur = self.leases[head_idx];
        if !head_cur.active
            || head_cur.vm_gen != vm_gen
            || head_cur.chan_inc != chan_inc
            || head_cur.submit_seq > completed_seq
        {
            return RetireSummary {
                retired_count: 0,
                new_guest_gp_get: self.guest_gp_get,
                remaining_leases: self.lease_count,
            };
        }
        let mut retired: u32 = 0;
        while self.lease_count > 0 && (retired as usize) < CE_SHADOW_MAX_LEASES
            invariant
                self.well_formed(),
                retired <= old(self).lease_count,
                self.lease_count == old(self).lease_count - retired,
                self.pb_used_dw <= old(self).pb_used_dw,
                self.gpe_used <= old(self).gpe_used,
                self.phase == old(self).phase,
            decreases self.lease_count,
        {
            let did = self.retire_one(vm_gen, chan_inc, completed_seq);
            if !did {
                break;
            }
            retired = retired.saturating_add(1);
        }
        RetireSummary {
            retired_count: retired,
            new_guest_gp_get: self.guest_gp_get,
            remaining_leases: self.lease_count,
        }
    }

    /// Reclaim all in-flight leases ONLY after confirmed hardware isolation
    /// (channel unbound/freed + MMU flushed, or confirmed PF emergency stop).
    /// Fails closed (returns `false` and retains all leases) when `hw_isolated == false`.
    pub fn reset_after_confirmed_isolation(&mut self, hw_isolated: bool) -> (ok: bool)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            ok == hw_isolated,
            ok ==> (
                final(self).lease_count == 0
                && final(self).pb_used_dw == 0
                && final(self).gpe_used == 0
                && final(self).phase == ShadowPhase::Idle
            ),
            !ok ==> (
                final(self).lease_count == old(self).lease_count
                && final(self).pb_used_dw == old(self).pb_used_dw
                && final(self).gpe_used == old(self).gpe_used
                && final(self).phase == old(self).phase
            ),
    {
        if !hw_isolated {
            return false;
        }
        self.leases = [ShadowLease::empty(); CE_SHADOW_MAX_LEASES];
        self.pb_head_dw = 0;
        self.pb_tail_dw = 0;
        self.pb_used_dw = 0;
        self.gpe_head = 0;
        self.gpe_tail = 0;
        self.gpe_used = 0;
        self.guest_gp_get = 0;
        self.lease_head = 0;
        self.lease_count = 0;
        self.phase = ShadowPhase::Idle;
        self.pending = ShadowReservation::empty();
        proof {
            assert forall|k: int| 0 <= k < CE_SHADOW_MAX_LEASES implies
                !#[trigger] lease_at(self.leases@, 0, k).active by {
                assert(fifo_slot(0, k) == k);
            };
        }
        true
    }

    /// Return the number of currently published in-flight batches.
    pub fn in_flight_count(&self) -> (c: u32)
        requires
            self.well_formed(),
        ensures
            c == self.lease_count,
    {
        self.lease_count
    }

    /// Return the oldest unretired sequence number, if any lease is live.
    pub fn oldest_pending_seq(&self) -> (s: Option<u64>)
        requires
            self.well_formed(),
        ensures
            s.is_some() == (self.lease_count > 0),
    {
        if self.lease_count == 0 {
            None
        } else {
            Some(self.leases[self.lease_head as usize].submit_seq)
        }
    }
}

/// Proof theorem: no pending reservation can ever overlap the live PB ring window
/// or GPE ring window when `ring.well_formed() && ring.phase != ShadowPhase::Idle`.
pub proof fn theorem_pending_disjoint_from_live(ring: CeShadowRing)
    requires
        ring.well_formed(),
        ring.phase != ShadowPhase::Idle,
    ensures
        (ring.pb_used_dw as int + ring.pending.pb_consumed_dw as int) <= ring.pb_cap_dw as int,
        (ring.gpe_used as int + ring.pending.gpe_cnt as int) < ring.gpe_cap as int,
        (ring.pending.pb_start_dw as int + ring.pending.pb_len_dw as int) <= ring.pb_cap_dw as int,
{
}

} // verus!
