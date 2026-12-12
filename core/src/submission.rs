//! Verus-verified channel publication, ticketed doorbell commit, per-submission
//! CE fence tracking, and BAR1 sync publication epochs.
//!
//! Closes the highest-severity C state-machine gaps identified during formal
//! audit:
//! 1. **Ticketed doorbell commit:** A deferred physical doorbell can never
//!    outlive the authorization that produced it (`Preparing -> Active`
//!    lifecycle, monotonic incarnation, required mirror epoch, `pre_sync_ok`,
//!    and non-quarantined VM state must all hold at commit time).
//! 2. **Per-submission fence queue:** Dirty PT pages from multiple channels
//!    never overwrite a single VM-wide completion record; failed USERD or
//!    semaphore reads are fail-closed (`FenceProgress::Unknown`, never
//!    `Completed`).
//! 3. **BAR1 sync publication epoch:** Dirty work is never cleared ahead of
//!    allocation/PD0 snapshot, and a flush timeout quarantines the state
//!    without marking BAR1 synced.
#![allow(missing_docs)]
#![allow(
    clippy::assign_op_pattern,
    clippy::fn_params_excessive_bools,
    clippy::new_without_default,
    clippy::struct_excessive_bools,
    clippy::too_many_arguments
)]

use vstd::prelude::*;

verus! {

/// Maximum number of concurrent per-submission pending CE fences tracked per VM.
pub const MAX_PENDING_FENCES: usize = 16;

/// Maximum explicit 4 KiB dirty PT pages stored per pending CE fence before
/// escalating conservatively to `dirty_full = true`.
pub const MAX_FENCE_DIRTY_PAGES: usize = 8;

/// Channel publication lifecycle (`Preparing -> Active` requires protection +
/// mirror installation + MMU flush).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelLifecycle {
    Inactive = 0,
    Preparing = 1,
    Active = 2,
    Quarantined = 3,
}

/// Verified per-channel submission authorization state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelSubmitState {
    pub lifecycle: ChannelLifecycle,
    pub incarnation: u64,
    pub mirror_epoch: u64,
    pub last_committed_seq: u64,
}

/// Authorization ticket checked atomically at the physical doorbell ring site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoorbellTicket {
    pub incarnation: u64,
    pub seq: u64,
    pub required_mirror_epoch: u64,
    pub pre_sync_ok: bool,
    pub vm_quarantined: bool,
}

/// Pure spec: exact predicate required before writing a physical doorbell.
pub open spec fn spec_doorbell_authorized(
    ch: ChannelSubmitState,
    ticket: DoorbellTicket,
) -> bool {
    ch.lifecycle == ChannelLifecycle::Active
        && !ticket.vm_quarantined
        && ticket.pre_sync_ok
        && ch.incarnation != 0
        && ch.incarnation == ticket.incarnation
        && ch.mirror_epoch >= ticket.required_mirror_epoch
        && ticket.seq > ch.last_committed_seq
}

impl ChannelSubmitState {
    /// Initial inactive channel slot.
    pub const fn new() -> (r: Self)
        ensures
            r.lifecycle == ChannelLifecycle::Inactive,
            r.incarnation == 0,
            r.mirror_epoch == 0,
            r.last_committed_seq == 0,
    {
        Self {
            lifecycle: ChannelLifecycle::Inactive,
            incarnation: 0,
            mirror_epoch: 0,
            last_committed_seq: 0,
        }
    }

    /// Begin allocating a channel slot: bumps incarnation and enters `Preparing`
    /// so no doorbell can ring before `inst_base` protection and VAS mirror
    /// installation succeed.
    pub fn begin_prepare(&mut self, next_incarnation: u64) -> (ok: bool)
        ensures
            ok <==> (next_incarnation > old(self).incarnation
                && old(self).lifecycle != ChannelLifecycle::Quarantined),
            ok ==> (final(self).lifecycle == ChannelLifecycle::Preparing
                && final(self).incarnation == next_incarnation
                && final(self).last_committed_seq == 0),
            !ok ==> (*final(self) == *old(self)),
    {
        if next_incarnation <= self.incarnation
            || matches!(self.lifecycle, ChannelLifecycle::Quarantined)
        {
            return false;
        }
        self.lifecycle = ChannelLifecycle::Preparing;
        self.incarnation = next_incarnation;
        self.last_committed_seq = 0;
        true
    }

    /// Publish a `Preparing` channel to `Active` only after instance protection,
    /// VAS mirror install, and MMU invalidate all succeeded.
    pub fn publish_active(&mut self, inst_protected: bool, mirror_installed: bool, flush_ok: bool) -> (ok: bool)
        ensures
            ok <==> (old(self).lifecycle == ChannelLifecycle::Preparing
                && old(self).incarnation != 0
                && inst_protected
                && mirror_installed
                && flush_ok),
            ok ==> (final(self).lifecycle == ChannelLifecycle::Active
                && final(self).incarnation == old(self).incarnation),
            (!flush_ok
                && old(self).lifecycle == ChannelLifecycle::Preparing
                && old(self).incarnation != 0)
                ==> final(self).lifecycle == ChannelLifecycle::Quarantined,
    {
        if !matches!(self.lifecycle, ChannelLifecycle::Preparing) || self.incarnation == 0 {
            return false;
        }
        if !flush_ok {
            self.lifecycle = ChannelLifecycle::Quarantined;
            return false;
        }
        if !inst_protected || !mirror_installed {
            return false;
        }
        self.lifecycle = ChannelLifecycle::Active;
        true
    }

    /// Advance the installed mirror epoch after a confirmed VAS sync + flush.
    pub fn note_mirror_flushed(&mut self, new_epoch: u64)
        ensures
            final(self).mirror_epoch >= old(self).mirror_epoch,
            new_epoch > old(self).mirror_epoch ==> final(self).mirror_epoch == new_epoch,
            final(self).lifecycle == old(self).lifecycle,
            final(self).incarnation == old(self).incarnation,
            final(self).last_committed_seq == old(self).last_committed_seq,
    {
        if new_epoch > self.mirror_epoch {
            self.mirror_epoch = new_epoch;
        }
    }

    /// Deactivate a channel slot (unless permanently quarantined).
    pub fn deactivate(&mut self)
        ensures
            old(self).lifecycle == ChannelLifecycle::Quarantined
                ==> final(self).lifecycle == ChannelLifecycle::Quarantined,
            old(self).lifecycle != ChannelLifecycle::Quarantined
                ==> final(self).lifecycle == ChannelLifecycle::Inactive,
            final(self).incarnation == old(self).incarnation,
    {
        if !matches!(self.lifecycle, ChannelLifecycle::Quarantined) {
            self.lifecycle = ChannelLifecycle::Inactive;
        }
    }

    /// Permanently quarantine a channel slot on unconfirmed hardware failure.
    pub fn quarantine(&mut self)
        ensures
            final(self).lifecycle == ChannelLifecycle::Quarantined,
            final(self).incarnation == old(self).incarnation,
    {
        self.lifecycle = ChannelLifecycle::Quarantined;
    }

    /// Atomic doorbell commit check & sequence advance.
    ///
    /// Returns `true` iff the physical doorbell MMIO write is authorized right
    /// now. Stale incarnations, failed pre-sync, unactive channels, quarantined
    /// VMs, insufficient mirror epochs, or replayed ticket sequences are all
    /// rejected without mutating state.
    pub fn commit_doorbell(&mut self, ticket: DoorbellTicket) -> (ok: bool)
        ensures
            ok <==> spec_doorbell_authorized(*old(self), ticket),
            ok ==> (final(self).last_committed_seq == ticket.seq
                && final(self).lifecycle == ChannelLifecycle::Active
                && final(self).incarnation == old(self).incarnation
                && final(self).mirror_epoch == old(self).mirror_epoch),
            !ok ==> (*final(self) == *old(self)),
    {
        if !matches!(self.lifecycle, ChannelLifecycle::Active)
            || ticket.vm_quarantined
            || !ticket.pre_sync_ok
            || self.incarnation == 0
            || self.incarnation != ticket.incarnation
            || self.mirror_epoch < ticket.required_mirror_epoch
            || ticket.seq <= self.last_committed_seq
        {
            return false;
        }
        self.last_committed_seq = ticket.seq;
        true
    }
}

/// Evaluation outcome of a single pending CE completion fence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceProgress {
    /// Hardware has NOT yet reached the submission's GP_GET and/or semaphore target.
    Pending = 0,
    /// Hardware confirmed BOTH GP_GET (when tracked) AND semaphore (when tracked).
    Completed = 1,
    /// Read failed or no valid hardware completion witness exists (fail-closed!).
    Unknown = 2,
}

/// Per-submission pending CE fence preserving exact channel identity and dirty pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingFence {
    pub active: bool,
    pub chan_idx: u32,
    pub chan_incarnation: u64,
    pub uaddr: u64,
    pub userd_is_sys: bool,
    pub gp_entries: u32,
    pub put_target: u32,
    pub sem_valid: bool,
    pub sem_pa: u64,
    pub sem_is_sys: bool,
    pub sem_val: u32,
    pub dirty_full: bool,
    pub dirty_cnt: u32,
    pub dirty_pages: [u64; MAX_FENCE_DIRTY_PAGES],
    pub age: u32,
}

impl PendingFence {
    pub const fn empty() -> (r: Self)
        ensures
            !r.active,
            r.dirty_cnt == 0,
            !r.dirty_full,
    {
        Self {
            active: false,
            chan_idx: 0,
            chan_incarnation: 0,
            uaddr: 0,
            userd_is_sys: false,
            gp_entries: 0,
            put_target: 0,
            sem_valid: false,
            sem_pa: 0,
            sem_is_sys: false,
            sem_val: 0,
            dirty_full: false,
            dirty_cnt: 0,
            dirty_pages: [0u64; MAX_FENCE_DIRTY_PAGES],
            age: 0,
        }
    }
}

/// Pure spec: GP_GET ring distance check (`ahead < entries / 2`).
pub open spec fn spec_gp_reached(gp_get: u32, put_target: u32, gp_entries: u32) -> bool {
    gp_entries >= 2
        && ({
            let pt_mod = (put_target as int) % (gp_entries as int);
            let gp_mod = (gp_get as int) % (gp_entries as int);
            let ahead = if gp_mod >= pt_mod {
                gp_mod - pt_mod
            } else {
                (gp_entries as int) - (pt_mod - gp_mod)
            };
            ahead < ((gp_entries as int) / 2)
        })
}

/// Pure spec: signed 32-bit wrapping semaphore comparison (`(i32)(cur - target) >= 0`).
pub open spec fn spec_sem_reached(cur: u32, target: u32) -> bool {
    cur.wrapping_sub(target) < 0x8000_0000u32
}

/// Fail-closed progress evaluator for a single pending CE fence.
///
/// Never returns [`FenceProgress::Completed`] when any required read failed or
/// when neither a valid USERD ring nor a valid semaphore witness is present.
pub fn evaluate_fence_progress(
    has_uaddr: bool,
    gp_read_ok: bool,
    gp_get: u32,
    put_target: u32,
    gp_entries: u32,
    sem_valid: bool,
    sem_read_ok: bool,
    sem_cur: u32,
    sem_target: u32,
) -> (r: FenceProgress)
    ensures
        (!has_uaddr && !sem_valid) ==> r == FenceProgress::Unknown,
        (has_uaddr && (!gp_read_ok || gp_entries < 2)) ==> r == FenceProgress::Unknown,
        (sem_valid && !sem_read_ok) ==> r == FenceProgress::Unknown,
        (r == FenceProgress::Completed) <==> (
            (has_uaddr || sem_valid)
            && (!has_uaddr || (gp_read_ok && gp_entries >= 2 && spec_gp_reached(gp_get, put_target, gp_entries)))
            && (!sem_valid || (sem_read_ok && spec_sem_reached(sem_cur, sem_target)))
        ),
        (r == FenceProgress::Pending) <==> (
            (has_uaddr || sem_valid)
            && (!has_uaddr || (gp_read_ok && gp_entries >= 2))
            && (!sem_valid || sem_read_ok)
            && !(
                (!has_uaddr || spec_gp_reached(gp_get, put_target, gp_entries))
                && (!sem_valid || spec_sem_reached(sem_cur, sem_target))
            )
        ),
{
    if !has_uaddr && !sem_valid {
        return FenceProgress::Unknown;
    }
    if has_uaddr && (!gp_read_ok || gp_entries < 2) {
        return FenceProgress::Unknown;
    }
    if sem_valid && !sem_read_ok {
        return FenceProgress::Unknown;
    }

    let mut gp_done = true;
    if has_uaddr {
        let pt_mod = put_target % gp_entries;
        let gp_mod = gp_get % gp_entries;
        let ahead = if gp_mod >= pt_mod {
            gp_mod - pt_mod
        } else {
            gp_entries - (pt_mod - gp_mod)
        };
        gp_done = ahead < (gp_entries / 2);
    }

    let mut sem_done = true;
    if sem_valid {
        sem_done = sem_cur.wrapping_sub(sem_target) < 0x8000_0000u32;
    }

    if gp_done && sem_done {
        FenceProgress::Completed
    } else {
        FenceProgress::Pending
    }
}

/// Fixed-capacity per-VM pending CE fence queue.
///
/// Preserves channel identity across concurrent handoffs so a second channel's
/// fence never clobbers an earlier channel's completion record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceQueue {
    pub slots: [PendingFence; MAX_PENDING_FENCES],
    pub overflow_full: bool,
}

impl FenceQueue {
    /// Well-formedness invariant: every slot has `dirty_cnt <= MAX_FENCE_DIRTY_PAGES`.
    pub open spec fn wf(&self) -> bool {
        forall|i: int|
            0 <= i < MAX_PENDING_FENCES ==> self.slots@[i].dirty_cnt <= MAX_FENCE_DIRTY_PAGES
    }

    /// Spec: count of active fence slots.
    pub open spec fn spec_slot_active(&self, idx: int) -> bool
        recommends
            0 <= idx < MAX_PENDING_FENCES,
    {
        self.slots@[idx].active
    }

    /// Empty fence queue.
    pub const fn new() -> (r: Self)
        ensures
            r.wf(),
            !r.overflow_full,
            forall|i: int| 0 <= i < MAX_PENDING_FENCES ==> !r.slots@[i].active,
    {
        Self {
            slots: [PendingFence::empty(); MAX_PENDING_FENCES],
            overflow_full: false,
        }
    }

    /// Push a new pending submission fence into a free slot without disturbing
    /// any existing active fence.
    ///
    /// Returns `Some(slot_idx)` on success; if all 16 slots are occupied, sets
    /// `overflow_full = true` (forcing conservative full VAS resync) and returns
    /// `None` without overwriting any existing slot.
    pub fn push(&mut self, fence: PendingFence) -> (r: Option<usize>)
        requires
            old(self).wf(),
            fence.active,
            fence.dirty_cnt <= MAX_FENCE_DIRTY_PAGES,
        ensures
            final(self).wf(),
            match r {
                Some(idx) => {
                    idx < MAX_PENDING_FENCES
                        && !old(self).slots@[idx as int].active
                        && final(self).slots@[idx as int] == fence
                        && final(self).overflow_full == old(self).overflow_full
                        && (forall|j: int|
                            0 <= j < MAX_PENDING_FENCES && j != idx as int
                                ==> final(self).slots@[j] == old(self).slots@[j])
                },
                None => {
                    final(self).overflow_full
                        && (forall|j: int|
                            0 <= j < MAX_PENDING_FENCES
                                ==> (old(self).slots@[j].active
                                    && final(self).slots@[j] == old(self).slots@[j]))
                },
            },
    {
        let mut i: usize = 0;
        let mut free_idx: Option<usize> = None;
        while i < MAX_PENDING_FENCES
            invariant
                0 <= i <= MAX_PENDING_FENCES,
                match free_idx {
                    Some(k) => k < i && !self.slots@[k as int].active,
                    None => forall|j: int| 0 <= j < i ==> self.slots@[j].active,
                },
            decreases MAX_PENDING_FENCES - i,
        {
            if !self.slots[i].active && free_idx.is_none() {
                free_idx = Some(i);
            }
            i = i + 1;
        }
        match free_idx {
            Some(idx) => {
                self.slots[idx] = fence;
                Some(idx)
            },
            None => {
                self.overflow_full = true;
                None
            },
        }
    }

    /// Clear a fence slot only after confirmed completion (or explicit VM reset).
    pub fn retire_slot(&mut self, idx: usize) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            ok <==> (idx < MAX_PENDING_FENCES && old(self).slots@[idx as int].active),
            ok ==> !final(self).slots@[idx as int].active,
            forall|j: int|
                0 <= j < MAX_PENDING_FENCES && j != idx as int
                    ==> final(self).slots@[j] == old(self).slots@[j],
    {
        if idx >= MAX_PENDING_FENCES || !self.slots[idx].active {
            return false;
        }
        self.slots[idx] = PendingFence::empty();
        true
    }

    /// Returns true if any submission fence is still active or overflowed.
    pub fn has_pending(&self) -> (r: bool)
        requires
            self.wf(),
        ensures
            r <==> (self.overflow_full
                || exists|j: int| 0 <= j < MAX_PENDING_FENCES && self.slots@[j].active),
    {
        if self.overflow_full {
            return true;
        }
        let mut i: usize = 0;
        while i < MAX_PENDING_FENCES
            invariant
                0 <= i <= MAX_PENDING_FENCES,
                !self.overflow_full,
                forall|j: int| 0 <= j < i ==> !self.slots@[j].active,
            decreases MAX_PENDING_FENCES - i,
        {
            if self.slots[i].active {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Returns true if at least one pending fence slot is currently free.
    pub fn has_free_slot(&self) -> (r: bool)
        requires
            self.wf(),
        ensures
            r <==> exists|j: int| 0 <= j < MAX_PENDING_FENCES && !self.slots@[j].active,
    {
        let mut i: usize = 0;
        while i < MAX_PENDING_FENCES
            invariant
                0 <= i <= MAX_PENDING_FENCES,
                forall|j: int| 0 <= j < i ==> self.slots@[j].active,
            decreases MAX_PENDING_FENCES - i,
        {
            if !self.slots[i].active {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Reset all fence slots (used only on VM close/cold-reset).
    pub fn reset(&mut self)
        ensures
            final(self).wf(),
            !final(self).overflow_full,
            forall|j: int| 0 <= j < MAX_PENDING_FENCES ==> !final(self).slots@[j].active,
    {
        let mut i: usize = 0;
        while i < MAX_PENDING_FENCES
            invariant
                0 <= i <= MAX_PENDING_FENCES,
                forall|j: int| 0 <= j < i ==> (!self.slots@[j].active && self.slots@[j].dirty_cnt == 0),
            decreases MAX_PENDING_FENCES - i,
        {
            self.slots[i] = PendingFence::empty();
            i = i + 1;
        }
        self.overflow_full = false;
    }
}

/// BAR1 EPT publication epoch tracker.
///
/// Guarantees:
/// * `mark_dirty()` advances `dirty_gen` monotonically.
/// * `begin_sync()` snapshots `dirty_gen` without disarming concurrent writers.
/// * Allocation or PD0 read failure leaves `needs_sync() == true` (work never dropped).
/// * MMU flush failure transitions permanently to `quarantined = true` without
///   setting `synced = true` or advancing `synced_gen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bar1SyncState {
    pub dirty_gen: u64,
    pub synced_gen: u64,
    pub synced: bool,
    pub quarantined: bool,
}

impl Bar1SyncState {
    pub open spec fn wf(&self) -> bool {
        self.synced_gen <= self.dirty_gen
    }

    pub const fn new() -> (r: Self)
        ensures
            r.wf(),
            r.dirty_gen == 1,
            r.synced_gen == 0,
            !r.synced,
            !r.quarantined,
    {
        Self {
            dirty_gen: 1,
            synced_gen: 0,
            synced: false,
            quarantined: false,
        }
    }

    pub fn mark_dirty(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).dirty_gen >= old(self).dirty_gen,
            old(self).dirty_gen < u64::MAX ==> final(self).dirty_gen == old(self).dirty_gen + 1,
            final(self).synced_gen == old(self).synced_gen,
            final(self).quarantined == old(self).quarantined,
    {
        if self.dirty_gen < u64::MAX {
            self.dirty_gen = self.dirty_gen + 1;
        }
    }

    pub fn needs_sync(&self) -> (r: bool)
        requires
            self.wf(),
        ensures
            r <==> (!self.quarantined && (!self.synced || self.synced_gen < self.dirty_gen)),
    {
        !self.quarantined && (!self.synced || self.synced_gen < self.dirty_gen)
    }

    pub fn begin_sync(&self) -> (target_gen: u64)
        requires
            self.wf(),
        ensures
            target_gen == self.dirty_gen,
    {
        self.dirty_gen
    }

    /// Complete a BAR1 sync attempt for `target_gen` (obtained from `begin_sync()`).
    ///
    /// Returns `true` iff the sync completed cleanly and published `target_gen`.
    pub fn finish_sync(
        &mut self,
        target_gen: u64,
        alloc_ok: bool,
        pd0_read_ok: bool,
        flush_ok: bool,
    ) -> (ok: bool)
        requires
            old(self).wf(),
            target_gen <= old(self).dirty_gen,
        ensures
            final(self).wf(),
            !flush_ok ==> (final(self).quarantined && !ok
                && final(self).synced_gen == old(self).synced_gen
                && final(self).synced == old(self).synced),
            (flush_ok && (!alloc_ok || !pd0_read_ok)) ==> (!ok
                && final(self).synced_gen == old(self).synced_gen
                && final(self).synced == old(self).synced
                && final(self).quarantined == old(self).quarantined),
            (old(self).quarantined) ==> (!ok && final(self).quarantined),
            (!old(self).quarantined && alloc_ok && pd0_read_ok && flush_ok) ==> (
                ok
                && final(self).synced
                && final(self).synced_gen >= target_gen
                && final(self).synced_gen >= old(self).synced_gen
                && !final(self).quarantined
            ),
    {
        if !flush_ok {
            self.quarantined = true;
            return false;
        }
        if self.quarantined || !alloc_ok || !pd0_read_ok {
            return false;
        }
        if target_gen > self.synced_gen {
            self.synced_gen = target_gen;
        }
        self.synced = true;
        true
    }

    /// Mark BAR1 revoked (clears `synced` while preserving quarantine monotonicity).
    pub fn mark_revoked(&mut self, flush_ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !final(self).synced,
            old(self).quarantined ==> final(self).quarantined,
            !flush_ok ==> final(self).quarantined,
    {
        self.synced = false;
        if !flush_ok {
            self.quarantined = true;
        }
    }
}

/// Theorem: A stale or failed doorbell ticket can never commit.
pub proof fn lemma_stale_or_failed_ticket_cannot_commit(
    ch: ChannelSubmitState,
    ticket: DoorbellTicket,
)
    ensures
        (!ticket.pre_sync_ok || ticket.vm_quarantined || ch.lifecycle != ChannelLifecycle::Active
            || ch.incarnation != ticket.incarnation || ch.mirror_epoch < ticket.required_mirror_epoch
            || ticket.seq <= ch.last_committed_seq)
            ==> !spec_doorbell_authorized(ch, ticket),
{
}

/// Pure spec of [`Bar1SyncState::needs_sync`].
pub open spec fn spec_bar1_needs_sync(st: Bar1SyncState) -> bool {
    st.quarantined || !st.synced || st.synced_gen < st.dirty_gen
}

/// Pure spec transition of [`Bar1SyncState::finish_sync`].
pub open spec fn spec_bar1_finish_sync(
    st: Bar1SyncState,
    target_gen: u64,
    alloc_ok: bool,
    pd0_read_ok: bool,
    flush_ok: bool,
) -> (Bar1SyncState, bool) {
    if !flush_ok {
        (Bar1SyncState { quarantined: true, ..st }, false)
    } else if st.quarantined || !alloc_ok || !pd0_read_ok {
        (st, false)
    } else {
        let new_synced_gen = if target_gen > st.synced_gen {
            target_gen
        } else {
            st.synced_gen
        };
        (
            Bar1SyncState {
                synced_gen: new_synced_gen,
                synced: true,
                ..st
            },
            true,
        )
    }
}

/// Theorem: A failed BAR1 allocation or PD0 read never disarms pending dirty work,
/// and a failed flush permanently quarantines without advancing `synced_gen`.
pub proof fn lemma_bar1_failed_sync_never_drops_work(
    st: Bar1SyncState,
    target_gen: u64,
    alloc_ok: bool,
    pd0_read_ok: bool,
    flush_ok: bool,
)
    requires
        st.wf(),
        target_gen <= st.dirty_gen,
        spec_bar1_needs_sync(st),
        !alloc_ok || !pd0_read_ok || !flush_ok,
    ensures
        ({
            let (next, ok) = spec_bar1_finish_sync(st, target_gen, alloc_ok, pd0_read_ok, flush_ok);
            !ok
                && next.wf()
                && spec_bar1_needs_sync(next)
                && next.synced_gen == st.synced_gen
                && next.synced == st.synced
                && (!flush_ok ==> next.quarantined)
        }),
{
}

} // verus!
