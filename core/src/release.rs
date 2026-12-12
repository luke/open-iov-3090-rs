//! Strict per-VM teardown & VRAM-slice release state machine (**SPEC I7**).
//!
//! Enforces the exact teardown order from SPEC §5:
//! ```text
//! Active
//!   --close_admission-->        AdmissionClosed
//!   --confirm_preempt(true)-->  PreemptConfirmed
//!   --mark_leaves_cleared-->    LeavesCleared
//!   --confirm_invalidate(true)->TlbInvalidated
//!   --confirm_vas_freed(true)-->VasFreed
//!   --mark_sys_unpinned-->      SysUnpinned
//!   --confirm_scrub(true)-->    Scrubbed   (only reusable state)
//! ```
//!
//! Any unconfirmed hardware/GSP-RM step (`ok == false`) or explicit
//! [`ReleaseMachine::quarantine`] moves the machine permanently to
//! [`ReleaseState::Quarantined`] (leak, never free or reuse under the GPU).
#![allow(missing_docs)]

#[allow(clippy::wildcard_imports)] // spec items only exist under Verus
use crate::types::*;
use vstd::prelude::*;

verus! {

/// Lifecycle state of a VM's teardown and VRAM-slice release sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseState {
    /// VM is live; admission open, GPU may access slice and pinned RAM.
    Active,
    /// New submissions/RPCs rejected; waiting for channel preempt confirmation.
    AdmissionClosed,
    /// Host GSP-RM confirmed all VM channels/TSGs are preempted off GPU.
    PreemptConfirmed,
    /// All host mirror leaf tables for this VM have been zeroed/cleared.
    LeavesCleared,
    /// Hardware MMU TLB invalidate + L2 flush confirmed after clearing leaves.
    TlbInvalidated,
    /// Host GSP-RM confirmed the mirrored SHARED_MANAGEMENT VAS is destroyed.
    VasFreed,
    /// Whole-VM pinned guest system RAM has been safely unpinned.
    SysUnpinned,
    /// VRAM slice scrub completed with a trusted fence; safe to reuse.
    Scrubbed,
    /// Terminal fault state: some teardown step failed or could not be
    /// confirmed. Slice and resources are leaked and never reused.
    Quarantined,
}

/// Reason a release-order transition was refused or faulted into quarantine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseError {
    /// Caller invoked a step out of the required release order.
    WrongState,
    /// Machine is already permanently quarantined.
    Quarantined,
    /// Hardware/GSP-RM confirmation failed; machine is now `Quarantined`.
    StepUnconfirmed,
}

/// Abstract operation tag over every state-mutating method of [`ReleaseMachine`],
/// used to state universal transition theorems (e.g. [`lemma_quarantine_terminal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseOp {
    CloseAdmission,
    ConfirmPreempt(bool),
    MarkLeavesCleared,
    ConfirmInvalidate(bool),
    ConfirmVasFreed(bool),
    MarkSysUnpinned,
    ConfirmScrub(bool),
    Quarantine,
}

/// Per-VM teardown FSM carrying monotonic boolean witness bits for each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ReleaseMachine {
    /// Current lifecycle state.
    pub state: ReleaseState,
    /// Owning `(VmId, Generation)` being torn down.
    pub owner: OwnerKey,
    /// VRAM slice assigned to `owner`.
    pub slice: VramSlice,
    /// Witness: admission has been closed.
    pub closed: bool,
    /// Witness: channel/TSG preempt was confirmed by GSP-RM.
    pub preempted: bool,
    /// Witness: mirror leaf tables have been cleared.
    pub leaves_cleared: bool,
    /// Witness: MMU TLB invalidation was confirmed.
    pub invalidated: bool,
    /// Witness: host VAS destruction was confirmed by GSP-RM.
    pub vas_freed: bool,
    /// Witness: pinned guest sysmem pages have been unpinned.
    pub unpinned: bool,
    /// Witness: VRAM slice scrub was confirmed with a trusted fence.
    pub scrubbed: bool,
}

/// Spec: allowed single-step state transitions (including no-op on refusal).
pub open spec fn spec_step_ok(from: ReleaseState, to: ReleaseState) -> bool {
    from == to
        || to == ReleaseState::Quarantined
        || match (from, to) {
            (ReleaseState::Active, ReleaseState::AdmissionClosed)
            | (ReleaseState::AdmissionClosed, ReleaseState::PreemptConfirmed)
            | (ReleaseState::PreemptConfirmed, ReleaseState::LeavesCleared)
            | (ReleaseState::LeavesCleared, ReleaseState::TlbInvalidated)
            | (ReleaseState::TlbInvalidated, ReleaseState::VasFreed)
            | (ReleaseState::VasFreed, ReleaseState::SysUnpinned)
            | (ReleaseState::SysUnpinned, ReleaseState::Scrubbed) => true,
            _ => false,
        }
}

/// Spec: witness bits are monotonic (never cleared once set) and identity
/// (`owner`, `slice`) never changes.
pub open spec fn witness_mono(before: ReleaseMachine, after: ReleaseMachine) -> bool {
    (before.closed ==> after.closed)
        && (before.preempted ==> after.preempted)
        && (before.leaves_cleared ==> after.leaves_cleared)
        && (before.invalidated ==> after.invalidated)
        && (before.vas_freed ==> after.vas_freed)
        && (before.unpinned ==> after.unpinned)
        && (before.scrubbed ==> after.scrubbed)
        && before.owner == after.owner
        && before.slice == after.slice
}

/// Pure functional transition model matching every method on [`ReleaseMachine`].
pub open spec fn spec_apply_op(m: ReleaseMachine, op: ReleaseOp) -> ReleaseMachine {
    match op {
        ReleaseOp::CloseAdmission => match m.state {
            ReleaseState::Active => ReleaseMachine {
                state: ReleaseState::AdmissionClosed,
                closed: true,
                ..m
            },
            _ => m,
        },
        ReleaseOp::ConfirmPreempt(ok) => match m.state {
            ReleaseState::AdmissionClosed => {
                if ok {
                    ReleaseMachine {
                        state: ReleaseState::PreemptConfirmed,
                        preempted: true,
                        ..m
                    }
                } else {
                    ReleaseMachine {
                        state: ReleaseState::Quarantined,
                        ..m
                    }
                }
            },
            _ => m,
        },
        ReleaseOp::MarkLeavesCleared => match m.state {
            ReleaseState::PreemptConfirmed => ReleaseMachine {
                state: ReleaseState::LeavesCleared,
                leaves_cleared: true,
                ..m
            },
            _ => m,
        },
        ReleaseOp::ConfirmInvalidate(ok) => match m.state {
            ReleaseState::LeavesCleared => {
                if ok {
                    ReleaseMachine {
                        state: ReleaseState::TlbInvalidated,
                        invalidated: true,
                        ..m
                    }
                } else {
                    ReleaseMachine {
                        state: ReleaseState::Quarantined,
                        ..m
                    }
                }
            },
            _ => m,
        },
        ReleaseOp::ConfirmVasFreed(ok) => match m.state {
            ReleaseState::TlbInvalidated => {
                if ok {
                    ReleaseMachine {
                        state: ReleaseState::VasFreed,
                        vas_freed: true,
                        ..m
                    }
                } else {
                    ReleaseMachine {
                        state: ReleaseState::Quarantined,
                        ..m
                    }
                }
            },
            _ => m,
        },
        ReleaseOp::MarkSysUnpinned => match m.state {
            ReleaseState::VasFreed => ReleaseMachine {
                state: ReleaseState::SysUnpinned,
                unpinned: true,
                ..m
            },
            _ => m,
        },
        ReleaseOp::ConfirmScrub(ok) => match m.state {
            ReleaseState::SysUnpinned => {
                if ok {
                    ReleaseMachine {
                        state: ReleaseState::Scrubbed,
                        scrubbed: true,
                        ..m
                    }
                } else {
                    ReleaseMachine {
                        state: ReleaseState::Quarantined,
                        ..m
                    }
                }
            },
            _ => m,
        },
        ReleaseOp::Quarantine => ReleaseMachine {
            state: ReleaseState::Quarantined,
            ..m
        },
    }
}

/// Apply a finite sequence of operations to `m`.
pub open spec fn spec_apply_seq(m: ReleaseMachine, ops: Seq<ReleaseOp>) -> ReleaseMachine
    decreases ops.len(),
{
    if ops.len() == 0 {
        m
    } else {
        spec_apply_seq(spec_apply_op(m, ops[0]), ops.drop_first())
    }
}

/// Spec: slice allowed inside [`ReleaseMachine`]: either a validated non-empty
/// 2 MiB-aligned discrete VRAM slice (`spec_slice_ok`) OR the empty sentinel
/// `(0, 0)` used by `0FB` unified-sysmem GPUs (e.g. GB10 DGX Spark).
pub open spec fn spec_release_slice_ok(sl: VramSlice) -> bool {
    spec_slice_ok(sl) || (sl.base == 0u64 && sl.size == 0u64)
}

impl ReleaseMachine {
    /// Well-formedness invariant linking `state` to the exact monotonic prefix
    /// of completed witness bits.
    ///
    /// Directly implies:
    /// `self.state == ReleaseState::Scrubbed ==> self.closed && self.preempted
    /// && self.leaves_cleared && self.invalidated && self.vas_freed
    /// && self.unpinned && self.scrubbed`.
    pub open spec fn wf(&self) -> bool {
        self.owner.vm.0 != 0
            && spec_release_slice_ok(self.slice)
            && match self.state {
                ReleaseState::Active => !self.closed && !self.preempted && !self.leaves_cleared
                    && !self.invalidated && !self.vas_freed && !self.unpinned && !self.scrubbed,
                ReleaseState::AdmissionClosed => self.closed && !self.preempted
                    && !self.leaves_cleared && !self.invalidated && !self.vas_freed
                    && !self.unpinned && !self.scrubbed,
                ReleaseState::PreemptConfirmed => self.closed && self.preempted
                    && !self.leaves_cleared && !self.invalidated && !self.vas_freed
                    && !self.unpinned && !self.scrubbed,
                ReleaseState::LeavesCleared => self.closed && self.preempted
                    && self.leaves_cleared && !self.invalidated && !self.vas_freed
                    && !self.unpinned && !self.scrubbed,
                ReleaseState::TlbInvalidated => self.closed && self.preempted
                    && self.leaves_cleared && self.invalidated && !self.vas_freed
                    && !self.unpinned && !self.scrubbed,
                ReleaseState::VasFreed => self.closed && self.preempted && self.leaves_cleared
                    && self.invalidated && self.vas_freed && !self.unpinned && !self.scrubbed,
                ReleaseState::SysUnpinned => self.closed && self.preempted && self.leaves_cleared
                    && self.invalidated && self.vas_freed && self.unpinned && !self.scrubbed,
                ReleaseState::Scrubbed => self.closed && self.preempted && self.leaves_cleared
                    && self.invalidated && self.vas_freed && self.unpinned && self.scrubbed,
                ReleaseState::Quarantined => (self.scrubbed ==> self.unpinned)
                    && (self.unpinned ==> self.vas_freed)
                    && (self.vas_freed ==> self.invalidated)
                    && (self.invalidated ==> self.leaves_cleared)
                    && (self.leaves_cleared ==> self.preempted)
                    && (self.preempted ==> self.closed),
            }
    }

    /// Create a new [`ReleaseMachine`] in [`ReleaseState::Active`], validating
    /// `owner.vm != 0` and `slice_ok(slice)`.
    pub fn new(owner: OwnerKey, slice: VramSlice) -> (r: Option<Self>)
        ensures
            match r {
                Some(m) => m.wf() && m.state == ReleaseState::Active && m.owner == owner
                    && m.slice == slice,
                None => owner.vm.0 == 0 || !spec_slice_ok(slice),
            },
    {
        if owner.vm.0 == 0 || !slice_ok(slice) {
            return None;
        }
        Some(Self {
            state: ReleaseState::Active,
            owner,
            slice,
            closed: false,
            preempted: false,
            leaves_cleared: false,
            invalidated: false,
            vas_freed: false,
            unpinned: false,
            scrubbed: false,
        })
    }

    /// Create a new [`ReleaseMachine`] in [`ReleaseState::Active`] for a `0FB`
    /// unified-sysmem GPU (no discrete VRAM slice; sentinel `(0, 0)`),
    /// preserving the exact 7-step release-order state machine and quarantine
    /// guarantees.
    pub fn new_zero_fb(owner: OwnerKey) -> (r: Option<Self>)
        ensures
            match r {
                Some(m) => m.wf()
                    && m.state == ReleaseState::Active
                    && m.owner == owner
                    && m.slice.base == 0u64
                    && m.slice.size == 0u64,
                None => owner.vm.0 == 0,
            },
    {
        if owner.vm.0 == 0 {
            return None;
        }
        Some(Self {
            state: ReleaseState::Active,
            owner,
            slice: VramSlice {
                base: 0u64,
                size: 0u64,
            },
            closed: false,
            preempted: false,
            leaves_cleared: false,
            invalidated: false,
            vas_freed: false,
            unpinned: false,
            scrubbed: false,
        })
    }

    /// Step 1: Close guest submission/RPC admission (`Active -> AdmissionClosed`).
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if permanently quarantined.
    /// * [`ReleaseError::WrongState`] if not in `Active`.
    pub fn close_admission(&mut self) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::CloseAdmission),
            r.is_ok() <==> old(self).state == ReleaseState::Active,
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::Active => {
                self.state = ReleaseState::AdmissionClosed;
                self.closed = true;
                Ok(())
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Step 2: Record GSP-RM channel/TSG preempt confirmation
    /// (`AdmissionClosed -> PreemptConfirmed`, or `Quarantined` if `!ok`).
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if already quarantined.
    /// * [`ReleaseError::WrongState`] if not in `AdmissionClosed`.
    /// * [`ReleaseError::StepUnconfirmed`] if `ok == false` (transitions to `Quarantined`).
    pub fn confirm_preempt(&mut self, ok: bool) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::ConfirmPreempt(ok)),
            r.is_ok() <==> (old(self).state == ReleaseState::AdmissionClosed && ok),
            (old(self).state == ReleaseState::AdmissionClosed && !ok)
                ==> (r == Err(ReleaseError::StepUnconfirmed)
                    && final(self).state == ReleaseState::Quarantined),
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::AdmissionClosed => {
                if ok {
                    self.state = ReleaseState::PreemptConfirmed;
                    self.preempted = true;
                    Ok(())
                } else {
                    self.state = ReleaseState::Quarantined;
                    Err(ReleaseError::StepUnconfirmed)
                }
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Step 3: Record that all mirror leaf tables have been cleared
    /// (`PreemptConfirmed -> LeavesCleared`).
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if permanently quarantined.
    /// * [`ReleaseError::WrongState`] if not in `PreemptConfirmed`.
    pub fn mark_leaves_cleared(&mut self) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::MarkLeavesCleared),
            r.is_ok() <==> old(self).state == ReleaseState::PreemptConfirmed,
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::PreemptConfirmed => {
                self.state = ReleaseState::LeavesCleared;
                self.leaves_cleared = true;
                Ok(())
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Step 4: Record MMU TLB invalidation confirmation
    /// (`LeavesCleared -> TlbInvalidated`, or `Quarantined` if `!ok`).
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if already quarantined.
    /// * [`ReleaseError::WrongState`] if not in `LeavesCleared`.
    /// * [`ReleaseError::StepUnconfirmed`] if `ok == false` (transitions to `Quarantined`).
    pub fn confirm_invalidate(&mut self, ok: bool) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::ConfirmInvalidate(ok)),
            r.is_ok() <==> (old(self).state == ReleaseState::LeavesCleared && ok),
            (old(self).state == ReleaseState::LeavesCleared && !ok)
                ==> (r == Err(ReleaseError::StepUnconfirmed)
                    && final(self).state == ReleaseState::Quarantined),
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::LeavesCleared => {
                if ok {
                    self.state = ReleaseState::TlbInvalidated;
                    self.invalidated = true;
                    Ok(())
                } else {
                    self.state = ReleaseState::Quarantined;
                    Err(ReleaseError::StepUnconfirmed)
                }
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Step 5: Record GSP-RM confirmation that the mirrored VAS is freed
    /// (`TlbInvalidated -> VasFreed`, or `Quarantined` if `!ok`).
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if already quarantined.
    /// * [`ReleaseError::WrongState`] if not in `TlbInvalidated`.
    /// * [`ReleaseError::StepUnconfirmed`] if `ok == false` (transitions to `Quarantined`).
    pub fn confirm_vas_freed(&mut self, ok: bool) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::ConfirmVasFreed(ok)),
            r.is_ok() <==> (old(self).state == ReleaseState::TlbInvalidated && ok),
            (old(self).state == ReleaseState::TlbInvalidated && !ok)
                ==> (r == Err(ReleaseError::StepUnconfirmed)
                    && final(self).state == ReleaseState::Quarantined),
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::TlbInvalidated => {
                if ok {
                    self.state = ReleaseState::VasFreed;
                    self.vas_freed = true;
                    Ok(())
                } else {
                    self.state = ReleaseState::Quarantined;
                    Err(ReleaseError::StepUnconfirmed)
                }
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Step 6: Record that whole-VM pinned guest sysmem has been unpinned
    /// (`VasFreed -> SysUnpinned`). Refused in every state other than `VasFreed`
    /// so guest RAM is never unpinned while the GPU could still walk the VAS.
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if permanently quarantined.
    /// * [`ReleaseError::WrongState`] if not in `VasFreed`.
    pub fn mark_sys_unpinned(&mut self) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::MarkSysUnpinned),
            r.is_ok() <==> old(self).state == ReleaseState::VasFreed,
            r.is_ok() ==> (old(self).vas_freed && old(self).invalidated
                && old(self).leaves_cleared && old(self).preempted && old(self).closed),
            old(self).state != ReleaseState::VasFreed ==> *final(self) == *old(self),
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::VasFreed => {
                self.state = ReleaseState::SysUnpinned;
                self.unpinned = true;
                Ok(())
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Step 7: Record VRAM slice scrub confirmation with a trusted fence
    /// (`SysUnpinned -> Scrubbed`, or `Quarantined` if `!ok`).
    ///
    /// # Errors
    /// * [`ReleaseError::Quarantined`] if already quarantined.
    /// * [`ReleaseError::WrongState`] if not in `SysUnpinned`.
    /// * [`ReleaseError::StepUnconfirmed`] if `ok == false` (transitions to `Quarantined`).
    pub fn confirm_scrub(&mut self, ok: bool) -> (r: Result<(), ReleaseError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::ConfirmScrub(ok)),
            r.is_ok() <==> (old(self).state == ReleaseState::SysUnpinned && ok),
            r.is_ok() ==> (final(self).state == ReleaseState::Scrubbed && final(self).closed && final(self).preempted
                && final(self).leaves_cleared && final(self).invalidated && final(self).vas_freed && final(self).unpinned
                && final(self).scrubbed),
            (old(self).state == ReleaseState::SysUnpinned && !ok)
                ==> (r == Err(ReleaseError::StepUnconfirmed)
                    && final(self).state == ReleaseState::Quarantined),
            old(self).state == ReleaseState::Quarantined ==> r == Err(ReleaseError::Quarantined),
    {
        match self.state {
            ReleaseState::SysUnpinned => {
                if ok {
                    self.state = ReleaseState::Scrubbed;
                    self.scrubbed = true;
                    Ok(())
                } else {
                    self.state = ReleaseState::Quarantined;
                    Err(ReleaseError::StepUnconfirmed)
                }
            },
            ReleaseState::Quarantined => Err(ReleaseError::Quarantined),
            _ => Err(ReleaseError::WrongState),
        }
    }

    /// Immediately and permanently quarantine this machine (leak slice/RAM).
    pub fn quarantine(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            witness_mono(*old(self), *final(self)),
            spec_step_ok(old(self).state, final(self).state),
            *final(self) == spec_apply_op(*old(self), ReleaseOp::Quarantine),
            final(self).state == ReleaseState::Quarantined,
    {
        self.state = ReleaseState::Quarantined;
    }

    /// Returns `true` **only** when `self.state == ReleaseState::Scrubbed`
    /// (never `Quarantined`, never any partial teardown state).
    pub fn can_reuse_slice(&self) -> (r: bool)
        ensures
            r == (self.state == ReleaseState::Scrubbed),
            self.state == ReleaseState::Quarantined ==> !r,
            (self.wf() && r) ==> (self.closed && self.preempted && self.leaves_cleared
                && self.invalidated && self.vas_freed && self.unpinned && self.scrubbed),
    {
        match self.state {
            ReleaseState::Scrubbed => true,
            _ => false,
        }
    }

    /// Returns `true` **only** when `self.state == ReleaseState::SysUnpinned`
    /// (all channels preempted, mirror leaves cleared + TLB flushed, VAS freed,
    /// and guest sysmem unpinned, with no quarantine). Used strictly for a
    /// **same-owner** session restart (reset / implicit driver reload / VFIO
    /// re-open of the same mdev) — never for cross-VM slice reuse, which
    /// requires [`ReleaseMachine::can_reuse_slice`] (`Scrubbed`).
    pub fn can_restart_same_owner(&self) -> (r: bool)
        ensures
            r == (self.state == ReleaseState::SysUnpinned),
            self.state == ReleaseState::Quarantined ==> !r,
            (self.wf() && r) ==> (self.closed && self.preempted && self.leaves_cleared
                && self.invalidated && self.vas_freed && self.unpinned && !self.scrubbed),
    {
        match self.state {
            ReleaseState::SysUnpinned => true,
            _ => false,
        }
    }

    /// Numeric state code for FFI callers (`0 = Active`, `1 = AdmissionClosed`,
    /// `2 = PreemptConfirmed`, `3 = LeavesCleared`, `4 = TlbInvalidated`,
    /// `5 = VasFreed`, `6 = SysUnpinned`, `7 = Scrubbed`, `8 = Quarantined`).
    pub fn state_code(&self) -> (code: u32)
        ensures
            (code == 0u32) <==> (self.state == ReleaseState::Active),
            (code == 6u32) <==> (self.state == ReleaseState::SysUnpinned),
            (code == 7u32) <==> (self.state == ReleaseState::Scrubbed),
            (code == 8u32) <==> (self.state == ReleaseState::Quarantined),
    {
        match self.state {
            ReleaseState::Active => 0u32,
            ReleaseState::AdmissionClosed => 1u32,
            ReleaseState::PreemptConfirmed => 2u32,
            ReleaseState::LeavesCleared => 3u32,
            ReleaseState::TlbInvalidated => 4u32,
            ReleaseState::VasFreed => 5u32,
            ReleaseState::SysUnpinned => 6u32,
            ReleaseState::Scrubbed => 7u32,
            ReleaseState::Quarantined => 8u32,
        }
    }
}

// ---------------------------------------------------------------------------
// SPEC I7 Proofs
// ---------------------------------------------------------------------------

/// Every operation in [`ReleaseOp`] preserves [`ReleaseMachine::wf`].
pub proof fn lemma_op_preserves_wf(m: ReleaseMachine, op: ReleaseOp)
    requires
        m.wf(),
    ensures
        spec_apply_op(m, op).wf(),
        witness_mono(m, spec_apply_op(m, op)),
        spec_step_ok(m.state, spec_apply_op(m, op).state),
{
}

/// **SPEC I7 quarantine terminality (single step)**: once `Quarantined`, NO
/// operation can ever move `state` to any other state (in particular, never
/// `Scrubbed` and never `Active`).
pub proof fn lemma_quarantine_terminal(m: ReleaseMachine, op: ReleaseOp)
    requires
        m.state == ReleaseState::Quarantined,
    ensures
        spec_apply_op(m, op) == m,
        spec_apply_op(m, op).state == ReleaseState::Quarantined,
        spec_apply_op(m, op).state != ReleaseState::Scrubbed,
        spec_apply_op(m, op).state != ReleaseState::Active,
{
}

/// **SPEC I7 quarantine terminality (arbitrary sequence)**: after any finite
/// sequence of operations, a quarantined machine stays `Quarantined`.
pub proof fn lemma_quarantine_terminal_seq(m: ReleaseMachine, ops: Seq<ReleaseOp>)
    requires
        m.state == ReleaseState::Quarantined,
    ensures
        spec_apply_seq(m, ops) == m,
        spec_apply_seq(m, ops).state == ReleaseState::Quarantined,
    decreases ops.len(),
{
    if ops.len() > 0 {
        lemma_quarantine_terminal(m, ops[0]);
        lemma_quarantine_terminal_seq(spec_apply_op(m, ops[0]), ops.drop_first());
    }
}

/// **SPEC I7 unpin gate**: `mark_sys_unpinned` is refused unless `state == VasFreed`
/// (and therefore admission closed, preempt confirmed, leaves cleared, TLB
/// invalidated, and host VAS destruction confirmed).
pub proof fn lemma_unpin_requires_vas_freed(m: ReleaseMachine)
    requires
        m.wf(),
    ensures
        m.state != ReleaseState::VasFreed ==> spec_apply_op(m, ReleaseOp::MarkSysUnpinned) == m,
        (spec_apply_op(m, ReleaseOp::MarkSysUnpinned).unpinned && !m.unpinned)
            ==> (m.state == ReleaseState::VasFreed && m.vas_freed && m.invalidated
                && m.leaves_cleared && m.preempted && m.closed),
{
}

/// **SPEC I7 full-prefix proof**: reaching `Scrubbed` guarantees all seven
/// teardown steps occurred in strict order.
pub proof fn lemma_scrubbed_requires_all_steps(m: ReleaseMachine)
    requires
        m.wf(),
        m.state == ReleaseState::Scrubbed,
    ensures
        m.closed && m.preempted && m.leaves_cleared && m.invalidated && m.vas_freed && m.unpinned
            && m.scrubbed,
{
}

} // verus!
