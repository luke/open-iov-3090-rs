//! Per-VM RM handle and doorbell token maps keyed by `(VmId, Generation)`.
//!
//! Proves **SPEC invariant I5**: every forwarded RM handle and work-submit
//! doorbell token is keyed by [`OwnerKey`] (`VmId`, `Generation`), making
//! cross-VM lookup or stale-generation (ABA) reuse impossible by construction.
//!
//! * `#![no_std]`, `#![forbid(unsafe_code)]`, panic-free, zero `assume`/`admit`.
//! * Fixed-capacity arrays (`MAX_HANDLES = 256`, `MAX_TOKENS = 256`) so there is
//!   no heap allocation on the hot path or inside the verified core.
#![allow(missing_docs)]

use crate::types::{Generation, OwnerKey, VmId};
use vstd::prelude::*;

verus! {

/// Fixed capacity of [`HandleMap`] (forwarded RM handles per map instance).
pub const MAX_HANDLES: usize = 256;

/// Fixed capacity of [`TokenMap`] (work-submit doorbell tokens per map instance).
pub const MAX_TOKENS: usize = 256;

/// Sentinel zero owner (invalid for live guests; `VmId(0)` is reserved).
pub const ZERO_OWNER: OwnerKey = OwnerKey {
    vm: VmId(0),
    generation: Generation(0),
};

/// Reason an insertion into [`HandleMap`] or [`TokenMap`] was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapError {
    /// `owner.vm == VmId(0)` (reserved for host / no owner).
    InvalidOwner,
    /// An occupied entry with the same `(owner, guest_key)` already exists.
    Duplicate,
    /// No free slot remains in the fixed-capacity table.
    Full,
}

/// Spec: `owner` belongs to a live guest VM (`vm != 0`).
pub open spec fn spec_owner_valid(owner: OwnerKey) -> bool {
    owner.vm.0 != 0
}

/// Runtime check for [`spec_owner_valid`].
pub fn owner_valid(owner: OwnerKey) -> (r: bool)
    ensures
        r == spec_owner_valid(owner),
{
    owner.vm.0 != 0
}

/// Explicit field-wise equality for [`OwnerKey`] (Verus-verified without
/// relying on derived `PartialEq::eq` specs).
pub fn owner_eq(a: OwnerKey, b: OwnerKey) -> (r: bool)
    ensures
        r == (a == b),
{
    a.vm.0 == b.vm.0 && a.generation.0 == b.generation.0
}

/// Verified in-place array update helper giving Verus an exact `Seq::update`
/// postcondition on struct-owned fixed arrays.
fn arr_set<T: Copy, const N: usize>(a: &mut [T; N], i: usize, v: T)
    ensures
        i < N ==> final(a)@ == old(a)@.update(i as int, v),
        i >= N ==> final(a)@ == old(a)@,
{
    if i < N {
        a[i] = v;
    }
}

// ---------------------------------------------------------------------------
// HandleMap: (OwnerKey, guest_handle) -> (host_handle, class_id)
// ---------------------------------------------------------------------------

/// One slot in [`HandleMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandleEntry {
    /// True iff this slot holds an active mapping.
    pub used: bool,
    /// Owning `(VmId, Generation)` key.
    pub owner: OwnerKey,
    /// Guest-chosen RM handle.
    pub guest_handle: u32,
    /// Host GSP-RM twin handle.
    pub host_handle: u32,
    /// NVIDIA RM class id of the forwarded object.
    pub class_id: u32,
}

/// Empty (unoccupied) [`HandleEntry`].
pub const EMPTY_HANDLE_ENTRY: HandleEntry = HandleEntry {
    used: false,
    owner: ZERO_OWNER,
    guest_handle: 0,
    host_handle: 0,
    class_id: 0,
};

/// Spec: slot `e` is occupied and matches BOTH `owner` and `guest_handle`.
pub open spec fn spec_handle_slot_matches(
    e: HandleEntry,
    owner: OwnerKey,
    guest_handle: u32,
) -> bool {
    e.used && e.owner == owner && e.guest_handle == guest_handle
}

/// Fixed-capacity RM handle translation table keyed by `(OwnerKey, guest_handle)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandleMap {
    /// Fixed-capacity slot array (public for Verus open specs).
    pub entries: [HandleEntry; MAX_HANDLES],
}

impl HandleMap {
    /// Spec view of slot `i`.
    pub open spec fn entry_at(&self, i: int) -> HandleEntry {
        self.entries@[i]
    }

    /// Structural well-formedness invariant:
    /// 1. Every occupied slot belongs to a valid non-zero VM (`owner.vm.0 != 0`).
    /// 2. No two distinct occupied slots share the same `(owner, guest_handle)`.
    pub open spec fn wf(&self) -> bool {
        (forall|i: int|
            0 <= i < MAX_HANDLES ==> (#[trigger] self.entries@[i]).used
                ==> self.entries@[i].owner.vm.0 != 0)
            && (forall|i: int, j: int|
                0 <= i < MAX_HANDLES && 0 <= j < MAX_HANDLES && i != j
                    && (#[trigger] self.entries@[i]).used
                    && (#[trigger] self.entries@[j]).used
                    ==> !(self.entries@[i].owner == self.entries@[j].owner
                        && self.entries@[i].guest_handle == self.entries@[j].guest_handle))
    }

    /// Recursive spec lookup from slot `idx` onward.
    pub open spec fn spec_lookup_from(
        &self,
        owner: OwnerKey,
        guest_handle: u32,
        idx: int,
    ) -> Option<(u32, u32)>
        decreases MAX_HANDLES as int - idx,
    {
        if idx < 0 || idx >= MAX_HANDLES as int {
            None
        } else {
            let e = self.entries@[idx];
            if spec_handle_slot_matches(e, owner, guest_handle) {
                Some((e.host_handle, e.class_id))
            } else {
                self.spec_lookup_from(owner, guest_handle, idx + 1)
            }
        }
    }

    /// Exact spec lookup of `(owner, guest_handle)`.
    pub open spec fn spec_lookup(&self, owner: OwnerKey, guest_handle: u32) -> Option<(u32, u32)> {
        self.spec_lookup_from(owner, guest_handle, 0)
    }

    /// Spec: no occupied slot in the table belongs to `owner`.
    pub open spec fn spec_owner_empty(&self, owner: OwnerKey) -> bool {
        forall|k: int|
            0 <= k < MAX_HANDLES ==> !((#[trigger] self.entries@[k]).used
                && self.entries@[k].owner == owner)
    }

    /// Construct an empty [`HandleMap`].
    pub fn new() -> (m: Self)
        ensures
            m.wf(),
            forall|k: int| 0 <= k < MAX_HANDLES ==> !(#[trigger] m.entries@[k]).used,
            forall|o: OwnerKey, h: u32| (#[trigger] m.spec_lookup(o, h)).is_none(),
    {
        let m = Self {
            entries: [EMPTY_HANDLE_ENTRY; MAX_HANDLES],
        };
        proof {
            assert forall|o: OwnerKey, h: u32| (#[trigger] m.spec_lookup(o, h)).is_none() by {
                lemma_handle_lookup_from_none(m, o, h, 0);
            }
        }
        m
    }

    /// Look up `(owner, guest_handle)`, returning `Some((host_handle, class_id))`
    /// only if an occupied slot matches **both** `owner` and `guest_handle`.
    pub fn lookup(&self, owner: OwnerKey, guest_handle: u32) -> (r: Option<(u32, u32)>)
        ensures
            r == self.spec_lookup(owner, guest_handle),
            match r {
                Some((hh, cid)) => exists|k: int|
                    0 <= k < MAX_HANDLES
                        && spec_handle_slot_matches(self.entries@[k], owner, guest_handle)
                        && self.entries@[k].host_handle == hh
                        && self.entries@[k].class_id == cid,
                None => forall|k: int|
                    0 <= k < MAX_HANDLES
                        ==> !spec_handle_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_handle,
                        ),
            },
    {
        let mut i: usize = 0;
        while i < MAX_HANDLES
            invariant
                i <= MAX_HANDLES,
                forall|k: int|
                    0 <= k < i
                        ==> !spec_handle_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_handle,
                        ),
            decreases MAX_HANDLES - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) && e.guest_handle == guest_handle {
                proof {
                    lemma_handle_lookup_from_some(*self, owner, guest_handle, 0, i as int);
                }
                return Some((e.host_handle, e.class_id));
            }
            i += 1;
        }
        proof {
            lemma_handle_lookup_from_none(*self, owner, guest_handle, 0);
        }
        None
    }

    /// Insert `(owner, guest_handle) -> (host_handle, class_id)`.
    ///
    /// Refuses `owner.vm == VmId(0)`, duplicate `(owner, guest_handle)`, or a
    /// full table without modifying any slot.
    ///
    /// # Errors
    /// * [`MapError::InvalidOwner`] if `owner.vm.0 == 0`.
    /// * [`MapError::Duplicate`] if `(owner, guest_handle)` is already present.
    /// * [`MapError::Full`] if all `MAX_HANDLES` slots are occupied.
    #[verifier::loop_isolation(false)]
    pub fn insert(
        &mut self,
        owner: OwnerKey,
        guest_handle: u32,
        host_handle: u32,
        class_id: u32,
    ) -> (r: Result<(), MapError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            owner.vm.0 == 0 ==> r == Err(MapError::InvalidOwner),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> final(self).spec_lookup(owner, guest_handle) == Some((host_handle, class_id)),
            forall|ob: OwnerKey, h: u32|
                (ob != owner || h != guest_handle)
                    ==> #[trigger] final(self).spec_lookup(ob, h) == old(self).spec_lookup(ob, h),
    {
        if !owner_valid(owner) {
            return Err(MapError::InvalidOwner);
        }
        let mut first_free: Option<usize> = None;
        let mut i: usize = 0;
        while i < MAX_HANDLES
            invariant
                i <= MAX_HANDLES,
                *self == *old(self),
                forall|k: int|
                    0 <= k < i
                        ==> !spec_handle_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_handle,
                        ),
                match first_free {
                    None => forall|k: int| 0 <= k < i ==> (#[trigger] self.entries@[k]).used,
                    Some(s) => s < i && !self.entries@[s as int].used,
                },
            decreases MAX_HANDLES - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) && e.guest_handle == guest_handle {
                return Err(MapError::Duplicate);
            }
            if !e.used && first_free.is_none() {
                first_free = Some(i);
            }
            i += 1;
        }

        let slot = match first_free {
            Some(s) => s,
            None => return Err(MapError::Full),
        };

        let new_entry = HandleEntry {
            used: true,
            owner,
            guest_handle,
            host_handle,
            class_id,
        };
        arr_set(&mut self.entries, slot, new_entry);

        proof {
            assert(self.wf()) by {
                assert forall|k: int|
                    0 <= k < MAX_HANDLES && (#[trigger] self.entries@[k]).used
                    implies self.entries@[k].owner.vm.0 != 0 by {
                    if k == slot as int {
                        assert(self.entries@[k] == new_entry);
                    } else {
                        assert(self.entries@[k] == old(self).entries@[k]);
                    }
                }
                assert forall|a: int, b: int|
                    0 <= a < MAX_HANDLES && 0 <= b < MAX_HANDLES && a != b
                        && (#[trigger] self.entries@[a]).used
                        && (#[trigger] self.entries@[b]).used
                    implies !(self.entries@[a].owner == self.entries@[b].owner
                        && self.entries@[a].guest_handle == self.entries@[b].guest_handle) by {
                    if a == slot as int {
                        assert(self.entries@[b] == old(self).entries@[b]);
                        assert(!spec_handle_slot_matches(
                            old(self).entries@[b],
                            owner,
                            guest_handle,
                        ));
                    } else if b == slot as int {
                        assert(self.entries@[a] == old(self).entries@[a]);
                        assert(!spec_handle_slot_matches(
                            old(self).entries@[a],
                            owner,
                            guest_handle,
                        ));
                    } else {
                        assert(self.entries@[a] == old(self).entries@[a]);
                        assert(self.entries@[b] == old(self).entries@[b]);
                    }
                }
            }
            lemma_handle_lookup_from_some(*self, owner, guest_handle, 0, slot as int);
            assert forall|ob: OwnerKey, h: u32|
                (ob != owner || h != guest_handle)
                implies #[trigger] self.spec_lookup(ob, h) == old(self).spec_lookup(ob, h) by {
                lemma_handle_lookup_from_frame(*old(self), *self, ob, h, 0);
            }
        }
        Ok(())
    }

    /// Remove `(owner, guest_handle)`, returning its `host_handle` if present.
    /// Leaves every other `(owner, handle)` untouched.
    #[verifier::loop_isolation(false)]
    pub fn remove(&mut self, owner: OwnerKey, guest_handle: u32) -> (r: Option<u32>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match old(self).spec_lookup(owner, guest_handle) {
                Some((hh, _)) => r == Some(hh),
                None => r.is_none(),
            },
            final(self).spec_lookup(owner, guest_handle).is_none(),
            forall|ob: OwnerKey, h: u32|
                (ob != owner || h != guest_handle)
                    ==> #[trigger] final(self).spec_lookup(ob, h) == old(self).spec_lookup(ob, h),
    {
        let mut i: usize = 0;
        while i < MAX_HANDLES
            invariant
                i <= MAX_HANDLES,
                *self == *old(self),
                forall|k: int|
                    0 <= k < i
                        ==> !spec_handle_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_handle,
                        ),
            decreases MAX_HANDLES - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) && e.guest_handle == guest_handle {
                let hh = e.host_handle;
                proof {
                    lemma_handle_lookup_from_some(*old(self), owner, guest_handle, 0, i as int);
                }
                arr_set(&mut self.entries, i, EMPTY_HANDLE_ENTRY);
                proof {
                    assert(self.wf()) by {
                        assert forall|k: int|
                            0 <= k < MAX_HANDLES && (#[trigger] self.entries@[k]).used
                            implies self.entries@[k].owner.vm.0 != 0 by {
                            assert(k != i as int);
                            assert(self.entries@[k] == old(self).entries@[k]);
                        }
                        assert forall|a: int, b: int|
                            0 <= a < MAX_HANDLES && 0 <= b < MAX_HANDLES && a != b
                                && (#[trigger] self.entries@[a]).used
                                && (#[trigger] self.entries@[b]).used
                            implies !(self.entries@[a].owner == self.entries@[b].owner
                                && self.entries@[a].guest_handle
                                    == self.entries@[b].guest_handle) by {
                            assert(a != i as int && b != i as int);
                            assert(self.entries@[a] == old(self).entries@[a]);
                            assert(self.entries@[b] == old(self).entries@[b]);
                        }
                    }
                    assert forall|k: int|
                        0 <= k < MAX_HANDLES
                        implies !spec_handle_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_handle,
                        ) by {
                        if k != i as int && self.entries@[k].used {
                            assert(self.entries@[k] == old(self).entries@[k]);
                            assert(old(self).entries@[i as int].used);
                        }
                    }
                    lemma_handle_lookup_from_none(*self, owner, guest_handle, 0);
                    assert forall|ob: OwnerKey, h: u32|
                        (ob != owner || h != guest_handle)
                        implies #[trigger] self.spec_lookup(ob, h)
                            == old(self).spec_lookup(ob, h) by {
                        lemma_handle_lookup_from_frame(*old(self), *self, ob, h, 0);
                    }
                }
                return Some(hh);
            }
            i += 1;
        }
        proof {
            lemma_handle_lookup_from_none(*self, owner, guest_handle, 0);
        }
        None
    }

    /// Clear every entry belonging to `owner`, returning how many entries were
    /// removed. Proves that after `purge_owner(owner)`:
    /// * every `lookup(owner, _)` returns `None`, and
    /// * every slot belonging to any `other != owner` is completely untouched.
    pub fn purge_owner(&mut self, owner: OwnerKey) -> (removed: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            removed <= MAX_HANDLES,
            final(self).spec_owner_empty(owner),
            forall|h: u32| (#[trigger] final(self).spec_lookup(owner, h)).is_none(),
            forall|ob: OwnerKey, h: u32|
                ob != owner
                    ==> #[trigger] final(self).spec_lookup(ob, h) == old(self).spec_lookup(ob, h),
            forall|k: int|
                0 <= k < MAX_HANDLES
                    && !(old(self).entries@[k].used && old(self).entries@[k].owner == owner)
                    ==> #[trigger] final(self).entries@[k] == old(self).entries@[k],
    {
        let mut i: usize = 0;
        let mut removed: usize = 0;
        while i < MAX_HANDLES
            invariant
                i <= MAX_HANDLES,
                removed <= i,
                self.wf(),
                forall|k: int|
                    0 <= k < i
                        ==> !((#[trigger] self.entries@[k]).used
                            && self.entries@[k].owner == owner),
                forall|k: int|
                    0 <= k < i && old(self).entries@[k].used
                        && old(self).entries@[k].owner == owner
                        ==> !(#[trigger] self.entries@[k]).used,
                forall|k: int|
                    0 <= k < MAX_HANDLES
                        && (k >= i
                            || !(old(self).entries@[k].used
                                && old(self).entries@[k].owner == owner))
                        ==> #[trigger] self.entries@[k] == old(self).entries@[k],
            decreases MAX_HANDLES - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) {
                let ghost pre = *self;
                arr_set(&mut self.entries, i, EMPTY_HANDLE_ENTRY);
                removed += 1;
                proof {
                    assert(self.wf()) by {
                        assert forall|k: int|
                            0 <= k < MAX_HANDLES && (#[trigger] self.entries@[k]).used
                            implies self.entries@[k].owner.vm.0 != 0 by {
                            assert(k != i as int);
                            assert(self.entries@[k] == pre.entries@[k]);
                        }
                        assert forall|a: int, b: int|
                            0 <= a < MAX_HANDLES && 0 <= b < MAX_HANDLES && a != b
                                && (#[trigger] self.entries@[a]).used
                                && (#[trigger] self.entries@[b]).used
                            implies !(self.entries@[a].owner == self.entries@[b].owner
                                && self.entries@[a].guest_handle
                                    == self.entries@[b].guest_handle) by {
                            assert(a != i as int && b != i as int);
                            assert(self.entries@[a] == pre.entries@[a]);
                            assert(self.entries@[b] == pre.entries@[b]);
                        }
                    }
                }
            }
            i += 1;
        }
        proof {
            assert forall|h: u32| (#[trigger] self.spec_lookup(owner, h)).is_none() by {
                lemma_handle_lookup_from_none(*self, owner, h, 0);
            }
            assert forall|ob: OwnerKey, h: u32|
                ob != owner
                implies #[trigger] self.spec_lookup(ob, h) == old(self).spec_lookup(ob, h) by {
                lemma_handle_lookup_from_frame(*old(self), *self, ob, h, 0);
            }
        }
        removed
    }

    /// Count total occupied slots in the table.
    pub fn count(&self) -> (c: usize)
        ensures
            c <= MAX_HANDLES,
    {
        let mut c: usize = 0;
        let mut i: usize = 0;
        while i < MAX_HANDLES
            invariant
                i <= MAX_HANDLES,
                c <= i,
            decreases MAX_HANDLES - i,
        {
            if self.entries[i].used {
                c += 1;
            }
            i += 1;
        }
        c
    }

    /// Count occupied slots owned by `owner`.
    pub fn count_owner(&self, owner: OwnerKey) -> (c: usize)
        ensures
            c <= MAX_HANDLES,
    {
        let mut c: usize = 0;
        let mut i: usize = 0;
        while i < MAX_HANDLES
            invariant
                i <= MAX_HANDLES,
                c <= i,
            decreases MAX_HANDLES - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) {
                c += 1;
            }
            i += 1;
        }
        c
    }
}

proof fn lemma_handle_lookup_from_none(
    m: HandleMap,
    owner: OwnerKey,
    guest_handle: u32,
    idx: int,
)
    requires
        0 <= idx <= MAX_HANDLES as int,
        forall|k: int|
            idx <= k < MAX_HANDLES
                ==> !spec_handle_slot_matches(#[trigger] m.entries@[k], owner, guest_handle),
    ensures
        m.spec_lookup_from(owner, guest_handle, idx).is_none(),
    decreases MAX_HANDLES as int - idx,
{
    if idx < MAX_HANDLES as int {
        assert(!spec_handle_slot_matches(m.entries@[idx], owner, guest_handle));
        lemma_handle_lookup_from_none(m, owner, guest_handle, idx + 1);
    }
}

proof fn lemma_handle_lookup_from_some(
    m: HandleMap,
    owner: OwnerKey,
    guest_handle: u32,
    idx: int,
    hit: int,
)
    requires
        0 <= idx <= hit < MAX_HANDLES as int,
        spec_handle_slot_matches(m.entries@[hit], owner, guest_handle),
        forall|k: int|
            idx <= k < hit
                ==> !spec_handle_slot_matches(#[trigger] m.entries@[k], owner, guest_handle),
    ensures
        m.spec_lookup_from(owner, guest_handle, idx)
            == Some((m.entries@[hit].host_handle, m.entries@[hit].class_id)),
    decreases hit - idx,
{
    if idx < hit {
        assert(!spec_handle_slot_matches(m.entries@[idx], owner, guest_handle));
        lemma_handle_lookup_from_some(m, owner, guest_handle, idx + 1, hit);
    }
}

proof fn lemma_handle_lookup_from_frame(
    m1: HandleMap,
    m2: HandleMap,
    owner: OwnerKey,
    guest_handle: u32,
    idx: int,
)
    requires
        0 <= idx <= MAX_HANDLES as int,
        forall|k: int|
            idx <= k < MAX_HANDLES
                ==> (spec_handle_slot_matches(#[trigger] m1.entries@[k], owner, guest_handle)
                    == spec_handle_slot_matches(m2.entries@[k], owner, guest_handle)
                    && (spec_handle_slot_matches(m1.entries@[k], owner, guest_handle)
                        ==> m1.entries@[k].host_handle == m2.entries@[k].host_handle
                            && m1.entries@[k].class_id == m2.entries@[k].class_id)),
    ensures
        m1.spec_lookup_from(owner, guest_handle, idx)
            == m2.spec_lookup_from(owner, guest_handle, idx),
    decreases MAX_HANDLES as int - idx,
{
    if idx < MAX_HANDLES as int {
        assert(spec_handle_slot_matches(m1.entries@[idx], owner, guest_handle)
            == spec_handle_slot_matches(m2.entries@[idx], owner, guest_handle));
        if !spec_handle_slot_matches(m1.entries@[idx], owner, guest_handle) {
            lemma_handle_lookup_from_frame(m1, m2, owner, guest_handle, idx + 1);
        }
    }
}

/// **SPEC I5 non-interference theorem**: for any `owner_a != owner_b`, any
/// modification restricted to slots owned by `owner_a` (in particular,
/// inserting for `owner_a`) never changes `lookup(owner_b, h)`.
pub proof fn lemma_no_cross_vm_lookup(
    before: HandleMap,
    after: HandleMap,
    owner_a: OwnerKey,
    owner_b: OwnerKey,
    h: u32,
)
    requires
        owner_a != owner_b,
        forall|k: int|
            0 <= k < MAX_HANDLES && (#[trigger] before.entries@[k] != after.entries@[k])
                ==> (!before.entries@[k].used || before.entries@[k].owner == owner_a)
                    && (!after.entries@[k].used || after.entries@[k].owner == owner_a),
    ensures
        after.spec_lookup(owner_b, h) == before.spec_lookup(owner_b, h),
{
    assert forall|k: int|
        0 <= k < MAX_HANDLES
        implies (spec_handle_slot_matches(#[trigger] before.entries@[k], owner_b, h)
            == spec_handle_slot_matches(after.entries@[k], owner_b, h)
            && (spec_handle_slot_matches(before.entries@[k], owner_b, h)
                ==> before.entries@[k].host_handle == after.entries@[k].host_handle
                    && before.entries@[k].class_id == after.entries@[k].class_id)) by {
        if before.entries@[k] != after.entries@[k] {
            assert(!spec_handle_slot_matches(before.entries@[k], owner_b, h));
            assert(!spec_handle_slot_matches(after.entries@[k], owner_b, h));
        }
    }
    lemma_handle_lookup_from_frame(before, after, owner_b, h, 0);
}

/// **SPEC I5 stale-generation corollary**: reusing the same `VmId` with a new
/// [`Generation`] produces a distinct [`OwnerKey`], so insertions for the new
/// incarnation can never satisfy a stale generation's lookup.
pub proof fn lemma_stale_generation_isolated(
    before: HandleMap,
    after: HandleMap,
    vm: VmId,
    gen_old: Generation,
    gen_new: Generation,
    h: u32,
)
    requires
        gen_old != gen_new,
        forall|k: int|
            0 <= k < MAX_HANDLES && (#[trigger] before.entries@[k] != after.entries@[k])
                ==> (!before.entries@[k].used
                    || before.entries@[k].owner == OwnerKey { vm, generation: gen_new })
                    && (!after.entries@[k].used
                        || after.entries@[k].owner == OwnerKey { vm, generation: gen_new }),
    ensures
        after.spec_lookup(OwnerKey { vm, generation: gen_old }, h)
            == before.spec_lookup(OwnerKey { vm, generation: gen_old }, h),
{
    let owner_new = OwnerKey { vm, generation: gen_new };
    let owner_old = OwnerKey { vm, generation: gen_old };
    assert(owner_new != owner_old);
    lemma_no_cross_vm_lookup(before, after, owner_new, owner_old, h);
}

// ---------------------------------------------------------------------------
// TokenMap: (OwnerKey, guest_token) -> host_token
// ---------------------------------------------------------------------------

/// One slot in [`TokenMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenEntry {
    /// True iff this slot holds an active doorbell token mapping.
    pub used: bool,
    /// Owning `(VmId, Generation)` key.
    pub owner: OwnerKey,
    /// Guest-visible work-submit token written to trapped doorbell `0xBB0090`.
    pub guest_token: u32,
    /// Real GSP-RM work-submit token written to the physical doorbell.
    pub host_token: u32,
}

/// Empty (unoccupied) [`TokenEntry`].
pub const EMPTY_TOKEN_ENTRY: TokenEntry = TokenEntry {
    used: false,
    owner: ZERO_OWNER,
    guest_token: 0,
    host_token: 0,
};

/// Spec: slot `e` is occupied and matches BOTH `owner` and `guest_token`.
pub open spec fn spec_token_slot_matches(
    e: TokenEntry,
    owner: OwnerKey,
    guest_token: u32,
) -> bool {
    e.used && e.owner == owner && e.guest_token == guest_token
}

/// Fixed-capacity doorbell token translation table keyed by `(OwnerKey, guest_token)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenMap {
    /// Fixed-capacity slot array (public for Verus open specs).
    pub entries: [TokenEntry; MAX_TOKENS],
}

impl TokenMap {
    /// Spec view of slot `i`.
    pub open spec fn entry_at(&self, i: int) -> TokenEntry {
        self.entries@[i]
    }

    /// Structural well-formedness invariant:
    /// 1. Every occupied slot has a valid non-zero VM (`owner.vm.0 != 0`).
    /// 2. No two distinct occupied slots share the same `(owner, guest_token)`.
    pub open spec fn wf(&self) -> bool {
        (forall|i: int|
            0 <= i < MAX_TOKENS ==> (#[trigger] self.entries@[i]).used
                ==> self.entries@[i].owner.vm.0 != 0)
            && (forall|i: int, j: int|
                0 <= i < MAX_TOKENS && 0 <= j < MAX_TOKENS && i != j
                    && (#[trigger] self.entries@[i]).used
                    && (#[trigger] self.entries@[j]).used
                    ==> !(self.entries@[i].owner == self.entries@[j].owner
                        && self.entries@[i].guest_token == self.entries@[j].guest_token))
    }

    /// Recursive spec lookup from slot `idx` onward.
    pub open spec fn spec_lookup_from(
        &self,
        owner: OwnerKey,
        guest_token: u32,
        idx: int,
    ) -> Option<u32>
        decreases MAX_TOKENS as int - idx,
    {
        if idx < 0 || idx >= MAX_TOKENS as int {
            None
        } else {
            let e = self.entries@[idx];
            if spec_token_slot_matches(e, owner, guest_token) {
                Some(e.host_token)
            } else {
                self.spec_lookup_from(owner, guest_token, idx + 1)
            }
        }
    }

    /// Exact spec lookup of `(owner, guest_token)`.
    pub open spec fn spec_lookup(&self, owner: OwnerKey, guest_token: u32) -> Option<u32> {
        self.spec_lookup_from(owner, guest_token, 0)
    }

    /// Spec: no occupied slot in the table belongs to `owner`.
    pub open spec fn spec_owner_empty(&self, owner: OwnerKey) -> bool {
        forall|k: int|
            0 <= k < MAX_TOKENS ==> !((#[trigger] self.entries@[k]).used
                && self.entries@[k].owner == owner)
    }

    /// Spec: no occupied slot in the table maps to `host_token`.
    pub open spec fn spec_host_token_absent(&self, host_token: u32) -> bool {
        forall|k: int|
            0 <= k < MAX_TOKENS ==> !((#[trigger] self.entries@[k]).used
                && self.entries@[k].host_token == host_token)
    }

    /// Construct an empty [`TokenMap`].
    pub fn new() -> (m: Self)
        ensures
            m.wf(),
            forall|k: int| 0 <= k < MAX_TOKENS ==> !(#[trigger] m.entries@[k]).used,
            forall|o: OwnerKey, t: u32| (#[trigger] m.spec_lookup(o, t)).is_none(),
    {
        let m = Self {
            entries: [EMPTY_TOKEN_ENTRY; MAX_TOKENS],
        };
        proof {
            assert forall|o: OwnerKey, t: u32| (#[trigger] m.spec_lookup(o, t)).is_none() by {
                lemma_token_lookup_from_none(m, o, t, 0);
            }
        }
        m
    }

    /// Look up `(owner, guest_token)`, returning `Some(host_token)` only if an
    /// occupied slot matches **both** `owner` and `guest_token`.
    pub fn lookup(&self, owner: OwnerKey, guest_token: u32) -> (r: Option<u32>)
        ensures
            r == self.spec_lookup(owner, guest_token),
            match r {
                Some(ht) => exists|k: int|
                    0 <= k < MAX_TOKENS
                        && spec_token_slot_matches(self.entries@[k], owner, guest_token)
                        && self.entries@[k].host_token == ht,
                None => forall|k: int|
                    0 <= k < MAX_TOKENS
                        ==> !spec_token_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_token,
                        ),
            },
    {
        let mut i: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                forall|k: int|
                    0 <= k < i
                        ==> !spec_token_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_token,
                        ),
            decreases MAX_TOKENS - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) && e.guest_token == guest_token {
                proof {
                    lemma_token_lookup_from_some(*self, owner, guest_token, 0, i as int);
                }
                return Some(e.host_token);
            }
            i += 1;
        }
        proof {
            lemma_token_lookup_from_none(*self, owner, guest_token, 0);
        }
        None
    }

    /// Insert `(owner, guest_token) -> host_token`.
    ///
    /// # Errors
    /// * [`MapError::InvalidOwner`] if `owner.vm.0 == 0`.
    /// * [`MapError::Duplicate`] if `(owner, guest_token)` is already present.
    /// * [`MapError::Full`] if all `MAX_TOKENS` slots are occupied.
    #[verifier::loop_isolation(false)]
    pub fn insert(
        &mut self,
        owner: OwnerKey,
        guest_token: u32,
        host_token: u32,
    ) -> (r: Result<(), MapError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            owner.vm.0 == 0 ==> r == Err(MapError::InvalidOwner),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> final(self).spec_lookup(owner, guest_token) == Some(host_token),
            forall|ob: OwnerKey, t: u32|
                (ob != owner || t != guest_token)
                    ==> #[trigger] final(self).spec_lookup(ob, t) == old(self).spec_lookup(ob, t),
    {
        if !owner_valid(owner) {
            return Err(MapError::InvalidOwner);
        }
        let mut first_free: Option<usize> = None;
        let mut i: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                *self == *old(self),
                forall|k: int|
                    0 <= k < i
                        ==> !spec_token_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_token,
                        ),
                match first_free {
                    None => forall|k: int| 0 <= k < i ==> (#[trigger] self.entries@[k]).used,
                    Some(s) => s < i && !self.entries@[s as int].used,
                },
            decreases MAX_TOKENS - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) && e.guest_token == guest_token {
                return Err(MapError::Duplicate);
            }
            if !e.used && first_free.is_none() {
                first_free = Some(i);
            }
            i += 1;
        }

        let slot = match first_free {
            Some(s) => s,
            None => return Err(MapError::Full),
        };

        let new_entry = TokenEntry {
            used: true,
            owner,
            guest_token,
            host_token,
        };
        arr_set(&mut self.entries, slot, new_entry);

        proof {
            assert(self.wf()) by {
                assert forall|k: int|
                    0 <= k < MAX_TOKENS && (#[trigger] self.entries@[k]).used
                    implies self.entries@[k].owner.vm.0 != 0 by {
                    if k == slot as int {
                        assert(self.entries@[k] == new_entry);
                    } else {
                        assert(self.entries@[k] == old(self).entries@[k]);
                    }
                }
                assert forall|a: int, b: int|
                    0 <= a < MAX_TOKENS && 0 <= b < MAX_TOKENS && a != b
                        && (#[trigger] self.entries@[a]).used
                        && (#[trigger] self.entries@[b]).used
                    implies !(self.entries@[a].owner == self.entries@[b].owner
                        && self.entries@[a].guest_token == self.entries@[b].guest_token) by {
                    if a == slot as int {
                        assert(self.entries@[b] == old(self).entries@[b]);
                        assert(!spec_token_slot_matches(
                            old(self).entries@[b],
                            owner,
                            guest_token,
                        ));
                    } else if b == slot as int {
                        assert(self.entries@[a] == old(self).entries@[a]);
                        assert(!spec_token_slot_matches(
                            old(self).entries@[a],
                            owner,
                            guest_token,
                        ));
                    } else {
                        assert(self.entries@[a] == old(self).entries@[a]);
                        assert(self.entries@[b] == old(self).entries@[b]);
                    }
                }
            }
            lemma_token_lookup_from_some(*self, owner, guest_token, 0, slot as int);
            assert forall|ob: OwnerKey, t: u32|
                (ob != owner || t != guest_token)
                implies #[trigger] self.spec_lookup(ob, t) == old(self).spec_lookup(ob, t) by {
                lemma_token_lookup_from_frame(*old(self), *self, ob, t, 0);
            }
        }
        Ok(())
    }

    /// Remove `(owner, guest_token)`, returning its `host_token` if present.
    #[verifier::loop_isolation(false)]
    pub fn remove(&mut self, owner: OwnerKey, guest_token: u32) -> (r: Option<u32>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r == old(self).spec_lookup(owner, guest_token),
            final(self).spec_lookup(owner, guest_token).is_none(),
            forall|ob: OwnerKey, t: u32|
                (ob != owner || t != guest_token)
                    ==> #[trigger] final(self).spec_lookup(ob, t) == old(self).spec_lookup(ob, t),
    {
        let mut i: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                *self == *old(self),
                forall|k: int|
                    0 <= k < i
                        ==> !spec_token_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_token,
                        ),
            decreases MAX_TOKENS - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) && e.guest_token == guest_token {
                let ht = e.host_token;
                proof {
                    lemma_token_lookup_from_some(*old(self), owner, guest_token, 0, i as int);
                }
                arr_set(&mut self.entries, i, EMPTY_TOKEN_ENTRY);
                proof {
                    assert(self.wf()) by {
                        assert forall|k: int|
                            0 <= k < MAX_TOKENS && (#[trigger] self.entries@[k]).used
                            implies self.entries@[k].owner.vm.0 != 0 by {
                            assert(k != i as int);
                            assert(self.entries@[k] == old(self).entries@[k]);
                        }
                        assert forall|a: int, b: int|
                            0 <= a < MAX_TOKENS && 0 <= b < MAX_TOKENS && a != b
                                && (#[trigger] self.entries@[a]).used
                                && (#[trigger] self.entries@[b]).used
                            implies !(self.entries@[a].owner == self.entries@[b].owner
                                && self.entries@[a].guest_token
                                    == self.entries@[b].guest_token) by {
                            assert(a != i as int && b != i as int);
                            assert(self.entries@[a] == old(self).entries@[a]);
                            assert(self.entries@[b] == old(self).entries@[b]);
                        }
                    }
                    assert forall|k: int|
                        0 <= k < MAX_TOKENS
                        implies !spec_token_slot_matches(
                            #[trigger] self.entries@[k],
                            owner,
                            guest_token,
                        ) by {
                        if k != i as int && self.entries@[k].used {
                            assert(self.entries@[k] == old(self).entries@[k]);
                            assert(old(self).entries@[i as int].used);
                        }
                    }
                    lemma_token_lookup_from_none(*self, owner, guest_token, 0);
                    assert forall|ob: OwnerKey, t: u32|
                        (ob != owner || t != guest_token)
                        implies #[trigger] self.spec_lookup(ob, t)
                            == old(self).spec_lookup(ob, t) by {
                        lemma_token_lookup_from_frame(*old(self), *self, ob, t, 0);
                    }
                }
                return Some(ht);
            }
            i += 1;
        }
        proof {
            lemma_token_lookup_from_none(*self, owner, guest_token, 0);
        }
        None
    }

    /// Clear every token belonging to `owner`, leaving all other owners untouched.
    pub fn purge_owner(&mut self, owner: OwnerKey) -> (removed: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            removed <= MAX_TOKENS,
            final(self).spec_owner_empty(owner),
            forall|t: u32| (#[trigger] final(self).spec_lookup(owner, t)).is_none(),
            forall|ob: OwnerKey, t: u32|
                ob != owner
                    ==> #[trigger] final(self).spec_lookup(ob, t) == old(self).spec_lookup(ob, t),
            forall|k: int|
                0 <= k < MAX_TOKENS
                    && !(old(self).entries@[k].used && old(self).entries@[k].owner == owner)
                    ==> #[trigger] final(self).entries@[k] == old(self).entries@[k],
    {
        let mut i: usize = 0;
        let mut removed: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                removed <= i,
                self.wf(),
                forall|k: int|
                    0 <= k < i
                        ==> !((#[trigger] self.entries@[k]).used
                            && self.entries@[k].owner == owner),
                forall|k: int|
                    0 <= k < i && old(self).entries@[k].used
                        && old(self).entries@[k].owner == owner
                        ==> !(#[trigger] self.entries@[k]).used,
                forall|k: int|
                    0 <= k < MAX_TOKENS
                        && (k >= i
                            || !(old(self).entries@[k].used
                                && old(self).entries@[k].owner == owner))
                        ==> #[trigger] self.entries@[k] == old(self).entries@[k],
            decreases MAX_TOKENS - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) {
                let ghost pre = *self;
                arr_set(&mut self.entries, i, EMPTY_TOKEN_ENTRY);
                removed += 1;
                proof {
                    assert(self.wf()) by {
                        assert forall|k: int|
                            0 <= k < MAX_TOKENS && (#[trigger] self.entries@[k]).used
                            implies self.entries@[k].owner.vm.0 != 0 by {
                            assert(k != i as int);
                            assert(self.entries@[k] == pre.entries@[k]);
                        }
                        assert forall|a: int, b: int|
                            0 <= a < MAX_TOKENS && 0 <= b < MAX_TOKENS && a != b
                                && (#[trigger] self.entries@[a]).used
                                && (#[trigger] self.entries@[b]).used
                            implies !(self.entries@[a].owner == self.entries@[b].owner
                                && self.entries@[a].guest_token
                                    == self.entries@[b].guest_token) by {
                            assert(a != i as int && b != i as int);
                            assert(self.entries@[a] == pre.entries@[a]);
                            assert(self.entries@[b] == pre.entries@[b]);
                        }
                    }
                }
            }
            i += 1;
        }
        proof {
            assert forall|t: u32| (#[trigger] self.spec_lookup(owner, t)).is_none() by {
                lemma_token_lookup_from_none(*self, owner, t, 0);
            }
            assert forall|ob: OwnerKey, t: u32|
                ob != owner
                implies #[trigger] self.spec_lookup(ob, t) == old(self).spec_lookup(ob, t) by {
                lemma_token_lookup_from_frame(*old(self), *self, ob, t, 0);
            }
        }
        removed
    }

    /// Clear every entry across all owners whose `host_token == host_token`,
    /// returning how many aliases were purged.
    ///
    /// Proves that after `remove_by_host(host_token)`:
    /// * no occupied slot maps to `host_token` (`spec_host_token_absent`),
    /// * no `(owner, guest_token)` lookup can return `Some(host_token)`, and
    /// * every slot mapping to a different host token is completely untouched.
    pub fn remove_by_host(&mut self, host_token: u32) -> (removed: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            removed <= MAX_TOKENS,
            final(self).spec_host_token_absent(host_token),
            forall|o: OwnerKey, t: u32|
                #[trigger] final(self).spec_lookup(o, t) != Some(host_token),
            forall|k: int|
                0 <= k < MAX_TOKENS
                    && !(old(self).entries@[k].used
                        && old(self).entries@[k].host_token == host_token)
                    ==> #[trigger] final(self).entries@[k] == old(self).entries@[k],
            forall|o: OwnerKey, t: u32|
                old(self).spec_lookup(o, t) != Some(host_token)
                    ==> #[trigger] final(self).spec_lookup(o, t) == old(self).spec_lookup(o, t),
    {
        let mut i: usize = 0;
        let mut removed: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                removed <= i,
                self.wf(),
                forall|k: int|
                    0 <= k < i
                        ==> !((#[trigger] self.entries@[k]).used
                            && self.entries@[k].host_token == host_token),
                forall|k: int|
                    0 <= k < i && old(self).entries@[k].used
                        && old(self).entries@[k].host_token == host_token
                        ==> !(#[trigger] self.entries@[k]).used,
                forall|k: int|
                    0 <= k < MAX_TOKENS
                        && (k >= i
                            || !(old(self).entries@[k].used
                                && old(self).entries@[k].host_token == host_token))
                        ==> #[trigger] self.entries@[k] == old(self).entries@[k],
            decreases MAX_TOKENS - i,
        {
            let e = self.entries[i];
            if e.used && e.host_token == host_token {
                let ghost pre = *self;
                arr_set(&mut self.entries, i, EMPTY_TOKEN_ENTRY);
                removed += 1;
                proof {
                    assert(self.wf()) by {
                        assert forall|k: int|
                            0 <= k < MAX_TOKENS && (#[trigger] self.entries@[k]).used
                            implies self.entries@[k].owner.vm.0 != 0 by {
                            assert(k != i as int);
                            assert(self.entries@[k] == pre.entries@[k]);
                        }
                        assert forall|a: int, b: int|
                            0 <= a < MAX_TOKENS && 0 <= b < MAX_TOKENS && a != b
                                && (#[trigger] self.entries@[a]).used
                                && (#[trigger] self.entries@[b]).used
                            implies !(self.entries@[a].owner == self.entries@[b].owner
                                && self.entries@[a].guest_token
                                    == self.entries@[b].guest_token) by {
                            assert(a != i as int && b != i as int);
                            assert(self.entries@[a] == pre.entries@[a]);
                            assert(self.entries@[b] == pre.entries@[b]);
                        }
                    }
                }
            }
            i += 1;
        }
        proof {
            assert forall|o: OwnerKey, t: u32|
                #[trigger] self.spec_lookup(o, t) != Some(host_token) by {
                lemma_token_lookup_from_no_host(*self, o, t, host_token, 0);
            }
            assert forall|o: OwnerKey, t: u32|
                old(self).spec_lookup(o, t) != Some(host_token)
                implies #[trigger] self.spec_lookup(o, t) == old(self).spec_lookup(o, t) by {
                assert forall|k: int|
                    0 <= k < MAX_TOKENS
                    implies (spec_token_slot_matches(#[trigger] old(self).entries@[k], o, t)
                        == spec_token_slot_matches(self.entries@[k], o, t)
                        && (spec_token_slot_matches(old(self).entries@[k], o, t)
                            ==> old(self).entries@[k].host_token
                                == self.entries@[k].host_token)) by {
                    if spec_token_slot_matches(old(self).entries@[k], o, t) {
                        // By wf, k is the unique slot matching (o, t), so old.spec_lookup(o, t) == Some(old[k].host_token).
                        assert forall|j: int| 0 <= j < k implies
                            !spec_token_slot_matches(#[trigger] old(self).entries@[j], o, t) by {
                            if spec_token_slot_matches(old(self).entries@[j], o, t) {
                                assert(j != k);
                            }
                        }
                        lemma_token_lookup_from_some(*old(self), o, t, 0, k);
                        assert(old(self).entries@[k].host_token != host_token);
                        assert(self.entries@[k] == old(self).entries@[k]);
                    } else {
                        if self.entries@[k].used {
                            assert(self.entries@[k] == old(self).entries@[k]);
                        }
                    }
                }
                lemma_token_lookup_from_frame(*old(self), *self, o, t, 0);
            }
        }
        removed
    }

    /// Count total occupied token slots.
    pub fn count(&self) -> (c: usize)
        ensures
            c <= MAX_TOKENS,
    {
        let mut c: usize = 0;
        let mut i: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                c <= i,
            decreases MAX_TOKENS - i,
        {
            if self.entries[i].used {
                c += 1;
            }
            i += 1;
        }
        c
    }

    /// Count occupied token slots owned by `owner`.
    pub fn count_owner(&self, owner: OwnerKey) -> (c: usize)
        ensures
            c <= MAX_TOKENS,
    {
        let mut c: usize = 0;
        let mut i: usize = 0;
        while i < MAX_TOKENS
            invariant
                i <= MAX_TOKENS,
                c <= i,
            decreases MAX_TOKENS - i,
        {
            let e = self.entries[i];
            if e.used && owner_eq(e.owner, owner) {
                c += 1;
            }
            i += 1;
        }
        c
    }
}

proof fn lemma_token_lookup_from_none(
    m: TokenMap,
    owner: OwnerKey,
    guest_token: u32,
    idx: int,
)
    requires
        0 <= idx <= MAX_TOKENS as int,
        forall|k: int|
            idx <= k < MAX_TOKENS
                ==> !spec_token_slot_matches(#[trigger] m.entries@[k], owner, guest_token),
    ensures
        m.spec_lookup_from(owner, guest_token, idx).is_none(),
    decreases MAX_TOKENS as int - idx,
{
    if idx < MAX_TOKENS as int {
        assert(!spec_token_slot_matches(m.entries@[idx], owner, guest_token));
        lemma_token_lookup_from_none(m, owner, guest_token, idx + 1);
    }
}

proof fn lemma_token_lookup_from_some(
    m: TokenMap,
    owner: OwnerKey,
    guest_token: u32,
    idx: int,
    hit: int,
)
    requires
        0 <= idx <= hit < MAX_TOKENS as int,
        spec_token_slot_matches(m.entries@[hit], owner, guest_token),
        forall|k: int|
            idx <= k < hit
                ==> !spec_token_slot_matches(#[trigger] m.entries@[k], owner, guest_token),
    ensures
        m.spec_lookup_from(owner, guest_token, idx) == Some(m.entries@[hit].host_token),
    decreases hit - idx,
{
    if idx < hit {
        assert(!spec_token_slot_matches(m.entries@[idx], owner, guest_token));
        lemma_token_lookup_from_some(m, owner, guest_token, idx + 1, hit);
    }
}

proof fn lemma_token_lookup_from_frame(
    m1: TokenMap,
    m2: TokenMap,
    owner: OwnerKey,
    guest_token: u32,
    idx: int,
)
    requires
        0 <= idx <= MAX_TOKENS as int,
        forall|k: int|
            idx <= k < MAX_TOKENS
                ==> (spec_token_slot_matches(#[trigger] m1.entries@[k], owner, guest_token)
                    == spec_token_slot_matches(m2.entries@[k], owner, guest_token)
                    && (spec_token_slot_matches(m1.entries@[k], owner, guest_token)
                        ==> m1.entries@[k].host_token == m2.entries@[k].host_token)),
    ensures
        m1.spec_lookup_from(owner, guest_token, idx)
            == m2.spec_lookup_from(owner, guest_token, idx),
    decreases MAX_TOKENS as int - idx,
{
    if idx < MAX_TOKENS as int {
        assert(spec_token_slot_matches(m1.entries@[idx], owner, guest_token)
            == spec_token_slot_matches(m2.entries@[idx], owner, guest_token));
        if !spec_token_slot_matches(m1.entries@[idx], owner, guest_token) {
            lemma_token_lookup_from_frame(m1, m2, owner, guest_token, idx + 1);
        }
    }
}

proof fn lemma_token_lookup_from_no_host(
    m: TokenMap,
    owner: OwnerKey,
    guest_token: u32,
    host_token: u32,
    idx: int,
)
    requires
        0 <= idx <= MAX_TOKENS as int,
        forall|k: int|
            idx <= k < MAX_TOKENS
                ==> !((#[trigger] m.entries@[k]).used
                    && m.entries@[k].host_token == host_token),
    ensures
        m.spec_lookup_from(owner, guest_token, idx) != Some(host_token),
    decreases MAX_TOKENS as int - idx,
{
    if idx < MAX_TOKENS as int {
        let e = m.entries@[idx];
        if spec_token_slot_matches(e, owner, guest_token) {
            assert(e.used);
            assert(e.host_token != host_token);
        } else {
            lemma_token_lookup_from_no_host(m, owner, guest_token, host_token, idx + 1);
        }
    }
}

/// **SPEC I5 doorbell token non-interference**: for any `owner_a != owner_b`,
/// modifying slots owned by `owner_a` never changes `lookup(owner_b, t)`.
pub proof fn lemma_token_no_cross_vm_lookup(
    before: TokenMap,
    after: TokenMap,
    owner_a: OwnerKey,
    owner_b: OwnerKey,
    t: u32,
)
    requires
        owner_a != owner_b,
        forall|k: int|
            0 <= k < MAX_TOKENS && (#[trigger] before.entries@[k] != after.entries@[k])
                ==> (!before.entries@[k].used || before.entries@[k].owner == owner_a)
                    && (!after.entries@[k].used || after.entries@[k].owner == owner_a),
    ensures
        after.spec_lookup(owner_b, t) == before.spec_lookup(owner_b, t),
{
    assert forall|k: int|
        0 <= k < MAX_TOKENS
        implies (spec_token_slot_matches(#[trigger] before.entries@[k], owner_b, t)
            == spec_token_slot_matches(after.entries@[k], owner_b, t)
            && (spec_token_slot_matches(before.entries@[k], owner_b, t)
                ==> before.entries@[k].host_token == after.entries@[k].host_token)) by {
        if before.entries@[k] != after.entries@[k] {
            assert(!spec_token_slot_matches(before.entries@[k], owner_b, t));
            assert(!spec_token_slot_matches(after.entries@[k], owner_b, t));
        }
    }
    lemma_token_lookup_from_frame(before, after, owner_b, t, 0);
}

/// **SPEC I5 stale-generation corollary** for [`TokenMap`].
pub proof fn lemma_token_stale_generation_isolated(
    before: TokenMap,
    after: TokenMap,
    vm: VmId,
    gen_old: Generation,
    gen_new: Generation,
    t: u32,
)
    requires
        gen_old != gen_new,
        forall|k: int|
            0 <= k < MAX_TOKENS && (#[trigger] before.entries@[k] != after.entries@[k])
                ==> (!before.entries@[k].used
                    || before.entries@[k].owner == OwnerKey { vm, generation: gen_new })
                    && (!after.entries@[k].used
                        || after.entries@[k].owner == OwnerKey { vm, generation: gen_new }),
    ensures
        after.spec_lookup(OwnerKey { vm, generation: gen_old }, t)
            == before.spec_lookup(OwnerKey { vm, generation: gen_old }, t),
{
    let owner_new = OwnerKey { vm, generation: gen_new };
    let owner_old = OwnerKey { vm, generation: gen_old };
    assert(owner_new != owner_old);
    lemma_token_no_cross_vm_lookup(before, after, owner_new, owner_old, t);
}

} // verus!

impl Default for HandleMap {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for TokenMap {
    fn default() -> Self {
        Self::new()
    }
}
