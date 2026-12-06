//! Both GA102 channel execution backends behind [`ChannelBackend`].
//!
//! * **Flavor 1 — [`ForwardBackend`]**: direct RM-forwarded guest channels
//!   (`0xc56f` / `0xc7c0` / `0xc7b5` / `PROMOTE_CTX` / `BIND` / `SCHEDULE`)
//!   keyed by [`OwnerKey`], translating guest channel handles and doorbell
//!   tokens to host work-submit tokens.
//! * **Flavor 2 — [`VerbatimBackend`]**: host-built `USER + DENY_PHYS_CE`
//!   verbatim lanes with mandatory RAMFC privilege readback (SPEC I3 / V7),
//!   F9 pipelined bursts (`VPIPE_MAX = 4` in flight with round-robin tail
//!   slots), wrap-safe semaphore retirement checks, and the completion trust
//!   gate requiring `host_get == host_put` before dropping the VAS hold on the
//!   final burst.
//! * [`ga10x_userd_offset`]: GA10x USERD block locator implementing the
//!   Inventory C §2 bit-23 rule.

use vgpu_core::range::range_ok;
use vgpu_core::types::{OwnerKey, slice_ok};

use crate::traits::{
    BackendChannelId, BackendFlavor, ChannelBackend, ChannelCreateReq, GpfifoEntry, HwError,
};

/// Maximum number of F9 pipelined bursts in flight per verbatim lane.
pub const VPIPE_MAX: usize = 4;

/// Byte offset of `GP_GET` inside a GA10x USERD control block.
pub const USERD_GP_GET_OFF: u64 = 0x88;
/// Byte offset of `GP_PUT` inside a GA10x USERD control block.
pub const USERD_GP_PUT_OFF: u64 = 0x8c;
/// Size of one GA10x USERD control block (512 bytes).
pub const USERD_BLOCK_BYTES: u64 = 0x200;

/// Alloc flags bit 23: set on kernel/CeUtils channels that index USERD by
/// `(page, idx)` instead of block 0 (Inventory C §2).
const USERD_FLAG_KERNEL_INDEXED: u32 = 1 << 23;
/// Size of a 4 KiB USERD page stride.
const USERD_PAGE_STRIDE: u64 = 0x1000;

/// Compute the GA10x USERD byte offset inside the guest USERD allocation using
/// the Inventory C §2 bit-23 rule.
///
/// * User channels (`alloc_flags` bit 23 clear): block 0 at `userd_base_off`.
/// * Kernel/CeUtils channels (bit 23 set):
///   `userd_base_off + ((flags >> 12) & 0x1ff) * 0x1000 + ((flags >> 8) & 7) * 0x200`.
///
/// Returns `None` on 64-bit arithmetic overflow.
#[must_use]
pub fn ga10x_userd_offset(alloc_flags: u32, userd_base_off: u64) -> Option<u64> {
    if (alloc_flags & USERD_FLAG_KERNEL_INDEXED) == 0 {
        return Some(userd_base_off);
    }
    let idx = u64::from(alloc_flags.wrapping_shr(8) & 0x7);
    let page = u64::from(alloc_flags.wrapping_shr(12) & 0x1ff);
    let page_off = page.checked_mul(USERD_PAGE_STRIDE)?;
    let idx_off = idx.checked_mul(USERD_BLOCK_BYTES)?;
    let rel = page_off.checked_add(idx_off)?;
    userd_base_off.checked_add(rel)
}

/// Wrap-safe 32-bit serial comparison equivalent to
/// `(sem.wrapping_sub(seq) as i32) >= 0`.
#[must_use]
pub fn sem_reached(sem: u32, seq: u32) -> bool {
    sem.wrapping_sub(seq) < 0x8000_0000
}

fn validate_create_req(req: &ChannelCreateReq) -> Result<(), HwError> {
    if req.owner.vm.0 == 0 || !slice_ok(req.slice) || req.gpfifo_entries == 0 {
        return Err(HwError::InvalidParam);
    }
    if !range_ok(req.guest_userd_slice_off, USERD_BLOCK_BYTES, req.slice.size) {
        return Err(HwError::InvalidParam);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Flavor 1: Direct RM-forwarded channels
// ---------------------------------------------------------------------------

/// Low-level GSP-RM / simulator operations used by [`ForwardBackend`].
pub trait ForwardHostOps {
    /// Allocate a host channel on GSP-RM for `req`, returning its host RM handle.
    fn alloc_channel(&mut self, req: &ChannelCreateReq) -> Result<u32, HwError>;

    /// Run `GPU_PROMOTE_CTX` on the newly allocated host channel (GR channels).
    fn promote_ctx(&mut self, host_chan_handle: u32, req: &ChannelCreateReq)
        -> Result<(), HwError>;

    /// Bind and schedule the host channel, returning its host work-submit token.
    fn bind_and_schedule(&mut self, host_chan_handle: u32, is_gr: bool) -> Result<u32, HwError>;

    /// Ring the host GPU doorbell (`0xBB0090`) with `host_token`.
    fn ring_host_doorbell(&mut self, host_token: u32, guest_gp_put: u32) -> Result<(), HwError>;

    /// Poll for completed work on `host_chan_handle`, returning retired `guest_gp_put`.
    fn poll_host_completion(&mut self, host_chan_handle: u32) -> Result<Option<u32>, HwError>;

    /// Preempt and free `host_chan_handle`.
    ///
    /// Returns `Ok(true)` only when preemption and destruction are confirmed;
    /// `Ok(false)` or `Err(_)` requires quarantining the VM's slice.
    fn preempt_and_free(&mut self, host_chan_handle: u32) -> Result<bool, HwError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ForwardChannelEntry {
    owner: OwnerKey,
    guest_chan_handle: u32,
    host_chan_handle: u32,
    host_token: u32,
    last_gp_put: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForwardSlot {
    Empty,
    Active(ForwardChannelEntry),
    Quarantined {
        owner: OwnerKey,
        host_chan_handle: u32,
    },
}

/// Flavor 1 execution backend: direct RM-forwarded guest channels.
#[derive(Debug)]
pub struct ForwardBackend<const MAX_CH: usize, S: ForwardHostOps> {
    ops: S,
    slots: [ForwardSlot; MAX_CH],
}

impl<const MAX_CH: usize, S: ForwardHostOps> ForwardBackend<MAX_CH, S> {
    /// Create a new Flavor 1 backend wrapping `ops`.
    #[must_use]
    pub fn new(ops: S) -> Self {
        Self { ops, slots: [ForwardSlot::Empty; MAX_CH] }
    }

    /// Borrow the underlying host operations implementation.
    #[must_use]
    pub fn ops(&self) -> &S {
        &self.ops
    }

    /// Mutably borrow the underlying host operations implementation.
    pub fn ops_mut(&mut self) -> &mut S {
        &mut self.ops
    }

    /// Look up the host work-submit token for `(owner, guest_chan_handle)`.
    #[must_use]
    pub fn lookup_host_token(&self, owner: OwnerKey, guest_chan_handle: u32) -> Option<u32> {
        for slot in &self.slots {
            let ForwardSlot::Active(entry) = slot else {
                continue;
            };
            if entry.owner == owner && entry.guest_chan_handle == guest_chan_handle {
                return Some(entry.host_token);
            }
        }
        None
    }

    /// Count active channels currently tracked by this backend.
    #[must_use]
    pub fn active_channels(&self) -> usize {
        let mut count: usize = 0;
        for slot in &self.slots {
            if matches!(slot, ForwardSlot::Active(_)) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Count quarantined channels retained due to unconfirmed preemption/cleanup.
    #[must_use]
    pub fn quarantined_channels(&self) -> usize {
        let mut count: usize = 0;
        for slot in &self.slots {
            if matches!(slot, ForwardSlot::Quarantined { .. }) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    fn find_free_slot(&self) -> Option<usize> {
        for (idx, slot) in self.slots.iter().enumerate() {
            if matches!(slot, ForwardSlot::Empty) {
                return Some(idx);
            }
        }
        None
    }

    fn checked_entry_mut(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<&mut ForwardChannelEntry, HwError> {
        let idx = usize::from(chan.slot);
        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(HwError::InvalidParam);
        };
        match slot {
            ForwardSlot::Active(entry) => {
                if entry.owner != owner || entry.host_token != chan.host_token {
                    return Err(HwError::StaleOwner);
                }
                Ok(entry)
            }
            ForwardSlot::Quarantined { owner: q_owner, .. } => {
                if *q_owner == owner {
                    Err(HwError::QuarantineRequired)
                } else {
                    Err(HwError::StaleOwner)
                }
            }
            ForwardSlot::Empty => Err(HwError::StaleOwner),
        }
    }
}

impl<const MAX_CH: usize, S: ForwardHostOps> ChannelBackend for ForwardBackend<MAX_CH, S> {
    fn flavor(&self) -> BackendFlavor {
        BackendFlavor::Forward
    }

    fn create_channel(&mut self, req: &ChannelCreateReq) -> Result<BackendChannelId, HwError> {
        validate_create_req(req)?;
        let Some(idx) = self.find_free_slot() else {
            return Err(HwError::BufferTooSmall);
        };
        let Ok(slot_u16) = u16::try_from(idx) else {
            return Err(HwError::BufferTooSmall);
        };

        let host_chan_handle = self.ops.alloc_channel(req)?;
        let promote_res = if req.is_gr {
            self.ops.promote_ctx(host_chan_handle, req)
        } else {
            Ok(())
        };
        if let Err(err) = promote_res {
            let confirmed = matches!(self.ops.preempt_and_free(host_chan_handle), Ok(true));
            if !confirmed {
                if let Some(slot) = self.slots.get_mut(idx) {
                    *slot = ForwardSlot::Quarantined {
                        owner: req.owner,
                        host_chan_handle,
                    };
                }
                return Err(HwError::QuarantineRequired);
            }
            return Err(err);
        }
        let host_token = match self.ops.bind_and_schedule(host_chan_handle, req.is_gr) {
            Ok(tok) => tok,
            Err(err) => {
                let confirmed = matches!(self.ops.preempt_and_free(host_chan_handle), Ok(true));
                if !confirmed {
                    if let Some(slot) = self.slots.get_mut(idx) {
                        *slot = ForwardSlot::Quarantined {
                            owner: req.owner,
                            host_chan_handle,
                        };
                    }
                    return Err(HwError::QuarantineRequired);
                }
                return Err(err);
            }
        };

        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(HwError::BufferTooSmall);
        };
        *slot = ForwardSlot::Active(ForwardChannelEntry {
            owner: req.owner,
            guest_chan_handle: req.guest_chan_handle,
            host_chan_handle,
            host_token,
            last_gp_put: 0,
        });
        Ok(BackendChannelId { slot: slot_u16, host_token })
    }

    fn on_doorbell(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
        guest_gp_put: u32,
        _entries: &[GpfifoEntry],
    ) -> Result<(), HwError> {
        let host_token = {
            let entry = self.checked_entry_mut(owner, chan)?;
            entry.last_gp_put = guest_gp_put;
            entry.host_token
        };
        self.ops.ring_host_doorbell(host_token, guest_gp_put)
    }

    fn poll_retirement(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<Option<u32>, HwError> {
        let host_chan_handle = {
            let entry = self.checked_entry_mut(owner, chan)?;
            entry.host_chan_handle
        };
        self.ops.poll_host_completion(host_chan_handle)
    }

    fn preempt_and_destroy(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<(), HwError> {
        let idx = usize::from(chan.slot);
        let host_chan_handle = {
            let entry = self.checked_entry_mut(owner, chan)?;
            entry.host_chan_handle
        };
        let confirmed = matches!(self.ops.preempt_and_free(host_chan_handle), Ok(true));
        if let Some(slot) = self.slots.get_mut(idx) {
            if confirmed {
                *slot = ForwardSlot::Empty;
            } else {
                *slot = ForwardSlot::Quarantined {
                    owner,
                    host_chan_handle,
                };
            }
        }
        if confirmed { Ok(()) } else { Err(HwError::QuarantineRequired) }
    }
}

// ---------------------------------------------------------------------------
// Flavor 2: Host-built verbatim lanes (USER + DENY_PHYS_CE, F9 pipelining)
// ---------------------------------------------------------------------------

/// Hardware RAMFC privilege level read back after lane construction (SPEC I3 / V7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamfcAuthLevel {
    /// Unprivileged user level (the ONLY level permitted for guest-fed lanes).
    User,
    /// Privileged / kernel level (forbidden for guest-fed lanes).
    Kernel,
    /// Unrecognized raw RAMFC auth encoding (forbidden).
    Unknown(u8),
}

/// Hardware readback returned when constructing a host verbatim lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerbatimLaneReadback {
    /// Host lane RM handle.
    pub host_lane_handle: u32,
    /// Host work-submit token.
    pub host_token: u32,
    /// Auth level read back directly from sysmem RAMFC.
    pub ramfc_auth_level: RamfcAuthLevel,
    /// True iff `DENY_PHYS_CE` was read back enabled on the lane.
    pub deny_phys_ce: bool,
}

/// Readback returned when polling a verbatim lane's F9 tail slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailPollReadback {
    /// Current 32-bit value of the host semaphore for the polled tail slot.
    pub sem_value: u32,
    /// Current host `USERD.GP_GET` index read from host sysmem USERD.
    pub host_get: u32,
}

/// Low-level GSP-RM / simulator operations used by [`VerbatimBackend`].
pub trait VerbatimHostOps {
    /// Build a host-owned verbatim lane and return its RAMFC readback for I3/V7 verification.
    fn build_user_lane(&mut self, req: &ChannelCreateReq)
        -> Result<VerbatimLaneReadback, HwError>;

    /// Copy `entries` into the host GPFIFO ring followed by a flush + semaphore
    /// release tail targeting `(tail_slot, tail_seq)`, returning the new `host_put`.
    fn submit_gpfifo_with_tail(
        &mut self,
        host_lane_handle: u32,
        entries: &[GpfifoEntry],
        tail_slot: u8,
        tail_seq: u32,
    ) -> Result<u32, HwError>;

    /// Read the host tail semaphore for `tail_slot` and the current `host_get`.
    fn read_tail_sem_and_host_get(
        &mut self,
        host_lane_handle: u32,
        tail_slot: u8,
    ) -> Result<TailPollReadback, HwError>;

    /// Preempt and destroy the host verbatim lane.
    ///
    /// Returns `Ok(true)` only when quiescence and teardown are confirmed.
    fn preempt_and_free_lane(&mut self, host_lane_handle: u32) -> Result<bool, HwError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingBurst {
    guest_gp_put: u32,
    tail_seq: u32,
    tail_slot: u8,
    expected_host_put: u32,
}

impl PendingBurst {
    const ZERO: Self = Self {
        guest_gp_put: 0,
        tail_seq: 0,
        tail_slot: 0,
        expected_host_put: 0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VerbatimLaneEntry {
    owner: OwnerKey,
    guest_chan_handle: u32,
    host_lane_handle: u32,
    host_token: u32,
    ring: [PendingBurst; VPIPE_MAX],
    head: usize,
    in_flight: usize,
    next_seq: u32,
    next_tail_slot: u8,
    vas_hold_active: bool,
}

impl VerbatimLaneEntry {
    fn new(owner: OwnerKey, guest_chan_handle: u32, rb: VerbatimLaneReadback) -> Self {
        Self {
            owner,
            guest_chan_handle,
            host_lane_handle: rb.host_lane_handle,
            host_token: rb.host_token,
            ring: [PendingBurst::ZERO; VPIPE_MAX],
            head: 0,
            in_flight: 0,
            next_seq: 1,
            next_tail_slot: 0,
            vas_hold_active: false,
        }
    }

    fn tail_slot_in_use(&self, tail_slot: u8) -> bool {
        let mask = VPIPE_MAX.wrapping_sub(1);
        let mut k: usize = 0;
        while k < self.in_flight {
            let idx = self.head.wrapping_add(k) & mask;
            if let Some(b) = self.ring.get(idx)
                && b.tail_slot == tail_slot
            {
                return true;
            }
            k = k.saturating_add(1);
        }
        false
    }

    fn peek_next_seq_and_slot(&self) -> Result<(u32, u8), HwError> {
        if self.in_flight >= VPIPE_MAX || self.tail_slot_in_use(self.next_tail_slot) {
            return Err(HwError::BufferTooSmall);
        }
        Ok((self.next_seq, self.next_tail_slot))
    }

    fn commit_burst(&mut self, burst: PendingBurst) -> Result<(), HwError> {
        if self.in_flight >= VPIPE_MAX
            || burst.tail_slot != self.next_tail_slot
            || burst.tail_seq != self.next_seq
            || self.tail_slot_in_use(burst.tail_slot)
        {
            return Err(HwError::BufferTooSmall);
        }
        let tail_idx = self.head.wrapping_add(self.in_flight) & (VPIPE_MAX.wrapping_sub(1));
        let Some(slot) = self.ring.get_mut(tail_idx) else {
            return Err(HwError::BufferTooSmall);
        };
        *slot = burst;
        self.in_flight = self.in_flight.saturating_add(1);
        self.vas_hold_active = true;
        self.next_seq = self.next_seq.wrapping_add(1);
        let mask = u8::try_from(VPIPE_MAX.wrapping_sub(1)).unwrap_or(3);
        self.next_tail_slot = self.next_tail_slot.wrapping_add(1) & mask;
        Ok(())
    }

    fn peek_oldest(&self) -> Option<PendingBurst> {
        if self.in_flight == 0 {
            return None;
        }
        self.ring.get(self.head).copied()
    }

    fn pop_oldest(&mut self) {
        if self.in_flight == 0 {
            return;
        }
        self.head = self.head.wrapping_add(1) & (VPIPE_MAX.wrapping_sub(1));
        self.in_flight = self.in_flight.saturating_sub(1);
        if self.in_flight == 0 {
            self.vas_hold_active = false;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerbatimSlot {
    Empty,
    Active(VerbatimLaneEntry),
    Quarantined(OwnerKey),
}

/// Flavor 2 execution backend: host-built `USER + DENY_PHYS_CE` verbatim lanes
/// with F9 pipelining (`VPIPE_MAX = 4`) and completion trust gate.
#[derive(Debug)]
pub struct VerbatimBackend<const MAX_CH: usize, S: VerbatimHostOps> {
    ops: S,
    slots: [VerbatimSlot; MAX_CH],
}

impl<const MAX_CH: usize, S: VerbatimHostOps> VerbatimBackend<MAX_CH, S> {
    /// Create a new Flavor 2 backend wrapping `ops`.
    #[must_use]
    pub fn new(ops: S) -> Self {
        Self { ops, slots: [VerbatimSlot::Empty; MAX_CH] }
    }

    /// Borrow the underlying host operations implementation.
    #[must_use]
    pub fn ops(&self) -> &S {
        &self.ops
    }

    /// Mutably borrow the underlying host operations implementation.
    pub fn ops_mut(&mut self) -> &mut S {
        &mut self.ops
    }

    /// Query whether the lane currently holds a VAS pin/unmap hold.
    pub fn is_vas_held(
        &self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<bool, HwError> {
        let entry = self.checked_entry(owner, chan)?;
        Ok(entry.vas_hold_active)
    }

    /// Query how many F9 pipelined bursts are currently in flight on `chan`.
    pub fn in_flight_count(
        &self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<usize, HwError> {
        let entry = self.checked_entry(owner, chan)?;
        Ok(entry.in_flight)
    }

    /// Look up the host work-submit token for `(owner, guest_chan_handle)`.
    #[must_use]
    pub fn lookup_host_token(&self, owner: OwnerKey, guest_chan_handle: u32) -> Option<u32> {
        for slot in &self.slots {
            let VerbatimSlot::Active(entry) = slot else {
                continue;
            };
            if entry.owner == owner && entry.guest_chan_handle == guest_chan_handle {
                return Some(entry.host_token);
            }
        }
        None
    }

    fn find_free_slot(&self) -> Option<usize> {
        for (idx, slot) in self.slots.iter().enumerate() {
            if matches!(slot, VerbatimSlot::Empty) {
                return Some(idx);
            }
        }
        None
    }

    fn checked_entry(
        &self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<&VerbatimLaneEntry, HwError> {
        let idx = usize::from(chan.slot);
        let Some(slot) = self.slots.get(idx) else {
            return Err(HwError::InvalidParam);
        };
        match slot {
            VerbatimSlot::Active(entry) => {
                if entry.owner != owner || entry.host_token != chan.host_token {
                    return Err(HwError::StaleOwner);
                }
                Ok(entry)
            }
            VerbatimSlot::Quarantined(q_owner) => {
                if *q_owner == owner {
                    Err(HwError::QuarantineRequired)
                } else {
                    Err(HwError::StaleOwner)
                }
            }
            VerbatimSlot::Empty => Err(HwError::StaleOwner),
        }
    }

    fn checked_entry_mut(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<&mut VerbatimLaneEntry, HwError> {
        let idx = usize::from(chan.slot);
        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(HwError::InvalidParam);
        };
        match slot {
            VerbatimSlot::Active(entry) => {
                if entry.owner != owner || entry.host_token != chan.host_token {
                    return Err(HwError::StaleOwner);
                }
                Ok(entry)
            }
            VerbatimSlot::Quarantined(q_owner) => {
                if *q_owner == owner {
                    Err(HwError::QuarantineRequired)
                } else {
                    Err(HwError::StaleOwner)
                }
            }
            VerbatimSlot::Empty => Err(HwError::StaleOwner),
        }
    }
}

impl<const MAX_CH: usize, S: VerbatimHostOps> ChannelBackend for VerbatimBackend<MAX_CH, S> {
    fn flavor(&self) -> BackendFlavor {
        BackendFlavor::Verbatim
    }

    fn create_channel(&mut self, req: &ChannelCreateReq) -> Result<BackendChannelId, HwError> {
        validate_create_req(req)?;
        let Some(idx) = self.find_free_slot() else {
            return Err(HwError::BufferTooSmall);
        };
        let Ok(slot_u16) = u16::try_from(idx) else {
            return Err(HwError::BufferTooSmall);
        };

        let rb = self.ops.build_user_lane(req)?;

        // SPEC I3 / V7: every guest-fed lane MUST read back USER + DENY_PHYS_CE.
        if rb.ramfc_auth_level != RamfcAuthLevel::User || !rb.deny_phys_ce {
            let confirmed = matches!(self.ops.preempt_and_free_lane(rb.host_lane_handle), Ok(true));
            if !confirmed {
                if let Some(slot) = self.slots.get_mut(idx) {
                    *slot = VerbatimSlot::Quarantined(req.owner);
                }
                return Err(HwError::QuarantineRequired);
            }
            return Err(HwError::Denied);
        }

        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(HwError::BufferTooSmall);
        };
        *slot = VerbatimSlot::Active(VerbatimLaneEntry::new(
            req.owner,
            req.guest_chan_handle,
            rb,
        ));
        Ok(BackendChannelId { slot: slot_u16, host_token: rb.host_token })
    }

    fn on_doorbell(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
        guest_gp_put: u32,
        entries: &[GpfifoEntry],
    ) -> Result<(), HwError> {
        let (host_lane_handle, tail_seq, tail_slot) = {
            let entry = self.checked_entry(owner, chan)?;
            let (seq, slot) = entry.peek_next_seq_and_slot()?;
            (entry.host_lane_handle, seq, slot)
        };

        let host_put =
            self.ops
                .submit_gpfifo_with_tail(host_lane_handle, entries, tail_slot, tail_seq)?;

        let entry = self.checked_entry_mut(owner, chan)?;
        entry.commit_burst(PendingBurst {
            guest_gp_put,
            tail_seq,
            tail_slot,
            expected_host_put: host_put,
        })
    }

    fn poll_retirement(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<Option<u32>, HwError> {
        let mut last_retired: Option<u32> = None;

        for _ in 0..VPIPE_MAX {
            let (host_lane_handle, burst, is_final) = {
                let entry = self.checked_entry(owner, chan)?;
                let Some(oldest) = entry.peek_oldest() else {
                    break;
                };
                (entry.host_lane_handle, oldest, entry.in_flight == 1)
            };

            let poll = self
                .ops
                .read_tail_sem_and_host_get(host_lane_handle, burst.tail_slot)?;
            if !sem_reached(poll.sem_value, burst.tail_seq) {
                break;
            }
            // Completion trust gate: never drop the VAS hold on the final burst
            // until host USERD.GP_GET catches up to host_put.
            if is_final && poll.host_get != burst.expected_host_put {
                break;
            }

            let entry = self.checked_entry_mut(owner, chan)?;
            entry.pop_oldest();
            last_retired = Some(burst.guest_gp_put);
        }

        Ok(last_retired)
    }

    fn preempt_and_destroy(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<(), HwError> {
        let idx = usize::from(chan.slot);
        let host_lane_handle = {
            let entry = self.checked_entry_mut(owner, chan)?;
            entry.host_lane_handle
        };
        let confirmed = matches!(self.ops.preempt_and_free_lane(host_lane_handle), Ok(true));
        if let Some(slot) = self.slots.get_mut(idx) {
            if confirmed {
                *slot = VerbatimSlot::Empty;
            } else {
                *slot = VerbatimSlot::Quarantined(owner);
            }
        }
        if confirmed { Ok(()) } else { Err(HwError::QuarantineRequired) }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use vgpu_core::types::{Generation, VmId, VramSlice, WIN_2M};

    struct FailingCleanupForwardOps {
        fail_promote: bool,
        fail_bind: bool,
        cleanup_confirmed: bool,
    }

    impl ForwardHostOps for FailingCleanupForwardOps {
        fn alloc_channel(&mut self, _req: &ChannelCreateReq) -> Result<u32, HwError> {
            Ok(0x1111_2222)
        }

        fn promote_ctx(
            &mut self,
            _host_chan_handle: u32,
            _req: &ChannelCreateReq,
        ) -> Result<(), HwError> {
            if self.fail_promote {
                Err(HwError::GspStatus(0x56))
            } else {
                Ok(())
            }
        }

        fn bind_and_schedule(
            &mut self,
            _host_chan_handle: u32,
            _is_gr: bool,
        ) -> Result<u32, HwError> {
            if self.fail_bind {
                Err(HwError::GspStatus(0x57))
            } else {
                Ok(0x99)
            }
        }

        fn ring_host_doorbell(&mut self, _host_token: u32, _guest_gp_put: u32) -> Result<(), HwError> {
            Ok(())
        }

        fn poll_host_completion(&mut self, _host_chan_handle: u32) -> Result<Option<u32>, HwError> {
            Ok(None)
        }

        fn preempt_and_free(&mut self, _host_chan_handle: u32) -> Result<bool, HwError> {
            Ok(self.cleanup_confirmed)
        }
    }

    struct FlakyVerbatimOps {
        fail_submit: bool,
        submitted_slots: [u8; 8],
        submitted_count: usize,
    }

    impl VerbatimHostOps for FlakyVerbatimOps {
        fn build_user_lane(
            &mut self,
            _req: &ChannelCreateReq,
        ) -> Result<VerbatimLaneReadback, HwError> {
            Ok(VerbatimLaneReadback {
                host_lane_handle: 0x3333_4444,
                host_token: 0x77,
                ramfc_auth_level: RamfcAuthLevel::User,
                deny_phys_ce: true,
            })
        }

        fn submit_gpfifo_with_tail(
            &mut self,
            _host_lane_handle: u32,
            _entries: &[GpfifoEntry],
            tail_slot: u8,
            tail_seq: u32,
        ) -> Result<u32, HwError> {
            if self.fail_submit {
                return Err(HwError::PriError);
            }
            if let Some(slot) = self.submitted_slots.get_mut(self.submitted_count) {
                *slot = tail_slot;
                self.submitted_count = self.submitted_count.saturating_add(1);
            }
            Ok(tail_seq)
        }

        fn read_tail_sem_and_host_get(
            &mut self,
            _host_lane_handle: u32,
            _tail_slot: u8,
        ) -> Result<TailPollReadback, HwError> {
            Ok(TailPollReadback {
                sem_value: 0,
                host_get: 0,
            })
        }

        fn preempt_and_free_lane(&mut self, _host_lane_handle: u32) -> Result<bool, HwError> {
            Ok(true)
        }
    }

    fn test_req() -> ChannelCreateReq {
        ChannelCreateReq {
            owner: OwnerKey {
                vm: VmId(1),
                generation: Generation(1),
            },
            slice: VramSlice {
                base: 2 * WIN_2M,
                size: 4 * WIN_2M,
            },
            guest_chan_handle: 0x100,
            guest_vas_handle: 0x200,
            host_vas_handle: 0x300,
            guest_userd_slice_off: 0,
            gpfifo_va: 0x1000_0000,
            gpfifo_entries: 64,
            is_gr: true,
        }
    }

    #[test]
    fn forward_backend_quarantines_slot_when_cleanup_fails_after_promote_or_bind_error() {
        let req = test_req();
        let mut be_promote = ForwardBackend::<2, _>::new(FailingCleanupForwardOps {
            fail_promote: true,
            fail_bind: false,
            cleanup_confirmed: false,
        });
        assert_eq!(be_promote.create_channel(&req), Err(HwError::QuarantineRequired));
        assert_eq!(be_promote.quarantined_channels(), 1);

        let mut be_bind = ForwardBackend::<2, _>::new(FailingCleanupForwardOps {
            fail_promote: false,
            fail_bind: true,
            cleanup_confirmed: false,
        });
        assert_eq!(be_bind.create_channel(&req), Err(HwError::QuarantineRequired));
        assert_eq!(be_bind.quarantined_channels(), 1);
    }

    #[test]
    fn verbatim_backend_does_not_advance_tail_slot_on_repeated_submit_failures() {
        let req = test_req();
        let mut be = VerbatimBackend::<2, _>::new(FlakyVerbatimOps {
            fail_submit: false,
            submitted_slots: [0xff; 8],
            submitted_count: 0,
        });
        let ch = be.create_channel(&req).unwrap();

        // First burst succeeds on tail_slot 0 and stays outstanding.
        be.on_doorbell(req.owner, ch, 1, &[]).unwrap();
        assert_eq!(be.in_flight_count(req.owner, ch).unwrap(), 1);
        assert_eq!(be.ops().submitted_slots[0], 0);

        // Simulate 5 consecutive submission failures (more than VPIPE_MAX = 4).
        be.ops_mut().fail_submit = true;
        for _ in 0..5 {
            assert_eq!(be.on_doorbell(req.owner, ch, 2, &[]), Err(HwError::PriError));
        }

        // Next successful submission MUST use tail_slot 1 (never wrapping onto outstanding slot 0).
        be.ops_mut().fail_submit = false;
        be.on_doorbell(req.owner, ch, 2, &[]).unwrap();
        assert_eq!(be.in_flight_count(req.owner, ch).unwrap(), 2);
        assert_eq!(be.ops().submitted_slots[1], 1);
    }
}
