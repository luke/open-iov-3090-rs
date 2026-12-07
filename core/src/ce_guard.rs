//! PBDMA pushbuffer CE guard and physical-mode CE relocation planner (**SPEC I4**).
//!
//! Provenance: PBDMA method-stream scanner ported from
//! `open-iov-lab/trees/rvv-f2280e4.tgz` (`kernel/vgsp_ce_guard.h`).
//!
//! Two complementary isolation defenses:
//! 1. [`CeGuard`]: tracks PBDMA pushbuffer state (`left`, `addr`, `subch`,
//!    `mode`, `maybe_ce`, `seg_end`) across GP entries and batches, refusing
//!    `LAUNCH_DMA (0x0300)` with `SRC_PHYS (1 << 12)` or `DST_PHYS (1 << 13)`
//!    on any subchannel that may hold a DMA_COPY (`xxB5`) class, as well as
//!    reserved opcodes, conditional-fetch open runs, and open runs at tail.
//! 2. [`plan_phys_ce_vid_copy`] / [`plan_phys_ce_vid_fill`]: validates a single
//!    snapshot of guest physical-mode CE parameters against the VM's
//!    [`VramSlice`] and relocates guest offsets to host FB physical addresses
//!    wholly inside `[slice.base, slice.base + slice.size)` with zero overflow.
#![allow(missing_docs)]
#![allow(clippy::manual_range_contains)]

#[allow(clippy::wildcard_imports)] // spec items only exist under Verus
use crate::range::*;
#[allow(clippy::wildcard_imports)] // spec items only exist under Verus
use crate::types::*;
use vstd::prelude::*;

verus! {

/// `NVC46F_SET_OBJECT` method byte offset.
pub const M_SET_OBJECT: u32 = 0x0000;
/// `NVC7B5_SET_SRC_PHYS_MODE` method byte offset.
pub const M_SET_SRC_PHYS_MODE: u32 = 0x0260;
/// `NVC7B5_SET_DST_PHYS_MODE` method byte offset.
pub const M_SET_DST_PHYS_MODE: u32 = 0x0264;
/// `NVC6B5/NVC7B5_LAUNCH_DMA` method byte offset.
pub const M_LAUNCH_DMA: u32 = 0x0300;

/// `LAUNCH_DMA_SRC_TYPE` bit 12 (`PHYSICAL = 1`).
pub const LAUNCH_SRC_PHYS: u32 = 1u32 << 12;
/// `LAUNCH_DMA_DST_TYPE` bit 13 (`PHYSICAL = 1`).
pub const LAUNCH_DST_PHYS: u32 = 1u32 << 13;
/// Combined physical-mode mask (`SRC_PHYS | DST_PHYS`).
pub const LAUNCH_PHYS_MASK: u32 = LAUNCH_SRC_PHYS | LAUNCH_DST_PHYS;

/// Low class byte identifying all NVIDIA `DMA_COPY` (`xxB5`) engine classes.
pub const DMA_COPY_CLASS_LOW_BYTE: u32 = 0xb5;

/// Open method-run addressing mode (`NV_FIFO_DMA_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CeMode {
    /// `INC_METHOD` (op 1): increment method address by 4 on every data word.
    Inc,
    /// `NON_INC_METHOD` (op 3): hold method address fixed.
    NonInc,
    /// `ONE_INC` (op 5): increment once after the first data word, then hold.
    OneInc,
}

/// Refusal/verdict code matching `enum vgsp_ceg_verdict` in `vgsp_ce_guard.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CeVerdict {
    /// Stream accepted.
    Ok,
    /// `LAUNCH_DMA` with `SRC_PHYS` or `DST_PHYS` on a `maybe_ce` subchannel.
    PhysLaunch,
    /// Reserved or undefined PBDMA pushbuffer header opcode.
    BadHeader,
    /// Conditional-fetch GP entry started or ended inside an open method run.
    CondOpen,
    /// Host flush/semaphore tail would land inside an open guest method run.
    TailOpen,
}

/// Diagnostic details recorded when [`CeGuard`] refuses a word/entry/tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CeHit {
    /// Specific refusal reason.
    pub verdict: CeVerdict,
    /// Subchannel (`0..=7`) involved in the refusal.
    pub subch: u8,
    /// Method byte address (`<= 0x3ffc`, 4-byte aligned).
    pub addr: u32,
    /// Offending data word, header dword, or remaining open count.
    pub data: u32,
}

/// PBDMA pushbuffer scanner state (`struct vgsp_ce_guard`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CeGuard {
    /// Data words still owed to the currently open method run (`<= 0x1fff`).
    pub left: u32,
    /// Byte address of the next data word (`<= 0x3ffc`, 4-byte aligned).
    pub addr: u32,
    /// Subchannel of the open run (`0..=7`).
    pub subch: u8,
    /// Addressing mode of the open run.
    pub mode: CeMode,
    /// Bitmask: bit `n` is 1 iff subchannel `n` may currently hold a CE class.
    pub maybe_ce: u8,
    /// Set after `END_PB_SEGMENT` (op 7): remaining words in this GP entry are ignored.
    pub seg_end: bool,
}

// ---------------------------------------------------------------------------
// Bit-vector helper lemmas
// ---------------------------------------------------------------------------

proof fn lemma_subch_mask(x: u8)
    ensures
        (x & 7u8) < 8u8,
{
    assert((x & 7u8) < 8u8) by (bit_vector);
}

proof fn lemma_header_fields(d: u32)
    ensures
        ((d >> 29u32) & 7u32) < 8u32,
        ((d >> 16u32) & 0x1fffu32) <= 0x1fffu32,
        ((d >> 13u32) & 7u32) < 8u32,
        ((d & 0x0fffu32) << 2u32) <= 0x3ffcu32,
        (((d & 0x0fffu32) << 2u32) & 3u32) == 0u32,
{
    assert(((d >> 29u32) & 7u32) < 8u32) by (bit_vector);
    assert(((d >> 16u32) & 0x1fffu32) <= 0x1fffu32) by (bit_vector);
    assert(((d >> 13u32) & 7u32) < 8u32) by (bit_vector);
    assert(((d & 0x0fffu32) << 2u32) <= 0x3ffcu32) by (bit_vector);
    assert((((d & 0x0fffu32) << 2u32) & 3u32) == 0u32) by (bit_vector);
}

proof fn lemma_addr_step(addr: u32)
    requires
        addr <= 0x3ffcu32,
        (addr & 3u32) == 0u32,
    ensures
        addr as int + 4 <= u32::MAX as int,
        (((addr + 4u32) as u32) & 0x3ffcu32) <= 0x3ffcu32,
        ((((addr + 4u32) as u32) & 0x3ffcu32) & 3u32) == 0u32,
{
    let next: u32 = (addr + 4u32) as u32;
    assert(((next & 0x3ffcu32) <= 0x3ffcu32) && (((next & 0x3ffcu32) & 3u32) == 0u32)) by (bit_vector);
}

proof fn lemma_or_superset(a: u8, b: u8)
    ensures
        ((a | b) & a) == a,
        ((a | b) & b) == b,
{
    assert(((a | b) & a) == a) by (bit_vector);
    assert(((a | b) & b) == b) by (bit_vector);
}

// ---------------------------------------------------------------------------
// Spec model of CeGuard
// ---------------------------------------------------------------------------

/// Spec: `(subch, addr, data)` is a physical-mode CE launch on a `maybe_ce`
/// subchannel and MUST be refused.
pub open spec fn spec_is_phys_ce_launch(maybe_ce: u8, subch: u8, addr: u32, data: u32) -> bool {
    let bit: u8 = (1u8 << (subch & 7u8)) as u8;
    addr == M_LAUNCH_DMA && (maybe_ce & bit) != 0 && (data & LAUNCH_PHYS_MASK) != 0
}

/// Spec: single method transition matching `vgsp_ceg_method`.
pub open spec fn spec_step_method(
    g: CeGuard,
    subch: u8,
    addr: u32,
    data: u32,
) -> (CeGuard, Result<(), CeHit>) {
    let sc: u8 = subch & 7u8;
    let bit: u8 = (1u8 << sc) as u8;
    if addr == M_SET_OBJECT {
        let next_ce: u8 = if (data & 0xffu32) == DMA_COPY_CLASS_LOW_BYTE {
            g.maybe_ce | bit
        } else {
            g.maybe_ce & !bit
        };
        (CeGuard { maybe_ce: next_ce, ..g }, Ok(()))
    } else if addr == M_LAUNCH_DMA && (g.maybe_ce & bit) != 0 && (data & LAUNCH_PHYS_MASK) != 0 {
        (
            g,
            Err(CeHit {
                verdict: CeVerdict::PhysLaunch,
                subch: sc,
                addr,
                data,
            }),
        )
    } else {
        (g, Ok(()))
    }
}

/// Spec: single pushbuffer dword transition matching `vgsp_ceg_word`.
pub open spec fn spec_step_dword(g: CeGuard, d: u32) -> (CeGuard, Result<(), CeHit>) {
    if g.seg_end {
        (g, Ok(()))
    } else if g.left > 0 {
        let (g1, res) = spec_step_method(g, g.subch, g.addr, d);
        let next_left = (g1.left - 1) as u32;
        let (next_addr, next_mode) = match g1.mode {
            CeMode::Inc => (((g1.addr + 4) as u32) & 0x3ffcu32, CeMode::Inc),
            CeMode::OneInc => (((g1.addr + 4) as u32) & 0x3ffcu32, CeMode::NonInc),
            CeMode::NonInc => (g1.addr, CeMode::NonInc),
        };
        (
            CeGuard {
                left: next_left,
                addr: next_addr,
                mode: next_mode,
                ..g1
            },
            res,
        )
    } else if d == 0 {
        (g, Ok(()))
    } else {
        let op = (d >> 29u32) & 7u32;
        let sc = ((d >> 13u32) & 7u32) as u8;
        let maddr = (d & 0x0fffu32) << 2u32;
        let count = (d >> 16u32) & 0x1fffu32;
        match op {
            0 => {
                let tert = d >> 16u32;
                if tert >= 1 && tert <= 3 {
                    (g, Ok(()))
                } else {
                    (
                        g,
                        Err(CeHit {
                            verdict: CeVerdict::BadHeader,
                            subch: sc,
                            addr: maddr,
                            data: d,
                        }),
                    )
                }
            },
            1 | 3 | 5 => {
                let mode = if op == 1 {
                    CeMode::Inc
                } else if op == 3 {
                    CeMode::NonInc
                } else {
                    CeMode::OneInc
                };
                (
                    CeGuard {
                        left: count,
                        subch: sc,
                        addr: maddr,
                        mode,
                        ..g
                    },
                    Ok(()),
                )
            },
            4 => spec_step_method(g, sc, maddr, count),
            7 => (CeGuard { seg_end: true, ..g }, Ok(())),
            _ => (
                g,
                Err(CeHit {
                    verdict: CeVerdict::BadHeader,
                    subch: sc,
                    addr: maddr,
                    data: d,
                }),
            ),
        }
    }
}

impl CeGuard {
    /// Well-formedness invariant of scanner fields.
    pub open spec fn wf(&self) -> bool {
        self.left <= 0x1fff && self.addr <= 0x3ffc && (self.addr & 3u32) == 0 && self.subch < 8
    }

    /// Fresh channel state: no open run, all 8 subchannels start as `maybe_ce = 0xff`.
    pub fn new() -> (g: Self)
        ensures
            g.wf(),
            g.left == 0,
            g.addr == 0,
            g.subch == 0,
            g.mode == CeMode::Inc,
            g.maybe_ce == 0xff,
            !g.seg_end,
    {
        proof { assert((0u32 & 3u32) == 0u32) by (bit_vector); }
        Self {
            left: 0,
            addr: 0,
            subch: 0,
            mode: CeMode::Inc,
            maybe_ce: 0xff,
            seg_end: false,
        }
    }

    /// Reset guard to fresh-channel state (`vgsp_ceg_reset`).
    pub fn reset(&mut self)
        ensures
            final(self).wf(),
            final(self).left == 0,
            final(self).maybe_ce == 0xff,
            !final(self).seg_end,
    {
        self.left = 0;
        self.addr = 0;
        self.subch = 0;
        self.mode = CeMode::Inc;
        self.maybe_ce = 0xff;
        self.seg_end = false;
        proof { assert((0u32 & 3u32) == 0u32) by (bit_vector); }
    }

    /// Start scanning a new GP entry (clears `seg_end`, preserves open run and
    /// `maybe_ce` bindings carried across GP entries).
    pub fn begin_gp_entry(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !final(self).seg_end,
            final(self).left == old(self).left,
            final(self).addr == old(self).addr,
            final(self).subch == old(self).subch,
            final(self).mode == old(self).mode,
            final(self).maybe_ce == old(self).maybe_ce,
    {
        self.seg_end = false;
        proof { assert((0u32 & 3u32) == 0u32) by (bit_vector); }
    }

    /// Process one generated PBDMA method (`vgsp_ceg_method`).
    ///
    /// # Errors
    /// Returns [`CeVerdict::PhysLaunch`] if `addr == M_LAUNCH_DMA` on a
    /// `maybe_ce` subchannel with `SRC_PHYS` or `DST_PHYS` set.
    pub fn step_method(&mut self, subch: u8, addr: u32, data: u32) -> (r: Result<(), CeHit>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            (*final(self), r) == spec_step_method(*old(self), subch, addr, data),
            spec_is_phys_ce_launch(old(self).maybe_ce, subch, addr, data)
                ==> (r matches Err(hit) && hit.verdict == CeVerdict::PhysLaunch),
    {
        proof {
            lemma_subch_mask(subch);
        }
        let sc: u8 = subch & 7;
        let bit: u8 = 1u8 << sc;

        if addr == M_SET_OBJECT {
            if (data & 0xff) == DMA_COPY_CLASS_LOW_BYTE {
                self.maybe_ce |= bit;
            } else {
                self.maybe_ce &= !bit;
            }
            return Ok(());
        }
        if addr == M_LAUNCH_DMA && (self.maybe_ce & bit) != 0 && (data & LAUNCH_PHYS_MASK) != 0 {
            return Err(CeHit {
                verdict: CeVerdict::PhysLaunch,
                subch: sc,
                addr,
                data,
            });
        }
        Ok(())
    }

    /// Scan one pushbuffer dword in PBDMA fetch order (`vgsp_ceg_word`).
    ///
    /// On any `Err`, the caller must refuse the entire batch.
    ///
    /// # Errors
    /// * [`CeVerdict::PhysLaunch`] on physical-mode `LAUNCH_DMA` for a `maybe_ce` subchannel.
    /// * [`CeVerdict::BadHeader`] on reserved/undefined PBDMA opcodes (2, 6, or invalid op 0).
    pub fn step_dword(&mut self, d: u32) -> (r: Result<(), CeHit>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            (*final(self), r) == spec_step_dword(*old(self), d),
            (!old(self).seg_end && old(self).left > 0
                && spec_is_phys_ce_launch(old(self).maybe_ce, old(self).subch, old(self).addr, d))
                ==> (r matches Err(hit) && hit.verdict == CeVerdict::PhysLaunch),
            (!old(self).seg_end && old(self).left == 0 && d != 0
                && ((d >> 29u32) & 7u32) == 4
                && spec_is_phys_ce_launch(
                    old(self).maybe_ce,
                    ((d >> 13u32) & 7u32) as u8,
                    (d & 0x0fffu32) << 2u32,
                    (d >> 16u32) & 0x1fffu32,
                ))
                ==> (r matches Err(hit) && hit.verdict == CeVerdict::PhysLaunch),
            (!old(self).seg_end && old(self).left == 0 && d != 0
                && (((d >> 29u32) & 7u32) == 2 || ((d >> 29u32) & 7u32) == 6))
                ==> (r matches Err(hit) && hit.verdict == CeVerdict::BadHeader),
    {
        if self.seg_end {
            return Ok(());
        }
        if self.left > 0 {
            let res = self.step_method(self.subch, self.addr, d);
            self.left -= 1;
            match self.mode {
                CeMode::Inc => {
                    proof {
                        lemma_addr_step(self.addr);
                    }
                    self.addr = (self.addr + 4) & 0x3ffc;
                },
                CeMode::OneInc => {
                    proof {
                        lemma_addr_step(self.addr);
                    }
                    self.addr = (self.addr + 4) & 0x3ffc;
                    self.mode = CeMode::NonInc;
                },
                CeMode::NonInc => {},
            }
            return res;
        }
        if d == 0 {
            return Ok(());
        }
        proof {
            lemma_header_fields(d);
        }
        let op = (d >> 29) & 7;
        let sc = ((d >> 13) & 7) as u8;
        let maddr = (d & 0x0fff) << 2;
        let count = (d >> 16) & 0x1fff;

        match op {
            0 => {
                let tert = d >> 16;
                if tert >= 1 && tert <= 3 {
                    Ok(())
                } else {
                    Err(CeHit {
                        verdict: CeVerdict::BadHeader,
                        subch: sc,
                        addr: maddr,
                        data: d,
                    })
                }
            },
            1 | 3 | 5 => {
                self.left = count;
                self.subch = sc;
                self.addr = maddr;
                self.mode = if op == 1 {
                    CeMode::Inc
                } else if op == 3 {
                    CeMode::NonInc
                } else {
                    CeMode::OneInc
                };
                Ok(())
            },
            4 => self.step_method(sc, maddr, count),
            7 => {
                self.seg_end = true;
                Ok(())
            },
            _ => Err(CeHit {
                verdict: CeVerdict::BadHeader,
                subch: sc,
                addr: maddr,
                data: d,
            }),
        }
    }

    /// Scan a slice of pushbuffer dwords in order, stopping on the first refusal.
    ///
    /// # Errors
    /// Propagates the first [`CeHit`] returned by [`CeGuard::step_dword`].
    pub fn step_words(&mut self, words: &[u32]) -> (r: Result<(), CeHit>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let n = words.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == words@.len(),
                self.wf(),
            decreases n - i,
        {
            match self.step_dword(words[i]) {
                Ok(()) => {},
                Err(hit) => return Err(hit),
            }
            i += 1;
        }
        Ok(())
    }

    /// Merge a `FETCH_CONDITIONAL` GP entry (`vgsp_ceg_merge_conditional`).
    ///
    /// Accepted only when neither `self` (before) nor `after` has an open run,
    /// and unions `maybe_ce` so any subchannel that may hold a CE in either
    /// fetched or skipped execution stays marked `maybe_ce`.
    ///
    /// # Errors
    /// Returns [`CeVerdict::CondOpen`] if `self.left != 0 || after.left != 0`.
    pub fn merge_conditional(&mut self, after: CeGuard) -> (r: Result<(), CeHit>)
        requires
            old(self).wf(),
            after.wf(),
        ensures
            final(self).wf(),
            r.is_ok() <==> (old(self).left == 0 && after.left == 0),
            r.is_err() ==> (*final(self) == *old(self)
                && (r matches Err(hit) && hit.verdict == CeVerdict::CondOpen)),
            r.is_ok() ==> (final(self).maybe_ce == (old(self).maybe_ce | after.maybe_ce)
                && (final(self).maybe_ce & old(self).maybe_ce) == old(self).maybe_ce
                && (final(self).maybe_ce & after.maybe_ce) == after.maybe_ce),
    {
        if self.left != 0 || after.left != 0 {
            return Err(CeHit {
                verdict: CeVerdict::CondOpen,
                subch: after.subch,
                addr: after.addr,
                data: after.left,
            });
        }
        let pre_ce = self.maybe_ce;
        self.maybe_ce = pre_ce | after.maybe_ce;
        proof {
            lemma_or_superset(pre_ce, after.maybe_ce);
        }
        Ok(())
    }

    /// Verify that no method run is open before appending a host flush/semaphore
    /// tail (`vgsp_ceg_tail_ok`).
    ///
    /// # Errors
    /// Returns [`CeVerdict::TailOpen`] if `self.left != 0`.
    pub fn check_tail_closed(&self) -> (r: Result<(), CeHit>)
        ensures
            r.is_ok() <==> self.left == 0,
            r.is_err() ==> (r matches Err(hit) && hit.verdict == CeVerdict::TailOpen),
    {
        if self.left != 0 {
            return Err(CeHit {
                verdict: CeVerdict::TailOpen,
                subch: self.subch,
                addr: self.addr,
                data: self.left,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Physical-mode CE relocation planner (SPEC I4)
// ---------------------------------------------------------------------------

/// Single-snapshot description of a guest physical-mode CE VID->VID copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysCeOp {
    /// Guest source offset inside the VM's VRAM slice.
    pub guest_src: u64,
    /// Guest destination offset inside the VM's VRAM slice.
    pub guest_dst: u64,
    /// Byte length of the copy.
    pub len: u64,
}

/// Spec: `[host_addr, host_addr + len)` lies wholly inside `[slice.base, slice.base + slice.size)`
/// and below `FB_MAX_ADDR` (`2^37`), in unbounded integers (no u64 overflow).
pub open spec fn spec_host_range_in_slice(slice: VramSlice, host_addr: u64, len: u64) -> bool {
    spec_slice_ok(slice)
        && (host_addr as int) >= (slice.base as int)
        && (host_addr as int) + (len as int) <= (slice.base as int) + (slice.size as int)
        && (host_addr as int) + (len as int) <= (FB_MAX_ADDR as int)
}

/// Validate a single snapshot of guest physical-mode CE VID->VID copy
/// parameters against `slice` and return relocated host FB physical addresses
/// `(slice.base + guest_src, slice.base + guest_dst)`.
///
/// Proves **SPEC I4**:
/// * Accepted iff `slice_ok(slice)`, `range_ok(guest_src, len, slice.size)`,
///   and `range_ok(guest_dst, len, slice.size)`.
/// * Both relocated host ranges `[host_src, host_src + len)` and
///   `[host_dst, host_dst + len)` lie wholly inside
///   `[slice.base, slice.base + slice.size)` with zero arithmetic overflow.
pub fn plan_phys_ce_vid_copy(
    slice: VramSlice,
    guest_src: u64,
    guest_dst: u64,
    len: u64,
) -> (r: Option<(u64, u64)>)
    ensures
        r.is_some() == (spec_slice_ok(slice) && in_range(guest_src, len, slice.size)
            && in_range(guest_dst, len, slice.size)),
        match r {
            Some((host_src, host_dst)) => (host_src as int)
                == (slice.base as int) + (guest_src as int)
                && (host_dst as int) == (slice.base as int) + (guest_dst as int)
                && spec_host_range_in_slice(slice, host_src, len)
                && spec_host_range_in_slice(slice, host_dst, len),
            None => true,
        },
{
    if !slice_ok(slice) {
        return None;
    }
    if !range_ok(guest_src, len, slice.size) {
        return None;
    }
    if !range_ok(guest_dst, len, slice.size) {
        return None;
    }
    let host_src = match slice.base.checked_add(guest_src) {
        Some(v) => v,
        None => return None,
    };
    let host_dst = match slice.base.checked_add(guest_dst) {
        Some(v) => v,
        None => return None,
    };
    Some((host_src, host_dst))
}

/// Convenience wrapper over [`plan_phys_ce_vid_copy`] taking a [`PhysCeOp`] snapshot.
pub fn plan_phys_ce_op(slice: VramSlice, op: PhysCeOp) -> (r: Option<(u64, u64)>)
    ensures
        r.is_some() == (spec_slice_ok(slice) && in_range(op.guest_src, op.len, slice.size)
            && in_range(op.guest_dst, op.len, slice.size)),
        match r {
            Some((host_src, host_dst)) => (host_src as int)
                == (slice.base as int) + (op.guest_src as int)
                && (host_dst as int) == (slice.base as int) + (op.guest_dst as int)
                && spec_host_range_in_slice(slice, host_src, op.len)
                && spec_host_range_in_slice(slice, host_dst, op.len),
            None => true,
        },
{
    plan_phys_ce_vid_copy(slice, op.guest_src, op.guest_dst, op.len)
}

/// Validate and relocate a guest physical-mode CE VID fill/memset (e.g.
/// CeUtils scrub) against `slice`, returning `slice.base + guest_dst`.
pub fn plan_phys_ce_vid_fill(slice: VramSlice, guest_dst: u64, len: u64) -> (r: Option<u64>)
    ensures
        r.is_some() == (spec_slice_ok(slice) && in_range(guest_dst, len, slice.size)),
        match r {
            Some(host_dst) => (host_dst as int) == (slice.base as int) + (guest_dst as int)
                && spec_host_range_in_slice(slice, host_dst, len),
            None => true,
        },
{
    if !slice_ok(slice) || !range_ok(guest_dst, len, slice.size) {
        return None;
    }
    Some(slice.base + guest_dst)
}

/// Spec: exact unbounded-integer byte footprint of a 2D pitched CE transfer
/// with `line_cnt >= 1` lines of `line_len >= 1` bytes and stride `pitch`.
pub open spec fn spec_pitched_span(line_len: u64, line_cnt: u64, pitch: u64) -> int {
    ((line_cnt as int) - 1) * (pitch as int) + (line_len as int)
}

/// Checked byte span `(line_cnt - 1) * pitch + line_len` for a 2D pitched CE
/// transfer. Returns `None` if `line_len == 0`, `line_cnt == 0`, or the span
/// overflows `u64`.
pub fn pitched_span(line_len: u64, line_cnt: u64, pitch: u64) -> (r: Option<u64>)
    ensures
        (line_len == 0 || line_cnt == 0) ==> r.is_none(),
        match r {
            Some(span) => line_len > 0
                && line_cnt > 0
                && (span as int) == spec_pitched_span(line_len, line_cnt, pitch)
                && (span as int) >= (line_len as int),
            None => line_len == 0
                || line_cnt == 0
                || spec_pitched_span(line_len, line_cnt, pitch) > u64::MAX as int,
        },
{
    if line_len == 0 || line_cnt == 0 {
        return None;
    }
    let strides = line_cnt - 1;
    let stride_bytes = match strides.checked_mul(pitch) {
        Some(v) => v,
        None => return None,
    };
    stride_bytes.checked_add(line_len)
}

/// Spec: line `k` of a 2D pitched copy lies wholly inside `[slice.base, slice.base + slice.size)`
/// and below `FB_MAX_ADDR` on both source and destination.
pub open spec fn spec_pitched_line_in_slice(
    slice: VramSlice,
    host_src: u64,
    host_dst: u64,
    src_pitch: u64,
    dst_pitch: u64,
    line_len: u64,
    k: int,
) -> bool {
    (slice.base as int) <= (host_src as int) + k * (src_pitch as int)
        && (host_src as int) + k * (src_pitch as int) + (line_len as int)
            <= (slice.base as int) + (slice.size as int)
        && (host_src as int) + k * (src_pitch as int) + (line_len as int) <= (FB_MAX_ADDR as int)
        && (slice.base as int) <= (host_dst as int) + k * (dst_pitch as int)
        && (host_dst as int) + k * (dst_pitch as int) + (line_len as int)
            <= (slice.base as int) + (slice.size as int)
        && (host_dst as int) + k * (dst_pitch as int) + (line_len as int) <= (FB_MAX_ADDR as int)
}

/// Validate and relocate a 2D pitched guest physical-mode CE VID->VID copy
/// against `slice`.
///
/// Proves **SPEC I4** for pitched transfers (`line_cnt >= 1`):
/// * Rejects `line_len == 0`, `line_cnt == 0`, invalid slices, any `u64`
///   overflow in `(line_cnt - 1) * pitch + line_len`, or any source/destination
///   line reaching outside `[slice.base, slice.base + slice.size)`.
/// * On `Some((host_src, host_dst))`, EVERY line `0 <= k < line_cnt` on both
///   source and destination lies wholly inside `[slice.base, slice.base + slice.size)`
///   and below `FB_MAX_ADDR`.
pub fn plan_phys_ce_pitched_copy(
    slice: VramSlice,
    guest_src: u64,
    guest_dst: u64,
    line_len: u64,
    line_cnt: u64,
    src_pitch: u64,
    dst_pitch: u64,
) -> (r: Option<(u64, u64)>)
    ensures
        r.is_some() == (spec_slice_ok(slice)
            && line_len > 0
            && line_cnt > 0
            && (guest_src as int) + spec_pitched_span(line_len, line_cnt, src_pitch) <= (slice.size as int)
            && (guest_dst as int) + spec_pitched_span(line_len, line_cnt, dst_pitch) <= (slice.size as int)),
        match r {
            Some((host_src, host_dst)) => (host_src as int)
                == (slice.base as int) + (guest_src as int)
                && (host_dst as int) == (slice.base as int) + (guest_dst as int)
                && (forall|k: int|
                    0 <= k < line_cnt as int
                        ==> #[trigger] spec_pitched_line_in_slice(
                            slice, host_src, host_dst, src_pitch, dst_pitch, line_len, k,
                        )),
            None => true,
        },
{
    if !slice_ok(slice) {
        return None;
    }
    let src_span = match pitched_span(line_len, line_cnt, src_pitch) {
        Some(s) => s,
        None => return None,
    };
    let dst_span = match pitched_span(line_len, line_cnt, dst_pitch) {
        Some(s) => s,
        None => return None,
    };
    if !range_ok(guest_src, src_span, slice.size) || !range_ok(guest_dst, dst_span, slice.size) {
        return None;
    }
    let host_src = slice.base + guest_src;
    let host_dst = slice.base + guest_dst;
    proof {
        assert forall|k: int| 0 <= k < line_cnt as int implies #[trigger] spec_pitched_line_in_slice(
            slice, host_src, host_dst, src_pitch, dst_pitch, line_len, k,
        ) by {
            assert(0 <= k * (src_pitch as int) && k * (src_pitch as int) <= ((line_cnt as int) - 1) * (src_pitch as int))
                by (nonlinear_arith)
                requires
                    0 <= k,
                    k <= (line_cnt as int) - 1,
                    src_pitch >= 0,
            ;
            assert(0 <= k * (dst_pitch as int) && k * (dst_pitch as int) <= ((line_cnt as int) - 1) * (dst_pitch as int))
                by (nonlinear_arith)
                requires
                    0 <= k,
                    k <= (line_cnt as int) - 1,
                    dst_pitch >= 0,
            ;
        };
    }
    Some((host_src, host_dst))
}

} // verus!

impl Default for CeGuard {
    fn default() -> Self {
        Self::new()
    }
}
