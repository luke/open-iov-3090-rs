//! Verus-verified Native PF ReBAR Multi-PD0 BAR1 aperture partitioning.
//!
//! Models and formally proves the physical BAR1 aperture geometry and host-only
//! VRAM PT-pool partitioning used by `kmod/vgpu_rs_mdev.c` (`vgpu_hw_bar1_init`,
//! `mdev_bar1_slot_pd0_pa`, `mdev_sync_bar1_hw`):
//!
//! * **Native PF ReBAR mode (`bar1_phys_len >= 4 GiB`, `pool_bytes >= 16 MiB`):**
//!   - Leaves GSP-RM's `PD1[0]` (`[0 .. 512 MiB)`) 100% untouched.
//!   - Wires `PD1[1 ..= pd1_count]` (`pd1_count <= 12`) to host-only VRAM `PD0`
//!     pages inside the Verus RM-reserved `16 MiB` `bar1_vram_pt_pool`.
//!   - Maps up to **24 × 256 MiB** (`6 GiB` in `[512 MiB .. 6.5 GiB)` on 8 GiB BAR1,
//!     or **14 × 256 MiB** in `[512 MiB .. 4 GiB)` on 4 GiB BAR1) disjoint full-BAR1
//!     EPT windows — one complete 256 MiB BAR1 per VM up to `MAX_VMS = 24`.
//!   - Partitions the `16 MiB` Verus RM-reserved pool into three mutually disjoint
//!     regions:
//!     - `[0 .. 12.75 MiB)`: 24 per-VM PT regions (`544 KiB` = `512 KiB` `PT_SMALL` + `32 KiB` `PT_BIG`).
//!     - `[13 MiB .. 13 MiB + 48 KiB)`: 12 host-only VRAM `PD0` pages (`12 × 4 KiB`).
//!     - `[14 MiB .. 16 MiB)`: 2 MiB-aligned live hardware self-test scratch.
//! * **Legacy 256 MiB fallback (`256 MiB <= bar1_phys_len < 4 GiB`):**
//!   - Preserves the `3 × 64 MiB` EPT windows in `[64 MiB .. 256 MiB)` inside
//!     GSP-RM's `PD0[32..127]`, leaving `[0 .. 64 MiB)` untouched.
//!
//! Zero `assume`, zero `admit`, `#![no_std]`, `#![forbid(unsafe_code)]`.
#![allow(missing_docs, clippy::cast_lossless)]

use vstd::prelude::*;

verus! {

/// Full guest PCI BAR1 aperture size (256 MiB, required by Windows WDDM).
pub const BAR1_FULL_SLOT_BYTES: u64 = 0x1000_0000;
/// Legacy 256 MiB PF fallback EPT mmap window per VM (64 MiB).
pub const BAR1_LEGACY_SLOT_BYTES: u64 = 0x0400_0000;
/// Virtual address span covered by a single GA102 `PD0` page (256 × 2 MiB = 512 MiB).
pub const BAR1_PD0_SPAN_BYTES: u64 = 0x2000_0000;
/// Number of 2 MiB PD0 entries per 256 MiB full-BAR1 VM slot (256 MiB / 2 MiB = 128).
pub const BAR1_FULL_PD0_SLOTS: u32 = 128;
/// Number of 2 MiB PD0 entries per 64 MiB legacy VM slot (64 MiB / 2 MiB = 32).
pub const BAR1_LEGACY_PD0_SLOTS: u32 = 32;
/// Legacy starting PD0 entry index (leaves `[0 .. 64 MiB)` untouched for GSP-RM).
pub const BAR1_LEGACY_BASE_SLOT: u32 = 32;
/// Legacy maximum EPT BAR1 slots (`3 × 64 MiB` in `[64 MiB .. 256 MiB)`).
pub const BAR1_LEGACY_MAX_SLOTS: u32 = 3;
/// Minimum PF BAR1 length required for Native PF ReBAR Multi-PD0 mode (4 GiB).
pub const BAR1_REBAR_MIN_BYTES: u64 = 0x1_0000_0000;
/// First host-wired `PD1` index (`PD1[0]` is reserved untouched for GSP-RM).
pub const BAR1_REBAR_PD1_BASE: u32 = 1;
/// Maximum host-wired `PD1` entries (`PD1[1..=12]` = `6 GiB` = `24 × 256 MiB`).
pub const BAR1_REBAR_MAX_PD1: u32 = 12;
/// Maximum concurrent full-BAR1 EPT VM slots (`24` VMs).
pub const BAR1_REBAR_MAX_SLOTS: u32 = 24;
/// Required host-only Verus RM-reserved VRAM pool size for ReBAR mode (16 MiB).
pub const BAR1_REBAR_POOL_BYTES: u64 = 0x0100_0000;
/// Required host-only VRAM pool size for legacy fallback mode (2 MiB).
pub const BAR1_LEGACY_POOL_BYTES: u64 = 0x0020_0000;
/// Per-VM `PT_SMALL` region size in ReBAR mode (`128 × 4 KiB = 512 KiB`).
pub const BAR1_REBAR_PT_SMALL_BYTES: u64 = 0x0008_0000;
/// Per-VM `PT_BIG` region size in ReBAR mode (`128 × 256 B = 32 KiB`).
pub const BAR1_REBAR_PT_BIG_BYTES: u64 = 0x0000_8000;
/// Per-VM total PT pool stride in ReBAR mode (`512 KiB + 32 KiB = 544 KiB`).
pub const BAR1_REBAR_SLOT_PT_STRIDE: u64 = 0x0008_8000;
/// Offset of the 12 host-only VRAM `PD0` pages inside the `16 MiB` pool (`13 MiB`).
pub const BAR1_REBAR_PD0_POOL_OFF: u64 = 0x00D0_0000;
/// Offset of the 2 MiB-aligned self-test scratch region inside the `16 MiB` pool (`14 MiB`).
pub const BAR1_REBAR_SCRATCH_OFF: u64 = 0x00E0_0000;
/// Size of one `PD0` half covering 256 MiB (`128 × 16 B = 2048 B`).
pub const BAR1_FULL_PD0_HALF_BYTES: u64 = 0x0800;
/// Size of one 4 KiB GA102 `PD0` page (`256 × 16 B = 4096 B`).
pub const BAR1_PD0_PAGE_BYTES: u64 = 0x1000;

/// Validated physical BAR1 hardware partitioning mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bar1Layout {
    /// Physical PF BAR1 length in bytes.
    pub bar1_phys_len: u64,
    /// Host-only Verus RM-reserved PT pool size in bytes.
    pub pool_bytes: u64,
    /// `true` for Multi-PD0 ReBAR (`PD1[1..=pd1_count]`), `false` for legacy `PD1[0]`.
    pub rebar_mode: bool,
    /// Number of host-wired `PD1` entries (`1..=12` in ReBAR mode, `0` in legacy/disabled).
    pub pd1_count: u32,
    /// Number of disjoint EPT BAR1 VM slots (`0`, `3`, `14`, or `24` for standard BAR sizes).
    pub max_slots: u32,
    /// EPT mmap size per VM (`256 MiB` in ReBAR mode, `64 MiB` in legacy mode, `0` disabled).
    pub mmap_size: u64,
    /// Number of 2 MiB PD0 entries per VM (`128` in ReBAR, `32` in legacy, `0` disabled).
    pub pd0_slots: u32,
}

impl Bar1Layout {
    /// Layout invariant ensuring all derived BAR1 apertures and pool offsets are in-bounds
    /// and never overlap GSP-RM's reserved window.
    pub open spec fn well_formed(self) -> bool {
        if self.max_slots == 0 {
            !self.rebar_mode && self.pd1_count == 0 && self.mmap_size == 0 && self.pd0_slots == 0
        } else if self.rebar_mode {
            self.bar1_phys_len >= BAR1_REBAR_MIN_BYTES
                && self.pool_bytes >= BAR1_REBAR_POOL_BYTES
                && 1 <= self.pd1_count
                && self.pd1_count <= BAR1_REBAR_MAX_PD1
                && self.max_slots == self.pd1_count * 2
                && self.mmap_size == BAR1_FULL_SLOT_BYTES
                && self.pd0_slots == BAR1_FULL_PD0_SLOTS
                && BAR1_PD0_SPAN_BYTES as int + (self.max_slots as int) * (BAR1_FULL_SLOT_BYTES as int)
                    <= self.bar1_phys_len as int
        } else {
            self.bar1_phys_len >= BAR1_FULL_SLOT_BYTES
                && self.pool_bytes >= BAR1_LEGACY_POOL_BYTES
                && self.pd1_count == 0
                && self.max_slots == BAR1_LEGACY_MAX_SLOTS
                && self.mmap_size == BAR1_LEGACY_SLOT_BYTES
                && self.pd0_slots == BAR1_LEGACY_PD0_SLOTS
        }
    }
}

/// Compute the validated Phase C physical BAR1 layout for a given PF BAR1 size
/// and Verus RM-reserved PT pool size.
pub fn compute_bar1_layout(bar1_phys_len: u64, pool_bytes: u64) -> (l: Bar1Layout)
    ensures
        l.well_formed(),
        l.bar1_phys_len == bar1_phys_len,
        l.pool_bytes == pool_bytes,
        (bar1_phys_len >= 8 * 1024 * 1024 * 1024 && pool_bytes >= BAR1_REBAR_POOL_BYTES) ==> (
            l.rebar_mode && l.pd1_count == 12 && l.max_slots == 24
                && l.mmap_size == BAR1_FULL_SLOT_BYTES && l.pd0_slots == 128
        ),
        (bar1_phys_len == 4 * 1024 * 1024 * 1024 && pool_bytes >= BAR1_REBAR_POOL_BYTES) ==> (
            l.rebar_mode && l.pd1_count == 7 && l.max_slots == 14
                && l.mmap_size == BAR1_FULL_SLOT_BYTES && l.pd0_slots == 128
        ),
        (bar1_phys_len == BAR1_FULL_SLOT_BYTES && pool_bytes >= BAR1_LEGACY_POOL_BYTES) ==> (
            !l.rebar_mode && l.pd1_count == 0 && l.max_slots == 3
                && l.mmap_size == BAR1_LEGACY_SLOT_BYTES && l.pd0_slots == 32
        ),
{
    if bar1_phys_len >= BAR1_REBAR_MIN_BYTES && pool_bytes >= BAR1_REBAR_POOL_BYTES {
        let free_above_pd1_0: u64 = bar1_phys_len - BAR1_PD0_SPAN_BYTES;
        let avail_pd1_u64: u64 = free_above_pd1_0 / BAR1_PD0_SPAN_BYTES;
        let pd1_count: u32 = if avail_pd1_u64 > BAR1_REBAR_MAX_PD1 as u64 {
            BAR1_REBAR_MAX_PD1
        } else {
            avail_pd1_u64 as u32
        };
        proof {
            assert(BAR1_REBAR_MIN_BYTES == 8 * BAR1_PD0_SPAN_BYTES);
            assert(free_above_pd1_0 >= 7 * BAR1_PD0_SPAN_BYTES);
            assert(avail_pd1_u64 >= 7);
            assert(pd1_count <= avail_pd1_u64);
            assert((pd1_count as int) * (BAR1_PD0_SPAN_BYTES as int) <= free_above_pd1_0 as int)
                by (nonlinear_arith)
                requires
                    avail_pd1_u64 == free_above_pd1_0 / BAR1_PD0_SPAN_BYTES,
                    pd1_count as int <= avail_pd1_u64 as int,
                    BAR1_PD0_SPAN_BYTES == 512 * 1024 * 1024;
            assert((pd1_count * 2) as int * (BAR1_FULL_SLOT_BYTES as int)
                == (pd1_count as int) * (BAR1_PD0_SPAN_BYTES as int))
                by (nonlinear_arith)
                requires
                    BAR1_PD0_SPAN_BYTES == 2 * BAR1_FULL_SLOT_BYTES,
                    pd1_count <= 12;
        }
        Bar1Layout {
            bar1_phys_len,
            pool_bytes,
            rebar_mode: true,
            pd1_count,
            max_slots: pd1_count * 2,
            mmap_size: BAR1_FULL_SLOT_BYTES,
            pd0_slots: BAR1_FULL_PD0_SLOTS,
        }
    } else if bar1_phys_len >= BAR1_FULL_SLOT_BYTES && pool_bytes >= BAR1_LEGACY_POOL_BYTES {
        Bar1Layout {
            bar1_phys_len,
            pool_bytes,
            rebar_mode: false,
            pd1_count: 0,
            max_slots: BAR1_LEGACY_MAX_SLOTS,
            mmap_size: BAR1_LEGACY_SLOT_BYTES,
            pd0_slots: BAR1_LEGACY_PD0_SLOTS,
        }
    } else {
        Bar1Layout {
            bar1_phys_len,
            pool_bytes,
            rebar_mode: false,
            pd1_count: 0,
            max_slots: 0,
            mmap_size: 0,
            pd0_slots: 0,
        }
    }
}

/// Physical BAR1 aperture byte offset for VM slot `slot`.
///
/// Guarantees:
/// * In ReBAR mode: offset >= `512 MiB` (GSP-RM `PD1[0]` untouched) and
///   `off + 256 MiB <= bar1_phys_len`.
/// * In legacy mode: offset >= `64 MiB` (GSP-RM `PD0[0..32]` untouched) and
///   `off + 64 MiB <= bar1_phys_len`.
pub fn bar1_slot_hw_offset(layout: Bar1Layout, slot: u32) -> (res: Option<u64>)
    requires
        layout.well_formed(),
    ensures
        res.is_some() <==> slot < layout.max_slots,
        match res {
            Some(off) => {
                off as int + layout.mmap_size as int <= layout.bar1_phys_len as int
                    && if layout.rebar_mode {
                        off as int == BAR1_PD0_SPAN_BYTES as int + (slot as int) * (BAR1_FULL_SLOT_BYTES as int)
                            && off >= BAR1_PD0_SPAN_BYTES
                    } else {
                        off as int == BAR1_LEGACY_SLOT_BYTES as int + (slot as int) * (BAR1_LEGACY_SLOT_BYTES as int)
                            && off >= BAR1_LEGACY_SLOT_BYTES
                    }
            },
            None => slot >= layout.max_slots,
        },
{
    if slot >= layout.max_slots {
        return None;
    }
    if layout.rebar_mode {
        proof {
            assert(slot < 24);
            assert((slot as int + 1) * (BAR1_FULL_SLOT_BYTES as int)
                <= (layout.max_slots as int) * (BAR1_FULL_SLOT_BYTES as int))
                by (nonlinear_arith)
                requires
                    slot < layout.max_slots,
                    layout.max_slots <= 24,
                    BAR1_FULL_SLOT_BYTES == 256 * 1024 * 1024;
        }
        Some(BAR1_PD0_SPAN_BYTES + (slot as u64) * BAR1_FULL_SLOT_BYTES)
    } else {
        proof {
            assert(slot < 3);
            assert((slot as u64) * BAR1_LEGACY_SLOT_BYTES <= 2 * BAR1_LEGACY_SLOT_BYTES)
                by (nonlinear_arith)
                requires slot < 3, BAR1_LEGACY_SLOT_BYTES == 0x0400_0000;
        }
        Some(BAR1_LEGACY_SLOT_BYTES + (slot as u64) * BAR1_LEGACY_SLOT_BYTES)
    }
}

/// Host-only VRAM `PD0` location for a ReBAR VM slot: returns `(pd1_idx, pool_byte_off)`
/// where `pd1_idx` is in `1..=layout.pd1_count` (strictly preserving `PD1[0]`) and
/// `[pool_byte_off, pool_byte_off + 2048)` lies inside `[13 MiB, 14 MiB)`.
pub fn rebar_slot_pd0_location(layout: Bar1Layout, slot: u32) -> (res: Option<(u32, u64)>)
    requires
        layout.well_formed(),
    ensures
        res.is_some() <==> (layout.rebar_mode && slot < layout.max_slots),
        match res {
            Some((pd1_idx, off)) => {
                BAR1_REBAR_PD1_BASE <= pd1_idx
                    && pd1_idx <= layout.pd1_count
                    && pd1_idx == BAR1_REBAR_PD1_BASE + slot / 2
                    && off as int == BAR1_REBAR_PD0_POOL_OFF as int
                        + ((slot / 2) as int) * (BAR1_PD0_PAGE_BYTES as int)
                        + ((slot % 2) as int) * (BAR1_FULL_PD0_HALF_BYTES as int)
                    && BAR1_REBAR_PD0_POOL_OFF <= off
                    && off as int + BAR1_FULL_PD0_HALF_BYTES as int <= BAR1_REBAR_SCRATCH_OFF as int
            },
            None => !layout.rebar_mode || slot >= layout.max_slots,
        },
{
    if !layout.rebar_mode || slot >= layout.max_slots {
        return None;
    }
    let pd0_page: u32 = slot / 2;
    let half: u32 = slot % 2;
    let pd1_idx: u32 = BAR1_REBAR_PD1_BASE + pd0_page;
    let off: u64 = BAR1_REBAR_PD0_POOL_OFF
        + (pd0_page as u64) * BAR1_PD0_PAGE_BYTES
        + (half as u64) * BAR1_FULL_PD0_HALF_BYTES;
    Some((pd1_idx, off))
}

/// Host-only VRAM `PT_SMALL` and `PT_BIG` pool byte offsets for a ReBAR VM slot.
///
/// Guarantees:
/// * `pt_small` is 4 KiB-aligned (`512 KiB` span), `pt_big` is 256 B-aligned (`32 KiB` span).
/// * Both lie strictly inside `[0 .. 13 MiB)`, disjoint from the `PD0` pages (`[13 MiB .. 14 MiB)`)
///   and the self-test scratch (`[14 MiB .. 16 MiB)`).
pub fn rebar_slot_pt_pool_offsets(layout: Bar1Layout, slot: u32) -> (res: Option<(u64, u64)>)
    requires
        layout.well_formed(),
    ensures
        res.is_some() <==> (layout.rebar_mode && slot < layout.max_slots),
        match res {
            Some((pt_small, pt_big)) => {
                pt_small as int == (slot as int) * (BAR1_REBAR_SLOT_PT_STRIDE as int)
                    && pt_big as int == pt_small as int + BAR1_REBAR_PT_SMALL_BYTES as int
                    && pt_small % 4096 == 0
                    && pt_big % 256 == 0
                    && pt_big as int + BAR1_REBAR_PT_BIG_BYTES as int <= BAR1_REBAR_PD0_POOL_OFF as int
            },
            None => !layout.rebar_mode || slot >= layout.max_slots,
        },
{
    if !layout.rebar_mode || slot >= layout.max_slots {
        return None;
    }
    let pt_small: u64 = (slot as u64) * BAR1_REBAR_SLOT_PT_STRIDE;
    let pt_big: u64 = pt_small + BAR1_REBAR_PT_SMALL_BYTES;
    Some((pt_small, pt_big))
}

/// Spec helper: two half-open intervals `[a, a + len_a)` and `[b, b + len_b)` are disjoint.
pub open spec fn intervals_disjoint(a: int, len_a: int, b: int, len_b: int) -> bool {
    a + len_a <= b || b + len_b <= a
}

/// Theorem: For any well-formed BAR1 layout and any two distinct VM slots `s1 != s2`,
/// their physical BAR1 EPT apertures are strictly disjoint and strictly disjoint from
/// GSP-RM's reserved region (`[0 .. 512 MiB)` in ReBAR mode, `[0 .. 64 MiB)` in legacy mode).
pub proof fn lemma_bar1_apertures_disjoint_and_preserve_gsp(
    layout: Bar1Layout,
    s1: u32,
    s2: u32,
)
    requires
        layout.well_formed(),
        s1 < layout.max_slots,
        s2 < layout.max_slots,
        s1 != s2,
    ensures
        ({
            let base = if layout.rebar_mode { BAR1_PD0_SPAN_BYTES as int } else { BAR1_LEGACY_SLOT_BYTES as int };
            let stride = layout.mmap_size as int;
            let o1 = base + (s1 as int) * stride;
            let o2 = base + (s2 as int) * stride;
            intervals_disjoint(o1, stride, o2, stride)
                && intervals_disjoint(0, base, o1, stride)
                && intervals_disjoint(0, base, o2, stride)
                && o1 + stride <= layout.bar1_phys_len as int
                && o2 + stride <= layout.bar1_phys_len as int
        }),
{
    let base = if layout.rebar_mode { BAR1_PD0_SPAN_BYTES as int } else { BAR1_LEGACY_SLOT_BYTES as int };
    let stride = layout.mmap_size as int;
    assert(stride > 0);
    if s1 < s2 {
        assert((s1 as int) * stride + stride <= (s2 as int) * stride) by (nonlinear_arith)
            requires s1 < s2, stride > 0;
    } else {
        assert((s2 as int) * stride + stride <= (s1 as int) * stride) by (nonlinear_arith)
            requires s2 < s1, stride > 0;
    }
    assert((s1 as int) * stride + stride <= (layout.max_slots as int) * stride) by (nonlinear_arith)
        requires s1 < layout.max_slots, stride > 0;
    assert((s2 as int) * stride + stride <= (layout.max_slots as int) * stride) by (nonlinear_arith)
        requires s2 < layout.max_slots, stride > 0;
    assert(base + (layout.max_slots as int) * stride <= layout.bar1_phys_len as int);
}

/// Theorem: For any well-formed ReBAR layout and any two distinct VM slots `s1 != s2`,
/// their host VRAM `PD0` halves AND their host VRAM `PT_SMALL`/`PT_BIG` pool slices
/// are pairwise disjoint, disjoint from each other's regions, disjoint from the 2 MiB
/// self-test scratch (`[14 MiB .. 16 MiB)`), and fit cleanly inside the 16 MiB
/// Verus RM-reserved pool.
pub proof fn lemma_rebar_pool_strict_isolation(
    layout: Bar1Layout,
    s1: u32,
    s2: u32,
)
    requires
        layout.well_formed(),
        layout.rebar_mode,
        s1 < layout.max_slots,
        s2 < layout.max_slots,
        s1 != s2,
    ensures
        ({
            let pt1 = (s1 as int) * (BAR1_REBAR_SLOT_PT_STRIDE as int);
            let pt2 = (s2 as int) * (BAR1_REBAR_SLOT_PT_STRIDE as int);
            let pd0_1 = BAR1_REBAR_PD0_POOL_OFF as int
                + ((s1 / 2) as int) * (BAR1_PD0_PAGE_BYTES as int)
                + ((s1 % 2) as int) * (BAR1_FULL_PD0_HALF_BYTES as int);
            let pd0_2 = BAR1_REBAR_PD0_POOL_OFF as int
                + ((s2 / 2) as int) * (BAR1_PD0_PAGE_BYTES as int)
                + ((s2 % 2) as int) * (BAR1_FULL_PD0_HALF_BYTES as int);
            let scratch_len = (BAR1_REBAR_POOL_BYTES - BAR1_REBAR_SCRATCH_OFF) as int;
            // Pairwise PT-slice disjointness
            intervals_disjoint(pt1, BAR1_REBAR_SLOT_PT_STRIDE as int, pt2, BAR1_REBAR_SLOT_PT_STRIDE as int)
                // Pairwise PD0-half disjointness
                && intervals_disjoint(pd0_1, BAR1_FULL_PD0_HALF_BYTES as int, pd0_2, BAR1_FULL_PD0_HALF_BYTES as int)
                // PT slices disjoint from PD0 pages and self-test scratch
                && intervals_disjoint(pt1, BAR1_REBAR_SLOT_PT_STRIDE as int, pd0_1, BAR1_FULL_PD0_HALF_BYTES as int)
                && intervals_disjoint(pt1, BAR1_REBAR_SLOT_PT_STRIDE as int, BAR1_REBAR_SCRATCH_OFF as int, scratch_len)
                && intervals_disjoint(pd0_1, BAR1_FULL_PD0_HALF_BYTES as int, BAR1_REBAR_SCRATCH_OFF as int, scratch_len)
                // All inside the 16 MiB Verus RM-reserved pool
                && pt1 + BAR1_REBAR_SLOT_PT_STRIDE as int <= layout.pool_bytes as int
                && pd0_1 + BAR1_FULL_PD0_HALF_BYTES as int <= layout.pool_bytes as int
                && BAR1_REBAR_SCRATCH_OFF as int + scratch_len <= layout.pool_bytes as int
        }),
{
    assert((s1 / 2) * 2 + (s1 % 2) == s1);
    assert((s2 / 2) * 2 + (s2 % 2) == s2);
}

} // verus!
