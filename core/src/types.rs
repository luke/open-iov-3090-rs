//! Shared isolation types and constants for `vgpu-core` and `vgpu-hw`.
//!
//! Kept minimal and `Copy` so both Verus-verified pure logic (`vgpu-core`)
//! and the hardware/channel layers (`vgpu-hw`, `vgpu-ffi`) share one exact
//! vocabulary without `std` or allocation.
#![allow(missing_docs)]

use vstd::prelude::*;

verus! {

/// 4 KiB page size.
pub const PAGE_4K: u64 = 0x1000;
/// Bitmask for 4 KiB alignment (`PAGE_4K - 1`).
pub const PAGE_4K_MASK: u64 = 0xfff;
/// 64 KiB big page size.
pub const PAGE_64K: u64 = 0x1_0000;
/// Bitmask for 64 KiB alignment (`PAGE_64K - 1`).
pub const PAGE_64K_MASK: u64 = 0xffff;
/// 2 MiB window / slice block granularity.
pub const WIN_2M: u64 = 0x20_0000;
/// Bitmask for 2 MiB alignment (`WIN_2M - 1`).
pub const WIN_2M_MASK: u64 = 0x1f_ffff;
/// 2^37 bytes: GMMU VER2 25-bit `ADDRESS_VID` ceiling (128 GiB).
pub const FB_MAX_ADDR: u64 = 1u64 << 37;

/// Host reserved VA hole start (4 GiB). No mirror leaf may land in
/// `[HOST_VA_HOLE_START, HOST_VA_HOLE_END)` (SPEC invariant I2).
pub const HOST_VA_HOLE_START: u64 = 0x1_0000_0000;
/// Host reserved VA hole end (4.5 GiB).
pub const HOST_VA_HOLE_END: u64 = 0x1_2000_0000;

/// Per-VM identifier (0 is reserved for "no owner / host").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VmId(pub u32);

/// Monotonic generation counter preventing ABA / stale-handle reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Generation(pub u64);

/// Pair `(VmId, Generation)` keying every per-VM table (SPEC invariant I5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OwnerKey {
    /// Owning VM id (non-zero for live guests).
    pub vm: VmId,
    /// Incarnation / generation of the owning VM.
    pub generation: Generation,
}

/// Verified structural equality for [`OwnerKey`].
pub fn owner_eq(a: OwnerKey, b: OwnerKey) -> (r: bool)
    ensures
        r == (a == b),
{
    a.vm.0 == b.vm.0 && a.generation.0 == b.generation.0
}

/// Contiguous, 2 MiB-aligned VRAM slice allocated to a single VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramSlice {
    /// Physical framebuffer base address on GA102 (2 MiB aligned, non-zero).
    pub base: u64,
    /// Size in bytes (2 MiB aligned, non-zero).
    pub size: u64,
}

/// Spec: `sl` is a valid, 2 MiB-aligned non-zero slice wholly below `2^37`.
pub open spec fn spec_slice_ok(sl: VramSlice) -> bool {
    sl.base != 0
        && sl.size != 0
        && (sl.base & WIN_2M_MASK) == 0
        && (sl.size & WIN_2M_MASK) == 0
        && sl.size <= FB_MAX_ADDR
        && sl.base <= FB_MAX_ADDR - sl.size
}

/// Runtime check matching `spec_slice_ok` and `vgsp_vl_slice_ok`.
pub fn slice_ok(sl: VramSlice) -> (r: bool)
    ensures
        r == spec_slice_ok(sl),
{
    if sl.base == 0 || sl.size == 0 {
        return false;
    }
    let b = sl.base;
    let s = sl.size;
    proof {
        assert(((b | s) & WIN_2M_MASK == 0) <==> ((b & WIN_2M_MASK == 0) && (s & WIN_2M_MASK == 0))) by (bit_vector);
    }
    if ((b | s) & WIN_2M_MASK) != 0 {
        return false;
    }
    sl.size <= FB_MAX_ADDR && sl.base <= FB_MAX_ADDR - sl.size
}

/// Spec: `[va, va + len)` overlaps the host VA hole `[4 GiB, 4.5 GiB)`.
pub open spec fn spec_in_host_va_hole(va: u64, len: u64) -> bool {
    let end: int = va as int + len as int;
    len > 0 && (va as int) < (HOST_VA_HOLE_END as int) && end > (HOST_VA_HOLE_START as int)
}

/// Runtime check: returns `true` iff `[va, va + len)` touches `[4 GiB, 4.5 GiB)`.
/// Wrap-safe (any overflow `va + len > u64::MAX` is treated conservatively as forbidden).
pub fn touches_host_va_hole(va: u64, len: u64) -> (r: bool)
    ensures
        va as int + len as int <= u64::MAX as int ==> r == spec_in_host_va_hole(va, len),
        va as int + len as int > u64::MAX as int ==> r,
{
    if len == 0 {
        return false;
    }
    match va.checked_add(len) {
        None => true,
        Some(end) => va < HOST_VA_HOLE_END && end > HOST_VA_HOLE_START,
    }
}

/// 2 MiB window hole check: returns `true` iff the 2 MiB window at `va_2m`
/// lies inside `[4 GiB, 4.5 GiB)`.
pub fn window_in_host_va_hole(va_2m: u64) -> (r: bool)
    ensures
        (va_2m & WIN_2M_MASK) == 0 && va_2m <= u64::MAX - WIN_2M
            ==> r == spec_in_host_va_hole(va_2m, WIN_2M),
{
    touches_host_va_hole(va_2m, WIN_2M)
}

} // verus!
