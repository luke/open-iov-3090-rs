//! Shared hardware and execution-backend trait contracts.
//!
//! This module is the stable boundary enabling parallel development across
//! `vgpu-core` (Verus proofs), host bring-up (`Mmio`/`Dma`/`Clock`/`GspQueue`),
//! guest emulation, and both channel execution flavors (`Forward` vs `Verbatim`).

use vgpu_core::types::{OwnerKey, VramSlice};

/// Error returned by hardware or channel operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwError {
    /// Board is in a dirty state (WPR2_HI != 0 or RISC-V active before claim).
    DirtyBoard,
    /// Unsupported chip or firmware version (GA102 + 570.144 only).
    UnsupportedHardware,
    /// PRI error sentinel (`0xbadfxxxx`) observed on a critical register read.
    PriError,
    /// Operation timed out while polling hardware state.
    Timeout,
    /// Firmware or GSP-RM returned an error status.
    GspStatus(u32),
    /// Buffer or queue capacity exceeded.
    BufferTooSmall,
    /// Checksum, signature, or framing violation in a queue element.
    BadProtocol,
    /// Invalid or out-of-range guest parameter / handle / slice offset.
    InvalidParam,
    /// Requested channel or resource belongs to a different VM/generation.
    StaleOwner,
    /// Operation denied by the allow-list or privilege policy.
    Denied,
    /// Teardown or release could not be confirmed; slice must be quarantined.
    QuarantineRequired,
}

/// BAR0 / PCI MMIO register access abstraction.
pub trait Mmio {
    /// Read a 32-bit register at byte offset `off` inside BAR0.
    fn read32(&self, off: u32) -> u32;
    /// Write a 32-bit register at byte offset `off` inside BAR0.
    fn write32(&mut self, off: u32, val: u32);
}

/// Host DMA-coherent buffer handle (backed by kernel DMA alloc or simulator RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBuf {
    /// Device-visible DMA physical address.
    pub dma_addr: u64,
    /// Byte length of the allocation.
    pub len: u32,
    /// Opaque allocator token.
    pub id: u32,
}

/// DMA memory allocator and CPU-side read/write accessor.
pub trait Dma {
    /// Allocate a zeroed DMA-coherent buffer of `len` bytes aligned to `align`.
    fn alloc(&mut self, len: u32, align: u32) -> Result<DmaBuf, HwError>;
    /// Free a previously allocated DMA buffer.
    fn free(&mut self, buf: DmaBuf);
    /// Write `data` into `buf` at `off`.
    fn write(&mut self, buf: DmaBuf, off: u32, data: &[u8]) -> Result<(), HwError>;
    /// Read `out.len()` bytes from `buf` at `off`.
    fn read(&self, buf: DmaBuf, off: u32, out: &mut [u8]) -> Result<(), HwError>;
}

/// Monotonic / wall-clock time source (for PTIMER seed and poll timeouts).
pub trait Clock {
    /// Current wall-clock timestamp in nanoseconds (for PTIMER).
    fn wall_time_ns(&self) -> u64;
    /// Monotonic elapsed time in microseconds (for timeouts).
    fn mono_us(&self) -> u64;
    /// Delay / sleep `us` microseconds.
    fn delay_us(&mut self, us: u64);
}

/// Transport-level GSP command / status queue abstraction.
pub trait GspQueue {
    /// Enqueue one framed command record (4 KiB element aligned) and ring doorbell.
    fn submit(&mut self, record: &[u8]) -> Result<(), HwError>;
    /// Pop the next status queue record into `out`, returning its byte length if present.
    fn poll_status(&mut self, out: &mut [u8]) -> Result<Option<usize>, HwError>;
}

/// Which channel execution flavor is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendFlavor {
    /// Flavor 1: forward guest `0xc56f`/`0xc7c0`/`0xc7b5`/`PROMOTE_CTX` directly to GSP-RM.
    Forward,
    /// Flavor 2: host-built `USER + DENY_PHYS_CE` verbatim lanes copying guest GPFIFO 1:1.
    Verbatim,
}

/// Parameters describing a guest channel allocation request (already bounds-checked).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelCreateReq {
    /// Owning VM and generation.
    pub owner: OwnerKey,
    /// Owning VM's VRAM slice.
    pub slice: VramSlice,
    /// Guest RM handle of the channel object.
    pub guest_chan_handle: u32,
    /// Guest RM handle of the parent TSG / VAS.
    pub guest_vas_handle: u32,
    /// Host mirror VAS handle on GSP-RM.
    pub host_vas_handle: u32,
    /// Guest GPFIFO base VA (in the mirrored VAS).
    pub gpfifo_va: u64,
    /// Guest GPFIFO entry count.
    pub gpfifo_entries: u32,
    /// Guest USERD offset inside the slice (already computed using GA10x bit-23 rule).
    pub guest_userd_slice_off: u64,
    /// True for compute/GR (`0xc7c0`), false for virtual CE (`0xc7b5`).
    pub is_gr: bool,
}

/// Handle returned when a channel is created on a [`ChannelBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendChannelId {
    /// Backend-internal channel slot index.
    pub slot: u16,
    /// Host work-submit token (for `0xBB0090` doorbell).
    pub host_token: u32,
}

/// One guest GPFIFO submission burst (for Flavor 2 verbatim replay or diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpfifoEntry {
    /// Raw 64-bit GPFIFO word from guest memory.
    pub raw: u64,
}

/// Unified channel execution trait implemented by both **Flavor 1** (RM-forwarded)
/// and **Flavor 2** (verbatim host lanes) so both share the exact same verified
/// core, VRAM slice allocator, mirror VAS, and guest RPC front-end.
pub trait ChannelBackend {
    /// Identify which execution flavor this backend implements.
    fn flavor(&self) -> BackendFlavor;

    /// Allocate and bind a channel on the host GPU for `req`.
    fn create_channel(&mut self, req: &ChannelCreateReq) -> Result<BackendChannelId, HwError>;

    /// Handle a guest doorbell ring (`0xBB0090` / `0x810090`) for `chan`,
    /// providing the guest's current `gp_put` and (for Flavor 2) newly queued entries.
    fn on_doorbell(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
        guest_gp_put: u32,
        entries: &[GpfifoEntry],
    ) -> Result<(), HwError>;

    /// Poll for completed work; returns the retired `guest_gp_get` if a burst retired.
    fn poll_retirement(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<Option<u32>, HwError>;

    /// Preempt and quiesce the channel during VM teardown.
    /// Must confirm quiescence before returning `Ok(())`, else return `QuarantineRequired`.
    fn preempt_and_destroy(
        &mut self,
        owner: OwnerKey,
        chan: BackendChannelId,
    ) -> Result<(), HwError>;
}
