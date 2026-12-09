//! Shared hardware trait contracts.
//!
//! This module is the stable boundary connecting `vgpu-core` (Verus proofs),
//! host bring-up (`Mmio`/`Dma`/`Clock`/`GspQueue`), and guest emulation.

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
