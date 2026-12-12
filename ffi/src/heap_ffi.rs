//! C ABI exports for M4: Verus-verified [`FbHeap`] VRAM slice allocator and
//! GA102 (`570.144`) host RM discovery RPCs (`SET_GUEST_SYSTEM_INFO`,
//! `GET_GSP_STATIC_INFO`, `NV01_ROOT`/`NV01_DEVICE_0`/`NV20_SUBDEVICE_0`,
//! `FB_GET_FB_REGION_INFO`, `FREE`).

use core::mem::size_of;
use core::ptr;

use vgpu_core::fbheap::{BLOCK_SIZE, BlockState, FbHeap, FbHeapError, MAX_SLICES, ScrubTicket, SliceHandle};
use vgpu_core::types::{Generation, OwnerKey, VmId, VramSlice};

use vgpu_hw::rm_client::{
    CTRL_FB_GET_FB_REGION_INFO, FB_REGION_INFO_PARAMS_SIZE, FB_REGION_MAX_ENTRIES,
    GSP_STATIC_INFO_MIN_SIZE, SET_GUEST_SYS_INFO_SIZE, decode_fb_region_info,
    decode_gsp_static_info, encode_alloc_device, encode_alloc_root, encode_alloc_subdevice,
    encode_rm_control, encode_rm_free, encode_set_guest_system_info,
};
use vgpu_hw::rpc_codec::{
    ALLOC_HDR_SIZE, CTRL_HDR_SIZE, FN_FREE, FN_GET_GSP_STATIC_INFO, FN_GSP_RM_ALLOC,
    FN_GSP_RM_CONTROL, FN_SET_GUEST_SYSTEM_INFO, RECORD_PAYLOAD_OFF, read_le_u32,
};

use crate::{
    CClock, CMmio, CQueue, VGPU_ERR_BUF_TOO_SMALL, VGPU_ERR_DENIED, VGPU_ERR_DIRTY_BOARD,
    VGPU_ERR_GSP_STATUS, VGPU_ERR_INVAL, VGPU_ERR_PRI, VGPU_ERR_STALE_OWNER, VGPU_OK,
    VgpuClockOps, VgpuHostBoot, VgpuMmioOps, VgpuQueueOps, fsm_mut, map_hw_error,
};

/// Maximum 2 MiB blocks stored in [`VgpuFbHeap`] (65,536 blocks = 128 GiB VRAM,
/// matching `vgpu_core::fbheap::MAX_BLOCKS` so 48 GiB A6000/A40 and 96 GiB RTX PRO 6000 work).
/// Bounded to 8 blocks under `#[cfg(kani)]` so CBMC verifies the full real `vgpu_fbheap_init`
/// + lifecycle FFI wrappers without unrolling 65,536-element array copies.
#[cfg(not(kani))]
const HEAP_MAX_BLOCKS_128G: usize = 65_536;
#[cfg(kani)]
const HEAP_MAX_BLOCKS_128G: usize = 8;

/// Magic sentinel proving [`VgpuFbHeap`] was initialized via [`vgpu_fbheap_init`].
const VGPU_FBHEAP_MAGIC: u64 = 0x5647_5055_4845_4150;

/// RPC reply timeout for M4 host RM discovery and client-teardown calls (30 s).
const RM_RPC_TIMEOUT_US: u64 = 30_000_000;

/// Heap-allocated opaque storage holding the Verus-verified [`FbHeap`] plus
/// its per-2 MiB block state and owner arrays (supports up to 128 GiB VRAM).
#[repr(C)]
pub struct VgpuFbHeap {
    magic: u64,
    heap: FbHeap,
    bstate: [BlockState; HEAP_MAX_BLOCKS_128G],
    bowner: [u8; HEAP_MAX_BLOCKS_128G],
}

#[cfg(kani)]
impl VgpuFbHeap {
    pub(crate) fn uninit_for_kani() -> Self {
        Self {
            magic: 0,
            heap: FbHeap::init(),
            bstate: [BlockState::Reserved; HEAP_MAX_BLOCKS_128G],
            bowner: [0u8; HEAP_MAX_BLOCKS_128G],
        }
    }

    pub(crate) fn built_for_kani() -> Self {
        let mut heap = FbHeap::init();
        let mut bstate = [BlockState::Reserved; HEAP_MAX_BLOCKS_128G];
        let mut bowner = [0u8; HEAP_MAX_BLOCKS_128G];
        heap.built = true;
        heap.nblocks = 8;
        heap.usable_first = 1;
        heap.usable_end = 8;
        bstate[1] = BlockState::FreeDirty;
        bstate[2] = BlockState::Quarantined;
        bstate[3] = BlockState::FreeDirty;
        bstate[4] = BlockState::FreeDirty;
        bstate[5] = BlockState::FreeDirty;
        bstate[6] = BlockState::FreeDirty;
        bstate[7] = BlockState::FreeDirty;
        let _ = &mut bowner;
        Self {
            magic: VGPU_FBHEAP_MAGIC,
            heap,
            bstate,
            bowner,
        }
    }

    pub(crate) fn clean_for_kani() -> Self {
        let mut s = Self::built_for_kani();
        s.bstate[3] = BlockState::FreeClean;
        s.bstate[4] = BlockState::FreeClean;
        s.bstate[5] = BlockState::FreeClean;
        s.bstate[6] = BlockState::FreeClean;
        s
    }

    pub(crate) fn assigned_for_kani() -> (Self, VgpuSliceHandle) {
        let mut s = Self::clean_for_kani();
        let owner = OwnerKey {
            vm: VmId(1),
            generation: Generation(1),
        };
        s.heap.slices[0].live = true;
        s.heap.slices[0].releasing = false;
        s.heap.slices[0].first = 3;
        s.heap.slices[0].n = 2;
        s.heap.slices[0].owner = owner;
        s.bstate[3] = BlockState::Assigned;
        s.bstate[4] = BlockState::Assigned;
        s.bowner[3] = 1;
        s.bowner[4] = 1;
        let sh = VgpuSliceHandle {
            slot: 0,
            vm_id: 1,
            generation: 1,
            epoch: s.heap.epoch,
            base: 3 * BLOCK_SIZE,
            size: 2 * BLOCK_SIZE,
        };
        (s, sh)
    }
}

/// C-layout mirror of [`SliceHandle`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuSliceHandle {
    /// Slot index inside [`FbHeap`].
    pub slot: u32,
    /// Owning VM ID.
    pub vm_id: u32,
    /// Owning VM generation.
    pub generation: u64,
    /// Heap incarnation epoch.
    pub epoch: u64,
    /// 2 MiB-aligned VRAM physical slice base.
    pub base: u64,
    /// 2 MiB-aligned VRAM physical slice size in bytes.
    pub size: u64,
}

/// C-layout mirror of [`ScrubTicket`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuScrubTicket {
    /// Scrub slot index.
    pub slot: u32,
    /// First 2 MiB block index.
    pub first_block: u32,
    /// Number of contiguous 2 MiB blocks.
    pub block_count: u32,
    /// Explicit padding.
    pub reserved: u32,
    /// Monotonic ticket ID.
    pub ticket: u64,
    /// Heap incarnation epoch.
    pub epoch: u64,
}

/// C-layout summary decoded from `GET_GSP_STATIC_INFO` (`fn 65`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuGspStaticInfo {
    /// Total framebuffer length in bytes.
    pub fb_length: u64,
    /// BAR1 page directory base.
    pub bar1_pde_base: u64,
    /// BAR2 page directory base.
    pub bar2_pde_base: u64,
    /// Bottom of GSP reserved region.
    pub fw_wpr_nonwpr_start: u64,
    /// FRTS offset.
    pub fw_wpr_frts_offset: u64,
    /// FB bus width (bits).
    pub fb_bus_width: u32,
    /// FB RAM type enum.
    pub fb_ram_type: u32,
    /// L2 cache size in bytes.
    pub l2_cache_size: u32,
    /// Internal RM client handle.
    pub h_internal_client: u32,
    /// Internal RM device handle.
    pub h_internal_device: u32,
    /// Internal RM subdevice handle.
    pub h_internal_subdevice: u32,
    /// NUL-terminated GPU name string.
    pub gpu_name: [u8; 64],
}

/// C-layout FB region entry from `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuFbRegion {
    /// Physical FB start address (inclusive).
    pub base: u64,
    /// Physical FB limit address (inclusive).
    pub limit: u64,
    /// Reserved bytes.
    pub reserved: u64,
    /// Performance metric.
    pub performance: u32,
    /// Supports compression.
    pub support_compressed: u8,
    /// Supports ISO display.
    pub support_iso: u8,
    /// Hardware-protected region (WPR/VPR/FRTS).
    pub is_protected: u8,
    /// Explicit padding.
    pub pad: u8,
}

/// C-layout result of `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuFbRegionInfo {
    /// Number of valid entries in `regions`.
    pub num_regions: u32,
    /// Explicit padding.
    pub reserved: u32,
    /// Decoded FB regions.
    pub regions: [VgpuFbRegion; FB_REGION_MAX_ENTRIES],
}

const fn map_heap_err(e: FbHeapError) -> i32 {
    match e {
        FbHeapError::Inval => VGPU_ERR_INVAL,
        FbHeapError::NoSpace => VGPU_ERR_BUF_TOO_SMALL,
        FbHeapError::Stale => VGPU_ERR_STALE_OWNER,
        FbHeapError::Busy => VGPU_ERR_DIRTY_BOARD,
        FbHeapError::Io => VGPU_ERR_PRI,
    }
}

#[allow(unsafe_code)]
unsafe fn heap_mut<'a>(ptr_h: *mut VgpuFbHeap) -> Result<&'a mut VgpuFbHeap, i32> {
    if ptr_h.is_null() || !ptr_h.is_aligned() {
        return Err(VGPU_ERR_INVAL);
    }
    #[allow(unsafe_code)]
    // SAFETY: Non-null and aligned checked above; caller holds exclusive access.
    let h = unsafe { &mut *ptr_h };
    if h.magic != VGPU_FBHEAP_MAGIC {
        return Err(VGPU_ERR_INVAL);
    }
    Ok(h)
}

#[allow(unsafe_code)]
unsafe fn heap_ref<'a>(ptr_h: *const VgpuFbHeap) -> Result<&'a VgpuFbHeap, i32> {
    if ptr_h.is_null() || !ptr_h.is_aligned() {
        return Err(VGPU_ERR_INVAL);
    }
    #[allow(unsafe_code)]
    // SAFETY: Non-null and aligned checked above; caller holds shared access.
    let h = unsafe { &*ptr_h };
    if h.magic != VGPU_FBHEAP_MAGIC {
        return Err(VGPU_ERR_INVAL);
    }
    Ok(h)
}

fn slice_handle_from_c(h: VgpuSliceHandle) -> Result<SliceHandle, i32> {
    let slot = usize::try_from(h.slot).map_err(|_| VGPU_ERR_INVAL)?;
    Ok(SliceHandle {
        slot,
        slice: VramSlice {
            base: h.base,
            size: h.size,
        },
        owner: OwnerKey {
            vm: VmId(h.vm_id),
            generation: Generation(h.generation),
        },
        epoch: h.epoch,
    })
}

fn scrub_ticket_from_c(t: VgpuScrubTicket) -> Result<ScrubTicket, i32> {
    let slot = usize::try_from(t.slot).map_err(|_| VGPU_ERR_INVAL)?;
    Ok(ScrubTicket {
        slot,
        ticket: t.ticket,
        first: t.first_block,
        count: t.block_count,
        epoch: t.epoch,
    })
}

// ---------------------------------------------------------------------------
// Verus-verified FbHeap FFI exports
// ---------------------------------------------------------------------------

/// Returns the required allocation size in bytes for [`VgpuFbHeap`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_fbheap_storage_size() -> usize {
    size_of::<VgpuFbHeap>()
}

/// Returns the exact number of contiguous `slice_bytes` slices currently allocatable
/// from `FreeClean` runs in [`VgpuFbHeap`], bounded by remaining `MAX_SLICES` slots.
/// Automatically excludes live slices, fragmented runs smaller than `slice_bytes`,
/// dirty/scrubbing blocks, and quarantined blocks.
///
/// # Safety
/// `storage` must point to an initialized [`VgpuFbHeap`] (or null, which returns `0`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_avail_slices_v1(
    storage: *const VgpuFbHeap,
    slice_bytes: u64,
) -> u32 {
    // SAFETY: Validated non-null, aligned, and magic-checked in `heap_ref`.
    let Ok(st) = (unsafe { heap_ref(storage) }) else {
        return 0;
    };
    if !st.heap.built
        || st.heap.poisoned
        || slice_bytes == 0
        || (slice_bytes & (BLOCK_SIZE - 1)) != 0
    {
        return 0;
    }
    let Ok(need_blocks) = u32::try_from(slice_bytes / BLOCK_SIZE) else {
        return 0;
    };
    if need_blocks == 0 {
        return 0;
    }
    let mut free_slots: u32 = 0;
    let mut s: usize = 0;
    while s < MAX_SLICES {
        if let Some(entry) = st.heap.slices.get(s)
            && !entry.live
        {
            free_slots = free_slots.saturating_add(1);
        }
        s = s.saturating_add(1);
    }
    if free_slots == 0 {
        return 0;
    }
    let end = usize::try_from(st.heap.usable_end)
        .unwrap_or(0)
        .min(st.bstate.len());
    let mut b = usize::try_from(st.heap.usable_first)
        .unwrap_or(0)
        .min(end);
    let mut run: u32 = 0;
    let mut fits: u32 = 0;
    while b < end {
        if matches!(st.bstate.get(b), Some(BlockState::FreeClean)) {
            run = run.saturating_add(1);
            if run == need_blocks {
                fits = fits.saturating_add(1);
                run = 0;
            }
        } else {
            run = 0;
        }
        b = b.saturating_add(1);
    }
    fits.min(free_slots)
}

/// Initializes a caller-allocated [`VgpuFbHeap`] in place (zero stack bloat).
///
/// # Safety
/// `storage` must point to at least [`vgpu_fbheap_storage_size`] writable bytes
/// aligned to [`vgpu_fbheap_storage_align`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_init(storage: *mut VgpuFbHeap) -> i32 {
    if storage.is_null() || !storage.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    let heap = FbHeap::init();
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable aligned storage for `VgpuFbHeap`.
    let magic_ptr = unsafe { &raw mut (*storage).magic };
    #[allow(unsafe_code)]
    // SAFETY: Writing initialized magic word in place.
    unsafe {
        magic_ptr.write(VGPU_FBHEAP_MAGIC);
    }
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable aligned storage for `VgpuFbHeap`.
    let heap_ptr = unsafe { &raw mut (*storage).heap };
    #[allow(unsafe_code)]
    // SAFETY: Writing initialized `FbHeap` field in place.
    unsafe {
        heap_ptr.write(heap);
    }
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable aligned storage for `VgpuFbHeap`.
    let bstate_arr = unsafe { &raw mut (*storage).bstate };
    let bstate_ptr = bstate_arr.cast::<BlockState>();
    for i in 0..HEAP_MAX_BLOCKS_128G {
        #[allow(unsafe_code)]
        // SAFETY: `i < HEAP_MAX_BLOCKS_128G` lies within `storage.bstate`.
        let elem_ptr = unsafe { bstate_ptr.add(i) };
        #[allow(unsafe_code)]
        // SAFETY: `elem_ptr` is aligned and writable within `storage.bstate`.
        unsafe {
            elem_ptr.write(BlockState::Reserved);
        }
    }
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable aligned storage for `VgpuFbHeap`.
    let bowner_arr = unsafe { &raw mut (*storage).bowner };
    let bowner_ptr = bowner_arr.cast::<u8>();
    #[allow(unsafe_code)]
    // SAFETY: Zeroing `bowner` array in place.
    unsafe {
        ptr::write_bytes(bowner_ptr, 0, HEAP_MAX_BLOCKS_128G);
    }
    VGPU_OK
}

/// Records a GSP-RM reserved FB allocation `[base, base + size)` in the
/// Verus-verified [`FbHeap`].
///
/// # Safety
/// `h` must be initialized by [`vgpu_fbheap_init`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_note_rm_alloc(
    h: *mut VgpuFbHeap,
    base: u64,
    size: u64,
) -> i32 {
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    match s
        .heap
        .note_rm_alloc(&mut s.bstate, &mut s.bowner, base, size)
    {
        Ok(()) => VGPU_OK,
        Err(e) => map_heap_err(e),
    }
}

/// Builds the 2 MiB VRAM block map for `[usable_base, usable_base + usable_size)`
/// inside `fb_length`.
///
/// # Safety
/// `h` must be initialized by [`vgpu_fbheap_init`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_build(
    h: *mut VgpuFbHeap,
    fb_length: u64,
    usable_base: u64,
    usable_size: u64,
) -> i32 {
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    match s.heap.build_from_usable_range(
        &mut s.bstate,
        &mut s.bowner,
        fb_length,
        usable_base,
        usable_size,
    ) {
        Ok(()) => VGPU_OK,
        Err(e) => map_heap_err(e),
    }
}

/// Begins a scrub on `count` contiguous `FreeDirty` 2 MiB blocks starting at `first_block`.
///
/// # Safety
/// `h` must be initialized; `out_ticket` must be aligned and writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_scrub_begin(
    h: *mut VgpuFbHeap,
    first_block: u32,
    count: u32,
    out_ticket: *mut VgpuScrubTicket,
) -> i32 {
    if out_ticket.is_null() || !out_ticket.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    match s.heap.scrub_begin(&mut s.bstate, &mut s.bowner, first_block, count) {
        Ok(t) => {
            let Ok(slot_u32) = u32::try_from(t.slot) else {
                return VGPU_ERR_INVAL;
            };
            #[allow(unsafe_code)]
            // SAFETY: `out_ticket` verified non-null and aligned.
            unsafe {
                ptr::write(
                    out_ticket,
                    VgpuScrubTicket {
                        slot: slot_u32,
                        first_block: t.first,
                        block_count: t.count,
                        reserved: 0,
                        ticket: t.ticket,
                        epoch: t.epoch,
                    },
                );
            }
            VGPU_OK
        }
        Err(e) => map_heap_err(e),
    }
}

/// Marks a scrub ticket submitted to hardware and returns its fence.
///
/// # Safety
/// `h` must be initialized; `ticket` and `out_fence` must be aligned.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_scrub_submit(
    h: *mut VgpuFbHeap,
    ticket: *const VgpuScrubTicket,
    out_fence: *mut u64,
) -> i32 {
    if ticket.is_null() || !ticket.is_aligned() || out_fence.is_null() || !out_fence.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `ticket` verified non-null and aligned.
    let t = match scrub_ticket_from_c(unsafe { ptr::read(ticket) }) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    match s.heap.scrub_submit(t) {
        Ok(fence) => {
            #[allow(unsafe_code)]
            // SAFETY: `out_fence` verified non-null and aligned.
            unsafe {
                ptr::write(out_fence, fence);
            }
            VGPU_OK
        }
        Err(e) => map_heap_err(e),
    }
}

/// Completes a submitted scrub ticket (`ok != 0 && trusted != 0` transitions
/// blocks to `FreeClean`; otherwise quarantines them).
///
/// # Safety
/// `h` must be initialized; `ticket` must be aligned.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_scrub_done(
    h: *mut VgpuFbHeap,
    ticket: *const VgpuScrubTicket,
    fence: u64,
    ok: u8,
    trusted: u8,
) -> i32 {
    if ticket.is_null() || !ticket.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `ticket` verified non-null and aligned.
    let t = match scrub_ticket_from_c(unsafe { ptr::read(ticket) }) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    match s.heap.scrub_done(
        &mut s.bstate,
        &mut s.bowner,
        t,
        fence,
        t.count,
        ok != 0,
        trusted != 0,
    ) {
        Ok(()) => VGPU_OK,
        Err(e) => map_heap_err(e),
    }
}

/// Allocates a contiguous 2 MiB-aligned `FreeClean` VRAM slice of `size_bytes`
/// for `(vm_id, generation)`.
///
/// # Safety
/// `h` must be initialized; `out_handle` must be aligned and writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_alloc_slice(
    h: *mut VgpuFbHeap,
    vm_id: u32,
    generation: u64,
    size_bytes: u64,
    out_handle: *mut VgpuSliceHandle,
) -> i32 {
    if out_handle.is_null() || !out_handle.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    if size_bytes == 0 || (size_bytes & ((2u64 << 20) - 1)) != 0 {
        return VGPU_ERR_INVAL;
    }
    let Ok(num_blocks) = u32::try_from(size_bytes.wrapping_shr(21)) else {
        return VGPU_ERR_INVAL;
    };
    let owner = OwnerKey {
        vm: VmId(vm_id),
        generation: Generation(generation),
    };
    match s
        .heap
        .alloc_slice(&mut s.bstate, &mut s.bowner, owner, num_blocks)
    {
        Ok(sh) => {
            let Ok(slot_u32) = u32::try_from(sh.slot) else {
                return VGPU_ERR_INVAL;
            };
            #[allow(unsafe_code)]
            // SAFETY: `out_handle` verified non-null and aligned.
            unsafe {
                ptr::write(
                    out_handle,
                    VgpuSliceHandle {
                        slot: slot_u32,
                        vm_id: sh.owner.vm.0,
                        generation: sh.owner.generation.0,
                        epoch: sh.epoch,
                        base: sh.slice.base,
                        size: sh.slice.size,
                    },
                );
            }
            VGPU_OK
        }
        Err(e) => map_heap_err(e),
    }
}

/// Returns `1` iff `[addr, addr + len)` lies inside the live, non-releasing,
/// unpoisoned slice `handle` and every underlying 2 MiB block in the slice is
/// `Assigned` to `handle`'s slot.
///
/// # Safety
/// `h` must be initialized; `handle` must be aligned. The caller must hold
/// external synchronization (e.g. mutex) preventing any concurrent mutating
/// `vgpu_fbheap_*` call on `h` for the duration of this call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_in_slice(
    h: *const VgpuFbHeap,
    handle: *const VgpuSliceHandle,
    addr: u64,
    len: u64,
) -> u8 {
    if handle.is_null() || !handle.is_aligned() {
        return 0;
    }
    #[allow(unsafe_code)]
    // SAFETY: `heap_ref` checks null, alignment, and magic.
    let Ok(s) = (unsafe { heap_ref(h) }) else {
        return 0;
    };
    #[allow(unsafe_code)]
    // SAFETY: `handle` verified non-null and aligned.
    let Ok(sh) = slice_handle_from_c(unsafe { ptr::read(handle) }) else {
        return 0;
    };
    u8::from(
        s.heap
            .in_slice_range_with_blocks(&s.bstate, &s.bowner, sh, addr, len),
    )
}

/// Begins and finishes releasing a live slice (`clean != 0` returns blocks to
/// `FreeDirty`; `clean == 0` quarantines them).
///
/// # Safety
/// `h` must be initialized; `handle` must be aligned.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_fbheap_release_slice(
    h: *mut VgpuFbHeap,
    handle: *const VgpuSliceHandle,
    clean: u8,
) -> i32 {
    if handle.is_null() || !handle.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `heap_mut` checks null, alignment, and magic.
    let s = match unsafe { heap_mut(h) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `handle` verified non-null and aligned.
    let sh = match slice_handle_from_c(unsafe { ptr::read(handle) }) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    if let Err(e) = s.heap.begin_release(&mut s.bstate, &mut s.bowner, sh) {
        return map_heap_err(e);
    }
    match s
        .heap
        .finish_release(&mut s.bstate, &mut s.bowner, sh, clean != 0)
    {
        Ok(()) => VGPU_OK,
        Err(e) => map_heap_err(e),
    }
}

// ---------------------------------------------------------------------------
// M4 Host RM Discovery RPCs (`fn 1`, `fn 65`, `fn 103`, `fn 76`, `fn 10`)
// ---------------------------------------------------------------------------

/// Runs `SET_GUEST_SYSTEM_INFO` (`fn 1`) followed by `GET_GSP_STATIC_INFO` (`fn 65`)
/// and decodes the live GPU static config into `out_info`.
///
/// # Safety
/// All callback and buffer pointers must be valid; `tx_buf`/`rx_buf` should be
/// at least 4096 / 65536 bytes respectively.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn vgpu_rm_probe_static_info(
    ctx: *mut VgpuHostBoot,
    mmio: *const VgpuMmioOps,
    clock: *const VgpuClockOps,
    queue: *const VgpuQueueOps,
    tx_buf: *mut u8,
    tx_cap: usize,
    rx_buf: *mut u8,
    rx_cap: usize,
    out_info: *mut VgpuGspStaticInfo,
) -> i32 {
    if tx_buf.is_null()
        || tx_cap < 4096
        || rx_buf.is_null()
        || rx_cap < 4096
        || out_info.is_null()
        || !out_info.is_aligned()
    {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `fsm_mut` validates nullity, alignment, and magic.
    let fsm = match unsafe { fsm_mut(ctx) } {
        Ok(f) => f,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CMmio::from_ptr` validates callbacks.
    let mut c_mmio = match unsafe { CMmio::from_ptr(mmio) } {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CClock::from_ptr` validates callbacks.
    let mut c_clock = match unsafe { CClock::from_ptr(clock) } {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CQueue::from_ptr` validates callbacks.
    let mut c_queue = match unsafe { CQueue::from_ptr(queue) } {
        Ok(q) => q,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable TX buffer.
    let tx_slice = unsafe { core::slice::from_raw_parts_mut(tx_buf, tx_cap) };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable RX buffer.
    let rx_slice = unsafe { core::slice::from_raw_parts_mut(rx_buf, rx_cap) };

    // Step 1: SET_GUEST_SYSTEM_INFO (fn 1)
    let mut fn1_req = [0u8; SET_GUEST_SYS_INFO_SIZE];
    if let Err(e) = encode_set_guest_system_info(&mut fn1_req) {
        return map_hw_error(e);
    }
    if let Err(e) = fsm.submit_rpc_with_buf(
        &mut c_mmio,
        &mut c_queue,
        FN_SET_GUEST_SYSTEM_INFO,
        &fn1_req,
        tx_slice,
    ) {
        return map_hw_error(e);
    }
    let (res1, _) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_SET_GUEST_SYSTEM_INFO,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res1 != 0 {
        return VGPU_ERR_GSP_STATUS;
    }

    // Step 2: GET_GSP_STATIC_INFO (fn 65) — 1792B budget for R580 GB20B, 1656B for R570.
    let is_r580 = fsm.profile() == vgpu_core::arch::SupportedProfile::Gb10DgxSpark;
    let fn65_req_r580 = [0u8; vgpu_hw::rm_client::GSP_STATIC_INFO_R580_SIZE];
    let fn65_req_slice: &[u8] = if is_r580 {
        &fn65_req_r580
    } else {
        &fn65_req_r580[..GSP_STATIC_INFO_MIN_SIZE]
    };
    if let Err(e) = fsm.submit_rpc_with_buf(
        &mut c_mmio,
        &mut c_queue,
        FN_GET_GSP_STATIC_INFO,
        fn65_req_slice,
        tx_slice,
    ) {
        return map_hw_error(e);
    }
    let (res65, payload_len) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_GET_GSP_STATIC_INFO,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res65 != 0 {
        return VGPU_ERR_GSP_STATUS;
    }
    let Some(end) = RECORD_PAYLOAD_OFF.checked_add(payload_len) else {
        return VGPU_ERR_INVAL;
    };
    let Some(payload) = rx_slice.get(RECORD_PAYLOAD_OFF..end) else {
        return VGPU_ERR_BUF_TOO_SMALL;
    };
    let summary = match if is_r580 {
        vgpu_hw::rm_client::decode_gsp_static_info_r580(payload)
    } else {
        decode_gsp_static_info(payload)
    } {
        Ok(s) => s,
        Err(e) => return map_hw_error(e),
    };
    #[allow(unsafe_code)]
    // SAFETY: `out_info` verified non-null and aligned.
    unsafe {
        ptr::write(
            out_info,
            VgpuGspStaticInfo {
                fb_length: summary.fb_length,
                bar1_pde_base: summary.bar1_pde_base,
                bar2_pde_base: summary.bar2_pde_base,
                fw_wpr_nonwpr_start: summary.fw_wpr_nonwpr_start,
                fw_wpr_frts_offset: summary.fw_wpr_frts_offset,
                fb_bus_width: summary.fb_bus_width,
                fb_ram_type: summary.fb_ram_type,
                l2_cache_size: summary.l2_cache_size,
                h_internal_client: summary.h_internal_client,
                h_internal_device: summary.h_internal_device,
                h_internal_subdevice: summary.h_internal_subdevice,
                gpu_name: summary.gpu_name,
            },
        );
    }
    VGPU_OK
}

/// Allocates a host RM client (`NV01_ROOT`), device (`NV01_DEVICE_0`), and
/// subdevice (`NV20_SUBDEVICE_0`) on live GSP-RM.
///
/// # Safety
/// All callback and buffer pointers must be valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn vgpu_rm_alloc_host_client(
    ctx: *mut VgpuHostBoot,
    mmio: *const VgpuMmioOps,
    clock: *const VgpuClockOps,
    queue: *const VgpuQueueOps,
    tx_buf: *mut u8,
    tx_cap: usize,
    rx_buf: *mut u8,
    rx_cap: usize,
    h_client: u32,
    h_device: u32,
    h_subdevice: u32,
) -> i32 {
    if tx_buf.is_null() || tx_cap < 4096 || rx_buf.is_null() || rx_cap < 4096 {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `fsm_mut` validates nullity, alignment, and magic.
    let fsm = match unsafe { fsm_mut(ctx) } {
        Ok(f) => f,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CMmio::from_ptr` validates callbacks.
    let mut c_mmio = match unsafe { CMmio::from_ptr(mmio) } {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CClock::from_ptr` validates callbacks.
    let mut c_clock = match unsafe { CClock::from_ptr(clock) } {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CQueue::from_ptr` validates callbacks.
    let mut c_queue = match unsafe { CQueue::from_ptr(queue) } {
        Ok(q) => q,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable TX buffer.
    let tx_slice = unsafe { core::slice::from_raw_parts_mut(tx_buf, tx_cap) };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable RX buffer.
    let rx_slice = unsafe { core::slice::from_raw_parts_mut(rx_buf, rx_cap) };

    let mut req = [0u8; 256];

    // 1. NV01_ROOT
    let n_root = match encode_alloc_root(h_client, &mut req) {
        Ok(n) => n,
        Err(e) => return map_hw_error(e),
    };
    let Some(root_slice) = req.get(..n_root) else {
        return VGPU_ERR_INVAL;
    };
    if let Err(e) = fsm.submit_rpc_with_buf(
        &mut c_mmio,
        &mut c_queue,
        FN_GSP_RM_ALLOC,
        root_slice,
        tx_slice,
    ) {
        return map_hw_error(e);
    }
    let (res, plen) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_GSP_RM_ALLOC,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res != 0 || plen < ALLOC_HDR_SIZE {
        return VGPU_ERR_GSP_STATUS;
    }
    if read_le_u32(rx_slice, RECORD_PAYLOAD_OFF + 16) != Some(0) {
        return VGPU_ERR_GSP_STATUS;
    }

    // 2. NV01_DEVICE_0
    let n_dev = match encode_alloc_device(h_client, h_device, &mut req) {
        Ok(n) => n,
        Err(e) => return map_hw_error(e),
    };
    let Some(dev_slice) = req.get(..n_dev) else {
        return VGPU_ERR_INVAL;
    };
    if let Err(e) = fsm.submit_rpc_with_buf(
        &mut c_mmio,
        &mut c_queue,
        FN_GSP_RM_ALLOC,
        dev_slice,
        tx_slice,
    ) {
        return map_hw_error(e);
    }
    let (res, plen) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_GSP_RM_ALLOC,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res != 0 || plen < ALLOC_HDR_SIZE || read_le_u32(rx_slice, RECORD_PAYLOAD_OFF + 16) != Some(0)
    {
        return VGPU_ERR_GSP_STATUS;
    }

    // 3. NV20_SUBDEVICE_0
    let n_sub = match encode_alloc_subdevice(h_client, h_device, h_subdevice, &mut req) {
        Ok(n) => n,
        Err(e) => return map_hw_error(e),
    };
    let Some(sub_slice) = req.get(..n_sub) else {
        return VGPU_ERR_INVAL;
    };
    if let Err(e) = fsm.submit_rpc_with_buf(
        &mut c_mmio,
        &mut c_queue,
        FN_GSP_RM_ALLOC,
        sub_slice,
        tx_slice,
    ) {
        return map_hw_error(e);
    }
    let (res, plen) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_GSP_RM_ALLOC,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res != 0 || plen < ALLOC_HDR_SIZE || read_le_u32(rx_slice, RECORD_PAYLOAD_OFF + 16) != Some(0)
    {
        return VGPU_ERR_GSP_STATUS;
    }

    VGPU_OK
}

/// Queries `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO` (`0x2080_1320`) on
/// `(h_client, h_subdevice)` and decodes the live FB region map into `out_regions`.
///
/// # Safety
/// All callback and buffer pointers must be valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn vgpu_rm_get_fb_regions(
    ctx: *mut VgpuHostBoot,
    mmio: *const VgpuMmioOps,
    clock: *const VgpuClockOps,
    queue: *const VgpuQueueOps,
    tx_buf: *mut u8,
    tx_cap: usize,
    rx_buf: *mut u8,
    rx_cap: usize,
    h_client: u32,
    h_subdevice: u32,
    out_regions: *mut VgpuFbRegionInfo,
) -> i32 {
    if tx_buf.is_null()
        || tx_cap < 4096
        || rx_buf.is_null()
        || rx_cap < 4096
        || out_regions.is_null()
        || !out_regions.is_aligned()
    {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `fsm_mut` validates nullity, alignment, and magic.
    let fsm = match unsafe { fsm_mut(ctx) } {
        Ok(f) => f,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CMmio::from_ptr` validates callbacks.
    let mut c_mmio = match unsafe { CMmio::from_ptr(mmio) } {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CClock::from_ptr` validates callbacks.
    let mut c_clock = match unsafe { CClock::from_ptr(clock) } {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CQueue::from_ptr` validates callbacks.
    let mut c_queue = match unsafe { CQueue::from_ptr(queue) } {
        Ok(q) => q,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable TX buffer.
    let tx_slice = unsafe { core::slice::from_raw_parts_mut(tx_buf, tx_cap) };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable RX buffer.
    let rx_slice = unsafe { core::slice::from_raw_parts_mut(rx_buf, rx_cap) };

    let zero_params = [0u8; FB_REGION_INFO_PARAMS_SIZE];
    let mut ctrl_req = [0u8; CTRL_HDR_SIZE + FB_REGION_INFO_PARAMS_SIZE];
    let req_len = match encode_rm_control(
        h_client,
        h_subdevice,
        CTRL_FB_GET_FB_REGION_INFO,
        &zero_params,
        &mut ctrl_req,
    ) {
        Ok(n) => n,
        Err(e) => return map_hw_error(e),
    };
    let Some(req_slice) = ctrl_req.get(..req_len) else {
        return VGPU_ERR_INVAL;
    };
    if let Err(e) = fsm.submit_rpc_with_buf(
        &mut c_mmio,
        &mut c_queue,
        FN_GSP_RM_CONTROL,
        req_slice,
        tx_slice,
    ) {
        return map_hw_error(e);
    }
    let (res, plen) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_GSP_RM_CONTROL,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res != 0 || plen < CTRL_HDR_SIZE + FB_REGION_INFO_PARAMS_SIZE {
        return VGPU_ERR_GSP_STATUS;
    }
    if read_le_u32(rx_slice, RECORD_PAYLOAD_OFF + 12) != Some(0) {
        return VGPU_ERR_DENIED;
    }
    let params_off = RECORD_PAYLOAD_OFF + CTRL_HDR_SIZE;
    let Some(params_end) = params_off.checked_add(FB_REGION_INFO_PARAMS_SIZE) else {
        return VGPU_ERR_INVAL;
    };
    let Some(params_slice) = rx_slice.get(params_off..params_end) else {
        return VGPU_ERR_BUF_TOO_SMALL;
    };
    let info = match decode_fb_region_info(params_slice) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };

    let mut out = VgpuFbRegionInfo {
        num_regions: info.num_regions,
        reserved: 0,
        regions: [VgpuFbRegion {
            base: 0,
            limit: 0,
            reserved: 0,
            performance: 0,
            support_compressed: 0,
            support_iso: 0,
            is_protected: 0,
            pad: 0,
        }; FB_REGION_MAX_ENTRIES],
    };
    for (dst, src) in out.regions.iter_mut().zip(info.regions.iter()) {
        dst.base = src.base;
        dst.limit = src.limit;
        dst.reserved = src.reserved;
        dst.performance = src.performance;
        dst.support_compressed = src.support_compressed;
        dst.support_iso = src.support_iso;
        dst.is_protected = src.is_protected;
    }

    #[allow(unsafe_code)]
    // SAFETY: `out_regions` verified non-null and aligned.
    unsafe {
        ptr::write(out_regions, out);
    }
    VGPU_OK
}

/// Sends `FREE` (`fn 10`) for `(h_root, h_parent, h_object)` and waits for its
/// reply (must be called on the host root client BEFORE `fn 47` teardown).
///
/// # Safety
/// All callback and buffer pointers must be valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_rm_free_object(
    ctx: *mut VgpuHostBoot,
    mmio: *const VgpuMmioOps,
    clock: *const VgpuClockOps,
    queue: *const VgpuQueueOps,
    tx_buf: *mut u8,
    tx_cap: usize,
    rx_buf: *mut u8,
    rx_cap: usize,
    h_root: u32,
    h_parent: u32,
    h_object: u32,
) -> i32 {
    if tx_buf.is_null() || tx_cap < 4096 || rx_buf.is_null() || rx_cap < 4096 {
        return VGPU_ERR_INVAL;
    }
    #[allow(unsafe_code)]
    // SAFETY: `fsm_mut` validates nullity, alignment, and magic.
    let fsm = match unsafe { fsm_mut(ctx) } {
        Ok(f) => f,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CMmio::from_ptr` validates callbacks.
    let mut c_mmio = match unsafe { CMmio::from_ptr(mmio) } {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CClock::from_ptr` validates callbacks.
    let mut c_clock = match unsafe { CClock::from_ptr(clock) } {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: `CQueue::from_ptr` validates callbacks.
    let mut c_queue = match unsafe { CQueue::from_ptr(queue) } {
        Ok(q) => q,
        Err(rc) => return rc,
    };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable TX buffer.
    let tx_slice = unsafe { core::slice::from_raw_parts_mut(tx_buf, tx_cap) };
    #[allow(unsafe_code)]
    // SAFETY: Caller guarantees valid writable RX buffer.
    let rx_slice = unsafe { core::slice::from_raw_parts_mut(rx_buf, rx_cap) };

    let mut req = [0u8; 16];
    let n = match encode_rm_free(h_root, h_parent, h_object, &mut req) {
        Ok(n) => n,
        Err(e) => return map_hw_error(e),
    };
    let Some(req_slice) = req.get(..n) else {
        return VGPU_ERR_INVAL;
    };
    if let Err(e) = fsm.submit_rpc_with_buf(&mut c_mmio, &mut c_queue, FN_FREE, req_slice, tx_slice)
    {
        return map_hw_error(e);
    }
    let (res, plen) = match fsm.wait_rpc_reply(
        &mut c_clock,
        &mut c_queue,
        FN_FREE,
        RM_RPC_TIMEOUT_US,
        rx_slice,
    ) {
        Ok(v) => v,
        Err(e) => return map_hw_error(e),
    };
    if res != 0 || plen < 16 || read_le_u32(rx_slice, RECORD_PAYLOAD_OFF + 12) != Some(0) {
        return VGPU_ERR_GSP_STATUS;
    }
    VGPU_OK
}
