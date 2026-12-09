//! Audited `#![no_std]` C ABI exports for Phase 3 GA102 GMMU V2 walking,
//! channel VAS 5-level mirroring, and physical BAR1 VRAM-PT mirroring.

#![allow(unsafe_code, missing_docs)]

use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;
use core::slice;

use vgpu_core::gmmu_ga102::{
    Ga102PdeTarget, decode_ga102_pde, ga102_va_indices, translate_bar1_vid_leaf,
    translate_vas_vid_leaf,
};
use vgpu_core::gmmu_v3::{
    V3PdeTarget, decode_v3_pde, v3_build_vid_leaf_aligned, v3_encode_vram_pde_big,
    v3_encode_vram_pde4k,
};
use vgpu_core::leaf::VolPolicy;
use vgpu_core::types::VramSlice;
use vgpu_hw::mdev_mmu::{
    Bar1MirrorOps, Bar1MirrorScratch, GuestMemReader, MAX_WALK_VID_PTS, VasMirrorOps,
    VasMirrorScratch, VasPtNodeInfo, WalkRoot, bar1_mirror_pd0_v1, bar1_mirror_pd0_v3,
    gmmu_walk_v1, gmmu_walk_v3, vas_mirror_node_level_for_va, vas_mirror_node_level_for_va_v3,
    vas_mirror_pd3_v1, vas_mirror_pd4_v3,
};

use crate::{VGPU_ERR_INVAL, VGPU_ERR_PRI, VGPU_OK};

// ---------------------------------------------------------------------------
// 1. GA102 GMMU V2 Walker FFI
// ---------------------------------------------------------------------------

pub const VGPU_WALK_ROOT_SINGLE_PD3E: u32 = 0;
pub const VGPU_WALK_ROOT_CHAN_PDB: u32 = 1;
pub const VGPU_WALK_ROOT_SINGLE_PD4E: u32 = 2;

pub type VgpuReadGuestMemFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    pa: u64,
    is_sys: u32,
    dst: *mut u8,
    len: usize,
) -> i32;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuWalkResultC {
    pub found: u32,
    pub is_sys: u32,
    pub all_pt_vid: u32,
    pub vid_pt_cnt: u32,
    pub is_msg_kind: u32,
    pub pad_msg: u32,
    pub pa_pg: u64,
    pub vid_pt_pages: [u64; MAX_WALK_VID_PTS],
}

struct CGuestReader {
    ctx: *mut c_void,
    read_fn: VgpuReadGuestMemFn,
}

impl GuestMemReader for CGuestReader {
    fn read_guest(&mut self, pa: u64, is_sys: bool, dst: &mut [u8]) -> bool {
        // SAFETY: Caller guarantees `read_fn` and `ctx` remain valid during the walk.
        let rc = unsafe {
            (self.read_fn)(self.ctx, pa, u32::from(is_sys), dst.as_mut_ptr(), dst.len())
        };
        rc == 0
    }
}

/// Walk a GA102 5-level GMMU V2 page table (single PD3E or full channel PDB).
///
/// # Safety
/// `read_fn` must be valid, `out_res` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_gmmu_walk_v1(
    root_kind: u32,
    root_val: u64,
    root_is_sys: u32,
    va: u64,
    dirty_path_only: u32,
    ctx: *mut c_void,
    read_fn: Option<VgpuReadGuestMemFn>,
    out_res: *mut VgpuWalkResultC,
) -> i32 {
    if out_res.is_null() || !out_res.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    let Some(rfn) = read_fn else {
        return VGPU_ERR_INVAL;
    };
    let root = match root_kind {
        VGPU_WALK_ROOT_SINGLE_PD3E => WalkRoot::SinglePd3e { pd3e: root_val },
        VGPU_WALK_ROOT_CHAN_PDB => WalkRoot::ChanPdb {
            pdb_pa: root_val,
            pdb_sys: root_is_sys != 0,
        },
        _ => return VGPU_ERR_INVAL,
    };
    let mut rdr = CGuestReader { ctx, read_fn: rfn };
    let r = gmmu_walk_v1(&mut rdr, root, va, dirty_path_only != 0);
    let out = VgpuWalkResultC {
        found: u32::from(r.found),
        is_sys: u32::from(r.is_sys),
        all_pt_vid: u32::from(r.all_pt_vid),
        vid_pt_cnt: r.vid_pt_cnt,
        is_msg_kind: u32::from(r.is_msg_kind),
        pad_msg: 0,
        pa_pg: r.pa_pg,
        vid_pt_pages: r.vid_pt_pages,
    };
    // SAFETY: `out_res` validated non-null and aligned.
    unsafe {
        ptr::write(out_res, out);
    }
    VGPU_OK
}

/// Decode a GA102 PDE entry (`4 KiB` table or `256 B` PT_BIG).
/// Returns: `0 = invalid`, `1 = sparse`, `2 = VID`, `3 = SYS`, writing PA to `out_pa`.
///
/// # Safety
/// `out_pa` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_gmmu_decode_pde_v1(
    entry: u64,
    is_big_pt: u32,
    out_pa: *mut u64,
) -> u32 {
    if out_pa.is_null() || !out_pa.is_aligned() {
        return 0;
    }
    let (tag, pa) = match decode_ga102_pde(entry, is_big_pt != 0) {
        Ga102PdeTarget::Invalid => (0u32, 0u64),
        Ga102PdeTarget::Sparse => (1u32, 0u64),
        Ga102PdeTarget::Vid(p) => (2u32, p),
        Ga102PdeTarget::Sys(p) => (3u32, p),
    };
    // SAFETY: `out_pa` validated non-null and aligned.
    unsafe {
        ptr::write(out_pa, pa);
    }
    tag
}

/// Extract 5-level GA102 VA indices (`out_idx` = `[pd3, pd2, pd1, pd0, pt_big, pt_small, off4k]`).
///
/// # Safety
/// `out_idx` must point to 7 aligned `u16` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_ga102_va_indices_v1(va: u64, out_idx: *mut u16) -> i32 {
    if out_idx.is_null() || !out_idx.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    let idx = ga102_va_indices(va);
    let arr = [
        idx.pd3,
        idx.pd2,
        idx.pd1,
        idx.pd0,
        idx.pt_big,
        idx.pt_small,
        idx.off4k,
    ];
    // SAFETY: Caller provides 7 aligned u16 elements.
    unsafe {
        ptr::write(out_idx.cast::<[u16; 7]>(), arr);
    }
    VGPU_OK
}

// ---------------------------------------------------------------------------
// 2. Physical BAR1 VRAM-PT Mirror Engine FFI
// ---------------------------------------------------------------------------

pub type VgpuWriteVramFn =
    unsafe extern "C" fn(ctx: *mut c_void, vram_pa: u64, src: *const u8, len: usize) -> i32;
pub type VgpuNoteAddrFn = unsafe extern "C" fn(ctx: *mut c_void, addr: u64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VgpuBar1MirrorOpsC {
    pub ctx: *mut c_void,
    pub read_guest: Option<VgpuReadGuestMemFn>,
    pub write_vram: Option<VgpuWriteVramFn>,
    pub note_pt_bloom: Option<VgpuNoteAddrFn>,
    pub note_mapped_4k: Option<VgpuNoteAddrFn>,
    pub note_mapped_2m: Option<VgpuNoteAddrFn>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuBar1MirrorStatsC {
    pub changed: u32,
    pub has_mapped_vram: u32,
    pub vid_cnt: u32,
    pub sys_cnt: u32,
}

#[repr(C)]
pub struct VgpuBar1Scratch {
    inner: Bar1MirrorScratch,
}

#[unsafe(no_mangle)]
pub extern "C" fn vgpu_bar1_scratch_size() -> usize {
    size_of::<VgpuBar1Scratch>()
}

struct CBar1Ops {
    ctx: *mut c_void,
    read_guest: VgpuReadGuestMemFn,
    write_vram: VgpuWriteVramFn,
    note_pt_bloom: VgpuNoteAddrFn,
    note_mapped_4k: VgpuNoteAddrFn,
    note_mapped_2m: VgpuNoteAddrFn,
}

impl Bar1MirrorOps for CBar1Ops {
    fn read_guest_u64s(&mut self, pa: u64, is_sys: bool, dst: &mut [u64]) -> bool {
        let Some(bytes) = dst.len().checked_mul(8) else {
            return false;
        };
        // SAFETY: Caller guarantees `read_guest` and `ctx` remain valid for the duration of the call.
        let rc = unsafe {
            (self.read_guest)(self.ctx, pa, u32::from(is_sys), dst.as_mut_ptr().cast::<u8>(), bytes)
        };
        rc == 0
    }

    fn write_vram_u64s(&mut self, vram_pa: u64, src: &[u64]) -> bool {
        let Some(bytes) = src.len().checked_mul(8) else {
            return false;
        };
        // SAFETY: Caller guarantees `write_vram` and `ctx` remain valid for the duration of the call.
        let rc = unsafe { (self.write_vram)(self.ctx, vram_pa, src.as_ptr().cast::<u8>(), bytes) };
        rc == 0
    }

    fn note_pt_bloom(&mut self, pa: u64) {
        // SAFETY: Caller guarantees `note_pt_bloom` and `ctx` are valid.
        unsafe { (self.note_pt_bloom)(self.ctx, pa) };
    }

    fn note_mapped_4k(&mut self, gpa: u64) {
        // SAFETY: Caller guarantees `note_mapped_4k` and `ctx` are valid.
        unsafe { (self.note_mapped_4k)(self.ctx, gpa) };
    }

    fn note_mapped_2m(&mut self, gpa: u64) {
        // SAFETY: Caller guarantees `note_mapped_2m` and `ctx` are valid.
        unsafe { (self.note_mapped_2m)(self.ctx, gpa) };
    }
}

/// Execute physical BAR1 PD0 mirroring with Verus-proved Astra C1 exclusion.
///
/// # Safety
/// All non-null pointers must be valid, aligned, and sized for `pd0_slots * 2` u64s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_bar1_mirror_pd0_v1(
    ops: *const VgpuBar1MirrorOpsC,
    slice_base: u64,
    slice_size: u64,
    g_pd0: *const u64,
    pd0_slots: u32,
    pt_small_base: u64,
    pt_big_base: u64,
    pt_big_stride: u64,
    insts: *const u64,
    inst_cnt: u32,
    pd0_cache: *mut u64,
    pt_hash: *mut u64,
    scratch: *mut VgpuBar1Scratch,
    out_stats: *mut VgpuBar1MirrorStatsC,
) -> i32 {
    if ops.is_null()
        || !ops.is_aligned()
        || g_pd0.is_null()
        || !g_pd0.is_aligned()
        || pd0_cache.is_null()
        || !pd0_cache.is_aligned()
        || pt_hash.is_null()
        || !pt_hash.is_aligned()
        || scratch.is_null()
        || !scratch.is_aligned()
        || out_stats.is_null()
        || !out_stats.is_aligned()
    {
        return VGPU_ERR_INVAL;
    }
    if inst_cnt > 0 && (insts.is_null() || !insts.is_aligned()) {
        return VGPU_ERR_INVAL;
    }
    let Some(u64_len) = usize::try_from(pd0_slots).ok().and_then(|s| s.checked_mul(2)) else {
        return VGPU_ERR_INVAL;
    };
    if u64_len > 512 {
        return VGPU_ERR_INVAL;
    }
    let Ok(icnt) = usize::try_from(inst_cnt) else {
        return VGPU_ERR_INVAL;
    };
    if icnt > 256 {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: `ops` validated non-null and aligned.
    let cops = unsafe { *ops };
    let (Some(rg), Some(wv), Some(npb), Some(nm4), Some(nm2)) = (
        cops.read_guest,
        cops.write_vram,
        cops.note_pt_bloom,
        cops.note_mapped_4k,
        cops.note_mapped_2m,
    ) else {
        return VGPU_ERR_INVAL;
    };

    let mut adapter = CBar1Ops {
        ctx: cops.ctx,
        read_guest: rg,
        write_vram: wv,
        note_pt_bloom: npb,
        note_mapped_4k: nm4,
        note_mapped_2m: nm2,
    };
    // SAFETY: Slices are caller-owned, aligned, and valid for `u64_len` elements.
    let g_pd0_sl = unsafe { slice::from_raw_parts(g_pd0, u64_len) };
    let insts_sl = if icnt == 0 {
        &[]
    } else {
        // SAFETY: `insts` validated non-null and aligned for `icnt` elements.
        unsafe { slice::from_raw_parts(insts, icnt) }
    };
    // SAFETY: Caller guarantees disjoint mutable slices of length `u64_len`.
    let pd0_cache_sl = unsafe { slice::from_raw_parts_mut(pd0_cache, u64_len) };
    // SAFETY: Caller guarantees disjoint mutable slices of length `u64_len`.
    let pt_hash_sl = unsafe { slice::from_raw_parts_mut(pt_hash, u64_len) };
    // SAFETY: Caller guarantees exclusive mutable scratch buffer.
    let scr = unsafe { &mut (*scratch).inner };

    let st = bar1_mirror_pd0_v1(
        &mut adapter,
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        g_pd0_sl,
        pd0_slots,
        pt_small_base,
        pt_big_base,
        pt_big_stride,
        insts_sl,
        pd0_cache_sl,
        pt_hash_sl,
        scr,
    );
    let out = VgpuBar1MirrorStatsC {
        changed: u32::from(st.changed),
        has_mapped_vram: u32::from(st.has_mapped_vram),
        vid_cnt: st.vid_cnt,
        sys_cnt: st.sys_cnt,
    };
    // SAFETY: `out_stats` validated non-null and aligned.
    unsafe {
        ptr::write(out_stats, out);
    }
    if st.ok { VGPU_OK } else { VGPU_ERR_PRI }
}

// ---------------------------------------------------------------------------
// 3. Channel VAS 5-Level Mirror Engine FFI
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuVasPtInfoC {
    pub hdl: u64,
    pub host_dma: u64,
    pub dirty: u32,
    pub child_dirty: u32,
    pub has_sys_desc: u32,
    pub gcopy_valid: u32,
    pub hash_valid: u32,
    pub reserved_slot: i32,
    pub last_hash: u64,
}

pub type VgpuVasAcquireFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    guest_pa: u64,
    is_sys: u32,
    level: u8,
    parent_hdl: u64,
    out_info: *mut VgpuVasPtInfoC,
) -> i32;
pub type VgpuVasReadGuestFn =
    unsafe extern "C" fn(ctx: *mut c_void, hdl: u64, dst_u64: *mut u64, count_u64: usize) -> i32;
pub type VgpuVasReadHostFn = unsafe extern "C" fn(ctx: *mut c_void, hdl: u64, idx: usize) -> u64;
pub type VgpuVasWriteHostFn =
    unsafe extern "C" fn(ctx: *mut c_void, hdl: u64, idx: usize, val: u64);
pub type VgpuVasFinishFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    hdl: u64,
    parent_hdl: u64,
    is_sys_node: u32,
    has_sys_desc: u32,
    set_hash: u32,
    new_hash: u64,
    hash_valid: u32,
    clear_child_dirty: u32,
    barrier: u32,
);
pub type VgpuVasPinGpaFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    gpa: u64,
    out_dma: *mut u64,
    out_in_2m: *mut u32,
) -> i32;
pub type VgpuVasCondReschedFn = unsafe extern "C" fn(ctx: *mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VgpuVasMirrorOpsC {
    pub ctx: *mut c_void,
    pub pt_acquire: Option<VgpuVasAcquireFn>,
    pub pt_read_guest: Option<VgpuVasReadGuestFn>,
    pub pt_read_host: Option<VgpuVasReadHostFn>,
    pub pt_write_host: Option<VgpuVasWriteHostFn>,
    pub pt_finish: Option<VgpuVasFinishFn>,
    pub pin_gpa: Option<VgpuVasPinGpaFn>,
    pub cond_resched: Option<VgpuVasCondReschedFn>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuVasMirrorResultC {
    pub ok: u32,
    pub vid_cnt: u32,
    pub sys_cnt: u32,
    pub reserved: u32,
    pub pd3_dma: u64,
}

#[repr(C)]
pub struct VgpuVasScratch {
    inner: VasMirrorScratch,
}

#[unsafe(no_mangle)]
pub extern "C" fn vgpu_vas_scratch_size() -> usize {
    size_of::<VgpuVasScratch>()
}

struct CVasOps {
    ctx: *mut c_void,
    pt_acquire: VgpuVasAcquireFn,
    pt_read_guest: VgpuVasReadGuestFn,
    pt_read_host: VgpuVasReadHostFn,
    pt_write_host: VgpuVasWriteHostFn,
    pt_finish: VgpuVasFinishFn,
    pin_gpa: VgpuVasPinGpaFn,
    cond_resched: VgpuVasCondReschedFn,
}

impl VasMirrorOps for CVasOps {
    fn pt_acquire(
        &mut self,
        guest_pa: u64,
        is_sys: bool,
        level: u8,
        parent_hdl: u64,
    ) -> Option<VasPtNodeInfo> {
        let mut info = VgpuVasPtInfoC {
            hdl: 0,
            host_dma: 0,
            dirty: 0,
            child_dirty: 0,
            has_sys_desc: 0,
            gcopy_valid: 0,
            hash_valid: 0,
            reserved_slot: -1,
            last_hash: 0,
        };
        // SAFETY: Caller guarantees `pt_acquire` and `ctx` remain valid.
        let rc = unsafe {
            (self.pt_acquire)(
                self.ctx,
                guest_pa,
                u32::from(is_sys),
                level,
                parent_hdl,
                &raw mut info,
            )
        };
        if rc != 0 || info.hdl == 0 {
            return None;
        }
        Some(VasPtNodeInfo {
            hdl: info.hdl,
            host_dma: info.host_dma,
            dirty: info.dirty != 0,
            child_dirty: info.child_dirty != 0,
            has_sys_desc: info.has_sys_desc != 0,
            gcopy_valid: info.gcopy_valid != 0,
            hash_valid: info.hash_valid != 0,
            last_hash: info.last_hash,
            reserved_slot: info.reserved_slot,
        })
    }

    fn pt_read_guest(&mut self, hdl: u64, dst: &mut [u64]) -> bool {
        // SAFETY: Caller guarantees `pt_read_guest` and `ctx` remain valid.
        let rc = unsafe { (self.pt_read_guest)(self.ctx, hdl, dst.as_mut_ptr(), dst.len()) };
        rc == 0
    }

    fn pt_read_host(&mut self, hdl: u64, idx: usize) -> u64 {
        // SAFETY: Caller guarantees `pt_read_host` and `ctx` remain valid.
        unsafe { (self.pt_read_host)(self.ctx, hdl, idx) }
    }

    fn pt_write_host(&mut self, hdl: u64, idx: usize, val: u64) {
        // SAFETY: Caller guarantees `pt_write_host` and `ctx` remain valid.
        unsafe { (self.pt_write_host)(self.ctx, hdl, idx, val) };
    }

    fn pt_finish(
        &mut self,
        hdl: u64,
        parent_hdl: u64,
        is_sys_node: bool,
        has_sys_desc: bool,
        set_hash: bool,
        new_hash: u64,
        hash_valid: bool,
        clear_child_dirty: bool,
        barrier: bool,
    ) {
        // SAFETY: Caller guarantees `pt_finish` and `ctx` remain valid.
        unsafe {
            (self.pt_finish)(
                self.ctx,
                hdl,
                parent_hdl,
                u32::from(is_sys_node),
                u32::from(has_sys_desc),
                u32::from(set_hash),
                new_hash,
                u32::from(hash_valid),
                u32::from(clear_child_dirty),
                u32::from(barrier),
            );
        }
    }

    fn pin_gpa(&mut self, gpa: u64) -> Option<(u64, bool)> {
        let mut dma: u64 = 0;
        let mut in_2m: u32 = 0;
        // SAFETY: Caller guarantees `pin_gpa` and `ctx` remain valid.
        let rc = unsafe { (self.pin_gpa)(self.ctx, gpa, &raw mut dma, &raw mut in_2m) };
        if rc == 0 {
            Some((dma, in_2m != 0))
        } else {
            None
        }
    }

    fn cond_resched(&mut self) {
        // SAFETY: Caller guarantees `cond_resched` and `ctx` remain valid.
        unsafe { (self.cond_resched)(self.ctx) };
    }
}

/// Mirror a 4-entry GA102 PD3 VAS root through `PD2 -> PD1 -> PD0 -> PT_BIG/PT_SMALL`.
///
/// # Safety
/// All non-null pointers must be valid, aligned, and caller-owned.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_vas_mirror_pd3_v1(
    ops: *const VgpuVasMirrorOpsC,
    slice_base: u64,
    slice_size: u64,
    pdb_pa: u64,
    pdb_sys: u32,
    g_pd3: *const u64,
    insts: *const u64,
    inst_cnt: u32,
    scratch: *mut VgpuVasScratch,
    out_res: *mut VgpuVasMirrorResultC,
) -> i32 {
    if ops.is_null()
        || !ops.is_aligned()
        || g_pd3.is_null()
        || !g_pd3.is_aligned()
        || scratch.is_null()
        || !scratch.is_aligned()
        || out_res.is_null()
        || !out_res.is_aligned()
    {
        return VGPU_ERR_INVAL;
    }
    if inst_cnt > 0 && (insts.is_null() || !insts.is_aligned()) {
        return VGPU_ERR_INVAL;
    }
    let Ok(icnt) = usize::try_from(inst_cnt) else {
        return VGPU_ERR_INVAL;
    };
    if icnt > 256 {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: `ops` validated non-null and aligned.
    let cops = unsafe { *ops };
    let (Some(acq), Some(rg), Some(rh), Some(wh), Some(fin), Some(pin), Some(resched)) = (
        cops.pt_acquire,
        cops.pt_read_guest,
        cops.pt_read_host,
        cops.pt_write_host,
        cops.pt_finish,
        cops.pin_gpa,
        cops.cond_resched,
    ) else {
        return VGPU_ERR_INVAL;
    };

    let mut adapter = CVasOps {
        ctx: cops.ctx,
        pt_acquire: acq,
        pt_read_guest: rg,
        pt_read_host: rh,
        pt_write_host: wh,
        pt_finish: fin,
        pin_gpa: pin,
        cond_resched: resched,
    };
    // SAFETY: `g_pd3` points to 4 aligned u64 entries.
    let pd3_arr: [u64; 4] = unsafe { ptr::read(g_pd3.cast::<[u64; 4]>()) };
    let insts_sl = if icnt == 0 {
        &[]
    } else {
        // SAFETY: `insts` validated non-null and aligned for `icnt` elements.
        unsafe { slice::from_raw_parts(insts, icnt) }
    };
    // SAFETY: Caller guarantees exclusive mutable scratch buffer.
    let scr = unsafe { &mut (*scratch).inner };

    let r = vas_mirror_pd3_v1(
        &mut adapter,
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        pdb_pa,
        pdb_sys != 0,
        &pd3_arr,
        insts_sl,
        scr,
    );
    let out = VgpuVasMirrorResultC {
        ok: u32::from(r.ok),
        vid_cnt: r.vid_cnt,
        sys_cnt: r.sys_cnt,
        reserved: 0,
        pd3_dma: r.pd3_dma,
    };
    // SAFETY: `out_res` validated non-null and aligned.
    unsafe {
        ptr::write(out_res, out);
    }
    if r.ok { VGPU_OK } else { VGPU_ERR_INVAL }
}

/// Direct FFI helper for Astra C1 BAR1 VID leaf translation (exposed for Kani/C).
///
/// # Safety
/// `insts` must be valid for `inst_cnt` u64 elements when `inst_cnt > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_translate_bar1_leaf_v1(
    slice_base: u64,
    slice_size: u64,
    gpte: u64,
    leaf_bytes: u64,
    insts: *const u64,
    inst_cnt: u32,
) -> u64 {
    if inst_cnt > 0 && (insts.is_null() || !insts.is_aligned()) {
        return 0;
    }
    let Ok(icnt) = usize::try_from(inst_cnt) else {
        return 0;
    };
    let insts_sl = if icnt == 0 {
        &[]
    } else {
        // SAFETY: `insts` validated non-null and aligned for `icnt` elements.
        unsafe { slice::from_raw_parts(insts, icnt) }
    };
    translate_bar1_vid_leaf(
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        gpte,
        leaf_bytes,
        insts_sl,
        icnt,
    )
}

/// Direct FFI helper for Astra C1 VAS VID leaf translation (exposed for Kani/C).
///
/// # Safety
/// `insts` must be valid for `inst_cnt` u64 elements when `inst_cnt > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_translate_vas_leaf_v1(
    slice_base: u64,
    slice_size: u64,
    gpte: u64,
    leaf_bytes: u64,
    insts: *const u64,
    inst_cnt: u32,
) -> u64 {
    if inst_cnt > 0 && (insts.is_null() || !insts.is_aligned()) {
        return 0;
    }
    let Ok(icnt) = usize::try_from(inst_cnt) else {
        return 0;
    };
    let insts_sl = if icnt == 0 {
        &[]
    } else {
        // SAFETY: `insts` validated non-null and aligned for `icnt` elements.
        unsafe { slice::from_raw_parts(insts, icnt) }
    };
    translate_vas_vid_leaf(
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        gpte,
        leaf_bytes,
        insts_sl,
        icnt,
    )
}

/// Canonical VAS mirror PT-node level tag for `(va, geom_level)` so
/// `COPY_SERVER_RESERVED_PDES` and `vgpu_vas_mirror_pd3_v1` always acquire the
/// exact same restricted/ordinary node (Astra PR #4 Round-2 #8).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_vas_mirror_node_level_v1(va: u64, geom_level: u8) -> u8 {
    vas_mirror_node_level_for_va(va, geom_level)
}

// ---------------------------------------------------------------------------
// 4. GB202 6-Level 57-bit GMMU V3 FFI Exports
// ---------------------------------------------------------------------------

/// Walk a GB202 6-level 57-bit GMMU V3 page table (`SINGLE_PD4E` or `CHAN_PDB`).
///
/// # Safety
/// `read_fn` must be valid, `out_res` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_gmmu_walk_v3(
    root_kind: u32,
    root_val: u64,
    root_is_sys: u32,
    va: u64,
    dirty_path_only: u32,
    ctx: *mut c_void,
    read_fn: Option<VgpuReadGuestMemFn>,
    out_res: *mut VgpuWalkResultC,
) -> i32 {
    if out_res.is_null() || !out_res.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    let Some(rfn) = read_fn else {
        return VGPU_ERR_INVAL;
    };
    let root = match root_kind {
        VGPU_WALK_ROOT_SINGLE_PD4E => WalkRoot::SinglePd4e { pd4e: root_val },
        VGPU_WALK_ROOT_CHAN_PDB => WalkRoot::ChanPdb {
            pdb_pa: root_val,
            pdb_sys: root_is_sys != 0,
        },
        _ => return VGPU_ERR_INVAL,
    };
    let mut rdr = CGuestReader { ctx, read_fn: rfn };
    let r = gmmu_walk_v3(&mut rdr, root, va, dirty_path_only != 0);
    let out = VgpuWalkResultC {
        found: u32::from(r.found),
        is_sys: u32::from(r.is_sys),
        all_pt_vid: u32::from(r.all_pt_vid),
        vid_pt_cnt: r.vid_pt_cnt,
        is_msg_kind: u32::from(r.is_msg_kind),
        pad_msg: 0,
        pa_pg: r.pa_pg,
        vid_pt_pages: r.vid_pt_pages,
    };
    // SAFETY: `out_res` validated non-null and aligned.
    unsafe {
        ptr::write(out_res, out);
    }
    VGPU_OK
}

/// Decode a GB202 GMMU V3 PDE entry (`4 KiB` table or `256 B` PT_BIG).
/// Returns: `0 = invalid`, `1 = sparse`, `2 = VID`, `3 = SYS`, writing PA to `out_pa`.
///
/// # Safety
/// `out_pa` must be non-null and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_gmmu_decode_pde_v3(
    entry: u64,
    is_big_pt: u32,
    out_pa: *mut u64,
) -> u32 {
    if out_pa.is_null() || !out_pa.is_aligned() {
        return 0;
    }
    let (tag, pa) = match decode_v3_pde(entry, is_big_pt != 0) {
        V3PdeTarget::Invalid => (0u32, 0u64),
        V3PdeTarget::Sparse => (1u32, 0u64),
        V3PdeTarget::Vid(p) => (2u32, p),
        V3PdeTarget::Sys(p) => (3u32, p),
    };
    // SAFETY: `out_pa` validated non-null and aligned.
    unsafe {
        ptr::write(out_pa, pa);
    }
    tag
}

/// Encode a Verus-verified GB202 GMMU V3 VRAM 4 KiB PDE (`0` if invalid/misaligned).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_gmmu_encode_vram_pde4k_v3(vram_pa: u64) -> u64 {
    v3_encode_vram_pde4k(vram_pa)
}

/// Encode a Verus-verified GB202 GMMU V3 VRAM 256 B PT_BIG PDE (`0` if invalid/misaligned).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_gmmu_encode_vram_pde_big_v3(vram_pa: u64) -> u64 {
    v3_encode_vram_pde_big(vram_pa)
}

/// Build a Verus-verified GB202 GMMU V3 VID leaf PTE (`0` if invalid/out of slice).
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_gmmu_build_vid_leaf_v3(
    slice_base: u64,
    slice_size: u64,
    gpte: u64,
    leaf_bytes: u64,
) -> u64 {
    v3_build_vid_leaf_aligned(
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        gpte,
        leaf_bytes,
        false,
        VolPolicy::Guest,
    )
    .unwrap_or(0)
}

/// Execute physical BAR1 PD0 mirroring for GB202 GMMU V3 with Pass-0 `SMSKED_MESSAGE`
/// EPT pre-scan and Verus-proved Astra C1 exclusion.
///
/// Returns `VGPU_ERR_UNSUPPORTED` (`-EOPNOTSUPP`) before any host VRAM page-table write
/// if an `SMSKED_MESSAGE` leaf falls inside `[ept_slot_lo..ept_slot_hi)`.
///
/// # Safety
/// All non-null pointers must be valid, aligned, and sized for `pd0_slots * 2` u64s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_bar1_mirror_pd0_v3_ept(
    ops: *const VgpuBar1MirrorOpsC,
    slice_base: u64,
    slice_size: u64,
    g_pd0: *const u64,
    pd0_slots: u32,
    ept_slot_lo: u32,
    ept_slot_hi: u32,
    pt_small_base: u64,
    pt_big_base: u64,
    pt_big_stride: u64,
    insts: *const u64,
    inst_cnt: u32,
    pd0_cache: *mut u64,
    pt_hash: *mut u64,
    scratch: *mut VgpuBar1Scratch,
    out_stats: *mut VgpuBar1MirrorStatsC,
) -> i32 {
    if ops.is_null()
        || !ops.is_aligned()
        || g_pd0.is_null()
        || !g_pd0.is_aligned()
        || pd0_cache.is_null()
        || !pd0_cache.is_aligned()
        || pt_hash.is_null()
        || !pt_hash.is_aligned()
        || scratch.is_null()
        || !scratch.is_aligned()
        || out_stats.is_null()
        || !out_stats.is_aligned()
        || ept_slot_lo > ept_slot_hi
    {
        return VGPU_ERR_INVAL;
    }
    if inst_cnt > 0 && (insts.is_null() || !insts.is_aligned()) {
        return VGPU_ERR_INVAL;
    }
    let Some(u64_len) = usize::try_from(pd0_slots).ok().and_then(|s| s.checked_mul(2)) else {
        return VGPU_ERR_INVAL;
    };
    if pd0_slots > 128 || u64_len > 256 {
        return VGPU_ERR_INVAL;
    }
    let Ok(icnt) = usize::try_from(inst_cnt) else {
        return VGPU_ERR_INVAL;
    };
    if icnt > 256 {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: `ops` validated non-null and aligned.
    let cops = unsafe { *ops };
    let (Some(rg), Some(wv), Some(npb), Some(nm4), Some(nm2)) = (
        cops.read_guest,
        cops.write_vram,
        cops.note_pt_bloom,
        cops.note_mapped_4k,
        cops.note_mapped_2m,
    ) else {
        return VGPU_ERR_INVAL;
    };

    let mut adapter = CBar1Ops {
        ctx: cops.ctx,
        read_guest: rg,
        write_vram: wv,
        note_pt_bloom: npb,
        note_mapped_4k: nm4,
        note_mapped_2m: nm2,
    };
    // SAFETY: Slices are caller-owned, aligned, and valid for `u64_len` elements.
    let g_pd0_sl = unsafe { slice::from_raw_parts(g_pd0, u64_len) };
    let insts_sl = if icnt == 0 {
        &[]
    } else {
        // SAFETY: `insts` validated non-null and aligned for `icnt` elements.
        unsafe { slice::from_raw_parts(insts, icnt) }
    };
    // SAFETY: Caller guarantees disjoint mutable slices of length `u64_len`.
    let pd0_cache_sl = unsafe { slice::from_raw_parts_mut(pd0_cache, u64_len) };
    // SAFETY: Caller guarantees disjoint mutable slices of length `u64_len`.
    let pt_hash_sl = unsafe { slice::from_raw_parts_mut(pt_hash, u64_len) };
    // SAFETY: Caller guarantees exclusive mutable scratch buffer.
    let scr = unsafe { &mut (*scratch).inner };

    let st = bar1_mirror_pd0_v3(
        &mut adapter,
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        g_pd0_sl,
        pd0_slots,
        ept_slot_lo,
        ept_slot_hi,
        pt_small_base,
        pt_big_base,
        pt_big_stride,
        insts_sl,
        pd0_cache_sl,
        pt_hash_sl,
        scr,
    );
    let out = VgpuBar1MirrorStatsC {
        changed: u32::from(st.changed),
        has_mapped_vram: u32::from(st.has_mapped_vram),
        vid_cnt: st.vid_cnt,
        sys_cnt: st.sys_cnt,
    };
    // SAFETY: `out_stats` validated non-null and aligned.
    unsafe {
        ptr::write(out_stats, out);
    }
    if st.smsked_in_ept {
        crate::VGPU_ERR_UNSUPPORTED
    } else if st.ok {
        VGPU_OK
    } else {
        VGPU_ERR_PRI
    }
}

/// Mirror a 2-entry GB202 57-bit PD4 VAS root through `PD3 -> PD2 -> PD1 -> PD0 -> PT_BIG/PT_SMALL`.
///
/// # Safety
/// All non-null pointers must be valid, aligned, and caller-owned.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vgpu_vas_mirror_pd4_v3(
    ops: *const VgpuVasMirrorOpsC,
    slice_base: u64,
    slice_size: u64,
    pdb_pa: u64,
    pdb_sys: u32,
    g_pd4: *const u64,
    insts: *const u64,
    inst_cnt: u32,
    scratch: *mut VgpuVasScratch,
    out_res: *mut VgpuVasMirrorResultC,
) -> i32 {
    if ops.is_null()
        || !ops.is_aligned()
        || g_pd4.is_null()
        || !g_pd4.is_aligned()
        || scratch.is_null()
        || !scratch.is_aligned()
        || out_res.is_null()
        || !out_res.is_aligned()
    {
        return VGPU_ERR_INVAL;
    }
    if inst_cnt > 0 && (insts.is_null() || !insts.is_aligned()) {
        return VGPU_ERR_INVAL;
    }
    let Ok(icnt) = usize::try_from(inst_cnt) else {
        return VGPU_ERR_INVAL;
    };
    if icnt > 256 {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: `ops` validated non-null and aligned.
    let cops = unsafe { *ops };
    let (Some(acq), Some(rg), Some(rh), Some(wh), Some(fin), Some(pin), Some(resched)) = (
        cops.pt_acquire,
        cops.pt_read_guest,
        cops.pt_read_host,
        cops.pt_write_host,
        cops.pt_finish,
        cops.pin_gpa,
        cops.cond_resched,
    ) else {
        return VGPU_ERR_INVAL;
    };

    let mut adapter = CVasOps {
        ctx: cops.ctx,
        pt_acquire: acq,
        pt_read_guest: rg,
        pt_read_host: rh,
        pt_write_host: wh,
        pt_finish: fin,
        pin_gpa: pin,
        cond_resched: resched,
    };
    // SAFETY: `g_pd4` points to 2 aligned u64 entries.
    let pd4_arr: [u64; 2] = unsafe { ptr::read(g_pd4.cast::<[u64; 2]>()) };
    let insts_sl = if icnt == 0 {
        &[]
    } else {
        // SAFETY: `insts` validated non-null and aligned for `icnt` elements.
        unsafe { slice::from_raw_parts(insts, icnt) }
    };
    // SAFETY: Caller guarantees exclusive mutable scratch buffer.
    let scr = unsafe { &mut (*scratch).inner };

    let r = vas_mirror_pd4_v3(
        &mut adapter,
        VramSlice {
            base: slice_base,
            size: slice_size,
        },
        pdb_pa,
        pdb_sys != 0,
        &pd4_arr,
        insts_sl,
        scr,
    );
    let out = VgpuVasMirrorResultC {
        ok: u32::from(r.ok),
        vid_cnt: r.vid_cnt,
        sys_cnt: r.sys_cnt,
        reserved: 0,
        pd3_dma: r.pd3_dma,
    };
    // SAFETY: `out_res` validated non-null and aligned.
    unsafe {
        ptr::write(out_res, out);
    }
    if r.ok { VGPU_OK } else { VGPU_ERR_INVAL }
}

/// Canonical 57-bit GMMU V3 VAS mirror PT-node level tag for `(va, geom_level)`.
#[unsafe(no_mangle)]
pub extern "C" fn vgpu_vas_mirror_node_level_v3(va: u64, geom_level: u8) -> u8 {
    vas_mirror_node_level_for_va_v3(va, geom_level)
}
