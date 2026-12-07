//! Callback-based `#![no_std]`, `#![forbid(unsafe_code)]`, panic-free GA102
//! GMMU V2 page-table walker, channel VAS mirror engine, and physical BAR1
//! VRAM-PT mirror engine.
//!
//! All large scratch buffers are owned by the caller (per-VM heap allocation)
//! so kernel stack frames stay strictly `< 512` bytes. Every security decision
//! (5-level GA102 VA index extraction with 8-bit PD0, VID slice containment,
//! Astra C1 `inst_base` BAR1 exclusion & VAS read-only protection, SYS leaf
//! `PRIV` clearing & `KIND` sanitization, PEER refusal) delegates directly to
//! Verus-proved functions in `vgpu_core`.

#![allow(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::if_not_else,
    clippy::verbose_bit_mask,
    clippy::manual_slice_fill
)]

use vgpu_core::gmmu::{Ap, pte_ap, synth_4k_from_large};
use vgpu_core::gmmu_ga102::{
    CANONICAL_SPARSE, Ga102LeafTarget, Ga102PdeTarget, Pd0BigEntry, SHADOW_VA_HOLE_PD1,
    SHADOW_VA_HOLE_PD2, SHADOW_VA_HOLE_PD3, decode_ga102_leaf, decode_ga102_pd0_big,
    decode_ga102_pde, encode_sys_pde_big, encode_sys_pde4k, encode_vram_pde_big,
    encode_vram_pde4k, fnv1a_u64s, ga102_va_indices, overlaps_any_inst, translate_bar1_vid_leaf,
    translate_vas_vid_leaf,
};
use vgpu_core::leaf::build_sys_leaf_sanitized;
use vgpu_core::types::{PAGE_4K, PAGE_64K, VramSlice, WIN_2M};

// ---------------------------------------------------------------------------
// 1. GA102 5-level GMMU V2 Walker (replaces mdev_gmmu_v2_walk & mark_va_path)
// ---------------------------------------------------------------------------

/// Maximum number of VID PT page addresses recorded along a single 5-level walk.
pub const MAX_WALK_VID_PTS: usize = 6;

/// Root specification for a GA102 GMMU walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkRoot {
    /// Single pre-fetched PD3 entry (BAR1 / BAR2 aperture or cached channel PD3E).
    SinglePd3e { pd3e: u64 },
    /// Full 5-level walk starting from channel PDB (`inst+0x200`).
    ChanPdb { pdb_pa: u64, pdb_sys: bool },
}

/// Output of [`gmmu_walk_v1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkResult {
    /// True iff a valid VID/SYS leaf was resolved.
    pub found: bool,
    /// 4 KiB-aligned guest PA (caller adds `va & 0xfff`).
    pub pa_pg: u64,
    /// True if resolved leaf targets guest SYSMEM (`SYS_COH`/`SYS_NCOH`).
    pub is_sys: bool,
    /// True iff every traversed page-table level (including leaf PT) was VID_MEM.
    pub all_pt_vid: bool,
    /// Guest VID page-table 4 KiB page addresses visited during this walk.
    pub vid_pt_pages: [u64; MAX_WALK_VID_PTS],
    /// Number of valid entries in `vid_pt_pages`.
    pub vid_pt_cnt: u32,
}

impl WalkResult {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            found: false,
            pa_pg: 0,
            is_sys: false,
            all_pt_vid: false,
            vid_pt_pages: [0; MAX_WALK_VID_PTS],
            vid_pt_cnt: 0,
        }
    }

    fn note_vid_pt(&mut self, pa: u64) {
        let pg = pa & !0xfffu64;
        if pg == 0 {
            return;
        }
        let idx = usize::try_from(self.vid_pt_cnt).unwrap_or(MAX_WALK_VID_PTS);
        if let Some(slot) = self.vid_pt_pages.get_mut(idx) {
            *slot = pg;
            if let Some(next) = self.vid_pt_cnt.checked_add(1) {
                self.vid_pt_cnt = next;
            }
        }
    }
}

/// Guest memory reader callback for GMMU V2 walks.
pub trait GuestMemReader {
    /// Read `dst.len()` bytes from guest VID (`is_sys == false`) or SYS (`is_sys == true`)
    /// physical address `pa`. Returns `true` on success.
    fn read_guest(&mut self, pa: u64, is_sys: bool, dst: &mut [u8]) -> bool;
}

fn read_u64<R: GuestMemReader>(rdr: &mut R, pa: u64, is_sys: bool) -> Option<u64> {
    let mut buf = [0u8; 8];
    if rdr.read_guest(pa, is_sys, &mut buf) {
        Some(u64::from_le_bytes(buf))
    } else {
        None
    }
}

fn read_u64_pair<R: GuestMemReader>(rdr: &mut R, pa: u64, is_sys: bool) -> Option<(u64, u64)> {
    let mut buf = [0u8; 16];
    if rdr.read_guest(pa, is_sys, &mut buf) {
        let lo = u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        let hi = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        Some((lo, hi))
    } else {
        None
    }
}

/// Walk a GA102 5-level GMMU V2 page table using Verus-proved 2/9/9/8-bit
/// index extraction (`ga102_va_indices`) and PDE/PTE decoders.
///
/// When `dirty_path_only` is `true`, records every VID PT page along the path
/// (including both `PT_BIG` and `PT_SMALL` pointers at PD0) without reading
/// leaf tables — replacing C `mdev_mark_va_path_dirty`.
pub fn gmmu_walk_v1<R: GuestMemReader>(
    rdr: &mut R,
    root: WalkRoot,
    va: u64,
    dirty_path_only: bool,
) -> WalkResult {
    let mut res = WalkResult::empty();
    let idx = ga102_va_indices(va);

    let pd3e = match root {
        WalkRoot::SinglePd3e { pd3e } => {
            if pd3e == 0 || (va >> 47) != 0 {
                return res;
            }
            pd3e
        },
        WalkRoot::ChanPdb { pdb_pa, pdb_sys } => {
            if pdb_pa == 0 || (va >> 49) != 0 {
                return res;
            }
            if !pdb_sys {
                res.note_vid_pt(pdb_pa);
            }
            let off = u64::from(idx.pd3).wrapping_mul(8);
            let Some(addr) = pdb_pa.checked_add(off) else {
                return res;
            };
            let Some(e) = read_u64(rdr, addr, pdb_sys) else {
                return res;
            };
            if e == 0 {
                return res;
            }
            e
        },
    };

    // PD3 -> PD2
    let (pd2_pa, pd2_sys) = match decode_ga102_pde(pd3e, false) {
        Ga102PdeTarget::Vid(pa) => {
            res.note_vid_pt(pa);
            (pa, false)
        },
        Ga102PdeTarget::Sys(pa) => (pa, true),
        Ga102PdeTarget::Invalid | Ga102PdeTarget::Sparse => return res,
    };

    // PD2 -> PD1
    let Some(pd2_ent_pa) = pd2_pa.checked_add(u64::from(idx.pd2).wrapping_mul(8)) else {
        return res;
    };
    let Some(e2) = read_u64(rdr, pd2_ent_pa, pd2_sys) else {
        return res;
    };
    let (pd1_pa, pd1_sys) = match decode_ga102_pde(e2, false) {
        Ga102PdeTarget::Vid(pa) => {
            res.note_vid_pt(pa);
            (pa, false)
        },
        Ga102PdeTarget::Sys(pa) => (pa, true),
        Ga102PdeTarget::Invalid | Ga102PdeTarget::Sparse => return res,
    };

    // PD1 -> PD0
    let Some(pd1_ent_pa) = pd1_pa.checked_add(u64::from(idx.pd1).wrapping_mul(8)) else {
        return res;
    };
    let Some(e1) = read_u64(rdr, pd1_ent_pa, pd1_sys) else {
        return res;
    };
    let (pd0_pa, pd0_sys) = match decode_ga102_pde(e1, false) {
        Ga102PdeTarget::Vid(pa) => {
            res.note_vid_pt(pa);
            (pa, false)
        },
        Ga102PdeTarget::Sys(pa) => (pa, true),
        Ga102PdeTarget::Invalid | Ga102PdeTarget::Sparse => return res,
    };

    // PD0 dual PDE (8-bit index < 256, 16 B stride)
    let Some(pd0_ent_pa) = pd0_pa.checked_add(u64::from(idx.pd0).wrapping_mul(16)) else {
        return res;
    };
    let Some((big, small)) = read_u64_pair(rdr, pd0_ent_pa, pd0_sys) else {
        return res;
    };

    if dirty_path_only {
        if let Ga102PdeTarget::Vid(b_pa) = decode_ga102_pde(big, true) {
            res.note_vid_pt(b_pa);
        }
        if let Ga102PdeTarget::Vid(s_pa) = decode_ga102_pde(small, false) {
            res.note_vid_pt(s_pa);
        }
        return res;
    }

    let mut upper_all_vid = !pd2_sys && !pd1_sys && !pd0_sys;
    let va_pg = va & !0xfffu64;

    // 1. 4 KiB PT_SMALL takes precedence
    match decode_ga102_pde(small, false) {
        Ga102PdeTarget::Vid(pt) if pt != 0 => {
            res.note_vid_pt(pt);
            if let Some(ent_pa) = pt.checked_add(u64::from(idx.pt_small).wrapping_mul(8))
                && let Some(pte) = read_u64(rdr, ent_pa, false)
            {
                match decode_ga102_leaf(pte) {
                    Ga102LeafTarget::Vid(pa) => {
                        res.found = true;
                        res.pa_pg = pa;
                        res.is_sys = false;
                        res.all_pt_vid = upper_all_vid;
                        return res;
                    },
                    Ga102LeafTarget::Sys(pa) => {
                        res.found = true;
                        res.pa_pg = pa;
                        res.is_sys = true;
                        res.all_pt_vid = upper_all_vid;
                        return res;
                    },
                    Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => {},
                }
            }
        },
        Ga102PdeTarget::Sys(pt) if pt != 0 => {
            // Observing an invalid/sparse entry in a guest-writable SYS small PT
            // makes any subsequent fallback (2 MiB leaf or 64 KiB PT_BIG) depend
            // on SYS memory, so it MUST NOT be cached in the VID-only SW TLB
            // (Astra Round-2 #3).
            upper_all_vid = false;
            if let Some(ent_pa) = pt.checked_add(u64::from(idx.pt_small).wrapping_mul(8))
                && let Some(pte) = read_u64(rdr, ent_pa, true)
            {
                match decode_ga102_leaf(pte) {
                    Ga102LeafTarget::Vid(pa) => {
                        res.found = true;
                        res.pa_pg = pa;
                        res.is_sys = false;
                        res.all_pt_vid = false;
                        return res;
                    },
                    Ga102LeafTarget::Sys(pa) => {
                        res.found = true;
                        res.pa_pg = pa;
                        res.is_sys = true;
                        res.all_pt_vid = false;
                        return res;
                    },
                    Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => {},
                }
            }
        },
        _ => {},
    }

    // 2. 2 MiB leaf in big half
    match decode_ga102_leaf(big) {
        Ga102LeafTarget::Vid(pa) => {
            if let Some(full_pa) = pa.checked_add(va_pg & 0x1f_f000u64) {
                res.found = true;
                res.pa_pg = full_pa;
                res.is_sys = false;
                res.all_pt_vid = upper_all_vid;
                return res;
            }
        },
        Ga102LeafTarget::Sys(pa) => {
            if let Some(full_pa) = pa.checked_add(va_pg & 0x1f_f000u64) {
                res.found = true;
                res.pa_pg = full_pa;
                res.is_sys = true;
                res.all_pt_vid = upper_all_vid;
                return res;
            }
        },
        Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => {},
    }

    // 3. 64 KiB PT_BIG
    match decode_ga102_pde(big, true) {
        Ga102PdeTarget::Vid(pt) if pt != 0 => {
            res.note_vid_pt(pt);
            if let Some(ent_pa) = pt.checked_add(u64::from(idx.pt_big).wrapping_mul(8))
                && let Some(pte) = read_u64(rdr, ent_pa, false)
            {
                match decode_ga102_leaf(pte) {
                    Ga102LeafTarget::Vid(pa) => {
                        if let Some(full_pa) = pa.checked_add(va_pg & 0xf000u64) {
                            res.found = true;
                            res.pa_pg = full_pa;
                            res.is_sys = false;
                            res.all_pt_vid = upper_all_vid;
                            return res;
                        }
                    },
                    Ga102LeafTarget::Sys(pa) => {
                        if let Some(full_pa) = pa.checked_add(va_pg & 0xf000u64) {
                            res.found = true;
                            res.pa_pg = full_pa;
                            res.is_sys = true;
                            res.all_pt_vid = upper_all_vid;
                            return res;
                        }
                    },
                    Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => {},
                }
            }
        },
        Ga102PdeTarget::Sys(pt) if pt != 0 => {
            if let Some(ent_pa) = pt.checked_add(u64::from(idx.pt_big).wrapping_mul(8))
                && let Some(pte) = read_u64(rdr, ent_pa, true)
            {
                match decode_ga102_leaf(pte) {
                    Ga102LeafTarget::Vid(pa) => {
                        if let Some(full_pa) = pa.checked_add(va_pg & 0xf000u64) {
                            res.found = true;
                            res.pa_pg = full_pa;
                            res.is_sys = false;
                            res.all_pt_vid = false;
                            return res;
                        }
                    },
                    Ga102LeafTarget::Sys(pa) => {
                        if let Some(full_pa) = pa.checked_add(va_pg & 0xf000u64) {
                            res.found = true;
                            res.pa_pg = full_pa;
                            res.is_sys = true;
                            res.all_pt_vid = false;
                            return res;
                        }
                    },
                    Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => {},
                }
            }
        },
        _ => {},
    }

    res
}

// ---------------------------------------------------------------------------
// 2. Physical BAR1 VRAM-PT Mirror Engine (replaces mdev_sync_bar1_hw loop)
// ---------------------------------------------------------------------------

/// Callbacks for physical BAR1 EPT mirroring.
pub trait Bar1MirrorOps {
    fn read_guest_u64s(&mut self, pa: u64, is_sys: bool, dst: &mut [u64]) -> bool;
    fn write_vram_u64s(&mut self, vram_pa: u64, src: &[u64]) -> bool;
    fn note_pt_bloom(&mut self, pa: u64);
    fn note_mapped_4k(&mut self, gpa: u64);
    fn note_mapped_2m(&mut self, gpa: u64);
}

/// Caller-owned heap scratch buffers for [`bar1_mirror_pd0_v1`] (zero stack bloat).
pub struct Bar1MirrorScratch {
    pub tmp_sml: [u64; 512],
    pub tmp_pt: [u64; 32],
    pub h_pt: [u64; 512],
}

/// Output summary from [`bar1_mirror_pd0_v1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bar1MirrorStats {
    /// `true` iff every guest PT read and host VRAM PT write succeeded (Astra #6).
    pub ok: bool,
    pub changed: bool,
    pub has_mapped_vram: bool,
    pub vid_cnt: u32,
    pub sys_cnt: u32,
}

/// Mirror `pd0_slots` dual-PDE entries for one VM's physical BAR1 slot with
/// Verus-proved Astra C1 `inst_base` exclusion (splitting overlapping 64K/2M
/// leaves down to 4K `PT_SMALL` while leaving exact `inst_base` pages invalid).
#[allow(clippy::too_many_arguments)]
pub fn bar1_mirror_pd0_v1<O: Bar1MirrorOps>(
    ops: &mut O,
    sl: VramSlice,
    g_pd0: &[u64],
    pd0_slots: u32,
    pt_small_base: u64,
    pt_big_base: u64,
    pt_big_stride: u64,
    insts: &[u64],
    pd0_cache: &mut [u64],
    pt_hash: &mut [u64],
    scratch: &mut Bar1MirrorScratch,
) -> Bar1MirrorStats {
    let mut stats = Bar1MirrorStats {
        ok: true,
        changed: false,
        has_mapped_vram: false,
        vid_cnt: 0,
        sys_cnt: 0,
    };
    let inst_cnt = insts.len();
    let slots = usize::try_from(pd0_slots).unwrap_or(0);

    let mut i: usize = 0;
    while i < slots {
        let Some(idx_big) = i.checked_mul(2) else {
            break;
        };
        let Some(idx_sml) = idx_big.checked_add(1) else {
            break;
        };
        let (Some(&g_big), Some(&g_sml)) = (g_pd0.get(idx_big), g_pd0.get(idx_sml)) else {
            break;
        };
        let Some(vram_sml_pa) = u64::try_from(i)
            .ok()
            .and_then(|v| v.checked_mul(PAGE_4K))
            .and_then(|off| pt_small_base.checked_add(off))
        else {
            break;
        };

        let mut h_big: u64 = 0;
        let mut g_sml_present = false;
        let mut g_sml_sparse = false;
        let mut split_2m = false;
        let mut split_big_mask: u32 = 0;
        let mut g_sml_hash: u64 = 0;
        let mut big_pt_hash: u64 = 0;

        // 1. Read guest 4 KiB PT_SMALL (deferred write so 64K/2M splits can merge cleanly).
        match decode_ga102_pde(g_sml, false) {
            Ga102PdeTarget::Sparse => {
                g_sml_sparse = true;
                g_sml_hash = 0x5a5a_0009u64;
            },
            Ga102PdeTarget::Vid(s_pa) => {
                ops.note_pt_bloom(s_pa);
                if ops.read_guest_u64s(s_pa, false, &mut scratch.tmp_sml) {
                    g_sml_present = true;
                    g_sml_hash = fnv1a_u64s(&scratch.tmp_sml) ^ 0x5a5a_0001u64;
                } else {
                    stats.ok = false;
                }
            },
            Ga102PdeTarget::Sys(s_pa) => {
                if ops.read_guest_u64s(s_pa, true, &mut scratch.tmp_sml) {
                    g_sml_present = true;
                    g_sml_hash = fnv1a_u64s(&scratch.tmp_sml) ^ 0x5a5a_0001u64;
                } else {
                    stats.ok = false;
                }
            },
            Ga102PdeTarget::Invalid => {},
        }

        // 2. 2 MiB leaf OR 64 KiB PT_BIG (VID_MEM only; split any leaf overlapping inst_base).
        // Discriminate leaf (bit 0 == 1) vs directory (bit 0 == 0) via Verus-verified
        // `decode_ga102_pd0_big` BEFORE checking VOL (Astra Critical Finding #1).
        match decode_ga102_pd0_big(g_big) {
            Pd0BigEntry::LeafVid(gpa) => {
                if overlaps_any_inst(gpa, WIN_2M, insts, inst_cnt) {
                    split_2m = true;
                } else {
                    let nv = translate_bar1_vid_leaf(sl, g_big, WIN_2M, insts, inst_cnt);
                    if nv != 0 {
                        ops.note_mapped_2m(gpa);
                        stats.has_mapped_vram = true;
                        stats.vid_cnt = stats.vid_cnt.saturating_add(1);
                        h_big = nv;
                    }
                }
            },
            Pd0BigEntry::LeafSys(_) => {
                stats.sys_cnt = stats.sys_cnt.saturating_add(1);
            },
            Pd0BigEntry::Sparse => {
                // Publish strictly canonical sparse (0x8), never raw guest address bits.
                h_big = CANONICAL_SPARSE;
            },
            Pd0BigEntry::DirVid(b_pa) | Pd0BigEntry::DirSys(b_pa) => {
                let b_sys = matches!(decode_ga102_pd0_big(g_big), Pd0BigEntry::DirSys(_));
                if !b_sys {
                    ops.note_pt_bloom(b_pa);
                }
                if !ops.read_guest_u64s(b_pa, b_sys, &mut scratch.tmp_pt) {
                    stats.ok = false;
                } else if let Some(vram_pt_pa) = u64::try_from(i)
                    .ok()
                    .and_then(|v| v.checked_mul(pt_big_stride))
                    .and_then(|off| pt_big_base.checked_add(off))
                {
                    let mut j: usize = 0;
                    while j < 32 {
                        if let Some(&gp) = scratch.tmp_pt.get(j)
                            && let Ga102LeafTarget::Vid(gpa) = decode_ga102_leaf(gp)
                            && overlaps_any_inst(gpa, PAGE_64K, insts, inst_cnt)
                            && let Ok(shift) = u32::try_from(j)
                        {
                            split_big_mask |= 1u32.wrapping_shl(shift);
                        }
                        j = j.saturating_add(1);
                    }
                    big_pt_hash = fnv1a_u64s(&scratch.tmp_pt)
                        ^ 0xa5a5_0002u64
                        ^ (u64::from(split_big_mask) << 32);
                    let cached_hash = pt_hash.get(idx_big).copied().unwrap_or(0);
                    let mut big_write_ok = true;
                    if cached_hash != big_pt_hash {
                        j = 0;
                        while j < 32 {
                            let gp = scratch.tmp_pt.get(j).copied().unwrap_or(0);
                            let split_bit = u32::try_from(j)
                                .map_or(0, |s| split_big_mask & 1u32.wrapping_shl(s));
                            let nv = if split_bit == 0 {
                                let r = translate_bar1_vid_leaf(
                                    sl, gp, PAGE_64K, insts, inst_cnt,
                                );
                                if r != 0 {
                                    stats.vid_cnt = stats.vid_cnt.saturating_add(1);
                                }
                                r
                            } else {
                                0
                            };
                            if let Some(dst) = scratch.h_pt.get_mut(j) {
                                *dst = nv;
                            }
                            j = j.saturating_add(1);
                        }
                        big_write_ok = scratch
                            .h_pt
                            .get(..32)
                            .is_some_and(|sub| ops.write_vram_u64s(vram_pt_pa, sub));
                        if big_write_ok {
                            if let Some(hslot) = pt_hash.get_mut(idx_big) {
                                *hslot = big_pt_hash;
                            }
                            stats.changed = true;
                        } else {
                            stats.ok = false;
                        }
                    }
                    if big_write_ok {
                        j = 0;
                        while j < 32 {
                            let split_bit = u32::try_from(j)
                                .map_or(0, |s| split_big_mask & 1u32.wrapping_shl(s));
                            if split_bit == 0
                                && let Some(&gp) = scratch.tmp_pt.get(j)
                                && let Ga102LeafTarget::Vid(gpa) = decode_ga102_leaf(gp)
                                && gpa.checked_add(PAGE_64K).is_some_and(|e| e <= sl.size)
                            {
                                let mut p: u64 = 0;
                                while p < 16 {
                                    if let Some(pg) = gpa.checked_add(p.wrapping_mul(PAGE_4K)) {
                                        ops.note_mapped_4k(pg);
                                    }
                                    p = p.saturating_add(1);
                                }
                                stats.has_mapped_vram = true;
                            }
                            j = j.saturating_add(1);
                        }
                        h_big = encode_vram_pde_big(g_big, vram_pt_pa);
                    }
                } else {
                    stats.ok = false;
                }
            },
            Pd0BigEntry::Invalid => {},
        }

        // 3. Materialize PT_SMALL (native 4K leaves + any split 64K/2M windows excluding inst_base).
        let h_sml: u64;
        if g_sml_present || split_2m || split_big_mask != 0 {
            let mut sml_key = g_sml_hash;
            if split_2m {
                sml_key ^= g_big ^ 0x2000_0001u64;
            }
            if split_big_mask != 0 {
                sml_key ^= big_pt_hash ^ 0x6400_0001u64;
            }
            let cached_sml = pt_hash.get(idx_sml).copied().unwrap_or(0);
            if cached_sml != sml_key {
                if g_sml_present {
                    let mut j: usize = 0;
                    while j < 512 {
                        let gp = scratch.tmp_sml.get(j).copied().unwrap_or(0);
                        let nv = match decode_ga102_leaf(gp) {
                            Ga102LeafTarget::Vid(_) => {
                                let r =
                                    translate_bar1_vid_leaf(sl, gp, PAGE_4K, insts, inst_cnt);
                                if r != 0 {
                                    stats.vid_cnt = stats.vid_cnt.saturating_add(1);
                                }
                                r
                            },
                            Ga102LeafTarget::Sys(_) => {
                                stats.sys_cnt = stats.sys_cnt.saturating_add(1);
                                0
                            },
                            Ga102LeafTarget::Invalid | Ga102LeafTarget::Sparse => 0,
                        };
                        if let Some(dst) = scratch.h_pt.get_mut(j) {
                            *dst = nv;
                        }
                        j = j.saturating_add(1);
                    }
                } else if g_sml_sparse {
                    for dst in &mut scratch.h_pt {
                        *dst = 0x8u64;
                    }
                } else {
                    for dst in &mut scratch.h_pt {
                        *dst = 0u64;
                    }
                }

                if split_2m {
                    let mut j: usize = 0;
                    while j < 512 {
                        let nv = u64::try_from(j)
                            .ok()
                            .and_then(|sub| synth_4k_from_large(g_big, sub))
                            .map_or(0, |sub_gp| {
                                let r =
                                    translate_bar1_vid_leaf(sl, sub_gp, PAGE_4K, insts, inst_cnt);
                                if r != 0 {
                                    stats.vid_cnt = stats.vid_cnt.saturating_add(1);
                                }
                                r
                            });
                        if let Some(dst) = scratch.h_pt.get_mut(j) {
                            *dst = nv;
                        }
                        j = j.saturating_add(1);
                    }
                } else if split_big_mask != 0 {
                    let mut j: usize = 0;
                    while j < 32 {
                        let split_bit = u32::try_from(j)
                            .map_or(0, |s| split_big_mask & 1u32.wrapping_shl(s));
                        if split_bit != 0
                            && let Some(&gp) = scratch.tmp_pt.get(j)
                        {
                            let mut k: usize = 0;
                            while k < 16 {
                                let nv = u64::try_from(k)
                                    .ok()
                                    .and_then(|sub| synth_4k_from_large(gp, sub))
                                    .map_or(0, |sub_gp| {
                                        let r = translate_bar1_vid_leaf(
                                            sl, sub_gp, PAGE_4K, insts, inst_cnt,
                                        );
                                        if r != 0 {
                                            stats.vid_cnt = stats.vid_cnt.saturating_add(1);
                                        }
                                        r
                                    });
                                if let Some(slot_idx) =
                                    j.checked_mul(16).and_then(|b| b.checked_add(k))
                                    && let Some(dst) = scratch.h_pt.get_mut(slot_idx)
                                {
                                    *dst = nv;
                                }
                                k = k.saturating_add(1);
                            }
                        }
                        j = j.saturating_add(1);
                    }
                }

                let sml_write_ok = ops.write_vram_u64s(vram_sml_pa, &scratch.h_pt);
                if sml_write_ok {
                    if let Some(hslot) = pt_hash.get_mut(idx_sml) {
                        *hslot = sml_key;
                    }
                    stats.changed = true;
                } else {
                    stats.ok = false;
                }
            }

            // Update new_4k_bloom for all mapped 4K pages (native + split).
            if stats.ok {
                if g_sml_present {
                    let mut j: usize = 0;
                    while j < 512 {
                        if let Some(&gp) = scratch.tmp_sml.get(j)
                            && let Ga102LeafTarget::Vid(gpa) = decode_ga102_leaf(gp)
                            && gpa.checked_add(PAGE_4K).is_some_and(|e| e <= sl.size)
                            && !overlaps_any_inst(gpa, PAGE_4K, insts, inst_cnt)
                        {
                            ops.note_mapped_4k(gpa);
                            stats.has_mapped_vram = true;
                        }
                        j = j.saturating_add(1);
                    }
                }
                if split_2m {
                    if let Ga102LeafTarget::Vid(base_gpa) = decode_ga102_leaf(g_big) {
                        let mut j: u64 = 0;
                        while j < 512 {
                            if let Some(sub_gpa) = base_gpa.checked_add(j.wrapping_mul(PAGE_4K))
                                && sub_gpa.checked_add(PAGE_4K).is_some_and(|e| e <= sl.size)
                                && !overlaps_any_inst(sub_gpa, PAGE_4K, insts, inst_cnt)
                            {
                                ops.note_mapped_4k(sub_gpa);
                                stats.has_mapped_vram = true;
                            }
                            j = j.saturating_add(1);
                        }
                    }
                } else if split_big_mask != 0 {
                    let mut j: usize = 0;
                    while j < 32 {
                        let split_bit = u32::try_from(j)
                            .map_or(0, |s| split_big_mask & 1u32.wrapping_shl(s));
                        if split_bit != 0
                            && let Some(&gp) = scratch.tmp_pt.get(j)
                            && let Ga102LeafTarget::Vid(base_gpa) = decode_ga102_leaf(gp)
                        {
                            let mut k: u64 = 0;
                            while k < 16 {
                                if let Some(sub_gpa) = base_gpa.checked_add(k.wrapping_mul(PAGE_4K))
                                    && sub_gpa.checked_add(PAGE_4K).is_some_and(|e| e <= sl.size)
                                    && !overlaps_any_inst(sub_gpa, PAGE_4K, insts, inst_cnt)
                                {
                                    ops.note_mapped_4k(sub_gpa);
                                    stats.has_mapped_vram = true;
                                }
                                k = k.saturating_add(1);
                            }
                        }
                        j = j.saturating_add(1);
                    }
                }
                h_sml = encode_vram_pde4k(g_sml, g_sml_present, vram_sml_pa);
            } else {
                h_sml = 0;
            }
        } else {
            h_sml = if g_sml_sparse { CANONICAL_SPARSE } else { 0 };
            if let Some(hslot) = pt_hash.get_mut(idx_sml) {
                *hslot = 0;
            }
        }

        if let Some(slot) = pd0_cache.get_mut(idx_big)
            && *slot != h_big
        {
            *slot = h_big;
            stats.changed = true;
        }
        if let Some(slot) = pd0_cache.get_mut(idx_sml)
            && *slot != h_sml
        {
            *slot = h_sml;
            stats.changed = true;
        }

        i = i.saturating_add(1);
    }

    stats
}

// ---------------------------------------------------------------------------
// 3. Channel VAS 5-Level Mirror Engine (replaces mdev_mirror_pd0/1/2/3)
// ---------------------------------------------------------------------------

/// Snapshot of a kernel `vgpu_pt_node` returned by [`VasMirrorOps::pt_acquire`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VasPtNodeInfo {
    pub hdl: u64,
    pub host_dma: u64,
    pub dirty: bool,
    pub child_dirty: bool,
    pub has_sys_desc: bool,
    pub gcopy_valid: bool,
    pub hash_valid: bool,
    pub last_hash: u64,
    pub reserved_slot: i32,
}

/// Thin kernel adapter callbacks for VAS mirroring.
pub trait VasMirrorOps {
    fn pt_acquire(
        &mut self,
        guest_pa: u64,
        is_sys: bool,
        level: u8,
        parent_hdl: u64,
    ) -> Option<VasPtNodeInfo>;
    fn pt_read_guest(&mut self, hdl: u64, dst: &mut [u64]) -> bool;
    fn pt_read_host(&mut self, hdl: u64, idx: usize) -> u64;
    fn pt_write_host(&mut self, hdl: u64, idx: usize, val: u64);
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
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
    );
    /// Pin guest 4 KiB GPA -> `Some((host_dma, in_2m_contig_run))`.
    fn pin_gpa(&mut self, gpa: u64) -> Option<(u64, bool)>;
    fn cond_resched(&mut self);
}

/// Caller-owned per-VM heap scratch buffers for VAS mirroring (~16.5 KiB, zero stack).
pub struct VasMirrorScratch {
    pub g_pd2: [u64; 512],
    pub g_pd1: [u64; 512],
    pub g_pd0: [u64; 512],
    pub g_sml: [u64; 512],
    pub g_big: [u64; 32],
    pub tmp_big: [u64; 32],
}

/// Output summary from [`vas_mirror_pd3_v1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VasMirrorResult {
    pub ok: bool,
    pub pd3_dma: u64,
    pub vid_cnt: u32,
    pub sys_cnt: u32,
}

/// Translate a single leaf PTE (`4K`, `64K`, or `2M`) for a channel VAS,
/// returning `(host_pte, need_split)`.
fn mirror_vas_leaf<O: VasMirrorOps>(
    ops: &mut O,
    sl: VramSlice,
    gpte: u64,
    leaf_bytes: u64,
    insts: &[u64],
    vid_cnt: &mut u32,
    sys_cnt: &mut u32,
) -> (u64, bool) {
    match decode_ga102_leaf(gpte) {
        Ga102LeafTarget::Sparse => (CANONICAL_SPARSE, false),
        Ga102LeafTarget::Invalid => (0, false),
        Ga102LeafTarget::Vid(_) => {
            let nv = translate_vas_vid_leaf(sl, gpte, leaf_bytes, insts, insts.len());
            if nv != 0 {
                *vid_cnt = vid_cnt.saturating_add(1);
            }
            (nv, false)
        },
        Ga102LeafTarget::Sys(g_gpa) => {
            let Some((dma0, in_2m)) = ops.pin_gpa(g_gpa) else {
                return (0, false);
            };
            if leaf_bytes > PAGE_4K {
                let align_mask = leaf_bytes.saturating_sub(1);
                if (dma0 & align_mask) != 0 {
                    return (0, true);
                }
                if !in_2m || (g_gpa & align_mask) != 0 {
                    let mut off = PAGE_4K;
                    while off < leaf_bytes {
                        let Some(page_gpa) = g_gpa.checked_add(off) else {
                            return (0, true);
                        };
                        let Some((dma, _)) = ops.pin_gpa(page_gpa) else {
                            return (0, false);
                        };
                        if (dma & 0xfffu64) != 0
                            || (dma >> 56) != 0
                            || dma0.checked_add(off) != Some(dma)
                        {
                            return (0, true);
                        }
                        off = off.saturating_add(PAGE_4K);
                    }
                }
            }
            match build_sys_leaf_sanitized(gpte, dma0, leaf_bytes) {
                Some(hpte) => {
                    *sys_cnt = sys_cnt.saturating_add(1);
                    (hpte, false)
                },
                None => (0, false),
            }
        },
    }
}

fn mirror_pd0<O: VasMirrorOps>(
    ops: &mut O,
    sl: VramSlice,
    parent_hdl: u64,
    pd0_pa: u64,
    pd0_sys: bool,
    insts: &[u64],
    scratch: &mut VasMirrorScratch,
    vid_cnt: &mut u32,
    sys_cnt: &mut u32,
) -> Option<(u64, bool)> {
    let node = ops.pt_acquire(pd0_pa, pd0_sys, 0, parent_hdl)?;
    if !pd0_sys && node.gcopy_valid && !node.dirty && !node.child_dirty && !node.has_sys_desc {
        return Some((node.host_dma, node.has_sys_desc));
    }
    let pd0_was_dirty = pd0_sys || !node.gcopy_valid || node.dirty;
    if !ops.pt_read_guest(node.hdl, &mut scratch.g_pd0) {
        return None;
    }
    let mut node_has_sys_desc = false;

    let mut i: usize = 0;
    while i < 256 {
        let Some(idx_big) = i.checked_mul(2) else {
            break;
        };
        let Some(idx_sml) = idx_big.checked_add(1) else {
            break;
        };
        let g_big = scratch.g_pd0.get(idx_big).copied().unwrap_or(0);
        let g_sml = scratch.g_pd0.get(idx_sml).copied().unwrap_or(0);
        let mut h_big: u64 = 0;
        let mut h_sml: u64 = 0;
        let mut sml_hdl: u64 = 0;

        // 1. 4 KiB PT_SMALL
        match decode_ga102_pde(g_sml, false) {
            Ga102PdeTarget::Sparse => {
                h_sml = CANONICAL_SPARSE;
            },
            Ga102PdeTarget::Vid(s_pa) | Ga102PdeTarget::Sys(s_pa) => {
                let s_sys = matches!(decode_ga102_pde(g_sml, false), Ga102PdeTarget::Sys(_));
                let snode = ops.pt_acquire(s_pa, s_sys, 4, node.hdl)?;
                if s_sys {
                    node_has_sys_desc = true;
                }
                sml_hdl = snode.hdl;
                if !s_sys && snode.gcopy_valid && !snode.dirty && snode.hash_valid {
                    h_sml = encode_sys_pde4k(g_sml, snode.host_dma);
                } else {
                    if !ops.pt_read_guest(snode.hdl, &mut scratch.g_sml) {
                        return None;
                    }
                    let h = fnv1a_u64s(&scratch.g_sml);
                    if !snode.hash_valid || snode.last_hash != h {
                        let mut j: usize = 0;
                        while j < 512 {
                            let gp = scratch.g_sml.get(j).copied().unwrap_or(0);
                            let (nv, _) = mirror_vas_leaf(
                                ops, sl, gp, PAGE_4K, insts, vid_cnt, sys_cnt,
                            );
                            ops.pt_write_host(snode.hdl, j, nv);
                            j = j.saturating_add(1);
                        }
                        ops.pt_finish(
                            snode.hdl,
                            node.hdl,
                            s_sys,
                            false,
                            true,
                            h,
                            true,
                            false,
                            true,
                        );
                    }
                    h_sml = encode_sys_pde4k(g_sml, snode.host_dma);
                }
            },
            Ga102PdeTarget::Invalid => {},
        }

        // 2. 2 MiB leaf OR 64 KiB PT_BIG
        if (g_big & 1u64) != 0 {
            let prev_big = ops.pt_read_host(node.hdl, idx_big);
            let prev_sml = ops.pt_read_host(node.hdl, idx_sml);
            if !pd0_was_dirty && (prev_big != 0 || prev_sml != 0) {
                h_big = prev_big;
                h_sml = prev_sml;
            } else {
                let (nv_big, spl) =
                    mirror_vas_leaf(ops, sl, g_big, WIN_2M, insts, vid_cnt, sys_cnt);
                if spl {
                    let synth_key = u64::try_from(i)
                        .ok()
                        .and_then(|v| v.checked_mul(16))
                        .and_then(|off| pd0_pa.checked_add(off))
                        .and_then(|v| v.checked_add(1));
                    if sml_hdl == 0
                        && let Some(sk) = synth_key
                        && let Some(snode) = ops.pt_acquire(sk, pd0_sys, 4, node.hdl)
                    {
                        sml_hdl = snode.hdl;
                        h_sml = encode_sys_pde4k(0, snode.host_dma);
                    }
                    if sml_hdl != 0
                        && let Ga102LeafTarget::Sys(base_gpa) = decode_ga102_leaf(g_big)
                    {
                        let mut j: usize = 0;
                        while j < 512 {
                            let nv = u64::try_from(j)
                                .ok()
                                .and_then(|v| base_gpa.checked_add(v.wrapping_mul(PAGE_4K)))
                                .and_then(|gpa| ops.pin_gpa(gpa))
                                .and_then(|(hdma, _)| {
                                    build_sys_leaf_sanitized(g_big, hdma, PAGE_4K)
                                })
                                .map_or(0, |hpte| {
                                    *sys_cnt = sys_cnt.saturating_add(1);
                                    hpte
                                });
                            ops.pt_write_host(sml_hdl, j, nv);
                            j = j.saturating_add(1);
                        }
                        ops.pt_finish(sml_hdl, node.hdl, pd0_sys, false, true, 0, false, false, true);
                    }
                    h_big = 0;
                } else {
                    h_big = nv_big;
                }
            }
        } else {
            match decode_ga102_pde(g_big, true) {
                Ga102PdeTarget::Sparse => {
                    h_big = CANONICAL_SPARSE;
                },
                Ga102PdeTarget::Vid(b_pa) | Ga102PdeTarget::Sys(b_pa) => {
                    let b_sys = matches!(decode_ga102_pde(g_big, true), Ga102PdeTarget::Sys(_));
                    let bnode = ops.pt_acquire(b_pa, b_sys, 5, node.hdl)?;
                    if b_sys {
                        node_has_sys_desc = true;
                    }
                    if !b_sys && bnode.gcopy_valid && !bnode.dirty && bnode.hash_valid {
                        h_big = encode_sys_pde_big(g_big, bnode.host_dma);
                    } else {
                        if !ops.pt_read_guest(bnode.hdl, &mut scratch.g_big) {
                            return None;
                        }
                        let mut any_split = false;
                        let mut j: usize = 0;
                        while j < 32 {
                            let gp = scratch.g_big.get(j).copied().unwrap_or(0);
                            let (nv, spl) = mirror_vas_leaf(
                                ops, sl, gp, PAGE_64K, insts, vid_cnt, sys_cnt,
                            );
                            if let Some(dst) = scratch.tmp_big.get_mut(j) {
                                *dst = nv;
                            }
                            if spl {
                                any_split = true;
                            }
                            j = j.saturating_add(1);
                        }
                        if !any_split {
                            j = 0;
                            while j < 32 {
                                let nv = scratch.tmp_big.get(j).copied().unwrap_or(0);
                                ops.pt_write_host(bnode.hdl, j, nv);
                                j = j.saturating_add(1);
                            }
                            ops.pt_finish(
                                bnode.hdl, node.hdl, b_sys, false, true, 0, true, false, true,
                            );
                            h_big = encode_sys_pde_big(g_big, bnode.host_dma);
                        } else {
                            ops.pt_finish(
                                bnode.hdl, node.hdl, b_sys, false, true, 0, false, false, false,
                            );
                            let had_g_sml = sml_hdl != 0;
                            let synth_key = u64::try_from(i)
                                .ok()
                                .and_then(|v| v.checked_mul(16))
                                .and_then(|off| pd0_pa.checked_add(off))
                                .and_then(|v| v.checked_add(1));
                            if sml_hdl == 0 {
                                let sk = synth_key?;
                                let snode = ops.pt_acquire(sk, pd0_sys, 4, node.hdl)?;
                                sml_hdl = snode.hdl;
                                h_sml = encode_sys_pde4k(0, snode.host_dma);
                            }
                            if sml_hdl != 0 {
                                j = 0;
                                while j < 32 {
                                    let gp = scratch.g_big.get(j).copied().unwrap_or(0);
                                    if (gp & 1u64) == 0 {
                                        if (gp & 0x8u64) != 0 {
                                            let mut s: usize = 0;
                                            while s < 16 {
                                                if let Some(idx) =
                                                    j.checked_mul(16).and_then(|b| b.checked_add(s))
                                                    && ops.pt_read_host(sml_hdl, idx) == 0
                                                {
                                                    ops.pt_write_host(
                                                        sml_hdl,
                                                        idx,
                                                        CANONICAL_SPARSE,
                                                    );
                                                }
                                                s = s.saturating_add(1);
                                            }
                                        } else if !had_g_sml {
                                            let mut s: usize = 0;
                                            while s < 16 {
                                                if let Some(idx) =
                                                    j.checked_mul(16).and_then(|b| b.checked_add(s))
                                                {
                                                    ops.pt_write_host(sml_hdl, idx, 0);
                                                }
                                                s = s.saturating_add(1);
                                            }
                                        }
                                    } else {
                                        match pte_ap(gp) {
                                            Some(Ap::Sys) => {
                                                if let Ga102LeafTarget::Sys(bg) =
                                                    decode_ga102_leaf(gp)
                                                {
                                                    let mut s: usize = 0;
                                                    while s < 16 {
                                                        if let Some(idx) = j
                                                            .checked_mul(16)
                                                            .and_then(|b| b.checked_add(s))
                                                        {
                                                            let nv = u64::try_from(s)
                                                                .ok()
                                                                .and_then(|v| {
                                                                    bg.checked_add(
                                                                        v.wrapping_mul(PAGE_4K),
                                                                    )
                                                                })
                                                                .and_then(|gpa| ops.pin_gpa(gpa))
                                                                .and_then(|(hdma, _)| {
                                                                    build_sys_leaf_sanitized(
                                                                        gp, hdma, PAGE_4K,
                                                                    )
                                                                })
                                                                .map_or(0, |hpte| {
                                                                    *sys_cnt =
                                                                        sys_cnt.saturating_add(1);
                                                                    hpte
                                                                });
                                                            ops.pt_write_host(sml_hdl, idx, nv);
                                                        }
                                                        s = s.saturating_add(1);
                                                    }
                                                }
                                            },
                                            Some(Ap::Fb) => {
                                                let mut s: usize = 0;
                                                while s < 16 {
                                                    if let Some(idx) = j
                                                        .checked_mul(16)
                                                        .and_then(|b| b.checked_add(s))
                                                    {
                                                        let nv = u64::try_from(s)
                                                            .ok()
                                                            .and_then(|sub| {
                                                                synth_4k_from_large(gp, sub)
                                                            })
                                                            .map_or(0, |sub_gp| {
                                                                let r = translate_vas_vid_leaf(
                                                                    sl,
                                                                    sub_gp,
                                                                    PAGE_4K,
                                                                    insts,
                                                                    insts.len(),
                                                                );
                                                                if r != 0 {
                                                                    *vid_cnt =
                                                                        vid_cnt.saturating_add(1);
                                                                }
                                                                r
                                                            });
                                                        ops.pt_write_host(sml_hdl, idx, nv);
                                                    }
                                                    s = s.saturating_add(1);
                                                }
                                            },
                                            None => {},
                                        }
                                    }
                                    j = j.saturating_add(1);
                                }
                                ops.pt_finish(
                                    sml_hdl, node.hdl, pd0_sys, false, true, 0, false, false, true,
                                );
                            }
                            h_big = 0;
                        }
                    }
                },
                Ga102PdeTarget::Invalid => {},
            }
        }

        ops.pt_write_host(node.hdl, idx_big, h_big);
        ops.pt_write_host(node.hdl, idx_sml, h_sml);
        i = i.saturating_add(1);
    }

    ops.pt_finish(
        node.hdl,
        parent_hdl,
        pd0_sys,
        node_has_sys_desc,
        false,
        0,
        false,
        true,
        false,
    );
    Some((node.host_dma, pd0_sys || node_has_sys_desc))
}

/// Policy bit OR'd into mirror node `level` when the node sits on the canonical
/// host-only shadow VA hole path (`PD3[0] -> PD2[3] -> PD1[511]`), guaranteeing
/// distinct host mirror nodes for restricted vs ordinary views of multiply-
/// referenced guest page tables (Astra PR #4 Round-1).
pub const PT_LEVEL_SHADOW_HOLE_BIT: u8 = 0x80;

/// Single canonical VA-prefix-to-mirror-node-level key helper shared between
/// `vas_mirror_pd3_v1` and `COPY_SERVER_RESERVED_PDES` (`0x90f1_0106`),
/// guaranteeing both callers always acquire the exact same restricted or
/// ordinary mirror node for any VA prefix (Astra PR #4 Round-2 #8).
#[must_use]
pub const fn vas_mirror_node_level_for_va(va: u64, geom_level: u8) -> u8 {
    let pd3_idx = (va >> 47) & 3u64;
    let pd2_idx = (va >> 38) & 0x1ffu64;
    // Canonical GA102 shadow VA hole is PD3[0] -> PD2[3] -> PD1[511] (matches SHADOW_VA_HOLE_PD3/PD2).
    if geom_level == 2u8 && pd3_idx == 0u64 {
        2u8 | PT_LEVEL_SHADOW_HOLE_BIT
    } else if geom_level == 1u8 && pd3_idx == 0u64 && pd2_idx == 3u64 {
        1u8 | PT_LEVEL_SHADOW_HOLE_BIT
    } else {
        geom_level
    }
}

fn mirror_pd1<O: VasMirrorOps>(
    ops: &mut O,
    sl: VramSlice,
    parent_hdl: u64,
    pd1_pa: u64,
    pd1_sys: bool,
    strip_shadow_hole: bool,
    insts: &[u64],
    scratch: &mut VasMirrorScratch,
    vid_cnt: &mut u32,
    sys_cnt: &mut u32,
) -> Option<(u64, bool)> {
    let level = if strip_shadow_hole {
        1u8 | PT_LEVEL_SHADOW_HOLE_BIT
    } else {
        1u8
    };
    let node = ops.pt_acquire(pd1_pa, pd1_sys, level, parent_hdl)?;
    let hole_needs_strip =
        strip_shadow_hole && ops.pt_read_host(node.hdl, SHADOW_VA_HOLE_PD1) != 0;
    if !pd1_sys
        && node.gcopy_valid
        && !node.dirty
        && !node.child_dirty
        && !node.has_sys_desc
        && !hole_needs_strip
    {
        return Some((node.host_dma, node.has_sys_desc));
    }
    if !ops.pt_read_guest(node.hdl, &mut scratch.g_pd1) {
        return None;
    }
    let mut node_has_sys_desc = false;

    let mut i: usize = 0;
    while i < 512 {
        if (i & 31) == 0 {
            ops.cond_resched();
        }
        // Host-only physical-CE shadow VA reservation (PD3[0]->PD2[3]->PD1[511]):
        // unconditionally clear in every shared guest VAS mirror so no guest
        // channel can map or alias [0x00FF_E000_0000 .. 0x0100_0000_0000).
        if strip_shadow_hole && i == SHADOW_VA_HOLE_PD1 {
            ops.pt_write_host(node.hdl, i, 0);
            i = i.saturating_add(1);
            continue;
        }
        let e = scratch.g_pd1.get(i).copied().unwrap_or(0);
        let prev_h = ops.pt_read_host(node.hdl, i);
        // Preserve GSP-RM server-reserved slot only when guest has no PDE or host entry is VID server PDE.
        if i32::try_from(i).ok() == Some(node.reserved_slot)
            && prev_h != 0
            && (e == 0 || (prev_h & 6u64) == 2u64)
        {
            i = i.saturating_add(1);
            continue;
        }
        let h_new = match decode_ga102_pde(e, false) {
            Ga102PdeTarget::Sparse => CANONICAL_SPARSE,
            Ga102PdeTarget::Vid(c_pa) => {
                let (cdma, c_has_sys) = mirror_pd0(
                    ops, sl, node.hdl, c_pa, false, insts, scratch, vid_cnt, sys_cnt,
                )?;
                if c_has_sys {
                    node_has_sys_desc = true;
                }
                encode_sys_pde4k(e, cdma)
            },
            Ga102PdeTarget::Sys(c_pa) => {
                node_has_sys_desc = true;
                let (cdma, _) = mirror_pd0(
                    ops, sl, node.hdl, c_pa, true, insts, scratch, vid_cnt, sys_cnt,
                )?;
                encode_sys_pde4k(e, cdma)
            },
            Ga102PdeTarget::Invalid => 0,
        };
        ops.pt_write_host(node.hdl, i, h_new);
        i = i.saturating_add(1);
    }

    ops.pt_finish(
        node.hdl,
        parent_hdl,
        pd1_sys,
        node_has_sys_desc,
        false,
        0,
        false,
        true,
        false,
    );
    Some((node.host_dma, pd1_sys || node_has_sys_desc))
}

fn mirror_pd2<O: VasMirrorOps>(
    ops: &mut O,
    sl: VramSlice,
    parent_hdl: u64,
    pd2_pa: u64,
    pd2_sys: bool,
    pd3_is_shadow_hole: bool,
    insts: &[u64],
    scratch: &mut VasMirrorScratch,
    vid_cnt: &mut u32,
    sys_cnt: &mut u32,
) -> Option<(u64, bool)> {
    let level = if pd3_is_shadow_hole {
        2u8 | PT_LEVEL_SHADOW_HOLE_BIT
    } else {
        2u8
    };
    let node = ops.pt_acquire(pd2_pa, pd2_sys, level, parent_hdl)?;
    let hole_needs_check =
        pd3_is_shadow_hole && ops.pt_read_host(node.hdl, SHADOW_VA_HOLE_PD2) != 0;
    if !pd2_sys
        && node.gcopy_valid
        && !node.dirty
        && !node.child_dirty
        && !node.has_sys_desc
        && !hole_needs_check
    {
        return Some((node.host_dma, node.has_sys_desc));
    }
    if !ops.pt_read_guest(node.hdl, &mut scratch.g_pd2) {
        return None;
    }
    let mut node_has_sys_desc = false;

    let mut i: usize = 0;
    while i < 512 {
        let e = scratch.g_pd2.get(i).copied().unwrap_or(0);
        let strip_hole = pd3_is_shadow_hole && i == SHADOW_VA_HOLE_PD2;
        let h_new = match decode_ga102_pde(e, false) {
            Ga102PdeTarget::Sparse => CANONICAL_SPARSE,
            Ga102PdeTarget::Vid(c_pa) => {
                let (cdma, c_has_sys) = mirror_pd1(
                    ops, sl, node.hdl, c_pa, false, strip_hole, insts, scratch, vid_cnt, sys_cnt,
                )?;
                if c_has_sys {
                    node_has_sys_desc = true;
                }
                encode_sys_pde4k(e, cdma)
            },
            Ga102PdeTarget::Sys(c_pa) => {
                node_has_sys_desc = true;
                let (cdma, _) = mirror_pd1(
                    ops, sl, node.hdl, c_pa, true, strip_hole, insts, scratch, vid_cnt, sys_cnt,
                )?;
                encode_sys_pde4k(e, cdma)
            },
            Ga102PdeTarget::Invalid => 0,
        };
        ops.pt_write_host(node.hdl, i, h_new);
        i = i.saturating_add(1);
    }

    ops.pt_finish(
        node.hdl,
        parent_hdl,
        pd2_sys,
        node_has_sys_desc,
        false,
        0,
        false,
        true,
        false,
    );
    Some((node.host_dma, pd2_sys || node_has_sys_desc))
}

/// Mirror a full 4-entry GA102 PD3 VAS root (`g_pd3[0..4]`) down through
/// `PD2 -> PD1 -> PD0 -> PT_BIG/PT_SMALL` into host SYS_COH mirror tables.
/// Replaces C `mdev_mirror_pd3_root`, `mdev_mirror_pd2`, `mdev_mirror_pd1`,
/// `mdev_mirror_pd0`, and the PD3 loop inside `mdev_sync_chan_vas`.
pub fn vas_mirror_pd3_v1<O: VasMirrorOps>(
    ops: &mut O,
    sl: VramSlice,
    pdb_pa: u64,
    pdb_sys: bool,
    g_pd3: &[u64; 4],
    insts: &[u64],
    scratch: &mut VasMirrorScratch,
) -> VasMirrorResult {
    let mut res = VasMirrorResult {
        ok: false,
        pd3_dma: 0,
        vid_cnt: 0,
        sys_cnt: 0,
    };
    let Some(pd3_node) = ops.pt_acquire(pdb_pa, pdb_sys, 3, 0) else {
        return res;
    };
    let mut pd3_has_sys_desc = false;

    let mut i: usize = 0;
    while i < 4 {
        let e = g_pd3.get(i).copied().unwrap_or(0);
        let pd3_is_hole = i == SHADOW_VA_HOLE_PD3;
        let h_new = match decode_ga102_pde(e, false) {
            Ga102PdeTarget::Sparse => CANONICAL_SPARSE,
            Ga102PdeTarget::Vid(c_pa) => match mirror_pd2(
                ops,
                sl,
                pd3_node.hdl,
                c_pa,
                false,
                pd3_is_hole,
                insts,
                scratch,
                &mut res.vid_cnt,
                &mut res.sys_cnt,
            ) {
                Some((cdma, c_has_sys)) => {
                    if c_has_sys {
                        pd3_has_sys_desc = true;
                    }
                    encode_sys_pde4k(e, cdma)
                },
                None => return res,
            },
            Ga102PdeTarget::Sys(c_pa) => {
                pd3_has_sys_desc = true;
                match mirror_pd2(
                    ops,
                    sl,
                    pd3_node.hdl,
                    c_pa,
                    true,
                    pd3_is_hole,
                    insts,
                    scratch,
                    &mut res.vid_cnt,
                    &mut res.sys_cnt,
                ) {
                    Some((cdma, _)) => encode_sys_pde4k(e, cdma),
                    None => return res,
                }
            },
            Ga102PdeTarget::Invalid => 0,
        };
        ops.pt_write_host(pd3_node.hdl, i, h_new);
        i = i.saturating_add(1);
    }

    ops.pt_finish(
        pd3_node.hdl,
        0,
        pdb_sys,
        pd3_has_sys_desc,
        false,
        0,
        false,
        true,
        true,
    );
    res.ok = true;
    res.pd3_dma = pd3_node.host_dma;
    res
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::as_conversions,
    clippy::slow_vector_initialization
)]
mod tests {
    extern crate alloc;
    use alloc::collections::BTreeMap;
    use alloc::vec::Vec;

    use super::*;

    struct RecBar1Backend {
        guest_mem: BTreeMap<(u64, bool), Vec<u64>>,
        vram_writes: Vec<(u64, Vec<u64>)>,
        fail_write: bool,
    }

    impl Bar1MirrorOps for RecBar1Backend {
        fn read_guest_u64s(&mut self, pa: u64, is_sys: bool, dst: &mut [u64]) -> bool {
            let Some(src) = self.guest_mem.get(&(pa, is_sys)) else {
                return false;
            };
            if src.len() < dst.len() {
                return false;
            }
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s;
            }
            true
        }
        fn write_vram_u64s(&mut self, vram_pa: u64, src: &[u64]) -> bool {
            if self.fail_write {
                return false;
            }
            self.vram_writes.push((vram_pa, src.to_vec()));
            true
        }
        fn note_pt_bloom(&mut self, _pa: u64) {}
        fn note_mapped_4k(&mut self, _gpa: u64) {}
        fn note_mapped_2m(&mut self, _gpa: u64) {}
    }

    #[test]
    fn bar1_mirror_blocks_raw_guest_pt_big_with_vol_and_propagates_write_errors() {
        let sl = VramSlice {
            base: 0x1_0000_0000,
            size: 0x1000_0000, // 256 MiB
        };
        let pt_small_base = 0x2_0000_0000u64;
        let pt_big_base = 0x2_0100_0000u64;
        let pt_big_stride = 0x100u64;
        let inst_base = 0x0020_0000u64; // 4K channel instance block
        let insts = [inst_base];

        let mut backend = RecBar1Backend {
            guest_mem: BTreeMap::new(),
            vram_writes: Vec::new(),
            fail_write: false,
        };
        // Guest PT_BIG at VID 0x0040_0000 with 64K leaf[0] overlapping inst_base, leaf[1] clean VID.
        let mut pt_big_vid = Vec::new();
        pt_big_vid.resize(32, 0u64);
        pt_big_vid[0] = ((inst_base >> 12) << 8) | 0x1u64; // 64K leaf overlapping inst_base
        pt_big_vid[1] = ((0x0030_0000u64 >> 12) << 8) | 0x1u64; // safe 64K leaf
        backend.guest_mem.insert((0x0040_0000u64, false), pt_big_vid);

        // Guest PT_BIG at SYS 0x0050_0000 with VOL=1.
        let mut pt_big_sys = Vec::new();
        pt_big_sys.resize(32, 0u64);
        pt_big_sys[0] = ((0x0060_0000u64 >> 12) << 8) | 0x1u64;
        backend.guest_mem.insert((0x0050_0000u64, true), pt_big_sys);

        // 4 PD0 slots:
        // slot 0: PD0.big = VID Dir with VOL=1 (bit 3) — Astra Critical #1 attack vector!
        // slot 1: PD0.big = SYS Dir with VOL=1 (bit 3) — Astra Critical #1 attack vector!
        // slot 2: PD0.big = Sparse (VALID=0, AP=0, VOL=1) with poisoned guest addr bits
        // slot 3: PD0.big = 2 MiB VID leaf overlapping inst_base (must split to 4K!)
        let mut g_pd0 = [0u64; 8];
        g_pd0[0] = ((0x0040_0000u64 >> 8) << 4) | 0x8u64 | 0x2u64; // VID PDE + VOL=1
        g_pd0[2] = ((0x0050_0000u64 >> 8) << 4) | 0x8u64 | 0x4u64; // SYS_COH PDE + VOL=1
        g_pd0[4] = 0xdead_beef_0000_0008u64; // Sparse with garbage upper guest bits
        g_pd0[6] = ((inst_base >> 12) << 8) | 0x1u64; // 2 MiB leaf overlapping inst_base

        let mut pd0_cache = [0u64; 8];
        let mut pt_hash = [0u64; 8];
        let mut scratch = Bar1MirrorScratch {
            tmp_sml: [0; 512],
            tmp_pt: [0; 32],
            h_pt: [0; 512],
        };
        let st = bar1_mirror_pd0_v1(
            &mut backend,
            sl,
            &g_pd0,
            4,
            pt_small_base,
            pt_big_base,
            pt_big_stride,
            &insts,
            &mut pd0_cache,
            &mut pt_hash,
            &mut scratch,
        );
        assert!(st.ok);

        // Slot 0 & 1 MUST point to slot host PT_BIG pool, NEVER raw guest addresses!
        let h0_pa = ((pd0_cache[0] >> 4) & 0x1fff_ffffu64) << 8;
        assert_eq!(h0_pa, pt_big_base);
        let h1_pa = ((pd0_cache[2] >> 4) & 0x1fff_ffffu64) << 8;
        assert_eq!(h1_pa, pt_big_base + pt_big_stride);
        // Slot 2 MUST be canonical sparse (0x8), stripping guest upper bits!
        assert_eq!(pd0_cache[4], CANONICAL_SPARSE);
        // Slot 3 MUST have split 2M leaf into PT_SMALL (h_big == 0, h_sml != 0) and excluded inst_base!
        assert_eq!(pd0_cache[6], 0);
        assert_ne!(pd0_cache[7], 0);
        let sml3 = backend
            .vram_writes
            .iter()
            .find(|(pa, _)| *pa == pt_small_base + 3 * PAGE_4K)
            .expect("split 2M slot3 must materialize PT_SMALL");
        assert_eq!(sml3.1[0], 0); // exact inst_base 4K page MUST be invalid (Astra C1)
        assert_ne!(sml3.1[1], 0); // adjacent 4K page remains valid

        // Now test write failure propagation (Astra #6): hash MUST NOT advance and stats.ok == false!
        backend.fail_write = true;
        let mut pd0_cache2 = [0u64; 8];
        let mut pt_hash2 = [0u64; 8];
        let st2 = bar1_mirror_pd0_v1(
            &mut backend,
            sl,
            &g_pd0,
            1,
            pt_small_base,
            pt_big_base,
            pt_big_stride,
            &insts,
            &mut pd0_cache2,
            &mut pt_hash2,
            &mut scratch,
        );
        assert!(!st2.ok);
        assert_eq!(pt_hash2[0], 0);
        assert_eq!(pd0_cache2[0], 0);
    }

    struct FakePtNode {
        guest_pa: u64,
        is_sys: bool,
        host_dma: u64,
        host_entries: Vec<u64>,
        dirty: bool,
        child_dirty: bool,
        has_sys_desc: bool,
        gcopy_valid: bool,
        hash_valid: bool,
        reserved_slot: i32,
        last_hash: u64,
    }

    struct RecVasBackend {
        guest_pages: BTreeMap<(u64, bool), Vec<u64>>,
        nodes: BTreeMap<(u64, bool, u8), usize>,
        pool: Vec<FakePtNode>,
    }

    impl VasMirrorOps for RecVasBackend {
        fn pt_acquire(
            &mut self,
            guest_pa: u64,
            is_sys: bool,
            level: u8,
            _parent_hdl: u64,
        ) -> Option<VasPtNodeInfo> {
            let key = (guest_pa, is_sys, level);
            let idx = if let Some(&i) = self.nodes.get(&key) {
                i
            } else {
                let i = self.pool.len();
                let mut host_entries = Vec::new();
                host_entries.resize(512, 0u64);
                self.pool.push(FakePtNode {
                    guest_pa,
                    is_sys,
                    host_dma: 0x5_0000_0000u64 + (i as u64) * PAGE_4K,
                    host_entries,
                    dirty: true,
                    child_dirty: false,
                    has_sys_desc: false,
                    gcopy_valid: false,
                    hash_valid: false,
                    reserved_slot: -1,
                    last_hash: 0,
                });
                self.nodes.insert(key, i);
                i
            };
            let n = &self.pool[idx];
            Some(VasPtNodeInfo {
                hdl: (idx + 1) as u64,
                host_dma: n.host_dma,
                dirty: n.dirty,
                child_dirty: n.child_dirty,
                has_sys_desc: n.has_sys_desc,
                gcopy_valid: n.gcopy_valid,
                hash_valid: n.hash_valid,
                reserved_slot: n.reserved_slot,
                last_hash: n.last_hash,
            })
        }
        fn pt_read_guest(&mut self, hdl: u64, dst: &mut [u64]) -> bool {
            let idx = (hdl as usize).saturating_sub(1);
            let n = &mut self.pool[idx];
            let Some(src) = self.guest_pages.get(&(n.guest_pa, n.is_sys)) else {
                return false;
            };
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s;
            }
            n.dirty = false;
            n.gcopy_valid = true;
            true
        }
        fn pt_read_host(&mut self, hdl: u64, idx: usize) -> u64 {
            let ni = (hdl as usize).saturating_sub(1);
            self.pool[ni].host_entries[idx]
        }
        fn pt_write_host(&mut self, hdl: u64, idx: usize, val: u64) {
            let ni = (hdl as usize).saturating_sub(1);
            self.pool[ni].host_entries[idx] = val;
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
            _barrier: bool,
        ) {
            let ni = (hdl as usize).saturating_sub(1);
            if set_hash {
                self.pool[ni].last_hash = new_hash;
                self.pool[ni].hash_valid = hash_valid;
            }
            if clear_child_dirty {
                // Intentionally overwrite just like C mdev_vas_finish_cb to prove Rust
                // passes the complete transitive `has_sys_desc` (Astra Finding #2).
                self.pool[ni].has_sys_desc = has_sys_desc;
                self.pool[ni].child_dirty = false;
            }
            if parent_hdl != 0 && (is_sys_node || has_sys_desc) {
                let pi = (parent_hdl as usize).saturating_sub(1);
                self.pool[pi].has_sys_desc = true;
            }
        }
        fn pin_gpa(&mut self, gpa: u64) -> Option<(u64, bool)> {
            Some((0x8_0000_0000u64 + gpa, false))
        }
        fn cond_resched(&mut self) {}
    }

    #[test]
    fn vas_mirror_preserves_transitive_sys_desc_through_clean_vid_ancestors() {
        let sl = VramSlice {
            base: 0x1_0000_0000,
            size: 0x1000_0000,
        };
        let mut backend = RecVasBackend {
            guest_pages: BTreeMap::new(),
            nodes: BTreeMap::new(),
            pool: Vec::new(),
        };
        // Hierarchy: VID PD3 -> TWO VID PD2s (0x2000, 0x3000) sharing VID PD1 (0x4000)
        // -> VID PD0 (0x5000) -> SYS PT_SMALL (0x9000).
        let pde_vid = |pa: u64| ((pa >> 12) << 8) | 0x2u64;
        let pde_sys = |pa: u64| ((pa >> 12) << 8) | 0x4u64;
        let leaf_vid = |pa: u64| ((pa >> 12) << 8) | 0x1u64;

        let mut pd2_a = Vec::new();
        pd2_a.resize(512, 0u64);
        pd2_a[0] = pde_vid(0x4000);
        let mut pd2_b = Vec::new();
        pd2_b.resize(512, 0u64);
        pd2_b[0] = pde_vid(0x4000);
        let mut pd1 = Vec::new();
        pd1.resize(512, 0u64);
        pd1[0] = pde_vid(0x5000);
        let mut pd0 = Vec::new();
        pd0.resize(512, 0u64);
        pd0[1] = pde_sys(0x9000); // slot 0 PT_SMALL in SYS!
        let mut pt_sys = Vec::new();
        pt_sys.resize(512, 0u64);
        pt_sys[0] = leaf_vid(0x0001_0000);

        backend.guest_pages.insert((0x2000, false), pd2_a);
        backend.guest_pages.insert((0x3000, false), pd2_b);
        backend.guest_pages.insert((0x4000, false), pd1);
        backend.guest_pages.insert((0x5000, false), pd0);
        backend.guest_pages.insert((0x9000, true), pt_sys);

        let g_pd3 = [pde_vid(0x2000), pde_vid(0x3000), 0, 0];
        let mut scratch = VasMirrorScratch {
            g_pd2: [0; 512],
            g_pd1: [0; 512],
            g_pd0: [0; 512],
            g_sml: [0; 512],
            g_big: [0; 32],
            tmp_big: [0; 32],
        };

        // Walk 1: initial full mirror.
        let r1 = vas_mirror_pd3_v1(&mut backend, sl, 0x1000, false, &g_pd3, &[], &mut scratch);
        assert!(r1.ok);
        let pt_idx = backend.nodes[&(0x9000, true, 4)];
        let h1 = backend.pool[pt_idx].host_entries[0];
        assert_eq!(((h1 >> 8) & 0x01ff_ffffu64) << 12, sl.base + 0x0001_0000);
        // Verify BOTH VID PD2 parents AND shared VID PD1 retained transitive `has_sys_desc`!
        assert!(backend.pool[backend.nodes[&(0x2000, false, 2 | PT_LEVEL_SHADOW_HOLE_BIT)]].has_sys_desc);
        assert!(backend.pool[backend.nodes[&(0x3000, false, 2)]].has_sys_desc);
        assert!(backend.pool[backend.nodes[&(0x4000, false, 1)]].has_sys_desc);
        assert!(backend.pool[backend.nodes[&(0x5000, false, 0)]].has_sys_desc);

        // Mutate ONLY guest SYS PT_SMALL memory (all VID ancestors remain clean!).
        backend.guest_pages.get_mut(&(0x9000, true)).unwrap()[0] = leaf_vid(0x0002_0000);

        // Walk 2: clean VID ancestors MUST descend into SYS subtree and publish new PTE!
        let r2 = vas_mirror_pd3_v1(&mut backend, sl, 0x1000, false, &g_pd3, &[], &mut scratch);
        assert!(r2.ok);
        let h2 = backend.pool[pt_idx].host_entries[0];
        assert_eq!(((h2 >> 8) & 0x01ff_ffffu64) << 12, sl.base + 0x0002_0000);

        // Astra R2 #6: missing/unreadable child page table MUST fail the root walk (`ok == false`)
        // instead of silently zeroing the PDE and returning `ok == true`!
        backend.guest_pages.remove(&(0x9000, true));
        let r_fail = vas_mirror_pd3_v1(&mut backend, sl, 0x1000, false, &g_pd3, &[], &mut scratch);
        assert!(!r_fail.ok);
    }

    #[test]
    fn gmmu_walk_sys_small_pt_fallback_clears_all_pt_vid() {
        // Astra R2 #3: when a guest-writable SYS PT_SMALL has an invalid entry and
        // the walk falls back to a 2 MiB VID leaf in PD0.big, `all_pt_vid` MUST be
        // false so the result is never cached in the VID-only software TLB.
        struct MapReader(BTreeMap<(u64, bool), u64>);
        impl GuestMemReader for MapReader {
            fn read_guest(&mut self, pa: u64, is_sys: bool, dst: &mut [u8]) -> bool {
                if dst.len() % 8 != 0 {
                    return false;
                }
                for (i, ch) in dst.chunks_exact_mut(8).enumerate() {
                    let Some(&v) = self.0.get(&(pa + (i as u64) * 8, is_sys)) else {
                        return false;
                    };
                    ch.copy_from_slice(&v.to_le_bytes());
                }
                true
            }
        }
        let pde_vid = |pa: u64| 0x2u64 | ((pa >> 12) << 8);
        let pde_sys = |pa: u64| 0x4u64 | ((pa >> 12) << 8);
        let leaf_vid = |pa: u64| 0x1u64 | ((pa >> 12) << 8);
        let mut mem = BTreeMap::new();
        mem.insert((0x2000, false), pde_vid(0x3000)); // PD2[0] -> PD1
        mem.insert((0x3000, false), pde_vid(0x4000)); // PD1[0] -> PD0
        mem.insert((0x4000, false), leaf_vid(0x0020_0000)); // PD0[0].big = 2 MiB VID leaf
        mem.insert((0x4008, false), pde_sys(0x9000)); // PD0[0].small = SYS PT_SMALL
        mem.insert((0x9000, true), 0u64); // SYS PT_SMALL[0] = Invalid -> falls back to 2 MiB leaf
        let mut rdr = MapReader(mem);
        let res = gmmu_walk_v1(
            &mut rdr,
            WalkRoot::SinglePd3e { pd3e: pde_vid(0x2000) },
            0x0000_0000,
            false,
        );
        assert!(res.found);
        assert_eq!(res.pa_pg, 0x0020_0000);
        assert!(!res.is_sys);
        assert!(!res.all_pt_vid, "fallback past SYS PT_SMALL must NOT be cacheable as all_pt_vid");
    }

    #[test]
    fn vas_mirror_strips_host_shadow_va_hole() {
        // Verify PD3[0] -> PD2[3] -> PD1[511] ([0x00FF_E000_0000..0x0100_0000_0000))
        // is unconditionally cleared to 0 in every shared guest VAS mirror even if
        // the guest populates a valid VID PD0 there, while neighboring PD1[510] stays mapped!
        let pde_vid = |pa: u64| 0x2u64 | ((pa >> 12) << 8);
        let sl = VramSlice {
            base: 0x1_0000_0000,
            size: 0x2000_0000,
        };
        let mut backend = RecVasBackend {
            guest_pages: BTreeMap::new(),
            nodes: BTreeMap::new(),
            pool: Vec::new(),
        };
        let mut pd2 = alloc::vec![0u64; 512];
        pd2[3] = pde_vid(0x4000);
        let mut pd1 = alloc::vec![0u64; 512];
        pd1[510] = pde_vid(0x5000); // outside shadow hole -> preserved
        pd1[511] = pde_vid(0x6000); // INSIDE shadow hole -> MUST BE STRIPPED TO 0!
        backend.guest_pages.insert((0x2000, false), pd2);
        backend.guest_pages.insert((0x4000, false), pd1);
        backend.guest_pages.insert((0x5000, false), alloc::vec![0u64; 512]);
        backend.guest_pages.insert((0x6000, false), alloc::vec![0u64; 512]);

        let g_pd3 = [pde_vid(0x2000), 0, 0, 0];
        let mut scratch = VasMirrorScratch {
            g_pd2: [0; 512],
            g_pd1: [0; 512],
            g_pd0: [0; 512],
            g_sml: [0; 512],
            g_big: [0; 32],
            tmp_big: [0; 32],
        };
        let r = vas_mirror_pd3_v1(&mut backend, sl, 0x1000, false, &g_pd3, &[], &mut scratch);
        assert!(r.ok);
        let pd1_idx = backend.nodes[&(0x4000, false, 1 | PT_LEVEL_SHADOW_HOLE_BIT)];
        assert_ne!(backend.pool[pd1_idx].host_entries[510], 0, "PD1[510] must stay mapped");
        assert_eq!(
            backend.pool[pd1_idx].host_entries[511], 0,
            "PD3[0]->PD2[3]->PD1[511] MUST be stripped to 0 in shared guest VAS mirrors"
        );
    }

    #[test]
    fn vas_mirror_separates_restricted_and_ordinary_aliased_sys_pd1_both_orders() {
        // Multiply-referenced SYS PD1 table (0x4000) pointed to by BOTH PD2[3] (restricted
        // shadow hole path) AND PD2[1] or PD2[5] (ordinary paths, before AND after slot 3).
        // Distinct mirror nodes MUST be used so the ordinary path NEVER repopulates slot 511
        // of the restricted node regardless of traversal order!
        let pde_vid = |pa: u64| 0x2u64 | ((pa >> 12) << 8);
        let pde_sys = |pa: u64| 0x4u64 | ((pa >> 12) << 8);
        let sl = VramSlice {
            base: 0x1_0000_0000,
            size: 0x2000_0000,
        };
        let mut backend = RecVasBackend {
            guest_pages: BTreeMap::new(),
            nodes: BTreeMap::new(),
            pool: Vec::new(),
        };
        let mut pd2 = alloc::vec![0u64; 512];
        pd2[1] = pde_sys(0x4000); // visited BEFORE slot 3 (ordinary)
        pd2[3] = pde_sys(0x4000); // restricted shadow hole path!
        pd2[5] = pde_sys(0x4000); // visited AFTER slot 3 (ordinary)
        let mut pd1 = alloc::vec![0u64; 512];
        pd1[510] = pde_vid(0x5000);
        pd1[511] = pde_vid(0x6000); // valid in ordinary view, MUST be 0 in restricted view!
        backend.guest_pages.insert((0x2000, false), pd2);
        backend.guest_pages.insert((0x4000, true), pd1);
        backend.guest_pages.insert((0x5000, false), alloc::vec![0u64; 512]);
        backend.guest_pages.insert((0x6000, false), alloc::vec![0u64; 512]);

        let g_pd3 = [pde_vid(0x2000), 0, 0, 0];
        let mut scratch = VasMirrorScratch {
            g_pd2: [0; 512],
            g_pd1: [0; 512],
            g_pd0: [0; 512],
            g_sml: [0; 512],
            g_big: [0; 32],
            tmp_big: [0; 32],
        };
        let r = vas_mirror_pd3_v1(&mut backend, sl, 0x1000, false, &g_pd3, &[], &mut scratch);
        assert!(r.ok);
        let ord_idx = backend.nodes[&(0x4000, true, 1)];
        let rst_idx = backend.nodes[&(0x4000, true, 1 | PT_LEVEL_SHADOW_HOLE_BIT)];
        assert_ne!(ord_idx, rst_idx, "ordinary and restricted views MUST have distinct mirror nodes");
        assert_ne!(backend.pool[ord_idx].host_entries[511], 0, "ordinary view preserves PD1[511]");
        assert_eq!(backend.pool[rst_idx].host_entries[511], 0, "restricted view MUST keep PD1[511] == 0 even after PD2[5] traversal");

        // Also verify canonical VA-prefix-to-node-level helper matches restricted branch & preserves
        // a firmware-reserved entry outside the shadow hole (PD3[0]->PD2[3]->PD1[510]) across refresh!
        let va_slot510: u64 = (3u64 << 38) | (510u64 << 29); // PD3[0]->PD2[3]->PD1[510] (outside hole)
        assert_eq!(vas_mirror_node_level_for_va(va_slot510, 2), 2 | PT_LEVEL_SHADOW_HOLE_BIT);
        assert_eq!(vas_mirror_node_level_for_va(va_slot510, 1), 1 | PT_LEVEL_SHADOW_HOLE_BIT);
        let va_other_pd2: u64 = (5u64 << 38) | (510u64 << 29);
        assert_eq!(vas_mirror_node_level_for_va(va_other_pd2, 2), 2 | PT_LEVEL_SHADOW_HOLE_BIT);
        assert_eq!(vas_mirror_node_level_for_va(va_other_pd2, 1), 1);
        // Simulate COPY_SERVER_RESERVED_PDES placing a reserved PDE at PD1[510] on the restricted node:
        let resv_entry: u64 = 0x4u64 | (0x0001_2345u64 << 8);
        backend.pool[rst_idx].reserved_slot = 510;
        backend.pool[rst_idx].host_entries[510] = resv_entry;
        // Guest clears PD1[510], then mirror refreshes: reserved slot 510 MUST survive, hole 511 stays 0!
        backend.guest_pages.get_mut(&(0x4000, true)).unwrap()[510] = 0;
        let r2 = vas_mirror_pd3_v1(&mut backend, sl, 0x1000, false, &g_pd3, &[], &mut scratch);
        assert!(r2.ok);
        assert_eq!(backend.pool[rst_idx].host_entries[510], resv_entry, "reserved PDE on restricted branch must survive refresh");
        assert_eq!(backend.pool[rst_idx].host_entries[511], 0, "shadow hole PD1[511] must remain 0");
    }
}
