//! Turing `TU10x`/`TU11x` (`570.144`) register offsets, firmware constants,
//! top-down WPR2 layout, VBIOS FWSEC V2 parser/stager, `nvfw` AES-128 Booter
//! stager, and direct Falcon PIO reset/execution helpers.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero panics, zero heap.
//! All register addresses, bitmasks, and boot sequences match OpenRM `570.144`
//! (`kernel_gsp_tu102.c`, `kernel_gsp_falcon_tu102.c`, `kernel_gsp_frts_tu102.c`,
//! `kernel_gsp_booter_tu102.c`, `kernel_falcon_tu102.c`, `tu102/dev_*.h`).

#![allow(missing_docs, clippy::as_conversions, clippy::cast_possible_truncation)]

use crate::fw::{
    BIT_TOKEN_FALCON_DATA, NvfwBooter, find_bit_header, fwsec_appid_wanted, patch_fwsec_dmem_slice,
};
use crate::ga102::{
    BOOTLOADER_ALIGN, FALCON_BOOTVEC_OFF, FALCON_CPUCTL_ALIAS_EN, FALCON_CPUCTL_ALIAS_OFF,
    FALCON_CPUCTL_HALTED, FALCON_CPUCTL_OFF, FALCON_CPUCTL_STARTCPU, FALCON_DMACTL_OFF,
    FALCON_ENGINE_OFF, FALCON_ENGINE_RESET, FALCON_FBIF_CTL_ALLOW_PHYS_NO_CTX,
    FALCON_FBIF_CTL_OFF, FALCON_MAILBOX0_OFF, FALCON_MAILBOX1_OFF, FALCON_RM_OFF, FRTS_SIZE,
    FWIMAGE_ALIGN, NON_WPR_HEAP_SIZE, VGA_WORKSPACE_SIZE, WPR_END_ALIGN, WprLayout,
    extract_arch_impl_10b, is_pri_error,
};
use crate::traits::{Clock, HwError, Mmio};

// ---------------------------------------------------------------------------
// Turing Identity, Firmware Paths & Register Offsets
// ---------------------------------------------------------------------------

/// TU102 (GeForce RTX 2080 Ti) reference PCI device ID (`0x1e04`).
pub const PCI_DEVICE_TU102: u16 = 0x1e04;

/// Canonical TU102 A1 `NV_PMC_BOOT_0` (`0x1620_00a1`).
pub const TU102_PMC_BOOT_0: u32 = 0x1620_00a1;

/// Canonical TU102 A1 `NV_PMC_BOOT_42` (`0x162a_1000`).
pub const TU102_PMC_BOOT_42: u32 = 0x162a_1000;

/// ELF signature section inside `gsp-570.144.bin` for `TU102`/`TU104`/`TU106`.
pub const TU10X_GSP_SIG_SECTION: &str = ".fwsignature_tu10x";

/// ELF signature section inside `gsp-570.144.bin` for `TU116`/`TU117`.
pub const TU11X_GSP_SIG_SECTION: &str = ".fwsignature_tu11x";

/// Linux-firmware relative paths for `TU102`/`TU104`/`TU106` `570.144`.
pub const FW_TU102_GSP_PATH: &str = "nvidia/tu102/gsp/gsp-570.144.bin";
pub const FW_TU102_BOOTLOADER_PATH: &str = "nvidia/tu102/gsp/bootloader-570.144.bin";
pub const FW_TU102_BOOTER_LOAD_PATH: &str = "nvidia/tu102/gsp/booter_load-570.144.bin";
pub const FW_TU102_BOOTER_UNLOAD_PATH: &str = "nvidia/tu102/gsp/booter_unload-570.144.bin";

/// Linux-firmware relative paths for `TU116`/`TU117` `570.144`.
pub const FW_TU116_GSP_PATH: &str = "nvidia/tu116/gsp/gsp-570.144.bin";
pub const FW_TU116_BOOTLOADER_PATH: &str = "nvidia/tu116/gsp/bootloader-570.144.bin";
pub const FW_TU116_BOOTER_LOAD_PATH: &str = "nvidia/tu116/gsp/booter_load-570.144.bin";
pub const FW_TU116_BOOTER_UNLOAD_PATH: &str = "nvidia/tu116/gsp/booter_unload-570.144.bin";

/// Turing `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`0x00b8_30b0`) trigger word:
/// `ALL_VA(1) | ALL_PDB(2) | REPLAY_NONE(0) | SYS_MEMBAR(0x40) | ACK_GLOBALLY(0x80) | TRIGGER(1<<31)`.
///
/// Unlike GA102's `0x8000_0023` (which sets `REPLAY=CANCEL_GLOBAL`), Turing requires
/// `REPLAY_NONE | SYS_MEMBAR | ACK_GLOBALLY` (`kern_gmmu_tu102.c`
/// `kgmmuSetTlbInvalidateMembarWarParameters_TU102`) so PDE/TLB cache entries
/// are genuinely invalidated across shared shadow VASes.
pub const TU102_MMU_INV_TRIGGER_ALL: u32 = 0x8000_00c3;

/// Turing `NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS` (`0x0002_174c`, bit 0 = production).
pub const REG_TU102_FUSE_GSP_DEBUG_DIS: u32 = 0x0002_174c;

/// Turing `NV_PRISCV_RISCV_CORE_SWITCH_RISCV_STATUS` (`0x0011_1240`, bit 0 = active).
pub const REG_TU102_GSP_RISCV_STATUS: u32 = 0x0011_1240;

/// Bit 0 (`ACTIVE_STAT_ACTIVE`) of [`REG_TU102_GSP_RISCV_STATUS`].
pub const TU102_RISCV_STATUS_ACTIVE_BIT: u32 = 1u32 << 0;

/// Turing GSP `NV_PRISCV_RISCV_IRQMASK` (`0x0011_12b4`).
pub const REG_TU102_GSP_RISCV_IRQMASK: u32 = 0x0011_12b4;

/// Turing GSP `NV_PRISCV_RISCV_IRQDEST` (`0x0011_12b8`).
pub const REG_TU102_GSP_RISCV_IRQDEST: u32 = 0x0011_12b8;

/// Falcon `HWCFG` relative offset (`0x108`: IMEM blocks `[8:0]`, DMEM blocks `[17:9]`).
pub const FALCON_HWCFG_OFF: u32 = 0x0108;

/// Falcon `DMACTL` bit 1 (`DMEM_SCRUBBING`).
pub const FALCON_DMACTL_DMEM_SCRUBBING: u32 = 1u32 << 1;

/// Falcon `DMACTL` bit 2 (`IMEM_SCRUBBING`).
pub const FALCON_DMACTL_IMEM_SCRUBBING: u32 = 1u32 << 2;

/// Falcon PIO IMEM control/data/tag port offsets (`IMEMC(0)`, `IMEMD(0)`, `IMEMT(0)`).
pub const FALCON_IMEMC_OFF: u32 = 0x0180;
pub const FALCON_IMEMD_OFF: u32 = 0x0184;
pub const FALCON_IMEMT_OFF: u32 = 0x0188;

/// Falcon PIO DMEM control/data port offsets (`DMEMC(0)`, `DMEMD(0)`).
pub const FALCON_DMEMC_OFF: u32 = 0x01c0;
pub const FALCON_DMEMD_OFF: u32 = 0x01c4;

/// Falcon IMEM/DMEM port address mask (`[15:2]`), auto-increment write, and secure IMEM tag bit.
pub const FALCON_PORT_ADDR_MASK: u32 = 0x0000_fffc;
pub const FALCON_PORT_AINCW: u32 = 1u32 << 24;
pub const FALCON_IMEMC_SECURE: u32 = 1u32 << 28;

/// FWSEC descriptor version on Turing (`V2`, 60 bytes).
pub const FWSEC_DESC_V2: u32 = 2;

/// Minimum byte size of `FALCON_UCODE_DESC_V2` (`60`).
pub const HSFW_FWSEC_DESC_V2_SIZE: u32 = 60;

/// Turing AES-128 HS signature size in bytes (`16`).
pub const TU102_AES_SIG_SIZE: u32 = 16;

/// Timeout for Turing Falcon `DMACTL` IMEM/DMEM scrubbing after reset (1 s).
pub const TU102_RESET_SCRUB_TIMEOUT_US: u64 = 1_000_000;

/// Turing WPR heap formula constants (`kgspGetFwHeapSize` on TU10x/TU11x: no LibOS3 OS carveout).
pub const TU102_HEAP_OS_CARVEOUT: u64 = 0;
pub const TU102_HEAP_BASE_OVERHEAD: u64 = 8 * 1024 * 1024;
pub const TU102_HEAP_PER_GB_96K: u64 = 96 * 1024;
pub const TU102_HEAP_CLIENT_ALLOC: u64 = (48 * 1024) * 2048; // 96 MiB
pub const TU102_HEAP_MIN: u64 = 64 * 1024 * 1024;
pub const TU102_HEAP_MAX: u64 = 256 * 1024 * 1024;

const MIB: u64 = 1u64 << 20;
const PRESCRUBBED_TOP_FB: u64 = 256 * MIB;
const GIB_ROUND_MASK: u64 = (1u64 << 30) - 1;

// ---------------------------------------------------------------------------
// Identity & WPR2 Layout Helpers
// ---------------------------------------------------------------------------

/// Returns `true` iff `pmc_boot_0` is not a PRI error and identifies discrete
/// Turing `TU10x`/`TU11x` silicon (`TU102`/`TU104`/`TU106`/`TU117`/`TU116`).
#[must_use]
pub const fn is_tu10x_boot0(pmc_boot_0: u32) -> bool {
    !is_pri_error(pmc_boot_0)
        && matches!(
            extract_arch_impl_10b(pmc_boot_0),
            0x162 | 0x164 | 0x166 | 0x167 | 0x168
        )
}

/// Returns `true` iff `chip_id` is a `TU11x` die (`TU117` = `0x167`, `TU116` = `0x168`),
/// which uses `.fwsignature_tu11x` and `nvidia/tu116/gsp/*-570.144.bin`.
#[must_use]
pub const fn is_tu11x_chip_id(chip_id: u32) -> bool {
    chip_id == 0x167 || chip_id == 0x168
}

fn align_down(val: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align.checked_sub(1)?;
    Some(val & !mask)
}

fn align_up(val: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align.checked_sub(1)?;
    Some(val.checked_add(mask)? & !mask)
}

/// Computes the exact Turing (`TU10x`/`TU11x`, `570.144`) top-down WPR2 layout
/// matching `kgspCalculateFbLayout_TU102` / `kgspGetFwHeapSize`:
///
/// - VGA workspace = `fb_bytes - 1 MiB`
/// - `wpr_end` = `align_down(vga_workspace_offset, 128 KiB)`
/// - FRTS = 1 MiB directly below `wpr_end` (`frts_offset = wpr_end - 1 MiB`)
/// - Bootloader = `bootloader_size` (`0x1000` on Turing `570.144`), 4 KiB-aligned below FRTS
/// - `.fwimage` = `fwimage_size`, 64 KiB-aligned below bootloader
/// - Turing WPR heap = `8 MiB + align_up(96 KiB * fb_gb, 1 MiB) + 96 MiB`,
///   clamped to `[64 MiB, min(256 MiB, prescrubbed_cap)]`, 1 MiB-aligned below `.fwimage`
/// - `wpr_start` = `wpr_heap_offset - 1 MiB` (1 MiB slot for `GspFwWprMeta`)
/// - Non-WPR heap = 1 MiB directly below `wpr_start`
#[must_use]
pub fn compute_tu102_wpr_layout(
    fb_bytes: u64,
    bootloader_size: u64,
    fwimage_size: u64,
) -> Option<WprLayout> {
    if fb_bytes == 0 || bootloader_size == 0 || fwimage_size == 0 {
        return None;
    }

    let vga_workspace_offset = fb_bytes.checked_sub(VGA_WORKSPACE_SIZE)?;
    let wpr_end = align_down(vga_workspace_offset, WPR_END_ALIGN)?;
    let frts_offset = wpr_end.checked_sub(FRTS_SIZE)?;

    let boot_raw = frts_offset.checked_sub(bootloader_size)?;
    let bootloader_offset = align_down(boot_raw, BOOTLOADER_ALIGN)?;

    let fw_raw = bootloader_offset.checked_sub(fwimage_size)?;
    let fwimage_offset = align_down(fw_raw, FWIMAGE_ALIGN)?;

    let wpr_meta_size = MIB;
    let anterior = wpr_meta_size.checked_add(NON_WPR_HEAP_SIZE)?;
    let posterior = align_up(fb_bytes.checked_sub(fwimage_offset)?, MIB)?;
    let fb_gb = fb_bytes
        .checked_add(GIB_ROUND_MASK)
        .map_or(fb_bytes.wrapping_shr(30), |rounded| rounded.wrapping_shr(30));

    let per_gb = align_up(TU102_HEAP_PER_GB_96K.checked_mul(fb_gb)?, MIB)?;
    let client = align_up(TU102_HEAP_CLIENT_ALLOC, MIB)?;
    let raw_heap = TU102_HEAP_OS_CARVEOUT
        .checked_add(TU102_HEAP_BASE_OVERHEAD)?
        .checked_add(per_gb)?
        .checked_add(client)?;

    let max_scrubbed = anterior
        .checked_add(posterior)
        .and_then(|used| PRESCRUBBED_TOP_FB.checked_sub(used))
        .map_or(TU102_HEAP_MAX, |rem| rem & !(MIB - 1));
    let heap_cap = TU102_HEAP_MAX.min(max_scrubbed);
    let target_heap = raw_heap.clamp(TU102_HEAP_MIN, heap_cap.max(TU102_HEAP_MIN));

    let heap_raw = fwimage_offset.checked_sub(target_heap)?;
    let wpr_heap_offset = align_down(heap_raw, MIB)?;
    let wpr_heap_size = align_down(fwimage_offset.checked_sub(wpr_heap_offset)?, MIB)?;
    let wpr_start = wpr_heap_offset.checked_sub(wpr_meta_size)?;

    let non_wpr_heap_offset = wpr_start.checked_sub(NON_WPR_HEAP_SIZE)?;
    if non_wpr_heap_offset == 0 {
        return None;
    }

    Some(WprLayout {
        fb_bytes,
        non_wpr_heap_offset,
        non_wpr_heap_size: NON_WPR_HEAP_SIZE,
        wpr_start,
        wpr_end,
        wpr_heap_offset,
        wpr_heap_size,
        fwimage_offset,
        fwimage_size,
        bootloader_offset,
        bootloader_size,
        frts_offset,
        frts_size: FRTS_SIZE,
        vga_workspace_offset,
        vga_workspace_size: VGA_WORKSPACE_SIZE,
    })
}

// ---------------------------------------------------------------------------
// Checked little-endian slice helpers
// ---------------------------------------------------------------------------

fn rd_u8(buf: &[u8], off: usize) -> Option<u8> {
    buf.get(off).copied()
}

fn rd_u16(buf: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let arr: [u8; 2] = buf.get(off..end)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn rd_u32(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let arr: [u8; 4] = buf.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn u32_to_usize(v: u32) -> Result<usize, HwError> {
    usize::try_from(v).map_err(|_| HwError::InvalidParam)
}

fn in_range_u32(len: usize, off: u32, size: u32) -> bool {
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    let o = u64::from(off);
    let s = u64::from(size);
    o <= len_u64 && s <= len_u64.saturating_sub(o)
}

fn align_up_u32(v: u32, align: u32) -> Option<u32> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align.checked_sub(1)?;
    Some(v.checked_add(mask)? & !mask)
}

// ---------------------------------------------------------------------------
// Direct Falcon PIO Execution Parameters (FWSEC V2 & Booter Load/Unload)
// ---------------------------------------------------------------------------

/// Direct Falcon PIO IMEM/DMEM load parameters (`s_prepareHsFalconDirect`).
///
/// All offsets are relative to the start of the caller's contiguous staged
/// image buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tu102DirectParams {
    /// Byte offset of non-secure IMEM code in the staged image.
    pub imem_ns_off: u32,
    /// Size in bytes of non-secure IMEM code (256-byte aligned).
    pub imem_ns_size: u32,
    /// Virtual IMEM tag base for non-secure code (byte address; `tag >> 8`).
    pub imem_ns_tag: u32,
    /// Byte offset of heavy-secure IMEM code in the staged image.
    pub imem_sec_off: u32,
    /// Size in bytes of heavy-secure IMEM code (256-byte aligned).
    pub imem_sec_size: u32,
    /// Virtual IMEM tag base for secure code (byte address; `tag >> 8`).
    pub imem_sec_tag: u32,
    /// Byte offset of DMEM data in the staged image.
    pub dmem_off: u32,
    /// Size in bytes of DMEM data (4-byte aligned).
    pub dmem_size: u32,
    /// Falcon physical DMEM destination offset.
    pub dmem_pa: u32,
    /// Entry point written to `FALCON_BOOTVEC`.
    pub bootvec: u32,
}

// ---------------------------------------------------------------------------
// 1. VBIOS FWSEC V2 Parser & Stager (`FALCON_UCODE_DESC_V2`)
// ---------------------------------------------------------------------------

/// Parsed VBIOS `FALCON_UCODE_DESC_V2` for Turing FWSEC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FwsecV2Desc {
    /// FWSEC application ID (`0x85` prod / `0x45` debug / `0x05` lic).
    pub app_id: u32,
    /// Target engine ID from BIT falcon table.
    pub target_id: u32,
    /// Byte offset of the 60-byte V2 descriptor inside the VBIOS ROM copy.
    pub desc_offset: u32,
    /// Total descriptor size in bytes (`>= 60`).
    pub desc_size: u32,
    /// Entry point (`virtualEntry`, usually `0`).
    pub virtual_entry: u32,
    /// DMEM-mapper application interface offset inside DMEM.
    pub interface_off: u32,
    /// Physical IMEM base (`0`).
    pub imem_phys_base: u32,
    /// Total IMEM load size in bytes (`non_sec + sec`).
    pub imem_load_size: u32,
    /// Virtual IMEM base (`0`).
    pub imem_virt_base: u32,
    /// Virtual base of secure IMEM code (`imemSecBase`).
    pub imem_sec_base: u32,
    /// Size in bytes of secure IMEM code (`imemSecSize`).
    pub imem_sec_size: u32,
    /// Byte offset of DMEM payload relative to the start of the ucode image.
    pub dmem_offset: u32,
    /// Physical DMEM destination base (`0`).
    pub dmem_phys_base: u32,
    /// Size in bytes of the DMEM payload (`dmemLoadSize`).
    pub dmem_load_size: u32,
    /// Total contiguous staged buffer size required (`align256(imem) + align256(dmem)`).
    pub staged_size: u32,
}

/// Parses a `FALCON_UCODE_DESC_V2` descriptor at `desc_offset` inside `rom`.
pub fn parse_fwsec_v2_desc(
    rom: &[u8],
    desc_offset: u32,
    app_id: u32,
    target_id: u32,
) -> Result<FwsecV2Desc, HwError> {
    let off = u32_to_usize(desc_offset)?;
    let vdesc = rd_u32(rom, off).ok_or(HwError::BadProtocol)?;
    if (vdesc & 1) == 0 {
        return Err(HwError::BadProtocol);
    }
    let version = vdesc.wrapping_shr(8) & 0xff;
    let desc_size = vdesc.wrapping_shr(16) & 0xffff;
    if version != FWSEC_DESC_V2 || desc_size < HSFW_FWSEC_DESC_V2_SIZE {
        return Err(HwError::UnsupportedHardware);
    }
    if !in_range_u32(rom.len(), desc_offset, desc_size) {
        return Err(HwError::BadProtocol);
    }

    let virtual_entry = rd_u32(rom, off.checked_add(12).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let interface_off = rd_u32(rom, off.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_phys_base = rd_u32(rom, off.checked_add(20).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_load_size = rd_u32(rom, off.checked_add(24).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_virt_base = rd_u32(rom, off.checked_add(28).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_sec_base = rd_u32(rom, off.checked_add(32).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_sec_size = rd_u32(rom, off.checked_add(36).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let dmem_offset = rd_u32(rom, off.checked_add(40).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let dmem_phys_base = rd_u32(rom, off.checked_add(44).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let dmem_load_size = rd_u32(rom, off.checked_add(48).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    if imem_load_size == 0 || dmem_load_size == 0 || imem_sec_size > imem_load_size {
        return Err(HwError::BadProtocol);
    }
    let image_start = desc_offset
        .checked_add(desc_size)
        .ok_or(HwError::BadProtocol)?;
    if !in_range_u32(rom.len(), image_start, imem_load_size) {
        return Err(HwError::BadProtocol);
    }
    let data_start = image_start
        .checked_add(dmem_offset)
        .ok_or(HwError::BadProtocol)?;
    if !in_range_u32(rom.len(), data_start, dmem_load_size) || interface_off >= dmem_load_size {
        return Err(HwError::BadProtocol);
    }

    let imem_aligned = align_up_u32(
        imem_phys_base
            .checked_add(imem_load_size)
            .ok_or(HwError::BadProtocol)?,
        256,
    )
    .ok_or(HwError::BadProtocol)?;
    let dmem_aligned = align_up_u32(dmem_load_size, 256).ok_or(HwError::BadProtocol)?;
    let staged_size = imem_aligned
        .checked_add(dmem_aligned)
        .ok_or(HwError::BadProtocol)?;

    // Validate secure IMEM offset stays inside imem_aligned.
    let sec_delta = imem_sec_base
        .checked_sub(imem_virt_base)
        .ok_or(HwError::BadProtocol)?;
    let sec_off = imem_phys_base
        .checked_add(sec_delta)
        .ok_or(HwError::BadProtocol)?;
    let sec_aligned = align_up_u32(imem_sec_size, 256).ok_or(HwError::BadProtocol)?;
    if sec_off.checked_add(sec_aligned).ok_or(HwError::BadProtocol)? > imem_aligned {
        return Err(HwError::BadProtocol);
    }

    Ok(FwsecV2Desc {
        app_id,
        target_id,
        desc_offset,
        desc_size,
        virtual_entry,
        interface_off,
        imem_phys_base,
        imem_load_size,
        imem_virt_base,
        imem_sec_base,
        imem_sec_size,
        dmem_offset,
        dmem_phys_base,
        dmem_load_size,
        staged_size,
    })
}

/// Walks the BIT header and falcon-ucode table inside a Turing VBIOS ROM copy
/// to locate the FWSEC V2 descriptor.
pub fn parse_vbios_fwsec_v2(
    rom: &[u8],
    expansion_rom_offset: u32,
    use_debug: bool,
) -> Result<FwsecV2Desc, HwError> {
    let bit_addr = find_bit_header(rom)?;
    let hdr_size = usize::from(
        rd_u8(rom, bit_addr.checked_add(8).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?,
    );
    let token_size = usize::from(
        rd_u8(rom, bit_addr.checked_add(9).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?,
    );
    let token_entries = usize::from(
        rd_u8(rom, bit_addr.checked_add(10).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?,
    );
    if token_size < 6 {
        return Err(HwError::BadProtocol);
    }

    for i in 0..token_entries {
        let Some(tok_off) = bit_addr
            .checked_add(hdr_size)
            .and_then(|b| b.checked_add(i.checked_mul(token_size)?))
        else {
            continue;
        };
        let Some(token_id) = rd_u8(rom, tok_off) else {
            continue;
        };
        let Some(data_ver) = rd_u8(rom, tok_off.wrapping_add(1)) else {
            continue;
        };
        let Some(data_size) = rd_u16(rom, tok_off.wrapping_add(2)) else {
            continue;
        };
        if u32::from(token_id) != BIT_TOKEN_FALCON_DATA || data_ver != 2 || data_size < 4 {
            continue;
        }
        let data_ptr = if token_size >= 8 {
            match rd_u32(rom, tok_off.wrapping_add(4)) {
                Some(v) => v,
                None => continue,
            }
        } else {
            match rd_u16(rom, tok_off.wrapping_add(4)) {
                Some(v) => u32::from(v),
                None => continue,
            }
        };
        let Some(table_ptr) = rd_u32(rom, u32_to_usize(data_ptr)?) else {
            continue;
        };
        let Some(table_off_u32) = expansion_rom_offset.checked_add(table_ptr) else {
            continue;
        };
        let table_off = u32_to_usize(table_off_u32)?;
        let Some(t_ver) = rd_u8(rom, table_off) else {
            continue;
        };
        let Some(t_hdr_sz) = rd_u8(rom, table_off.wrapping_add(1)) else {
            continue;
        };
        let Some(e_sz) = rd_u8(rom, table_off.wrapping_add(2)) else {
            continue;
        };
        let Some(e_cnt) = rd_u8(rom, table_off.wrapping_add(3)) else {
            continue;
        };
        if t_ver != 1 || t_hdr_sz < 6 || e_sz < 6 {
            continue;
        }
        for j in 0..usize::from(e_cnt) {
            let Some(ent_off) = table_off
                .checked_add(usize::from(t_hdr_sz))
                .and_then(|b| b.checked_add(j.checked_mul(usize::from(e_sz))?))
            else {
                continue;
            };
            let Some(app_id) = rd_u8(rom, ent_off).map(u32::from) else {
                continue;
            };
            let Some(target_id) = rd_u8(rom, ent_off.wrapping_add(1)).map(u32::from) else {
                continue;
            };
            let Some(desc_ptr) = rd_u32(rom, ent_off.wrapping_add(2)) else {
                continue;
            };
            if !fwsec_appid_wanted(app_id, use_debug) {
                continue;
            }
            let Some(abs_desc_off) = expansion_rom_offset.checked_add(desc_ptr) else {
                continue;
            };
            if let Ok(desc) = parse_fwsec_v2_desc(rom, abs_desc_off, app_id, target_id) {
                return Ok(desc);
            }
        }
    }

    Err(HwError::BadProtocol)
}

/// Stages a Turing FWSEC V2 image (IMEM code + command-patched DMEM data) into
/// `dst[..desc.staged_size]` for direct Falcon PIO execution.
///
/// Returns `(Tu102DirectParams, cmd_in_buffer_offset)`.
pub fn stage_fwsec_v2_image(
    rom: &[u8],
    desc: &FwsecV2Desc,
    cmd_id: u32,
    cmd_payload: &[u8],
    dst: &mut [u8],
) -> Result<(Tu102DirectParams, u32), HwError> {
    let need = u32_to_usize(desc.staged_size)?;
    if dst.len() < need {
        return Err(HwError::BufferTooSmall);
    }

    let imem_aligned = align_up_u32(
        desc.imem_phys_base
            .checked_add(desc.imem_load_size)
            .ok_or(HwError::BadProtocol)?,
        256,
    )
    .ok_or(HwError::BadProtocol)?;
    let dmem_aligned = align_up_u32(desc.dmem_load_size, 256).ok_or(HwError::BadProtocol)?;
    let dmem_off = imem_aligned;

    let img_start = desc
        .desc_offset
        .checked_add(desc.desc_size)
        .ok_or(HwError::BadProtocol)?;
    let code_src_start = u32_to_usize(img_start)?;
    let code_len = u32_to_usize(desc.imem_load_size)?;
    let code_src = rom
        .get(code_src_start..code_src_start.checked_add(code_len).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let data_src_start = u32_to_usize(
        img_start
            .checked_add(desc.dmem_offset)
            .ok_or(HwError::BadProtocol)?,
    )?;
    let data_len = u32_to_usize(desc.dmem_load_size)?;
    let data_src = rom
        .get(data_src_start..data_src_start.checked_add(data_len).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let code_dst_start = u32_to_usize(desc.imem_phys_base)?;
    let dmem_dst_start = u32_to_usize(dmem_off)?;

    dst.fill(0);
    dst.get_mut(code_dst_start..code_dst_start.checked_add(code_len).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(code_src);
    dst.get_mut(dmem_dst_start..dmem_dst_start.checked_add(data_len).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(data_src);

    let dmem_slice = dst
        .get_mut(dmem_dst_start..dmem_dst_start.checked_add(data_len).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BufferTooSmall)?;
    let cmd_in_off = patch_fwsec_dmem_slice(dmem_slice, desc.interface_off, cmd_id, cmd_payload)?;

    let imem_ns_size = desc
        .imem_load_size
        .checked_sub(desc.imem_sec_size)
        .ok_or(HwError::BadProtocol)?;
    let imem_sec_off = desc
        .imem_sec_base
        .checked_sub(desc.imem_virt_base)
        .and_then(|d| d.checked_add(desc.imem_phys_base))
        .ok_or(HwError::BadProtocol)?;
    let imem_sec_size = align_up_u32(desc.imem_sec_size, 256).ok_or(HwError::BadProtocol)?;
    let dmem_copy_size = align_up_u32(desc.dmem_load_size, 4).ok_or(HwError::BadProtocol)?;
    if dmem_copy_size > dmem_aligned {
        return Err(HwError::BadProtocol);
    }

    Ok((
        Tu102DirectParams {
            imem_ns_off: desc.imem_phys_base,
            imem_ns_size,
            imem_ns_tag: desc.imem_virt_base,
            imem_sec_off,
            imem_sec_size,
            imem_sec_tag: desc.imem_sec_base,
            dmem_off,
            dmem_size: dmem_copy_size,
            dmem_pa: desc.dmem_phys_base,
            bootvec: desc.virtual_entry,
        },
        cmd_in_off,
    ))
}

// ---------------------------------------------------------------------------
// 2. Turing AES-128 Booter Load/Unload Stager (`booter_{load,unload}-570.144.bin`)
// ---------------------------------------------------------------------------

/// Copies a Turing `nvfw` HS booter image (`booter_load` / `booter_unload`) into
/// `dst`, patches its 16-byte production AES-128 signature at `patch_loc`, and
/// returns direct Falcon PIO execution parameters.
pub fn build_tu102_booter_image(
    blob: &[u8],
    booter: &NvfwBooter,
    dst: &mut [u8],
) -> Result<Tu102DirectParams, HwError> {
    if booter.sig_size != TU102_AES_SIG_SIZE || booter.num_sigs == 0 {
        return Err(HwError::BadProtocol);
    }
    let data_off = u32_to_usize(booter.data_off)?;
    let data_size = u32_to_usize(booter.data_size)?;
    if dst.len() < data_size {
        return Err(HwError::BufferTooSmall);
    }
    let img_src = blob
        .get(data_off..data_off.checked_add(data_size).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let sig_start = u32_to_usize(booter.sig_off)?;
    let sig_len = u32_to_usize(booter.sig_size)?;
    let sig_src = blob
        .get(sig_start..sig_start.checked_add(sig_len).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let patch_start = u32_to_usize(booter.patch_loc)?;
    let patch_end = patch_start.checked_add(sig_len).ok_or(HwError::BadProtocol)?;

    dst.fill(0);
    dst.get_mut(..data_size)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(img_src);
    dst.get_mut(patch_start..patch_end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(sig_src);

    Ok(Tu102DirectParams {
        imem_ns_off: booter.os_code_off,
        imem_ns_size: booter.os_code_size,
        imem_ns_tag: booter.os_code_off,
        imem_sec_off: booter.app_code_off,
        imem_sec_size: booter.app_code_size,
        imem_sec_tag: booter.app_code_off,
        dmem_off: booter.os_data_off,
        dmem_size: booter.os_data_size,
        dmem_pa: 0,
        bootvec: 0,
    })
}

// ---------------------------------------------------------------------------
// 3. Turing Falcon Reset & Direct PIO Execution (`kflcnReset_TU102` + `s_prepareHsFalconDirect`)
// ---------------------------------------------------------------------------

fn reg_off(base: u32, rel: u32) -> Result<u32, HwError> {
    base.checked_add(rel).ok_or(HwError::InvalidParam)
}

fn read_mmio_checked<M: Mmio>(mmio: &M, off: u32) -> Result<u32, HwError> {
    let val = mmio.read32(off);
    if is_pri_error(val) {
        return Err(HwError::PriError);
    }
    Ok(val)
}

fn poll_reg<M: Mmio, C: Clock, F: Fn(u32) -> bool>(
    mmio: &M,
    clock: &mut C,
    off: u32,
    timeout_us: u64,
    step_us: u64,
    pred: F,
) -> Result<u32, HwError> {
    let start = clock.mono_us();
    let mut waited: u64 = 0;
    loop {
        let val = read_mmio_checked(mmio, off)?;
        if pred(val) {
            return Ok(val);
        }
        let elapsed = clock.mono_us().saturating_sub(start);
        if elapsed >= timeout_us || waited >= timeout_us {
            return Err(HwError::Timeout);
        }
        clock.delay_us(step_us);
        waited = waited.saturating_add(step_us);
    }
}

/// Turing `kflcnReset_TU102`: pulses `FALCON_ENGINE.RESET` with 10 propagation
/// reads on each edge, polls `DMACTL` IMEM/DMEM scrubbing clear, and programs
/// `FALCON_RM = pmc_boot_0`.
///
/// Turing has no `RISCV_BCR_CTRL` core-switch register; after reset the GSP
/// falcon is ready for both Falcon execution and RISC-V handoff.
pub fn tu102_falcon_reset<M: Mmio, C: Clock>(
    mmio: &mut M,
    clock: &mut C,
    falcon_base: u32,
    pmc_boot_0: u32,
) -> Result<(), HwError> {
    let engine_reg = reg_off(falcon_base, FALCON_ENGINE_OFF)?;
    let dmactl_reg = reg_off(falcon_base, FALCON_DMACTL_OFF)?;
    let rm_reg = reg_off(falcon_base, FALCON_RM_OFF)?;

    let engine = read_mmio_checked(mmio, engine_reg)?;
    mmio.write32(engine_reg, engine | FALCON_ENGINE_RESET);
    for _ in 0..10 {
        let _ = mmio.read32(engine_reg);
    }
    let engine2 = read_mmio_checked(mmio, engine_reg)?;
    mmio.write32(engine_reg, engine2 & !FALCON_ENGINE_RESET);
    for _ in 0..10 {
        let _ = mmio.read32(engine_reg);
    }

    poll_reg(mmio, clock, dmactl_reg, TU102_RESET_SCRUB_TIMEOUT_US, 50, |v| {
        (v & (FALCON_DMACTL_DMEM_SCRUBBING | FALCON_DMACTL_IMEM_SCRUBBING)) == 0
    })?;

    mmio.write32(rm_reg, pmc_boot_0);
    Ok(())
}

fn tu102_dmem_copy<M: Mmio>(
    mmio: &mut M,
    falcon_base: u32,
    dest: u32,
    src: &[u8],
) -> Result<(), HwError> {
    if src.is_empty() {
        return Ok(());
    }
    if (dest & 3) != 0 || (src.len() & 3) != 0 {
        return Err(HwError::InvalidParam);
    }
    let dmem_ctrl_reg = reg_off(falcon_base, FALCON_DMEMC_OFF)?;
    let dmem_data_reg = reg_off(falcon_base, FALCON_DMEMD_OFF)?;
    mmio.write32(dmem_ctrl_reg, (dest & FALCON_PORT_ADDR_MASK) | FALCON_PORT_AINCW);
    let mut off = 0usize;
    while off < src.len() {
        let w = rd_u32(src, off).ok_or(HwError::InvalidParam)?;
        mmio.write32(dmem_data_reg, w);
        off = off.checked_add(4).ok_or(HwError::InvalidParam)?;
    }
    Ok(())
}

fn tu102_imem_copy<M: Mmio>(
    mmio: &mut M,
    falcon_base: u32,
    dest: u32,
    src: &[u8],
    secure: bool,
    tag_bytes: u32,
) -> Result<(), HwError> {
    if src.is_empty() {
        return Ok(());
    }
    if (dest & 0xff) != 0 || (src.len() & 3) != 0 {
        return Err(HwError::InvalidParam);
    }
    let imem_ctrl_reg = reg_off(falcon_base, FALCON_IMEMC_OFF)?;
    let imem_data_reg = reg_off(falcon_base, FALCON_IMEMD_OFF)?;
    let imem_tag_reg = reg_off(falcon_base, FALCON_IMEMT_OFF)?;

    let mut ctrl = (dest & FALCON_PORT_ADDR_MASK) | FALCON_PORT_AINCW;
    if secure {
        ctrl |= FALCON_IMEMC_SECURE;
    }
    mmio.write32(imem_ctrl_reg, ctrl);

    let mut tag = tag_bytes.wrapping_shr(8);
    let mut word_idx = 0usize;
    let mut off = 0usize;
    while off < src.len() {
        if word_idx.trailing_zeros() >= 6 {
            mmio.write32(imem_tag_reg, tag & 0xffff);
            tag = tag.wrapping_add(1);
        }
        let w = rd_u32(src, off).ok_or(HwError::InvalidParam)?;
        mmio.write32(imem_data_reg, w);
        word_idx = word_idx.checked_add(1).ok_or(HwError::InvalidParam)?;
        off = off.checked_add(4).ok_or(HwError::InvalidParam)?;
    }
    Ok(())
}

/// Executes a Turing HS ucode directly via Falcon PIO (`s_prepareHsFalconDirect`
/// and `kgspExecuteHsFalcon_TU102`): disables context requirement, copies
/// non-secure IMEM, secure IMEM, and DMEM through Falcon PIO ports, programs
/// `BOOTVEC` and optional `MAILBOX0/1`, starts the CPU, waits for `HALTED`,
/// and reads back `MAILBOX0/1`.
#[allow(clippy::too_many_arguments)]
pub fn tu102_falcon_exec_direct<M: Mmio, C: Clock>(
    mmio: &mut M,
    clock: &mut C,
    falcon_base: u32,
    image: &[u8],
    p: &Tu102DirectParams,
    mut mb0: Option<&mut u32>,
    mut mb1: Option<&mut u32>,
    timeout_us: u64,
) -> Result<(), HwError> {
    let ns_start = u32_to_usize(p.imem_ns_off)?;
    let ns_len = u32_to_usize(p.imem_ns_size)?;
    let sec_start = u32_to_usize(p.imem_sec_off)?;
    let sec_len = u32_to_usize(p.imem_sec_size)?;
    let dmem_start = u32_to_usize(p.dmem_off)?;
    let dmem_len = u32_to_usize(p.dmem_size)?;

    let ns_slice = image
        .get(ns_start..ns_start.checked_add(ns_len).ok_or(HwError::InvalidParam)?)
        .ok_or(HwError::InvalidParam)?;
    let sec_slice = image
        .get(sec_start..sec_start.checked_add(sec_len).ok_or(HwError::InvalidParam)?)
        .ok_or(HwError::InvalidParam)?;
    let dmem_slice = image
        .get(dmem_start..dmem_start.checked_add(dmem_len).ok_or(HwError::InvalidParam)?)
        .ok_or(HwError::InvalidParam)?;

    // Disable context requirement (`FBIF_CTL |= ALLOW_PHYS_NO_CTX`, `DMACTL = 0`).
    let fbif_ctl = reg_off(falcon_base, FALCON_FBIF_CTL_OFF)?;
    let dmactl = reg_off(falcon_base, FALCON_DMACTL_OFF)?;
    let cur_fbif = read_mmio_checked(mmio, fbif_ctl)?;
    mmio.write32(fbif_ctl, cur_fbif | FALCON_FBIF_CTL_ALLOW_PHYS_NO_CTX);
    mmio.write32(dmactl, 0);

    // Load non-secure IMEM at 0, secure IMEM immediately after, and DMEM at dmem_pa.
    let sec_dest = align_up_u32(p.imem_ns_size, 256).ok_or(HwError::InvalidParam)?;
    tu102_imem_copy(mmio, falcon_base, 0, ns_slice, false, p.imem_ns_tag)?;
    tu102_imem_copy(mmio, falcon_base, sec_dest, sec_slice, true, p.imem_sec_tag)?;
    tu102_dmem_copy(mmio, falcon_base, p.dmem_pa, dmem_slice)?;

    let bootvec_reg = reg_off(falcon_base, FALCON_BOOTVEC_OFF)?;
    let mb0_reg = reg_off(falcon_base, FALCON_MAILBOX0_OFF)?;
    let mb1_reg = reg_off(falcon_base, FALCON_MAILBOX1_OFF)?;
    let cpuctl_reg = reg_off(falcon_base, FALCON_CPUCTL_OFF)?;
    let alias_reg = reg_off(falcon_base, FALCON_CPUCTL_ALIAS_OFF)?;

    mmio.write32(bootvec_reg, p.bootvec);
    if let Some(ref v) = mb0 {
        mmio.write32(mb0_reg, **v);
    }
    if let Some(ref v) = mb1 {
        mmio.write32(mb1_reg, **v);
    }

    let cpuctl = read_mmio_checked(mmio, cpuctl_reg)?;
    if (cpuctl & FALCON_CPUCTL_ALIAS_EN) != 0 {
        mmio.write32(alias_reg, FALCON_CPUCTL_STARTCPU);
    } else {
        mmio.write32(cpuctl_reg, FALCON_CPUCTL_STARTCPU);
    }

    poll_reg(mmio, clock, cpuctl_reg, timeout_us, 500, |v| {
        (v & FALCON_CPUCTL_HALTED) != 0
    })?;

    if let Some(ref mut v) = mb0 {
        **v = read_mmio_checked(mmio, mb0_reg)?;
    }
    if let Some(ref mut v) = mb1 {
        **v = read_mmio_checked(mmio, mb1_reg)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::too_many_lines)]
mod tests {
    use super::*;
    use crate::fw::{encode_frts_cmd, parse_nvfw_booter};
    use crate::ga102::{FWSEC_CMD_FRTS, GSP_FALCON_BASE, SEC2_FALCON_BASE};

    struct MockMmio {
        started: bool,
        imem_writes: u32,
        dmem_writes: u32,
        rm_val: u32,
        mb0: u32,
        mb1: u32,
    }
    impl Mmio for MockMmio {
        fn read32(&self, off: u32) -> u32 {
            if off == SEC2_FALCON_BASE + FALCON_CPUCTL_OFF {
                if self.started { FALCON_CPUCTL_HALTED } else { 0 }
            } else if off == SEC2_FALCON_BASE + FALCON_MAILBOX0_OFF {
                if self.started { 0 } else { self.mb0 }
            } else if off == SEC2_FALCON_BASE + FALCON_MAILBOX1_OFF {
                self.mb1
            } else {
                0
            }
        }
        fn write32(&mut self, off: u32, val: u32) {
            if off == SEC2_FALCON_BASE + FALCON_IMEMD_OFF {
                self.imem_writes = self.imem_writes.saturating_add(1);
            } else if off == SEC2_FALCON_BASE + FALCON_DMEMD_OFF {
                self.dmem_writes = self.dmem_writes.saturating_add(1);
            } else if off == SEC2_FALCON_BASE + FALCON_RM_OFF {
                self.rm_val = val;
            } else if off == SEC2_FALCON_BASE + FALCON_MAILBOX0_OFF {
                self.mb0 = val;
            } else if off == SEC2_FALCON_BASE + FALCON_MAILBOX1_OFF {
                self.mb1 = val;
            } else if off == SEC2_FALCON_BASE + FALCON_CPUCTL_OFF
                && (val & FALCON_CPUCTL_STARTCPU) != 0
            {
                self.started = true;
            }
        }
    }

    struct MockClk(u64);
    impl Clock for MockClk {
        fn wall_time_ns(&self) -> u64 {
            0
        }
        fn mono_us(&self) -> u64 {
            self.0
        }
        fn delay_us(&mut self, us: u64) {
            self.0 = self.0.saturating_add(us);
        }
    }

    #[test]
    fn tu102_wpr_layout_matches_turing_formula() {
        // 8 GiB RTX 2080 SUPER (TU104), 4 KiB bootloader, ~28.5 MiB .fwimage
        let fb = 8u64 << 30;
        let layout = compute_tu102_wpr_layout(fb, 0x1000, 0x01b3_4ea0).unwrap();
        assert_eq!(layout.vga_workspace_offset, fb - (1u64 << 20));
        assert_eq!(layout.wpr_end, fb - (1u64 << 20));
        assert_eq!(layout.frts_offset, fb - (2u64 << 20));
        assert_eq!(layout.bootloader_offset, layout.frts_offset - 0x1000);
        // Turing heap = 8 + 1 (96 KiB * 8 GiB rounded up to 1 MiB) + 96 = 105 MiB
        assert_eq!(layout.wpr_heap_size, 105u64 << 20);
        assert_eq!(layout.wpr_start, layout.wpr_heap_offset - (1u64 << 20));
        assert_eq!(layout.non_wpr_heap_offset, layout.wpr_start - (1u64 << 20));
        assert!(layout.non_wpr_heap_offset > 0);
        assert!(layout.wpr_start < layout.wpr_end);

        // 11 GiB RTX 2080 Ti (TU102)
        let lay_11g = compute_tu102_wpr_layout(11u64 << 30, 0x1000, 0x01b3_4ea0).unwrap();
        // 8 + ceil(96 KiB * 11 / 1 MiB) = 8 + 2 + 96 = 106 MiB
        assert_eq!(lay_11g.wpr_heap_size, 106u64 << 20);
    }

    #[test]
    fn tu102_fwsec_v2_parse_and_stage_patches_frts_cmd() {
        let mut rom = [0u8; 0x1000];
        // BIT header at 0x20: 0xb8ff, "BIT\0", ver=0x0100, hdr_size=12, tok_size=6, tok_cnt=1, checksum
        rom[0x20..0x22].copy_from_slice(&0xb8ffu16.to_le_bytes());
        rom[0x22..0x26].copy_from_slice(&0x0054_4942u32.to_le_bytes());
        rom[0x28] = 12;
        rom[0x29] = 6;
        rom[0x2a] = 1;
        let mut sum = 0u8;
        for &b in &rom[0x20..0x2b] {
            sum = sum.wrapping_add(b);
        }
        rom[0x2b] = 0u8.wrapping_sub(sum);

        // Token 0 at 0x2c: id=0x70, ver=2, size=4, data_ptr=0x40
        rom[0x2c] = 0x70;
        rom[0x2d] = 2;
        rom[0x2e..0x30].copy_from_slice(&4u16.to_le_bytes());
        rom[0x30..0x32].copy_from_slice(&0x40u16.to_le_bytes());

        // Table ptr at 0x40 -> 0x60
        rom[0x40..0x44].copy_from_slice(&0x60u32.to_le_bytes());

        // Falcon table at 0x60: ver=1, hdr_sz=6, ent_sz=6, cnt=1; entry: app=0x85, tgt=7, desc_ptr=0x100
        rom[0x60] = 1;
        rom[0x61] = 6;
        rom[0x62] = 6;
        rom[0x63] = 1;
        rom[0x66] = 0x85;
        rom[0x67] = 7;
        rom[0x68..0x6c].copy_from_slice(&0x100u32.to_le_bytes());

        // FALCON_UCODE_DESC_V2 at 0x100 (60 bytes): imem=0x300 (ns=0x100, sec=0x200@0x100), dmem=0x100@0x300
        let vdesc: u32 = 1 | (2 << 8) | (60 << 16);
        rom[0x100..0x104].copy_from_slice(&vdesc.to_le_bytes());
        rom[0x104..0x108].copy_from_slice(&0x400u32.to_le_bytes()); // stored
        rom[0x108..0x10c].copy_from_slice(&0x400u32.to_le_bytes()); // uncomp
        rom[0x10c..0x110].copy_from_slice(&0u32.to_le_bytes()); // virtEntry
        rom[0x110..0x114].copy_from_slice(&0x10u32.to_le_bytes()); // interfaceOff
        rom[0x114..0x118].copy_from_slice(&0u32.to_le_bytes()); // imemPhys
        rom[0x118..0x11c].copy_from_slice(&0x300u32.to_le_bytes()); // imemLoad
        rom[0x11c..0x120].copy_from_slice(&0u32.to_le_bytes()); // imemVirt
        rom[0x120..0x124].copy_from_slice(&0x100u32.to_le_bytes()); // imemSecBase
        rom[0x124..0x128].copy_from_slice(&0x200u32.to_le_bytes()); // imemSecSize
        rom[0x128..0x12c].copy_from_slice(&0x300u32.to_le_bytes()); // dmemOff
        rom[0x12c..0x130].copy_from_slice(&0u32.to_le_bytes()); // dmemPhys
        rom[0x130..0x134].copy_from_slice(&0x100u32.to_le_bytes()); // dmemLoad

        // DMEM starts at 0x100 + 60 + 0x300 = 0x43c
        let dmem_rom = 0x100 + 60 + 0x300;
        // Interface header at +0x10: entry_count = 2
        rom[dmem_rom + 0x13] = 2;
        // Entry 0: id=4 (DMEMMAPPER), dmem_offset=0x40
        rom[dmem_rom + 0x14..dmem_rom + 0x18].copy_from_slice(&4u32.to_le_bytes());
        rom[dmem_rom + 0x18..dmem_rom + 0x1c].copy_from_slice(&0x40u32.to_le_bytes());
        // Mapper at +0x40: cmd_in_off=0x90, cmd_in_size=0x40
        rom[dmem_rom + 0x48..dmem_rom + 0x4c].copy_from_slice(&0x90u32.to_le_bytes());
        rom[dmem_rom + 0x4c..dmem_rom + 0x50].copy_from_slice(&0x40u32.to_le_bytes());

        let desc = parse_vbios_fwsec_v2(&rom, 0, false).unwrap();
        assert_eq!(desc.imem_load_size, 0x300);
        assert_eq!(desc.imem_sec_size, 0x200);
        assert_eq!(desc.dmem_load_size, 0x100);
        assert_eq!(desc.staged_size, 0x400);

        let cmd = encode_frts_cmd(0x1_ffe0_0000);
        let mut staged = [0u8; 0x400];
        let (params, cmd_off) =
            stage_fwsec_v2_image(&rom, &desc, FWSEC_CMD_FRTS, &cmd, &mut staged).unwrap();
        assert_eq!(cmd_off, 0x90);
        assert_eq!(params.imem_ns_off, 0);
        assert_eq!(params.imem_ns_size, 0x100);
        assert_eq!(params.imem_sec_off, 0x100);
        assert_eq!(params.imem_sec_size, 0x200);
        assert_eq!(params.dmem_off, 0x300);
        assert_eq!(params.dmem_size, 0x100);
        // Verify init_cmd and FRTS payload patched in staged DMEM.
        assert_eq!(rd_u32(&staged, 0x300 + 0x40 + 44), Some(FWSEC_CMD_FRTS));
        assert_eq!(&staged[0x390..0x390 + 48], &cmd);
    }

    #[test]
    fn tu102_booter_stage_and_direct_pio_exec() {
        // Minimal synthetic Turing nvfw AES-128 booter blob (16B sig, ns=0x100, sec=0x100, data=0x100).
        let mut blob = [0u8; 0x400];
        blob[0..4].copy_from_slice(&0x10deu32.to_le_bytes());
        blob[12..16].copy_from_slice(&0x18u32.to_le_bytes()); // hoff
        blob[16..20].copy_from_slice(&0x88u32.to_le_bytes()); // doff
        blob[20..24].copy_from_slice(&0x300u32.to_le_bytes()); // dsz
        // hs_hdr at 0x18
        blob[0x18..0x1c].copy_from_slice(&0x3cu32.to_le_bytes()); // sig_off
        blob[0x1c..0x20].copy_from_slice(&0x10u32.to_le_bytes()); // sig_total (16B AES)
        blob[0x20..0x24].copy_from_slice(&0x4cu32.to_le_bytes()); // patch_loc_off
        blob[0x24..0x28].copy_from_slice(&0x50u32.to_le_bytes()); // patch_sig_off
        blob[0x28..0x2c].copy_from_slice(&0x54u32.to_le_bytes()); // meta_off
        blob[0x2c..0x30].copy_from_slice(&0x0cu32.to_le_bytes()); // meta_size
        blob[0x30..0x34].copy_from_slice(&0x60u32.to_le_bytes()); // num_sig_off
        blob[0x34..0x38].copy_from_slice(&0x64u32.to_le_bytes()); // load_off
        blob[0x38..0x3c].copy_from_slice(&0x24u32.to_le_bytes()); // load_size
        // 16B AES signature at 0x3c
        for i in 0..16u8 {
            blob[0x3c + usize::from(i)] = 0xa0 + i;
        }
        blob[0x4c..0x50].copy_from_slice(&0x210u32.to_le_bytes()); // patch_loc inside os_data
        blob[0x50..0x54].copy_from_slice(&0u32.to_le_bytes()); // patch_sig == 0
        blob[0x58..0x5c].copy_from_slice(&1u32.to_le_bytes()); // engine_id_mask
        blob[0x5c..0x60].copy_from_slice(&13u32.to_le_bytes()); // ucode_id
        blob[0x60..0x64].copy_from_slice(&1u32.to_le_bytes()); // num_sigs
        // load_hdr at 0x64
        blob[0x64..0x68].copy_from_slice(&0x000u32.to_le_bytes()); // os_code_off
        blob[0x68..0x6c].copy_from_slice(&0x100u32.to_le_bytes()); // os_code_size
        blob[0x6c..0x70].copy_from_slice(&0x200u32.to_le_bytes()); // os_data_off
        blob[0x70..0x74].copy_from_slice(&0x100u32.to_le_bytes()); // os_data_size
        blob[0x74..0x78].copy_from_slice(&1u32.to_le_bytes()); // num_apps
        blob[0x78..0x7c].copy_from_slice(&0x100u32.to_le_bytes()); // app_code_off
        blob[0x7c..0x80].copy_from_slice(&0x100u32.to_le_bytes()); // app_code_size

        let booter = parse_nvfw_booter(&blob).unwrap();
        let mut staged = [0u8; 0x300];
        let params = build_tu102_booter_image(&blob, &booter, &mut staged).unwrap();
        assert_eq!(staged[0x210], 0xa0);
        assert_eq!(staged[0x21f], 0xaf);
        assert_eq!(params.imem_ns_size, 0x100);
        assert_eq!(params.imem_sec_off, 0x100);
        assert_eq!(params.dmem_off, 0x200);

        let mut mmio = MockMmio {
            started: false,
            imem_writes: 0,
            dmem_writes: 0,
            rm_val: 0,
            mb0: 0,
            mb1: 0,
        };
        let mut clk = MockClk(0);
        tu102_falcon_reset(&mut mmio, &mut clk, SEC2_FALCON_BASE, TU102_PMC_BOOT_0).unwrap();
        assert_eq!(mmio.rm_val, TU102_PMC_BOOT_0);

        let mut mb0 = 0x1234_0000u32;
        let mut mb1 = 0x0000_0001u32;
        tu102_falcon_exec_direct(
            &mut mmio,
            &mut clk,
            SEC2_FALCON_BASE,
            &staged,
            &params,
            Some(&mut mb0),
            Some(&mut mb1),
            100_000,
        )
        .unwrap();
        assert_eq!(mmio.imem_writes, 128); // (0x100 + 0x100) / 4
        assert_eq!(mmio.dmem_writes, 64); // 0x100 / 4
        assert_eq!(mb0, 0);
        assert_eq!(GSP_FALCON_BASE, 0x0011_0000);
    }
}
