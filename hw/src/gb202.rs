//! Blackwell GB202 (GeForce RTX 5090, `10de:2b85`, `570.144`) hardware
//! constants, ELF32 GSP-FMC parser, FSP Chain-of-Trust (`NVDM_PAYLOAD_COT`)
//! and `GSP_FMC_BOOT_PARAMS` ABI encoders, FSP EMEM channel-0 boot sequence,
//! and GSP RISC-V halt teardown.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero panics, zero heap.
//! All register addresses and struct offsets verified against OpenRM `570.144`
//! (`kern_fsp_gb202.c`, `kern_fsp_gh100.c`, `kernel_gsp_gh100.c`, `gspifpub.h`,
//! `kern_fsp_cot_payload.h`) and live RTX 5090 (`0000:01:00.0`) silicon.

#![allow(missing_docs, clippy::as_conversions, clippy::cast_possible_truncation)]

use crate::ga102::{
    GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REVISION, REG_GSP_FALCON_OS, REG_GSP_HWCFG2,
    REG_GSP_MAILBOX0, REG_GSP_MAILBOX1, REG_GSP_RISCV_CPUCTL, RISCV_CPUCTL_ACTIVE_STAT,
    is_pri_error,
};
use crate::traits::{Clock, HwError, Mmio};
use crate::wpr::{BootloaderOffsets, WPR_META_SIZE, WprSysmemAddrs};

// ---------------------------------------------------------------------------
// GB202 Identity & BAR0 Register Map
// ---------------------------------------------------------------------------

/// NVIDIA PCI device ID for GeForce RTX 5090 (GB202).
pub const PCI_DEVICE_GB202: u16 = 0x2b85;

/// GB202 10-bit `(arch << 4) | impl` code (`0x1b2`).
pub const GB202_ARCH_IMPL: u32 = 0x1b2;

/// Canonical GB202 A1 `NV_PMC_BOOT_0` (`0x1b20_00a1`).
pub const GB202_PMC_BOOT_0: u32 = 0x1b20_00a1;

/// Canonical GB202 A1 `NV_PMC_BOOT_42` (`0x1b2a_1000`).
pub const GB202_PMC_BOOT_42: u32 = 0x1b2a_1000;

/// GB202 BAR0 size (`64 MiB`).
pub const GB202_BAR0_SIZE: u32 = 0x0400_0000;

/// GB202 `NV_XAL_EP_BAR0_WINDOW` (`0x0010_fd40`, replaces GA102's `0x1700`).
pub const REG_GB202_BAR0_WINDOW: u32 = 0x0010_fd40;

/// GB202 `NV_THERM_I2CS_SCRATCH` (`0x00ad_00bc`, FSP boot complete == `0xff`).
pub const REG_GB202_THERM_I2CS_SCRATCH: u32 = 0x00ad_00bc;

/// Expected value in `NV_THERM_I2CS_SCRATCH` when FSP secure boot succeeds.
pub const GB202_FSP_BOOT_COMPLETE_OK: u32 = 0x0000_00ff;

/// Hopper/Blackwell `NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS` (`0x0082_074c`).
pub const REG_GB202_FUSE_GSP_DEBUG_DIS: u32 = 0x0082_074c;

/// Hopper/Blackwell PCI config-space mirror base (`NV_EP_PCFGM`, `0x0009_2000`).
pub const GB202_PCI_CONFIG_MIRROR_BASE: u32 = 0x0009_2000;

/// Hopper/Blackwell SCI secure timer & system timer offset registers (`dev_gc6_island.h`).
pub const REG_PGC6_SCI_SEC_TIMER_TIME_0: u32 = 0x0011_8f54;
pub const REG_PGC6_SCI_SEC_TIMER_TIME_1: u32 = 0x0011_8f58;
pub const REG_PGC6_SCI_SYS_TIMER_OFFSET_0: u32 = 0x0011_8df4;
pub const REG_PGC6_SCI_SYS_TIMER_OFFSET_1: u32 = 0x0011_8df8;
pub const PGC6_SCI_SYS_TIMER_OFFSET_0_TRIGGER: u32 = 1u32;

/// FSP EMEM channel 0 (`FSP_EMEM_CHANNEL_RM`) control/data/queue registers.
pub const REG_PFSP_SCRATCH2_0: u32 = 0x008f_0320;
pub const REG_PFSP_EMEMC_0: u32 = 0x008f_2ac0;
pub const REG_PFSP_EMEMD_0: u32 = 0x008f_2ac4;
pub const REG_PFSP_QUEUE_HEAD_0: u32 = 0x008f_2c00;
pub const REG_PFSP_QUEUE_TAIL_0: u32 = 0x008f_2c04;
pub const REG_PFSP_MSGQ_HEAD_0: u32 = 0x008f_2c80;
pub const REG_PFSP_MSGQ_TAIL_0: u32 = 0x008f_2c84;

/// `NV_PBUS_SW_FRTS_INSECURE_*` scratch registers (`0x1400 + 0x3d..0x3f * 4`).
pub const REG_PBUS_FRTS_INSECURE_LO: u32 = 0x0000_14f4;
pub const REG_PBUS_FRTS_INSECURE_HI: u32 = 0x0000_14f8;
pub const REG_PBUS_FRTS_INSECURE_CFG: u32 = 0x0000_14fc;

/// `NV_PBUS_SW_FRTS_INSECURE_CONFIG_MEDIA_TYPE_SYSMEM` (`1 << 16`).
pub const PBUS_FRTS_MEDIA_SYSMEM: u32 = 1u32 << 16;

/// `NV_PFALCON_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN` bit (`13:13`).
pub const FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT: u32 = 1u32 << 13;

/// `NV_PGSP_FALCON_RESET_PRIV_LEVEL_MASK` (`0x110000 + 0x3c4`), polled by Windows WDDM.
pub const REG_GSP_RESET_PLM: u32 = 0x0011_03c4;

/// Unlocked `NV_PFALCON_FALCON_RESET_PRIV_LEVEL_MASK` (`ALL_SOURCES_ENABLED | ALL_LEVELS_ENABLED`).
pub const FALCON_RESET_PLM_ALL_ENABLED: u32 = 0xffff_f0ff;

/// `NV_PRISCV_RISCV_CPUCTL_HALTED` bit (`4:4`).
pub const RISCV_CPUCTL_HALTED_BIT: u32 = 1u32 << 4;

/// PRI error mask/value when GSP PRIV target mask is still locked to FSP (`0xbadf41xx`).
pub const PRIV_ERR_TARGET_LOCKED_MASK: u32 = 0xffff_ff00;
pub const PRIV_ERR_TARGET_LOCKED: u32 = 0xbadf_4100;

/// GB202 `570.144` firmware paths under `/lib/firmware/`.
pub const FW_GB202_GSP_PATH: &str = "nvidia/gb202/gsp/gsp-570.144.bin";
pub const FW_GB202_BOOTLOADER_PATH: &str = "nvidia/gb202/gsp/bootloader-570.144.bin";
pub const FW_GB202_FMC_PATH: &str = "nvidia/gb202/gsp/fmc-570.144.bin";

/// ELF signature section name for GB202 in `gsp-570.144.bin`.
pub const GB202_GSP_SIG_SECTION: &str = ".fwsignature_gb20x";

// ---------------------------------------------------------------------------
// GB202 WPR2 / PMU / FRTS / COT Constants (OpenRM 570.144)
// ---------------------------------------------------------------------------

/// `kpmuReservedMemorySizeGet` on GB202 (`ALIGN_UP(0x800000 + 0x1000000 + 0x1000, 0x20000)`).
pub const GB202_PMU_RESERVED_SIZE: u32 = 0x0182_0000;

/// `frtsVidmemOffset` from end of FB (`ALIGN_UP(0x220000 + 0x1000 + 0x1820000, 0x200000)`).
pub const GB202_FRTS_VIDMEM_OFFSET: u64 = 0x01c0_0000;

/// FRTS region size (`1 MiB`).
pub const GB202_FRTS_SIZE: u32 = 0x0010_0000;

/// Non-WPR heap size (`0x220000` = 2.125 MiB on GB100/GB202, `ESTIMATED_RESERVE_FB`).
pub const GB202_NON_WPR_HEAP_SIZE: u64 = 0x0022_0000;

/// VGA workspace size (`128 KiB`).
pub const GB202_VGA_WORKSPACE_SIZE: u64 = 0x0002_0000;

/// GSP-RM baremetal WPR heap size for 32 GiB GB202 (`22 + 14 + 3 + 96 = 135 MiB`).
pub const GB202_GSP_FW_HEAP_SIZE: u64 = 135u64 << 20;

/// Blackwell `NVDM_PAYLOAD_COT` constants (ECDSA P-384, `cotPayloadVersion = 2`).
pub const GB202_COT_VERSION: u16 = 2;
pub const NVDM_PAYLOAD_COT_SIZE: usize = 860;
pub const GB202_FMC_HASH_SIZE: usize = 48;
pub const GB202_FMC_SIG_SIZE: usize = 96;
pub const GB202_FMC_PUBKEY_SIZE: usize = 97;

/// Maximum FSP EMEM channel 0 packet size (`1024` bytes).
pub const FSP_EMEM_MAX_PACKET_BYTES: usize = 1024;

/// MCTP + NVDM header values for single-packet COT send (`SOM=1, EOM=1, TYPE=0x7e, VID=0x10de, NVDM=0x14`).
pub const MCTP_HDR_SINGLE_PACKET: u32 = (1u32 << 31) | (1u32 << 30);
pub const NVDM_HDR_COT: u32 = (0x14u32 << 24) | (0x10deu32 << 8) | 0x7eu32;
pub const NVDM_TYPE_COT: u32 = 0x14;
pub const NVDM_TYPE_FSP_RESPONSE: u8 = 0x15;
pub const MCTP_MSG_TYPE_VENDOR_PCI: u8 = 0x7e;
pub const MCTP_VENDOR_ID_NV: u16 = 0x10de;

/// `GSP_DMA_TARGET_COHERENT_SYSTEM` (`1` in `gspifpub.h`).
pub const GSP_DMA_TARGET_COHERENT_SYSTEM: u32 = 1;

/// `sizeof(GSP_FMC_BOOT_PARAMS)` (`80` bytes).
pub const GSP_FMC_BOOT_PARAMS_SIZE: usize = 80;

/// Timeouts matching OpenRM `kern_fsp_gb202.c` / `kern_fsp.c` / `kernel_gsp_gh100.c`.
pub const FSP_BOOT_COMPLETE_TIMEOUT_US: u64 = 5_000_000;
pub const FSP_CMD_TIMEOUT_US: u64 = 4_000_000;
pub const GSP_TARGET_MASK_TIMEOUT_US: u64 = 5_000_000;
pub const GSP_LOCKDOWN_TIMEOUT_US: u64 = 5_000_000;
pub const GSP_HALT_TIMEOUT_US: u64 = 5_000_000;

// ---------------------------------------------------------------------------
// Checked little-endian helpers
// ---------------------------------------------------------------------------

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

fn wr_u16(buf: &mut [u8], off: usize, val: u16) -> Result<(), HwError> {
    let end = off.checked_add(2).ok_or(HwError::BufferTooSmall)?;
    buf.get_mut(off..end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn wr_u32(buf: &mut [u8], off: usize, val: u32) -> Result<(), HwError> {
    let end = off.checked_add(4).ok_or(HwError::BufferTooSmall)?;
    buf.get_mut(off..end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn wr_u64(buf: &mut [u8], off: usize, val: u64) -> Result<(), HwError> {
    let end = off.checked_add(8).ok_or(HwError::BufferTooSmall)?;
    buf.get_mut(off..end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&val.to_le_bytes());
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. ELF32 parser for `fmc-570.144.bin`
// ---------------------------------------------------------------------------

/// Parsed section offsets and sizes inside `nvidia/gb202/gsp/fmc-570.144.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FmcElfSections {
    pub image_off: u32,
    pub image_size: u32,
    pub hash_off: u32,
    pub hash_size: u32,
    pub sig_off: u32,
    pub sig_size: u32,
    pub pubkey_off: u32,
    pub pubkey_size: u32,
}

fn cstr_eq(table: &[u8], name_off: usize, target: &[u8]) -> bool {
    let Some(rest) = table.get(name_off..) else {
        return false;
    };
    if rest.len() <= target.len() {
        return false;
    }
    rest.get(..target.len()) == Some(target) && rest.get(target.len()) == Some(&0u8)
}

/// Parses ELF32 `nvidia/gb202/gsp/fmc-570.144.bin` and validates exact GB202
/// ECDSA P-384 section sizes (`hash == 48`, `signature == 96`, `publickey == 97`,
/// non-empty `image`).
pub fn parse_fmc_elf(buf: &[u8]) -> Result<FmcElfSections, HwError> {
    if buf.len() < 52 {
        return Err(HwError::BadProtocol);
    }
    if buf.get(0..4) != Some(&[0x7f, b'E', b'L', b'F'])
        || buf.get(4) != Some(&1u8) // ELFCLASS32
        || buf.get(5) != Some(&1u8) // ELFDATA2LSB
    {
        return Err(HwError::BadProtocol);
    }

    let shoff = rd_u32(buf, 32).ok_or(HwError::BadProtocol)? as usize;
    let shentsize = rd_u16(buf, 46).ok_or(HwError::BadProtocol)? as usize;
    let shnum = rd_u16(buf, 48).ok_or(HwError::BadProtocol)? as usize;
    let shstrndx = rd_u16(buf, 50).ok_or(HwError::BadProtocol)? as usize;

    if shentsize < 40 || shnum == 0 || shnum > 64 || shstrndx >= shnum {
        return Err(HwError::BadProtocol);
    }
    let sh_total = shentsize
        .checked_mul(shnum)
        .ok_or(HwError::BadProtocol)?;
    let sh_end = shoff.checked_add(sh_total).ok_or(HwError::BadProtocol)?;
    if sh_end > buf.len() {
        return Err(HwError::BadProtocol);
    }

    let str_hdr = shoff
        .checked_add(shstrndx.checked_mul(shentsize).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let shstr_off = rd_u32(buf, str_hdr.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)? as usize;
    let shstr_sz = rd_u32(buf, str_hdr.checked_add(20).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)? as usize;
    let shstr_end = shstr_off
        .checked_add(shstr_sz)
        .ok_or(HwError::BadProtocol)?;
    let shstr = buf.get(shstr_off..shstr_end).ok_or(HwError::BadProtocol)?;

    let mut image: Option<(u32, u32)> = None;
    let mut hash: Option<(u32, u32)> = None;
    let mut sig: Option<(u32, u32)> = None;
    let mut pubkey: Option<(u32, u32)> = None;

    for idx in 0..shnum {
        let hdr = shoff
            .checked_add(idx.checked_mul(shentsize).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        let name_off = rd_u32(buf, hdr).ok_or(HwError::BadProtocol)? as usize;
        let off = rd_u32(buf, hdr.checked_add(16).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        let sz = rd_u32(buf, hdr.checked_add(20).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        let sec_end = (off as usize)
            .checked_add(sz as usize)
            .ok_or(HwError::BadProtocol)?;
        if sec_end > buf.len() {
            return Err(HwError::BadProtocol);
        }

        if cstr_eq(shstr, name_off, b"image") {
            image = Some((off, sz));
        } else if cstr_eq(shstr, name_off, b"hash") {
            hash = Some((off, sz));
        } else if cstr_eq(shstr, name_off, b"signature") {
            sig = Some((off, sz));
        } else if cstr_eq(shstr, name_off, b"publickey") {
            pubkey = Some((off, sz));
        }
    }

    let (image_off, image_size) = image.ok_or(HwError::BadProtocol)?;
    let (hash_off, hash_size) = hash.ok_or(HwError::BadProtocol)?;
    let (sig_off, sig_size) = sig.ok_or(HwError::BadProtocol)?;
    let (pubkey_off, pubkey_size) = pubkey.ok_or(HwError::BadProtocol)?;

    if image_size == 0
        || (hash_size as usize) != GB202_FMC_HASH_SIZE
        || (sig_size as usize) != GB202_FMC_SIG_SIZE
        || (pubkey_size as usize) != GB202_FMC_PUBKEY_SIZE
    {
        return Err(HwError::BadProtocol);
    }

    Ok(FmcElfSections {
        image_off,
        image_size,
        hash_off,
        hash_size,
        sig_off,
        sig_size,
        pubkey_off,
        pubkey_size,
    })
}

// ---------------------------------------------------------------------------
// 2. Binary ABI Encoders (`GspFwWprMeta`, `GSP_FMC_BOOT_PARAMS`, `NVDM_PAYLOAD_COT`)
// ---------------------------------------------------------------------------

/// Encodes the 256-byte Hopper+/Blackwell `GspFwWprMeta` (`kgspCalculateFbLayout_GH100`).
///
/// Unlike GA102 (where CPU-RM pre-calculates every WPR2 FB offset), on GB202
/// GSP-FMC/ACR lays out WPR2 dynamically from these requested sizes and sysmem
/// DMA addresses.
pub fn encode_gb202_wpr_meta(
    sysmem: &WprSysmemAddrs,
    bl: &BootloaderOffsets,
    gsp_fw_heap_size: u64,
    crash_queue_dma: u64,
    crash_queue_size: u32,
    out: &mut [u8],
) -> Result<(), HwError> {
    if out.len() < WPR_META_SIZE {
        return Err(HwError::BufferTooSmall);
    }
    if sysmem.radix3_dma == 0
        || sysmem.radix3_size == 0
        || sysmem.bootloader_dma == 0
        || sysmem.bootloader_size == 0
        || sysmem.signature_dma == 0
        || sysmem.signature_size == 0
        || gsp_fw_heap_size < (88u64 << 20)
    {
        return Err(HwError::InvalidParam);
    }
    if u64::from(bl.code_off) >= sysmem.bootloader_size
        || u64::from(bl.data_off) >= sysmem.bootloader_size
        || u64::from(bl.manifest_off) >= sysmem.bootloader_size
    {
        return Err(HwError::InvalidParam);
    }

    let dst = out.get_mut(..WPR_META_SIZE).ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);

    wr_u64(dst, 0x00, GSP_FW_WPR_META_MAGIC)?;
    wr_u64(dst, 0x08, GSP_FW_WPR_META_REVISION)?;
    wr_u64(dst, 0x10, sysmem.radix3_dma)?;
    wr_u64(dst, 0x18, sysmem.radix3_size)?;
    wr_u64(dst, 0x20, sysmem.bootloader_dma)?;
    wr_u64(dst, 0x28, sysmem.bootloader_size)?;
    wr_u64(dst, 0x30, u64::from(bl.code_off))?;
    wr_u64(dst, 0x38, u64::from(bl.data_off))?;
    wr_u64(dst, 0x40, u64::from(bl.manifest_off))?;
    wr_u64(dst, 0x48, sysmem.signature_dma)?;
    wr_u64(dst, 0x50, sysmem.signature_size)?;
    // 0x58: gspFwRsvdStart = 0, 0x60: nonWprHeapOffset = 0 (filled by ACR)
    wr_u64(dst, 0x68, GB202_NON_WPR_HEAP_SIZE)?;
    // 0x70: gspFwWprStart = 0, 0x78: gspFwHeapOffset = 0
    wr_u64(dst, 0x80, gsp_fw_heap_size)?;
    // 0x88..0xa0: fw/bl/frts offsets = 0 (filled by ACR)
    wr_u64(dst, 0xa0, u64::from(GB202_FRTS_SIZE))?;
    // 0xa8: gspFwWprEnd = 0, 0xb0: fbSize = 0, 0xb8: vgaWorkspaceOffset = 0
    wr_u64(dst, 0xc0, GB202_VGA_WORKSPACE_SIZE)?;
    // 0xc8: bootCount = 0, 0xd0..0xe0: partition_rpc = 0
    if crash_queue_dma != 0 && crash_queue_size != 0 {
        wr_u64(dst, 0xe0, crash_queue_dma)?;
        wr_u32(dst, 0xe8, crash_queue_size)?;
    }
    // 0xf0: vf_part = 0, 0xf1: flags = 0
    wr_u32(dst, 0xf4, GB202_PMU_RESERVED_SIZE)?;
    wr_u64(dst, 0xf8, 0)?; // verified = 0
    Ok(())
}

/// Encodes `GSP_FMC_BOOT_PARAMS` (`80` bytes, `gspifpub.h`) into `out` (4 KiB page).
pub fn encode_gsp_fmc_boot_params(
    wpr_meta_dma: u64,
    libos_args_dma: u64,
    out: &mut [u8],
) -> Result<(), HwError> {
    if out.len() < GSP_FMC_BOOT_PARAMS_SIZE {
        return Err(HwError::BufferTooSmall);
    }
    if wpr_meta_dma == 0 || libos_args_dma == 0 {
        return Err(HwError::InvalidParam);
    }
    out.fill(0);
    // 0x00: initParams.regkeys = 0
    wr_u32(out, 0x08, GSP_DMA_TARGET_COHERENT_SYSTEM)?; // bootGspRmParams.target
    wr_u32(out, 0x0c, WPR_META_SIZE as u32)?;           // bootGspRmParams.gspRmDescSize
    wr_u64(out, 0x10, wpr_meta_dma)?;                   // bootGspRmParams.gspRmDescOffset
    wr_u64(out, 0x18, 0)?;                              // bootGspRmParams.wprCarveoutOffset
    wr_u32(out, 0x20, 0)?;                              // bootGspRmParams.wprCarveoutSize
    if let Some(slot) = out.get_mut(0x24) {
        *slot = 1;                                      // bootGspRmParams.bIsGspRmBoot = NV_TRUE
    }
    wr_u32(out, 0x28, GSP_DMA_TARGET_COHERENT_SYSTEM)?; // gspRmParams.target
    wr_u64(out, 0x30, libos_args_dma)?;                 // gspRmParams.bootArgsOffset
    Ok(())
}

/// Encodes `#pragma pack(1)` `NVDM_PAYLOAD_COT` (`860` bytes, version 2 ECDSA P-384).
#[allow(clippy::too_many_arguments)]
pub fn encode_nvdm_cot_payload(
    fmc_image_dma: u64,
    frts_sysmem_dma: u64,
    frts_sysmem_size: u32,
    frts_vidmem_offset: u64,
    frts_vidmem_size: u32,
    boot_args_dma: u64,
    hash: &[u8],
    pubkey: &[u8],
    sig: &[u8],
) -> Result<[u8; NVDM_PAYLOAD_COT_SIZE], HwError> {
    if fmc_image_dma == 0
        || boot_args_dma == 0
        || hash.len() != GB202_FMC_HASH_SIZE
        || pubkey.len() != GB202_FMC_PUBKEY_SIZE
        || sig.len() != GB202_FMC_SIG_SIZE
    {
        return Err(HwError::InvalidParam);
    }

    let mut out = [0u8; NVDM_PAYLOAD_COT_SIZE];
    wr_u16(&mut out, 0x00, GB202_COT_VERSION)?;
    wr_u16(&mut out, 0x02, NVDM_PAYLOAD_COT_SIZE as u16)?;
    wr_u64(&mut out, 0x04, fmc_image_dma)?;
    wr_u64(&mut out, 0x0c, frts_sysmem_dma)?;
    wr_u32(&mut out, 0x14, frts_sysmem_size)?;
    wr_u64(&mut out, 0x18, frts_vidmem_offset)?;
    wr_u32(&mut out, 0x20, frts_vidmem_size)?;
    out.get_mut(0x24..0x24 + GB202_FMC_HASH_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(hash);
    out.get_mut(0x54..0x54 + GB202_FMC_PUBKEY_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(pubkey);
    out.get_mut(0x1d4..0x1d4 + GB202_FMC_SIG_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(sig);
    wr_u64(&mut out, 0x354, boot_args_dma)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. FSP EMEM Channel-0 Transport & GB202 Chain-of-Trust Boot Sequence
// ---------------------------------------------------------------------------

fn fsp_config_ememc<M: Mmio>(mmio: &mut M, dword_off: u32, auto_inc_w: bool, auto_inc_r: bool) {
    let blk = (dword_off / 64) & 0xff;
    let offs = dword_off % 64;
    let mut reg = (offs << 2) | (blk << 8);
    if auto_inc_w {
        reg |= 1u32 << 24;
    }
    if auto_inc_r {
        reg |= 1u32 << 25;
    }
    mmio.write32(REG_PFSP_EMEMC_0, reg);
}

fn fsp_send_packet<M: Mmio, C: Clock>(
    mmio: &mut M,
    clk: &mut C,
    packet: &[u8],
) -> Result<(), HwError> {
    if packet.is_empty() || packet.len() > FSP_EMEM_MAX_PACKET_BYTES || (packet.len() & 3) != 0 {
        return Err(HwError::InvalidParam);
    }
    // Wait for FSP command queue empty (QUEUE_HEAD == QUEUE_TAIL).
    let start = clk.mono_us();
    loop {
        let head = mmio.read32(REG_PFSP_QUEUE_HEAD_0);
        let tail = mmio.read32(REG_PFSP_QUEUE_TAIL_0);
        if head == tail {
            break;
        }
        if clk.mono_us().saturating_sub(start) >= FSP_CMD_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(100);
    }

    fsp_config_ememc(mmio, 0, true, false);
    let words = packet.len() / 4;
    for i in 0..words {
        let w = rd_u32(packet, i.saturating_mul(4)).ok_or(HwError::BufferTooSmall)?;
        mmio.write32(REG_PFSP_EMEMD_0, w);
    }
    // Verify EMEM auto-increment progressed by exact dword count.
    let end_reg = mmio.read32(REG_PFSP_EMEMC_0);
    let end_dw = ((end_reg >> 2) & 0x3f).saturating_add(((end_reg >> 8) & 0xff).saturating_mul(64));
    if end_dw != words as u32 {
        return Err(HwError::BadProtocol);
    }
    // Write TAIL first, then HEAD=0 (writing HEAD interrupts FSP).
    let last_off = (packet.len() as u32).saturating_sub(4);
    mmio.write32(REG_PFSP_QUEUE_TAIL_0, last_off);
    mmio.write32(REG_PFSP_QUEUE_HEAD_0, 0);
    Ok(())
}

fn fsp_recv_and_check_response<M: Mmio, C: Clock>(
    mmio: &mut M,
    clk: &mut C,
    expected_cmd_nvdm: u32,
) -> Result<(), HwError> {
    let start = clk.mono_us();
    let (msgq_head, msgq_tail) = loop {
        let h = mmio.read32(REG_PFSP_MSGQ_HEAD_0);
        let t = mmio.read32(REG_PFSP_MSGQ_TAIL_0);
        if h != t {
            break (h, t);
        }
        if clk.mono_us().saturating_sub(start) >= FSP_CMD_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(200);
    };

    if msgq_tail < msgq_head {
        return Err(HwError::BadProtocol);
    }
    let pkt_bytes = msgq_tail
        .saturating_sub(msgq_head)
        .saturating_add(4) as usize;
    if !(20..=FSP_EMEM_MAX_PACKET_BYTES).contains(&pkt_bytes) || (pkt_bytes & 3) != 0 {
        // Ack queue even on malformed response so FSP isn't wedged.
        mmio.write32(REG_PFSP_MSGQ_TAIL_0, msgq_head);
        mmio.write32(REG_PFSP_MSGQ_HEAD_0, msgq_head);
        return Err(HwError::BadProtocol);
    }

    fsp_config_ememc(mmio, 0, false, true);
    let mut words = [0u32; 8];
    let nwords = pkt_bytes / 4;
    for i in 0..nwords {
        let w = mmio.read32(REG_PFSP_EMEMD_0);
        if let Some(slot) = words.get_mut(i) {
            *slot = w;
        }
    }
    // Ack by setting TAIL = HEAD.
    mmio.write32(REG_PFSP_MSGQ_TAIL_0, msgq_head);
    mmio.write32(REG_PFSP_MSGQ_HEAD_0, msgq_head);

    let nvdm_hdr = words[1];
    let msg_type = (nvdm_hdr & 0x7f) as u8;
    let vendor_id = ((nvdm_hdr >> 8) & 0xffff) as u16;
    let nvdm_type = ((nvdm_hdr >> 24) & 0xff) as u8;
    let cmd_type = words[3];
    let err_code = words[4];

    if msg_type != MCTP_MSG_TYPE_VENDOR_PCI
        || vendor_id != MCTP_VENDOR_ID_NV
        || nvdm_type != NVDM_TYPE_FSP_RESPONSE
    {
        return Err(HwError::BadProtocol);
    }
    if cmd_type != expected_cmd_nvdm || err_code != 0 {
        return Err(HwError::GspStatus(err_code));
    }
    Ok(())
}

/// Executes the full GB202 FSP Chain-of-Trust -> GSP-FMC boot sequence up to
/// GSP RISC-V lockdown release and `FALCON_OS` programming.
///
/// Precondition: pre-boot RPCs (`fn72`, `fn73`) have already been queued and
/// `wpr_meta`, `fmc_boot_params`, `libos_args`, `gsp_args`, `fmc_image`,
/// `frts_sysmem`, `bootloader`, `signature`, and `radix3` are staged in DMA.
#[allow(clippy::too_many_arguments)]
pub fn fsp_boot_gsp_fmc<M: Mmio, C: Clock>(
    mmio: &mut M,
    clk: &mut C,
    fmc_image_dma: u64,
    frts_sysmem_dma: u64,
    frts_sysmem_size: u32,
    boot_args_dma: u64,
    bl_app_version: u32,
    hash: &[u8],
    pubkey: &[u8],
    sig: &[u8],
) -> Result<(), HwError> {
    // 1. Poll NV_THERM_I2CS_SCRATCH (0x00ad00bc) == 0xff (kfspWaitForSecureBoot_GB202).
    let start = clk.mono_us();
    loop {
        if mmio.read32(REG_GB202_THERM_I2CS_SCRATCH) == GB202_FSP_BOOT_COMPLETE_OK {
            break;
        }
        if clk.mono_us().saturating_sub(start) >= FSP_BOOT_COMPLETE_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(1_000);
    }

    // 2. Program NV_PBUS_SW_FRTS_INSECURE_* if sysmem FRTS buffer is supplied.
    if frts_sysmem_dma != 0 && frts_sysmem_size != 0 {
        mmio.write32(REG_PBUS_FRTS_INSECURE_LO, frts_sysmem_dma as u32);
        mmio.write32(REG_PBUS_FRTS_INSECURE_HI, (frts_sysmem_dma >> 32) as u32);
        let cfg = PBUS_FRTS_MEDIA_SYSMEM | ((frts_sysmem_size >> 12) & 0xffff);
        mmio.write32(REG_PBUS_FRTS_INSECURE_CFG, cfg);
    }

    // 3. Build single-packet MCTP(4B) + NVDM(4B) + NVDM_PAYLOAD_COT(860B) = 868B.
    let cot = encode_nvdm_cot_payload(
        fmc_image_dma,
        frts_sysmem_dma,
        frts_sysmem_size,
        GB202_FRTS_VIDMEM_OFFSET,
        GB202_FRTS_SIZE,
        boot_args_dma,
        hash,
        pubkey,
        sig,
    )?;
    let mut pkt = [0u8; 8 + NVDM_PAYLOAD_COT_SIZE];
    wr_u32(&mut pkt, 0, MCTP_HDR_SINGLE_PACKET)?;
    wr_u32(&mut pkt, 4, NVDM_HDR_COT)?;
    pkt.get_mut(8..8 + NVDM_PAYLOAD_COT_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&cot);

    // 4. Send COT packet to FSP and verify FSP_OK response.
    fsp_send_packet(mmio, clk, &pkt)?;
    fsp_recv_and_check_response(mmio, clk, NVDM_TYPE_COT)?;

    // 5. Wait for GSP PRIV target mask release (kfspWaitForGspTargetMaskReleased_GH100).
    let start_tm = clk.mono_us();
    loop {
        let hwcfg2 = mmio.read32(REG_GSP_HWCFG2);
        if hwcfg2 != 0 && (hwcfg2 & PRIV_ERR_TARGET_LOCKED_MASK) != PRIV_ERR_TARGET_LOCKED {
            break;
        }
        if clk.mono_us().saturating_sub(start_tm) >= GSP_TARGET_MASK_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(500);
    }

    // 6. Wait for RISCV_BR_PRIV_LOCKDOWN == UNLOCK (bit 13 == 0) or FMC error in MAILBOX0.
    // Ignore MAILBOX0/1 if it still holds the initial boot_args_dma before FMC clears it.
    let boot_lo = boot_args_dma as u32;
    let boot_hi = (boot_args_dma >> 32) as u32;
    let start_ld = clk.mono_us();
    loop {
        let mb0 = mmio.read32(REG_GSP_MAILBOX0);
        if mb0 != 0 {
            let mb1 = mmio.read32(REG_GSP_MAILBOX1);
            if mb0 != boot_lo || mb1 != boot_hi {
                return Err(HwError::GspStatus(mb0));
            }
        }
        let hwcfg2 = mmio.read32(REG_GSP_HWCFG2);
        if (hwcfg2 & FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT) == 0 {
            break;
        }
        if clk.mono_us().saturating_sub(start_ld) >= GSP_LOCKDOWN_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(500);
    }

    // Re-check MAILBOX0 after lockdown release.
    let mb0 = mmio.read32(REG_GSP_MAILBOX0);
    if mb0 != 0 {
        let mb1 = mmio.read32(REG_GSP_MAILBOX1);
        if mb0 != boot_lo || mb1 != boot_hi {
            return Err(HwError::GspStatus(mb0));
        }
    }

    // 7. Program FALCON_OS and confirm GSP RISC-V core is active.
    mmio.write32(REG_GSP_FALCON_OS, bl_app_version);
    let cpuctl = mmio.read32(REG_GSP_RISCV_CPUCTL);
    if (cpuctl & RISCV_CPUCTL_ACTIVE_STAT) == 0 {
        return Err(HwError::Timeout);
    }
    Ok(())
}

/// Programs Hopper/Blackwell `NV_PGC6_SCI_SYS_TIMER_OFFSET_0/1` (`tmrSetCurrentTime_GH100`)
/// and returns `sys_timer_offset_ns` for `GspSystemInfo` (`fn 72`).
pub fn seed_gb202_sys_timer<M: Mmio>(mmio: &mut M, wall_time_ns: u64) -> u64 {
    let mut sec_hi2 = mmio.read32(REG_PGC6_SCI_SEC_TIMER_TIME_1);
    if is_pri_error(sec_hi2) {
        return 0;
    }
    let mut sec_lo = 0u32;
    let mut sec_hi = 0u32;
    for _ in 0..8 {
        sec_hi = sec_hi2;
        sec_lo = mmio.read32(REG_PGC6_SCI_SEC_TIMER_TIME_0);
        sec_hi2 = mmio.read32(REG_PGC6_SCI_SEC_TIMER_TIME_1);
        if sec_hi == sec_hi2 {
            break;
        }
    }
    if is_pri_error(sec_lo) || is_pri_error(sec_hi) {
        return 0;
    }
    let sec_ns = (u64::from(sec_hi) << 32) | u64::from(sec_lo);
    if wall_time_ns <= sec_ns {
        return 0;
    }
    let offset_ns = wall_time_ns.saturating_sub(sec_ns);
    mmio.write32(REG_PGC6_SCI_SYS_TIMER_OFFSET_1, (offset_ns >> 32) as u32);
    mmio.write32(
        REG_PGC6_SCI_SYS_TIMER_OFFSET_0,
        (offset_ns as u32) | PGC6_SCI_SYS_TIMER_OFFSET_0_TRIGGER,
    );
    offset_ns
}

/// Clears `NV_PBUS_SW_FRTS_INSECURE_*` scratch registers (`kfspFrtsSysmemLocationClear_GH100`).
pub fn fsp_clear_frts_sysmem<M: Mmio>(mmio: &mut M) {
    mmio.write32(REG_PBUS_FRTS_INSECURE_CFG, 0);
    mmio.write32(REG_PBUS_FRTS_INSECURE_HI, 0);
    mmio.write32(REG_PBUS_FRTS_INSECURE_LO, 0);
}

/// Waits for GB202 GSP RISC-V core to halt (`kgspTeardown_GH100`) and verifies
/// ACR tore down WPR2 (`WPR2_ADDR_HI == 0`).
pub fn gb202_wait_gsp_halt<M: Mmio, C: Clock>(mmio: &mut M, clk: &mut C) -> Result<(), HwError> {
    use crate::ga102::{REG_WPR2_ADDR_HI, WPR2_ADDR_VAL_MASK, WPR2_ADDR_VAL_SHIFT};

    let start = clk.mono_us();
    loop {
        let cpuctl = mmio.read32(REG_GSP_RISCV_CPUCTL);
        if (cpuctl & RISCV_CPUCTL_HALTED_BIT) != 0 {
            let wpr2_hi = mmio.read32(REG_WPR2_ADDR_HI);
            if ((wpr2_hi >> WPR2_ADDR_VAL_SHIFT) & WPR2_ADDR_VAL_MASK) == 0 {
                return Ok(());
            }
        }
        if clk.mono_us().saturating_sub(start) >= GSP_HALT_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(1_000);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::ga102::REG_GSP_HWCFG2;

    #[test]
    fn gb202_cot_and_fmc_boot_params_exact_abi_layout() {
        let mut fmc_args = [0u8; 4096];
        encode_gsp_fmc_boot_params(0x1122_3344_5566_7000, 0x8899_aabb_ccdd_e000, &mut fmc_args)
            .unwrap();
        assert_eq!(rd_u32(&fmc_args, 0x08), Some(1));
        assert_eq!(rd_u32(&fmc_args, 0x0c), Some(256));
        assert_eq!(
            u64::from_le_bytes(fmc_args[0x10..0x18].try_into().unwrap()),
            0x1122_3344_5566_7000
        );
        assert_eq!(fmc_args[0x24], 1);
        assert_eq!(rd_u32(&fmc_args, 0x28), Some(1));
        assert_eq!(
            u64::from_le_bytes(fmc_args[0x30..0x38].try_into().unwrap()),
            0x8899_aabb_ccdd_e000
        );

        let hash = [0x11u8; GB202_FMC_HASH_SIZE];
        let pk = [0x22u8; GB202_FMC_PUBKEY_SIZE];
        let sig = [0x33u8; GB202_FMC_SIG_SIZE];
        let cot = encode_nvdm_cot_payload(
            0x1000_0000,
            0x2000_0000,
            0x10_0000,
            GB202_FRTS_VIDMEM_OFFSET,
            GB202_FRTS_SIZE,
            0x3000_0000,
            &hash,
            &pk,
            &sig,
        )
        .unwrap();
        assert_eq!(cot.len(), 860);
        assert_eq!(rd_u16(&cot, 0x00), Some(2));
        assert_eq!(rd_u16(&cot, 0x02), Some(860));
        assert_eq!(
            u64::from_le_bytes(cot[0x04..0x0c].try_into().unwrap()),
            0x1000_0000
        );
        assert_eq!(
            u64::from_le_bytes(cot[0x354..0x35c].try_into().unwrap()),
            0x3000_0000
        );
        assert_eq!(&cot[0x24..0x54], &hash);
        assert_eq!(&cot[0x54..0x54 + 97], &pk);
        assert_eq!(cot[0x54 + 97], 0);
        assert_eq!(&cot[0x1d4..0x1d4 + 96], &sig);
        assert_eq!(cot[0x1d4 + 96], 0);

        let mut meta = [0u8; 256];
        encode_gb202_wpr_meta(
            &WprSysmemAddrs {
                radix3_dma: 0x1000,
                radix3_size: 0x03c9_9000,
                bootloader_dma: 0x2000,
                bootloader_size: 0x31000,
                signature_dma: 0x3000,
                signature_size: 0x1000,
            },
            &BootloaderOffsets {
                code_off: 0xa00,
                data_off: 0xb200,
                manifest_off: 0,
            },
            GB202_GSP_FW_HEAP_SIZE,
            0x4000,
            0x1000,
            &mut meta,
        )
        .unwrap();
        assert_eq!(
            u64::from_le_bytes(meta[0x00..0x08].try_into().unwrap()),
            GSP_FW_WPR_META_MAGIC
        );
        assert_eq!(
            u64::from_le_bytes(meta[0x68..0x70].try_into().unwrap()),
            GB202_NON_WPR_HEAP_SIZE
        );
        assert_eq!(
            u64::from_le_bytes(meta[0xe0..0xe8].try_into().unwrap()),
            0x4000
        );
        assert_eq!(rd_u32(&meta, 0xe8), Some(0x1000));
        assert_eq!(rd_u32(&meta, 0xf4), Some(GB202_PMU_RESERVED_SIZE));
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::match_same_arms)]
    fn fsp_cot_boot_mock_mmio_succeeds_and_halts() {
        use core::cell::Cell;

        struct MockGb202 {
            emem_dw: Cell<u32>,
            emem_written: u32,
            msgq_head: u32,
            msgq_tail: u32,
            resp_idx: Cell<usize>,
            target_polls: Cell<u32>,
            lockdown_polls: Cell<u32>,
            falcon_os: u32,
            halted: bool,
        }
        impl Mmio for MockGb202 {
            fn read32(&self, off: u32) -> u32 {
                match off {
                    REG_GB202_THERM_I2CS_SCRATCH => GB202_FSP_BOOT_COMPLETE_OK,
                    REG_PFSP_QUEUE_HEAD_0 | REG_PFSP_QUEUE_TAIL_0 => 0,
                    REG_PFSP_EMEMC_0 => {
                        let dw = self.emem_dw.get();
                        ((dw % 64) << 2) | ((dw / 64) << 8)
                    }
                    REG_PFSP_MSGQ_HEAD_0 => self.msgq_head,
                    REG_PFSP_MSGQ_TAIL_0 => self.msgq_tail,
                    REG_PFSP_EMEMD_0 => {
                        let resp = [
                            MCTP_HDR_SINGLE_PACKET,
                            (u32::from(NVDM_TYPE_FSP_RESPONSE) << 24) | (0x10de << 8) | 0x7e,
                            1,
                            NVDM_TYPE_COT,
                            0,
                        ];
                        let idx = self.resp_idx.get();
                        self.resp_idx.set(idx + 1);
                        resp.get(idx).copied().unwrap_or(0)
                    }
                    REG_GSP_HWCFG2 => {
                        let tp = self.target_polls.get();
                        if tp == 0 {
                            self.target_polls.set(1);
                            PRIV_ERR_TARGET_LOCKED
                        } else if self.lockdown_polls.get() == 0 {
                            self.lockdown_polls.set(1);
                            FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT | 0x1
                        } else {
                            0x1
                        }
                    }
                    REG_GSP_MAILBOX0 => 0,
                    REG_GSP_RISCV_CPUCTL => {
                        if self.halted {
                            RISCV_CPUCTL_HALTED_BIT
                        } else {
                            RISCV_CPUCTL_ACTIVE_STAT
                        }
                    }
                    _ => 0,
                }
            }
            fn write32(&mut self, off: u32, val: u32) {
                match off {
                    REG_PFSP_EMEMC_0 => {
                        let dw = ((val >> 2) & 0x3f) + (((val >> 8) & 0xff) * 64);
                        self.emem_dw.set(dw);
                        self.resp_idx.set(0);
                    }
                    REG_PFSP_EMEMD_0 => {
                        self.emem_dw.set(self.emem_dw.get() + 1);
                        self.emem_written += 1;
                    }
                    REG_PFSP_QUEUE_HEAD_0 => {
                        // FSP posts 20-byte response (head=0, tail=16).
                        self.msgq_head = 0;
                        self.msgq_tail = 16;
                    }
                    REG_PFSP_MSGQ_TAIL_0 => {
                        self.msgq_tail = val;
                    }
                    REG_GSP_FALCON_OS => self.falcon_os = val,
                    _ => {}
                }
            }
        }
        struct MockClk(u64);
        impl Clock for MockClk {
            fn wall_time_ns(&self) -> u64 { 1_000_000 }
            fn mono_us(&self) -> u64 { self.0 }
            fn delay_us(&mut self, us: u64) { self.0 += us; }
        }

        let mut m = MockGb202 {
            emem_dw: Cell::new(0),
            emem_written: 0,
            msgq_head: 0,
            msgq_tail: 0,
            resp_idx: Cell::new(0),
            target_polls: Cell::new(0),
            lockdown_polls: Cell::new(0),
            falcon_os: 0,
            halted: false,
        };
        let mut c = MockClk(0);
        let hash = [0x11u8; GB202_FMC_HASH_SIZE];
        let pk = [0x22u8; GB202_FMC_PUBKEY_SIZE];
        let sig = [0x33u8; GB202_FMC_SIG_SIZE];
        fsp_boot_gsp_fmc(
            &mut m,
            &mut c,
            0x1000_0000,
            0x2000_0000,
            GB202_FRTS_SIZE,
            0x3000_0000,
            1,
            &hash,
            &pk,
            &sig,
        )
        .unwrap();
        assert_eq!(m.emem_written, ((8 + NVDM_PAYLOAD_COT_SIZE) / 4) as u32);
        assert_eq!(m.falcon_os, 1);

        m.halted = true;
        gb202_wait_gsp_halt(&mut m, &mut c).unwrap();
    }
}
