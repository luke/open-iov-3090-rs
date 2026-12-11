//! Blackwell SoC GB10 / GB20B (NVIDIA DGX Spark, `10de:2e12`, `580.178.04`,
//! `0FB` coherent unified sysmem) hardware constants, `"FGB1"` boot-bundle
//! parser, `GspFwWprMeta` / `GSP_FMC_BOOT_PARAMS` / `LIBOS3` / `GSP_ARGUMENTS_CACHED`
//! / `GspSystemInfo` (936 B) / `PACKED_REGISTRY_TABLE` encoders, SEC2 EMEM
//! Chain-of-Trust v2 (`NVDM_PAYLOAD_COT`) boot sequence, and natural RISC-V halt
//! teardown.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero panics, zero heap.
//! All register addresses and struct offsets verified against OpenRM `580.178.04`
//! (`kernel_sec2_gb20b.c`, `kernel_gsp_gb10b.c`, `gsp_static_config.h`,
//! `published/blackwell/gb20b/dev_sec_pri.h`) and live DGX Spark (`000f:01:00.0`)
//! silicon (`NV_PMC_BOOT_0 = 0x1bb000a1`, `NV_PMC_BOOT_42 = 0x1bba1000`).

#![allow(missing_docs, clippy::as_conversions, clippy::cast_possible_truncation)]

use crate::ga102::{
    GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REVISION, REG_GSP_FALCON_OS, REG_GSP_HWCFG2,
    REG_GSP_MAILBOX0, REG_GSP_MAILBOX1, REG_GSP_RISCV_CPUCTL, RISCV_CPUCTL_ACTIVE_STAT,
    is_pri_error,
};
use crate::gb202::{
    FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT, GSP_DMA_TARGET_COHERENT_SYSTEM,
    GSP_FMC_BOOT_PARAMS_SIZE, GSP_HALT_TIMEOUT_US, GSP_LOCKDOWN_TIMEOUT_US,
    GSP_TARGET_MASK_TIMEOUT_US, MCTP_MSG_TYPE_VENDOR_PCI, MCTP_VENDOR_ID_NV, NVDM_HDR_COT,
    NVDM_PAYLOAD_COT_SIZE, NVDM_TYPE_FSP_RESPONSE, PRIV_ERR_TARGET_LOCKED,
    PRIV_ERR_TARGET_LOCKED_MASK, RISCV_CPUCTL_HALTED_BIT,
};
use crate::traits::{Clock, HwError, Mmio};
use crate::wpr::{
    BootloaderOffsets, GSP_ARGS_PAGE_SIZE, GspSystemInfoParams, LIBOS_ID_LOGINIT, LIBOS_ID_LOGINTR,
    LIBOS_ID_LOGKRNL, LIBOS_ID_LOGMNOC, LIBOS_ID_LOGRM, LIBOS_ID_RMARGS, LIBOS_KIND_CONTIGUOUS,
    LIBOS_LOC_SYSMEM, LIBOS_LOG_BUFFER_SIZE, WPR_META_SIZE, WprSysmemAddrs,
};

// ---------------------------------------------------------------------------
// GB20B (DGX Spark GB10) Identity & BAR0 Register Map
// ---------------------------------------------------------------------------

/// NVIDIA PCI device ID for DGX Spark GB10 (`GB20B`).
pub const PCI_DEVICE_GB20B: u16 = 0x2e12;

/// GB20B 10-bit `(arch << 4) | impl` code (`0x1bb`).
pub const GB20B_ARCH_IMPL: u32 = 0x1bb;

/// Canonical GB20B A1 `NV_PMC_BOOT_0` (`0x1bb0_00a1`).
pub const GB20B_PMC_BOOT_0: u32 = 0x1bb0_00a1;

/// Canonical GB20B A1 `NV_PMC_BOOT_42` (`0x1bba_1000`).
pub const GB20B_PMC_BOOT_42: u32 = 0x1bba_1000;

/// GB20B BAR0 size (`64 MiB`; `0FB` SoC exposes only BAR0).
pub const GB20B_BAR0_SIZE: u32 = 0x0400_0000;

/// GB20B PCI config-space BAR0 mirror base (`NV_XTL_EP_PCFG_GPU`, `0x0009_2000`).
pub const GB20B_PCI_CONFIG_MIRROR_BASE: u32 = 0x0009_2000;

/// GB20B SEC2 EMEM channel 0 (`SEC2_EMEM_CHANNEL_RM`) control/data/queue registers.
pub const REG_PSEC_MAILBOX0: u32 = 0x0084_0040;
pub const REG_PSEC_MAILBOX1: u32 = 0x0084_0044;
pub const REG_PSEC_EMEMC_0: u32 = 0x0084_0ac0;
pub const REG_PSEC_EMEMD_0: u32 = 0x0084_0ac4;
pub const REG_PSEC_QUEUE_HEAD_0: u32 = 0x0084_0c00;
pub const REG_PSEC_QUEUE_TAIL_0: u32 = 0x0084_0c04;
pub const REG_PSEC_MSGQ_HEAD_0: u32 = 0x0084_0c80;
pub const REG_PSEC_MSGQ_TAIL_0: u32 = 0x0084_0c84;

/// `NV_PFB_FBHUB_PCIE_FLUSH_SYSMEM_ADDR` (`LO` / `HI`) programmed with valid
/// coherent sysmem before kicking SEC2 COT v2 on GB20B.
pub const REG_GB20B_PCIE_FLUSH_SYSMEM_LO: u32 = 0x008a_1d58;
pub const REG_GB20B_PCIE_FLUSH_SYSMEM_HI: u32 = 0x008a_1d5c;

/// GB20B `580.178.04` firmware paths under `/lib/firmware/`.
pub const FW_GB20B_GSP_PATH: &str = "nvidia/580.178.04/gsp_ga10x.bin";
pub const FW_GB20B_BUNDLE_PATH: &str = "nvidia/580.178.04/gb20b_boot_bundle.bin";

/// ELF signature section name for GB20B in `580.178.04/gsp_ga10x.bin`.
pub const GB20B_GSP_SIG_SECTION: &str = ".fwsignature_gb20y";

/// `"FGB1"` magic for extracted GB20B boot bundles (`extract_gb20b_bundle.py`).
pub const GB20B_BUNDLE_MAGIC: u32 = 0x3142_4746;

/// Size of the `"FGB1"` boot-bundle header (`8 * u32 = 32` bytes).
pub const GB20B_BUNDLE_HDR_SIZE: usize = 32;

/// GB20B RSA-3072 COT authentication blob sizes (`hash=48`, `sig=384`, `pkey=384`).
pub const GB20B_COT_HASH_SIZE: usize = 48;
pub const GB20B_COT_SIG_SIZE: usize = 384;
pub const GB20B_COT_PKEY_SIZE: usize = 384;

/// GB20B `NVDM_PAYLOAD_COT` version (`2`).
pub const GB20B_COT_VERSION: u16 = 2;

/// Maximum SEC2 EMEM channel 0 packet size (`1024` bytes).
pub const SEC2_EMEM_MAX_PACKET_BYTES: usize = 1024;

/// MCTP header for a single-packet SEC2 EMEM transfer (`SOM=1, EOM=1, ver=1`).
pub const SEC2_MCTP_SINGLE_PACKET: u32 = (1u32 << 31) | (1u32 << 30) | 1u32;

/// `GSP_DMA_TARGET_NONCOHERENT_SYSTEM` (`2` in `gspifpub.h`, stock 580 GB20B `gspRmParams.target`).
pub const GSP_DMA_TARGET_NONCOHERENT_SYSTEM: u32 = 2;

/// Stock `580.178.04` GB20B `0FB` WPR2 GSP heap size (`133 MiB`).
pub const GB20B_GSP_FW_HEAP_SIZE: u64 = 0x0850_0000;

/// Stock `580.178.04` GB20B IOVA-contiguous sysmem heap size (`512 MiB`).
pub const GB20B_SYSMEM_HEAP_SIZE: u64 = 512u64 << 20;

/// Serialized size of `580.178.04` `GspSystemInfo` (`fn 72`, `936` bytes).
pub const GB20B_GSP_SYSTEM_INFO_SIZE: usize = 936;

/// Additional LIBOS3 task log IDs required by `580.178.04` GB20B.
pub const LIBOS_ID_LOGDBG: u64 = 0x0000_4c4f_4744_4247;
pub const LIBOS_ID_LOGROOT: u64 = 0x004c_4f47_524f_4f54;

/// Size of `LOGROOT` (`4 KiB`).
pub const LIBOS_LOGROOT_SIZE: u64 = 0x1000;

/// SEC2 command/response timeout (`5 s`).
pub const SEC2_CMD_TIMEOUT_US: u64 = 5_000_000;

// ---------------------------------------------------------------------------
// Checked little-endian helpers
// ---------------------------------------------------------------------------

fn rd_u32(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let arr: [u8; 4] = buf.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn wr_u8(buf: &mut [u8], off: usize, val: u8) -> Result<(), HwError> {
    let slot = buf.get_mut(off).ok_or(HwError::BufferTooSmall)?;
    *slot = val;
    Ok(())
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
// 1. `"FGB1"` Boot-Bundle Parser
// ---------------------------------------------------------------------------

/// Validated byte offsets and metadata parsed from `gb20b_boot_bundle.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gb20bBundleInfo {
    pub version: u32,
    pub hash_off: u32,
    pub sig_off: u32,
    pub pkey_off: u32,
    pub fmc_off: u32,
    pub fmc_size: u32,
    pub boot_off: u32,
    pub boot_size: u32,
    pub boot_code_off: u32,
    pub boot_data_off: u32,
    pub boot_manifest_off: u32,
    pub boot_app_ver: u32,
}

/// Parses and bounds-checks a `"FGB1"` GB20B boot bundle (`gb20b_boot_bundle.bin`).
pub fn parse_gb20b_bundle(buf: &[u8]) -> Result<Gb20bBundleInfo, HwError> {
    let meta_size = GB20B_BUNDLE_HDR_SIZE
        .checked_add(GB20B_COT_HASH_SIZE)
        .and_then(|v| v.checked_add(GB20B_COT_SIG_SIZE))
        .and_then(|v| v.checked_add(GB20B_COT_PKEY_SIZE))
        .ok_or(HwError::BadProtocol)?;
    if buf.len() < meta_size {
        return Err(HwError::BadProtocol);
    }

    let magic = rd_u32(buf, 0).ok_or(HwError::BadProtocol)?;
    let version = rd_u32(buf, 4).ok_or(HwError::BadProtocol)?;
    let fmc_size = rd_u32(buf, 8).ok_or(HwError::BadProtocol)?;
    let boot_size = rd_u32(buf, 12).ok_or(HwError::BadProtocol)?;
    let boot_code_off = rd_u32(buf, 16).ok_or(HwError::BadProtocol)?;
    let boot_data_off = rd_u32(buf, 20).ok_or(HwError::BadProtocol)?;
    let boot_manifest_off = rd_u32(buf, 24).ok_or(HwError::BadProtocol)?;
    let boot_app_ver = rd_u32(buf, 28).ok_or(HwError::BadProtocol)?;

    if magic != GB20B_BUNDLE_MAGIC || (version != 1 && version != 2) {
        return Err(HwError::BadProtocol);
    }
    if fmc_size == 0 || boot_size == 0 {
        return Err(HwError::BadProtocol);
    }
    if boot_code_off >= boot_size || boot_data_off >= boot_size || boot_manifest_off >= boot_size {
        return Err(HwError::BadProtocol);
    }

    let hash_off = GB20B_BUNDLE_HDR_SIZE;
    let sig_off = hash_off + GB20B_COT_HASH_SIZE;
    let pkey_off = sig_off.checked_add(GB20B_COT_SIG_SIZE).ok_or(HwError::InvalidParam)?;
    let fmc_off = meta_size;
    let boot_off = fmc_off
        .checked_add(fmc_size as usize)
        .ok_or(HwError::BadProtocol)?;
    let total = boot_off
        .checked_add(boot_size as usize)
        .ok_or(HwError::BadProtocol)?;
    if total > buf.len() {
        return Err(HwError::BadProtocol);
    }

    Ok(Gb20bBundleInfo {
        version,
        hash_off: hash_off as u32,
        sig_off: sig_off as u32,
        pkey_off: pkey_off as u32,
        fmc_off: fmc_off as u32,
        fmc_size,
        boot_off: boot_off as u32,
        boot_size,
        boot_code_off,
        boot_data_off,
        boot_manifest_off,
        boot_app_ver,
    })
}

// ---------------------------------------------------------------------------
// 2. Binary ABI Encoders (580.178.04 GB20B `0FB` Unified Sysmem)
// ---------------------------------------------------------------------------

/// Encodes the 256-byte GB20B `0FB` `GspFwWprMeta` (`kgspPopulateWprMeta_GB10B`).
///
/// Zeroes `nonWprHeapSize`, `frtsSize`, `vgaWorkspaceSize`, and `pmuReservedSize`,
/// letting SEC2/ACR carve WPR2 dynamically in coherent unified sysmem.
pub fn encode_gb20b_wpr_meta(
    sysmem: &WprSysmemAddrs,
    bl: &BootloaderOffsets,
    gsp_fw_heap_size: u64,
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
    // 0x58..0x7f: zeroed (ACR populates offsets; nonWprHeapSize = 0 on 0FB)
    wr_u64(dst, 0x80, gsp_fw_heap_size)?;
    // 0x88..0xff: zeroed (frtsSize = 0, fbSize = 0, vgaWorkspaceSize = 0, pmuReservedSize = 0)
    Ok(())
}

/// Encodes `GSP_FMC_BOOT_PARAMS` (`80` bytes) for GB20B (`0FB` `580.178.04`).
///
/// Matches live GB20B silicon: `bootGspRmParams.target = COHERENT_SYSTEM (1)`,
/// `gspRmParams.target = NONCOHERENT_SYSTEM (2)`, `bIsGspRmBoot = 1`.
pub fn encode_gb20b_fmc_boot_params(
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
    wr_u32(out, 0x08, GSP_DMA_TARGET_COHERENT_SYSTEM)?;
    wr_u32(out, 0x0c, WPR_META_SIZE as u32)?;
    wr_u64(out, 0x10, wpr_meta_dma)?;
    wr_u8(out, 0x24, 1)?;
    wr_u32(out, 0x28, GSP_DMA_TARGET_NONCOHERENT_SYSTEM)?;
    wr_u64(out, 0x30, libos_args_dma)?;
    Ok(())
}

/// Encodes the 8-entry LIBOS3 `LibosMemoryRegionInitArgument` table required by
/// `580.178.04` GB20B (`LOGINIT`, `LOGINTR`, `LOGRM`, `LOGMNOC`, `LOGDBG`,
/// `LOGROOT`, `LOGKRNL`, `RMARGS`) + zero terminator.
#[allow(clippy::too_many_arguments)]
pub fn encode_gb20b_libos_args(
    loginit_dma: u64,
    logintr_dma: u64,
    logrm_dma: u64,
    logmnoc_dma: u64,
    logdbg_dma: u64,
    logroot_dma: u64,
    logkrnl_dma: u64,
    gsp_args_dma: u64,
    out: &mut [u8],
) -> Result<(), HwError> {
    if out.len() < 9 * 32 {
        return Err(HwError::BufferTooSmall);
    }
    if loginit_dma == 0
        || logintr_dma == 0
        || logrm_dma == 0
        || logmnoc_dma == 0
        || logdbg_dma == 0
        || logroot_dma == 0
        || logkrnl_dma == 0
        || gsp_args_dma == 0
    {
        return Err(HwError::InvalidParam);
    }
    out.fill(0);

    let entries: [(u64, u64, u64); 8] = [
        (LIBOS_ID_LOGINIT, loginit_dma, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGINTR, logintr_dma, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGRM, logrm_dma, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGMNOC, logmnoc_dma, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGDBG, logdbg_dma, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGROOT, logroot_dma, LIBOS_LOGROOT_SIZE),
        (LIBOS_ID_LOGKRNL, logkrnl_dma, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_RMARGS, gsp_args_dma, GSP_ARGS_PAGE_SIZE),
    ];

    for (idx, (id8, pa, size)) in entries.iter().enumerate() {
        let off = idx.saturating_mul(32);
        wr_u64(out, off, *id8)?;
        wr_u64(out, off.checked_add(8).ok_or(HwError::InvalidParam)?, *pa)?;
        wr_u64(out, off.checked_add(16).ok_or(HwError::InvalidParam)?, *size)?;
        wr_u8(out, off.checked_add(24).ok_or(HwError::InvalidParam)?, LIBOS_KIND_CONTIGUOUS)?;
        wr_u8(out, off.checked_add(25).ok_or(HwError::InvalidParam)?, LIBOS_LOC_SYSMEM)?;
    }
    Ok(())
}

/// Encodes `580.178.04` `GSP_ARGUMENTS_CACHED` (88 bytes) including `bDmemStack = 1`
/// and the `0FB` IOVA-contiguous sysmem heap descriptor (`+72 pa`, `+80 size`).
pub fn encode_gb20b_gsp_args(
    queue_pt_dma: u64,
    sysheap_dma: u64,
    sysheap_size: u64,
    out: &mut [u8],
) -> Result<(), HwError> {
    if out.len() < 88 {
        return Err(HwError::BufferTooSmall);
    }
    if queue_pt_dma == 0 || sysheap_dma == 0 || sysheap_size == 0 {
        return Err(HwError::InvalidParam);
    }
    crate::wpr::encode_gsp_args(queue_pt_dma, out)?;
    // 72..87: 580.178.04 sysmemHeapArgs (IOVA-contiguous 0FB sysmem heap)
    wr_u64(out, 72, sysheap_dma)?;
    wr_u64(out, 80, sysheap_size)?;
    Ok(())
}

/// `OOR_ARCH_AARCH64` (`3` in `g_gpu_nvoc.h`).
pub const OOR_ARCH_AARCH64: u8 = 3;

/// Encodes the 936-byte `580.178.04` `GspSystemInfo` (`fn 72`) for GB20B (`0FB`).
pub fn encode_gb20b_system_info(
    params: &GspSystemInfoParams,
    sys_timer_offset_ns: u64,
    out: &mut [u8],
) -> Result<usize, HwError> {
    if out.len() < GB20B_GSP_SYSTEM_INFO_SIZE {
        return Err(HwError::BufferTooSmall);
    }
    let base_slice = out
        .get_mut(..crate::wpr::GSP_SYSTEM_INFO_SIZE)
        .ok_or(HwError::BufferTooSmall)?;
    crate::wpr::encode_gsp_system_info_ex(
        params,
        GB20B_PCI_CONFIG_MIRROR_BASE,
        sys_timer_offset_ns,
        base_slice,
    )?;
    if let Some(tail) = out.get_mut(crate::wpr::GSP_SYSTEM_INFO_SIZE..GB20B_GSP_SYSTEM_INFO_SIZE) {
        tail.fill(0);
    }
    // GB20B (aarch64, 580.178.04) overrides:
    //   +104: oorArch = OOR_ARCH_AARCH64 (3)
    //   +126: b64bBar0Supported = 1
    //   +908: bPreserveVideoMemoryAllocations = 1
    //   +920: hostPageSize = 4096
    //   +931: bWindowChannelAlwaysMapped = 1
    wr_u8(out, 104, OOR_ARCH_AARCH64)?;
    wr_u8(out, 126, 1)?;
    wr_u8(out, 908, 1)?;
    wr_u64(out, 920, params.host_page_size)?;
    wr_u8(out, 931, 1)?;
    Ok(GB20B_GSP_SYSTEM_INFO_SIZE)
}

/// Stock `580.178.04` GB20B `SET_REGISTRY` (`fn 73`) table (37 entries).
const GB20B_REGISTRY_ENTRIES: [(&[u8], u32); 37] = [
    (b"GrdmaPciTopoCheckOverride\0", 0),
    (b"CreateImexChannel0\0", 0),
    (b"ImexChannelCount\0", 2048),
    (b"DmaRemapPeerMmio\0", 1),
    (b"OpenRmEnableUnsupportedGpus\0", 1),
    (b"EnableDbgBreakpoint\0", 0),
    (b"RmNvlinkBandwidthLinkCount\0", 0),
    (b"EnableGpuFirmwareLogs\0", 2),
    (b"EnableGpuFirmware\0", 18),
    (b"EnableResizableBar\0", 0),
    (b"EnablePCIERelaxedOrderingMode\0", 0),
    (b"RegisterPCIDriver\0", 1),
    (b"DynamicPowerManagementVideoMemoryThreshold\0", 200),
    (b"DynamicPowerManagement\0", 3),
    (b"S0ixPowerManagementVideoMemoryThreshold\0", 256),
    (b"EnableS0ixPowerManagement\0", 0),
    (b"PreserveVideoMemoryAllocations\0", 1),
    (b"RmProfilingAdminOnly\0", 1),
    (b"NvLinkDisable\0", 0),
    (b"EnableUserNUMAManagement\0", 1),
    (b"EnableStreamMemOPs\0", 0),
    (b"IgnoreMMIOCheck\0", 0),
    (b"VMallocHeapMaxSize\0", 0),
    (b"KMallocHeapMaxSize\0", 0),
    (b"MemoryPoolSize\0", 0),
    (b"EnablePCIeGen3\0", 0),
    (b"EnableMSI\0", 1),
    (b"UsePageAttributeTable\0", 0xffff_ffff),
    (b"InitializeSystemMemoryAllocations\0", 1),
    (b"DeviceFileMode\0", 0x1b6),
    (b"DeviceFileGID\0", 0),
    (b"DeviceFileUID\0", 0),
    (b"ModifyDeviceFiles\0", 1),
    (b"RmLogonRC\0", 1),
    (b"ResmanDebugLevel\0", 0xffff_ffff),
    (b"RMForcePcieConfigSave\0", 1),
    (b"RMSecBusResetEnable\0", 1),
];

/// Encodes the `580.178.04` GB20B `PACKED_REGISTRY_TABLE` (`fn 73`) into `out`,
/// returning the exact byte length.
pub fn encode_gb20b_registry(out: &mut [u8]) -> Result<usize, HwError> {
    let n = GB20B_REGISTRY_ENTRIES.len();
    let mut total = 8usize.saturating_add(n.saturating_mul(16));
    for (name, _) in &GB20B_REGISTRY_ENTRIES {
        total = total.saturating_add(name.len());
    }
    if out.len() < total {
        return Err(HwError::BufferTooSmall);
    }
    let dst = out.get_mut(..total).ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);
    wr_u32(dst, 0, total as u32)?;
    wr_u32(dst, 4, n as u32)?;

    let mut name_off = 8usize.saturating_add(n.saturating_mul(16));
    for (idx, (name, val)) in GB20B_REGISTRY_ENTRIES.iter().enumerate() {
        let eoff = 8usize.saturating_add(idx.saturating_mul(16));
        wr_u32(dst, eoff, name_off as u32)?;
        wr_u8(dst, eoff.checked_add(4).ok_or(HwError::InvalidParam)?, 1)?; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        wr_u32(dst, eoff.checked_add(8).ok_or(HwError::InvalidParam)?, *val)?;
        wr_u32(dst, eoff.checked_add(12).ok_or(HwError::InvalidParam)?, 4)?;
        let end = name_off.checked_add(name.len()).ok_or(HwError::BufferTooSmall)?;
        dst.get_mut(name_off..end)
            .ok_or(HwError::BufferTooSmall)?
            .copy_from_slice(name);
        name_off = end;
    }
    Ok(total)
}

/// Encodes `#pragma pack(1)` `NVDM_PAYLOAD_COT` (`860` bytes, version 2 RSA-3072)
/// for GB20B SEC2 EMEM boot (`frtsSysmemSize = 0`, `frtsVidmemSize = 0`).
pub fn encode_gb20b_cot_payload(
    fmc_image_dma: u64,
    boot_args_dma: u64,
    hash: &[u8],
    pubkey: &[u8],
    sig: &[u8],
) -> Result<[u8; NVDM_PAYLOAD_COT_SIZE], HwError> {
    if fmc_image_dma == 0
        || boot_args_dma == 0
        || hash.len() != GB20B_COT_HASH_SIZE
        || pubkey.len() != GB20B_COT_PKEY_SIZE
        || sig.len() != GB20B_COT_SIG_SIZE
    {
        return Err(HwError::InvalidParam);
    }

    let mut out = [0u8; NVDM_PAYLOAD_COT_SIZE];
    wr_u16(&mut out, 0x00, GB20B_COT_VERSION)?;
    wr_u16(&mut out, 0x02, NVDM_PAYLOAD_COT_SIZE as u16)?;
    wr_u64(&mut out, 0x04, fmc_image_dma)?;
    // 0x0c..0x23: frtsSysmemOffset/Size & frtsVidmemOffset/Size = 0 on GB20B
    out.get_mut(0x24..0x24 + GB20B_COT_HASH_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(hash);
    out.get_mut(0x54..0x54 + GB20B_COT_PKEY_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(pubkey);
    out.get_mut(0x1d4..0x1d4 + GB20B_COT_SIG_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(sig);
    wr_u64(&mut out, 0x354, boot_args_dma)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. SEC2 EMEM Channel-0 Transport & GB20B Boot / Teardown Sequence
// ---------------------------------------------------------------------------

fn sec2_send_packet<M: Mmio, C: Clock>(
    mmio: &mut M,
    clk: &mut C,
    packet: &[u8],
) -> Result<(), HwError> {
    if packet.is_empty() || packet.len() > SEC2_EMEM_MAX_PACKET_BYTES || (packet.len() & 3) != 0 {
        return Err(HwError::InvalidParam);
    }
    let start = clk.mono_us();
    loop {
        let head = mmio.read32(REG_PSEC_QUEUE_HEAD_0);
        let tail = mmio.read32(REG_PSEC_QUEUE_TAIL_0);
        if head == tail {
            break;
        }
        if clk.mono_us().saturating_sub(start) >= SEC2_CMD_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(500);
    }

    // EMEMC(0): offset=0, blk=0, AINCW=1 (BIT(24)), AINCR=0.
    mmio.write32(REG_PSEC_EMEMC_0, 1u32 << 24);
    let words = packet.len() / 4;
    for i in 0..words {
        let w = rd_u32(packet, i.saturating_mul(4)).ok_or(HwError::BufferTooSmall)?;
        mmio.write32(REG_PSEC_EMEMD_0, w);
    }
    // Write TAIL first, then HEAD=0 (writing HEAD interrupts SEC2).
    let last_off = (packet.len() as u32).saturating_sub(4);
    mmio.write32(REG_PSEC_QUEUE_TAIL_0, last_off);
    mmio.write32(REG_PSEC_QUEUE_HEAD_0, 0);
    Ok(())
}

fn sec2_recv_and_check_response<M: Mmio, C: Clock>(
    mmio: &mut M,
    clk: &mut C,
) -> Result<(), HwError> {
    let start = clk.mono_us();
    let (msgq_head, msgq_tail) = loop {
        let h = mmio.read32(REG_PSEC_MSGQ_HEAD_0);
        let t = mmio.read32(REG_PSEC_MSGQ_TAIL_0);
        if h != t {
            break (h, t);
        }
        if clk.mono_us().saturating_sub(start) >= SEC2_CMD_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(500);
    };

    if msgq_tail < msgq_head {
        mmio.write32(REG_PSEC_MSGQ_TAIL_0, msgq_head);
        mmio.write32(REG_PSEC_MSGQ_HEAD_0, msgq_head);
        return Err(HwError::BadProtocol);
    }
    let pkt_bytes = msgq_tail
        .saturating_sub(msgq_head)
        .saturating_add(4) as usize;
    if !(20..=SEC2_EMEM_MAX_PACKET_BYTES).contains(&pkt_bytes) || (pkt_bytes & 3) != 0 {
        mmio.write32(REG_PSEC_MSGQ_TAIL_0, msgq_head);
        mmio.write32(REG_PSEC_MSGQ_HEAD_0, msgq_head);
        return Err(HwError::BadProtocol);
    }

    // EMEMC(0): offset=0, blk=0, AINCR=1 (BIT(25)).
    mmio.write32(REG_PSEC_EMEMC_0, 1u32 << 25);
    let mut words = [0u32; 8];
    let nwords = pkt_bytes / 4;
    for i in 0..nwords {
        let w = mmio.read32(REG_PSEC_EMEMD_0);
        if let Some(slot) = words.get_mut(i) {
            *slot = w;
        }
    }
    // Ack by setting TAIL = HEAD.
    mmio.write32(REG_PSEC_MSGQ_TAIL_0, msgq_head);
    mmio.write32(REG_PSEC_MSGQ_HEAD_0, msgq_head);

    let nvdm_hdr = words[1];
    let msg_type = (nvdm_hdr & 0x7f) as u8;
    let vendor_id = ((nvdm_hdr >> 8) & 0xffff) as u16;
    let nvdm_type = ((nvdm_hdr >> 24) & 0xff) as u8;
    let err_code = words[4];

    if msg_type != MCTP_MSG_TYPE_VENDOR_PCI
        || vendor_id != MCTP_VENDOR_ID_NV
        || nvdm_type != NVDM_TYPE_FSP_RESPONSE
    {
        return Err(HwError::BadProtocol);
    }
    if err_code != 0 {
        return Err(HwError::GspStatus(err_code));
    }
    Ok(())
}

/// Executes the GB20B (`0FB`) SEC2 EMEM COT v2 -> GSP-FMC boot sequence up to
/// RISC-V lockdown release, `FALCON_OS` programming, and `ACTIVE_STAT` verification.
///
/// Precondition: pre-boot RPCs (`fn72`, `fn73`) have already been queued in the
/// host command queue and all DMA buffers (`fmc`, `boot`, `fmc_args`, `wpr_meta`,
/// `libos_args`, `gsp_args`, `sysheap`, `radix3`, `signature`, 7 log buffers) are staged.
#[allow(clippy::too_many_arguments)]
pub fn sec2_boot_gsp_fmc<M: Mmio, C: Clock>(
    mmio: &mut M,
    clk: &mut C,
    fmc_image_dma: u64,
    boot_args_dma: u64,
    bl_app_version: u32,
    hash: &[u8],
    pubkey: &[u8],
    sig: &[u8],
) -> Result<(), HwError> {
    // 1. Program NV_PFB_FBHUB_PCIE_FLUSH_SYSMEM_ADDR with coherent sysmem before boot.
    mmio.write32(
        REG_GB20B_PCIE_FLUSH_SYSMEM_HI,
        ((boot_args_dma >> 32) as u32) & 0x000f_ffff,
    );
    mmio.write32(REG_GB20B_PCIE_FLUSH_SYSMEM_LO, boot_args_dma as u32);

    // 2. Build & send single-packet 868-byte MCTP+NVDM COT v2 message to SEC2 EMEM.
    let cot = encode_gb20b_cot_payload(fmc_image_dma, boot_args_dma, hash, pubkey, sig)?;
    let mut pkt = [0u8; 8 + NVDM_PAYLOAD_COT_SIZE];
    wr_u32(&mut pkt, 0, SEC2_MCTP_SINGLE_PACKET)?;
    wr_u32(&mut pkt, 4, NVDM_HDR_COT)?;
    pkt.get_mut(8..8 + NVDM_PAYLOAD_COT_SIZE)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&cot);

    sec2_send_packet(mmio, clk, &pkt)?;
    sec2_recv_and_check_response(mmio, clk)?;

    // 3. Wait for GSP target mask release (HWCFG2 != 0 && != 0xbadf41xx).
    let start = clk.mono_us();
    loop {
        let reg = mmio.read32(REG_GSP_HWCFG2);
        if reg != 0 && (reg & PRIV_ERR_TARGET_LOCKED_MASK) != PRIV_ERR_TARGET_LOCKED {
            break;
        }
        if clk.mono_us().saturating_sub(start) >= GSP_TARGET_MASK_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(500);
    }

    // 4. Wait for RISC-V PRIV lockdown release (HWCFG2 bit 13 == 0) or FMC error in MAILBOX0.
    let start = clk.mono_us();
    let m0 = loop {
        let reg = mmio.read32(REG_GSP_HWCFG2);
        let mb0 = mmio.read32(REG_GSP_MAILBOX0);
        if (reg & PRIV_ERR_TARGET_LOCKED_MASK) != PRIV_ERR_TARGET_LOCKED
            && (mb0 & PRIV_ERR_TARGET_LOCKED_MASK) != PRIV_ERR_TARGET_LOCKED
            && ((reg & FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT) == 0 || mb0 != 0)
        {
            break mb0;
        }
        if clk.mono_us().saturating_sub(start) >= GSP_LOCKDOWN_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(500);
    };
    if m0 != 0 {
        let _m1 = mmio.read32(REG_GSP_MAILBOX1);
        return Err(HwError::GspStatus(m0));
    }

    // 5. Program FALCON_OS and confirm GSP RISC-V is active.
    mmio.write32(REG_GSP_FALCON_OS, bl_app_version);
    let cpuctl = mmio.read32(REG_GSP_RISCV_CPUCTL);
    if (cpuctl & RISCV_CPUCTL_ACTIVE_STAT) == 0 {
        return Err(HwError::BadProtocol);
    }
    Ok(())
}

/// Clean GB20B (`0FB`) teardown (`kgspTeardown_GH100`): wait for GSP RISC-V to
/// halt naturally after `UNLOADING_GUEST_DRIVER` (fn 47) so GSP-FMC/ACR tears
/// down WPR2 cleanly without asserting a manual falcon reset.
///
/// Requires a valid (non-PRI-error) MMIO read with `RISCV_CPUCTL_HALTED` (bit 4)
/// asserted and `RISCV_CPUCTL_ACTIVE_STAT` (bit 7) clear (matching OpenRM
/// `kflcnWaitForHaltRiscv_GA102`), so failed MMIO (`0xffffffff` / `0xbadfxxxx`)
/// or transient `ACTIVE==0, HALTED==0` never falsely release live DMA staging.
pub fn teardown_gb20b<M: Mmio, C: Clock>(mmio: &mut M, clk: &mut C) -> Result<(), HwError> {
    let start = clk.mono_us();
    loop {
        let cpuctl = mmio.read32(REG_GSP_RISCV_CPUCTL);
        if !is_pri_error(cpuctl)
            && (cpuctl & RISCV_CPUCTL_HALTED_BIT) != 0
            && (cpuctl & RISCV_CPUCTL_ACTIVE_STAT) == 0
        {
            return Ok(());
        }
        if clk.mono_us().saturating_sub(start) >= GSP_HALT_TIMEOUT_US {
            return Err(HwError::Timeout);
        }
        clk.delay_us(1_000);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::match_same_arms
)]
mod tests {
    use core::cell::Cell;

    use super::*;

    struct MockClock(u64);
    impl Clock for MockClock {
        fn mono_us(&self) -> u64 {
            self.0
        }
        fn delay_us(&mut self, us: u64) {
            self.0 = self.0.saturating_add(us);
        }
        fn wall_time_ns(&self) -> u64 {
            self.0.saturating_mul(1000)
        }
    }

    struct MockSec2Mmio {
        ememc: u32,
        emem_writes: [u32; 256],
        emem_write_cnt: usize,
        q_head: u32,
        q_tail: u32,
        msgq_head: u32,
        msgq_tail: u32,
        resp_words: [u32; 5],
        resp_idx: Cell<usize>,
        hwcfg2_polls: Cell<u32>,
        cpuctl: u32,
        flush_lo: u32,
        flush_hi: u32,
        falcon_os: u32,
    }

    impl MockSec2Mmio {
        fn new() -> Self {
            Self {
                ememc: 0,
                emem_writes: [0u32; 256],
                emem_write_cnt: 0,
                q_head: 0,
                q_tail: 0,
                msgq_head: 0,
                msgq_tail: 0,
                resp_words: [0xc000_0000, 0x1510_de7e, 0, 0x14, 0],
                resp_idx: Cell::new(0),
                hwcfg2_polls: Cell::new(0),
                cpuctl: RISCV_CPUCTL_ACTIVE_STAT,
                flush_lo: 0,
                flush_hi: 0,
                falcon_os: 0,
            }
        }
    }

    impl Mmio for MockSec2Mmio {
        fn read32(&self, off: u32) -> u32 {
            match off {
                REG_PSEC_QUEUE_HEAD_0 => self.q_head,
                REG_PSEC_QUEUE_TAIL_0 => self.q_tail,
                REG_PSEC_MSGQ_HEAD_0 => self.msgq_head,
                REG_PSEC_MSGQ_TAIL_0 => self.msgq_tail,
                REG_PSEC_EMEMD_0 => {
                    let idx = self.resp_idx.get();
                    let w = self.resp_words.get(idx).copied().unwrap_or(0);
                    self.resp_idx.set(idx.saturating_add(1));
                    w
                }
                REG_GSP_HWCFG2 => {
                    let p = self.hwcfg2_polls.get().saturating_add(1);
                    self.hwcfg2_polls.set(p);
                    if p == 1 {
                        0xbadf_4100
                    } else if p == 2 {
                        0x8187_a7f7 // lockdown bit 13 still set
                    } else {
                        0x8187_87f7 // lockdown released
                    }
                }
                REG_GSP_MAILBOX0 | REG_GSP_MAILBOX1 => 0,
                REG_GSP_RISCV_CPUCTL => self.cpuctl,
                _ => 0,
            }
        }

        fn write32(&mut self, off: u32, val: u32) {
            match off {
                REG_GB20B_PCIE_FLUSH_SYSMEM_LO => self.flush_lo = val,
                REG_GB20B_PCIE_FLUSH_SYSMEM_HI => self.flush_hi = val,
                REG_PSEC_EMEMC_0 => {
                    self.ememc = val;
                    if (val & (1u32 << 25)) != 0 {
                        self.resp_idx.set(0);
                    }
                }
                REG_PSEC_EMEMD_0 => {
                    if let Some(slot) = self.emem_writes.get_mut(self.emem_write_cnt) {
                        *slot = val;
                    }
                    self.emem_write_cnt = self.emem_write_cnt.saturating_add(1);
                }
                REG_PSEC_QUEUE_TAIL_0 => self.q_tail = val,
                REG_PSEC_QUEUE_HEAD_0 => {
                    self.q_head = val;
                    // SEC2 consumes packet and queues 20-byte response (tail = head + 16).
                    self.q_tail = self.q_head;
                    self.msgq_head = 0;
                    self.msgq_tail = 16;
                }
                REG_PSEC_MSGQ_HEAD_0 => self.msgq_head = val,
                REG_PSEC_MSGQ_TAIL_0 => self.msgq_tail = val,
                REG_GSP_FALCON_OS => self.falcon_os = val,
                _ => {}
            }
        }
    }

    #[test]
    fn gb20b_bundle_and_abi_encoders_match_580_layout() {
        let mut bundle = [0u8; 32 + 48 + 384 + 384 + 64 + 128];
        wr_u32(&mut bundle, 0, GB20B_BUNDLE_MAGIC).unwrap();
        wr_u32(&mut bundle, 4, 2).unwrap();
        wr_u32(&mut bundle, 8, 64).unwrap();
        wr_u32(&mut bundle, 12, 128).unwrap();
        wr_u32(&mut bundle, 16, 0x10).unwrap();
        wr_u32(&mut bundle, 20, 0x40).unwrap();
        wr_u32(&mut bundle, 24, 0x60).unwrap();
        wr_u32(&mut bundle, 28, 7).unwrap();

        let info = parse_gb20b_bundle(&bundle).unwrap();
        assert_eq!(info.fmc_size, 64);
        assert_eq!(info.boot_size, 128);
        assert_eq!(info.boot_app_ver, 7);
        assert_eq!(info.fmc_off, (32 + 48 + 384 + 384) as u32);
        assert_eq!(info.boot_off, (32 + 48 + 384 + 384 + 64) as u32);

        let mut wpr = [0u8; WPR_META_SIZE];
        encode_gb20b_wpr_meta(
            &WprSysmemAddrs {
                radix3_dma: 0x1000_0000,
                radix3_size: 0x478_3000,
                bootloader_dma: 0x2000_0000,
                bootloader_size: 0x34000,
                signature_dma: 0x3000_0000,
                signature_size: 0x1000,
            },
            &BootloaderOffsets {
                code_off: 0x1000,
                data_off: 0x2000,
                manifest_off: 0x3000,
            },
            GB20B_GSP_FW_HEAP_SIZE,
            &mut wpr,
        )
        .unwrap();
        assert_eq!(
            u64::from_le_bytes(wpr[0x80..0x88].try_into().unwrap()),
            GB20B_GSP_FW_HEAP_SIZE
        );
        assert_eq!(u64::from_le_bytes(wpr[0x68..0x70].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(wpr[0xa0..0xa8].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(wpr[0xf4..0xf8].try_into().unwrap()), 0);

        let mut fmc_params = [0u8; GSP_FMC_BOOT_PARAMS_SIZE];
        encode_gb20b_fmc_boot_params(0x4000_0000, 0x5000_0000, &mut fmc_params).unwrap();
        assert_eq!(u32::from_le_bytes(fmc_params[0x08..0x0c].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(fmc_params[0x28..0x2c].try_into().unwrap()), 2);
        assert_eq!(fmc_params[0x24], 1);

        let mut gsp_args = [0u8; 4096];
        encode_gb20b_gsp_args(0x6000_0000, 0x8000_0000, GB20B_SYSMEM_HEAP_SIZE, &mut gsp_args)
            .unwrap();
        assert_eq!(
            u64::from_le_bytes(gsp_args[72..80].try_into().unwrap()),
            0x8000_0000
        );
        assert_eq!(
            u64::from_le_bytes(gsp_args[80..88].try_into().unwrap()),
            GB20B_SYSMEM_HEAP_SIZE
        );

        let mut reg_buf = [0u8; 2048];
        let reg_len = encode_gb20b_registry(&mut reg_buf).unwrap();
        assert!(reg_len > 8 + 37 * 16);
        assert_eq!(u32::from_le_bytes(reg_buf[0..4].try_into().unwrap()) as usize, reg_len);
        assert_eq!(u32::from_le_bytes(reg_buf[4..8].try_into().unwrap()), 37);

        let mut sysinfo = [0u8; GB20B_GSP_SYSTEM_INFO_SIZE];
        let si_len = encode_gb20b_system_info(
            &GspSystemInfoParams {
                gpu_phys_addr: 0x2400_0000,
                gpu_phys_fb_addr: 0,
                gpu_phys_inst_addr: 0,
                nv_domain_bus_device_func: (0x000fu64 << 32) | (0x01u64 << 8),
                max_user_va: 0x0001_0000_0000_0000,
                pci_device_id: (0x2e12u32 << 16) | 0x10de,
                pci_sub_device_id: (0x21ecu32 << 16) | 0x10de,
                pci_revision_id: 0xa1,
                cl_pdb_properties: 0,
                b_gpu_behind_bridge: 1,
                b_flr_supported: 1,
                chipset_l1ss_enable: 0,
                b_upstream_l0s_unsupported: 0,
                b_upstream_l1_unsupported: 0,
                upstream_address_valid: 0,
                fhb_bus_info: [0u8; 10],
                chipset_id_info: [0u8; 10],
                b_is_primary: 1,
                pcie_config_reg_link_cap: 0,
                host_page_size: 4096,
            },
            0x1234,
            &mut sysinfo,
        )
        .unwrap();
        assert_eq!(si_len, 936);
        assert_eq!(sysinfo[104], OOR_ARCH_AARCH64);
        assert_eq!(sysinfo[126], 1);
        assert_eq!(sysinfo[908], 1);
        assert_eq!(u64::from_le_bytes(sysinfo[920..928].try_into().unwrap()), 4096);
        assert_eq!(sysinfo[931], 1);
    }

    #[test]
    fn sec2_cot_v2_boot_and_teardown_succeed_on_mock_mmio() {
        let mut mmio = MockSec2Mmio::new();
        let mut clk = MockClock(0);
        let hash = [0x11u8; GB20B_COT_HASH_SIZE];
        let pkey = [0x22u8; GB20B_COT_PKEY_SIZE];
        let sig = [0x33u8; GB20B_COT_SIG_SIZE];

        sec2_boot_gsp_fmc(
            &mut mmio,
            &mut clk,
            0x0001_2345_0000,
            0x0002_3456_0000,
            0x99,
            &hash,
            &pkey,
            &sig,
        )
        .unwrap();

        assert_eq!(mmio.flush_lo, 0x3456_0000);
        assert_eq!(mmio.flush_hi, 0x0000_0002);
        assert_eq!(mmio.emem_write_cnt, (8 + NVDM_PAYLOAD_COT_SIZE) / 4);
        assert_eq!(mmio.emem_writes[0], SEC2_MCTP_SINGLE_PACKET);
        assert_eq!(mmio.emem_writes[1], NVDM_HDR_COT);
        assert_eq!(mmio.falcon_os, 0x99);
        assert_eq!(mmio.msgq_head, mmio.msgq_tail);

        // Failed MMIO (0xffffffff) and unhalted inactive (0) MUST NOT satisfy teardown!
        mmio.cpuctl = 0xffff_ffff;
        assert_eq!(teardown_gb20b(&mut mmio, &mut clk), Err(HwError::Timeout));
        mmio.cpuctl = 0;
        assert_eq!(teardown_gb20b(&mut mmio, &mut clk), Err(HwError::Timeout));
        // Teardown succeeds once GSP RISC-V asserts HALTED with ACTIVE clear.
        mmio.cpuctl = 0x0000_0410;
        teardown_gb20b(&mut mmio, &mut clk).unwrap();
    }
}
