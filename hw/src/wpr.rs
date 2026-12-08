//! Exact GA102 (`570.144`) binary ABI encoders for `GspFwWprMeta` (256 B),
//! `LibosMemoryRegionInitArgument` (4 KiB), `GspArgumentsCached` (4 KiB),
//! `GspSystemInfo` (fn 72, 928 B), and `PACKED_REGISTRY_TABLE` (fn 73, 1344 B).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero panics, zero heap.

use crate::ga102::{
    GSP_FW_WPR_META_FLAG_CLOCK_BOOST, GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REVISION, WprLayout,
};
use crate::traits::HwError;

// ---------------------------------------------------------------------------
// ABI sizes & constants
// ---------------------------------------------------------------------------

/// Exact serialized byte size of `GspFwWprMeta` (`256` bytes).
pub const WPR_META_SIZE: usize = 256;

/// Exact serialized byte size of `GspSystemInfo` (`fn 72`, `928` bytes).
pub const GSP_SYSTEM_INFO_SIZE: usize = 928;

/// Exact serialized byte size of the default `570.144` `SET_REGISTRY` (`fn 73`)
/// payload (`1344` bytes = `8` hdr + `36 * 16` entries + `760` NUL-terminated names).
pub const DEFAULT_REGISTRY_SIZE: usize = 1344;

/// Size of each LibOS log buffer (`LOGINIT` / `LOGRM`: 64 KiB = 16 pages).
pub const LIBOS_LOG_BUFFER_SIZE: u64 = 0x10000;

/// Size of the `GSP_ARGUMENTS_CACHED` page (`4 KiB`).
pub const GSP_ARGS_PAGE_SIZE: u64 = 0x1000;

/// Total PTE count in the 129-page GSP message queue (`1` PT page + `64` cmd + `64` stat).
pub const GSP_QUEUE_PTE_COUNT: u32 = 129;

/// Byte offset of the host->GSP command queue inside the 129-page queue region.
pub const GSP_QUEUE_CMD_OFFSET: u64 = 0x1000;

/// Byte offset of the GSP->host status queue inside the 129-page queue region.
pub const GSP_QUEUE_STAT_OFFSET: u64 = 0x41000;

/// LibOS argument ID `"LOGINIT"` packed big-endian into `u64`.
pub const LIBOS_ID_LOGINIT: u64 = 0x004c_4f47_494e_4954;

/// LibOS3 argument ID `"LOGINTR"` packed big-endian into `u64`.
pub const LIBOS_ID_LOGINTR: u64 = 0x004c_4f47_494e_5452;

/// LibOS argument ID `"LOGRM"` packed big-endian into `u64`.
pub const LIBOS_ID_LOGRM: u64 = 0x0000_004c_4f47_524d;

/// LibOS3 argument ID `"LOGMNOC"` packed big-endian into `u64`.
pub const LIBOS_ID_LOGMNOC: u64 = 0x004c_4f47_4d4e_4f43;

/// LibOS3 argument ID `"LOGKRNL"` packed big-endian into `u64`.
pub const LIBOS_ID_LOGKRNL: u64 = 0x004c_4f47_4b52_4e4c;

/// LibOS argument ID `"RMARGS"` packed big-endian into `u64`.
pub const LIBOS_ID_RMARGS: u64 = 0x0000_524d_4152_4753;

/// `LIBOS_MEMORY_REGION_CONTIGUOUS` (`1`).
pub const LIBOS_KIND_CONTIGUOUS: u8 = 1;

/// `LIBOS_MEMORY_REGION_LOC_SYSMEM` (`1`).
pub const LIBOS_LOC_SYSMEM: u8 = 1;

/// PCI config-space BAR0 mirror base (`NV_PCFG`, `0x88000`).
pub const PCI_CONFIG_MIRROR_BASE: u32 = 0x0008_8000;

/// PCI config-space BAR0 mirror size (`4 KiB`).
pub const PCI_CONFIG_MIRROR_SIZE: u32 = 0x0000_1000;

// ---------------------------------------------------------------------------
// Checked little-endian writers
// ---------------------------------------------------------------------------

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

fn wr_u8(buf: &mut [u8], off: usize, val: u8) -> Result<(), HwError> {
    let slot = buf.get_mut(off).ok_or(HwError::BufferTooSmall)?;
    *slot = val;
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. `GspFwWprMeta` (exact 256-byte 570.144 ABI)
// ---------------------------------------------------------------------------

/// Sysmem DMA addresses staged by the host for `Booter Load`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WprSysmemAddrs {
    /// DMA address of the Radix3 L0 root page for `.fwimage`.
    pub radix3_dma: u64,
    /// Size of `.fwimage` in bytes.
    pub radix3_size: u64,
    /// Contiguous DMA address of the RISC-V FMC bootloader image.
    pub bootloader_dma: u64,
    /// Size of the FMC bootloader image in bytes.
    pub bootloader_size: u64,
    /// DMA address of the 4 KiB `.fwsignature_ga10x` page.
    pub signature_dma: u64,
    /// Size of the signature page (`0x1000`).
    pub signature_size: u64,
}

/// Monitor/manifest offsets from `RM_RISCV_UCODE_DESC` (`bootloader-570.144.bin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootloaderOffsets {
    /// `monitor_code_off`.
    pub code_off: u32,
    /// `monitor_data_off`.
    pub data_off: u32,
    /// `manifest_off`.
    pub manifest_off: u32,
}

/// Encodes the exact 256-byte `570.144` `GspFwWprMeta` structure.
pub fn encode_gsp_fw_wpr_meta(
    layout: &WprLayout,
    sysmem: &WprSysmemAddrs,
    bl: &BootloaderOffsets,
) -> Result<[u8; WPR_META_SIZE], HwError> {
    if sysmem.radix3_dma == 0
        || sysmem.radix3_size == 0
        || sysmem.bootloader_dma == 0
        || sysmem.bootloader_size == 0
        || sysmem.signature_dma == 0
        || sysmem.signature_size == 0
    {
        return Err(HwError::InvalidParam);
    }
    if u64::from(bl.code_off) >= sysmem.bootloader_size
        || u64::from(bl.data_off) >= sysmem.bootloader_size
        || u64::from(bl.manifest_off) >= sysmem.bootloader_size
    {
        return Err(HwError::InvalidParam);
    }

    let mut out = [0u8; WPR_META_SIZE];
    wr_u64(&mut out, 0x00, GSP_FW_WPR_META_MAGIC)?;
    wr_u64(&mut out, 0x08, GSP_FW_WPR_META_REVISION)?;
    wr_u64(&mut out, 0x10, sysmem.radix3_dma)?;
    wr_u64(&mut out, 0x18, sysmem.radix3_size)?;
    wr_u64(&mut out, 0x20, sysmem.bootloader_dma)?;
    wr_u64(&mut out, 0x28, sysmem.bootloader_size)?;
    wr_u64(&mut out, 0x30, u64::from(bl.code_off))?;
    wr_u64(&mut out, 0x38, u64::from(bl.data_off))?;
    wr_u64(&mut out, 0x40, u64::from(bl.manifest_off))?;
    wr_u64(&mut out, 0x48, sysmem.signature_dma)?;
    wr_u64(&mut out, 0x50, sysmem.signature_size)?;
    wr_u64(&mut out, 0x58, layout.non_wpr_heap_offset)?; // gsp_fw_rsvd_start
    wr_u64(&mut out, 0x60, layout.non_wpr_heap_offset)?;
    wr_u64(&mut out, 0x68, layout.non_wpr_heap_size)?;
    wr_u64(&mut out, 0x70, layout.wpr_start)?;
    wr_u64(&mut out, 0x78, layout.wpr_heap_offset)?;
    wr_u64(&mut out, 0x80, layout.wpr_heap_size)?;
    wr_u64(&mut out, 0x88, layout.fwimage_offset)?;
    wr_u64(&mut out, 0x90, layout.bootloader_offset)?;
    wr_u64(&mut out, 0x98, layout.frts_offset)?;
    wr_u64(&mut out, 0xa0, layout.frts_size)?;
    wr_u64(&mut out, 0xa8, layout.wpr_end)?;
    wr_u64(&mut out, 0xb0, layout.fb_bytes)?;
    wr_u64(&mut out, 0xb8, layout.vga_workspace_offset)?;
    wr_u64(&mut out, 0xc0, layout.vga_workspace_size)?;
    wr_u64(&mut out, 0xc8, 0)?; // boot_count
    // 0xd0..0xf0: partition_rpc / crash_report_queue union = 0
    wr_u8(&mut out, 0xf0, 0)?; // gsp_fw_heap_vf_partition_count
    wr_u8(
        &mut out,
        0xf1,
        GSP_FW_WPR_META_FLAG_CLOCK_BOOST.to_le_bytes()[0],
    )?;
    // 0xf2..0xf8: padding[2], pmu_reserved_size = 0
    wr_u64(&mut out, 0xf8, 0)?; // verified
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. `LibosMemoryRegionInitArgument` & `GspArgumentsCached`
// ---------------------------------------------------------------------------

/// Encodes the 3 LibOS init-argument entries (`LOGINIT`, `LOGRM`, `RMARGS`)
/// plus trailing zero terminator into `out` (typically a 4 KiB page).
pub fn encode_libos_args(
    login_pa: u64,
    logrm_pa: u64,
    gsp_args_pa: u64,
    out: &mut [u8],
) -> Result<(), HwError> {
    if out.len() < 128 {
        return Err(HwError::BufferTooSmall);
    }
    out.fill(0);

    let entries = [
        (LIBOS_ID_LOGINIT, login_pa, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGRM, logrm_pa, LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_RMARGS, gsp_args_pa, GSP_ARGS_PAGE_SIZE),
    ];
    for (idx, (id8, pa, size)) in entries.into_iter().enumerate() {
        let base = idx.checked_mul(32).ok_or(HwError::BufferTooSmall)?;
        wr_u64(out, base, id8)?;
        wr_u64(out, base.checked_add(8).ok_or(HwError::BufferTooSmall)?, pa)?;
        wr_u64(
            out,
            base.checked_add(16).ok_or(HwError::BufferTooSmall)?,
            size,
        )?;
        wr_u8(
            out,
            base.checked_add(24).ok_or(HwError::BufferTooSmall)?,
            LIBOS_KIND_CONTIGUOUS,
        )?;
        wr_u8(
            out,
            base.checked_add(25).ok_or(HwError::BufferTooSmall)?,
            LIBOS_LOC_SYSMEM,
        )?;
    }
    Ok(())
}

/// Encodes the 6 LibOS3 init-argument entries (`LOGINIT`, `LOGINTR`, `LOGRM`,
/// `LOGMNOC`, `LOGKRNL`, `RMARGS`) plus trailing zero terminator for Hopper+/Blackwell.
pub fn encode_libos_args_v3(
    log_pas: [u64; 5],
    gsp_args_pa: u64,
    out: &mut [u8],
) -> Result<(), HwError> {
    if out.len() < 224 {
        return Err(HwError::BufferTooSmall);
    }
    out.fill(0);

    let entries = [
        (LIBOS_ID_LOGINIT, log_pas[0], LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGINTR, log_pas[1], LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGRM, log_pas[2], LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGMNOC, log_pas[3], LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_LOGKRNL, log_pas[4], LIBOS_LOG_BUFFER_SIZE),
        (LIBOS_ID_RMARGS, gsp_args_pa, GSP_ARGS_PAGE_SIZE),
    ];
    for (idx, (id8, pa, size)) in entries.into_iter().enumerate() {
        let base = idx.checked_mul(32).ok_or(HwError::BufferTooSmall)?;
        wr_u64(out, base, id8)?;
        wr_u64(out, base.checked_add(8).ok_or(HwError::BufferTooSmall)?, pa)?;
        wr_u64(
            out,
            base.checked_add(16).ok_or(HwError::BufferTooSmall)?,
            size,
        )?;
        wr_u8(
            out,
            base.checked_add(24).ok_or(HwError::BufferTooSmall)?,
            LIBOS_KIND_CONTIGUOUS,
        )?;
        wr_u8(
            out,
            base.checked_add(25).ok_or(HwError::BufferTooSmall)?,
            LIBOS_LOC_SYSMEM,
        )?;
    }
    Ok(())
}

/// Encodes `GspArgumentsCached` (`MESSAGE_QUEUE_INIT_ARGUMENTS` + `bDmemStack = 1`)
/// into `out` (typically a 4 KiB page).
pub fn encode_gsp_args(queue_pt_pa: u64, out: &mut [u8]) -> Result<(), HwError> {
    if out.len() < 72 {
        return Err(HwError::BufferTooSmall);
    }
    out.fill(0);
    wr_u64(out, 0x00, queue_pt_pa)?;
    wr_u32(out, 0x08, GSP_QUEUE_PTE_COUNT)?;
    wr_u32(out, 0x0c, 0)?;
    wr_u64(out, 0x10, GSP_QUEUE_CMD_OFFSET)?;
    wr_u64(out, 0x18, GSP_QUEUE_STAT_OFFSET)?;
    // 0x20..0x30: sr_init_args (12 B) + gpu_instance (4 B) = 0
    wr_u8(out, 0x30, 1)?; // b_dmem_stack = 1
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. `GspSystemInfo` (`fn 72`, 928 bytes)
// ---------------------------------------------------------------------------

/// Host PCI and system parameters encoded into `GspSystemInfo` (`fn 72`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GspSystemInfoParams {
    /// Physical BAR0 address.
    pub gpu_phys_addr: u64,
    /// Physical BAR1 (FB) address.
    pub gpu_phys_fb_addr: u64,
    /// Physical BAR3 (inst/RAMIN) address.
    pub gpu_phys_inst_addr: u64,
    /// Encoded `(domain << 32) | (bus << 8) | slot`.
    pub nv_domain_bus_device_func: u64,
    /// Maximum user VA (`TASK_SIZE`).
    pub max_user_va: u64,
    /// Raw PCI config dword at `0x00` (`device << 16 | vendor`).
    pub pci_device_id: u32,
    /// Raw PCI config dword at `0x2c` (`subsys_dev << 16 | subsys_ven`).
    pub pci_sub_device_id: u32,
    /// PCI revision ID (`cfg_rev & 0xff`).
    pub pci_revision_id: u32,
    /// Chipset CL PDB properties bitmask.
    pub cl_pdb_properties: u64,
    /// `1` if the GPU sits behind an upstream bridge.
    pub b_gpu_behind_bridge: u8,
    /// `1` if PCIe FLR is supported.
    pub b_flr_supported: u8,
    /// Upstream bridge L1SS CTL1 register value.
    pub chipset_l1ss_enable: u32,
    /// `1` if upstream bridge lacks ASPM L0s.
    pub b_upstream_l0s_unsupported: u8,
    /// `1` if upstream bridge lacks ASPM L1.
    pub b_upstream_l1_unsupported: u8,
    /// `1` if upstream address is valid.
    pub upstream_address_valid: u8,
    /// Packed first host bridge bus info (10 bytes).
    pub fhb_bus_info: [u8; 10],
    /// Packed chipset ID info (10 bytes).
    pub chipset_id_info: [u8; 10],
    /// `1` if primary VGA device.
    pub b_is_primary: u8,
    /// GPU PCIe Link Capabilities register (`PCI_EXP_LNKCAP`).
    pub pcie_config_reg_link_cap: u32,
    /// Host page size (`4096`).
    pub host_page_size: u64,
}

/// Encodes the exact 928-byte `570.144` `GspSystemInfo` payload for `fn 72`
/// (GA102 defaults: `pci_config_mirror_base = 0x88000`, `sys_timer_offset_ns = 0`).
pub fn encode_gsp_system_info(
    p: &GspSystemInfoParams,
    out: &mut [u8],
) -> Result<usize, HwError> {
    encode_gsp_system_info_ex(p, PCI_CONFIG_MIRROR_BASE, 0, out)
}

/// Encodes the exact 928-byte `570.144` `GspSystemInfo` payload for `fn 72`
/// with explicit architecture PCI config mirror base (`0x88000` on GA102,
/// `0x92000` on GB202) and `sys_timer_offset_ns`.
pub fn encode_gsp_system_info_ex(
    p: &GspSystemInfoParams,
    pci_config_mirror_base: u32,
    sys_timer_offset_ns: u64,
    out: &mut [u8],
) -> Result<usize, HwError> {
    if out.len() < GSP_SYSTEM_INFO_SIZE {
        return Err(HwError::BufferTooSmall);
    }
    let dst = out
        .get_mut(..GSP_SYSTEM_INFO_SIZE)
        .ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);

    wr_u64(dst, 0, p.gpu_phys_addr)?;
    wr_u64(dst, 8, p.gpu_phys_fb_addr)?;
    wr_u64(dst, 16, p.gpu_phys_inst_addr)?;
    wr_u64(dst, 24, 0)?; // gpu_phys_io_addr
    wr_u64(dst, 32, p.nv_domain_bus_device_func)?;
    wr_u64(dst, 72, p.max_user_va)?;
    wr_u32(dst, 80, pci_config_mirror_base)?;
    wr_u32(dst, 84, PCI_CONFIG_MIRROR_SIZE)?;
    wr_u32(dst, 88, p.pci_device_id)?;
    wr_u32(dst, 92, p.pci_sub_device_id)?;
    wr_u32(dst, 96, p.pci_revision_id)?;
    wr_u8(dst, 104, 0)?; // OOR_ARCH_X86_64
    wr_u64(dst, 112, p.cl_pdb_properties)?;
    wr_u32(dst, 120, 0)?; // CS_UNKNOWN
    wr_u8(dst, 124, p.b_gpu_behind_bridge)?;
    wr_u8(dst, 125, p.b_flr_supported)?;
    wr_u32(dst, 128, p.chipset_l1ss_enable)?;
    wr_u8(dst, 132, p.b_upstream_l0s_unsupported)?;
    wr_u8(dst, 133, p.b_upstream_l1_unsupported)?;
    wr_u8(dst, 137, p.upstream_address_valid)?;
    dst.get_mut(138..148)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&p.fhb_bus_info);
    dst.get_mut(148..158)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(&p.chipset_id_info);
    wr_u64(dst, 848, sys_timer_offset_ns)?;
    wr_u8(dst, 896, p.b_is_primary)?;
    wr_u32(dst, 900, p.pcie_config_reg_link_cap)?;
    wr_u8(dst, 912, 1)?; // b_clock_boost_supported
    wr_u8(dst, 913, 0)?; // b_route_disp_intrs_to_cpu = NV_FALSE on Linux
    wr_u64(dst, 920, p.host_page_size)?;

    Ok(GSP_SYSTEM_INFO_SIZE)
}

/// Additional Hopper+/Blackwell fields in `GspSystemInfo` (`fn 72`, 928 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gb202SystemInfoExt {
    /// Physical DMA address of the 4 KiB `NotifyOpSharedSurface`.
    pub notify_op_surf_dma: u64,
    /// PCIe atomics completer capability mask (`PCI_EXP_DEVCAP2` atomics bits).
    pub pcie_atomics_cpl_cap_mask: u32,
    /// Hypervisor type (`0` = baremetal, `3` = KVM).
    pub hypervisor_type: u32,
    /// `1` if GPU is passed through to a VM.
    pub b_is_passthru: u8,
    /// `1` if FSP clock boost capability is enabled.
    pub b_clock_boost_supported: u8,
    /// SR-IOV total VF count (`0` if SR-IOV capability absent).
    pub vf_total: u32,
    /// SR-IOV first VF RID offset (`0` if absent).
    pub vf_first_offset: u32,
    /// SR-IOV first VF BAR0 base address.
    pub vf_bar0: u64,
    /// SR-IOV first VF BAR1 base address.
    pub vf_bar1: u64,
    /// SR-IOV first VF BAR2 base address.
    pub vf_bar2: u64,
    /// Per-VF BAR 64-bit indicator flags (`[bar0, bar1, bar2]`).
    pub vf_bar_64bit: [u8; 3],
}

/// Encodes the exact 928-byte `570.144` GB202 `GspSystemInfo` payload (`fn 72`).
pub fn encode_gb202_system_info(
    p: &GspSystemInfoParams,
    sys_timer_offset_ns: u64,
    ext: &Gb202SystemInfoExt,
    out: &mut [u8],
) -> Result<usize, HwError> {
    let n = encode_gsp_system_info_ex(p, 0x0009_2000, sys_timer_offset_ns, out)?;
    let dst = out
        .get_mut(..GSP_SYSTEM_INFO_SIZE)
        .ok_or(HwError::BufferTooSmall)?;

    wr_u64(dst, 48, ext.notify_op_surf_dma)?;
    wr_u32(dst, 100, ext.pcie_atomics_cpl_cap_mask)?;
    // Mark ACPI sub-method statuses as unsupported (`0xffff` / `0x59` = NV_ERR_NOT_SUPPORTED)
    // matching OpenRM 570.144 Linux default initialization of `ACPI_METHOD_DATA`.
    wr_u32(dst, 160, 1)?;
    wr_u32(dst, 164, 0xffff)?;
    wr_u32(dst, 168, 0x40)?;
    wr_u32(dst, 236, 0x59)?;
    wr_u32(dst, 828, 0x59)?;
    wr_u32(dst, 836, ext.hypervisor_type)?;
    wr_u8(dst, 840, ext.b_is_passthru)?;
    wr_u32(dst, 856, ext.vf_total)?;
    wr_u32(dst, 860, ext.vf_first_offset)?;
    wr_u64(dst, 864, ext.vf_bar0)?;
    wr_u64(dst, 872, ext.vf_bar1)?;
    wr_u64(dst, 880, ext.vf_bar2)?;
    wr_u8(dst, 888, ext.vf_bar_64bit[0])?;
    wr_u8(dst, 889, ext.vf_bar_64bit[1])?;
    wr_u8(dst, 890, ext.vf_bar_64bit[2])?;
    wr_u8(dst, 912, ext.b_clock_boost_supported)?;

    Ok(n)
}

// ---------------------------------------------------------------------------
// 4. `PACKED_REGISTRY_TABLE` (`fn 73`, default 570.144 profile)
// ---------------------------------------------------------------------------

/// Default `570.144` Linux driver registry profile + `RMDevidCheckIgnore = 1`.
pub const DEFAULT_REGISTRY_ENTRIES: [(&str, u32); 36] = [
    ("ResmanDebugLevel", 0xffff_ffff),
    ("RmLogonRC", 0x0000_0001),
    ("ModifyDeviceFiles", 0x0000_0001),
    ("DeviceFileUID", 0x0000_0000),
    ("DeviceFileGID", 0x0000_0000),
    ("DeviceFileMode", 0x0000_01b6),
    ("InitializeSystemMemoryAllocations", 0x0000_0001),
    ("UsePageAttributeTable", 0xffff_ffff),
    ("EnableMSI", 0x0000_0001),
    ("EnablePCIeGen3", 0x0000_0000),
    ("MemoryPoolSize", 0x0000_0000),
    ("KMallocHeapMaxSize", 0x0000_0000),
    ("VMallocHeapMaxSize", 0x0000_0000),
    ("IgnoreMMIOCheck", 0x0000_0000),
    ("EnableStreamMemOPs", 0x0000_0000),
    ("EnableUserNUMAManagement", 0x0000_0001),
    ("NvLinkDisable", 0x0000_0000),
    ("RmProfilingAdminOnly", 0x0000_0001),
    ("PreserveVideoMemoryAllocations", 0x0000_0001),
    ("EnableS0ixPowerManagement", 0x0000_0001),
    ("S0ixPowerManagementVideoMemoryThreshold", 0x0000_0100),
    ("DynamicPowerManagement", 0x0000_0002),
    ("DynamicPowerManagementVideoMemoryThreshold", 0x0000_00c8),
    ("RegisterPCIDriver", 0x0000_0001),
    ("EnablePCIERelaxedOrderingMode", 0x0000_0000),
    ("EnableResizableBar", 0x0000_0000),
    ("EnableGpuFirmware", 0x0000_0012),
    ("EnableGpuFirmwareLogs", 0x0000_0002),
    ("RmNvlinkBandwidthLinkCount", 0x0000_0000),
    ("EnableDbgBreakpoint", 0x0000_0000),
    ("OpenRmEnableUnsupportedGpus", 0x0000_0001),
    ("DmaRemapPeerMmio", 0x0000_0001),
    ("ImexChannelCount", 0x0000_0800),
    ("CreateImexChannel0", 0x0000_0000),
    ("GrdmaPciTopoCheckOverride", 0x0000_0000),
    ("RMDevidCheckIgnore", 0x0000_0001),
];

/// Encodes a slice of `(name, dword_value)` entries into a `570.144`
/// `PACKED_REGISTRY_TABLE` (`type = 1` inline dword, `length = 4`).
pub fn encode_packed_registry(
    entries: &[(&str, u32)],
    out: &mut [u8],
) -> Result<usize, HwError> {
    let hdr_and_entries = 8usize
        .checked_add(entries.len().checked_mul(16).ok_or(HwError::BufferTooSmall)?)
        .ok_or(HwError::BufferTooSmall)?;

    let mut total_size = hdr_and_entries;
    for &(name, _) in entries {
        total_size = total_size
            .checked_add(name.len())
            .and_then(|v| v.checked_add(1))
            .ok_or(HwError::BufferTooSmall)?;
    }

    if out.len() < total_size {
        return Err(HwError::BufferTooSmall);
    }
    let dst = out.get_mut(..total_size).ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);

    let total_u32 = u32::try_from(total_size).map_err(|_| HwError::BufferTooSmall)?;
    let count_u32 = u32::try_from(entries.len()).map_err(|_| HwError::BufferTooSmall)?;
    wr_u32(dst, 0, total_u32)?;
    wr_u32(dst, 4, count_u32)?;

    let mut name_cursor = hdr_and_entries;
    for (idx, &(name, val)) in entries.iter().enumerate() {
        let ent_off = 8usize
            .checked_add(idx.checked_mul(16).ok_or(HwError::BufferTooSmall)?)
            .ok_or(HwError::BufferTooSmall)?;
        let name_off_u32 = u32::try_from(name_cursor).map_err(|_| HwError::BufferTooSmall)?;
        wr_u32(dst, ent_off, name_off_u32)?;
        wr_u32(
            dst,
            ent_off.checked_add(4).ok_or(HwError::BufferTooSmall)?,
            1, // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        )?;
        wr_u32(
            dst,
            ent_off.checked_add(8).ok_or(HwError::BufferTooSmall)?,
            val,
        )?;
        wr_u32(
            dst,
            ent_off.checked_add(12).ok_or(HwError::BufferTooSmall)?,
            4,
        )?;

        let nb = name.as_bytes();
        let name_end = name_cursor
            .checked_add(nb.len())
            .ok_or(HwError::BufferTooSmall)?;
        dst.get_mut(name_cursor..name_end)
            .ok_or(HwError::BufferTooSmall)?
            .copy_from_slice(nb);
        // Trailing NUL byte is already zeroed.
        name_cursor = name_end.checked_add(1).ok_or(HwError::BufferTooSmall)?;
    }

    Ok(total_size)
}

/// Encodes the default `570.144` `SET_REGISTRY` (`fn 73`) payload (`1344` bytes).
pub fn encode_default_registry(out: &mut [u8]) -> Result<usize, HwError> {
    encode_packed_registry(&DEFAULT_REGISTRY_ENTRIES, out)
}

/// Default `570.144` GB202 Linux driver registry profile matching stock OpenRM `570.144`.
pub const GB202_REGISTRY_ENTRIES: [(&str, u32); 37] = [
    ("GrdmaPciTopoCheckOverride", 0x0000_0000),
    ("CreateImexChannel0", 0x0000_0000),
    ("ImexChannelCount", 0x0000_0800),
    ("DmaRemapPeerMmio", 0x0000_0001),
    ("OpenRmEnableUnsupportedGpus", 0x0000_0001),
    ("EnableDbgBreakpoint", 0x0000_0000),
    ("RmNvlinkBandwidthLinkCount", 0x0000_0000),
    ("EnableGpuFirmwareLogs", 0x0000_0002),
    ("EnableGpuFirmware", 0x0000_0012),
    ("EnableResizableBar", 0x0000_0000),
    ("EnablePCIERelaxedOrderingMode", 0x0000_0000),
    ("RegisterPCIDriver", 0x0000_0001),
    ("DynamicPowerManagementVideoMemoryThreshold", 0x0000_00c8),
    ("DynamicPowerManagement", 0x0000_0003),
    ("S0ixPowerManagementVideoMemoryThreshold", 0x0000_0100),
    ("EnableS0ixPowerManagement", 0x0000_0000),
    ("PreserveVideoMemoryAllocations", 0x0000_0000),
    ("RmProfilingAdminOnly", 0x0000_0001),
    ("NvLinkDisable", 0x0000_0000),
    ("EnableUserNUMAManagement", 0x0000_0001),
    ("EnableStreamMemOPs", 0x0000_0000),
    ("IgnoreMMIOCheck", 0x0000_0000),
    ("VMallocHeapMaxSize", 0x0000_0000),
    ("KMallocHeapMaxSize", 0x0000_0000),
    ("MemoryPoolSize", 0x0000_0000),
    ("EnablePCIeGen3", 0x0000_0000),
    ("EnableMSI", 0x0000_0001),
    ("UsePageAttributeTable", 0xffff_ffff),
    ("InitializeSystemMemoryAllocations", 0x0000_0001),
    ("DeviceFileMode", 0x0000_01b6),
    ("DeviceFileGID", 0x0000_0000),
    ("DeviceFileUID", 0x0000_0000),
    ("ModifyDeviceFiles", 0x0000_0001),
    ("RmLogonRC", 0x0000_0001),
    ("ResmanDebugLevel", 0xffff_ffff),
    ("RMForcePcieConfigSave", 0x0000_0001),
    ("RMSecBusResetEnable", 0x0000_0001),
];

/// Encodes the `570.144` GB202 `SET_REGISTRY` (`fn 73`) payload (`1383` bytes).
pub fn encode_gb202_registry(out: &mut [u8]) -> Result<usize, HwError> {
    encode_packed_registry(&GB202_REGISTRY_ENTRIES, out)
}
