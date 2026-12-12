//! Multi-GPU chip catalog, separate `NV_PMC_BOOT_0` / `NV_PMC_BOOT_42`
//! silicon identity decoders, static chip descriptors, and early PCI/silicon
//! admission gating (PR #5).
//!
//! Design invariants:
//! - Strictly `#![no_std]` and `#![forbid(unsafe_code)]`.
//! - Diagnostic chip/series catalog (`ChipId`, `GpuSeries`) is separated from
//!   executable authorization (`SupportedProfile`). Only validated GA102
//!   RTX 3090 (`10de:2204`, `0x172`) resolves to
//!   `Some(SupportedProfile::Ga102Rtx3090)` in PR #5; all other 20xx/30xx/
//!   40xx/50xx/60xx cards resolve to `profile: None` and fail closed BEFORE
//!   driver unbind, BAR1 resize, MMIO writes, bus mastering, or firmware loads.
//! - `NV_PMC_BOOT_0` (`[28:20]` + bit 8 `ARCHITECTURE_1` as MSB = full 10-bit,
//!   matching Linux `nova-core/gpu/regs.rs`) and `NV_PMC_BOOT_42` (`[29:24]`
//!   arch + `[23:20]` impl = full 10-bit) have separate decoders so neither
//!   bit 8 of `BOOT_0` nor bit 29 of `BOOT_42` is ever dropped and
//!   contradictory identity fails closed.
//! - Static descriptor data (`ChipDescriptor`) is separated from measured
//!   runtime PF resources (`MeasuredPfResources`, e.g. negotiated BAR1 length).

#![allow(missing_docs, clippy::as_conversions, clippy::cast_possible_truncation)]

use vgpu_core::arch::{
    BootProtocol, GpuSeries, MemoryModel, MmuFormat, ProfileCaps, RpcAbiVersion, SupportedProfile,
    profile_caps,
};

use crate::ga102::{
    AD102_PMC_BOOT_0, AD102_PMC_BOOT_42, BAR0_SIZE, FW_AD102_BOOTER_LOAD_PATH,
    FW_AD102_BOOTER_UNLOAD_PATH, FW_AD102_BOOTLOADER_PATH, FW_AD102_GSP_PATH, FW_BOOTER_LOAD_PATH,
    FW_BOOTER_UNLOAD_PATH, FW_BOOTLOADER_PATH, FW_GSP_PATH, GA102_PMC_BOOT_0, GA102_PMC_BOOT_42,
    MMU_INV_TRIGGER_ALL, PCI_DEVICE_AD102, PCI_DEVICE_GA102, PCI_REV_A1, PCI_VENDOR_NVIDIA,
    PMC_BOOT_0_ARCH_IMPL_MASK, PMC_BOOT_0_ARCH_IMPL_SHIFT, PRAMIN_SIZE, REG_FUSE_GSP_DEBUG_DIS,
    REG_FUSE_GSP_UCODE1, REG_FUSE_SEC2_UCODE1, REG_GFW_BOOT_PROGRESS, REG_GSP_RISCV_CPUCTL,
    REG_LOCAL_MEMORY_RANGE, REG_MMU_INV_HI, REG_MMU_INV_LO, REG_MMU_INV_TRIGGER,
    REG_PBUS_BAR0_WINDOW, REG_PMC_BOOT_0, REG_PMC_BOOT_42, REG_PRAMIN_BASE,
    REG_USABLE_FB_SIZE_IN_MB, REG_VF_DOORBELL, REG_WPR2_ADDR_HI, REG_WPR2_ADDR_LO, is_pri_error,
};
use crate::gb10::{
    FW_GB20B_BUNDLE_PATH, FW_GB20B_GSP_PATH, GB20B_BAR0_SIZE, GB20B_PMC_BOOT_0, GB20B_PMC_BOOT_42,
    PCI_DEVICE_GB20B,
};
use crate::gb202::{
    FW_GB202_BOOTLOADER_PATH, FW_GB202_FMC_PATH, FW_GB202_GSP_PATH, GB202_BAR0_SIZE,
    GB202_PMC_BOOT_0, GB202_PMC_BOOT_42, PCI_DEVICE_GB202, REG_GB202_BAR0_WINDOW,
    REG_GB202_FUSE_GSP_DEBUG_DIS, REG_GB202_THERM_I2CS_SCRATCH,
};
use crate::tu102::{
    FW_TU102_BOOTER_LOAD_PATH, FW_TU102_BOOTER_UNLOAD_PATH, FW_TU102_BOOTLOADER_PATH,
    FW_TU102_GSP_PATH, FW_TU116_BOOTER_LOAD_PATH, FW_TU116_BOOTER_UNLOAD_PATH,
    FW_TU116_BOOTLOADER_PATH, FW_TU116_GSP_PATH, PCI_DEVICE_TU102, REG_TU102_FUSE_GSP_DEBUG_DIS,
    REG_TU102_GSP_RISCV_STATUS, TU102_MMU_INV_TRIGGER_ALL, TU102_PMC_BOOT_0, TU102_PMC_BOOT_42,
};

// ---------------------------------------------------------------------------
// Register read state & separate BOOT_0 / BOOT_42 decoders
// ---------------------------------------------------------------------------

/// Explicit status of a BAR0 register read during silicon identity probing.
///
/// Distinguishes an unread register, a failed/sentinel read, and a clean value
/// so probing never confuses `0` or `0xbadf_xxxx` with a valid chip ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegReadState {
    /// Register has not been read.
    Unread,
    /// Read failed at the transport layer or returned a PRI/bus sentinel.
    ReadFailed,
    /// Register read returned `val`.
    Valid(u32),
}

/// Decoded legacy `NV_PMC_BOOT_0` (`0x0000`) fields matching Linux `nova-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Boot0Decoded {
    pub raw: u32,
    /// Legacy 9-bit `PMC_BOOT_0[28:20]` arch/impl code (`0x172` on GA102).
    pub arch_impl_9b: u16,
    /// Full 10-bit `PMC_BOOT_0` arch/impl code combining legacy `[28:20]` with
    /// bit 8 (`ARCHITECTURE_1`) as the MSB:
    /// `((raw >> 20) & 0x1ff) | (((raw >> 8) & 1) << 9)`.
    pub arch_impl_10b: u16,
    /// Major silicon revision `PMC_BOOT_0[7:4]`.
    pub major_rev: u8,
    /// Minor silicon revision `PMC_BOOT_0[3:0]`.
    pub minor_rev: u8,
}

/// Decoded `NV_PMC_BOOT_42` (`0x0a00`) fields matching Linux `nova-core`.
///
/// Architecture occupies bits `[29:24]` (6 bits, including bit 29) and
/// implementation occupies bits `[23:20]` (4 bits), forming a 10-bit combined
/// chip code `(arch_6b << 4) | impl_4b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Boot42Decoded {
    pub raw: u32,
    /// 6-bit architecture code `PMC_BOOT_42[29:24]` (`0x17` Ampere, `0x1b` Blackwell).
    pub arch_6b: u8,
    /// 4-bit implementation code `PMC_BOOT_42[23:20]` (`0x2` on GA102/GB202).
    pub impl_4b: u8,
    /// Full 10-bit combined `PMC_BOOT_42[29:20]` code (`(arch_6b << 4) | impl_4b`).
    pub arch_impl_10b: u16,
    /// Major silicon revision `PMC_BOOT_42[19:16]`.
    pub major_rev: u8,
    /// Minor silicon revision `PMC_BOOT_42[15:12]`.
    pub minor_rev: u8,
}

/// Returns `true` iff a raw 32-bit BAR0 identity register value is a known
/// invalid/sentinel reading (`0`, `0xffff_ffff`, or `0xbadf_xxxx`).
#[must_use]
pub const fn is_invalid_identity_reg(raw: u32) -> bool {
    raw == 0u32 || raw == u32::MAX || is_pri_error(raw)
}

/// Decode `NV_PMC_BOOT_0` (`0x0000`) into its legacy 9-bit, full 10-bit
/// (with bit 8 `ARCHITECTURE_1` as MSB), and revision fields.
#[must_use]
pub const fn decode_pmc_boot_0(raw: u32) -> Boot0Decoded {
    let arch_impl_9b = ((raw >> PMC_BOOT_0_ARCH_IMPL_SHIFT) & PMC_BOOT_0_ARCH_IMPL_MASK) as u16;
    let arch_1_msb = (((raw >> 8) & 1) << 9) as u16;
    let arch_impl_10b = arch_impl_9b | arch_1_msb;
    let major_rev = ((raw >> 4) & 0xf) as u8;
    let minor_rev = (raw & 0xf) as u8;
    Boot0Decoded {
        raw,
        arch_impl_9b,
        arch_impl_10b,
        major_rev,
        minor_rev,
    }
}

/// Decode `NV_PMC_BOOT_42` (`0x0a00`) with separate 6-bit architecture `[29:24]`
/// and 4-bit implementation `[23:20]` fields (never truncating bit 29).
#[must_use]
pub const fn decode_pmc_boot_42(raw: u32) -> Boot42Decoded {
    let arch_6b = ((raw >> 24) & 0x3f) as u8;
    let impl_4b = ((raw >> 20) & 0x0f) as u8;
    let arch_impl_10b = ((raw >> 20) & 0x3ff) as u16;
    let major_rev = ((raw >> 16) & 0x0f) as u8;
    let minor_rev = ((raw >> 12) & 0x0f) as u8;
    Boot42Decoded {
        raw,
        arch_6b,
        impl_4b,
        arch_impl_10b,
        major_rev,
        minor_rev,
    }
}

// ---------------------------------------------------------------------------
// Diagnostic chip catalog (zero authorization power by itself)
// ---------------------------------------------------------------------------

/// Diagnostic NVIDIA silicon identifier (`(arch << 4) | impl`).
///
/// Unrecognized or future silicon (including RTX 60xx) maps to [`ChipId::Unknown`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ChipId {
    Unknown = 0x000,
    // RTX 20xx (Turing, arch 0x16)
    Tu102 = 0x162,
    Tu104 = 0x164,
    Tu106 = 0x166,
    Tu117 = 0x167,
    Tu116 = 0x168,
    // RTX 30xx (Ampere, arch 0x17)
    Ga102 = 0x172,
    Ga103 = 0x173,
    Ga104 = 0x174,
    Ga106 = 0x176,
    Ga107 = 0x177,
    // RTX 40xx (Ada Lovelace, arch 0x19)
    Ad102 = 0x192,
    Ad103 = 0x193,
    Ad104 = 0x194,
    Ad106 = 0x196,
    Ad107 = 0x197,
    // RTX 50xx (Blackwell, arch 0x1b)
    Gb202 = 0x1b2,
    Gb203 = 0x1b3,
    Gb205 = 0x1b5,
    Gb206 = 0x1b6,
    Gb207 = 0x1b7,
    // Grace-Blackwell SoC (GB10 / GB20B, arch 0x1b impl 0xb)
    Gb20b = 0x1bb,
}

/// Map a 10-bit `(arch_6b << 4) | impl_4b` silicon code to a diagnostic [`ChipId`].
#[must_use]
pub const fn chip_from_arch_impl(code: u16) -> ChipId {
    match code {
        0x162 => ChipId::Tu102,
        0x164 => ChipId::Tu104,
        0x166 => ChipId::Tu106,
        0x167 => ChipId::Tu117,
        0x168 => ChipId::Tu116,
        0x172 => ChipId::Ga102,
        0x173 => ChipId::Ga103,
        0x174 => ChipId::Ga104,
        0x176 => ChipId::Ga106,
        0x177 => ChipId::Ga107,
        0x192 => ChipId::Ad102,
        0x193 => ChipId::Ad103,
        0x194 => ChipId::Ad104,
        0x196 => ChipId::Ad106,
        0x197 => ChipId::Ad107,
        0x1b2 => ChipId::Gb202,
        0x1b3 => ChipId::Gb203,
        0x1b5 => ChipId::Gb205,
        0x1b6 => ChipId::Gb206,
        0x1b7 => ChipId::Gb207,
        0x1bb => ChipId::Gb20b,
        _ => ChipId::Unknown,
    }
}

/// Diagnostic product series for a [`ChipId`].
#[must_use]
pub const fn chip_series(chip: ChipId) -> GpuSeries {
    match chip {
        ChipId::Unknown => GpuSeries::Unknown,
        ChipId::Tu102 | ChipId::Tu104 | ChipId::Tu106 | ChipId::Tu116 | ChipId::Tu117 => {
            GpuSeries::Turing20
        }
        ChipId::Ga102 | ChipId::Ga103 | ChipId::Ga104 | ChipId::Ga106 | ChipId::Ga107 => {
            GpuSeries::Ampere30
        }
        ChipId::Ad102 | ChipId::Ad103 | ChipId::Ad104 | ChipId::Ad106 | ChipId::Ad107 => {
            GpuSeries::Ada40
        }
        ChipId::Gb202 | ChipId::Gb203 | ChipId::Gb205 | ChipId::Gb206 | ChipId::Gb207 => {
            GpuSeries::Blackwell50
        }
        ChipId::Gb20b => GpuSeries::BlackwellSoc,
    }
}

// ---------------------------------------------------------------------------
// Static register map, firmware manifest, guest identity, & descriptors
// ---------------------------------------------------------------------------

/// Exact BAR0 register offsets consumed by `hw` and `kmod` for a supported profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegMap {
    pub pmc_boot_0: u32,
    pub pmc_boot_42: u32,
    pub pbus_bar0_window: u32,
    pub pramin_base: u32,
    pub pramin_size: u32,
    pub local_memory_range: u32,
    pub usable_fb_size_mb: u32,
    pub wpr2_addr_lo: u32,
    pub wpr2_addr_hi: u32,
    pub gfw_boot_progress: u32,
    pub fuse_gsp_debug_dis: u32,
    pub gsp_ucode_fuse0: u32,
    pub sec2_ucode_fuse0: u32,
    pub gsp_riscv_cpuctl: u32,
    /// Physical VF work-submit doorbell MMIO offset (`0x00bb0090` on GA102).
    pub vf_doorbell: u32,
    /// PF MMU TLB invalidate control registers (`0x00b830a0/30a4/30b0` on GA102).
    pub mmu_inv_lo: u32,
    pub mmu_inv_hi: u32,
    pub mmu_inv_trigger: u32,
    /// Canonical trigger value (`ALL_VA | ALL_PDB | SYS_MEMBAR | TRIGGER`).
    pub mmu_inv_trigger_val: u32,
}

/// Validated GA102 (`570.144`) register map sourced from [`crate::ga102`].
pub const GA102_REG_MAP: RegMap = RegMap {
    pmc_boot_0: REG_PMC_BOOT_0,
    pmc_boot_42: REG_PMC_BOOT_42,
    pbus_bar0_window: REG_PBUS_BAR0_WINDOW,
    pramin_base: REG_PRAMIN_BASE,
    pramin_size: PRAMIN_SIZE,
    local_memory_range: REG_LOCAL_MEMORY_RANGE,
    usable_fb_size_mb: REG_USABLE_FB_SIZE_IN_MB,
    wpr2_addr_lo: REG_WPR2_ADDR_LO,
    wpr2_addr_hi: REG_WPR2_ADDR_HI,
    gfw_boot_progress: REG_GFW_BOOT_PROGRESS,
    fuse_gsp_debug_dis: REG_FUSE_GSP_DEBUG_DIS,
    gsp_ucode_fuse0: REG_FUSE_GSP_UCODE1,
    sec2_ucode_fuse0: REG_FUSE_SEC2_UCODE1,
    gsp_riscv_cpuctl: REG_GSP_RISCV_CPUCTL,
    vf_doorbell: REG_VF_DOORBELL,
    mmu_inv_lo: REG_MMU_INV_LO,
    mmu_inv_hi: REG_MMU_INV_HI,
    mmu_inv_trigger: REG_MMU_INV_TRIGGER,
    mmu_inv_trigger_val: MMU_INV_TRIGGER_ALL,
};

/// Validated GB202 RTX 5090 (`570.144`) register map sourced from [`crate::gb202`].
pub const GB202_REG_MAP: RegMap = RegMap {
    pmc_boot_0: REG_PMC_BOOT_0,
    pmc_boot_42: REG_PMC_BOOT_42,
    pbus_bar0_window: REG_GB202_BAR0_WINDOW,
    pramin_base: REG_PRAMIN_BASE,
    pramin_size: PRAMIN_SIZE,
    local_memory_range: 0,
    usable_fb_size_mb: REG_USABLE_FB_SIZE_IN_MB,
    wpr2_addr_lo: REG_WPR2_ADDR_LO,
    wpr2_addr_hi: REG_WPR2_ADDR_HI,
    gfw_boot_progress: REG_GB202_THERM_I2CS_SCRATCH,
    fuse_gsp_debug_dis: REG_GB202_FUSE_GSP_DEBUG_DIS,
    gsp_ucode_fuse0: 0,
    sec2_ucode_fuse0: 0,
    gsp_riscv_cpuctl: REG_GSP_RISCV_CPUCTL,
    vf_doorbell: REG_VF_DOORBELL,
    mmu_inv_lo: REG_MMU_INV_LO,
    mmu_inv_hi: REG_MMU_INV_HI,
    mmu_inv_trigger: REG_MMU_INV_TRIGGER,
    mmu_inv_trigger_val: MMU_INV_TRIGGER_ALL,
};

/// Validated GB20B DGX Spark (`580.178.04`, `0FB`) register map.
pub const GB20B_REG_MAP: RegMap = RegMap {
    pmc_boot_0: REG_PMC_BOOT_0,
    pmc_boot_42: REG_PMC_BOOT_42,
    pbus_bar0_window: 0,
    pramin_base: 0,
    pramin_size: 0,
    local_memory_range: 0,
    usable_fb_size_mb: 0,
    wpr2_addr_lo: REG_WPR2_ADDR_LO,
    wpr2_addr_hi: REG_WPR2_ADDR_HI,
    gfw_boot_progress: 0,
    fuse_gsp_debug_dis: 0,
    gsp_ucode_fuse0: 0,
    sec2_ucode_fuse0: 0,
    gsp_riscv_cpuctl: REG_GSP_RISCV_CPUCTL,
    vf_doorbell: REG_VF_DOORBELL,
    mmu_inv_lo: REG_MMU_INV_LO,
    mmu_inv_hi: REG_MMU_INV_HI,
    mmu_inv_trigger: REG_MMU_INV_TRIGGER,
    mmu_inv_trigger_val: MMU_INV_TRIGGER_ALL,
};

/// Turing `TU10x`/`TU11x` (`570.144`) register map sourced from [`crate::tu102`].
pub const TU102_REG_MAP: RegMap = RegMap {
    pmc_boot_0: REG_PMC_BOOT_0,
    pmc_boot_42: REG_PMC_BOOT_42,
    pbus_bar0_window: REG_PBUS_BAR0_WINDOW,
    pramin_base: REG_PRAMIN_BASE,
    pramin_size: PRAMIN_SIZE,
    local_memory_range: REG_LOCAL_MEMORY_RANGE,
    usable_fb_size_mb: 0,
    wpr2_addr_lo: REG_WPR2_ADDR_LO,
    wpr2_addr_hi: REG_WPR2_ADDR_HI,
    gfw_boot_progress: REG_GFW_BOOT_PROGRESS,
    fuse_gsp_debug_dis: REG_TU102_FUSE_GSP_DEBUG_DIS,
    gsp_ucode_fuse0: 0,
    sec2_ucode_fuse0: 0,
    gsp_riscv_cpuctl: REG_TU102_GSP_RISCV_STATUS,
    vf_doorbell: REG_VF_DOORBELL,
    mmu_inv_lo: REG_MMU_INV_LO,
    mmu_inv_hi: REG_MMU_INV_HI,
    mmu_inv_trigger: REG_MMU_INV_TRIGGER,
    mmu_inv_trigger_val: TU102_MMU_INV_TRIGGER_ALL,
};

/// Fixed firmware manifest identifier passed across the FFI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum FirmwareManifestId {
    None = 0,
    /// GA102 `570.144` (GSP ELF + RISC-V FMC bootloader + SEC2 Booter Load/Unload).
    Ga102R570_144 = 1,
    /// GB202 `570.144` (GSP ELF + RISC-V bootloader + FSP-COT GSP-FMC ELF32).
    Gb202R570_144 = 2,
    /// GB20B `580.178.04` (GSP ELF + `"FGB1"` SEC2-COT FMC/bootloader bundle).
    Gb20bR580 = 3,
    /// AD102 `570.144` (GSP ELF + RISC-V FMC bootloader + SEC2 Booter Load/Unload).
    Ad102R570_144 = 4,
    /// TU10x (`TU102`/`TU104`/`TU106`) `570.144` (GSP ELF + bootloader + AES-128 Booter Load/Unload).
    Tu102R570_144 = 5,
    /// TU11x (`TU116`/`TU117`) `570.144` (GSP ELF + bootloader + AES-128 Booter Load/Unload).
    Tu116R570_144 = 6,
}

/// Fixed firmware blob filenames for a validated [`FirmwareManifestId`].
///
/// `booter_load` and `booter_unload` are `Option` so Blackwell GB202 uses
/// `fmc` (FSP Chain-of-Trust) instead of legacy SEC2 booters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirmwareManifest {
    pub id: FirmwareManifestId,
    pub gsp: &'static str,
    pub bootloader: &'static str,
    pub booter_load: Option<&'static str>,
    pub booter_unload: Option<&'static str>,
    pub fmc: Option<&'static str>,
}

/// Validated GA102 `570.144` firmware manifest.
pub const GA102_FW_MANIFEST: FirmwareManifest = FirmwareManifest {
    id: FirmwareManifestId::Ga102R570_144,
    gsp: FW_GSP_PATH,
    bootloader: FW_BOOTLOADER_PATH,
    booter_load: Some(FW_BOOTER_LOAD_PATH),
    booter_unload: Some(FW_BOOTER_UNLOAD_PATH),
    fmc: None,
};

/// Validated GB202 `570.144` firmware manifest.
pub const GB202_FW_MANIFEST: FirmwareManifest = FirmwareManifest {
    id: FirmwareManifestId::Gb202R570_144,
    gsp: FW_GB202_GSP_PATH,
    bootloader: FW_GB202_BOOTLOADER_PATH,
    booter_load: None,
    booter_unload: None,
    fmc: Some(FW_GB202_FMC_PATH),
};

/// Validated GB20B `580.178.04` firmware manifest (`fmc` carries `"FGB1"` bundle).
pub const GB20B_FW_MANIFEST: FirmwareManifest = FirmwareManifest {
    id: FirmwareManifestId::Gb20bR580,
    gsp: FW_GB20B_GSP_PATH,
    bootloader: FW_GB20B_BUNDLE_PATH,
    booter_load: None,
    booter_unload: None,
    fmc: Some(FW_GB20B_BUNDLE_PATH),
};

/// Ada Lovelace `AD10x` `570.144` firmware manifest.
pub const AD102_FW_MANIFEST: FirmwareManifest = FirmwareManifest {
    id: FirmwareManifestId::Ad102R570_144,
    gsp: FW_AD102_GSP_PATH,
    bootloader: FW_AD102_BOOTLOADER_PATH,
    booter_load: Some(FW_AD102_BOOTER_LOAD_PATH),
    booter_unload: Some(FW_AD102_BOOTER_UNLOAD_PATH),
    fmc: None,
};

/// Turing `TU10x` (`TU102`/`TU104`/`TU106`) `570.144` firmware manifest.
pub const TU102_FW_MANIFEST: FirmwareManifest = FirmwareManifest {
    id: FirmwareManifestId::Tu102R570_144,
    gsp: FW_TU102_GSP_PATH,
    bootloader: FW_TU102_BOOTLOADER_PATH,
    booter_load: Some(FW_TU102_BOOTER_LOAD_PATH),
    booter_unload: Some(FW_TU102_BOOTER_UNLOAD_PATH),
    fmc: None,
};

/// Turing `TU11x` (`TU116`/`TU117`) `570.144` firmware manifest.
pub const TU116_FW_MANIFEST: FirmwareManifest = FirmwareManifest {
    id: FirmwareManifestId::Tu116R570_144,
    gsp: FW_TU116_GSP_PATH,
    bootloader: FW_TU116_BOOTLOADER_PATH,
    booter_load: Some(FW_TU116_BOOTER_LOAD_PATH),
    booter_unload: Some(FW_TU116_BOOTER_UNLOAD_PATH),
    fmc: None,
};

/// Look up the fixed firmware manifest for a wire `fw_manifest_id`.
#[must_use]
pub const fn firmware_manifest_for_id(id: u32) -> Option<FirmwareManifest> {
    if id == FirmwareManifestId::Ga102R570_144 as u32 {
        Some(GA102_FW_MANIFEST)
    } else if id == FirmwareManifestId::Gb202R570_144 as u32 {
        Some(GB202_FW_MANIFEST)
    } else if id == FirmwareManifestId::Gb20bR580 as u32 {
        Some(GB20B_FW_MANIFEST)
    } else if id == FirmwareManifestId::Ad102R570_144 as u32 {
        Some(AD102_FW_MANIFEST)
    } else if id == FirmwareManifestId::Tu102R570_144 as u32 {
        Some(TU102_FW_MANIFEST)
    } else if id == FirmwareManifestId::Tu116R570_144 as u32 {
        Some(TU116_FW_MANIFEST)
    } else {
        None
    }
}

/// Guest-visible virtual PCI / BAR0 identity profile (kept distinct from host
/// silicon identity so Windows 572.83 / Linux 570.144 guest replies remain
/// bit-for-bit stable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestIdentityProfile {
    pub pci_vendor: u16,
    pub pci_device: u16,
    pub pci_subsys_vendor: u16,
    pub pci_subsys_device: u16,
    pub pci_rev: u8,
    pub bar0_pmc_boot_0: u32,
    pub bar0_pmc_boot_42: u32,
}

/// Validated GA102 RTX 3090 guest-visible identity (matches `mdev_init_pci_cfg`
/// byte-for-byte for Windows 572.83 & Linux 570.144 guest compatibility).
pub const GA102_GUEST_IDENTITY: GuestIdentityProfile = GuestIdentityProfile {
    pci_vendor: PCI_VENDOR_NVIDIA,
    pci_device: PCI_DEVICE_GA102,
    pci_subsys_vendor: 0x1458,
    pci_subsys_device: 0x4044,
    pci_rev: PCI_REV_A1,
    bar0_pmc_boot_0: GA102_PMC_BOOT_0,
    bar0_pmc_boot_42: GA102_PMC_BOOT_42,
};

/// Validated GB202 RTX 5090 guest-visible identity.
pub const GB202_GUEST_IDENTITY: GuestIdentityProfile = GuestIdentityProfile {
    pci_vendor: PCI_VENDOR_NVIDIA,
    pci_device: PCI_DEVICE_GB202,
    pci_subsys_vendor: 0x10de,
    pci_subsys_device: 0x204d,
    pci_rev: PCI_REV_A1,
    bar0_pmc_boot_0: GB202_PMC_BOOT_0,
    bar0_pmc_boot_42: GB202_PMC_BOOT_42,
};

/// Validated GB20B DGX Spark guest-visible identity (`10de:2e12`, subsys `10de:21ec`).
pub const GB20B_GUEST_IDENTITY: GuestIdentityProfile = GuestIdentityProfile {
    pci_vendor: PCI_VENDOR_NVIDIA,
    pci_device: PCI_DEVICE_GB20B,
    pci_subsys_vendor: 0x10de,
    pci_subsys_device: 0x21ec,
    pci_rev: PCI_REV_A1,
    bar0_pmc_boot_0: GB20B_PMC_BOOT_0,
    bar0_pmc_boot_42: GB20B_PMC_BOOT_42,
};

/// Default Ada Lovelace `AD102` (RTX 4090) guest-visible identity.
pub const AD102_GUEST_IDENTITY: GuestIdentityProfile = GuestIdentityProfile {
    pci_vendor: PCI_VENDOR_NVIDIA,
    pci_device: PCI_DEVICE_AD102,
    pci_subsys_vendor: PCI_VENDOR_NVIDIA,
    pci_subsys_device: PCI_DEVICE_AD102,
    pci_rev: PCI_REV_A1,
    bar0_pmc_boot_0: AD102_PMC_BOOT_0,
    bar0_pmc_boot_42: AD102_PMC_BOOT_42,
};

/// Default Turing `TU102` (RTX 2080 Ti) guest-visible identity.
pub const TU102_GUEST_IDENTITY: GuestIdentityProfile = GuestIdentityProfile {
    pci_vendor: PCI_VENDOR_NVIDIA,
    pci_device: PCI_DEVICE_TU102,
    pci_subsys_vendor: PCI_VENDOR_NVIDIA,
    pci_subsys_device: PCI_DEVICE_TU102,
    pci_rev: PCI_REV_A1,
    bar0_pmc_boot_0: TU102_PMC_BOOT_0,
    bar0_pmc_boot_42: TU102_PMC_BOOT_42,
};

/// Static compile-time descriptor for a GPU chip.
///
/// Unsupported chips carry diagnostic identity (`chip_id`, `series`) with
/// `profile: None`, `caps: None`, `fw_manifest: FirmwareManifestId::None`,
/// `regs: None`, and `guest_id: None` so they have ZERO executable authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChipDescriptor {
    pub chip_id: ChipId,
    pub series: GpuSeries,
    pub profile: Option<SupportedProfile>,
    pub caps: Option<ProfileCaps>,
    pub fw_manifest: FirmwareManifestId,
    pub regs: Option<RegMap>,
    pub guest_id: Option<GuestIdentityProfile>,
}

/// Validated static descriptor for GA102 RTX 3090 (`10de:2204`, `570.144`).
pub const GA102_DESCRIPTOR: ChipDescriptor = ChipDescriptor {
    chip_id: ChipId::Ga102,
    series: GpuSeries::Ampere30,
    profile: Some(SupportedProfile::Ga102Rtx3090),
    caps: Some(ProfileCaps {
        series: GpuSeries::Ampere30,
        mmu_format: MmuFormat::GmmuV2,
        boot_protocol: BootProtocol::AmpereBooterHs,
        rpc_abi: RpcAbiVersion::R570_144,
        memory_model: MemoryModel::DiscreteFb,
        gpu_va_bits: 49,
        gpfifo_va_bits: 40,
        dma_mask_bits: 40,
        bar0_min_size: BAR0_SIZE,
        supports_rebar_bar1: true,
    }),
    fw_manifest: FirmwareManifestId::Ga102R570_144,
    regs: Some(GA102_REG_MAP),
    guest_id: Some(GA102_GUEST_IDENTITY),
};

/// Validated static descriptor for GB202 RTX 5090 (`10de:2b85`, `570.144`).
pub const GB202_DESCRIPTOR: ChipDescriptor = ChipDescriptor {
    chip_id: ChipId::Gb202,
    series: GpuSeries::Blackwell50,
    profile: Some(SupportedProfile::Gb202Rtx5090),
    caps: Some(ProfileCaps {
        series: GpuSeries::Blackwell50,
        mmu_format: MmuFormat::GmmuV3,
        boot_protocol: BootProtocol::BlackwellFmc,
        rpc_abi: RpcAbiVersion::R570_144,
        memory_model: MemoryModel::DiscreteFb,
        gpu_va_bits: 57,
        gpfifo_va_bits: 40,
        dma_mask_bits: 52,
        bar0_min_size: GB202_BAR0_SIZE,
        supports_rebar_bar1: true,
    }),
    fw_manifest: FirmwareManifestId::Gb202R570_144,
    regs: Some(GB202_REG_MAP),
    guest_id: Some(GB202_GUEST_IDENTITY),
};

/// Validated static descriptor for GB20B DGX Spark (`10de:2e12`, `580.178.04`, `0FB`).
pub const GB20B_DESCRIPTOR: ChipDescriptor = ChipDescriptor {
    chip_id: ChipId::Gb20b,
    series: GpuSeries::BlackwellSoc,
    profile: Some(SupportedProfile::Gb10DgxSpark),
    caps: Some(ProfileCaps {
        series: GpuSeries::BlackwellSoc,
        mmu_format: MmuFormat::GmmuV3,
        boot_protocol: BootProtocol::BlackwellSec2Cot0Fb,
        rpc_abi: RpcAbiVersion::R580,
        memory_model: MemoryModel::UnifiedZeroFb,
        gpu_va_bits: 57,
        gpfifo_va_bits: 40,
        dma_mask_bits: 40,
        bar0_min_size: GB20B_BAR0_SIZE,
        supports_rebar_bar1: false,
    }),
    fw_manifest: FirmwareManifestId::Gb20bR580,
    regs: Some(GB20B_REG_MAP),
    guest_id: Some(GB20B_GUEST_IDENTITY),
};

/// Static descriptor for Ada Lovelace `AD10x` (`570.144`, GMMU v2, Booter Load/Unload HS).
pub const AD102_DESCRIPTOR: ChipDescriptor = ChipDescriptor {
    chip_id: ChipId::Ad102,
    series: GpuSeries::Ada40,
    profile: Some(SupportedProfile::Ad102Rtx4090),
    caps: Some(ProfileCaps {
        series: GpuSeries::Ada40,
        mmu_format: MmuFormat::GmmuV2,
        boot_protocol: BootProtocol::AdaBooterHs,
        rpc_abi: RpcAbiVersion::R570_144,
        memory_model: MemoryModel::DiscreteFb,
        gpu_va_bits: 49,
        gpfifo_va_bits: 40,
        dma_mask_bits: 40,
        bar0_min_size: BAR0_SIZE,
        supports_rebar_bar1: true,
    }),
    fw_manifest: FirmwareManifestId::Ad102R570_144,
    regs: Some(GA102_REG_MAP),
    guest_id: Some(AD102_GUEST_IDENTITY),
};

/// Static descriptor for Turing `TU10x` (`TU102`/`TU104`/`TU106`, `570.144`, GMMU v2).
pub const TU102_DESCRIPTOR: ChipDescriptor = ChipDescriptor {
    chip_id: ChipId::Tu102,
    series: GpuSeries::Turing20,
    profile: Some(SupportedProfile::Tu102Rtx2080Ti),
    caps: Some(ProfileCaps {
        series: GpuSeries::Turing20,
        mmu_format: MmuFormat::GmmuV2,
        boot_protocol: BootProtocol::TuringGsp,
        rpc_abi: RpcAbiVersion::R570_144,
        memory_model: MemoryModel::DiscreteFb,
        gpu_va_bits: 49,
        gpfifo_va_bits: 40,
        dma_mask_bits: 40,
        bar0_min_size: BAR0_SIZE,
        supports_rebar_bar1: false,
    }),
    fw_manifest: FirmwareManifestId::Tu102R570_144,
    regs: Some(TU102_REG_MAP),
    guest_id: Some(TU102_GUEST_IDENTITY),
};

/// Static descriptor for Turing `TU11x` (`TU116`/`TU117`, `570.144`, GMMU v2).
pub const TU116_DESCRIPTOR: ChipDescriptor = ChipDescriptor {
    chip_id: ChipId::Tu116,
    series: GpuSeries::Turing20,
    profile: Some(SupportedProfile::Tu102Rtx2080Ti),
    caps: Some(ProfileCaps {
        series: GpuSeries::Turing20,
        mmu_format: MmuFormat::GmmuV2,
        boot_protocol: BootProtocol::TuringGsp,
        rpc_abi: RpcAbiVersion::R570_144,
        memory_model: MemoryModel::DiscreteFb,
        gpu_va_bits: 49,
        gpfifo_va_bits: 40,
        dma_mask_bits: 40,
        bar0_min_size: BAR0_SIZE,
        supports_rebar_bar1: false,
    }),
    fw_manifest: FirmwareManifestId::Tu116R570_144,
    regs: Some(TU102_REG_MAP),
    guest_id: Some(TU102_GUEST_IDENTITY),
};

/// Construct a diagnostic-only (non-executable) descriptor for an unsupported chip.
#[must_use]
pub const fn unsupported_chip_descriptor(chip_id: ChipId) -> ChipDescriptor {
    ChipDescriptor {
        chip_id,
        series: chip_series(chip_id),
        profile: None,
        caps: None,
        fw_manifest: FirmwareManifestId::None,
        regs: None,
        guest_id: None,
    }
}

/// Runtime PF resources measured from PCI/hardware (strictly separated from
/// static [`ChipDescriptor`] metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MeasuredPfResources {
    pub bar0_len: u64,
    pub negotiated_bar1_len: u64,
    pub usable_fb_bytes: u64,
}

// ---------------------------------------------------------------------------
// Early PCI candidate prefilter & silicon identity validation
// ---------------------------------------------------------------------------

/// Map an admitted NVIDIA PCI device ID to its expected silicon die ([`ChipId`]).
///
/// Sourced directly from the official NVIDIA Linux `570.144` supported-chips
/// table cross-referenced with `pci.ids` (covering desktop, workstation, server,
/// and mobile `TU10x`/`TU11x`, `GA10x`, `AD10x`, and `GB20x` GPUs that use the
/// `tu102`/`tu116`/`ga102`/`ad102`/`gb202` `570.144` GSP firmware families),
/// plus `0x2e12` (`GB20B` DGX Spark, `580.178.04`).
///
/// Any pre-Turing (Pascal/Volta), datacenter (`GA100`/`GH100`/`GB100`), or
/// post-`570.144` (`GB206`/`GB207`) PCI ID returns `None` and fails closed
/// before unbinding or MMIO access.
#[must_use]
pub const fn pci_expected_chip(pci_device: u16) -> Option<ChipId> {
    match pci_device {
        // TU102 (0x162): TITAN RTX, GeForce RTX 2080 Ti / Rev. A, CMP 50HX,
        // Quadro RTX 6000 / 8000, Tesla T10
        0x1e02 | 0x1e04 | 0x1e07 | 0x1e09 | 0x1e30 | 0x1e36 | 0x1e37 | 0x1e78 => {
            Some(ChipId::Tu102)
        }

        // TU104 (0x164): GeForce RTX 2080 SUPER / 2080 / 2070 SUPER / 2060 (TU104),
        // RTX 2080 / 2080 SUPER / 2070 SUPER Mobile & Max-Q, Quadro RTX 5000 / 4000
        // (Desktop & Mobile), Tesla T4
        0x1e81 | 0x1e82 | 0x1e84 | 0x1e87 | 0x1e89 | 0x1e90 | 0x1e91 | 0x1e93 | 0x1eb0
        | 0x1eb1 | 0x1eb5 | 0x1eb6 | 0x1eb8 | 0x1ec2 | 0x1ec7 | 0x1ed0 | 0x1ed1 | 0x1ed3
        | 0x1ef5 => Some(ChipId::Tu104),

        // TU106 (0x166): GeForce RTX 2070 / 2060 SUPER / 2060 / 2060 12GB / GTX 1650 (TU106),
        // CMP 40HX, RTX 2070 / 2060 Mobile & Max-Q, Quadro RTX 3000 Mobile
        0x1f02 | 0x1f03 | 0x1f06 | 0x1f07 | 0x1f08 | 0x1f0a | 0x1f0b | 0x1f10 | 0x1f11
        | 0x1f12 | 0x1f14 | 0x1f15 | 0x1f36 | 0x1f42 | 0x1f47 | 0x1f50 | 0x1f51 | 0x1f54
        | 0x1f55 | 0x1f76 => Some(ChipId::Tu106),

        // TU116 (0x168): GeForce GTX 1660 Ti / 1660 SUPER / 1660 / 1650 SUPER / 1650 (TU116),
        // CMP 30HX, GTX 1660 Ti / 1650 Ti Mobile
        0x2182 | 0x2184 | 0x2187 | 0x2188 | 0x2189 | 0x2191 | 0x2192 | 0x21c4 | 0x21d1 => {
            Some(ChipId::Tu116)
        }

        // TU117 (0x167): GeForce GTX 1650 / 1630, GTX 1650 Ti / 1650 / MX550 / MX450 Mobile,
        // T1000 / T600 / T400 / T2000 / T1200 / T550 / T500 (Desktop & Mobile)
        0x1f82 | 0x1f83 | 0x1f91 | 0x1f95 | 0x1f96 | 0x1f97 | 0x1f98 | 0x1f99 | 0x1f9c
        | 0x1f9d | 0x1f9f | 0x1fa0 | 0x1fb0 | 0x1fb1 | 0x1fb2 | 0x1fb6 | 0x1fb7 | 0x1fb8
        | 0x1fb9 | 0x1fba | 0x1fbb | 0x1fbc | 0x1fdd | 0x1ff0 | 0x1ff2 | 0x1ff9 => {
            Some(ChipId::Tu117)
        }

        // GA102 (0x172): GeForce RTX 3090 Ti / 3090 / 3080 Ti / 3080 / 3070 Ti (GA102),
        // CMP 90HX, RTX A6000 / A5500 / A5000 / A4500, A40 / A10 / A10G / A10M
        0x2203 | 0x2204 | 0x2206 | 0x2207 | 0x2208 | 0x220a | 0x220d | 0x2216 | 0x2230
        | 0x2231 | 0x2232 | 0x2233 | 0x2235 | 0x2236 | 0x2237 | 0x2238 => Some(ChipId::Ga102),

        // GA103 (0x173): GeForce RTX 3060 Ti (GA103), RTX 3080 Ti Laptop, RTX A5500 Laptop
        0x2414 | 0x2420 | 0x2438 | 0x2460 => Some(ChipId::Ga103),

        // GA104 (0x174): GeForce RTX 3070 Ti / 3070 / 3060 Ti / 3060 (GA104), CMP 70HX,
        // RTX 3080 / 3070 Ti / 3070 Laptop, RTX A4000 / A4000H / A4500 Embedded,
        // RTX A5000 / A4500 / A4000 / A3000 Laptop
        0x2482 | 0x2484 | 0x2486 | 0x2487 | 0x2488 | 0x2489 | 0x248a | 0x249c | 0x249d
        | 0x24a0 | 0x24b0 | 0x24b1 | 0x24b6 | 0x24b7 | 0x24b8 | 0x24b9 | 0x24ba | 0x24bb
        | 0x24c7 | 0x24c9 | 0x24dc | 0x24dd | 0x24e0 | 0x24fa => Some(ChipId::Ga104),

        // GA106 (0x176): GeForce RTX 3060 / 3050 / 3050 OEM, RTX 3060 / 3050 Ti Laptop,
        // RTX A2000 / A2000 12GB
        0x2503 | 0x2504 | 0x2507 | 0x2508 | 0x2520 | 0x2521 | 0x2523 | 0x2531 | 0x2544
        | 0x2560 | 0x2563 | 0x2571 => Some(ChipId::Ga106),

        // GA107 (0x177): GeForce RTX 3050 8GB / 6GB, RTX 3050 Ti / 3050 / 2050 / MX570 Laptop,
        // RTX A2000 / A1000 / A500 / A400 (Desktop/Laptop/Embedded), A2 / A16
        0x2582 | 0x2584 | 0x25a0 | 0x25a2 | 0x25a5 | 0x25a6 | 0x25a7 | 0x25a9 | 0x25aa
        | 0x25ab | 0x25ac | 0x25ad | 0x25b0 | 0x25b2 | 0x25b6 | 0x25b8 | 0x25b9 | 0x25ba
        | 0x25bb | 0x25bc | 0x25bd | 0x25e0 | 0x25e2 | 0x25e5 | 0x25ec | 0x25ed | 0x25f9
        | 0x25fa | 0x25fb => Some(ChipId::Ga107),

        // AD102 (0x192): GeForce RTX 4090 / 4090 D / 4070 Ti SUPER (AD102),
        // RTX 6000 / 5880 / 5000 Ada, L40 / L40S / L20
        0x2684 | 0x2685 | 0x2689 | 0x26b1 | 0x26b2 | 0x26b3 | 0x26b5 | 0x26b9 | 0x26ba => {
            Some(ChipId::Ad102)
        }

        // AD103 (0x193): GeForce RTX 4080 SUPER / 4080 / 4070 Ti SUPER / 4070 (AD103),
        // RTX 4090 Laptop, RTX 5000 Ada Laptop / Embedded
        0x2702 | 0x2704 | 0x2705 | 0x2709 | 0x2717 | 0x2730 | 0x2757 | 0x2770 => {
            Some(ChipId::Ad103)
        }

        // AD104 (0x194): GeForce RTX 4070 Ti / 4070 SUPER / 4070 / 4060 Ti (AD104),
        // RTX 4080 Laptop, RTX 4500 / 4000 / 4000 SFF Ada, L4 / L2,
        // RTX 4000 / 3500 Ada Laptop & Embedded
        0x2782 | 0x2783 | 0x2786 | 0x2788 | 0x27a0 | 0x27b0 | 0x27b1 | 0x27b2 | 0x27b6
        | 0x27b8 | 0x27ba | 0x27bb | 0x27e0 | 0x27fb => Some(ChipId::Ad104),

        // AD106 (0x196): GeForce RTX 4060 Ti 8GB/16GB / 4060 (AD106),
        // RTX 4070 / 3050 A Laptop, RTX 3000 Ada Laptop
        0x2803 | 0x2805 | 0x2808 | 0x2820 | 0x2822 | 0x2838 | 0x2860 => Some(ChipId::Ad106),

        // AD107 (0x197): GeForce RTX 4060, RTX 4060 / 4050 / 3050 A Laptop,
        // RTX 2000 / 2000E Ada, RTX 2000 / 1000 / 500 Ada Laptop & Embedded
        0x2882 | 0x28a0 | 0x28a1 | 0x28a3 | 0x28b0 | 0x28b8 | 0x28b9 | 0x28ba | 0x28bb
        | 0x28e0 | 0x28e1 | 0x28e3 | 0x28f8 => Some(ChipId::Ad107),

        // GB202 (0x1b2): GeForce RTX 5090 / 5090 D, RTX PRO 6000 Blackwell Workstation / Max-Q
        0x2b85 | 0x2b87 | 0x2bb1 | 0x2bb4 => Some(ChipId::Gb202),

        // GB203 (0x1b3): GeForce RTX 5080 / 5070 Ti, RTX 5090 / 5080 Laptop
        0x2c02 | 0x2c05 | 0x2c18 | 0x2c19 | 0x2c58 | 0x2c59 => Some(ChipId::Gb203),

        // GB205 (0x1b5): GeForce RTX 5070, RTX 5070 Ti Laptop
        0x2f04 | 0x2f18 | 0x2f58 => Some(ChipId::Gb205),

        // GB20B (0x1bb): DGX Spark GB10 (0FB unified sysmem)
        PCI_DEVICE_GB20B => Some(ChipId::Gb20b),

        _ => None,
    }
}

/// Pure early PCI prefilter called immediately after BDF lookup and BEFORE
/// power management, driver unbind, BAR1 resize, or MMIO mapping.
///
/// Admits only NVIDIA PCI IDs in [`pci_expected_chip`] (`TU10x`, `TU11x`,
/// `GA10x`, `AD10x`, `GB20x`, and `GB20B`). All other PCI IDs fail closed with
/// zero host side effects.
#[must_use]
pub const fn pci_is_supported_candidate(pci_vendor: u16, pci_device: u16) -> bool {
    pci_vendor == PCI_VENDOR_NVIDIA && pci_expected_chip(pci_device).is_some()
}

/// Inputs to silicon identity detection after BAR0 is legally mapped for read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChipProbeInput {
    pub pci_vendor: u16,
    pub pci_device: u16,
    pub boot0: RegReadState,
    pub boot42: RegReadState,
}

/// Verified detection result bound to a validated [`SupportedProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectedChip {
    pub descriptor: ChipDescriptor,
    pub profile: SupportedProfile,
    pub caps: ProfileCaps,
    pub regs: RegMap,
    pub guest_id: GuestIdentityProfile,
    pub boot0: Boot0Decoded,
    pub boot42: Boot42Decoded,
}

/// Fail-closed detection errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChipDetectError {
    /// PCI vendor/device is not an enabled candidate in this build.
    UnsupportedPciId,
    /// Required identity register (`BOOT_0` or `BOOT_42`) was not read.
    MissingIdentity,
    /// Identity register read failed or returned `0`, `0xffff_ffff`, or `0xbadf_xxxx`.
    InvalidRegisterRead,
    /// `BOOT_0` and `BOOT_42` report contradictory architecture/implementation codes.
    ContradictoryIdentity,
    /// Silicon identity is recognized (or unknown) but has no validated profile.
    UnsupportedSilicon(ChipId),
}

const fn host_derived_guest_id(pci_device: u16, boot0_raw: u32, boot42_raw: u32) -> GuestIdentityProfile {
    GuestIdentityProfile {
        pci_vendor: PCI_VENDOR_NVIDIA,
        pci_device,
        pci_subsys_vendor: PCI_VENDOR_NVIDIA,
        pci_subsys_device: pci_device,
        pci_rev: PCI_REV_A1,
        bar0_pmc_boot_0: boot0_raw,
        bar0_pmc_boot_42: boot42_raw,
    }
}

/// Validate PCI candidate and `BOOT_0` + `BOOT_42` silicon identity.
///
/// Fails closed on:
/// - Any PCI ID outside the enabled candidate set ([`pci_expected_chip`])
/// - Any unread, failed, zero, all-ones, or PRI-sentinel identity register
/// - Contradictory full 10-bit `BOOT_0` (`[28:20]` + bit 8 MSB) vs full 10-bit
///   `BOOT_42[29:20]` (including bit 8 of `BOOT_0` and bit 29 of `BOOT_42`)
/// - Any PCI ID paired with mismatched silicon die (cross-die mismatch fails closed)
pub fn detect_chip(input: &ChipProbeInput) -> Result<DetectedChip, ChipDetectError> {
    if !pci_is_supported_candidate(input.pci_vendor, input.pci_device) {
        return Err(ChipDetectError::UnsupportedPciId);
    }

    let raw_boot0 = match input.boot0 {
        RegReadState::Unread => return Err(ChipDetectError::MissingIdentity),
        RegReadState::Valid(v) if !is_invalid_identity_reg(v) => v,
        RegReadState::ReadFailed | RegReadState::Valid(_) => {
            return Err(ChipDetectError::InvalidRegisterRead);
        }
    };
    let raw_boot42 = match input.boot42 {
        RegReadState::Unread => return Err(ChipDetectError::MissingIdentity),
        RegReadState::Valid(v) if !is_invalid_identity_reg(v) => v,
        RegReadState::ReadFailed | RegReadState::Valid(_) => {
            return Err(ChipDetectError::InvalidRegisterRead);
        }
    };

    let b0 = decode_pmc_boot_0(raw_boot0);
    let b42 = decode_pmc_boot_42(raw_boot42);

    // Contradictory identity evidence MUST fail closed using BOTH full 10-bit
    // codes (`BOOT_0` bit 8 MSB + `[28:20]` vs `BOOT_42[29:20]`).
    if b42.arch_impl_10b != b0.arch_impl_10b {
        return Err(ChipDetectError::ContradictoryIdentity);
    }

    let chip_id = chip_from_arch_impl(b42.arch_impl_10b);
    let Some(expected_chip) = pci_expected_chip(input.pci_device) else {
        return Err(ChipDetectError::UnsupportedPciId);
    };
    if chip_id != expected_chip {
        return Err(ChipDetectError::UnsupportedSilicon(chip_id));
    }

    let (profile, base_desc, regs, guest_id) = match chip_id {
        ChipId::Tu102 | ChipId::Tu104 | ChipId::Tu106 => (
            SupportedProfile::Tu102Rtx2080Ti,
            TU102_DESCRIPTOR,
            TU102_REG_MAP,
            host_derived_guest_id(input.pci_device, b0.raw, b42.raw),
        ),
        ChipId::Tu116 | ChipId::Tu117 => (
            SupportedProfile::Tu102Rtx2080Ti,
            TU116_DESCRIPTOR,
            TU102_REG_MAP,
            host_derived_guest_id(input.pci_device, b0.raw, b42.raw),
        ),
        ChipId::Ga102 | ChipId::Ga103 | ChipId::Ga104 | ChipId::Ga106 | ChipId::Ga107 => (
            SupportedProfile::Ga102Rtx3090,
            GA102_DESCRIPTOR,
            GA102_REG_MAP,
            if input.pci_device == PCI_DEVICE_GA102 {
                GA102_GUEST_IDENTITY
            } else {
                host_derived_guest_id(input.pci_device, b0.raw, b42.raw)
            },
        ),
        ChipId::Ad102 | ChipId::Ad103 | ChipId::Ad104 | ChipId::Ad106 | ChipId::Ad107 => (
            SupportedProfile::Ad102Rtx4090,
            AD102_DESCRIPTOR,
            GA102_REG_MAP,
            host_derived_guest_id(input.pci_device, b0.raw, b42.raw),
        ),
        ChipId::Gb202 | ChipId::Gb203 | ChipId::Gb205 => (
            SupportedProfile::Gb202Rtx5090,
            GB202_DESCRIPTOR,
            GB202_REG_MAP,
            if input.pci_device == PCI_DEVICE_GB202 {
                GB202_GUEST_IDENTITY
            } else {
                host_derived_guest_id(input.pci_device, b0.raw, b42.raw)
            },
        ),
        ChipId::Gb20b => (
            SupportedProfile::Gb10DgxSpark,
            GB20B_DESCRIPTOR,
            GB20B_REG_MAP,
            GB20B_GUEST_IDENTITY,
        ),
        _ => return Err(ChipDetectError::UnsupportedSilicon(chip_id)),
    };
    let descriptor = ChipDescriptor {
        chip_id,
        guest_id: Some(guest_id),
        ..base_desc
    };
    Ok(DetectedChip {
        descriptor,
        profile,
        caps: profile_caps(profile),
        regs,
        guest_id,
        boot0: b0,
        boot42: b42,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines
)]
mod tests {
    use super::*;

    /// Test-only probe lifecycle harness mirroring the exact production
    /// ordering in `kmod/vgpu_rs_kmod.c`:
    /// `pci_candidate` -> `power_lock` -> `release_bound_driver` ->
    /// temporary BAR0 identity page (`begin_identity_probe` -> read `BOOT_0` &
    /// `BOOT_42` -> `end_identity_probe`) -> `detect_chip` + manifest check ->
    /// `try_rebar_bar1` -> `enable_and_map_bar0` -> `check_clean_board` ->
    /// `set_bus_master` -> `request_firmware`.
    trait ProbeLifecycleOps {
        fn pci_vendor_device(&self) -> (u16, u16);
        fn power_lock(&mut self);
        fn release_bound_driver(&mut self);
        fn begin_identity_probe(&mut self) -> bool;
        fn read_id_bar0(&mut self, off: u32) -> RegReadState;
        fn end_identity_probe(&mut self);
        fn try_rebar_bar1(&mut self);
        fn enable_and_map_bar0(&mut self, pramin_base: u32, pramin_size: u32) -> bool;
        fn check_clean_board(&mut self) -> bool;
        fn set_bus_master(&mut self);
        fn request_firmware(&mut self, path: &'static str) -> bool;
    }

    fn run_probe_admission<O: ProbeLifecycleOps>(
        ops: &mut O,
    ) -> Result<DetectedChip, ChipDetectError> {
        let (vendor, device) = ops.pci_vendor_device();
        if !pci_is_supported_candidate(vendor, device) {
            return Err(ChipDetectError::UnsupportedPciId);
        }

        ops.power_lock();
        ops.release_bound_driver();

        if !ops.begin_identity_probe() {
            return Err(ChipDetectError::InvalidRegisterRead);
        }
        let boot0 = ops.read_id_bar0(REG_PMC_BOOT_0);
        let boot42 = ops.read_id_bar0(REG_PMC_BOOT_42);
        ops.end_identity_probe();

        let detected = detect_chip(&ChipProbeInput {
            pci_vendor: vendor,
            pci_device: device,
            boot0,
            boot42,
        })?;

        let Some(fw) = firmware_manifest_for_id(detected.descriptor.fw_manifest as u32) else {
            return Err(ChipDetectError::UnsupportedSilicon(
                detected.descriptor.chip_id,
            ));
        };

        // ReBAR runs ONLY after silicon identity and manifest validation pass.
        if detected.caps.supports_rebar_bar1 {
            ops.try_rebar_bar1();
        }
        if !ops.enable_and_map_bar0(detected.regs.pramin_base, detected.regs.pramin_size) {
            return Err(ChipDetectError::InvalidRegisterRead);
        }
        if !ops.check_clean_board() {
            return Err(ChipDetectError::InvalidRegisterRead);
        }

        ops.set_bus_master();
        if !ops.request_firmware(fw.gsp) || !ops.request_firmware(fw.bootloader) {
            return Err(ChipDetectError::InvalidRegisterRead);
        }
        if let Some(load) = fw.booter_load {
            if !ops.request_firmware(load) {
                return Err(ChipDetectError::InvalidRegisterRead);
            }
        }
        if let Some(unload) = fw.booter_unload {
            if !ops.request_firmware(unload) {
                return Err(ChipDetectError::InvalidRegisterRead);
            }
        }
        if let Some(fmc) = fw.fmc {
            if !ops.request_firmware(fmc) {
                return Err(ChipDetectError::InvalidRegisterRead);
            }
        }
        Ok(detected)
    }

    #[test]
    fn boot0_and_boot42_decoders_preserve_full_10bit_codes_and_reject_contradictions() {
        // Real GA102 RTX 3090 fixture.
        let b0 = decode_pmc_boot_0(GA102_PMC_BOOT_0);
        let b42 = decode_pmc_boot_42(GA102_PMC_BOOT_42);
        assert_eq!(b0.arch_impl_9b, 0x172);
        assert_eq!(b0.arch_impl_10b, 0x172);
        assert_eq!(b0.major_rev, 0xa);
        assert_eq!(b0.minor_rev, 0x1);
        assert_eq!(b42.arch_6b, 0x17);
        assert_eq!(b42.impl_4b, 0x2);
        assert_eq!(b42.arch_impl_10b, 0x172);
        assert_eq!(b42.major_rev, 0xa);
        assert_eq!(b42.minor_rev, 0x1);

        // Two BOOT_0 values differing ONLY in bit 8 (ARCHITECTURE_1 MSB) MUST decode differently!
        let b0_bit8 = decode_pmc_boot_0(GA102_PMC_BOOT_0 | (1u32 << 8));
        assert_eq!(b0_bit8.arch_impl_9b, 0x172);
        assert_eq!(b0_bit8.arch_impl_10b, 0x372);
        assert_ne!(b0.arch_impl_10b, b0_bit8.arch_impl_10b);

        // Passing the bit-8-flipped BOOT_0 alongside unchanged GA102 BOOT_42 MUST fail closed!
        let err_b0_bit8 = detect_chip(&ChipProbeInput {
            pci_vendor: PCI_VENDOR_NVIDIA,
            pci_device: PCI_DEVICE_GA102,
            boot0: RegReadState::Valid(GA102_PMC_BOOT_0 | (1u32 << 8)),
            boot42: RegReadState::Valid(GA102_PMC_BOOT_42),
        })
        .unwrap_err();
        assert_eq!(err_b0_bit8, ChipDetectError::ContradictoryIdentity);

        // Two BOOT_42 values differing ONLY in bit 29 MUST decode differently!
        let b42_bit29 = decode_pmc_boot_42(GA102_PMC_BOOT_42 | (1u32 << 29));
        assert_ne!(b42.arch_6b, b42_bit29.arch_6b);
        assert_ne!(b42.arch_impl_10b, b42_bit29.arch_impl_10b);
        assert_eq!(b42_bit29.arch_6b, 0x37);
        assert_eq!(b42_bit29.arch_impl_10b, 0x372);

        // Passing the bit-29-flipped BOOT_42 alongside valid GA102 BOOT_0 MUST fail closed!
        let err = detect_chip(&ChipProbeInput {
            pci_vendor: PCI_VENDOR_NVIDIA,
            pci_device: PCI_DEVICE_GA102,
            boot0: RegReadState::Valid(GA102_PMC_BOOT_0),
            boot42: RegReadState::Valid(GA102_PMC_BOOT_42 | (1u32 << 29)),
        })
        .unwrap_err();
        assert_eq!(err, ChipDetectError::ContradictoryIdentity);

        // Passing BOTH bit-8-flipped BOOT_0 and bit-29-flipped BOOT_42 agrees on 0x372 (Unknown)
        // and MUST still fail closed as UnsupportedSilicon(Unknown).
        let err_both = detect_chip(&ChipProbeInput {
            pci_vendor: PCI_VENDOR_NVIDIA,
            pci_device: PCI_DEVICE_GA102,
            boot0: RegReadState::Valid(GA102_PMC_BOOT_0 | (1u32 << 8)),
            boot42: RegReadState::Valid(GA102_PMC_BOOT_42 | (1u32 << 29)),
        })
        .unwrap_err();
        assert_eq!(err_both, ChipDetectError::UnsupportedSilicon(ChipId::Unknown));

        // Blackwell GB202 (0x1b2) BOOT_42 decodes cleanly as diagnostic ChipId::Gb202
        // with series Blackwell50 and ZERO executable profile.
        let gb202_b42 = decode_pmc_boot_42(0x1b2a_1000);
        assert_eq!(gb202_b42.arch_6b, 0x1b);
        assert_eq!(gb202_b42.impl_4b, 0x2);
        assert_eq!(chip_from_arch_impl(gb202_b42.arch_impl_10b), ChipId::Gb202);
        let gb_desc = unsupported_chip_descriptor(ChipId::Gb202);
        assert_eq!(gb_desc.series, GpuSeries::Blackwell50);
        assert_eq!(gb_desc.profile, None);
        assert_eq!(gb_desc.regs, None);
        assert_eq!(gb_desc.fw_manifest, FirmwareManifestId::None);

        // Unread, ReadFailed, zero, all-ones, and PRI-error register states fail closed.
        for bad_state in [
            RegReadState::Unread,
            RegReadState::ReadFailed,
            RegReadState::Valid(0),
            RegReadState::Valid(u32::MAX),
            RegReadState::Valid(0xbadf_0000),
            RegReadState::Valid(0xbadf_6003),
        ] {
            assert!(
                detect_chip(&ChipProbeInput {
                    pci_vendor: PCI_VENDOR_NVIDIA,
                    pci_device: PCI_DEVICE_GA102,
                    boot0: bad_state,
                    boot42: RegReadState::Valid(GA102_PMC_BOOT_42),
                })
                .is_err()
            );
            assert!(
                detect_chip(&ChipProbeInput {
                    pci_vendor: PCI_VENDOR_NVIDIA,
                    pci_device: PCI_DEVICE_GA102,
                    boot0: RegReadState::Valid(GA102_PMC_BOOT_0),
                    boot42: bad_state,
                })
                .is_err()
            );
        }
    }

    #[test]
    fn fake_probe_backend_zero_side_effects_on_unsupported_cards_and_silicon_mismatch() {
        struct FakeProbe {
            vendor: u16,
            device: u16,
            boot0: RegReadState,
            boot42: RegReadState,
            clean_board: bool,
            power_locks: u32,
            unbinds: u32,
            id_probe_begins: u32,
            id_probe_ends: u32,
            resizes: u32,
            perm_bar0_enables: u32,
            mapped_pramin_base: u32,
            mapped_pramin_size: u32,
            mmio_reads: u32,
            clean_checks: u32,
            bus_master_enables: u32,
            fw_requests: u32,
            seq: [u8; 16],
            seq_len: usize,
        }
        impl FakeProbe {
            fn new(vendor: u16, device: u16, boot0: RegReadState, boot42: RegReadState) -> Self {
                Self {
                    vendor,
                    device,
                    boot0,
                    boot42,
                    clean_board: true,
                    power_locks: 0,
                    unbinds: 0,
                    id_probe_begins: 0,
                    id_probe_ends: 0,
                    resizes: 0,
                    perm_bar0_enables: 0,
                    mapped_pramin_base: 0,
                    mapped_pramin_size: 0,
                    mmio_reads: 0,
                    clean_checks: 0,
                    bus_master_enables: 0,
                    fw_requests: 0,
                    seq: [0; 16],
                    seq_len: 0,
                }
            }
            fn rec(&mut self, tag: u8) {
                if self.seq_len < self.seq.len() {
                    self.seq[self.seq_len] = tag;
                    self.seq_len += 1;
                }
            }
        }
        impl ProbeLifecycleOps for FakeProbe {
            fn pci_vendor_device(&self) -> (u16, u16) {
                (self.vendor, self.device)
            }
            fn power_lock(&mut self) {
                self.power_locks += 1;
                self.rec(1);
            }
            fn release_bound_driver(&mut self) {
                self.unbinds += 1;
                self.rec(2);
            }
            fn begin_identity_probe(&mut self) -> bool {
                self.id_probe_begins += 1;
                self.rec(3);
                true
            }
            fn read_id_bar0(&mut self, off: u32) -> RegReadState {
                self.mmio_reads += 1;
                match off {
                    REG_PMC_BOOT_0 => self.boot0,
                    REG_PMC_BOOT_42 => self.boot42,
                    _ => RegReadState::ReadFailed,
                }
            }
            fn end_identity_probe(&mut self) {
                self.id_probe_ends += 1;
                self.rec(4);
            }
            fn try_rebar_bar1(&mut self) {
                self.resizes += 1;
                self.rec(5);
            }
            fn enable_and_map_bar0(&mut self, pramin_base: u32, pramin_size: u32) -> bool {
                self.perm_bar0_enables += 1;
                self.mapped_pramin_base = pramin_base;
                self.mapped_pramin_size = pramin_size;
                self.rec(6);
                true
            }
            fn check_clean_board(&mut self) -> bool {
                self.clean_checks += 1;
                self.rec(7);
                self.clean_board
            }
            fn set_bus_master(&mut self) {
                self.bus_master_enables += 1;
                self.rec(8);
            }
            fn request_firmware(&mut self, _path: &'static str) -> bool {
                self.fw_requests += 1;
                self.rec(9);
                true
            }
        }

        // 1. Known unsupported PCI IDs across Pascal GP102, datacenter GA100,
        //    post-570.144 GB206, and non-NVIDIA MUST trigger ZERO
        //    power locks, ZERO unbinds, ZERO resizes, ZERO MMIO ops, ZERO FW loads!
        for &(ven, dev) in &[
            (0x10deu16, 0x1b06u16), // GeForce GTX 1080 Ti (GP102 Pascal)
            (0x10deu16, 0x20b0u16), // A100 (GA100 datacenter)
            (0x10deu16, 0x2d04u16), // RTX 5060 Ti (GB206 — post-570.144)
            (0x8086u16, 0x2204u16), // non-NVIDIA vendor with matching device ID
        ] {
            let mut p = FakeProbe::new(
                ven,
                dev,
                RegReadState::Valid(GA102_PMC_BOOT_0),
                RegReadState::Valid(GA102_PMC_BOOT_42),
            );
            assert_eq!(run_probe_admission(&mut p), Err(ChipDetectError::UnsupportedPciId));
            assert_eq!(p.power_locks, 0);
            assert_eq!(p.unbinds, 0);
            assert_eq!(p.id_probe_begins, 0);
            assert_eq!(p.id_probe_ends, 0);
            assert_eq!(p.resizes, 0);
            assert_eq!(p.perm_bar0_enables, 0);
            assert_eq!(p.mmio_reads, 0);
            assert_eq!(p.clean_checks, 0);
            assert_eq!(p.bus_master_enables, 0);
            assert_eq!(p.fw_requests, 0);
        }

        // 2. Valid PCI ID (10de:2204) with mismatched or contradictory silicon
        //    MUST fail closed BEFORE any BAR1 resize, permanent BAR0 map,
        //    clean-board check, bus-master enable, or firmware request!
        for &(b0, b42, expect) in &[
            (0xbb20_00a1u32, 0x1b2a_1000u32, ChipDetectError::UnsupportedSilicon(ChipId::Gb202)),
            (0xb740_00a1u32, 0x174a_1000u32, ChipDetectError::UnsupportedSilicon(ChipId::Ga104)),
            (GA102_PMC_BOOT_0 | (1u32 << 8), GA102_PMC_BOOT_42, ChipDetectError::ContradictoryIdentity),
            (GA102_PMC_BOOT_0, GA102_PMC_BOOT_42 | (1u32 << 29), ChipDetectError::ContradictoryIdentity),
        ] {
            let mut p = FakeProbe::new(
                PCI_VENDOR_NVIDIA,
                PCI_DEVICE_GA102,
                RegReadState::Valid(b0),
                RegReadState::Valid(b42),
            );
            assert_eq!(run_probe_admission(&mut p), Err(expect));
            assert_eq!(p.id_probe_begins, 1);
            assert_eq!(p.id_probe_ends, 1);
            assert_eq!(p.mmio_reads, 2);
            assert_eq!(p.resizes, 0);
            assert_eq!(p.perm_bar0_enables, 0);
            assert_eq!(p.clean_checks, 0);
            assert_eq!(p.bus_master_enables, 0);
            assert_eq!(p.fw_requests, 0);
        }

        // 3. Dirty board fails closed BEFORE bus mastering or firmware requests.
        let mut dirty_p = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            PCI_DEVICE_GA102,
            RegReadState::Valid(GA102_PMC_BOOT_0),
            RegReadState::Valid(GA102_PMC_BOOT_42),
        );
        dirty_p.clean_board = false;
        assert_eq!(
            run_probe_admission(&mut dirty_p),
            Err(ChipDetectError::InvalidRegisterRead)
        );
        assert_eq!(dirty_p.clean_checks, 1);
        assert_eq!(dirty_p.bus_master_enables, 0);
        assert_eq!(dirty_p.fw_requests, 0);

        // 4. Valid GA102 RTX 3090 runs exact order:
        //    power_lock -> unbind -> id_probe -> end_id_probe -> rebar ->
        //    perm_map(descriptor geometry) -> clean_check -> bus_master -> 4x fw.
        let mut ok_p = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            PCI_DEVICE_GA102,
            RegReadState::Valid(GA102_PMC_BOOT_0),
            RegReadState::Valid(GA102_PMC_BOOT_42),
        );
        let det = run_probe_admission(&mut ok_p).unwrap();
        assert_eq!(det.profile, SupportedProfile::Ga102Rtx3090);
        assert_eq!(det.regs, GA102_REG_MAP);
        assert_eq!(det.guest_id, GA102_GUEST_IDENTITY);
        assert_eq!(ok_p.id_probe_begins, 1);
        assert_eq!(ok_p.id_probe_ends, 1);
        assert_eq!(ok_p.mmio_reads, 2);
        assert_eq!(ok_p.resizes, 1);
        assert_eq!(ok_p.perm_bar0_enables, 1);
        assert_eq!(ok_p.mapped_pramin_base, GA102_REG_MAP.pramin_base);
        assert_eq!(ok_p.mapped_pramin_size, GA102_REG_MAP.pramin_size);
        assert_eq!(ok_p.clean_checks, 1);
        assert_eq!(ok_p.bus_master_enables, 1);
        assert_eq!(ok_p.fw_requests, 4);
        assert_eq!(&ok_p.seq[..ok_p.seq_len], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9]);

        // 5. Valid GB202 RTX 5090 (10de:2b85 + 0x1b2) loads 3 FW blobs (gsp, bootloader, fmc).
        let mut ok_gb = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            PCI_DEVICE_GB202,
            RegReadState::Valid(GB202_PMC_BOOT_0),
            RegReadState::Valid(GB202_PMC_BOOT_42),
        );
        let det_gb = run_probe_admission(&mut ok_gb).unwrap();
        assert_eq!(det_gb.profile, SupportedProfile::Gb202Rtx5090);
        assert_eq!(det_gb.regs, GB202_REG_MAP);
        assert_eq!(det_gb.guest_id, GB202_GUEST_IDENTITY);
        assert_eq!(ok_gb.fw_requests, 3);

        // Cross-pair (10de:2b85 with GA102 silicon) MUST fail closed!
        let mut cross_p = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            PCI_DEVICE_GB202,
            RegReadState::Valid(GA102_PMC_BOOT_0),
            RegReadState::Valid(GA102_PMC_BOOT_42),
        );
        assert_eq!(
            run_probe_admission(&mut cross_p),
            Err(ChipDetectError::UnsupportedSilicon(ChipId::Ga102))
        );
        // 6. Valid GB20B DGX Spark (10de:2e12 + 0x1bb): NO ReBAR, NO PRAMIN, 3 manifest entries (gsp + bundle).
        let mut ok_spark = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            PCI_DEVICE_GB20B,
            RegReadState::Valid(GB20B_PMC_BOOT_0),
            RegReadState::Valid(GB20B_PMC_BOOT_42),
        );
        let det_spark = run_probe_admission(&mut ok_spark).unwrap();
        assert_eq!(det_spark.profile, SupportedProfile::Gb10DgxSpark);
        assert_eq!(det_spark.regs, GB20B_REG_MAP);
        assert_eq!(det_spark.guest_id, GB20B_GUEST_IDENTITY);
        assert_eq!(ok_spark.resizes, 0);
        assert_eq!(ok_spark.mapped_pramin_base, 0);
        assert_eq!(ok_spark.mapped_pramin_size, 0);
        assert_eq!(ok_spark.fw_requests, 3);

        // Cross-pair (10de:2e12 with GB202 silicon) MUST fail closed!
        let mut cross_spark = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            PCI_DEVICE_GB20B,
            RegReadState::Valid(GB202_PMC_BOOT_0),
            RegReadState::Valid(GB202_PMC_BOOT_42),
        );
        assert_eq!(
            run_probe_admission(&mut cross_spark),
            Err(ChipDetectError::UnsupportedSilicon(ChipId::Gb202))
        );
        assert_eq!(cross_spark.resizes, 0);
        assert_eq!(cross_spark.bus_master_enables, 0);
        assert_eq!(cross_spark.fw_requests, 0);

        // 7. Family-level TU10x/TU11x, GA10x, AD10x & GB20x SKUs resolve to their family profile with
        //    host-derived guest identity while still rejecting cross-die mismatches.
        for &(dev, b0, b42, expect_chip, expect_profile, expect_fw_cnt) in &[
            (0x1e04u16, 0x1620_00a1u32, 0x162a_1000u32, ChipId::Tu102, SupportedProfile::Tu102Rtx2080Ti, 4u32), // RTX 2080 Ti
            (0x1ed3u16, 0x1640_00a1u32, 0x164a_1000u32, ChipId::Tu104, SupportedProfile::Tu102Rtx2080Ti, 4u32), // RTX 2080 SUPER Max-Q
            (0x1eb8u16, 0x1640_00a1u32, 0x164a_1000u32, ChipId::Tu104, SupportedProfile::Tu102Rtx2080Ti, 4u32), // Tesla T4
            (0x1f06u16, 0x1660_00a1u32, 0x166a_1000u32, ChipId::Tu106, SupportedProfile::Tu102Rtx2080Ti, 4u32), // RTX 2060 SUPER
            (0x2182u16, 0x1680_00a1u32, 0x168a_1000u32, ChipId::Tu116, SupportedProfile::Tu102Rtx2080Ti, 4u32), // GTX 1660 Ti
            (0x1f82u16, 0x1670_00a1u32, 0x167a_1000u32, ChipId::Tu117, SupportedProfile::Tu102Rtx2080Ti, 4u32), // GTX 1650
            (0x2206u16, 0x1720_00a1u32, 0x172a_1000u32, ChipId::Ga102, SupportedProfile::Ga102Rtx3090, 4u32), // RTX 3080
            (0x2414u16, 0x1730_00a1u32, 0x173a_1000u32, ChipId::Ga103, SupportedProfile::Ga102Rtx3090, 4u32), // RTX 3060 Ti GA103
            (0x2484u16, 0x1740_00a1u32, 0x174a_1000u32, ChipId::Ga104, SupportedProfile::Ga102Rtx3090, 4u32), // RTX 3070
            (0x2504u16, 0x1760_00a1u32, 0x176a_1000u32, ChipId::Ga106, SupportedProfile::Ga102Rtx3090, 4u32), // RTX 3060 LHR
            (0x2584u16, 0x1770_00a1u32, 0x177a_1000u32, ChipId::Ga107, SupportedProfile::Ga102Rtx3090, 4u32), // RTX 3050 6GB
            (0x25a0u16, 0x1770_00a1u32, 0x177a_1000u32, ChipId::Ga107, SupportedProfile::Ga102Rtx3090, 4u32), // RTX 3050 Ti Mobile
            (0x2684u16, 0x1920_00a1u32, 0x192a_1000u32, ChipId::Ad102, SupportedProfile::Ad102Rtx4090, 4u32), // RTX 4090
            (0x2704u16, 0x1930_00a1u32, 0x193a_1000u32, ChipId::Ad103, SupportedProfile::Ad102Rtx4090, 4u32), // RTX 4080
            (0x2786u16, 0x1940_00a1u32, 0x194a_1000u32, ChipId::Ad104, SupportedProfile::Ad102Rtx4090, 4u32), // RTX 4070
            (0x2803u16, 0x1960_00a1u32, 0x196a_1000u32, ChipId::Ad106, SupportedProfile::Ad102Rtx4090, 4u32), // RTX 4060 Ti
            (0x2882u16, 0x1970_00a1u32, 0x197a_1000u32, ChipId::Ad107, SupportedProfile::Ad102Rtx4090, 4u32), // RTX 4060
            (0x28a3u16, 0x1970_00a1u32, 0x197a_1000u32, ChipId::Ad107, SupportedProfile::Ad102Rtx4090, 4u32), // RTX 3050 A Laptop (AD107M)
            (0x2bb1u16, 0x1b20_00a1u32, 0x1b2a_1000u32, ChipId::Gb202, SupportedProfile::Gb202Rtx5090, 3u32), // RTX PRO 6000
            (0x2c02u16, 0x1b30_00a1u32, 0x1b3a_1000u32, ChipId::Gb203, SupportedProfile::Gb202Rtx5090, 3u32), // RTX 5080
            (0x2f04u16, 0x1b50_00a1u32, 0x1b5a_1000u32, ChipId::Gb205, SupportedProfile::Gb202Rtx5090, 3u32), // RTX 5070
        ] {
            let mut fp = FakeProbe::new(
                PCI_VENDOR_NVIDIA,
                dev,
                RegReadState::Valid(b0),
                RegReadState::Valid(b42),
            );
            let det = run_probe_admission(&mut fp).unwrap();
            assert_eq!(det.descriptor.chip_id, expect_chip);
            assert_eq!(det.profile, expect_profile);
            assert_eq!(det.guest_id.pci_device, dev);
            assert_eq!(det.guest_id.bar0_pmc_boot_0, b0);
            assert_eq!(det.guest_id.bar0_pmc_boot_42, b42);
            assert_eq!(fp.fw_requests, expect_fw_cnt);
        }

        // Cross-die mismatch within the same family (RTX 5080 PCI ID 0x2c02 on GB202 silicon)
        // MUST fail closed!
        let mut cross_5080 = FakeProbe::new(
            PCI_VENDOR_NVIDIA,
            0x2c02,
            RegReadState::Valid(GB202_PMC_BOOT_0),
            RegReadState::Valid(GB202_PMC_BOOT_42),
        );
        assert_eq!(
            run_probe_admission(&mut cross_5080),
            Err(ChipDetectError::UnsupportedSilicon(ChipId::Gb202))
        );
        assert_eq!(cross_5080.fw_requests, 0);
    }
}
