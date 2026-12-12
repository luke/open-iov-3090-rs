//! GA104 (`RTX 3070 Ti`, `570.144`) silicon identity.
//!
//! GA104 shares the GA102 HAL and the GA100-family GSP firmware bundle
//! bit-for-bit: in linux-firmware `nvidia/ga104/gsp` is a symlink to
//! `nvidia/ga102/gsp`, and the NVIDIA open kernel modules dispatch GA104 to the
//! GA102 implementations. Only the PCI identity and the
//! `PMC_BOOT_0` / `PMC_BOOT_42` architecture-implementation values differ, so
//! the register map, GMMU geometry (`v2`, 49-bit VA) and firmware manifest are
//! re-exported from [`crate::ga102`] rather than duplicated.
//!
//! The three identity values below were originally taken from the die-level
//! constants and **measured on an ASUS GA104 RTX 3070 Ti on 2026-12-11**
//! (`PCI 0000:0a:00.0`, driver `590.48.01`, kernel `6.18.52`): the live BAR0
//! read returned exactly `PMC_BOOT_0 = 0xb740_00a1` and
//! `PMC_BOOT_42 = 0x174a_1000`, arch-impl `0x174` in both. They are still
//! *verified* at runtime, not trusted: [`crate::chip::detect_chip`] decodes the
//! live registers and fails closed unless the silicon reports arch-impl `0x174`
//! **and** the PCI ID is an admitted GA104 SKU, so a wrong constant can only
//! ever refuse the card, never claim it.

/// GA104 (RTX 3070 Ti, `GA104-400`) PCI device ID (`0x2482`).
pub const PCI_DEVICE_GA104_RTX3070TI: u16 = 0x2482;

/// GA104 architecture/implementation code in `PMC_BOOT_0[28:20]` (`0x174`).
pub const GA104_ARCH_IMPL: u32 = 0x174;

/// Expected GA104 `NV_PMC_BOOT_0` (`0xb740_00a1`, rev `A1`).
///
/// Guest-visible only (the host claim path re-reads silicon and compares the
/// decoded arch-impl code, never this constant).
pub const GA104_PMC_BOOT_0: u32 = 0xb740_00a1;

/// Expected GA104 `NV_PMC_BOOT_42` (`0x174a_1000`), used for HAL selection.
pub const GA104_PMC_BOOT_42: u32 = 0x174a_1000;

/// ASUS subsystem vendor ID (`0x1043`) as reported by this board.
pub const PCI_SUBSYS_GA104_ASUS: u16 = 0x1043;

/// ASUS TUF/ROG RTX 3070 Ti subsystem device ID (`0x8813`).
pub const PCI_SUBSYS_DEV_GA104_3070TI: u16 = 0x8813;

/// Returns `true` when a live `NV_PMC_BOOT_0` read reports GA104 silicon
/// (arch-impl `0x174`) and is not a PRI-error sentinel.
///
/// This is the GA104 analogue of [`crate::ga102::is_ga102_boot0`]; it is the
/// only value the clean-board gate trusts, so a mis-fused or unreadable card
/// fails closed instead of being claimed as GA104.
#[must_use]
pub const fn is_ga104_boot0(pmc_boot_0: u32) -> bool {
    !crate::ga102::is_pri_error(pmc_boot_0)
        && crate::ga102::extract_arch_impl(pmc_boot_0) == GA104_ARCH_IMPL
}
