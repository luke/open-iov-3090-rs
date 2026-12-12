//! GA104 (RTX 3070 Ti) admission, descriptor parity, and fail-closed behaviour.
//!
//! GA104 shares the GA102 HAL and firmware bundle, so it is admitted by the
//! same detection path with its own PCI ID and its own `PMC_BOOT_0` /
//! `PMC_BOOT_42` arch-impl (`0x174`). These tests pin both directions: the
//! card is claimed when the silicon really is GA104, and *refused* on every
//! mismatch, including the plain RTX 3070 SKU that remains unsupported.

use vgpu_core::arch::SupportedProfile;
use vgpu_hw::chip::{
    ChipDetectError, ChipId, ChipProbeInput, RegReadState, detect_chip, pci_is_supported_candidate,
};
use vgpu_hw::ga102::{GA102_PMC_BOOT_0, GA102_PMC_BOOT_42, PCI_DEVICE_GA102};
use vgpu_hw::ga104::{
    GA104_PMC_BOOT_0, GA104_PMC_BOOT_42, PCI_DEVICE_GA104_RTX3070TI,
};
use vgpu_hw::gb202::{GB202_PMC_BOOT_0, GB202_PMC_BOOT_42};

fn probe(dev: u16, boot0: u32, boot42: u32) -> ChipProbeInput {
    ChipProbeInput {
        pci_vendor: 0x10de,
        pci_device: dev,
        boot0: RegReadState::Valid(boot0),
        boot42: RegReadState::Valid(boot42),
    }
}

#[test]
fn rtx_3070_ti_is_admitted() {
    assert!(pci_is_supported_candidate(0x10de, PCI_DEVICE_GA104_RTX3070TI));
}

#[test]
fn ga104_detects_as_its_own_profile() {
    let det = detect_chip(&probe(
        PCI_DEVICE_GA104_RTX3070TI,
        GA104_PMC_BOOT_0,
        GA104_PMC_BOOT_42,
    ))
    .expect("GA104 silicon must be admitted");

    assert_eq!(det.profile, SupportedProfile::Ga104Rtx3070Ti);
    assert_eq!(det.descriptor.chip_id, ChipId::Ga104);
    assert_eq!(det.descriptor.profile, Some(SupportedProfile::Ga104Rtx3070Ti));

    // Guest identity reports the card as itself, not as a GA102.
    assert_eq!(det.guest_id.pci_device, PCI_DEVICE_GA104_RTX3070TI);
    assert_eq!(det.guest_id.bar0_pmc_boot_0, GA104_PMC_BOOT_0);

    // GMMU geometry and boot protocol are shared with GA102.
    assert_eq!(det.caps.gpu_va_bits, 49);
    assert_eq!(
        det.descriptor.fw_manifest,
        vgpu_hw::chip::FirmwareManifestId::Ga102R570_144
    );
    assert_eq!(det.regs.pmc_boot_0, 0x0000_0000);
}

#[test]
fn plain_rtx_3070_stays_refused() {
    // 0x2484 (RTX 3070) is the same die but is NOT an admitted SKU yet.
    assert!(!pci_is_supported_candidate(0x10de, 0x2484));
    assert_eq!(
        detect_chip(&probe(0x2484, GA104_PMC_BOOT_0, GA104_PMC_BOOT_42)),
        Err(ChipDetectError::UnsupportedPciId)
    );
}

#[test]
fn ga104_pci_id_with_ga102_silicon_fails_closed() {
    assert_eq!(
        detect_chip(&probe(
            PCI_DEVICE_GA104_RTX3070TI,
            GA102_PMC_BOOT_0,
            GA102_PMC_BOOT_42
        )),
        Err(ChipDetectError::UnsupportedSilicon(ChipId::Ga102))
    );
}

#[test]
fn ga104_pci_id_with_gb202_silicon_fails_closed() {
    assert_eq!(
        detect_chip(&probe(
            PCI_DEVICE_GA104_RTX3070TI,
            GB202_PMC_BOOT_0,
            GB202_PMC_BOOT_42
        )),
        Err(ChipDetectError::UnsupportedSilicon(ChipId::Gb202))
    );
}

#[test]
fn ga104_pci_id_with_unreadable_identity_fails_closed() {
    let mut p = probe(PCI_DEVICE_GA104_RTX3070TI, GA104_PMC_BOOT_0, GA104_PMC_BOOT_42);
    p.boot0 = RegReadState::Unread;
    assert_eq!(detect_chip(&p), Err(ChipDetectError::MissingIdentity));

    let mut p = probe(PCI_DEVICE_GA104_RTX3070TI, GA104_PMC_BOOT_0, GA104_PMC_BOOT_42);
    p.boot0 = RegReadState::Valid(0xffff_ffff);
    assert_eq!(detect_chip(&p), Err(ChipDetectError::InvalidRegisterRead));
}

#[test]
fn ga102_admission_is_unchanged() {
    // The existing reference path must keep working bit-for-bit.
    let det = detect_chip(&probe(PCI_DEVICE_GA102, GA102_PMC_BOOT_0, GA102_PMC_BOOT_42))
        .expect("GA102 must still be admitted");
    assert_eq!(det.profile, SupportedProfile::Ga102Rtx3090);
}
