//! Verus-verified GPU series catalog and closed executable profile boundary.
//!
//! Architecture & security design (PR #5 multi-GPU preparation):
//! - Diagnostic series/architecture metadata (`GpuSeries`, `MmuFormat`,
//!   `BootProtocol`, `RpcAbiVersion`) is strictly separated from executable
//!   authorization (`SupportedProfile`).
//! - `SupportedProfile` is a closed enum with ONE validated variant in PR #5:
//!   [`SupportedProfile::Ga102Rtx3090`] (`VGPU_PROFILE_GA102_RTX3090 == 1`).
//!   Unsupported cards (RTX 20xx Turing, other 30xx Ampere SKUs, 40xx Ada,
//!   50xx Blackwell GB20x, future 60xx) resolve to `None` (`VGPU_PROFILE_NONE == 0`)
//!   and NEVER authorize any operation.
//! - Every profile-gated policy function proves:
//!   1. `None` (`VGPU_PROFILE_NONE`) is unconditionally fail-closed (`false` / `Deny` / `None`).
//!   2. `Some(SupportedProfile::Ga102Rtx3090)` equals the baseline `b8e7397` GA102
//!      classifier/runlist/CE/VA predicates bit-for-bit on every input.
#![allow(missing_docs)]

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::allowlist::{spec_classify_alloc_class, spec_engine_runlist_allowed};
use crate::allowlist::{Action, classify_alloc_class, engine_runlist_allowed};
use crate::ce_precopy::{is_ce_class, shadow_launch_dma_valid};
#[cfg(verus_keep_ghost)]
use crate::rpc_med::spec_classify_alloc_class as spec_classify_alloc_kind;
use crate::rpc_med::{
    AllocClassKind, classify_alloc_class as classify_alloc_kind, shadow_chan_child_allowed,
};

verus! {

/// Wire/FFI profile ID representing **no executable authority** (fail-closed).
pub const VGPU_PROFILE_NONE: u32 = 0u32;

/// Wire/FFI profile ID for the validated GA102 RTX 3090 (`570.144`) profile.
pub const VGPU_PROFILE_GA102_RTX3090: u32 = 1u32;

/// GA102 GMMU v2 49-bit GPU virtual address upper limit (`1 << 49`).
pub const GA102_VA_DOMAIN_LIMIT: u64 = 1u64 << 49u64;

/// Diagnostic NVIDIA GeForce/RTX product series (informational only; carries
/// ZERO authorization authority).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuSeries {
    Unknown = 0u32,
    /// GeForce RTX 20xx (Turing, `TU10x`/`TU11x`).
    Turing20 = 20u32,
    /// GeForce RTX 30xx (Ampere, `GA10x`).
    Ampere30 = 30u32,
    /// GeForce RTX 40xx (Ada Lovelace, `AD10x`).
    Ada40 = 40u32,
    /// GeForce RTX 50xx (Blackwell, `GB20x`).
    Blackwell50 = 50u32,
    /// Future RTX 60xx series placeholder.
    Future60 = 60u32,
}

/// GPU page-table / GMMU hardware format family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MmuFormat {
    Unsupported = 0u32,
    /// 5-level 49-bit GMMU v2 (`PD3[47]->PD2[38]->PD1[29]->PD0[21]->PT`, dual-PDE PD0).
    GmmuV2 = 2u32,
    /// 57-bit Blackwell / next-gen GMMU v3 (scaffolded; fail-closed until verified).
    GmmuV3 = 3u32,
}

/// Host GSP boot & teardown protocol family (boot and teardown always pair together).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BootProtocol {
    Unsupported = 0u32,
    /// Turing legacy GSP booter (`TU10x`).
    TuringGsp = 1u32,
    /// Ampere FWSEC-FRTS + SEC2 Booter Load/Unload HS + RISC-V FMC (`GA10x`).
    AmpereBooterHs = 2u32,
    /// Ada FWSEC-FRTS + SEC2 Booter Load/Unload HS + RISC-V FMC (`AD10x`).
    AdaBooterHs = 3u32,
    /// Blackwell GSP-FMC-in-ROM boot/teardown (`GB20x`, no legacy SEC2 Booter Load).
    BlackwellFmc = 4u32,
    /// Future 60xx boot/teardown protocol placeholder.
    Future = 5u32,
}

/// Host GSP-RM wire ABI version (distinct from guest-visible PCI/BAR0 identity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RpcAbiVersion {
    Unsupported = 0u32,
    /// Pinned OpenRM `570.144` VRPC 3.0 / `GspFwWprMeta` / `GspSystemInfo` ABI.
    R570_144 = 1u32,
}

/// Closed set of hardware-validated executable vGPU profiles.
///
/// Only variants in this enum can authorize PCI claiming, GSP boot, MMU
/// mirroring, RPC mediation, or CE command submission. Future cards (e.g.
/// `Gb202Rtx5090`) will be added here only once their boot/teardown, MMU,
/// CE, and RPC isolation invariants are independently verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportedProfile {
    /// Validated GA102 RTX 3090 (`10de:2204`, `570.144`, GMMU v2, 49-bit VA).
    Ga102Rtx3090,
}

/// Distinct static addressing and protocol capabilities for a validated profile.
///
/// Keeps GPU VA width, GPFIFO address width, host IOMMU DMA mask width, and
/// minimum BAR0 aperture strictly separate (never conflating them into one width).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfileCaps {
    pub series: GpuSeries,
    pub mmu_format: MmuFormat,
    pub boot_protocol: BootProtocol,
    pub rpc_abi: RpcAbiVersion,
    pub gpu_va_bits: u8,
    pub gpfifo_va_bits: u8,
    pub dma_mask_bits: u8,
    pub bar0_min_size: u32,
    pub supports_rebar_bar1: bool,
}

/// Spec decoding of a wire/FFI `profile_id` into a validated [`SupportedProfile`].
pub open spec fn spec_profile_from_id(id: u32) -> Option<SupportedProfile> {
    if id == VGPU_PROFILE_GA102_RTX3090 {
        Some(SupportedProfile::Ga102Rtx3090)
    } else {
        None
    }
}

/// Spec for profile-gated Copy Engine class check.
pub open spec fn spec_profile_is_ce_class(profile: Option<SupportedProfile>, cls16: u32) -> bool {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => {
            ((cls16 & 0xffu32) == 0xb5u32) && cls16 >= 0xc0b5u32 && cls16 <= 0xc9b5u32
        }
        None => false,
    }
}

/// Spec for profile-gated strict `GSP_RM_ALLOC` allowlist decision.
pub open spec fn spec_profile_allowlist_alloc_class(
    profile: Option<SupportedProfile>,
    class_id: u32,
) -> Action {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => spec_classify_alloc_class(class_id),
        None => Action::Deny,
    }
}

/// Spec for profile-gated `GSP_RM_ALLOC` mediation routing kind.
pub open spec fn spec_profile_alloc_kind(
    profile: Option<SupportedProfile>,
    hcls: u32,
) -> Option<AllocClassKind> {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => Some(spec_classify_alloc_kind(hcls)),
        None => None,
    }
}

/// Spec for profile-gated shadowed physical-CE child allocation allowlist.
pub open spec fn spec_profile_shadow_chan_child_allowed(
    profile: Option<SupportedProfile>,
    hcls: u32,
) -> bool {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => {
            (((hcls & 0xffu32) == 0xb5u32) && hcls >= 0xc0b5u32 && hcls <= 0xc9b5u32)
                || hcls == 0x0005u32
                || hcls == 0x0078u32
                || hcls == 0x0079u32
                || hcls == 0x007eu32
                || hcls == 0x5080u32
                || hcls == 0x83deu32
                || hcls == 0xc076u32
        }
        None => false,
    }
}

/// Spec for profile-gated per-engine hardware runlist allowlist.
pub open spec fn spec_profile_engine_runlist_allowed(
    profile: Option<SupportedProfile>,
    req_runlist: u32,
    has_work_token: bool,
    is_ce: bool,
    has_gr: bool,
    is_nvdec: bool,
    is_nvenc: bool,
) -> bool {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => spec_engine_runlist_allowed(
            req_runlist,
            has_work_token,
            is_ce,
            has_gr,
            is_nvdec,
            is_nvenc,
        ),
        None => false,
    }
}

/// Spec for profile-gated GPU VA domain check.
pub open spec fn spec_profile_va_range_in_domain(
    profile: Option<SupportedProfile>,
    va_lo: u64,
    va_hi: u64,
) -> bool {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => {
            va_lo < GA102_VA_DOMAIN_LIMIT && va_hi < GA102_VA_DOMAIN_LIMIT && va_hi >= va_lo
        }
        None => false,
    }
}

/// Spec for profile-gated shadow `LAUNCH_DMA` bitfield validator.
pub open spec fn spec_profile_shadow_launch_dma_valid(
    profile: Option<SupportedProfile>,
    val: u32,
) -> bool {
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => {
            (val & 3u32) <= 2u32
                && ((val >> 3u32) & 3u32) <= 2u32
                && ((val >> 5u32) & 3u32) <= 2u32
                && (val & 0xf1f0_0000u32) == 0u32
                && (((val >> 19u32) & 1u32) == 0u32
                    || (((val >> 14u32) & 0xfu32) <= 7u32
                        || (((val >> 14u32) & 0xfu32) >= 10u32
                            && ((val >> 14u32) & 0xfu32) <= 12u32)))
        }
        None => false,
    }
}

/// Decode a wire/FFI `profile_id` into a validated [`SupportedProfile`].
/// Any unknown or zero ID fails closed to `None`.
pub fn profile_from_id(id: u32) -> (r: Option<SupportedProfile>)
    ensures
        r == spec_profile_from_id(id),
        (id == VGPU_PROFILE_GA102_RTX3090) <==> matches!(r, Some(SupportedProfile::Ga102Rtx3090)),
        (id != VGPU_PROFILE_GA102_RTX3090) <==> r.is_none(),
        (id == VGPU_PROFILE_NONE) ==> r.is_none(),
{
    if id == VGPU_PROFILE_GA102_RTX3090 {
        Some(SupportedProfile::Ga102Rtx3090)
    } else {
        None
    }
}

/// Encode an optional [`SupportedProfile`] to its wire/FFI `u32` ID.
pub fn profile_to_id(p: Option<SupportedProfile>) -> (id: u32)
    ensures
        matches!(p, Some(SupportedProfile::Ga102Rtx3090)) <==> (id == VGPU_PROFILE_GA102_RTX3090),
        p.is_none() <==> (id == VGPU_PROFILE_NONE),
{
    match p {
        Some(SupportedProfile::Ga102Rtx3090) => VGPU_PROFILE_GA102_RTX3090,
        None => VGPU_PROFILE_NONE,
    }
}

/// Static hardware/addressing capabilities for a validated [`SupportedProfile`].
pub fn profile_caps(p: SupportedProfile) -> (c: ProfileCaps)
    ensures
        matches!(p, SupportedProfile::Ga102Rtx3090) ==> (
            c.series == GpuSeries::Ampere30
            && c.mmu_format == MmuFormat::GmmuV2
            && c.boot_protocol == BootProtocol::AmpereBooterHs
            && c.rpc_abi == RpcAbiVersion::R570_144
            && c.gpu_va_bits == 49u8
            && c.gpfifo_va_bits == 40u8
            && c.dma_mask_bits == 40u8
            && c.bar0_min_size == 0x0100_0000u32
            && c.supports_rebar_bar1
        ),
{
    match p {
        SupportedProfile::Ga102Rtx3090 => ProfileCaps {
            series: GpuSeries::Ampere30,
            mmu_format: MmuFormat::GmmuV2,
            boot_protocol: BootProtocol::AmpereBooterHs,
            rpc_abi: RpcAbiVersion::R570_144,
            gpu_va_bits: 49u8,
            gpfifo_va_bits: 40u8,
            dma_mask_bits: 40u8,
            bar0_min_size: 0x0100_0000u32,
            supports_rebar_bar1: true,
        },
    }
}

/// Profile-gated Copy Engine class check (exact `b8e7397` parity on GA102,
/// fail-closed for unsupported profiles).
pub fn profile_is_ce_class(profile: Option<SupportedProfile>, cls16: u32) -> (r: bool)
    ensures
        r == spec_profile_is_ce_class(profile, cls16),
        profile.is_none() ==> !r,
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            r == (((cls16 & 0xffu32) == 0xb5u32) && cls16 >= 0xc0b5u32 && cls16 <= 0xc9b5u32)
        ),
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => is_ce_class(cls16),
        None => false,
    }
}

/// Profile-gated strict `GSP_RM_ALLOC` allowlist decision (exact `b8e7397`
/// parity on GA102, unconditional `Action::Deny` for unsupported profiles).
pub fn profile_allowlist_alloc_class(profile: Option<SupportedProfile>, class_id: u32) -> (r: Action)
    ensures
        r == spec_profile_allowlist_alloc_class(profile, class_id),
        profile.is_none() ==> (r == Action::Deny),
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            r == spec_classify_alloc_class(class_id)
        ),
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => classify_alloc_class(class_id),
        None => Action::Deny,
    }
}

/// Profile-gated `GSP_RM_ALLOC` mediation routing kind (`None` = unauthorized
/// profile, fail-closed before firmware submission).
#[allow(clippy::manual_map)]
pub fn profile_classify_alloc_kind(
    profile: Option<SupportedProfile>,
    hcls: u32,
) -> (r: Option<AllocClassKind>)
    ensures
        r == spec_profile_alloc_kind(profile, hcls),
        profile.is_none() ==> r.is_none(),
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            r == Some(spec_classify_alloc_kind(hcls))
        ),
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => Some(classify_alloc_kind(hcls)),
        None => None,
    }
}

/// Profile-gated shadowed physical-CE child allocation allowlist (exact `b8e7397`
/// parity on GA102, fail-closed for unsupported profiles).
pub fn profile_shadow_chan_child_allowed(profile: Option<SupportedProfile>, hcls: u32) -> (ok: bool)
    ensures
        ok == spec_profile_shadow_chan_child_allowed(profile, hcls),
        profile.is_none() ==> !ok,
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            ok == (
                (((hcls & 0xffu32) == 0xb5u32) && hcls >= 0xc0b5u32 && hcls <= 0xc9b5u32)
                || hcls == 0x0005u32
                || hcls == 0x0078u32
                || hcls == 0x0079u32
                || hcls == 0x007eu32
                || hcls == 0x5080u32
                || hcls == 0x83deu32
                || hcls == 0xc076u32
            )
        ),
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => shadow_chan_child_allowed(hcls),
        None => false,
    }
}

/// Profile-gated per-engine hardware runlist allowlist (exact `b8e7397` parity
/// on GA102 including unconditional runlist-5 deny; fail-closed for unsupported profiles).
#[allow(clippy::fn_params_excessive_bools)]
pub fn profile_engine_runlist_allowed(
    profile: Option<SupportedProfile>,
    req_runlist: u32,
    has_work_token: bool,
    is_ce: bool,
    has_gr: bool,
    is_nvdec: bool,
    is_nvenc: bool,
) -> (r: bool)
    ensures
        r == spec_profile_engine_runlist_allowed(
            profile,
            req_runlist,
            has_work_token,
            is_ce,
            has_gr,
            is_nvdec,
            is_nvenc,
        ),
        profile.is_none() ==> !r,
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            r == spec_engine_runlist_allowed(
                req_runlist,
                has_work_token,
                is_ce,
                has_gr,
                is_nvdec,
                is_nvenc,
            )
        ),
        (req_runlist == 5u32) ==> !r,
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => engine_runlist_allowed(
            req_runlist,
            has_work_token,
            is_ce,
            has_gr,
            is_nvdec,
            is_nvenc,
        ),
        None => false,
    }
}

/// Profile-gated GPU VA domain check for `[va_lo ..= va_hi]` (49-bit GA102
/// GMMU v2 domain; fail-closed for unsupported profiles).
pub fn profile_va_range_in_domain(
    profile: Option<SupportedProfile>,
    va_lo: u64,
    va_hi: u64,
) -> (ok: bool)
    ensures
        ok == spec_profile_va_range_in_domain(profile, va_lo, va_hi),
        profile.is_none() ==> !ok,
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            ok == (va_lo < GA102_VA_DOMAIN_LIMIT && va_hi < GA102_VA_DOMAIN_LIMIT && va_hi >= va_lo)
        ),
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => {
            va_lo < GA102_VA_DOMAIN_LIMIT && va_hi < GA102_VA_DOMAIN_LIMIT && va_hi >= va_lo
        }
        None => false,
    }
}

/// Profile-gated shadow `LAUNCH_DMA` bitfield validator (exact `b8e7397` GA102
/// `clc7b5.h` rules; fail-closed for unsupported profiles).
pub fn profile_shadow_launch_dma_valid(profile: Option<SupportedProfile>, val: u32) -> (ok: bool)
    ensures
        ok == spec_profile_shadow_launch_dma_valid(profile, val),
        profile.is_none() ==> !ok,
        matches!(profile, Some(SupportedProfile::Ga102Rtx3090)) ==> (
            ok == (
                (val & 3u32) <= 2u32
                && ((val >> 3u32) & 3u32) <= 2u32
                && ((val >> 5u32) & 3u32) <= 2u32
                && (val & 0xf1f0_0000u32) == 0u32
                && (((val >> 19u32) & 1u32) == 0u32
                    || (((val >> 14u32) & 0xfu32) <= 7u32
                        || (((val >> 14u32) & 0xfu32) >= 10u32
                            && ((val >> 14u32) & 0xfu32) <= 12u32)))
            )
        ),
{
    match profile {
        Some(SupportedProfile::Ga102Rtx3090) => shadow_launch_dma_valid(val),
        None => false,
    }
}

/// Composition theorem: `VGPU_PROFILE_NONE` and every unknown wire `id` decode
/// via `spec_profile_from_id` to `None`, which NEVER authorizes ANY CE class,
/// ALLOC allowlist entry, ALLOC routing kind, shadow child class, hardware
/// runlist, GPU VA domain, or shadow `LAUNCH_DMA` word.
proof fn theorem_unsupported_profile_never_authorizes(
    id: u32,
    cls: u32,
    req_runlist: u32,
    has_work_token: bool,
    is_ce: bool,
    has_gr: bool,
    is_nvdec: bool,
    is_nvenc: bool,
    va_lo: u64,
    va_hi: u64,
    launch_dma: u32,
)
    requires
        id != VGPU_PROFILE_GA102_RTX3090,
    ensures
        spec_profile_from_id(id).is_none(),
        !spec_profile_is_ce_class(spec_profile_from_id(id), cls),
        spec_profile_allowlist_alloc_class(spec_profile_from_id(id), cls) == Action::Deny,
        spec_profile_alloc_kind(spec_profile_from_id(id), cls).is_none(),
        !spec_profile_shadow_chan_child_allowed(spec_profile_from_id(id), cls),
        !spec_profile_engine_runlist_allowed(
            spec_profile_from_id(id),
            req_runlist,
            has_work_token,
            is_ce,
            has_gr,
            is_nvdec,
            is_nvenc,
        ),
        !spec_profile_va_range_in_domain(spec_profile_from_id(id), va_lo, va_hi),
        !spec_profile_shadow_launch_dma_valid(spec_profile_from_id(id), launch_dma),
{
}

/// Theorem: for `Ga102Rtx3090`, runlist 5 is unconditionally rejected and all
/// runlists `> 6` are rejected, matching the `b8e7397` GA102 baseline exactly.
proof fn theorem_ga102_runlist_bounds(
    req_runlist: u32,
    has_work_token: bool,
    is_ce: bool,
    has_gr: bool,
    is_nvdec: bool,
    is_nvenc: bool,
)
    ensures
        (req_runlist == 5u32 || req_runlist > 6u32)
            ==> !spec_engine_runlist_allowed(
                req_runlist,
                has_work_token,
                is_ce,
                has_gr,
                is_nvdec,
                is_nvenc,
            ),
{
}

} // verus!
