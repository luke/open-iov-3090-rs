//! PR #5 Commit 1 baseline parity tests: pin exact `b8e7397` GA102 decisions
//! (CE classes, ALLOC allowlist, shadow child policy, runlists, VA bounds,
//! `LAUNCH_DMA`, PTEs, and shadow GPE/completion/restore) and verify that
//! `SupportedProfile::Ga102Rtx3090` matches bit-for-bit while `None` fails closed.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

use vgpu_core::allowlist::{Action, classify_alloc_class, engine_runlist_allowed};
use vgpu_core::arch::{
    BootProtocol, GA102_VA_DOMAIN_LIMIT, GB202_VA_DOMAIN_LIMIT, GpuSeries, MemoryModel, MmuFormat,
    RpcAbiVersion, SupportedProfile, VGPU_PROFILE_AD102_RTX4090, VGPU_PROFILE_GA102_RTX3090,
    VGPU_PROFILE_GB10_DGX_SPARK, VGPU_PROFILE_GB202_RTX5090, VGPU_PROFILE_NONE,
    VGPU_PROFILE_TU102_RTX2080TI, profile_allowlist_alloc_class, profile_caps,
    profile_classify_alloc_kind, profile_engine_runlist_allowed, profile_from_id,
    profile_is_ce_class, profile_shadow_chan_child_allowed, profile_shadow_launch_dma_valid,
    profile_to_id, profile_va_range_in_domain,
};
use vgpu_core::ce_precopy::{is_ce_class, shadow_launch_dma_valid};
use vgpu_core::gmmu_ga102::{SHADOW_VA_HOLE_BASE, SHADOW_VA_HOLE_END};
use vgpu_core::leaf::{VolPolicy, build_vid_leaf_64k};
use vgpu_core::rpc_med::{
    AllocClassKind, classify_alloc_class as classify_alloc_kind, shadow_chan_child_allowed,
};
use vgpu_core::types::{HOST_VA_HOLE_END, HOST_VA_HOLE_START, VramSlice};

#[test]
fn ga102_profile_matches_baseline_exhaustively_and_none_fails_closed() {
    let p_ampere = Some(SupportedProfile::Ga102Rtx3090);

    // Wire ID roundtrip & fail-closed decoding for all unknown IDs.
    let p_ada = Some(SupportedProfile::Ad102Rtx4090);
    let p_turing = Some(SupportedProfile::Tu102Rtx2080Ti);
    let p_blackwell = Some(SupportedProfile::Gb202Rtx5090);
    let p_spark = Some(SupportedProfile::Gb10DgxSpark);
    assert_eq!(profile_from_id(VGPU_PROFILE_NONE), None);
    assert_eq!(profile_from_id(VGPU_PROFILE_GA102_RTX3090), p_ampere);
    assert_eq!(profile_from_id(VGPU_PROFILE_AD102_RTX4090), p_ada);
    assert_eq!(profile_from_id(VGPU_PROFILE_TU102_RTX2080TI), p_turing);
    assert_eq!(profile_from_id(VGPU_PROFILE_GB202_RTX5090), p_blackwell);
    assert_eq!(profile_from_id(VGPU_PROFILE_GB10_DGX_SPARK), p_spark);
    assert_eq!(profile_to_id(None), VGPU_PROFILE_NONE);
    assert_eq!(profile_to_id(p_ampere), VGPU_PROFILE_GA102_RTX3090);
    assert_eq!(profile_to_id(p_ada), VGPU_PROFILE_AD102_RTX4090);
    assert_eq!(profile_to_id(p_turing), VGPU_PROFILE_TU102_RTX2080TI);
    assert_eq!(profile_to_id(p_blackwell), VGPU_PROFILE_GB202_RTX5090);
    assert_eq!(profile_to_id(p_spark), VGPU_PROFILE_GB10_DGX_SPARK);
    let ga102 = p_ampere;
    for id in [6u32, 20, 30, 40, 50, 60, u32::MAX] {
        assert_eq!(profile_from_id(id), None);
    }

    // Turing TU10x/TU11x caps & class routing (GMMU v2 49-bit VA, 570.144).
    let turing_caps = profile_caps(SupportedProfile::Tu102Rtx2080Ti);
    assert_eq!(turing_caps.series, GpuSeries::Turing20);
    assert_eq!(turing_caps.mmu_format, MmuFormat::GmmuV2);
    assert_eq!(turing_caps.boot_protocol, BootProtocol::TuringGsp);
    assert_eq!(turing_caps.rpc_abi, RpcAbiVersion::R570_144);
    assert_eq!(turing_caps.memory_model, MemoryModel::DiscreteFb);
    assert_eq!(turing_caps.gpu_va_bits, 49);
    assert_eq!(turing_caps.dma_mask_bits, 40);
    assert_eq!(turing_caps.bar0_min_size, 0x0100_0000);
    assert!(!turing_caps.supports_rebar_bar1);
    assert!(profile_va_range_in_domain(p_turing, 0, GA102_VA_DOMAIN_LIMIT - 1));
    assert!(!profile_va_range_in_domain(p_turing, 0, GA102_VA_DOMAIN_LIMIT));
    assert!(profile_is_ce_class(p_turing, 0xc5b5));
    assert_eq!(profile_allowlist_alloc_class(p_turing, 0xc461), Action::Emulate);
    assert_eq!(profile_allowlist_alloc_class(p_turing, 0xc46f), Action::Forward);
    assert_eq!(profile_allowlist_alloc_class(p_turing, 0xc5b5), Action::Forward);
    assert_eq!(profile_allowlist_alloc_class(p_turing, 0xc597), Action::Forward);
    assert_eq!(profile_allowlist_alloc_class(p_turing, 0xc5c0), Action::Forward);
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc46f), Some(AllocClassKind::Channel));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc5b5), Some(AllocClassKind::EngineCe));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc597), Some(AllocClassKind::EngineGr));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc5c0), Some(AllocClassKind::EngineGr));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc4b0), Some(AllocClassKind::EngineNvdec));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc4b7), Some(AllocClassKind::EngineNvenc));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc570), Some(AllocClassKind::DisplaylessReject));
    assert_eq!(profile_classify_alloc_kind(p_turing, 0xc57d), Some(AllocClassKind::DisplaylessReject));
    // Turing NV_PTOP_DEVICE_INFO runlist allowlist (GR/GRCE=0, NVDEC=1,6,7, NVENC=2,4, LCE2..4=8..10; SEC2=3 denied).
    assert!(profile_engine_runlist_allowed(p_turing, 0, false, false, true, false, false));
    assert!(profile_engine_runlist_allowed(p_turing, 8, false, true, false, false, false));
    assert!(profile_engine_runlist_allowed(p_turing, 9, false, true, false, false, false));
    assert!(profile_engine_runlist_allowed(p_turing, 10, false, true, false, false, false));
    assert!(!profile_engine_runlist_allowed(p_turing, 8, false, true, true, false, false));
    assert!(profile_engine_runlist_allowed(p_turing, 1, false, false, false, true, false));
    assert!(profile_engine_runlist_allowed(p_turing, 6, false, false, false, true, false));
    assert!(profile_engine_runlist_allowed(p_turing, 7, false, false, false, true, false));
    assert!(profile_engine_runlist_allowed(p_turing, 2, false, false, false, false, true));
    assert!(profile_engine_runlist_allowed(p_turing, 4, false, false, false, false, true));
    assert!(!profile_engine_runlist_allowed(p_turing, 3, false, true, true, true, true));
    assert!(!profile_engine_runlist_allowed(p_turing, 5, false, true, true, true, true));
    assert!(!profile_engine_runlist_allowed(p_turing, 11, false, true, true, true, true));

    // Ada Lovelace AD10x caps & class routing (GMMU v2 49-bit VA, 570.144).
    let ada_caps = profile_caps(SupportedProfile::Ad102Rtx4090);
    assert_eq!(ada_caps.series, GpuSeries::Ada40);
    assert_eq!(ada_caps.mmu_format, MmuFormat::GmmuV2);
    assert_eq!(ada_caps.boot_protocol, BootProtocol::AdaBooterHs);
    assert_eq!(ada_caps.rpc_abi, RpcAbiVersion::R570_144);
    assert_eq!(ada_caps.memory_model, MemoryModel::DiscreteFb);
    assert_eq!(ada_caps.gpu_va_bits, 49);
    assert_eq!(ada_caps.dma_mask_bits, 40);
    assert_eq!(ada_caps.bar0_min_size, 0x0100_0000);
    assert!(ada_caps.supports_rebar_bar1);
    assert!(profile_va_range_in_domain(p_ada, 0, GA102_VA_DOMAIN_LIMIT - 1));
    assert!(!profile_va_range_in_domain(p_ada, 0, GA102_VA_DOMAIN_LIMIT));
    assert!(profile_is_ce_class(p_ada, 0xc7b5));
    assert_eq!(profile_allowlist_alloc_class(p_ada, 0xc997), Action::Forward);
    assert_eq!(profile_allowlist_alloc_class(p_ada, 0xc9c0), Action::Forward);
    assert_eq!(profile_classify_alloc_kind(p_ada, 0xc997), Some(AllocClassKind::EngineGr));
    assert_eq!(profile_classify_alloc_kind(p_ada, 0xc9c0), Some(AllocClassKind::EngineGr));
    assert_eq!(profile_classify_alloc_kind(p_ada, 0xc9b0), Some(AllocClassKind::EngineNvdec));
    assert_eq!(profile_classify_alloc_kind(p_ada, 0xc9b7), Some(AllocClassKind::EngineNvenc));

    // Blackwell GB10/GB20B DGX Spark caps (0FB unified memory, R580, SEC2 COT).
    let spark_caps = profile_caps(SupportedProfile::Gb10DgxSpark);
    assert_eq!(spark_caps.series, GpuSeries::BlackwellSoc);
    assert_eq!(spark_caps.mmu_format, MmuFormat::GmmuV3);
    assert_eq!(spark_caps.boot_protocol, BootProtocol::BlackwellSec2Cot0Fb);
    assert_eq!(spark_caps.rpc_abi, RpcAbiVersion::R580);
    assert_eq!(spark_caps.memory_model, MemoryModel::UnifiedZeroFb);
    assert_eq!(spark_caps.gpu_va_bits, 57);
    assert_eq!(spark_caps.dma_mask_bits, 40);
    assert_eq!(spark_caps.bar0_min_size, 0x0400_0000);
    assert!(!spark_caps.supports_rebar_bar1);
    assert!(profile_va_range_in_domain(p_spark, 0, GB202_VA_DOMAIN_LIMIT - 1));
    assert!(!profile_va_range_in_domain(p_spark, 0, GB202_VA_DOMAIN_LIMIT));
    assert!(profile_is_ce_class(p_spark, 0xcab5));
    assert_eq!(profile_classify_alloc_kind(p_spark, 0xca6f), Some(AllocClassKind::Channel));
    assert_eq!(profile_classify_alloc_kind(p_spark, 0xcab5), Some(AllocClassKind::EngineCe));
    assert_eq!(profile_classify_alloc_kind(p_spark, 0xcd97), Some(AllocClassKind::EngineGr));
    assert_eq!(profile_classify_alloc_kind(p_spark, 0xcdc0), Some(AllocClassKind::EngineGr));

    // Blackwell GB202 caps & 57-bit VA domain bounds.
    let gb_caps = profile_caps(SupportedProfile::Gb202Rtx5090);
    assert_eq!(gb_caps.series, GpuSeries::Blackwell50);
    assert_eq!(gb_caps.mmu_format, MmuFormat::GmmuV3);
    assert_eq!(gb_caps.boot_protocol, BootProtocol::BlackwellFmc);
    assert_eq!(gb_caps.gpu_va_bits, 57);
    assert_eq!(gb_caps.dma_mask_bits, 52);
    assert_eq!(gb_caps.bar0_min_size, 0x0400_0000);
    assert!(profile_va_range_in_domain(p_blackwell, 0, GB202_VA_DOMAIN_LIMIT - 1));
    assert!(!profile_va_range_in_domain(p_blackwell, 0, GB202_VA_DOMAIN_LIMIT));
    assert!(profile_is_ce_class(p_blackwell, 0xcab5));
    assert_eq!(profile_classify_alloc_kind(p_blackwell, 0xca6f), Some(AllocClassKind::Channel));
    assert_eq!(profile_classify_alloc_kind(p_blackwell, 0xcab5), Some(AllocClassKind::EngineCe));
    assert_eq!(profile_classify_alloc_kind(p_blackwell, 0xcd97), Some(AllocClassKind::EngineGr));
    assert_eq!(profile_classify_alloc_kind(p_blackwell, 0xcdc0), Some(AllocClassKind::EngineGr));

    // Distinct addressing & protocol capabilities for GA102.
    let caps = profile_caps(SupportedProfile::Ga102Rtx3090);
    assert_eq!(caps.series, GpuSeries::Ampere30);
    assert_eq!(caps.mmu_format, MmuFormat::GmmuV2);
    assert_eq!(caps.boot_protocol, BootProtocol::AmpereBooterHs);
    assert_eq!(caps.rpc_abi, RpcAbiVersion::R570_144);
    assert_eq!(caps.gpu_va_bits, 49);
    assert_eq!(caps.gpfifo_va_bits, 40);
    assert_eq!(caps.dma_mask_bits, 40);
    assert_eq!(caps.bar0_min_size, 0x0100_0000);
    assert!(caps.supports_rebar_bar1);

    // Exhaustive 16-bit class parity (0x0000..=0xffff) against b8e7397 baseline.
    for cls in 0u32..=0xffffu32 {
        assert_eq!(profile_is_ce_class(ga102, cls), is_ce_class(cls));
        assert!(!profile_is_ce_class(None, cls));

        assert_eq!(
            profile_allowlist_alloc_class(ga102, cls),
            classify_alloc_class(cls)
        );
        assert_eq!(profile_allowlist_alloc_class(None, cls), Action::Deny);

        assert_eq!(
            profile_classify_alloc_kind(ga102, cls),
            Some(classify_alloc_kind(cls))
        );
        assert_eq!(profile_classify_alloc_kind(None, cls), None);

        assert_eq!(
            profile_shadow_chan_child_allowed(ga102, cls),
            shadow_chan_child_allowed(cls)
        );
        assert!(!profile_shadow_chan_child_allowed(None, cls));
    }

    // Independent explicit b8e7397 GA102 reference table (not derived from live functions).
    for &(cls, expect_kind) in &[
        (0xc670u32, AllocClassKind::DisplaylessReject),
        (0xc67du32, AllocClassKind::DisplaylessReject),
        (0xc372u32, AllocClassKind::DisplaylessReject),
        (0x0000u32, AllocClassKind::Root),
        (0x0080u32, AllocClassKind::Device),
        (0xa06cu32, AllocClassKind::Tsg),
        (0xc56fu32, AllocClassKind::Channel),
        (0xc46fu32, AllocClassKind::Channel),
        (0xc36fu32, AllocClassKind::Channel),
        (0xc76fu32, AllocClassKind::DeniedChannel),
        (0xc86fu32, AllocClassKind::DeniedChannel),
        (0xc96fu32, AllocClassKind::DeniedChannel),
        (0x0005u32, AllocClassKind::Event),
        (0x0079u32, AllocClassKind::Event),
        (0xc574u32, AllocClassKind::ReturnClient),
        (0xc797u32, AllocClassKind::EngineGr),
        (0xc7c0u32, AllocClassKind::EngineGr),
        (0xc0b5u32, AllocClassKind::EngineCe),
        (0xc6b5u32, AllocClassKind::EngineCe),
        (0xc7b5u32, AllocClassKind::EngineCe),
        (0xc8b5u32, AllocClassKind::EngineCe),
        (0xc9b5u32, AllocClassKind::EngineCe),
        (0xcab5u32, AllocClassKind::Other),
        (0xc7b0u32, AllocClassKind::EngineNvdec),
        (0xc7b7u32, AllocClassKind::EngineNvenc),
        (0xbeefu32, AllocClassKind::Other),
    ] {
        assert_eq!(profile_classify_alloc_kind(ga102, cls), Some(expect_kind));
        assert_eq!(profile_classify_alloc_kind(None, cls), None);
    }
    assert!(profile_is_ce_class(ga102, 0xc0b5));
    assert!(profile_is_ce_class(ga102, 0xc9b5));
    assert!(!profile_is_ce_class(ga102, 0xcab5));

    // Exhaustive runlist parity (0..=15 x all 32 boolean flag combinations).
    for rl in 0u32..=15u32 {
        for mask in 0u32..32u32 {
            let has_tok = (mask & 1) != 0;
            let is_ce = (mask & 2) != 0;
            let has_gr = (mask & 4) != 0;
            let is_dec = (mask & 8) != 0;
            let is_enc = (mask & 16) != 0;
            let base = engine_runlist_allowed(rl, has_tok, is_ce, has_gr, is_dec, is_enc);
            assert_eq!(
                profile_engine_runlist_allowed(ga102, rl, has_tok, is_ce, has_gr, is_dec, is_enc),
                base
            );
            assert!(!profile_engine_runlist_allowed(
                None, rl, has_tok, is_ce, has_gr, is_dec, is_enc
            ));
            if rl == 5 || rl > 6 {
                assert!(!base);
            }
        }
    }

    // VA domain bounds (49-bit GA102) & fail-closed None.
    assert!(profile_va_range_in_domain(ga102, 0, GA102_VA_DOMAIN_LIMIT - 1));
    assert!(!profile_va_range_in_domain(ga102, 0, GA102_VA_DOMAIN_LIMIT));
    assert!(!profile_va_range_in_domain(ga102, GA102_VA_DOMAIN_LIMIT, GA102_VA_DOMAIN_LIMIT));
    assert!(!profile_va_range_in_domain(ga102, 0x2000, 0x1000));
    assert!(!profile_va_range_in_domain(None, 0, 0x1000));

    // LAUNCH_DMA bitfield parity across representative valid/invalid words.
    for val in [
        0x0000_0000u32,
        0x0000_0182,
        0x0e00_0186, // FLUSH_TYPE | DISABLE_PLC | SEMAPHORE_PAYLOAD_SIZE
        0x0000_0003, // invalid DATA_TRANSFER_TYPE
        0x0000_0018, // invalid SEMAPHORE_TYPE=3
        0x0000_0060, // invalid INTERRUPT_TYPE=3
        0x0040_0000, // VPRMODE != 0
        0x1000_0000, // RESERVED_ERR_CODE != 0
        0x000a_0000, // SEMAPHORE_REDUCTION_ENABLE with op 8 (INVALIDA)
        0x000a_8000, // SEMAPHORE_REDUCTION_ENABLE with op 10 (valid)
    ] {
        assert_eq!(
            profile_shadow_launch_dma_valid(ga102, val),
            shadow_launch_dma_valid(val)
        );
        assert!(!profile_shadow_launch_dma_valid(None, val));
    }

    // Representative GA102 GMMU v2 VID leaf & host VA hole baseline pin.
    let sl = VramSlice {
        base: 0x0620_0000,
        size: 0x8000_0000,
    };
    let gpte = ((0x0010_0000u64 >> 12) << 8) | 1u64;
    let leaf = build_vid_leaf_64k(sl, gpte, VolPolicy::Force1).unwrap();
    assert_eq!(leaf & 1, 1); // VALID
    assert_eq!(((leaf >> 8) & 0x0fff_ffff_ffff) << 12, 0x0630_0000);
    assert_eq!(HOST_VA_HOLE_START, 0x0001_0000_0000);
    assert_eq!(HOST_VA_HOLE_END, 0x0001_2000_0000);
    assert_eq!(SHADOW_VA_HOLE_BASE, 0x00ff_e000_0000);
    assert_eq!(SHADOW_VA_HOLE_END, 0x0100_0000_0000);
}

#[test]
fn gb202_profile_runlists_launch_dma_and_shadow_slots() {
    use vgpu_core::arch::{
        GB202_VA_DOMAIN_LIMIT, VGPU_PROFILE_GA102_RTX3090, VGPU_PROFILE_GB202_RTX5090,
        profile_chan_requests_phys_ce,
    };
    use vgpu_core::gmmu_ga102::{
        SHADOW_SLOT_COUNT, SHADOW_SLOT_STRIDE, shadow_slot_vas,
    };

    let p_ampere = profile_from_id(VGPU_PROFILE_GA102_RTX3090);
    let p_blackwell = profile_from_id(VGPU_PROFILE_GB202_RTX5090);
    assert!(p_blackwell.is_some());

    // GB202 silicon-exact runlist policy: SEC2 (4), 5, and >=17 unconditionally denied.
    for rl in 0u32..=20u32 {
        for mask in 0u32..32u32 {
            let has_tok = (mask & 1) != 0;
            let is_ce = (mask & 2) != 0;
            let has_gr = (mask & 4) != 0;
            let is_dec = (mask & 8) != 0;
            let is_enc = (mask & 16) != 0;
            let allowed = profile_engine_runlist_allowed(
                p_blackwell, rl, has_tok, is_ce, has_gr, is_dec, is_enc,
            );
            if rl == 4 || rl == 5 || rl > 16 {
                assert!(!allowed, "GB202 runlist {rl} must be unconditionally denied");
            }
            if matches!(rl, 1..=3 | 13..=16) {
                assert_eq!(allowed, is_ce && !has_gr);
            }
            if matches!(rl, 6..=8) {
                assert_eq!(allowed, is_enc);
            }
            if matches!(rl, 9..=12) {
                assert_eq!(allowed, is_dec);
            }
        }
    }

    // GB202 57-bit VA domain bounds.
    assert!(profile_va_range_in_domain(p_blackwell, 0, GB202_VA_DOMAIN_LIMIT - 1));
    assert!(!profile_va_range_in_domain(p_blackwell, 0, GB202_VA_DOMAIN_LIMIT));

    // GB202 physical-mode CE channel detection across COPY0..19, respecting DENY bit 7.
    assert!(profile_chan_requests_phys_ce(p_blackwell, 0, 0x0d)); // COPY4
    assert!(profile_chan_requests_phys_ce(p_blackwell, 0, 0x0e)); // COPY5
    assert!(!profile_chan_requests_phys_ce(p_blackwell, 1 << 7, 0x0d)); // DENY bit 7
    assert!(!profile_chan_requests_phys_ce(p_blackwell, 0, 0x01)); // GR0

    // MEMORY_SCRUB_ENABLE (bit 23) allowed ONLY on GB202, denied on GA102 & None.
    let scrub_word = (1u32 << 23) | (1u32 << 13) | (1u32 << 12) | (1u32 << 8) | (1u32 << 7) | 2u32;
    assert!(profile_shadow_launch_dma_valid(p_blackwell, scrub_word));
    assert!(!profile_shadow_launch_dma_valid(p_ampere, scrub_word));
    assert!(!profile_shadow_launch_dma_valid(None, scrub_word));

    // Verus-verified 256-slot shadow VA layout stays strictly inside SHADOW_VA_HOLE.
    let mut prev_end = SHADOW_VA_HOLE_BASE;
    for slot in 0..SHADOW_SLOT_COUNT {
        let vas = shadow_slot_vas(slot);
        assert!(vas.is_some());
        if let Some((gp, pb, comp)) = vas {
            assert_eq!(gp, prev_end);
            assert!(gp < pb && pb < comp);
            assert!(comp + 0x1000 <= gp + SHADOW_SLOT_STRIDE);
            assert!(gp >= SHADOW_VA_HOLE_BASE && comp + 0x1000 <= SHADOW_VA_HOLE_END);
            prev_end = gp + SHADOW_SLOT_STRIDE;
        }
    }
    assert_eq!(prev_end, SHADOW_VA_HOLE_END);
    assert!(shadow_slot_vas(SHADOW_SLOT_COUNT).is_none());
    assert!(shadow_slot_vas(u32::MAX).is_none());
}
