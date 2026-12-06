//! Integration tests for `vgpu-ffi` C ABI exports (pure isolation guards +
//! callback-driven GA102 `HostBootFsm` full bring-up and teardown).

#![allow(
    unsafe_code,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block,
    clippy::too_many_lines
)]

use core::ffi::c_void;
use core::ptr;
use std::collections::{HashMap, VecDeque};

use vgpu_core::ce_guard::{LAUNCH_SRC_PHYS, M_LAUNCH_DMA};
use vgpu_core::types::{HOST_VA_HOLE_END, HOST_VA_HOLE_START, WIN_2M};
use vgpu_ffi::{
    VGPU_ACTION_DENY, VGPU_ACTION_EMULATE, VGPU_ACTION_FORWARD, VGPU_ALLOW_KIND_ALLOC_CLASS,
    VGPU_ALLOW_KIND_RPC_FN, VGPU_BOOT_STATE_BOARD_CLEAN, VGPU_BOOT_STATE_BOOTER_LOADED,
    VGPU_BOOT_STATE_FWSEC_FRTS_DONE, VGPU_BOOT_STATE_INVALID, VGPU_BOOT_STATE_PREBOOT_RPCS_QUEUED,
    VGPU_BOOT_STATE_RM_INIT_DONE, VGPU_BOOT_STATE_TORN_DOWN, VGPU_BOOT_STATE_UNCHECKED,
    VGPU_CE_VERDICT_PHYS_LAUNCH, VGPU_ERR_DENIED, VGPU_ERR_DIRTY_BOARD, VGPU_ERR_INVAL, VGPU_OK,
    VGPU_POLICY_ENFORCED, VGPU_POLICY_PASSTHROUGH_RECORD, VGPU_POLICY_SHADOW_VERIFY,
    VGPU_VOL_FORCE1, VgpuAllowlistDecision, VgpuCeGuard, VgpuCeHit, VgpuClockOps, VgpuHostBoot,
    VgpuMmioOps, VgpuPhysCePlan, VgpuQueueOps, VgpuWprLayout, vgpu_allowlist_decide,
    vgpu_boot_booter_load, vgpu_boot_check_clean, vgpu_boot_fwsec_frts, vgpu_boot_init,
    vgpu_boot_preboot_rpcs, vgpu_boot_state, vgpu_boot_teardown, vgpu_boot_wait_init_done,
    vgpu_boot_wpr_layout, vgpu_ce_guard_init, vgpu_ce_guard_step, vgpu_phys_ce_plan, vgpu_range_ok,
    vgpu_sanitize_kind, vgpu_slice_ok, vgpu_vid_leaf_build, vgpu_vid_leaf_in_slice,
    vgpu_window_in_host_va_hole,
};
use vgpu_hw::ga102::{
    FALCON_CPUCTL_HALTED, FALCON_CPUCTL_STARTCPU, FALCON_HWCFG2_RISCV_PRESENT,
    FUSE_DEBUG_DIS_PROD_BIT, GA102_PMC_BOOT_0, GFW_BOOT_PROGRESS_OK, GSP_MAILBOX0_SUSPENDED,
    PTIMER_PLM_WRITE_BIT, REG_FUSE_GSP_DEBUG_DIS, REG_GFW_BOOT_PLM, REG_GFW_BOOT_PROGRESS,
    REG_GSP_CPUCTL, REG_GSP_HWCFG2, REG_GSP_MAILBOX0, REG_GSP_RISCV_CPUCTL, REG_PMC_BOOT_0,
    REG_PTIMER_PLM, REG_SEC2_CPUCTL, REG_SEC2_HWCFG2, REG_SEC2_MAILBOX0, REG_VBIOS_SCRATCH_0E,
    REG_WPR2_ADDR_HI, REG_WPR2_ADDR_LO, RISCV_CPUCTL_ACTIVE_STAT, WPR2_ADDR_VAL_SHIFT,
    gsp_ucode_fuse_reg, sec2_ucode_fuse_reg,
};
use vgpu_hw::rpc_codec::{EV_INIT_DONE, FN_UNLOADING_GUEST_DRIVER, QUEUE_ELEM_SIZE, RpcHeader, decode_record, encode_record};

#[test]
fn pure_ffi_exports_and_null_checks() {
    assert!(vgpu_range_ok(0x1000, 0x1000, 0x2000));
    assert!(!vgpu_range_ok(u64::MAX - 0x10, 0x20, u64::MAX));
    assert!(vgpu_slice_ok(2 * WIN_2M, 4 * WIN_2M));
    assert!(!vgpu_slice_ok(0, WIN_2M));
    assert!(vgpu_window_in_host_va_hole(HOST_VA_HOLE_START));
    assert!(!vgpu_window_in_host_va_hole(HOST_VA_HOLE_END));

    // VID leaf build + in_slice
    let base = 4 * WIN_2M;
    let size = 2 * WIN_2M;
    let gpte = 1u64 | (0x2000u64 >> 12 << 8) | (0x08u64 << 56);
    let mut hpte = 0u64;
    unsafe {
        assert_eq!(
            vgpu_vid_leaf_build(base, size, gpte, VGPU_VOL_FORCE1, ptr::null_mut()),
            VGPU_ERR_INVAL
        );
        assert_eq!(
            vgpu_vid_leaf_build(base, size, gpte, VGPU_VOL_FORCE1, &raw mut hpte),
            VGPU_OK
        );
    }
    assert!(vgpu_vid_leaf_in_slice(base, size, hpte));

    // Out-of-slice VID leaf refused
    let oob_gpte = 1u64 | (size >> 12 << 8);
    unsafe {
        assert_eq!(
            vgpu_vid_leaf_build(base, size, oob_gpte, VGPU_VOL_FORCE1, &raw mut hpte),
            VGPU_ERR_DENIED
        );
    }

    // Sanitize kind (null & non-null out ptrs)
    let mut changed = 0u8;
    let mut unknown = 0u8;
    unsafe {
        assert_eq!(vgpu_sanitize_kind(0x08, ptr::null_mut(), ptr::null_mut()), 0x06);
        assert_eq!(vgpu_sanitize_kind(0x08, &raw mut changed, &raw mut unknown), 0x06);
        assert_eq!(changed, 1);
        assert_eq!(unknown, 0);
    }

    // CE guard step refuses physical LAUNCH_DMA
    let mut g = VgpuCeGuard {
        left: 0,
        addr: 0,
        subch: 0,
        mode: 0,
        maybe_ce: 0,
        seg_end: 0,
    };
    let mut hit = VgpuCeHit {
        verdict: 0,
        subch: 0,
        reserved: [0; 3],
        addr: 0,
        data: 0,
    };
    let hdr = (1u32 << 29) | (1u32 << 16) | (4u32 << 13) | (M_LAUNCH_DMA >> 2);
    unsafe {
        assert_eq!(vgpu_ce_guard_init(&raw mut g), VGPU_OK);
        assert_eq!(vgpu_ce_guard_step(&raw mut g, hdr, &raw mut hit), VGPU_OK);
        assert_eq!(
            vgpu_ce_guard_step(&raw mut g, LAUNCH_SRC_PHYS, &raw mut hit),
            VGPU_ERR_DENIED
        );
        assert_eq!(hit.verdict, VGPU_CE_VERDICT_PHYS_LAUNCH);
    }

    // Physical CE relocation planner
    let mut plan = VgpuPhysCePlan {
        host_src: 0,
        host_dst: 0,
    };
    unsafe {
        assert_eq!(
            vgpu_phys_ce_plan(base, size, 0x1000, 0x2000, 0x4000, &raw mut plan),
            VGPU_OK
        );
        assert_eq!(plan.host_src, base + 0x1000);
        assert_eq!(plan.host_dst, base + 0x2000);
        assert_eq!(
            vgpu_phys_ce_plan(base, size, size, 0, 0x1000, &raw mut plan),
            VGPU_ERR_DENIED
        );
    }

    // Allow-list all 3 modes
    let mut dec = VgpuAllowlistDecision {
        action: 0,
        strict_action: 0,
        log: 0,
        would_deny: 0,
    };
    unsafe {
        assert_eq!(
            vgpu_allowlist_decide(VGPU_POLICY_ENFORCED, VGPU_ALLOW_KIND_RPC_FN, 45, &raw mut dec),
            VGPU_OK
        );
        assert_eq!(dec.action, VGPU_ACTION_DENY);
        assert_eq!(dec.would_deny, 1);

        assert_eq!(
            vgpu_allowlist_decide(
                VGPU_POLICY_SHADOW_VERIFY,
                VGPU_ALLOW_KIND_ALLOC_CLASS,
                0xc797,
                &raw mut dec
            ),
            VGPU_OK
        );
        assert_eq!(dec.action, VGPU_ACTION_FORWARD);
        assert_eq!(dec.would_deny, 1);

        assert_eq!(
            vgpu_allowlist_decide(
                VGPU_POLICY_PASSTHROUGH_RECORD,
                VGPU_ALLOW_KIND_ALLOC_CLASS,
                0x0000,
                &raw mut dec
            ),
            VGPU_OK
        );
        assert_eq!(dec.action, VGPU_ACTION_FORWARD);
        assert_eq!(dec.strict_action, VGPU_ACTION_EMULATE);
        assert_eq!(dec.log, 1);
    }
}

struct MockHw {
    regs: HashMap<u32, u32>,
    wall_ns: u64,
    mono_us: u64,
    frts_offset: u64,
    unloading: bool,
    tx: Vec<Vec<u8>>,
    rx: VecDeque<Vec<u8>>,
}

impl MockHw {
    fn new(frts_offset: u64) -> Self {
        let mut regs = HashMap::new();
        regs.insert(REG_PMC_BOOT_0, GA102_PMC_BOOT_0);
        regs.insert(REG_WPR2_ADDR_HI, 0);
        regs.insert(REG_WPR2_ADDR_LO, 0);
        regs.insert(REG_GSP_RISCV_CPUCTL, 0);
        regs.insert(REG_GFW_BOOT_PLM, 1);
        regs.insert(REG_GFW_BOOT_PROGRESS, GFW_BOOT_PROGRESS_OK);
        regs.insert(REG_GSP_HWCFG2, FALCON_HWCFG2_RISCV_PRESENT);
        regs.insert(REG_SEC2_HWCFG2, FALCON_HWCFG2_RISCV_PRESENT);
        regs.insert(REG_FUSE_GSP_DEBUG_DIS, FUSE_DEBUG_DIS_PROD_BIT);
        regs.insert(gsp_ucode_fuse_reg(1).unwrap(), 1 << 1);
        regs.insert(sec2_ucode_fuse_reg(1).unwrap(), 1 << 0);
        regs.insert(REG_PTIMER_PLM, PTIMER_PLM_WRITE_BIT);
        regs.insert(REG_GSP_CPUCTL, FALCON_CPUCTL_HALTED);
        regs.insert(REG_SEC2_CPUCTL, FALCON_CPUCTL_HALTED);
        Self {
            regs,
            wall_ns: 0x0001_0000_0000_0000,
            mono_us: 0,
            frts_offset,
            unloading: false,
            tx: Vec::new(),
            rx: VecDeque::new(),
        }
    }
}

unsafe extern "C" fn mock_read32(ctx: *mut c_void, off: u32) -> u32 {
    let hw = unsafe { &*(ctx.cast::<MockHw>()) };
    hw.regs.get(&off).copied().unwrap_or(0)
}

unsafe extern "C" fn mock_write32(ctx: *mut c_void, off: u32, val: u32) {
    let hw = unsafe { &mut *(ctx.cast::<MockHw>()) };
    hw.regs.insert(off, val);
    if (off == vgpu_hw::ga102::REG_GSP_RISCV_BCR_CTRL
        || off == vgpu_hw::ga102::REG_SEC2_RISCV_BCR_CTRL)
        && val == 0
    {
        hw.regs.insert(off, vgpu_hw::ga102::RISCV_BCR_CTRL_VALID);
    }
    if off == REG_GSP_CPUCTL && (val & FALCON_CPUCTL_STARTCPU) != 0 {
        hw.regs.insert(REG_GSP_CPUCTL, FALCON_CPUCTL_HALTED);
        if !hw.unloading {
            hw.regs.insert(REG_VBIOS_SCRATCH_0E, 0);
            let lo = ((hw.frts_offset >> 12) as u32) << WPR2_ADDR_VAL_SHIFT;
            hw.regs.insert(REG_WPR2_ADDR_LO, lo);
            hw.regs.insert(REG_WPR2_ADDR_HI, lo + (0x100 << WPR2_ADDR_VAL_SHIFT));
        }
    } else if off == REG_SEC2_CPUCTL && (val & FALCON_CPUCTL_STARTCPU) != 0 {
        hw.regs.insert(REG_SEC2_CPUCTL, FALCON_CPUCTL_HALTED);
        hw.regs.insert(REG_SEC2_MAILBOX0, 0);
        if hw.unloading {
            hw.regs.insert(REG_WPR2_ADDR_HI, 0);
            hw.regs.insert(REG_WPR2_ADDR_LO, 0);
            hw.regs.insert(REG_GSP_RISCV_CPUCTL, 0);
        } else {
            hw.regs.insert(REG_GSP_RISCV_CPUCTL, RISCV_CPUCTL_ACTIVE_STAT);
        }
    }
}

unsafe extern "C" fn mock_wall_ns(ctx: *mut c_void) -> u64 {
    let hw = unsafe { &*(ctx.cast::<MockHw>()) };
    hw.wall_ns
}

unsafe extern "C" fn mock_mono_us(ctx: *mut c_void) -> u64 {
    let hw = unsafe { &*(ctx.cast::<MockHw>()) };
    hw.mono_us
}

unsafe extern "C" fn mock_delay_us(ctx: *mut c_void, us: u64) {
    let hw = unsafe { &mut *(ctx.cast::<MockHw>()) };
    hw.mono_us += us;
    hw.wall_ns += us * 1000;
}

unsafe extern "C" fn mock_submit(ctx: *mut c_void, data: *const u8, len: usize) -> i32 {
    let hw = unsafe { &mut *(ctx.cast::<MockHw>()) };
    let slice = unsafe { core::slice::from_raw_parts(data, len) };
    if let Ok((_, rpc, _)) = decode_record(slice)
        && rpc.function == FN_UNLOADING_GUEST_DRIVER
    {
        hw.unloading = true;
        hw.regs.insert(REG_GSP_MAILBOX0, GSP_MAILBOX0_SUSPENDED);
    }
    hw.tx.push(slice.to_vec());
    VGPU_OK
}

unsafe extern "C" fn mock_poll_status(ctx: *mut c_void, out: *mut u8, cap: usize) -> isize {
    let hw = unsafe { &mut *(ctx.cast::<MockHw>()) };
    let Some(msg) = hw.rx.pop_front() else {
        return 0;
    };
    if msg.len() > cap {
        return -28;
    }
    let dst = unsafe { core::slice::from_raw_parts_mut(out, msg.len()) };
    dst.copy_from_slice(&msg);
    msg.len() as isize
}

#[test]
fn host_boot_ffi_full_lifecycle_via_c_callbacks() {
    let mut boot = VgpuHostBoot {
        magic: 0,
        storage: [0; 32],
    };
    unsafe {
        assert_eq!(vgpu_boot_state(&raw const boot), VGPU_BOOT_STATE_INVALID);
        assert_eq!(vgpu_boot_init(&raw mut boot), VGPU_OK);
        assert_eq!(vgpu_boot_state(&raw const boot), VGPU_BOOT_STATE_UNCHECKED);
    }

    let mut layout = VgpuWprLayout {
        fb_bytes: 0,
        non_wpr_heap_offset: 0,
        non_wpr_heap_size: 0,
        wpr_start: 0,
        wpr_end: 0,
        wpr_heap_offset: 0,
        wpr_heap_size: 0,
        fwimage_offset: 0,
        fwimage_size: 0,
        bootloader_offset: 0,
        bootloader_size: 0,
        frts_offset: 0,
        frts_size: 0,
        vga_workspace_offset: 0,
        vga_workspace_size: 0,
    };
    unsafe {
        assert_eq!(
            vgpu_boot_wpr_layout(
                &raw mut boot,
                24u64 << 30,
                0x20_0000,
                0x300_0000,
                &raw mut layout,
            ),
            VGPU_OK
        );
    }

    let mut hw = MockHw::new(layout.frts_offset);
    // Queue an INIT_DONE (res=0) status record for Stage 3e.
    let mut init_done_buf = [0u8; QUEUE_ELEM_SIZE];
    let hdr = RpcHeader::new(EV_INIT_DONE, 0, 0).unwrap();
    let n = encode_record(0, &hdr, &[], &mut init_done_buf).unwrap();
    hw.rx.push_back(init_done_buf[..n].to_vec());

    let ctx_ptr = (&raw mut hw).cast::<c_void>();
    let mmio = VgpuMmioOps {
        ctx: ctx_ptr,
        read32: Some(mock_read32),
        write32: Some(mock_write32),
    };
    let clock = VgpuClockOps {
        ctx: ctx_ptr,
        wall_time_ns: Some(mock_wall_ns),
        mono_us: Some(mock_mono_us),
        delay_us: Some(mock_delay_us),
    };
    let queue = VgpuQueueOps {
        ctx: ctx_ptr,
        submit: Some(mock_submit),
        poll_status: Some(mock_poll_status),
    };

    let mut boot0 = 0u32;
    let mut gsp_sig = 0xffu8;
    let mut sec2_sig = 0xffu8;
    let sys_info = [0u8; 32];
    let registry = [0u8; 16];
    let mut rx_buf = vec![0u8; QUEUE_ELEM_SIZE * 2];

    unsafe {
        assert_eq!(
            vgpu_boot_check_clean(&raw mut boot, &raw const mmio, &raw mut boot0),
            VGPU_OK
        );
        assert_eq!(boot0, GA102_PMC_BOOT_0);
        assert_eq!(vgpu_boot_state(&raw const boot), VGPU_BOOT_STATE_BOARD_CLEAN);

        assert_eq!(
            vgpu_boot_fwsec_frts(
                &raw mut boot,
                &raw const mmio,
                &raw const clock,
                1,
                &raw mut gsp_sig
            ),
            VGPU_OK
        );
        assert_eq!(gsp_sig, 1);
        assert_eq!(
            vgpu_boot_state(&raw const boot),
            VGPU_BOOT_STATE_FWSEC_FRTS_DONE
        );

        assert_eq!(
            vgpu_boot_preboot_rpcs(
                &raw mut boot,
                &raw const mmio,
                &raw const clock,
                &raw const queue,
                sys_info.as_ptr(),
                sys_info.len(),
                registry.as_ptr(),
                registry.len(),
            ),
            VGPU_OK
        );
        assert_eq!(
            vgpu_boot_state(&raw const boot),
            VGPU_BOOT_STATE_PREBOOT_RPCS_QUEUED
        );

        assert_eq!(
            vgpu_boot_booter_load(
                &raw mut boot,
                &raw const mmio,
                &raw const clock,
                0x5700_0144,
                0x1_0000_0000,
                1,
                &raw mut sec2_sig,
            ),
            VGPU_OK
        );
        assert_eq!(sec2_sig, 0);
        assert_eq!(
            vgpu_boot_state(&raw const boot),
            VGPU_BOOT_STATE_BOOTER_LOADED
        );

        assert_eq!(
            vgpu_boot_wait_init_done(
                &raw mut boot,
                &raw const mmio,
                &raw const clock,
                &raw const queue,
                0x5700_0144,
                0x1_0000_0000,
                rx_buf.as_mut_ptr(),
                rx_buf.len(),
            ),
            VGPU_OK
        );
        assert_eq!(vgpu_boot_state(&raw const boot), VGPU_BOOT_STATE_RM_INIT_DONE);

        assert_eq!(
            vgpu_boot_teardown(
                &raw mut boot,
                &raw const mmio,
                &raw const clock,
                &raw const queue
            ),
            VGPU_OK
        );
        assert_eq!(vgpu_boot_state(&raw const boot), VGPU_BOOT_STATE_TORN_DOWN);
    }

    // Dirty board refused cleanly with VGPU_ERR_DIRTY_BOARD
    let mut dirty_boot = VgpuHostBoot {
        magic: 0,
        storage: [0; 32],
    };
    hw.regs.insert(REG_WPR2_ADDR_HI, 0x1000);
    unsafe {
        assert_eq!(vgpu_boot_init(&raw mut dirty_boot), VGPU_OK);
        assert_eq!(
            vgpu_boot_check_clean(&raw mut dirty_boot, &raw const mmio, ptr::null_mut()),
            VGPU_ERR_DIRTY_BOARD
        );
    }
}
