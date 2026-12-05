//! Explicit GA102 (`570.144`) host bring-up and clean teardown FSM.
//!
//! Drives the essential sequence from Inventory A §1a–§1e and §5 over the
//! [`Mmio`], [`Dma`], [`Clock`], and [`GspQueue`] traits, with optional
//! [`GtraceRing`] capture of host RPCs (`HQ`/`HR`) and Stage-3e sequencer BAR0
//! writes (`BW`):
//!
//! 1. [`HostBootFsm::check_clean_board`] — verify GA102 (`0x172`), `WPR2_HI == 0`,
//!    and RISC-V inactive **before** enabling PCI bus-master.
//! 2. [`HostBootFsm::stage_boot_args`] — allocate DMA-coherent `libos_args`,
//!    `gsp_args`, and `GspFwWprMeta` pages from a computed [`WprLayout`].
//! 3. [`HostBootFsm::step_fwsec_frts`] — GFW boot poll, production debug-fuse
//!    check, GSP ucode fuse read (refusing PRI sentinels), GSP BROM execution,
//!    and `VBIOS_SCRATCH_0E` + WPR2 verification.
//! 4. [`HostBootFsm::step_preboot_rpcs`] — seed PTIMER (`0x9410` hi then
//!    `0x9400` lo when `0x9430` bit 4 is set) and enqueue fn 72
//!    (`GSP_SET_SYSTEM_INFO`) + fn 73 (`SET_REGISTRY`) **before** Booter Load.
//! 5. [`HostBootFsm::step_booter_load`] — SEC2 ucode fuse read, GSP reset into
//!    RISC-V (`0x111668 = 0x111`), GSP `MAILBOX0/1`, SEC2 BROM execution,
//!    `SEC2 MB0 == 0`, `FALCON_OS = app_version`, and `0x111388` bit 7 active.
//! 6. [`HostBootFsm::step_status_until_init_done`] — execute `0x1002
//!    RUN_CPU_SEQUENCER` ops (`REG_WRITE`, `REG_MODIFY`, `REG_POLL`, `DELAY`,
//!    `REG_STORE`, `CORE_*`, `CORE_RESUME`) until `0x1001 INIT_DONE` (`res == 0`).
//! 7. [`HostBootFsm::teardown`] — send fn 47 (`UNLOADING_GUEST_DRIVER`), wait
//!    for `GSP MB0 == 0x8000_0000` (never resetting a running GSP), execute
//!    FWSEC-SB + Booter Unload, and confirm WPR2 down.

use crate::ga102::{
    BAR0_SIZE, BSI_SCRATCH_14_BOOT_STAGE_3_HANDOFF, FALCON_BOOTVEC_OFF, FALCON_CPUCTL_HALTED,
    FALCON_CPUCTL_OFF, FALCON_CPUCTL_STARTCPU, FALCON_ENGINE_OFF, FALCON_ENGINE_RESET,
    FALCON_FBIF_TRANSCFG0_OFF, FALCON_FBIF_TRANSCFG_SYS_COH, FALCON_HWCFG2_MEM_SCRUBBING,
    FALCON_HWCFG2_OFF, FALCON_HWCFG2_RISCV_PRESENT, FALCON_RM_OFF, FUSE_DEBUG_DIS_PROD_BIT,
    GFW_BOOT_PROGRESS_MASK, GFW_BOOT_PROGRESS_OK, GFW_BOOT_TIMEOUT_US, GSP_FALCON_BASE,
    GSP_FW_WPR_META_FLAG_CLOCK_BOOST, GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REVISION,
    GSP_MAILBOX0_SUSPENDED, GSP_RISCV_BASE, PTIMER_PLM_WRITE_BIT, REG_BSI_SECURE_SCRATCH_14,
    REG_FUSE_GSP_DEBUG_DIS, REG_GFW_BOOT_PLM, REG_GFW_BOOT_PROGRESS, REG_GSP_CPUCTL,
    REG_GSP_ENGINE, REG_GSP_FALCON_OS, REG_GSP_HWCFG2, REG_GSP_MAILBOX0, REG_GSP_MAILBOX1,
    REG_GSP_QUEUE_DOORBELL, REG_GSP_RISCV_BCR_CTRL, REG_GSP_RISCV_CPUCTL, REG_PMC_BOOT_0,
    REG_PTIMER_PLM, REG_PTIMER_TIME_0, REG_PTIMER_TIME_1, REG_SEC2_CPUCTL, REG_SEC2_MAILBOX0,
    REG_VBIOS_SCRATCH_0E, REG_WPR2_ADDR_HI, REG_WPR2_ADDR_LO, RISCV_BCR_CTRL_BOOT_FALCON,
    RISCV_BCR_CTRL_BOOT_RISCV, RISCV_BCR_CTRL_OFF, RISCV_BROM_CURR_UCODE_ID_OFF,
    RISCV_BROM_ENGIDMASK_OFF, RISCV_BROM_MOD_SEL_OFF, RISCV_BROM_MOD_SEL_RSA3K,
    RISCV_BROM_PARAADDR0_OFF, RISCV_CPUCTL_ACTIVE_STAT, SEC2_FALCON_BASE, SEC2_RISCV_BASE,
    WPR2_ADDR_VAL_MASK, WPR2_ADDR_VAL_SHIFT, WprLayout, gsp_ucode_fuse_reg, is_ga102_boot0,
    is_pri_error, sec2_ucode_fuse_reg, select_fuse_sig_idx,
};
use crate::gtrace::{GtraceRing, ReplyHow, TraceDir};
use crate::rpc_codec::{
    EV_INIT_DONE, EV_RUN_CPU_SEQUENCER, FN_GSP_SET_SYSTEM_INFO, FN_SET_REGISTRY,
    FN_UNLOADING_GUEST_DRIVER, QUEUE_ELEM_SIZE, RpcHeader, decode_record, encode_record,
    read_le_u32,
};
use crate::traits::{Clock, Dma, DmaBuf, GspQueue, HwError, Mmio};

// ---------------------------------------------------------------------------
// Timeout and sequencer constants
// ---------------------------------------------------------------------------

/// Timeout for Falcon `HWCFG2.MEM_SCRUBBING` to clear after reset (50 ms).
pub const MEM_SCRUB_TIMEOUT_US: u64 = 50_000;

/// Timeout for Falcon BROM execution to halt (5 s).
pub const BROM_HALT_TIMEOUT_US: u64 = 5_000_000;

/// Timeout for GSP `RISCV_CPUCTL` bit 7 (`ACTIVE_STAT`) to assert (100 ms).
pub const RISCV_ACTIVE_TIMEOUT_US: u64 = 100_000;

/// Timeout for `CORE_RESUME` `BOOT_STAGE_3_HANDOFF` bit 26 (10 s).
pub const CORE_RESUME_TIMEOUT_US: u64 = 10_000_000;

/// Timeout for Stage-3e status queue walking until `INIT_DONE` (60 s).
pub const INIT_DONE_TIMEOUT_US: u64 = 60_000_000;

/// Poll interval while waiting on the Stage-3e status queue (20 ms).
pub const STATUS_POLL_INTERVAL_US: u64 = 20_000;

/// Timeout for `GSP MAILBOX0 == 0x8000_0000` suspend acknowledgement (10 s).
pub const SUSPEND_TIMEOUT_US: u64 = 10_000_000;

/// Default poll timeout when `SEQ_OP_REG_POLL` specifies `timeout_us == 0` (4 s).
pub const DEFAULT_SEQ_POLL_TIMEOUT_US: u64 = 4_000_000;

/// Byte size of the `rpc_run_cpu_sequencer_v17_00` header preceding `cmdBuf[]`
/// (`bufferSizeDword` + `cmdIndex` + `regSaveArea[8]` = `40` bytes).
pub const SEQ_HDR_SIZE: usize = 40;

/// Number of 32-bit slots in the sequencer `regSaveArea`.
pub const SEQ_REG_SAVE_SLOTS: usize = 8;

/// Sequencer opcode `0`: `REG_WRITE(addr, val)`.
pub const SEQ_OP_REG_WRITE: u32 = 0;

/// Sequencer opcode `1`: `REG_MODIFY(addr, mask, val)`.
pub const SEQ_OP_REG_MODIFY: u32 = 1;

/// Sequencer opcode `2`: `REG_POLL(addr, mask, val, timeout_us, error)`.
pub const SEQ_OP_REG_POLL: u32 = 2;

/// Sequencer opcode `3`: `DELAY_US(val_us)`.
pub const SEQ_OP_DELAY_US: u32 = 3;

/// Sequencer opcode `4`: `REG_STORE(addr, save_idx)`.
pub const SEQ_OP_REG_STORE: u32 = 4;

/// Sequencer opcode `5`: `CORE_RESET`.
pub const SEQ_OP_CORE_RESET: u32 = 5;

/// Sequencer opcode `6`: `CORE_START`.
pub const SEQ_OP_CORE_START: u32 = 6;

/// Sequencer opcode `7`: `CORE_WAIT_FOR_HALT`.
pub const SEQ_OP_CORE_WAIT_FOR_HALT: u32 = 7;

/// Sequencer opcode `8`: `CORE_RESUME`.
pub const SEQ_OP_CORE_RESUME: u32 = 8;

/// Payload size of `FN_UNLOADING_GUEST_DRIVER` (fn 47): 3 zero dwords.
const UNLOAD_PAYLOAD_SIZE: usize = 12;

/// Two coalesced 4 KiB queue elements (covers the ~6.3 KiB first sequencer msg).
const STATUS_RX_BUF_SIZE: usize = QUEUE_ELEM_SIZE * 2;

/// Page size used for DMA-coherent boot-argument allocations (4 KiB).
const DMA_PAGE_4K: u32 = 4096;

/// Serialized size of the leading `GspFwWprMeta` header fields written into DMA.
const WPR_META_HDR_BYTES: usize = 128;

// ---------------------------------------------------------------------------
// FSM state and staged DMA handles
// ---------------------------------------------------------------------------

/// Explicit lifecycle state of [`HostBootFsm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostBootState {
    /// Initial state before [`HostBootFsm::check_clean_board`].
    Unchecked,
    /// Board verified clean (`GA102 0x172`, `WPR2_HI == 0`, RISC-V inactive).
    /// PCI bus-master may now be enabled safely.
    BoardClean,
    /// Stage 3c (`FWSEC-FRTS`) completed and WPR2 is up.
    FwsecFrtsDone,
    /// PTIMER seeded and pre-boot fn 72 / fn 73 queued prior to Booter Load.
    PrebootRpcsQueued,
    /// Stage 3d (`Booter Load`) completed and GSP RISC-V core is active.
    BooterLoaded,
    /// Stage 3e (`RUN_CPU_SEQUENCER` + `INIT_DONE`) completed; GSP-RM is live.
    RmInitDone,
    /// Clean teardown confirmed (suspended, FWSEC-SB, Booter Unload, WPR2 down).
    TornDown,
    /// Unrecoverable or dirty state; host reboot / quarantine required.
    Faulted,
}

/// DMA-coherent boot argument pages staged during Stage 1b/3d.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedBootArgs {
    /// DMA-coherent `GspFwWprMeta` page (magic `0xdc3aae21371a60b3`, rev 1).
    pub wpr_meta: DmaBuf,
    /// DMA-coherent LibOS init-args page (address passed via GSP `MAILBOX0/1`).
    pub libos_args: DmaBuf,
    /// DMA-coherent GSP RM arguments page (`GSP_ARGUMENTS_CACHED`).
    pub gsp_args: DmaBuf,
}

/// Parameters controlling one Falcon BROM execution cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BromExecParams {
    sig_dmem_addr: u32,
    eng_id_mask: u32,
    ucode_id: u32,
    bootvec: u32,
    timeout_us: u64,
}

/// Explicit GA102 (`570.144`) host bring-up and teardown state machine.
#[derive(Debug, Clone)]
pub struct HostBootFsm {
    state: HostBootState,
    boot_0: u32,
    tx_seq: u32,
    gsp_ucode_id: u32,
    sec2_ucode_id: u32,
    gsp_sig_idx: Option<u8>,
    sec2_sig_idx: Option<u8>,
    wpr_layout: Option<WprLayout>,
    sequencer_ops_executed: u32,
    reg_save_area: [u32; SEQ_REG_SAVE_SLOTS],
}

impl Default for HostBootFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl HostBootFsm {
    /// Creates a fresh [`HostBootFsm`] in [`HostBootState::Unchecked`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: HostBootState::Unchecked,
            boot_0: 0,
            tx_seq: 0,
            gsp_ucode_id: 1,
            sec2_ucode_id: 1,
            gsp_sig_idx: None,
            sec2_sig_idx: None,
            wpr_layout: None,
            sequencer_ops_executed: 0,
            reg_save_area: [0u32; SEQ_REG_SAVE_SLOTS],
        }
    }

    /// Returns the current FSM state.
    #[must_use]
    pub const fn state(&self) -> HostBootState {
        self.state
    }

    /// Attaches a precomputed [`WprLayout`] so `step_fwsec_frts` verifies
    /// `WPR2_ADDR_LO` against `layout.expected_frts_wpr2_lo_val()`.
    pub fn set_wpr_layout(&mut self, layout: WprLayout) {
        self.wpr_layout = Some(layout);
    }

    /// Returns the attached [`WprLayout`], if any.
    #[must_use]
    pub const fn wpr_layout(&self) -> Option<WprLayout> {
        self.wpr_layout
    }

    /// Returns the GSP RSA3K signature index selected from the ucode fuse.
    #[must_use]
    pub const fn gsp_sig_idx(&self) -> Option<u8> {
        self.gsp_sig_idx
    }

    /// Returns the SEC2 RSA3K signature index selected from the ucode fuse.
    #[must_use]
    pub const fn sec2_sig_idx(&self) -> Option<u8> {
        self.sec2_sig_idx
    }

    /// Returns the total number of `RUN_CPU_SEQUENCER` operations executed.
    #[must_use]
    pub const fn sequencer_ops_executed(&self) -> u32 {
        self.sequencer_ops_executed
    }

    /// Returns the next host TX queue sequence number.
    #[must_use]
    pub const fn tx_seq(&self) -> u32 {
        self.tx_seq
    }

    /// **Stage 1a:** Verifies that the GPU is a clean GA102 (`0x172`) board
    /// before PCI bus-master is enabled.
    ///
    /// Refuses:
    /// - PRI error sentinels (`0xbadf_xxxx`) -> [`HwError::PriError`]
    /// - Non-GA102 silicon (`PMC_BOOT_0[28:20] != 0x172`) -> [`HwError::UnsupportedHardware`]
    /// - Dirty board (`WPR2_ADDR_HI != 0` or `RISCV_CPUCTL` bit 7 set) -> [`HwError::DirtyBoard`]
    pub fn check_clean_board<M: Mmio>(&mut self, mmio: &M) -> Result<u32, HwError> {
        if self.state != HostBootState::Unchecked {
            return Err(HwError::InvalidParam);
        }

        let boot0 = read_mmio_checked(mmio, REG_PMC_BOOT_0)?;
        if !is_ga102_boot0(boot0) {
            self.state = HostBootState::Faulted;
            return Err(HwError::UnsupportedHardware);
        }

        let wpr2_hi = read_mmio_checked(mmio, REG_WPR2_ADDR_HI)?;
        if wpr2_hi != 0 {
            self.state = HostBootState::Faulted;
            return Err(HwError::DirtyBoard);
        }

        let riscv_ctl = read_mmio_checked(mmio, REG_GSP_RISCV_CPUCTL)?;
        if (riscv_ctl & RISCV_CPUCTL_ACTIVE_STAT) != 0 {
            self.state = HostBootState::Faulted;
            return Err(HwError::DirtyBoard);
        }

        self.boot_0 = boot0;
        self.state = HostBootState::BoardClean;
        Ok(boot0)
    }

    /// **Stage 1b:** Allocates DMA-coherent `GspFwWprMeta`, `libos_args`, and
    /// `gsp_args` pages and populates the `GspFwWprMeta` header (magic
    /// `0xdc3a_ae21_371a_60b3`, rev `1`, `CLOCK_BOOST`, and layout offsets).
    pub fn stage_boot_args<D: Dma>(
        &mut self,
        dma: &mut D,
        layout: &WprLayout,
    ) -> Result<StagedBootArgs, HwError> {
        let wpr_meta = dma.alloc(DMA_PAGE_4K, DMA_PAGE_4K)?;
        let libos_args = match dma.alloc(DMA_PAGE_4K, DMA_PAGE_4K) {
            Ok(b) => b,
            Err(err) => {
                dma.free(wpr_meta);
                return Err(err);
            }
        };
        let gsp_args = match dma.alloc(DMA_PAGE_4K, DMA_PAGE_4K) {
            Ok(b) => b,
            Err(err) => {
                dma.free(libos_args);
                dma.free(wpr_meta);
                return Err(err);
            }
        };

        let meta_bytes = encode_wpr_meta_header(layout);
        if let Err(err) = dma.write(wpr_meta, 0, &meta_bytes) {
            dma.free(gsp_args);
            dma.free(libos_args);
            dma.free(wpr_meta);
            return Err(err);
        }

        self.wpr_layout = Some(*layout);
        Ok(StagedBootArgs {
            wpr_meta,
            libos_args,
            gsp_args,
        })
    }

    /// Frees DMA buffers previously allocated by [`Self::stage_boot_args`].
    pub fn free_boot_args<D: Dma>(dma: &mut D, args: StagedBootArgs) {
        dma.free(args.gsp_args);
        dma.free(args.libos_args);
        dma.free(args.wpr_meta);
    }

    /// **Stage 3c (FWSEC-FRTS):** Brings WPR2 up on the GSP falcon.
    ///
    /// Performs:
    /// 1. Precondition check (`WPR2_HI == 0`) and GFW boot poll (`0x118234 & 0xff == 0xff`,
    ///    PLM `0x118128`, 2050 ms timeout).
    /// 2. GSP `HWCFG2` bit 10 (`RISCV_PRESENT`) check.
    /// 3. Production debug-fuse check (`0x82074c` bit 0 set; debug boards refused).
    /// 4. GSP ucode fuse read (`0x8241c0 + 4*(ucode_id-1)`), refusing PRI error sentinels.
    /// 5. GSP reset into Falcon + BROM execution (wait halt up to 5 s).
    /// 6. Postcondition verification: `VBIOS_SCRATCH_0E >> 16 == 0`, `WPR2_HI != 0`,
    ///    and `WPR2_LO` non-zero (matching `frts_offset >> 12` when a layout is attached).
    pub fn step_fwsec_frts<M: Mmio, C: Clock>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        ucode_id: u32,
    ) -> Result<u8, HwError> {
        if self.state != HostBootState::BoardClean {
            return Err(HwError::InvalidParam);
        }

        // Precondition: WPR2 must be down.
        let wpr2_hi_pre = read_mmio_checked(mmio, REG_WPR2_ADDR_HI)?;
        if wpr2_hi_pre != 0 {
            self.state = HostBootState::Faulted;
            return Err(HwError::DirtyBoard);
        }

        // Wait for GFW boot completion (0x118234 low byte == 0xff; 0x118128 PLM checked).
        let _plm = read_mmio_checked(mmio, REG_GFW_BOOT_PLM)?;
        poll_reg(
            mmio,
            clock,
            REG_GFW_BOOT_PROGRESS,
            GFW_BOOT_TIMEOUT_US,
            1_000,
            |v| (v & GFW_BOOT_PROGRESS_MASK) == GFW_BOOT_PROGRESS_OK,
        )?;

        // GSP HWCFG2 must advertise RISC-V support (bit 10).
        let hwcfg2 = read_mmio_checked(mmio, REG_GSP_HWCFG2)?;
        if (hwcfg2 & FALCON_HWCFG2_RISCV_PRESENT) == 0 {
            return Err(HwError::UnsupportedHardware);
        }

        // Refuse debug-fused boards (0x82074c bit 0 clear).
        let dbg_fuse = read_mmio_checked(mmio, REG_FUSE_GSP_DEBUG_DIS)?;
        if (dbg_fuse & FUSE_DEBUG_DIS_PROD_BIT) == 0 {
            return Err(HwError::UnsupportedHardware);
        }

        // Read GSP ucode fuse and select RSA3K signature index (refusing PRI sentinels).
        let fuse_reg = gsp_ucode_fuse_reg(ucode_id).ok_or(HwError::InvalidParam)?;
        let fuse_val = read_mmio_checked(mmio, fuse_reg)?;
        let sig_idx = select_fuse_sig_idx(fuse_val).ok_or(HwError::PriError)?;

        // Reset GSP into Falcon and execute FWSEC-FRTS via BROM.
        reset_falcon_core(mmio, clock, GSP_FALCON_BASE, GSP_RISCV_BASE, self.boot_0)?;
        exec_brom(
            mmio,
            clock,
            GSP_FALCON_BASE,
            GSP_RISCV_BASE,
            BromExecParams {
                sig_dmem_addr: 0,
                eng_id_mask: 1,
                ucode_id,
                bootvec: 0,
                timeout_us: BROM_HALT_TIMEOUT_US,
            },
        )?;

        // Verify VBIOS_SCRATCH_0E high 16 bits == 0 and WPR2 up.
        let scratch_0e = read_mmio_checked(mmio, REG_VBIOS_SCRATCH_0E)?;
        let frts_err = scratch_0e.wrapping_shr(16);
        if frts_err != 0 {
            return Err(HwError::GspStatus(frts_err));
        }

        let wpr2_hi = read_mmio_checked(mmio, REG_WPR2_ADDR_HI)?;
        let wpr2_hi_val = wpr2_hi.wrapping_shr(WPR2_ADDR_VAL_SHIFT) & WPR2_ADDR_VAL_MASK;
        if wpr2_hi_val == 0 {
            return Err(HwError::GspStatus(wpr2_hi));
        }

        let wpr2_lo = read_mmio_checked(mmio, REG_WPR2_ADDR_LO)?;
        let wpr2_lo_val = wpr2_lo.wrapping_shr(WPR2_ADDR_VAL_SHIFT) & WPR2_ADDR_VAL_MASK;
        if wpr2_lo_val == 0 {
            return Err(HwError::GspStatus(wpr2_lo));
        }
        if let Some(layout) = self.wpr_layout {
            let expected = layout.expected_frts_wpr2_lo_val();
            if u64::from(wpr2_lo_val) != expected {
                return Err(HwError::GspStatus(wpr2_lo));
            }
        }

        self.gsp_ucode_id = ucode_id;
        self.gsp_sig_idx = Some(sig_idx);
        self.state = HostBootState::FwsecFrtsDone;
        Ok(sig_idx)
    }

    /// **Stage 3d (pre-boot RPCs):** Seeds PTIMER and queues fn 72
    /// (`GSP_SET_SYSTEM_INFO`) and fn 73 (`SET_REGISTRY`) **before** Booter Load.
    ///
    /// If `REG_PTIMER_PLM` (`0x9430`) bit 4 is set, writes `REG_PTIMER_TIME_1`
    /// (`0x9410`, high 32 bits) strictly before `REG_PTIMER_TIME_0` (`0x9400`,
    /// low 32 bits).
    pub fn step_preboot_rpcs<M: Mmio, C: Clock, Q: GspQueue, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &C,
        queue: &mut Q,
        sys_info_payload: &[u8],
        registry_payload: &[u8],
        mut trace: Option<&mut GtraceRing<N>>,
    ) -> Result<(), HwError> {
        if self.state != HostBootState::FwsecFrtsDone {
            return Err(HwError::InvalidParam);
        }

        // Seed PTIMER hi (`0x9410`) then lo (`0x9400`) when `0x9430` bit 4 is set.
        let ptimer_plm = read_mmio_checked(mmio, REG_PTIMER_PLM)?;
        if (ptimer_plm & PTIMER_PLM_WRITE_BIT) != 0 {
            let (lo, hi) = split_u64_le(clock.wall_time_ns());
            mmio.write32(REG_PTIMER_TIME_1, hi);
            mmio.write32(REG_PTIMER_TIME_0, lo);
        }

        // Queue fn 72 (GSP_SET_SYSTEM_INFO) and fn 73 (SET_REGISTRY) before Booter Load.
        self.submit_host_rpc(
            mmio,
            clock,
            queue,
            FN_GSP_SET_SYSTEM_INFO,
            sys_info_payload,
            trace.as_deref_mut(),
        )?;
        self.submit_host_rpc(
            mmio,
            clock,
            queue,
            FN_SET_REGISTRY,
            registry_payload,
            trace,
        )?;

        self.state = HostBootState::PrebootRpcsQueued;
        Ok(())
    }

    /// **Stage 3d (Booter Load):** Resets GSP into RISC-V (`0x111668 = 0x111`),
    /// loads `libos_args_dma` into GSP `MAILBOX0/1`, runs SEC2 BROM exec
    /// (selecting signature from SEC2 ucode fuse `0x824140 + 4*(id-1)`),
    /// verifies `SEC2 MAILBOX0 == 0`, writes `GSP FALCON_OS = app_version`,
    /// and polls `0x111388` bit 7 (`RISCV_CPUCTL_ACTIVE_STAT`) for up to 100 ms.
    pub fn step_booter_load<M: Mmio, C: Clock>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        app_version: u32,
        libos_args_dma: u64,
        sec2_ucode_id: u32,
    ) -> Result<u8, HwError> {
        if self.state != HostBootState::PrebootRpcsQueued {
            return Err(HwError::InvalidParam);
        }

        // Read SEC2 ucode fuse and select RSA3K signature index.
        let fuse_reg = sec2_ucode_fuse_reg(sec2_ucode_id).ok_or(HwError::InvalidParam)?;
        let fuse_val = read_mmio_checked(mmio, fuse_reg)?;
        let sig_idx = select_fuse_sig_idx(fuse_val).ok_or(HwError::PriError)?;

        // Reset GSP into RISC-V (`0x111668 = 0x111`) and program mailboxes.
        reset_gsp_into_riscv(mmio, clock)?;
        let (mb_lo, mb_hi) = split_u64_le(libos_args_dma);
        mmio.write32(REG_GSP_MAILBOX0, mb_lo);
        mmio.write32(REG_GSP_MAILBOX1, mb_hi);

        // Reset SEC2 into Falcon and execute Booter Load via BROM.
        reset_falcon_core(mmio, clock, SEC2_FALCON_BASE, SEC2_RISCV_BASE, self.boot_0)?;
        exec_brom(
            mmio,
            clock,
            SEC2_FALCON_BASE,
            SEC2_RISCV_BASE,
            BromExecParams {
                sig_dmem_addr: 0,
                eng_id_mask: 1,
                ucode_id: sec2_ucode_id,
                bootvec: 0,
                timeout_us: BROM_HALT_TIMEOUT_US,
            },
        )?;

        // SEC2 MAILBOX0 must read 0.
        let sec2_mb0 = read_mmio_checked(mmio, REG_SEC2_MAILBOX0)?;
        if sec2_mb0 != 0 {
            self.state = HostBootState::Faulted;
            return Err(HwError::GspStatus(sec2_mb0));
        }

        // Write GSP FALCON_OS = app_version and wait for RISC-V active bit 7.
        mmio.write32(REG_GSP_FALCON_OS, app_version);
        poll_reg(
            mmio,
            clock,
            REG_GSP_RISCV_CPUCTL,
            RISCV_ACTIVE_TIMEOUT_US,
            1_000,
            |v| (v & RISCV_CPUCTL_ACTIVE_STAT) != 0,
        )?;

        self.sec2_ucode_id = sec2_ucode_id;
        self.sec2_sig_idx = Some(sig_idx);
        self.state = HostBootState::BooterLoaded;
        Ok(sig_idx)
    }

    /// **Stage 3e:** Polls the GSP status queue (up to 60 s, 20 ms interval),
    /// executing `0x1002 RUN_CPU_SEQUENCER` operations (recording BAR0 writes
    /// into `trace`) until `0x1001 INIT_DONE` arrives with `rpc_result == 0`.
    pub fn step_status_until_init_done<M: Mmio, C: Clock, Q: GspQueue, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        queue: &mut Q,
        app_version: u32,
        libos_args_dma: u64,
        trace: Option<&mut GtraceRing<N>>,
    ) -> Result<(), HwError> {
        let mut rx_buf = [0u8; STATUS_RX_BUF_SIZE];
        self.step_status_until_init_done_with_buf(
            mmio,
            clock,
            queue,
            &mut rx_buf,
            InitDoneCtx {
                app_version,
                libos_args_dma,
            },
            trace,
        )
    }

    /// Same as [`Self::step_status_until_init_done`] using a caller-supplied
    /// receive scratch buffer (recommended in stack-constrained kernel builds).
    pub fn step_status_until_init_done_with_buf<M: Mmio, C: Clock, Q: GspQueue, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        queue: &mut Q,
        rx_buf: &mut [u8],
        ctx: InitDoneCtx,
        mut trace: Option<&mut GtraceRing<N>>,
    ) -> Result<(), HwError> {
        if self.state != HostBootState::BooterLoaded {
            return Err(HwError::InvalidParam);
        }

        let start = clock.mono_us();
        let mut waited: u64 = 0;

        loop {
            if let Some(n) = queue.poll_status(rx_buf)? {
                let raw = rx_buf.get(..n).ok_or(HwError::BadProtocol)?;
                let (elem, rpc, payload) = decode_record(raw)?;
                if let Some(ring) = trace.as_deref_mut() {
                    ring.record_rpc(
                        clock.wall_time_ns(),
                        TraceDir::Hr,
                        elem.seq_num,
                        &rpc,
                        ReplyHow::None,
                        payload,
                    );
                }
                match rpc.function {
                    EV_RUN_CPU_SEQUENCER => {
                        self.execute_cpu_sequencer(
                            mmio,
                            clock,
                            payload,
                            ctx,
                            trace.as_deref_mut(),
                        )?;
                    }
                    EV_INIT_DONE => {
                        if rpc.rpc_result != 0 {
                            self.state = HostBootState::Faulted;
                            return Err(HwError::GspStatus(rpc.rpc_result));
                        }
                        self.state = HostBootState::RmInitDone;
                        return Ok(());
                    }
                    _ => {
                        // EV_OS_ERROR_LOG (0x1006), EV_NOCAT (0x1020), etc.
                    }
                }
            } else {
                let elapsed = clock.mono_us().saturating_sub(start);
                if elapsed >= INIT_DONE_TIMEOUT_US || waited >= INIT_DONE_TIMEOUT_US {
                    self.state = HostBootState::Faulted;
                    return Err(HwError::Timeout);
                }
                clock.delay_us(STATUS_POLL_INTERVAL_US);
                waited = waited.saturating_add(STATUS_POLL_INTERVAL_US);
            }
        }
    }

    /// **Clean Teardown:** Safely shuts down GSP-RM and drops WPR2 without ever
    /// resetting a running GSP.
    ///
    /// 1. When GSP-RM is running (`RmInitDone` or `BooterLoaded`), submits fn 47
    ///    (`UNLOADING_GUEST_DRIVER`) and waits for `GSP MAILBOX0 == 0x8000_0000`
    ///    (10 s timeout). If suspend fails, refuses to reset GSP and returns an
    ///    error so `DMACTL 0xbadf_6003` is never provoked.
    /// 2. Runs FWSEC-SB on GSP falcon and Booter Unload on SEC2 (`SEC2 MB0 == 0`).
    /// 3. Confirms `WPR2_ADDR_HI == 0` and RISC-V inactive; otherwise returns
    ///    [`HwError::QuarantineRequired`].
    pub fn teardown<M: Mmio, C: Clock, Q: GspQueue, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        queue: &mut Q,
        trace: Option<&mut GtraceRing<N>>,
    ) -> Result<(), HwError> {
        match self.state {
            HostBootState::TornDown => return Ok(()),
            HostBootState::Faulted => return Err(HwError::QuarantineRequired),
            HostBootState::Unchecked | HostBootState::BoardClean => {
                let wpr2_hi = read_mmio_checked(mmio, REG_WPR2_ADDR_HI)?;
                if wpr2_hi != 0 {
                    self.state = HostBootState::Faulted;
                    return Err(HwError::QuarantineRequired);
                }
                self.state = HostBootState::TornDown;
                return Ok(());
            }
            HostBootState::RmInitDone | HostBootState::BooterLoaded => {
                // Rule #7: never reset GSP while GSP-RM is alive; send fn 47 and
                // wait for `GSP MAILBOX0 == 0x8000_0000` first.
                let unload_payload = [0u8; UNLOAD_PAYLOAD_SIZE];
                self.submit_host_rpc(
                    mmio,
                    clock,
                    queue,
                    FN_UNLOADING_GUEST_DRIVER,
                    &unload_payload,
                    trace,
                )?;
                if let Err(err) = poll_reg(
                    mmio,
                    clock,
                    REG_GSP_MAILBOX0,
                    SUSPEND_TIMEOUT_US,
                    5_000,
                    |v| v == GSP_MAILBOX0_SUSPENDED,
                ) {
                    self.state = HostBootState::Faulted;
                    return Err(err);
                }
            }
            HostBootState::FwsecFrtsDone | HostBootState::PrebootRpcsQueued => {
                // WPR2 is up from FWSEC-FRTS but GSP RISC-V has not been started.
            }
        }

        // FWSEC-SB (cmd 0x19) on GSP falcon.
        reset_falcon_core(mmio, clock, GSP_FALCON_BASE, GSP_RISCV_BASE, self.boot_0)?;
        exec_brom(
            mmio,
            clock,
            GSP_FALCON_BASE,
            GSP_RISCV_BASE,
            BromExecParams {
                sig_dmem_addr: 0,
                eng_id_mask: 1,
                ucode_id: self.gsp_ucode_id,
                bootvec: 0,
                timeout_us: BROM_HALT_TIMEOUT_US,
            },
        )?;

        // Booter Unload on SEC2 falcon.
        reset_falcon_core(mmio, clock, SEC2_FALCON_BASE, SEC2_RISCV_BASE, self.boot_0)?;
        exec_brom(
            mmio,
            clock,
            SEC2_FALCON_BASE,
            SEC2_RISCV_BASE,
            BromExecParams {
                sig_dmem_addr: 0,
                eng_id_mask: 1,
                ucode_id: self.sec2_ucode_id,
                bootvec: 0,
                timeout_us: BROM_HALT_TIMEOUT_US,
            },
        )?;
        let sec2_mb0 = read_mmio_checked(mmio, REG_SEC2_MAILBOX0)?;
        if sec2_mb0 != 0 {
            self.state = HostBootState::Faulted;
            return Err(HwError::GspStatus(sec2_mb0));
        }

        // Confirm WPR2 is completely down and RISC-V is inactive.
        let wpr2_hi = read_mmio_checked(mmio, REG_WPR2_ADDR_HI)?;
        let rv_ctl = read_mmio_checked(mmio, REG_GSP_RISCV_CPUCTL)?;
        if wpr2_hi != 0 || (rv_ctl & RISCV_CPUCTL_ACTIVE_STAT) != 0 {
            self.state = HostBootState::Faulted;
            return Err(HwError::QuarantineRequired);
        }

        self.state = HostBootState::TornDown;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal RPC submit and CPU sequencer execution
    // -----------------------------------------------------------------------

    fn submit_host_rpc<M: Mmio, C: Clock, Q: GspQueue, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &C,
        queue: &mut Q,
        function: u32,
        payload: &[u8],
        trace: Option<&mut GtraceRing<N>>,
    ) -> Result<(), HwError> {
        let payload_u32 = u32::try_from(payload.len()).map_err(|_| HwError::BufferTooSmall)?;
        let seq = self.tx_seq;
        let rpc_hdr = RpcHeader::new(function, payload_u32, seq).ok_or(HwError::BufferTooSmall)?;

        let mut buf = [0u8; QUEUE_ELEM_SIZE];
        let total_bytes = encode_record(seq, &rpc_hdr, payload, &mut buf)?;
        let record = buf.get(..total_bytes).ok_or(HwError::BufferTooSmall)?;

        queue.submit(record)?;
        mmio.write32(REG_GSP_QUEUE_DOORBELL, 0);

        if let Some(ring) = trace {
            ring.record_rpc(
                clock.wall_time_ns(),
                TraceDir::Hq,
                seq,
                &rpc_hdr,
                ReplyHow::None,
                payload,
            );
        }

        self.tx_seq = self.tx_seq.wrapping_add(1);
        Ok(())
    }

    fn execute_cpu_sequencer<M: Mmio, C: Clock, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        payload: &[u8],
        ctx: InitDoneCtx,
        mut trace: Option<&mut GtraceRing<N>>,
    ) -> Result<(), HwError> {
        if payload.len() < SEQ_HDR_SIZE {
            return Err(HwError::BadProtocol);
        }
        let buf_dwords = read_le_u32(payload, 0).ok_or(HwError::BadProtocol)?;
        let buf_dwords_usize = usize::try_from(buf_dwords).map_err(|_| HwError::BadProtocol)?;
        let cmd_bytes = buf_dwords_usize
            .checked_mul(4)
            .ok_or(HwError::BadProtocol)?;
        let cmd_end = SEQ_HDR_SIZE
            .checked_add(cmd_bytes)
            .ok_or(HwError::BadProtocol)?;
        let cmd_stream = payload
            .get(SEQ_HDR_SIZE..cmd_end)
            .ok_or(HwError::BadProtocol)?;

        let mut cursor: usize = 0;
        while cursor < cmd_stream.len() {
            let op = read_le_u32(cmd_stream, cursor).ok_or(HwError::BadProtocol)?;
            cursor = cursor.checked_add(4).ok_or(HwError::BadProtocol)?;
            let step = SeqStep {
                op,
                stream: cmd_stream,
                cursor,
                ctx,
            };
            cursor = self.dispatch_seq_op(mmio, clock, step, trace.as_deref_mut())?;
            self.sequencer_ops_executed = self.sequencer_ops_executed.saturating_add(1);
        }
        Ok(())
    }

    fn dispatch_seq_op<M: Mmio, C: Clock, const N: usize>(
        &mut self,
        mmio: &mut M,
        clock: &mut C,
        step: SeqStep<'_>,
        trace: Option<&mut GtraceRing<N>>,
    ) -> Result<usize, HwError> {
        let cursor = step.cursor;
        match step.op {
            SEQ_OP_REG_WRITE => exec_seq_reg_write(mmio, clock, step.stream, cursor, trace),
            SEQ_OP_REG_MODIFY => exec_seq_reg_modify(mmio, clock, step.stream, cursor, trace),
            SEQ_OP_REG_POLL => exec_seq_reg_poll(mmio, clock, step.stream, cursor),
            SEQ_OP_DELAY_US => {
                let delay = read_le_u32(step.stream, cursor).ok_or(HwError::BadProtocol)?;
                clock.delay_us(u64::from(delay));
                cursor.checked_add(4).ok_or(HwError::BadProtocol)
            }
            SEQ_OP_REG_STORE => {
                let addr = read_le_u32(step.stream, cursor).ok_or(HwError::BadProtocol)?;
                let idx_off = cursor.checked_add(4).ok_or(HwError::BadProtocol)?;
                let idx = read_le_u32(step.stream, idx_off).ok_or(HwError::BadProtocol)?;
                if !seq_addr_valid(addr) {
                    return Err(HwError::InvalidParam);
                }
                let val = read_mmio_checked(mmio, addr)?;
                let slot_idx = usize::try_from(idx).map_err(|_| HwError::InvalidParam)?;
                let slot = self
                    .reg_save_area
                    .get_mut(slot_idx)
                    .ok_or(HwError::InvalidParam)?;
                *slot = val;
                cursor.checked_add(8).ok_or(HwError::BadProtocol)
            }
            SEQ_OP_CORE_RESET => {
                reset_gsp_into_riscv(mmio, clock)?;
                Ok(cursor)
            }
            SEQ_OP_CORE_START => {
                mmio.write32(REG_GSP_CPUCTL, FALCON_CPUCTL_STARTCPU);
                Ok(cursor)
            }
            SEQ_OP_CORE_WAIT_FOR_HALT => {
                poll_reg(
                    mmio,
                    clock,
                    REG_GSP_CPUCTL,
                    BROM_HALT_TIMEOUT_US,
                    1_000,
                    |v| (v & FALCON_CPUCTL_HALTED) != 0,
                )?;
                Ok(cursor)
            }
            SEQ_OP_CORE_RESUME => {
                exec_core_resume(mmio, clock, step.ctx.app_version, step.ctx.libos_args_dma)?;
                Ok(cursor)
            }
            _ => Err(HwError::BadProtocol),
        }
    }
}

#[derive(Clone, Copy)]
struct SeqStep<'a> {
    op: u32,
    stream: &'a [u8],
    cursor: usize,
    ctx: InitDoneCtx,
}

fn exec_seq_reg_write<M: Mmio, C: Clock, const N: usize>(
    mmio: &mut M,
    clock: &C,
    stream: &[u8],
    cursor: usize,
    trace: Option<&mut GtraceRing<N>>,
) -> Result<usize, HwError> {
    let addr = read_le_u32(stream, cursor).ok_or(HwError::BadProtocol)?;
    let val_off = cursor.checked_add(4).ok_or(HwError::BadProtocol)?;
    let val = read_le_u32(stream, val_off).ok_or(HwError::BadProtocol)?;
    if !seq_addr_valid(addr) {
        return Err(HwError::InvalidParam);
    }
    if let Some(ring) = trace {
        ring.record_bar0_write(clock.wall_time_ns(), addr, val);
    }
    mmio.write32(addr, val);
    cursor.checked_add(8).ok_or(HwError::BadProtocol)
}

fn exec_seq_reg_modify<M: Mmio, C: Clock, const N: usize>(
    mmio: &mut M,
    clock: &C,
    stream: &[u8],
    cursor: usize,
    trace: Option<&mut GtraceRing<N>>,
) -> Result<usize, HwError> {
    let addr = read_le_u32(stream, cursor).ok_or(HwError::BadProtocol)?;
    let mask_off = cursor.checked_add(4).ok_or(HwError::BadProtocol)?;
    let val_off = cursor.checked_add(8).ok_or(HwError::BadProtocol)?;
    let mask = read_le_u32(stream, mask_off).ok_or(HwError::BadProtocol)?;
    let val = read_le_u32(stream, val_off).ok_or(HwError::BadProtocol)?;
    if !seq_addr_valid(addr) {
        return Err(HwError::InvalidParam);
    }
    let cur = read_mmio_checked(mmio, addr)?;
    let next = (cur & !mask) | val;
    if let Some(ring) = trace {
        ring.record_bar0_write(clock.wall_time_ns(), addr, next);
    }
    mmio.write32(addr, next);
    cursor.checked_add(12).ok_or(HwError::BadProtocol)
}

fn exec_seq_reg_poll<M: Mmio, C: Clock>(
    mmio: &M,
    clock: &mut C,
    stream: &[u8],
    cursor: usize,
) -> Result<usize, HwError> {
    let addr = read_le_u32(stream, cursor).ok_or(HwError::BadProtocol)?;
    let mask = read_le_u32(stream, cursor.checked_add(4).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let val = read_le_u32(stream, cursor.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let timeout = read_le_u32(stream, cursor.checked_add(12).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let _err_code = read_le_u32(stream, cursor.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    if !seq_addr_valid(addr) {
        return Err(HwError::InvalidParam);
    }
    let timeout_us = if timeout == 0 {
        DEFAULT_SEQ_POLL_TIMEOUT_US
    } else {
        u64::from(timeout)
    };
    poll_reg(mmio, clock, addr, timeout_us, 100, |v| (v & mask) == val)?;
    cursor.checked_add(20).ok_or(HwError::BadProtocol)
}

/// Context passed into Stage-3e status polling for `SEQ_OP_CORE_RESUME`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitDoneCtx {
    /// FMC `app_version` written to `GSP FALCON_OS` after `CORE_RESUME`.
    pub app_version: u32,
    /// DMA physical address of the LibOS init-args page for `GSP MAILBOX0/1`.
    pub libos_args_dma: u64,
}

// ---------------------------------------------------------------------------
// Low-level hardware helpers
// ---------------------------------------------------------------------------

const fn split_u64_le(val: u64) -> (u32, u32) {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    (
        u32::from_le_bytes([b0, b1, b2, b3]),
        u32::from_le_bytes([b4, b5, b6, b7]),
    )
}

const fn seq_addr_valid(addr: u32) -> bool {
    addr < BAR0_SIZE && addr.trailing_zeros() >= 2
}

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

/// Resets a falcon (GSP or SEC2) into Falcon mode:
/// engine reset pulse -> wait `HWCFG2.MEM_SCRUBBING` clear -> `FALCON_RM =
/// pmc_boot_0` -> `RISCV_BCR_CTRL = BOOT_FALCON (0x1)`.
fn reset_falcon_core<M: Mmio, C: Clock>(
    mmio: &mut M,
    clock: &mut C,
    falcon_base: u32,
    riscv_base: u32,
    pmc_boot_0: u32,
) -> Result<(), HwError> {
    let engine_reg = reg_off(falcon_base, FALCON_ENGINE_OFF)?;
    let hwcfg2_reg = reg_off(falcon_base, FALCON_HWCFG2_OFF)?;
    let rm_reg = reg_off(falcon_base, FALCON_RM_OFF)?;
    let bcr_reg = reg_off(riscv_base, RISCV_BCR_CTRL_OFF)?;

    mmio.write32(engine_reg, FALCON_ENGINE_RESET);
    clock.delay_us(10);
    mmio.write32(engine_reg, 0);

    poll_reg(mmio, clock, hwcfg2_reg, MEM_SCRUB_TIMEOUT_US, 100, |v| {
        (v & FALCON_HWCFG2_MEM_SCRUBBING) == 0
    })?;

    mmio.write32(rm_reg, pmc_boot_0);
    mmio.write32(bcr_reg, RISCV_BCR_CTRL_BOOT_FALCON);
    Ok(())
}

/// Resets GSP into RISC-V mode:
/// engine reset pulse -> wait `HWCFG2.MEM_SCRUBBING` clear ->
/// `RISCV_BCR_CTRL (0x111668) = 0x111 (CORE_RISCV | VALID | BRFETCH)`.
fn reset_gsp_into_riscv<M: Mmio, C: Clock>(mmio: &mut M, clock: &mut C) -> Result<(), HwError> {
    mmio.write32(REG_GSP_ENGINE, FALCON_ENGINE_RESET);
    clock.delay_us(10);
    mmio.write32(REG_GSP_ENGINE, 0);

    poll_reg(mmio, clock, REG_GSP_HWCFG2, MEM_SCRUB_TIMEOUT_US, 100, |v| {
        (v & FALCON_HWCFG2_MEM_SCRUBBING) == 0
    })?;

    mmio.write32(REG_GSP_RISCV_BCR_CTRL, RISCV_BCR_CTRL_BOOT_RISCV);
    Ok(())
}

/// Programs FBIF coherent sysmem, RISC-V BROM RSA3K registers, `BOOTVEC`,
/// starts the falcon, and waits until `CPUCTL.HALTED` asserts.
fn exec_brom<M: Mmio, C: Clock>(
    mmio: &mut M,
    clock: &mut C,
    falcon_base: u32,
    riscv_base: u32,
    params: BromExecParams,
) -> Result<(), HwError> {
    let transcfg_reg = reg_off(falcon_base, FALCON_FBIF_TRANSCFG0_OFF)?;
    let bootvec_reg = reg_off(falcon_base, FALCON_BOOTVEC_OFF)?;
    let cpuctl_reg = reg_off(falcon_base, FALCON_CPUCTL_OFF)?;
    let para_reg = reg_off(riscv_base, RISCV_BROM_PARAADDR0_OFF)?;
    let engid_reg = reg_off(riscv_base, RISCV_BROM_ENGIDMASK_OFF)?;
    let ucode_reg = reg_off(riscv_base, RISCV_BROM_CURR_UCODE_ID_OFF)?;
    let modsel_reg = reg_off(riscv_base, RISCV_BROM_MOD_SEL_OFF)?;

    mmio.write32(transcfg_reg, FALCON_FBIF_TRANSCFG_SYS_COH);
    mmio.write32(para_reg, params.sig_dmem_addr);
    mmio.write32(engid_reg, params.eng_id_mask);
    mmio.write32(ucode_reg, params.ucode_id);
    mmio.write32(modsel_reg, RISCV_BROM_MOD_SEL_RSA3K);
    mmio.write32(bootvec_reg, params.bootvec);
    mmio.write32(cpuctl_reg, FALCON_CPUCTL_STARTCPU);

    poll_reg(mmio, clock, cpuctl_reg, params.timeout_us, 1_000, |v| {
        (v & FALCON_CPUCTL_HALTED) != 0
    })?;
    Ok(())
}

/// Executes the `SEQ_OP_CORE_RESUME` sequence (Inventory A §1e step 17 & §5):
/// GSP reset into RISC-V -> `MAILBOX0/1 = libos_args_dma` -> start SEC2 ->
/// wait `scratch14` bit 26 (`BOOT_STAGE_3_HANDOFF`, 10 s) -> `SEC2 MB0 == 0` ->
/// `GSP FALCON_OS = app_version` -> wait `0x111388` bit 7 (`ACTIVE_STAT`).
fn exec_core_resume<M: Mmio, C: Clock>(
    mmio: &mut M,
    clock: &mut C,
    app_version: u32,
    libos_args_dma: u64,
) -> Result<(), HwError> {
    reset_gsp_into_riscv(mmio, clock)?;
    let (mb_lo, mb_hi) = split_u64_le(libos_args_dma);
    mmio.write32(REG_GSP_MAILBOX0, mb_lo);
    mmio.write32(REG_GSP_MAILBOX1, mb_hi);

    mmio.write32(REG_SEC2_CPUCTL, FALCON_CPUCTL_STARTCPU);

    poll_reg(
        mmio,
        clock,
        REG_BSI_SECURE_SCRATCH_14,
        CORE_RESUME_TIMEOUT_US,
        1_000,
        |v| (v & BSI_SCRATCH_14_BOOT_STAGE_3_HANDOFF) != 0,
    )?;

    let sec2_mb0 = read_mmio_checked(mmio, REG_SEC2_MAILBOX0)?;
    if sec2_mb0 != 0 {
        return Err(HwError::GspStatus(sec2_mb0));
    }

    mmio.write32(REG_GSP_FALCON_OS, app_version);

    poll_reg(
        mmio,
        clock,
        REG_GSP_RISCV_CPUCTL,
        RISCV_ACTIVE_TIMEOUT_US,
        1_000,
        |v| (v & RISCV_CPUCTL_ACTIVE_STAT) != 0,
    )?;
    Ok(())
}

/// Encodes the leading `GspFwWprMeta` header fields (magic, revision, layout
/// offsets/sizes, and `CLOCK_BOOST` flag) into a fixed 128-byte buffer.
fn encode_wpr_meta_header(layout: &WprLayout) -> [u8; WPR_META_HDR_BYTES] {
    let mut out = [0u8; WPR_META_HDR_BYTES];
    write_u64_at(&mut out, 0x00, GSP_FW_WPR_META_MAGIC);
    write_u64_at(&mut out, 0x08, GSP_FW_WPR_META_REVISION);
    write_u64_at(&mut out, 0x10, layout.fb_bytes);
    write_u64_at(&mut out, 0x18, layout.vga_workspace_offset);
    write_u64_at(&mut out, 0x20, layout.vga_workspace_size);
    write_u64_at(&mut out, 0x28, layout.frts_offset);
    write_u64_at(&mut out, 0x30, layout.frts_size);
    write_u64_at(&mut out, 0x38, layout.bootloader_offset);
    write_u64_at(&mut out, 0x40, layout.bootloader_size);
    write_u64_at(&mut out, 0x48, layout.fwimage_offset);
    write_u64_at(&mut out, 0x50, layout.fwimage_size);
    write_u64_at(&mut out, 0x58, layout.wpr_heap_offset);
    write_u64_at(&mut out, 0x60, layout.wpr_heap_size);
    write_u64_at(&mut out, 0x68, layout.non_wpr_heap_offset);
    write_u64_at(&mut out, 0x70, layout.non_wpr_heap_size);
    write_u64_at(&mut out, 0x78, u64::from(GSP_FW_WPR_META_FLAG_CLOCK_BOOST));
    out
}

fn write_u64_at(buf: &mut [u8], off: usize, val: u64) {
    let Some(end) = off.checked_add(8) else {
        return;
    };
    if let Some(slot) = buf.get_mut(off..end) {
        slot.copy_from_slice(&val.to_le_bytes());
    }
}
