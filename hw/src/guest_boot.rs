//! GA102 guest BAR0 register shadow and GSP boot finite-state machine.
//!
//! Implements Inventory B §1 for an Ampere GA102 (`0x172`) guest presenting a
//! physical GSP-RM boot path:
//!
//! * Seeded chip identity (`PMC_BOOT_0/1/42`), falcon `HWCFG2`, ucode fuses
//!   (GSP v2, SEC2 v1), production debug fuse, usable FB size (`0x1183a4` and
//!   `LOCAL_MEMORY_RANGE` `0x100ce0`), GFW boot status, PTIMER PLM, PCIe link
//!   capabilities, and MMU fault/access-counter buffer sizes.
//! * Trapped W1C `CPU_INTR` leaf/top registers and `CPU_INTR_LEAF_TRIGGER`
//!   (`0xB81640`) for `osVerifyInterrupts`.
//! * `MMU_INVALIDATE` (`0x30b0` / `0xB830b0`) trigger clear + mirror resync hook.
//! * Usermode (`0x810090`) and GA10x VF (`0xBB0090`) doorbell traps.
//! * Deterministic boot FSM: `Idle` -> `FwsecDone` -> `BooterDone` ->
//!   `QueueReady` -> `Unloading` -> `Idle`, preserving `FwsecDone` across the
//!   GSP RISC-V engine reset and keeping WPR2 active during `Unloading` until
//!   the SEC2 Booter Unload kick.

use vgpu_core::types::WIN_2M;

use crate::chip::{GA102_GUEST_IDENTITY, GuestIdentityProfile};

/// `NV_PMC_BOOT_0` register offset.
pub const REG_PMC_BOOT_0: u32 = 0x0000_0000;
/// `NV_PMC_BOOT_1` register offset (0 = physical GSP path).
pub const REG_PMC_BOOT_1: u32 = 0x0000_0004;
/// `NV_PMC_BOOT_42` register offset (HAL chip selection).
pub const REG_PMC_BOOT_42: u32 = 0x0000_0a00;
/// `NV_PBUS_VBIOS_SCRATCH(0x0E)` register offset (FWSEC-FRTS error code).
pub const REG_VBIOS_SCRATCH_0E: u32 = 0x0000_1438;
/// `NV_PBUS_BAR0_WINDOW` register offset (64 KiB-shifted VRAM base for PRAMIN).
pub const REG_PBUS_BAR0_WINDOW: u32 = 0x0000_1700;

/// Legacy `MMU_FAULT_BUFFER_SIZE_0` alias offset.
pub const REG_MMU_FAULT_BUF_SIZE_0_LEGACY: u32 = 0x0000_3010;
/// Legacy `MMU_FAULT_BUFFER_SIZE_1` alias offset.
pub const REG_MMU_FAULT_BUF_SIZE_1_LEGACY: u32 = 0x0000_3030;
/// Legacy `MMU_INVALIDATE_PDB` offset.
pub const REG_MMU_INVALIDATE_PDB_LEGACY: u32 = 0x0000_30a0;
/// Legacy `MMU_INVALIDATE_UPPER_PDB` offset.
pub const REG_MMU_INVALIDATE_UPPER_PDB_LEGACY: u32 = 0x0000_30a4;
/// Legacy `MMU_INVALIDATE` trigger offset.
pub const REG_MMU_INVALIDATE_LEGACY: u32 = 0x0000_30b0;
/// Legacy `MMU_ACCESS_CNTR_SIZE` alias offset.
pub const REG_MMU_ACCESS_CNTR_SIZE_LEGACY: u32 = 0x0000_3110;

/// `NV_PTIMER_TIME_0` (low 32 bits of wall-clock nanoseconds).
pub const REG_PTIMER_TIME_0: u32 = 0x0000_9400;
/// `NV_PTIMER_TIME_1` (high 32 bits of wall-clock nanoseconds).
pub const REG_PTIMER_TIME_1: u32 = 0x0000_9410;
/// `NV_PTIMER_PRI_PRIV_LEVEL_MASK`.
pub const REG_PTIMER_PLM: u32 = 0x0000_9430;

/// PCIe Gen3 x16 link capability register mirror.
pub const REG_PCIE_LINK_CAP: u32 = 0x0008_8084;
/// PCIe Gen3 x16 link status/control register mirror.
pub const REG_PCIE_LINK_CTRL: u32 = 0x0008_8088;

/// `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (mag/scale FB size).
pub const REG_LOCAL_MEMORY_RANGE: u32 = 0x0010_0ce0;

/// GSP falcon `IRQSSET` (W1S).
pub const REG_GSP_IRQSSET: u32 = 0x0011_0000;
/// GSP falcon `IRQSCLR` (W1C).
pub const REG_GSP_IRQSCLR: u32 = 0x0011_0004;
/// GSP falcon `IRQSTAT`.
pub const REG_GSP_IRQSTAT: u32 = 0x0011_0008;
/// GSP falcon `MAILBOX0` (low 32 bits of LibOS init-args GPA).
pub const REG_GSP_MAILBOX0: u32 = 0x0011_0040;
/// GSP falcon `MAILBOX1` (high 32 bits of LibOS init-args GPA).
pub const REG_GSP_MAILBOX1: u32 = 0x0011_0044;
/// GSP falcon `OS` (bootloader app version).
pub const REG_GSP_FALCON_OS: u32 = 0x0011_0080;
/// GSP falcon `HWCFG2`.
pub const REG_GSP_HWCFG2: u32 = 0x0011_00f4;
/// GSP falcon `CPUCTL`.
pub const REG_GSP_CPUCTL: u32 = 0x0011_0100;
/// GSP falcon `DMATRFCMD`.
pub const REG_GSP_DMATRFCMD: u32 = 0x0011_0118;
/// GSP falcon `CPUCTL_ALIAS`.
pub const REG_GSP_CPUCTL_ALIAS: u32 = 0x0011_0130;
/// GSP falcon `ENGINE` reset register.
pub const REG_GSP_ENGINE: u32 = 0x0011_03c0;
/// GSP command queue head doorbell (`0x110c00`).
pub const REG_GSP_QUEUE_HEAD0: u32 = 0x0011_0c00;
/// GSP command queue tail (`0x110c08`).
pub const REG_GSP_QUEUE_TAIL0: u32 = 0x0011_0c08;

/// GA10x GSP RISC-V `CPUCTL` (`ACTIVE_STAT` = bit 7).
pub const REG_GSP_RISCV_CPUCTL: u32 = 0x0011_1388;
/// GA10x GSP RISC-V `IRQMASK`.
pub const REG_GSP_RISCV_IRQMASK: u32 = 0x0011_1528;
/// GA10x GSP RISC-V `IRQDEST`.
pub const REG_GSP_RISCV_IRQDEST: u32 = 0x0011_152c;
/// GA10x GSP RISC-V `BCR_CTRL` (`VALID` = bit 0).
pub const REG_GSP_RISCV_BCR_CTRL: u32 = 0x0011_1668;

/// GFW boot PLM status (`= 1`).
pub const REG_GFW_BOOT_PLM: u32 = 0x0011_8128;
/// GFW boot completion progress (`= 0xff`).
pub const REG_GFW_BOOT_PROGRESS: u32 = 0x0011_8234;
/// GA10x `USABLE_FB_SIZE_IN_MB` (`fb_bytes >> 20`).
pub const REG_USABLE_FB_SIZE_MB: u32 = 0x0011_83a4;

/// `NV_PFB_PRI_MMU_WPR2_ADDR_LO`.
pub const REG_WPR2_ADDR_LO: u32 = 0x001f_a824;
/// `NV_PFB_PRI_MMU_WPR2_ADDR_HI`.
pub const REG_WPR2_ADDR_HI: u32 = 0x001f_a828;

/// Usermode channel doorbell (`0x810090`).
pub const REG_USERMODE_DOORBELL: u32 = 0x0081_0090;

/// GSP production debug fuse (`1` = production).
pub const REG_GSP_DEBUG_FUSE: u32 = 0x0082_074c;
/// SEC2 ucode version fuse window start (16 dwords, raw `1 << (v - 1)`, v=1).
pub const REG_SEC2_UCODE_FUSE_BASE: u32 = 0x0082_4140;
/// SEC2 ucode version fuse window end (exclusive).
pub const REG_SEC2_UCODE_FUSE_END: u32 = 0x0082_4180;
/// GSP ucode version fuse window start (16 dwords, raw `1 << (v - 1)`, v=2).
pub const REG_GSP_UCODE_FUSE_BASE: u32 = 0x0082_41c0;
/// GSP ucode version fuse window end (exclusive).
pub const REG_GSP_UCODE_FUSE_END: u32 = 0x0082_4200;

/// SEC2 falcon `MAILBOX0`.
pub const REG_SEC2_MAILBOX0: u32 = 0x0084_0040;
/// SEC2 falcon `MAILBOX1`.
pub const REG_SEC2_MAILBOX1: u32 = 0x0084_0044;
/// SEC2 falcon `HWCFG2`.
pub const REG_SEC2_HWCFG2: u32 = 0x0084_00f4;
/// SEC2 falcon `CPUCTL`.
pub const REG_SEC2_CPUCTL: u32 = 0x0084_0100;
/// SEC2 falcon `DMATRFCMD`.
pub const REG_SEC2_DMATRFCMD: u32 = 0x0084_0118;
/// SEC2 falcon `CPUCTL_ALIAS`.
pub const REG_SEC2_CPUCTL_ALIAS: u32 = 0x0084_0130;
/// SEC2 falcon `ENGINE` reset register.
pub const REG_SEC2_ENGINE: u32 = 0x0084_03c0;
/// GA10x SEC2 RISC-V `BCR_CTRL`.
pub const REG_SEC2_RISCV_BCR_CTRL: u32 = 0x0084_1668;

/// `NV_CTRL_CPU_INTR_LEAF(0)` base (16 dwords, W1C).
pub const REG_CPU_INTR_LEAF_BASE: u32 = 0x00b8_1000;
/// `NV_CTRL_CPU_INTR_LEAF_EN_SET(0)` base (16 dwords, W1S).
pub const REG_CPU_INTR_LEAF_EN_SET_BASE: u32 = 0x00b8_1200;
/// `NV_CTRL_CPU_INTR_LEAF_EN_CLEAR(0)` base (16 dwords, W1C).
pub const REG_CPU_INTR_LEAF_EN_CLR_BASE: u32 = 0x00b8_1400;
/// `NV_CTRL_CPU_INTR_TOP(0)` base (2 dwords, W1C).
pub const REG_CPU_INTR_TOP_BASE: u32 = 0x00b8_1600;
/// `NV_CTRL_CPU_INTR_TOP_EN_SET(0)` base (2 dwords, W1S).
pub const REG_CPU_INTR_TOP_EN_SET_BASE: u32 = 0x00b8_1608;
/// `NV_CTRL_CPU_INTR_TOP_EN_CLEAR(0)` base (2 dwords, W1C).
pub const REG_CPU_INTR_TOP_EN_CLR_BASE: u32 = 0x00b8_1610;
/// `NV_CTRL_CPU_INTR_LEAF_TRIGGER` (`osVerifyInterrupts` trigger).
pub const REG_CPU_INTR_LEAF_TRIGGER: u32 = 0x00b8_1640;

/// GA10x `MMU_FAULT_BUFFER_SIZE_0`.
pub const REG_MMU_FAULT_BUF_SIZE_0: u32 = 0x00b8_3010;
/// GA10x `MMU_FAULT_BUFFER_SIZE_1`.
pub const REG_MMU_FAULT_BUF_SIZE_1: u32 = 0x00b8_3030;
/// GA10x `MMU_INVALIDATE_PDB`.
pub const REG_MMU_INVALIDATE_PDB: u32 = 0x00b8_30a0;
/// GA10x `MMU_INVALIDATE_UPPER_PDB`.
pub const REG_MMU_INVALIDATE_UPPER_PDB: u32 = 0x00b8_30a4;
/// GA10x `MMU_INVALIDATE` trigger.
pub const REG_MMU_INVALIDATE: u32 = 0x00b8_30b0;
/// GA10x `MMU_ACCESS_CNTR_SIZE`.
pub const REG_MMU_ACCESS_CNTR_SIZE: u32 = 0x00b8_3110;

/// GA10x VF channel doorbell (`0xBB0090`).
pub const REG_VF_DOORBELL: u32 = 0x00bb_0090;

/// GA102 `PMC_BOOT_0` seed (`GA102` rev A1).
pub const GA102_PMC_BOOT_0: u32 = 0xb720_00a1;
/// GA102 `PMC_BOOT_42` seed.
pub const GA102_PMC_BOOT_42: u32 = 0x172a_1000;
/// GA102 `HWCFG2` seed (`RESET_READY | RISCV | scrub done`).
pub const GA102_HWCFG2_SEED: u32 = 0x8000_0400;
/// Falcon `CPUCTL_STARTCPU` bit (bit 1).
pub const FALCON_CPUCTL_STARTCPU: u32 = 1 << 1;
/// Falcon `CPUCTL_HALTED` bit (bit 4).
pub const FALCON_CPUCTL_HALTED: u32 = 1 << 4;
/// Falcon `DMATRFCMD_IDLE` bit (bit 1).
pub const FALCON_DMATRFCMD_IDLE: u32 = 1 << 1;
/// Falcon `ENGINE_RESET` bit (bit 0).
pub const FALCON_ENGINE_RESET: u32 = 1 << 0;
/// Falcon `SWGEN0` interrupt bit (bit 6).
pub const FALCON_IRQ_SWGEN0: u32 = 1 << 6;
/// GA10x `RISCV_CPUCTL_ACTIVE_STAT` bit (bit 7).
pub const GA10X_RISCV_ACTIVE_BIT: u32 = 1 << 7;
/// GA10x `RISCV_BCR_CTRL_VALID` bit (bit 0).
pub const GA10X_RISCV_BCR_VALID: u32 = 1 << 0;
/// `MMU_INVALIDATE_TRIGGER` bit (bit 31).
pub const MMU_INVALIDATE_TRIGGER_BIT: u32 = 1 << 31;

/// GSP ucode fuse raw value for version 2 (`1 << (2 - 1)`).
pub const GA102_GSP_UCODE_FUSE: u32 = 1 << 1;
/// SEC2 ucode fuse raw value for version 1 (`1 << (1 - 1)`).
pub const GA102_SEC2_UCODE_FUSE: u32 = 1 << 0;

/// GSP event interrupt vector (`LEAF[4]` bit 27, `TOP[0]` bit 2).
pub const GSP_EVENT_INTR_VECTOR: u32 = 155;

/// Number of `CPU_INTR_LEAF` registers modeled (512 vectors).
const NUM_INTR_LEAVES: usize = 16;
/// Number of `CPU_INTR_TOP` registers modeled.
const NUM_INTR_TOPS: usize = 2;
/// 1 MiB FRTS region size inside WPR2.
const FRTS_SIZE_BYTES: u64 = 0x0010_0000;

/// Guest GSP boot lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestBootState {
    /// Initial state before FWSEC-FRTS runs on the GSP falcon.
    Idle,
    /// FWSEC-FRTS completed and WPR2 is configured; awaiting SEC2 Booter Load.
    /// An engine reset in this state keeps `FwsecDone`.
    FwsecDone,
    /// SEC2 Booter Load completed and GSP RISC-V is active; awaiting queue setup.
    BooterDone,
    /// Guest command/status queues are initialized and `GSP_INIT_DONE` was posted.
    QueueReady,
    /// Teardown engine reset seen after `BooterDone`/`QueueReady`; WPR2 stays up
    /// until the SEC2 Booter Unload kick returns the state to `Idle`.
    Unloading,
}

/// Side effect returned by [`GuestBar0Model::mmio_write32`] or
/// [`GuestBar0Model::raise_gsp_event_irq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestTrapAction {
    /// No host action required.
    None,
    /// Signal MSI-X vector 0 to the guest.
    RaiseMsix0,
    /// Guest triggered `MMU_INVALIDATE`; resync mirrored page tables and flush TLB.
    MmuInvalidate,
    /// Guest rang a channel doorbell (`0x810090` or `0xBB0090`).
    Doorbell {
        /// Raw work-submit token written by the guest.
        token: u32,
    },
    /// SEC2 Booter Load completed; host should parse the guest RPC queues at `rmargs_gpa`.
    BooterLoaded {
        /// 64-bit guest physical address from `GSP_MAILBOX0 | (GSP_MAILBOX1 << 32)`.
        rmargs_gpa: u64,
    },
    /// SEC2 Booter Unload completed; WPR2 is down and boot state returned to `Idle`.
    BooterUnloaded,
    /// Guest wrote the GSP command queue head (`0x110c00`) to wake RPC processing.
    GspQueueKick {
        /// Queue head index written by the guest.
        head: u32,
    },
}

/// Emulated GA102 BAR0 register model and GSP boot FSM for a single guest VM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestBar0Model {
    guest_id: GuestIdentityProfile,
    fb_bytes: u64,
    usable_fb_mb: u32,
    local_memory_range: u32,
    state: GuestBootState,

    vbios_scratch_0e: u32,
    bar0_window: u32,
    wpr2_lo: u32,
    wpr2_hi: u32,

    gsp_irqstat: u32,
    gsp_mailbox0: u32,
    gsp_mailbox1: u32,
    gsp_falcon_os: u32,
    gsp_cpuctl: u32,
    gsp_riscv_cpuctl: u32,
    gsp_riscv_irqmask: u32,
    gsp_riscv_irqdest: u32,
    gsp_riscv_bcr_ctrl: u32,
    gsp_queue_head0: u32,
    gsp_queue_tail0: u32,

    sec2_mailbox0: u32,
    sec2_mailbox1: u32,
    sec2_cpuctl: u32,
    sec2_riscv_bcr_ctrl: u32,

    intr_leaf: [u32; NUM_INTR_LEAVES],
    intr_leaf_en: [u32; NUM_INTR_LEAVES],
    intr_top: [u32; NUM_INTR_TOPS],
    intr_top_en: [u32; NUM_INTR_TOPS],

    mmu_invalidate_pdb: u32,
    mmu_invalidate_upper_pdb: u32,
    mmu_invalidate_val: u32,
}

impl GuestBar0Model {
    /// Create a new GA102 BAR0 model seeded for a guest with `fb_bytes` of VRAM.
    #[must_use]
    pub fn new(fb_bytes: u64) -> Self {
        Self::new_with_identity(fb_bytes, GA102_GUEST_IDENTITY)
    }

    /// Create a new BAR0 model with an explicit guest-visible identity profile
    /// (decoupling host silicon identity from guest-visible BAR0 registers).
    #[must_use]
    pub fn new_with_identity(fb_bytes: u64, guest_id: GuestIdentityProfile) -> Self {
        let usable_fb_mb = lo32(fb_bytes.wrapping_shr(20));
        let local_memory_range = encode_local_memory_range(fb_bytes);

        Self {
            guest_id,
            fb_bytes,
            usable_fb_mb,
            local_memory_range,
            state: GuestBootState::Idle,

            vbios_scratch_0e: 0,
            bar0_window: 0,
            wpr2_lo: 0,
            wpr2_hi: 0,

            gsp_irqstat: 0,
            gsp_mailbox0: 0,
            gsp_mailbox1: 0,
            gsp_falcon_os: 0,
            gsp_cpuctl: FALCON_CPUCTL_HALTED,
            gsp_riscv_cpuctl: 0,
            gsp_riscv_irqmask: 0,
            gsp_riscv_irqdest: 0,
            gsp_riscv_bcr_ctrl: GA10X_RISCV_BCR_VALID,
            gsp_queue_head0: 0,
            gsp_queue_tail0: 0,

            sec2_mailbox0: 0,
            sec2_mailbox1: 0,
            sec2_cpuctl: FALCON_CPUCTL_HALTED,
            sec2_riscv_bcr_ctrl: GA10X_RISCV_BCR_VALID,

            intr_leaf: [0; NUM_INTR_LEAVES],
            intr_leaf_en: [0; NUM_INTR_LEAVES],
            intr_top: [0; NUM_INTR_TOPS],
            intr_top_en: [0; NUM_INTR_TOPS],

            mmu_invalidate_pdb: 0,
            mmu_invalidate_upper_pdb: 0,
            mmu_invalidate_val: 0,
        }
    }

    /// Cold-resets the guest BAR0 model (e.g. on `VFIO_DEVICE_RESET` or close),
    /// preserving the guest-visible identity profile selected at construction.
    pub fn reset(&mut self) {
        *self = Self::new_with_identity(self.fb_bytes, self.guest_id);
    }

    /// Returns the current `PBUS_BAR0_WINDOW` (`0x1700`) value.
    #[must_use]
    pub fn bar0_window(&self) -> u32 {
        self.bar0_window
    }

    /// Current guest boot FSM state.
    #[must_use]
    pub fn state(&self) -> GuestBootState {
        self.state
    }

    /// Guest VRAM size in bytes configured on this model.
    #[must_use]
    pub fn fb_bytes(&self) -> u64 {
        self.fb_bytes
    }

    /// Last `MMU_INVALIDATE_PDB` register value written by the guest.
    #[must_use]
    pub fn last_invalidate_pdb(&self) -> u32 {
        self.mmu_invalidate_pdb
    }

    /// Advance `BooterDone` -> `QueueReady` once the host has parsed the guest
    /// RPC queues and posted `GSP_INIT_DONE`.
    pub fn mark_queue_ready(&mut self) {
        if self.state == GuestBootState::BooterDone {
            self.state = GuestBootState::QueueReady;
        }
    }

    /// Raise a GSP event / reply interrupt (vector 155) for the guest.
    ///
    /// Sets `SWGEN0` in RISC-V `IRQMASK`/`IRQDEST` (`0x111528`/`0x11152c`) and
    /// falcon `IRQSTAT`, sets `CPU_INTR LEAF[4]` bit 27 and `TOP[0]` bit 2, and
    /// returns [`GuestTrapAction::RaiseMsix0`].
    #[must_use]
    pub fn raise_gsp_event_irq(&mut self) -> GuestTrapAction {
        self.gsp_riscv_irqmask |= FALCON_IRQ_SWGEN0;
        self.gsp_riscv_irqdest |= FALCON_IRQ_SWGEN0;
        self.gsp_irqstat |= FALCON_IRQ_SWGEN0;
        self.set_cpu_intr_vector(GSP_EVENT_INTR_VECTOR);
        GuestTrapAction::RaiseMsix0
    }

    /// Raise GA102 Subtree 0 (`LEAF[0..1]`, vectors `0..63`) non-stall engine
    /// completion interrupts (GR0/CE/NVDEC/NVENC), masked by guest `LEAF_EN[0..1]`.
    /// Returns `true` when at least one enabled bit was raised and `TOP_EN[0]` bit 0
    /// is enabled so the caller should inject MSI-X vector 0.
    #[must_use]
    pub fn raise_nonstall_mask(&mut self, leaf0_mask: u32, leaf1_mask: u32) -> bool {
        let m0 = leaf0_mask & self.intr_leaf_en[0];
        let m1 = leaf1_mask & self.intr_leaf_en[1];
        if m0 == 0 && m1 == 0 {
            return false;
        }
        self.intr_leaf[0] |= m0;
        self.intr_leaf[1] |= m1;
        self.recompute_intr_top_for_leaf(0);
        (self.intr_top_en[0] & 1) != 0
    }

    /// Read a 32-bit BAR0 register at byte offset `off`, returning `Some(val)`
    /// if the register is modeled by [`GuestBar0Model`] or `None` if unmodeled.
    #[must_use]
    pub fn mmio_read32_opt(&self, off: u32, now_ns: u64) -> Option<u32> {
        if let Some(v) = self.read_fuse_or_intr(off) {
            return Some(v);
        }
        match off {
            REG_PMC_BOOT_0 => Some(self.guest_id.bar0_pmc_boot_0),
            REG_PMC_BOOT_1 => Some(0),
            REG_PMC_BOOT_42 => Some(self.guest_id.bar0_pmc_boot_42),
            REG_VBIOS_SCRATCH_0E => Some(self.vbios_scratch_0e),
            REG_PBUS_BAR0_WINDOW => Some(self.bar0_window),

            REG_PTIMER_TIME_0 => Some(lo32(now_ns)),
            REG_PTIMER_TIME_1 => Some(hi32(now_ns)),
            REG_PTIMER_PLM => Some(0x10),

            REG_PCIE_LINK_CAP => Some(0x103),
            REG_PCIE_LINK_CTRL => Some(0x0103_0000),

            REG_LOCAL_MEMORY_RANGE => Some(self.local_memory_range),
            REG_USABLE_FB_SIZE_MB => Some(self.usable_fb_mb),
            REG_GFW_BOOT_PLM | REG_GSP_DEBUG_FUSE => Some(1),
            REG_GFW_BOOT_PROGRESS => Some(0xff),

            REG_WPR2_ADDR_LO => Some(self.wpr2_lo),
            REG_WPR2_ADDR_HI => Some(self.wpr2_hi),

            REG_GSP_IRQSTAT => Some(self.gsp_irqstat),
            REG_GSP_MAILBOX0 => Some(self.gsp_mailbox0),
            REG_GSP_MAILBOX1 => Some(self.gsp_mailbox1),
            REG_GSP_FALCON_OS => Some(self.gsp_falcon_os),
            REG_GSP_HWCFG2 | REG_SEC2_HWCFG2 => Some(GA102_HWCFG2_SEED),
            REG_GSP_CPUCTL | REG_GSP_CPUCTL_ALIAS => Some(self.gsp_cpuctl),
            REG_GSP_DMATRFCMD | REG_SEC2_DMATRFCMD => Some(FALCON_DMATRFCMD_IDLE),
            REG_GSP_QUEUE_HEAD0 => Some(self.gsp_queue_head0),
            REG_GSP_QUEUE_TAIL0 => Some(self.gsp_queue_tail0),
            REG_GSP_RISCV_CPUCTL => Some(self.gsp_riscv_cpuctl),
            REG_GSP_RISCV_IRQMASK => Some(self.gsp_riscv_irqmask),
            REG_GSP_RISCV_IRQDEST => Some(self.gsp_riscv_irqdest),
            REG_GSP_RISCV_BCR_CTRL => Some(self.gsp_riscv_bcr_ctrl | GA10X_RISCV_BCR_VALID),

            REG_SEC2_MAILBOX0 => Some(self.sec2_mailbox0),
            REG_SEC2_MAILBOX1 => Some(self.sec2_mailbox1),
            REG_SEC2_CPUCTL | REG_SEC2_CPUCTL_ALIAS => Some(self.sec2_cpuctl),
            REG_SEC2_RISCV_BCR_CTRL => Some(self.sec2_riscv_bcr_ctrl | GA10X_RISCV_BCR_VALID),

            REG_MMU_FAULT_BUF_SIZE_0 | REG_MMU_FAULT_BUF_SIZE_0_LEGACY => Some(0x800),
            REG_MMU_FAULT_BUF_SIZE_1 | REG_MMU_FAULT_BUF_SIZE_1_LEGACY => Some(0x80),
            REG_MMU_ACCESS_CNTR_SIZE | REG_MMU_ACCESS_CNTR_SIZE_LEGACY => Some(0x1000),
            REG_MMU_INVALIDATE_PDB | REG_MMU_INVALIDATE_PDB_LEGACY => Some(self.mmu_invalidate_pdb),
            REG_MMU_INVALIDATE_UPPER_PDB | REG_MMU_INVALIDATE_UPPER_PDB_LEGACY => {
                Some(self.mmu_invalidate_upper_pdb)
            }
            REG_MMU_INVALIDATE | REG_MMU_INVALIDATE_LEGACY => Some(self.mmu_invalidate_val),

            _ => None,
        }
    }

    /// Read a 32-bit BAR0 register at byte offset `off`, using `now_ns` for `PTIMER`.
    #[must_use]
    pub fn mmio_read32(&self, off: u32, now_ns: u64) -> u32 {
        self.mmio_read32_opt(off, now_ns).unwrap_or(0)
    }

    /// Write a 32-bit BAR0 register at byte offset `off`, returning any host
    /// trap side effect produced by the write.
    #[must_use]
    pub fn mmio_write32(&mut self, off: u32, val: u32) -> GuestTrapAction {
        if let Some(action) = self.write_cpu_intr(off, val) {
            return action;
        }
        match off {
            REG_PBUS_BAR0_WINDOW => {
                self.bar0_window = val;
                GuestTrapAction::None
            }
            REG_USERMODE_DOORBELL | REG_VF_DOORBELL => GuestTrapAction::Doorbell { token: val },

            REG_MMU_INVALIDATE_PDB | REG_MMU_INVALIDATE_PDB_LEGACY => {
                self.mmu_invalidate_pdb = val;
                GuestTrapAction::None
            }
            REG_MMU_INVALIDATE_UPPER_PDB | REG_MMU_INVALIDATE_UPPER_PDB_LEGACY => {
                self.mmu_invalidate_upper_pdb = val;
                GuestTrapAction::None
            }
            REG_MMU_INVALIDATE | REG_MMU_INVALIDATE_LEGACY => {
                self.mmu_invalidate_val = val & !MMU_INVALIDATE_TRIGGER_BIT;
                if val == 0 {
                    GuestTrapAction::None
                } else {
                    GuestTrapAction::MmuInvalidate
                }
            }

            REG_GSP_IRQSSET => {
                self.gsp_irqstat |= val;
                GuestTrapAction::None
            }
            REG_GSP_IRQSCLR => {
                self.gsp_irqstat &= !val;
                GuestTrapAction::None
            }
            REG_GSP_MAILBOX0 => {
                self.gsp_mailbox0 = val;
                GuestTrapAction::None
            }
            REG_GSP_MAILBOX1 => {
                self.gsp_mailbox1 = val;
                GuestTrapAction::None
            }
            REG_GSP_FALCON_OS => {
                self.gsp_falcon_os = val;
                GuestTrapAction::None
            }
            REG_GSP_QUEUE_HEAD0 => {
                self.gsp_queue_head0 = val;
                GuestTrapAction::GspQueueKick { head: val }
            }
            REG_GSP_QUEUE_TAIL0 => {
                self.gsp_queue_tail0 = val;
                GuestTrapAction::None
            }
            REG_GSP_RISCV_IRQMASK => {
                self.gsp_riscv_irqmask = val;
                GuestTrapAction::None
            }
            REG_GSP_RISCV_IRQDEST => {
                self.gsp_riscv_irqdest = val;
                GuestTrapAction::None
            }
            REG_GSP_RISCV_BCR_CTRL => {
                self.gsp_riscv_bcr_ctrl = val | GA10X_RISCV_BCR_VALID;
                GuestTrapAction::None
            }
            REG_SEC2_MAILBOX0 => {
                self.sec2_mailbox0 = val;
                GuestTrapAction::None
            }
            REG_SEC2_MAILBOX1 => {
                self.sec2_mailbox1 = val;
                GuestTrapAction::None
            }
            REG_SEC2_RISCV_BCR_CTRL => {
                self.sec2_riscv_bcr_ctrl = val | GA10X_RISCV_BCR_VALID;
                GuestTrapAction::None
            }

            REG_GSP_CPUCTL | REG_GSP_CPUCTL_ALIAS => self.handle_gsp_cpuctl_write(val),
            REG_GSP_ENGINE => self.handle_gsp_engine_write(val),
            REG_SEC2_CPUCTL | REG_SEC2_CPUCTL_ALIAS => self.handle_sec2_cpuctl_write(val),

            _ => GuestTrapAction::None,
        }
    }

    fn handle_gsp_cpuctl_write(&mut self, val: u32) -> GuestTrapAction {
        if (val & FALCON_CPUCTL_STARTCPU) == 0 {
            self.gsp_cpuctl = val;
            return GuestTrapAction::None;
        }
        self.gsp_cpuctl = FALCON_CPUCTL_HALTED;
        if self.state == GuestBootState::Idle {
            let (lo, hi) = compute_wpr2_bounds(self.fb_bytes);
            self.wpr2_lo = lo;
            self.wpr2_hi = hi;
            self.vbios_scratch_0e = 0;
            self.state = GuestBootState::FwsecDone;
        }
        GuestTrapAction::None
    }

    fn handle_gsp_engine_write(&mut self, val: u32) -> GuestTrapAction {
        if (val & FALCON_ENGINE_RESET) == 0 {
            return GuestTrapAction::None;
        }
        self.gsp_cpuctl = FALCON_CPUCTL_HALTED;
        match self.state {
            // Reset into RISC-V at FwsecDone MUST keep FwsecDone.
            GuestBootState::Idle | GuestBootState::FwsecDone | GuestBootState::Unloading => {}
            // Engine reset after BooterDone enters Unloading while keeping WPR2 up
            // until the SEC2 Booter Unload kick.
            GuestBootState::BooterDone | GuestBootState::QueueReady => {
                self.gsp_riscv_cpuctl &= !GA10X_RISCV_ACTIVE_BIT;
                self.state = GuestBootState::Unloading;
            }
        }
        GuestTrapAction::None
    }

    fn handle_sec2_cpuctl_write(&mut self, val: u32) -> GuestTrapAction {
        if (val & FALCON_CPUCTL_STARTCPU) == 0 {
            self.sec2_cpuctl = val;
            return GuestTrapAction::None;
        }
        self.sec2_cpuctl = FALCON_CPUCTL_HALTED;
        self.sec2_mailbox0 = 0;
        match self.state {
            GuestBootState::FwsecDone
            | GuestBootState::BooterDone
            | GuestBootState::QueueReady => {
                self.gsp_riscv_cpuctl |= GA10X_RISCV_ACTIVE_BIT;
                self.state = GuestBootState::BooterDone;
                let rmargs_gpa = join_u64(self.gsp_mailbox1, self.gsp_mailbox0);
                GuestTrapAction::BooterLoaded { rmargs_gpa }
            }
            GuestBootState::Unloading => {
                self.wpr2_lo = 0;
                self.wpr2_hi = 0;
                self.gsp_riscv_cpuctl &= !GA10X_RISCV_ACTIVE_BIT;
                self.state = GuestBootState::Idle;
                GuestTrapAction::BooterUnloaded
            }
            GuestBootState::Idle => GuestTrapAction::None,
        }
    }

    fn read_fuse_or_intr(&self, off: u32) -> Option<u32> {
        if (off & 3) != 0 {
            return None;
        }
        if (REG_GSP_UCODE_FUSE_BASE..REG_GSP_UCODE_FUSE_END).contains(&off) {
            return Some(GA102_GSP_UCODE_FUSE);
        }
        if (REG_SEC2_UCODE_FUSE_BASE..REG_SEC2_UCODE_FUSE_END).contains(&off) {
            return Some(GA102_SEC2_UCODE_FUSE);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_LEAF_BASE, NUM_INTR_LEAVES) {
            return self.intr_leaf.get(idx).copied();
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_LEAF_EN_SET_BASE, NUM_INTR_LEAVES)
            .or_else(|| reg_index(off, REG_CPU_INTR_LEAF_EN_CLR_BASE, NUM_INTR_LEAVES))
        {
            return self.intr_leaf_en.get(idx).copied();
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_TOP_BASE, NUM_INTR_TOPS) {
            return self.intr_top.get(idx).copied();
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_TOP_EN_SET_BASE, NUM_INTR_TOPS)
            .or_else(|| reg_index(off, REG_CPU_INTR_TOP_EN_CLR_BASE, NUM_INTR_TOPS))
        {
            return self.intr_top_en.get(idx).copied();
        }
        None
    }

    fn write_cpu_intr(&mut self, off: u32, val: u32) -> Option<GuestTrapAction> {
        if (off & 3) != 0 {
            return None;
        }
        if off == REG_CPU_INTR_LEAF_TRIGGER {
            if val == 0 {
                return Some(GuestTrapAction::None);
            }
            self.set_cpu_intr_vector(val);
            return Some(GuestTrapAction::RaiseMsix0);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_LEAF_BASE, NUM_INTR_LEAVES) {
            if let Some(slot) = self.intr_leaf.get_mut(idx) {
                *slot &= !val;
            }
            self.recompute_intr_top_for_leaf(idx);
            return Some(GuestTrapAction::None);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_LEAF_EN_SET_BASE, NUM_INTR_LEAVES) {
            if let Some(slot) = self.intr_leaf_en.get_mut(idx) {
                *slot |= val;
            }
            return Some(GuestTrapAction::None);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_LEAF_EN_CLR_BASE, NUM_INTR_LEAVES) {
            if let Some(slot) = self.intr_leaf_en.get_mut(idx) {
                *slot &= !val;
            }
            return Some(GuestTrapAction::None);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_TOP_BASE, NUM_INTR_TOPS) {
            if let Some(slot) = self.intr_top.get_mut(idx) {
                *slot &= !val;
            }
            return Some(GuestTrapAction::None);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_TOP_EN_SET_BASE, NUM_INTR_TOPS) {
            if let Some(slot) = self.intr_top_en.get_mut(idx) {
                *slot |= val;
            }
            return Some(GuestTrapAction::None);
        }
        if let Some(idx) = reg_index(off, REG_CPU_INTR_TOP_EN_CLR_BASE, NUM_INTR_TOPS) {
            if let Some(slot) = self.intr_top_en.get_mut(idx) {
                *slot &= !val;
            }
            return Some(GuestTrapAction::None);
        }
        None
    }

    fn set_cpu_intr_vector(&mut self, vector: u32) {
        let leaf_idx = usize::try_from(vector.wrapping_shr(5)).unwrap_or(NUM_INTR_LEAVES);
        let leaf_bit = vector & 31;
        if let Some(leaf) = self.intr_leaf.get_mut(leaf_idx) {
            *leaf |= 1u32.wrapping_shl(leaf_bit);
            self.recompute_intr_top_for_leaf(leaf_idx);
        }
    }

    fn recompute_intr_top_for_leaf(&mut self, leaf_idx: usize) {
        let pair_base = leaf_idx & !1usize;
        let pair_hi = pair_base | 1usize;
        let active = self.intr_leaf.get(pair_base).copied().unwrap_or(0) != 0
            || self.intr_leaf.get(pair_hi).copied().unwrap_or(0) != 0;
        let top_bit_total = leaf_idx.wrapping_shr(1);
        let top_idx = top_bit_total.wrapping_shr(5);
        let top_bit = u32::try_from(top_bit_total & 31).unwrap_or(0);
        let mask = 1u32.wrapping_shl(top_bit);
        if let Some(top) = self.intr_top.get_mut(top_idx) {
            if active {
                *top |= mask;
            } else {
                *top &= !mask;
            }
        }
    }
}

/// Encode `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (`LOWER_MAG[9:4]`, `LOWER_SCALE[3:0]`).
#[must_use]
pub fn encode_local_memory_range(fb_bytes: u64) -> u32 {
    let mut mag = fb_bytes.wrapping_shr(20);
    let mut scale: u32 = 0;
    while mag > 0x3f && scale < 15 {
        mag = mag.wrapping_shr(1);
        scale = scale.saturating_add(1);
    }
    let mag_field = lo32(mag & 0x3f).wrapping_shl(4);
    mag_field | (scale & 0x0f)
}

/// Compute `(WPR2_ADDR_LO, WPR2_ADDR_HI)` from `fb_bytes - 2 MiB`.
#[must_use]
pub fn compute_wpr2_bounds(fb_bytes: u64) -> (u32, u32) {
    let frts_base = fb_bytes.saturating_sub(WIN_2M);
    let frts_end = frts_base.saturating_add(FRTS_SIZE_BYTES);
    let lo = lo32(frts_base.wrapping_shr(12).wrapping_shl(4));
    let hi_raw = lo32(frts_end.wrapping_shr(12).wrapping_shl(4));
    let hi = if hi_raw == 0 { 0x0010_0000 } else { hi_raw };
    (lo, hi)
}

fn reg_index(off: u32, base: u32, count: usize) -> Option<usize> {
    let delta = off.checked_sub(base)?;
    if (delta & 3) != 0 {
        return None;
    }
    let idx = usize::try_from(delta.wrapping_shr(2)).ok()?;
    if idx < count { Some(idx) } else { None }
}

const fn lo32(v: u64) -> u32 {
    let [b0, b1, b2, b3, _, _, _, _] = v.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

const fn hi32(v: u64) -> u32 {
    let [_, _, _, _, b4, b5, b6, b7] = v.to_le_bytes();
    u32::from_le_bytes([b4, b5, b6, b7])
}

fn join_u64(hi: u32, lo: u32) -> u64 {
    u64::from(hi).wrapping_shl(32) | u64::from(lo)
}
