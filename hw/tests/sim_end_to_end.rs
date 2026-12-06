//! Userspace GA102 (`570.144`) hardware simulator, end-to-end Phase A proxy,
//! dual-flavor channel backend, and `vgsp_gtrace` v1 replay tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

use std::collections::{HashMap, VecDeque};

use vgpu_core::types::{Generation, OwnerKey, VmId, VramSlice, WIN_2M};
use vgpu_hw::backends::{
    ForwardBackend, ForwardHostOps, RamfcAuthLevel, TailPollReadback, VPIPE_MAX, VerbatimBackend,
    VerbatimHostOps, VerbatimLaneReadback, ga10x_userd_offset, sem_reached,
};
use vgpu_hw::ga102::{
    BSI_SCRATCH_14_BOOT_STAGE_3_HANDOFF, FALCON_CPUCTL_HALTED, FALCON_CPUCTL_STARTCPU,
    FALCON_HWCFG2_RISCV_PRESENT, FUSE_DEBUG_DIS_PROD_BIT, GA102_PMC_BOOT_0, GFW_BOOT_PROGRESS_OK,
    GSP_MAILBOX0_SUSPENDED, PTIMER_PLM_WRITE_BIT, REG_BSI_SECURE_SCRATCH_14,
    REG_FUSE_GSP_DEBUG_DIS, REG_GFW_BOOT_PLM, REG_GFW_BOOT_PROGRESS, REG_GSP_CPUCTL,
    REG_GSP_FALCON_OS, REG_GSP_HWCFG2, REG_GSP_MAILBOX0, REG_GSP_QUEUE_DOORBELL,
    REG_GSP_RISCV_CPUCTL, REG_PMC_BOOT_0, REG_PTIMER_PLM, REG_PTIMER_TIME_0, REG_PTIMER_TIME_1,
    REG_SEC2_CPUCTL, REG_SEC2_HWCFG2, REG_SEC2_MAILBOX0, REG_VBIOS_SCRATCH_0E, REG_WPR2_ADDR_HI,
    REG_WPR2_ADDR_LO, RISCV_CPUCTL_ACTIVE_STAT, WPR2_ADDR_VAL_SHIFT, compute_wpr_layout,
    gsp_ucode_fuse_reg, sec2_ucode_fuse_reg,
};
use vgpu_hw::gtrace::{
    GtraceRing, ReplyHow, RpcTraceFields, TraceDir, format_event, format_header, parse_event_line,
};
use vgpu_hw::guest_boot::{
    FALCON_ENGINE_RESET, GA102_PMC_BOOT_42, GuestBar0Model, GuestBootState, GuestTrapAction,
    MMU_INVALIDATE_TRIGGER_BIT, REG_CPU_INTR_LEAF_TRIGGER, REG_GSP_ENGINE, REG_GSP_MAILBOX1,
    REG_MMU_INVALIDATE, REG_VF_DOORBELL,
};
use vgpu_hw::host_boot::{
    HostBootFsm, HostBootState, SEQ_HDR_SIZE, SEQ_OP_CORE_RESUME, SEQ_OP_REG_MODIFY,
    SEQ_OP_REG_WRITE,
};
use vgpu_hw::proxy::{
    ForwardedReply, NV_ERR_INVALID_ARGUMENT, NV_ERR_NOT_SUPPORTED, NV_OK, PassthroughProxy,
    ProxyHostTransport, ProxyMode, ProxyRpcReply, ProxyTraceEvent, RPC_FN_CONTINUATION_RECORD,
    RPC_FN_GET_GSP_STATIC_INFO, RPC_FN_GSP_RM_ALLOC, RPC_FN_GSP_RM_CONTROL,
    RPC_FN_GSP_SET_SYSTEM_INFO, RPC_FN_SET_GUEST_SYSTEM_INFO, RPC_FN_SET_PAGE_DIRECTORY,
    RPC_FN_SET_REGISTRY, RPC_FN_UNLOADING_GUEST_DRIVER, RPC_FN_UPDATE_BAR_PDE, STATIC_INFO_LEN,
    StaticInfoFbOffsets,
};
use vgpu_hw::rpc_codec::{
    EV_INIT_DONE, EV_RUN_CPU_SEQUENCER, FN_CONTINUATION_RECORD, FN_GSP_RM_ALLOC,
    FN_GSP_SET_SYSTEM_INFO, FN_SET_REGISTRY, FN_UNLOADING_GUEST_DRIVER, MAX_RPC_PAYLOAD_SINGLE,
    QUEUE_ELEM_SIZE, RpcHeader, decode_record, encode_record, split_continuation,
};
use vgpu_hw::traits::{
    BackendChannelId, BackendFlavor, ChannelBackend, ChannelCreateReq, Clock, Dma, DmaBuf,
    GpfifoEntry, GspQueue, HwError, Mmio,
};

// ---------------------------------------------------------------------------
// Simulated GA102 hardware for HostBootFsm tests
// ---------------------------------------------------------------------------

struct SimClock {
    wall_ns: u64,
    mono_us: u64,
}

impl SimClock {
    fn new() -> Self {
        Self {
            wall_ns: 0x0000_1234_5678_9abc,
            mono_us: 0,
        }
    }
}

impl Clock for SimClock {
    fn wall_time_ns(&self) -> u64 {
        self.wall_ns
    }

    fn mono_us(&self) -> u64 {
        self.mono_us
    }

    fn delay_us(&mut self, us: u64) {
        self.mono_us += us;
        self.wall_ns += us * 1_000;
    }
}

struct SimDma {
    next_id: u32,
    next_addr: u64,
    bufs: HashMap<u32, Vec<u8>>,
}

impl SimDma {
    fn new() -> Self {
        Self {
            next_id: 1,
            next_addr: 0x0001_0000_0000,
            bufs: HashMap::new(),
        }
    }
}

impl Dma for SimDma {
    fn alloc(&mut self, len: u32, align: u32) -> Result<DmaBuf, HwError> {
        let align_u64 = u64::from(align.max(1));
        let aligned = (self.next_addr + align_u64 - 1) & !(align_u64 - 1);
        let id = self.next_id;
        self.next_id += 1;
        self.next_addr = aligned + u64::from(len);
        self.bufs.insert(id, vec![0u8; len as usize]);
        Ok(DmaBuf {
            dma_addr: aligned,
            len,
            id,
        })
    }

    fn free(&mut self, buf: DmaBuf) {
        self.bufs.remove(&buf.id);
    }

    fn write(&mut self, buf: DmaBuf, off: u32, data: &[u8]) -> Result<(), HwError> {
        let mem = self.bufs.get_mut(&buf.id).ok_or(HwError::InvalidParam)?;
        let start = off as usize;
        let end = start + data.len();
        if end > mem.len() {
            return Err(HwError::BufferTooSmall);
        }
        mem[start..end].copy_from_slice(data);
        Ok(())
    }

    fn read(&self, buf: DmaBuf, off: u32, out: &mut [u8]) -> Result<(), HwError> {
        let mem = self.bufs.get(&buf.id).ok_or(HwError::InvalidParam)?;
        let start = off as usize;
        let end = start + out.len();
        if end > mem.len() {
            return Err(HwError::BufferTooSmall);
        }
        out.copy_from_slice(&mem[start..end]);
        Ok(())
    }
}

struct SimGa102Mmio {
    regs: HashMap<u32, u32>,
    writes: Vec<(u32, u32)>,
    frts_offset: u64,
    booter_loaded: bool,
    unloading: bool,
}

impl SimGa102Mmio {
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
        regs.insert(gsp_ucode_fuse_reg(1).unwrap(), 1 << 1); // GSP fuse v=2
        regs.insert(sec2_ucode_fuse_reg(1).unwrap(), 1 << 0); // SEC2 fuse v=1
        regs.insert(REG_PTIMER_PLM, PTIMER_PLM_WRITE_BIT);
        regs.insert(REG_GSP_CPUCTL, FALCON_CPUCTL_HALTED);
        regs.insert(REG_SEC2_CPUCTL, FALCON_CPUCTL_HALTED);
        regs.insert(0x0002_0000, 0x0000_00f0); // dummy register for SEQ REG_MODIFY
        Self {
            regs,
            writes: Vec::new(),
            frts_offset,
            booter_loaded: false,
            unloading: false,
        }
    }
}

impl Mmio for SimGa102Mmio {
    fn read32(&self, off: u32) -> u32 {
        self.regs.get(&off).copied().unwrap_or(0)
    }

    fn write32(&mut self, off: u32, val: u32) {
        self.writes.push((off, val));
        self.regs.insert(off, val);
        if (off == vgpu_hw::ga102::REG_GSP_RISCV_BCR_CTRL
            || off == vgpu_hw::ga102::REG_SEC2_RISCV_BCR_CTRL)
            && val == 0
        {
            self.regs.insert(off, vgpu_hw::ga102::RISCV_BCR_CTRL_VALID);
        }

        // Simulate GSP Falcon STARTCPU (FWSEC-FRTS vs FWSEC-SB).
        if off == REG_GSP_CPUCTL && (val & FALCON_CPUCTL_STARTCPU) != 0 {
            self.regs.insert(REG_GSP_CPUCTL, FALCON_CPUCTL_HALTED);
            self.regs.insert(REG_VBIOS_SCRATCH_0E, 0);
            if !self.unloading {
                let lo_val = ((self.frts_offset >> 12) as u32) << WPR2_ADDR_VAL_SHIFT;
                self.regs.insert(REG_WPR2_ADDR_LO, lo_val);
                self.regs
                    .insert(REG_WPR2_ADDR_HI, 0x0010_0000u32 << WPR2_ADDR_VAL_SHIFT);
            }
        }

        // Simulate SEC2 Falcon STARTCPU (Booter Load, CORE_RESUME, or Booter Unload).
        if off == REG_SEC2_CPUCTL && (val & FALCON_CPUCTL_STARTCPU) != 0 {
            self.regs.insert(REG_SEC2_CPUCTL, FALCON_CPUCTL_HALTED);
            self.regs.insert(REG_SEC2_MAILBOX0, 0);
            if self.unloading {
                // Booter Unload tears WPR2 down and stops RISC-V.
                self.regs.insert(REG_WPR2_ADDR_HI, 0);
                self.regs.insert(REG_WPR2_ADDR_LO, 0);
                self.regs.insert(REG_GSP_RISCV_CPUCTL, 0);
            } else {
                // Booter Load or CORE_RESUME brings GSP RISC-V active + sets scratch14 bit 26.
                self.booter_loaded = true;
                self.regs
                    .insert(REG_GSP_RISCV_CPUCTL, RISCV_CPUCTL_ACTIVE_STAT);
                self.regs
                    .insert(REG_BSI_SECURE_SCRATCH_14, BSI_SCRATCH_14_BOOT_STAGE_3_HANDOFF);
            }
        }

        // When host writes doorbell after fn 47 during unload, mark GSP suspended.
        if off == REG_GSP_QUEUE_DOORBELL && self.unloading {
            self.regs.insert(REG_GSP_MAILBOX0, GSP_MAILBOX0_SUSPENDED);
        }
    }
}

struct SimQueue {
    tx_records: Vec<Vec<u8>>,
    rx_records: VecDeque<Vec<u8>>,
    on_unload_flag: Option<*mut bool>,
}

impl SimQueue {
    fn new() -> Self {
        Self {
            tx_records: Vec::new(),
            rx_records: VecDeque::new(),
            on_unload_flag: None,
        }
    }

    fn push_rx(&mut self, seq: u32, func: u32, rpc_result: u32, payload: &[u8]) {
        let mut buf = vec![0u8; QUEUE_ELEM_SIZE];
        let hdr = RpcHeader {
            version: vgpu_hw::rpc_codec::RPC_VERSION_3_0,
            signature: vgpu_hw::rpc_codec::RPC_SIGNATURE,
            length: (vgpu_hw::rpc_codec::RPC_HDR_SIZE + payload.len()) as u32,
            function: func,
            rpc_result,
            rpc_result_private: 0,
            sequence: seq,
            spare: 0,
        };
        let n = encode_record(seq, &hdr, payload, &mut buf).unwrap();
        buf.truncate(n);
        self.rx_records.push_back(buf);
    }
}

impl GspQueue for SimQueue {
    fn submit(&mut self, record: &[u8]) -> Result<(), HwError> {
        let (_eh, rpc, _payload) = decode_record(record)?;
        self.tx_records.push(record.to_vec());
        if rpc.function == FN_UNLOADING_GUEST_DRIVER {
            let _ = self.on_unload_flag;
        }
        Ok(())
    }

    fn poll_status(&mut self, out: &mut [u8]) -> Result<Option<usize>, HwError> {
        let Some(rec) = self.rx_records.pop_front() else {
            return Ok(None);
        };
        if rec.len() > out.len() {
            return Err(HwError::BufferTooSmall);
        }
        out[..rec.len()].copy_from_slice(&rec);
        Ok(Some(rec.len()))
    }
}

fn build_sequencer_payload() -> Vec<u8> {
    // 40-byte header: cmd_index=3 ops, reg_save_area[8] = 0, then 3 ops:
    // 1) REG_WRITE 0x0002_0004 = 0xdead_beef (payload: [op=0, addr, val] -> 12 bytes)
    // 2) REG_MODIFY 0x0002_0000 mask=0x0f val=0x05 (payload: [op=1, addr, mask, val] -> 16 bytes)
    // 3) CORE_RESUME (payload: [op=8] -> 4 bytes)
    let mut ops: Vec<u32> = Vec::new();
    ops.extend_from_slice(&[SEQ_OP_REG_WRITE, 0x0002_0004, 0xdead_beef]);
    ops.extend_from_slice(&[SEQ_OP_REG_MODIFY, 0x0002_0000, 0x0000_000f, 0x0000_0005]);
    ops.push(SEQ_OP_CORE_RESUME);

    let mut payload = vec![0u8; SEQ_HDR_SIZE + ops.len() * 4];
    payload[0..4].copy_from_slice(&((ops.len() + 1) as u32).to_le_bytes()); // bufferSizeDWord > cmdIndex
    payload[4..8].copy_from_slice(&(ops.len() as u32).to_le_bytes()); // cmdIndex = command dwords
    for (i, w) in ops.iter().enumerate() {
        let off = SEQ_HDR_SIZE + i * 4;
        payload[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    payload
}

#[test]
fn host_boot_wpr_layout_and_full_lifecycle_with_teardown() {
    let fb_24g: u64 = 24 * 1024 * 1024 * 1024;
    let layout = compute_wpr_layout(fb_24g, 0x6000, 64 * 1024 * 1024).unwrap();
    assert_eq!(layout.vga_workspace_offset, fb_24g - 0x10_0000);
    assert_eq!(layout.wpr_end & 0x1_ffff, 0);
    assert_eq!(layout.bootloader_offset & 0xfff, 0);
    assert_eq!(layout.fwimage_offset & 0xffff, 0);
    assert!(layout.wpr_heap_size >= 88 * 1024 * 1024 && layout.wpr_heap_size <= 280 * 1024 * 1024);

    let mut mmio = SimGa102Mmio::new(layout.frts_offset);
    let mut dma = SimDma::new();
    let mut clock = SimClock::new();
    let mut queue = SimQueue::new();
    let mut trace: GtraceRing<64> = GtraceRing::new();

    let mut fsm = HostBootFsm::new();
    fsm.set_wpr_layout(layout);
    assert_eq!(fsm.check_clean_board(&mmio).unwrap(), GA102_PMC_BOOT_0);
    assert_eq!(fsm.state(), HostBootState::BoardClean);

    let staged = fsm.stage_boot_args(&mut dma, &layout).unwrap();
    let gsp_sig = fsm.step_fwsec_frts(&mut mmio, &mut clock, 1).unwrap();
    assert_eq!(gsp_sig, 1);
    assert_eq!(fsm.state(), HostBootState::FwsecFrtsDone);

    // Pre-boot RPCs: verify PTIMER hi (0x9410) written strictly before lo (0x9400).
    fsm.step_preboot_rpcs(&mut mmio, &clock, &mut queue, &[1, 2, 3, 4], &[5, 6, 7, 8], Some(&mut trace))
        .unwrap();
    let ptimer_hi_pos = mmio.writes.iter().position(|&(a, _)| a == REG_PTIMER_TIME_1).unwrap();
    let ptimer_lo_pos = mmio.writes.iter().position(|&(a, _)| a == REG_PTIMER_TIME_0).unwrap();
    assert!(ptimer_hi_pos < ptimer_lo_pos);
    assert_eq!(queue.tx_records.len(), 2);
    let (_, rpc0, _) = decode_record(&queue.tx_records[0]).unwrap();
    let (_, rpc1, _) = decode_record(&queue.tx_records[1]).unwrap();
    assert_eq!(rpc0.function, FN_GSP_SET_SYSTEM_INFO);
    assert_eq!(rpc1.function, FN_SET_REGISTRY);

    // Booter Load on SEC2.
    let app_ver = 0x5701_4400;
    let sec2_sig = fsm
        .step_booter_load(&mut mmio, &mut clock, app_ver, staged.libos_args.dma_addr, 1)
        .unwrap();
    assert_eq!(sec2_sig, 0);
    assert_eq!(mmio.read32(REG_GSP_FALCON_OS), app_ver);

    // Queue CPU sequencer + INIT_DONE status messages.
    let seq_payload = build_sequencer_payload();
    queue.push_rx(1, EV_RUN_CPU_SEQUENCER, 0, &seq_payload);
    queue.push_rx(2, EV_INIT_DONE, 0, &0u32.to_le_bytes());

    fsm.step_status_until_init_done(
        &mut mmio,
        &mut clock,
        &mut queue,
        app_ver,
        staged.libos_args.dma_addr,
        Some(&mut trace),
    )
    .unwrap();
    assert_eq!(fsm.state(), HostBootState::RmInitDone);
    assert_eq!(mmio.read32(0x0002_0004), 0xdead_beef);
    assert_eq!(mmio.read32(0x0002_0000), 0x0000_00f5);
    assert!(trace.len() >= 6); // 2 HQ + 2 BW + 2 HR

    // Clean teardown: fn 47 -> suspend -> FWSEC-SB -> Booter Unload -> WPR2 down.
    mmio.unloading = true;
    fsm.teardown(&mut mmio, &mut clock, &mut queue, Some(&mut trace)).unwrap();
    assert_eq!(fsm.state(), HostBootState::TornDown);
    assert_eq!(mmio.read32(REG_WPR2_ADDR_HI), 0);
    HostBootFsm::free_boot_args(&mut dma, staged);
}

#[test]
fn host_boot_refuses_dirty_board_and_pri_sentinel() {
    let mut mmio = SimGa102Mmio::new(0x5_ffe0_0000);
    mmio.regs.insert(REG_WPR2_ADDR_HI, 0x1000);
    let mut fsm = HostBootFsm::new();
    assert_eq!(fsm.check_clean_board(&mmio), Err(HwError::DirtyBoard));

    // Clean board, but GSP ucode fuse returns PRI sentinel -> must refuse.
    let mut mmio2 = SimGa102Mmio::new(0x5_ffe0_0000);
    mmio2.regs.insert(gsp_ucode_fuse_reg(1).unwrap(), 0xbadf_6003);
    let mut clock = SimClock::new();
    let mut fsm2 = HostBootFsm::new();
    fsm2.check_clean_board(&mmio2).unwrap();
    assert_eq!(fsm2.step_fwsec_frts(&mut mmio2, &mut clock, 1), Err(HwError::PriError));
}

#[test]
fn rpc_codec_checksum_continuations_and_gtrace_roundtrip() {
    let payload = [0xaa, 0xbb, 0xcc, 0xdd, 1, 2, 3, 4];
    let hdr = RpcHeader {
        version: vgpu_hw::rpc_codec::RPC_VERSION_3_0,
        signature: vgpu_hw::rpc_codec::RPC_SIGNATURE,
        length: (vgpu_hw::rpc_codec::RPC_HDR_SIZE + payload.len()) as u32,
        function: FN_GSP_RM_ALLOC,
        rpc_result: 0,
        rpc_result_private: 0,
        sequence: 42,
        spare: 0,
    };
    let mut raw = [0u8; QUEUE_ELEM_SIZE];
    let n = encode_record(42, &hdr, &payload, &mut raw).unwrap();
    let (eh, dec_hdr, dec_pay) = decode_record(&raw[..n]).unwrap();
    assert_eq!(eh.seq_num, 42);
    assert_eq!(dec_hdr.function, FN_GSP_RM_ALLOC);
    assert_eq!(dec_pay, &payload);

    // Flipping a bit breaks checksum verification.
    raw[0x55] ^= 0x01;
    assert_eq!(decode_record(&raw[..n]), Err(HwError::BadProtocol));

    // Continuation split for 140 KiB payload (> 65,080 B).
    let big = vec![0x5a_u8; 140_000];
    let chunks: Vec<_> = split_continuation(FN_GSP_RM_ALLOC, &big).unwrap().collect();
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].function, FN_GSP_RM_ALLOC);
    assert_eq!(chunks[0].data.len(), MAX_RPC_PAYLOAD_SINGLE);
    assert_eq!(chunks[1].function, FN_CONTINUATION_RECORD);
    assert_eq!(chunks[2].function, FN_CONTINUATION_RECORD);
    let total: usize = chunks.iter().map(|c| c.data.len()).sum();
    assert_eq!(total, big.len());

    // Gtrace format + parse round-trip.
    let mut ring: GtraceRing<16> = GtraceRing::new();
    ring.record_bar0_write(123_456, 0x0011_1668, 0x0000_0111);
    let alloc_pay = [
        0x10, 0x00, 0xd0, 0xc1, 0x00, 0x00, 0xf0, 0xca, 0x04, 0x00, 0xf0, 0xca, 0x6f, 0xc5, 0x00,
        0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    ring.record_rpc_fields(
        789_000,
        TraceDir::Gr,
        RpcTraceFields {
            seq: 7,
            function: FN_GSP_RM_ALLOC,
            rpc_result: 0,
            total_payload_len: alloc_pay.len() as u32,
            how: ReplyHow::Forwarded,
        },
        &alloc_pay,
    );
    let mut hbuf = [0u8; 128];
    let hlen = format_header(0x7, ring.total_recorded(), ring.dropped(), 16, 16, &mut hbuf).unwrap();
    let header_str = core::str::from_utf8(&hbuf[..hlen]).unwrap();
    assert!(header_str.starts_with("# vgsp gtrace v1 mask=0x7 records=2"));

    for i in 0..ring.len() {
        let ev = ring.get(i).unwrap();
        let mut line_buf = [0u8; 512];
        let len = format_event(ev, &mut line_buf).unwrap();
        let line = core::str::from_utf8(&line_buf[..len]).unwrap().trim_end();
        let parsed = parse_event_line(line).unwrap();
        assert_eq!(parsed.dir, ev.dir);
        assert_eq!(parsed.timestamp_ns, ev.timestamp_ns);
        assert_eq!(parsed.function, ev.function);
    }
}

#[test]
fn guest_boot_fsm_preserves_fwsec_across_riscv_reset_and_handles_traps() {
    let slice_8g: u64 = 8 * 1024 * 1024 * 1024;
    let mut bar0 = GuestBar0Model::new(slice_8g);
    assert_eq!(bar0.state(), GuestBootState::Idle);
    assert_eq!(bar0.mmio_read32(0x0000_0a00, 0), GA102_PMC_BOOT_42);

    // 1) FWSEC-FRTS kick on GSP falcon.
    assert_eq!(
        bar0.mmio_write32(REG_GSP_CPUCTL, FALCON_CPUCTL_STARTCPU),
        GuestTrapAction::None
    );
    assert_eq!(bar0.state(), GuestBootState::FwsecDone);
    assert_ne!(bar0.mmio_read32(REG_WPR2_ADDR_HI, 0), 0);

    // 2) Engine reset into RISC-V MUST preserve FwsecDone (run 4 regression guard).
    assert_eq!(
        bar0.mmio_write32(REG_GSP_ENGINE, FALCON_ENGINE_RESET),
        GuestTrapAction::None
    );
    assert_eq!(bar0.state(), GuestBootState::FwsecDone);

    // 3) Program LibOS RMARGS GPA in GSP MAILBOX0/1 and kick SEC2 Booter Load.
    let _ = bar0.mmio_write32(REG_GSP_MAILBOX0, 0x2000_1000);
    let _ = bar0.mmio_write32(REG_GSP_MAILBOX1, 0x0000_0001);
    assert_eq!(
        bar0.mmio_write32(REG_SEC2_CPUCTL, FALCON_CPUCTL_STARTCPU),
        GuestTrapAction::BooterLoaded {
            rmargs_gpa: 0x0000_0001_2000_1000
        }
    );
    assert_eq!(bar0.state(), GuestBootState::BooterDone);
    assert_ne!(bar0.mmio_read32(REG_GSP_RISCV_CPUCTL, 0) & RISCV_CPUCTL_ACTIVE_STAT, 0);

    // 4) Queue ready -> raise INIT_DONE interrupt, MMU_INVALIDATE, and VF doorbell.
    bar0.mark_queue_ready();
    assert_eq!(bar0.raise_gsp_event_irq(), GuestTrapAction::RaiseMsix0);
    assert_eq!(
        bar0.mmio_write32(REG_CPU_INTR_LEAF_TRIGGER, 1),
        GuestTrapAction::RaiseMsix0
    );
    assert_eq!(
        bar0.mmio_write32(REG_MMU_INVALIDATE, MMU_INVALIDATE_TRIGGER_BIT),
        GuestTrapAction::MmuInvalidate
    );
    assert_eq!(
        bar0.mmio_write32(REG_VF_DOORBELL, 0x00ab_cdef),
        GuestTrapAction::Doorbell { token: 0x00ab_cdef }
    );

    // 5) Teardown: GSP reset keeps WPR2 up until SEC2 Booter Unload kick.
    let _ = bar0.mmio_write32(REG_GSP_ENGINE, FALCON_ENGINE_RESET);
    assert_eq!(bar0.state(), GuestBootState::Unloading);
    assert_ne!(bar0.mmio_read32(REG_WPR2_ADDR_HI, 0), 0);
    assert_eq!(
        bar0.mmio_write32(REG_SEC2_CPUCTL, FALCON_CPUCTL_STARTCPU),
        GuestTrapAction::BooterUnloaded
    );
    assert_eq!(bar0.state(), GuestBootState::Idle);
    assert_eq!(bar0.mmio_read32(REG_WPR2_ADDR_HI, 0), 0);
}

struct MockProxyTransport {
    events: Vec<ProxyTraceEvent>,
    forwarded_fns: Vec<u32>,
}

impl MockProxyTransport {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            forwarded_fns: Vec::new(),
        }
    }
}

impl ProxyHostTransport for MockProxyTransport {
    fn forward_rpc(
        &mut self,
        fn_num: u32,
        req_payload: &[u8],
        reply_buf: &mut [u8],
    ) -> Result<ForwardedReply, HwError> {
        self.forwarded_fns.push(fn_num);
        let n = req_payload.len().min(reply_buf.len());
        reply_buf[..n].copy_from_slice(&req_payload[..n]);
        Ok(ForwardedReply {
            status: NV_OK,
            len: n,
        })
    }

    fn pin_guest_gpa(&mut self, _owner: OwnerKey, gpa: u64, _len: u64) -> Result<u64, HwError> {
        Ok(0x0008_0000_0000 + gpa)
    }

    fn on_trace_event(&mut self, event: ProxyTraceEvent) {
        self.events.push(event);
    }
}

#[test]
fn passthrough_proxy_record_vs_enforced_modes() {
    let owner = OwnerKey {
        vm: VmId(1),
        generation: Generation(1),
    };
    let slice = VramSlice {
        base: 16 * WIN_2M,
        size: 128 * WIN_2M, // 256 MiB
    };
    let mut proxy = PassthroughProxy::new(
        owner,
        slice,
        ProxyMode::RecordPassthrough,
        MockProxyTransport::new(),
    )
    .unwrap();

    // Load captured GA102 static info and check FB geometry rewrite.
    let blob = vec![0x11u8; STATIC_INFO_LEN];
    proxy
        .load_captured_static_info(&blob, StaticInfoFbOffsets::DEFAULT)
        .unwrap();

    let mut reply = [0u8; 2048];
    assert_eq!(
        proxy.handle_guest_rpc(RPC_FN_GSP_SET_SYSTEM_INFO, &[0; 16], &mut reply).unwrap(),
        ProxyRpcReply::NoReply
    );
    assert_eq!(
        proxy.handle_guest_rpc(RPC_FN_SET_REGISTRY, &[0; 16], &mut reply).unwrap(),
        ProxyRpcReply::NoReply
    );
    assert_eq!(
        proxy.handle_guest_rpc(RPC_FN_CONTINUATION_RECORD, &[0; 16], &mut reply).unwrap(),
        ProxyRpcReply::NoReply
    );
    assert!(matches!(
        proxy.handle_guest_rpc(RPC_FN_SET_GUEST_SYSTEM_INFO, &[0; 8], &mut reply).unwrap(),
        ProxyRpcReply::Reply { status: NV_OK, .. }
    ));
    let r65 = proxy
        .handle_guest_rpc(RPC_FN_GET_GSP_STATIC_INFO, &[], &mut reply)
        .unwrap();
    assert_eq!(
        r65,
        ProxyRpcReply::Reply {
            status: NV_OK,
            len: STATIC_INFO_LEN,
        }
    );
    let rewritten_fb = u64::from_le_bytes(reply[0..8].try_into().unwrap());
    assert_eq!(rewritten_fb, slice.size);

    // BAR2 PDE (`rpc_update_bar_pde_v15_00`: barType @0, entryValue @8) + SET_PAGE_DIRECTORY.
    let mut bar_pde = [0u8; 16];
    bar_pde[0..4].copy_from_slice(&2u32.to_le_bytes());
    bar_pde[8..16].copy_from_slice(&0x0000_0005_f3d9_2000u64.to_le_bytes());
    proxy
        .handle_guest_rpc(RPC_FN_UPDATE_BAR_PDE, &bar_pde, &mut reply)
        .unwrap();
    assert_eq!(proxy.bar2_root_pde(), Some(0x0000_0005_f3d9_2000));

    let mut pdb_req = [0u8; 24];
    pdb_req[16..24].copy_from_slice(&0x0010_0000u64.to_le_bytes());
    proxy
        .handle_guest_rpc(RPC_FN_SET_PAGE_DIRECTORY, &pdb_req, &mut reply)
        .unwrap();
    assert_eq!(proxy.last_guest_pdb(), Some(0x0010_0000));

    // Unknown RM_CONTROL cmd 0x9999_9999:
    // - In RecordPassthrough -> forwarded & recorded!
    // - In Enforced -> denied with NV_ERR_NOT_SUPPORTED (0x56)!
    let mut ctrl = [0u8; 32];
    ctrl[8..12].copy_from_slice(&0x9999_9999u32.to_le_bytes());
    ctrl[16..20].copy_from_slice(&8u32.to_le_bytes()); // paramsSize = 8
    let r_rec = proxy
        .handle_guest_rpc(RPC_FN_GSP_RM_CONTROL, &ctrl, &mut reply)
        .unwrap();
    assert!(matches!(r_rec, ProxyRpcReply::Reply { status: NV_OK, .. }));

    proxy.set_mode(ProxyMode::Enforced);
    let r_enf = proxy
        .handle_guest_rpc(RPC_FN_GSP_RM_CONTROL, &ctrl, &mut reply)
        .unwrap();
    assert!(matches!(
        r_enf,
        ProxyRpcReply::Reply {
            status: NV_ERR_NOT_SUPPORTED,
            ..
        }
    ));

    // Oversized paramsSize (> 1 MiB) is rejected by vgpu_core::rpc::control::ctrl_accept.
    let mut bad_ctrl = [0u8; 32];
    bad_ctrl[8..12].copy_from_slice(&0x2080_012bu32.to_le_bytes()); // PROMOTE_CTX
    bad_ctrl[16..20].copy_from_slice(&0x0020_0000u32.to_le_bytes()); // 2 MiB > 1 MiB max
    let r_big = proxy
        .handle_guest_rpc(RPC_FN_GSP_RM_CONTROL, &bad_ctrl, &mut reply)
        .unwrap();
    assert!(matches!(
        r_big,
        ProxyRpcReply::Reply {
            status: NV_ERR_INVALID_ARGUMENT,
            ..
        }
    ));

    // Allowed class 0xc56f (AMPERE_CHANNEL_GPFIFO_A) forwards in Enforced mode.
    let mut alloc = [0u8; 32];
    alloc[12..16].copy_from_slice(&0xc56fu32.to_le_bytes());
    let r_alloc = proxy
        .handle_guest_rpc(RPC_FN_GSP_RM_ALLOC, &alloc, &mut reply)
        .unwrap();
    assert!(matches!(r_alloc, ProxyRpcReply::Reply { status: NV_OK, .. }));

    // GPA translation + VRAM slice check + doorbell + unload quiesce.
    assert_eq!(proxy.translate_guest_gpa(0x4000, 0x1000).unwrap(), 0x0008_0000_4000);
    assert_eq!(proxy.translate_guest_vram(0x1000, 0x1000).unwrap(), slice.base + 0x1000);
    assert_eq!(proxy.translate_guest_vram(slice.size, 0x1000), Err(HwError::InvalidParam));

    proxy.on_doorbell(0x77);
    proxy.on_mmu_invalidate(0x1000);
    proxy
        .handle_guest_rpc(RPC_FN_UNLOADING_GUEST_DRIVER, &[], &mut reply)
        .unwrap();
    assert!(!proxy.events_enabled());
    assert!(proxy.transport().events.len() >= 12);
    assert!(proxy.stats().denied_count >= 2);
}

// ---------------------------------------------------------------------------
// Dual-flavor ChannelBackend tests (Flavor 1 Forward vs Flavor 2 Verbatim)
// ---------------------------------------------------------------------------

struct SimForwardOps {
    next_handle: u32,
    completed: HashMap<u32, u32>,
    confirm_preempt: bool,
    promoted: Vec<u32>,
}

impl SimForwardOps {
    fn new(confirm_preempt: bool) -> Self {
        Self {
            next_handle: 0xca00_0001,
            completed: HashMap::new(),
            confirm_preempt,
            promoted: Vec::new(),
        }
    }
}

impl ForwardHostOps for SimForwardOps {
    fn alloc_channel(&mut self, _req: &ChannelCreateReq) -> Result<u32, HwError> {
        let h = self.next_handle;
        self.next_handle += 1;
        Ok(h)
    }

    fn promote_ctx(&mut self, host_chan_handle: u32, _req: &ChannelCreateReq) -> Result<(), HwError> {
        self.promoted.push(host_chan_handle);
        Ok(())
    }

    fn bind_and_schedule(&mut self, host_chan_handle: u32, _is_gr: bool) -> Result<u32, HwError> {
        Ok(host_chan_handle & 0xffff)
    }

    fn ring_host_doorbell(&mut self, host_token: u32, guest_gp_put: u32) -> Result<(), HwError> {
        self.completed.insert(0xca00_0000 | host_token, guest_gp_put);
        Ok(())
    }

    fn poll_host_completion(&mut self, host_chan_handle: u32) -> Result<Option<u32>, HwError> {
        Ok(self.completed.remove(&host_chan_handle))
    }

    fn preempt_and_free(&mut self, _host_chan_handle: u32) -> Result<bool, HwError> {
        Ok(self.confirm_preempt)
    }
}

struct SimVerbatimOps {
    auth: RamfcAuthLevel,
    deny_phys_ce: bool,
    host_put: u32,
    host_get: u32,
    tail_sems: [u32; VPIPE_MAX],
    confirm_preempt: bool,
}

impl SimVerbatimOps {
    fn user_safe() -> Self {
        Self {
            auth: RamfcAuthLevel::User,
            deny_phys_ce: true,
            host_put: 0,
            host_get: 0,
            tail_sems: [0; VPIPE_MAX],
            confirm_preempt: true,
        }
    }
}

impl VerbatimHostOps for SimVerbatimOps {
    fn build_user_lane(&mut self, _req: &ChannelCreateReq) -> Result<VerbatimLaneReadback, HwError> {
        Ok(VerbatimLaneReadback {
            host_lane_handle: 0xbeef_0001,
            host_token: 0x0042,
            ramfc_auth_level: self.auth,
            deny_phys_ce: self.deny_phys_ce,
        })
    }

    fn submit_gpfifo_with_tail(
        &mut self,
        _host_lane_handle: u32,
        entries: &[GpfifoEntry],
        _tail_slot: u8,
        _tail_seq: u32,
    ) -> Result<u32, HwError> {
        self.host_put = self.host_put.wrapping_add(entries.len() as u32 + 1);
        Ok(self.host_put)
    }

    fn read_tail_sem_and_host_get(
        &mut self,
        _host_lane_handle: u32,
        tail_slot: u8,
    ) -> Result<TailPollReadback, HwError> {
        Ok(TailPollReadback {
            sem_value: self.tail_sems[usize::from(tail_slot)],
            host_get: self.host_get,
        })
    }

    fn preempt_and_free_lane(&mut self, _host_lane_handle: u32) -> Result<bool, HwError> {
        Ok(self.confirm_preempt)
    }
}

fn sample_chan_req(owner: OwnerKey, slice: VramSlice) -> ChannelCreateReq {
    ChannelCreateReq {
        owner,
        slice,
        guest_chan_handle: 0x0000_1234,
        guest_vas_handle: 0x0000_0090,
        host_vas_handle: 0xcaf0_001c,
        gpfifo_va: 0x0000_0002_0000_0000,
        gpfifo_entries: 1024,
        guest_userd_slice_off: 0x2000,
        is_gr: true,
    }
}

#[test]
fn dual_flavor_backends_forward_and_verbatim() {
    let owner1 = OwnerKey {
        vm: VmId(1),
        generation: Generation(1),
    };
    let owner2 = OwnerKey {
        vm: VmId(2),
        generation: Generation(1),
    };
    let slice = VramSlice {
        base: WIN_2M,
        size: 16 * WIN_2M,
    };
    let req = sample_chan_req(owner1, slice);

    // --- Flavor 1: ForwardBackend ---
    let mut fwd: ForwardBackend<4, _> = ForwardBackend::new(SimForwardOps::new(true));
    assert_eq!(fwd.flavor(), BackendFlavor::Forward);
    let ch1 = fwd.create_channel(&req).unwrap();
    assert_eq!(fwd.ops().promoted.len(), 1);
    assert_eq!(fwd.on_doorbell(owner2, ch1, 5, &[]), Err(HwError::StaleOwner));
    fwd.on_doorbell(owner1, ch1, 5, &[]).unwrap();
    assert_eq!(fwd.poll_retirement(owner1, ch1).unwrap(), Some(5));
    fwd.preempt_and_destroy(owner1, ch1).unwrap();

    // Unconfirmed preemption -> QuarantineRequired.
    let mut fwd_bad: ForwardBackend<4, _> = ForwardBackend::new(SimForwardOps::new(false));
    let ch_bad = fwd_bad.create_channel(&req).unwrap();
    assert_eq!(
        fwd_bad.preempt_and_destroy(owner1, ch_bad),
        Err(HwError::QuarantineRequired)
    );

    // --- Flavor 2: VerbatimBackend ---
    // Must reject privileged kernel RAMFC readback (SPEC I3 / V7).
    let mut bad_ops = SimVerbatimOps::user_safe();
    bad_ops.auth = RamfcAuthLevel::Kernel;
    let mut bad_verb: VerbatimBackend<4, _> = VerbatimBackend::new(bad_ops);
    assert_eq!(bad_verb.create_channel(&req), Err(HwError::Denied));

    // Good USER + DENY_PHYS_CE lane with F9 4-burst pipeline + completion trust gate.
    let mut verb: VerbatimBackend<4, _> = VerbatimBackend::new(SimVerbatimOps::user_safe());
    assert_eq!(verb.flavor(), BackendFlavor::Verbatim);
    let lane: BackendChannelId = verb.create_channel(&req).unwrap();
    let burst = [GpfifoEntry { raw: 0x0000_0001_0000_0000 }];

    for i in 1..=4u32 {
        verb.on_doorbell(owner1, lane, i * 2, &burst).unwrap();
    }
    // 5th burst exceeds VPIPE_MAX (4).
    assert_eq!(
        verb.on_doorbell(owner1, lane, 10, &burst),
        Err(HwError::BufferTooSmall)
    );
    assert_eq!(verb.in_flight_count(owner1, lane), Ok(4));
    assert_eq!(verb.is_vas_held(owner1, lane), Ok(true));

    // Complete bursts 1..=4 via tail semaphores, but keep host_get behind host_put!
    // One poll drains bursts 1..=3 (returning newest retired gp_put = 6) and holds
    // the final burst because host_get != expected_host_put (completion trust gate).
    verb.ops_mut().tail_sems = [1, 2, 3, 4];
    assert_eq!(verb.poll_retirement(owner1, lane).unwrap(), Some(6));
    assert_eq!(verb.in_flight_count(owner1, lane), Ok(1));
    assert_eq!(verb.poll_retirement(owner1, lane).unwrap(), None);
    assert_eq!(verb.is_vas_held(owner1, lane), Ok(true));

    // Advance host_get to match host_put -> final burst retires & VAS hold drops!
    let expected = verb.ops().host_put;
    verb.ops_mut().host_get = expected;
    assert_eq!(verb.poll_retirement(owner1, lane).unwrap(), Some(8));
    assert_eq!(verb.is_vas_held(owner1, lane), Ok(false));
    verb.preempt_and_destroy(owner1, lane).unwrap();

    // GA10x USERD bit-23 rule + wrap-safe semaphore helper.
    assert_eq!(ga10x_userd_offset(0, 0x1000), Some(0x1000));
    let kflags = (1u32 << 23) | (2u32 << 12) | (3u32 << 8);
    assert_eq!(
        ga10x_userd_offset(kflags, 0x1000),
        Some(0x1000 + 2 * 0x1000 + 3 * 0x200)
    );
    assert!(sem_reached(0, u32::MAX));
    assert!(!sem_reached(u32::MAX, 0));
}

#[test]
fn ga102_570_144_abi_encoders_and_sig_selection() {
    use vgpu_hw::fw::{booter_sig_index, encode_frts_cmd, encode_sb_cmd, fwsec_v3_sig_offset};
    use vgpu_hw::ga102::{
        GSP_FW_WPR_META_MAGIC, decode_hsfw_fuse_version,
    };
    use vgpu_hw::wpr::{
        BootloaderOffsets, DEFAULT_REGISTRY_SIZE, GSP_SYSTEM_INFO_SIZE, GspSystemInfoParams,
        WPR_META_SIZE, WprSysmemAddrs, encode_default_registry, encode_gsp_args,
        encode_gsp_fw_wpr_meta, encode_gsp_system_info, encode_libos_args,
    };

    // 1. Fuse version & signature selection on GA102 (0x3 -> fuse_ver 2)
    assert_eq!(decode_hsfw_fuse_version(0), Some(0));
    assert_eq!(decode_hsfw_fuse_version(0x3), Some(2));
    assert_eq!(decode_hsfw_fuse_version(0xbadf_6003), None);
    assert_eq!(booter_sig_index(3, 2).unwrap(), 0);
    assert_eq!(booter_sig_index(3, 0).unwrap(), 2);
    // sig_versions = 0b0101 (bits 0 and 2): fuse_ver 0 -> 0, fuse_ver 2 -> 384
    assert_eq!(fwsec_v3_sig_offset(0b0101, 0, 384, 768).unwrap(), 0);
    assert_eq!(fwsec_v3_sig_offset(0b0101, 2, 384, 768).unwrap(), 384);

    // 2. Exact 24 GiB GA102 WPR2 layout (wpr_start = wpr_heap_offset - 1 MiB)
    let fb_24g: u64 = 24 * 1024 * 1024 * 1024;
    let layout = compute_wpr_layout(fb_24g, 0x6000, 63_500_000).unwrap();
    assert_eq!(layout.wpr_heap_offset - layout.wpr_start, 1 << 20);
    assert_eq!(layout.wpr_start - layout.non_wpr_heap_offset, 1 << 20);
    assert_eq!(layout.wpr_heap_size, 129 * (1 << 20));

    // 3. Exact 256-byte GspFwWprMeta offsets
    let meta = encode_gsp_fw_wpr_meta(
        &layout,
        &WprSysmemAddrs {
            radix3_dma: 0x1_0000_0000,
            radix3_size: 63_500_000,
            bootloader_dma: 0x1_1000_0000,
            bootloader_size: 0x6000,
            signature_dma: 0x1_2000_0000,
            signature_size: 0x1000,
        },
        &BootloaderOffsets {
            code_off: 0x100,
            data_off: 0x200,
            manifest_off: 0x300,
        },
    )
    .unwrap();
    assert_eq!(meta.len(), WPR_META_SIZE);
    assert_eq!(
        u64::from_le_bytes(meta[0..8].try_into().unwrap()),
        GSP_FW_WPR_META_MAGIC
    );
    assert_eq!(u64::from_le_bytes(meta[0x70..0x78].try_into().unwrap()), layout.wpr_start);
    assert_eq!(u64::from_le_bytes(meta[0x98..0xa0].try_into().unwrap()), layout.frts_offset);
    assert_eq!(meta[0xf1], 1); // CLOCK_BOOST

    // 4. LibOS args, GSP args, FRTS/SB cmds, GspSystemInfo (928 B), Registry (1344 B)
    let mut libos = [0u8; 4096];
    encode_libos_args(0x1000, 0x2000, 0x3000, &mut libos).unwrap();
    assert_eq!(u64::from_le_bytes(libos[0..8].try_into().unwrap()), 0x004c_4f47_494e_4954);
    let mut gsp_args = [0u8; 4096];
    encode_gsp_args(0x4000, &mut gsp_args).unwrap();
    assert_eq!(u32::from_le_bytes(gsp_args[8..12].try_into().unwrap()), 129);
    assert_eq!(gsp_args[0x30], 1);

    let frts = encode_frts_cmd(layout.frts_offset);
    assert_eq!(u32::from_le_bytes(frts[32..36].try_into().unwrap()), (layout.frts_offset >> 12) as u32);
    let sb = encode_sb_cmd();
    assert_eq!(u32::from_le_bytes(sb[20..24].try_into().unwrap()), 2);

    let mut sysinfo = [0u8; GSP_SYSTEM_INFO_SIZE];
    let n_sys = encode_gsp_system_info(
        &GspSystemInfoParams {
            gpu_phys_addr: 0xf600_0000,
            gpu_phys_fb_addr: 0x3000_0000_0000,
            gpu_phys_inst_addr: 0x3006_0000_0000,
            nv_domain_bus_device_func: 0x8100,
            max_user_va: 0x7fff_ffff_f000,
            pci_device_id: 0x2204_10de,
            pci_sub_device_id: 0x403e_1458,
            pci_revision_id: 0xa1,
            cl_pdb_properties: 0x10,
            b_gpu_behind_bridge: 1,
            b_flr_supported: 1,
            chipset_l1ss_enable: 0,
            b_upstream_l0s_unsupported: 1,
            b_upstream_l1_unsupported: 0,
            upstream_address_valid: 1,
            fhb_bus_info: [0; 10],
            chipset_id_info: [0; 10],
            b_is_primary: 0,
            pcie_config_reg_link_cap: 0,
            host_page_size: 4096,
        },
        &mut sysinfo,
    )
    .unwrap();
    assert_eq!(n_sys, GSP_SYSTEM_INFO_SIZE);
    assert_eq!(u32::from_le_bytes(sysinfo[80..84].try_into().unwrap()), 0x88000);
    assert_eq!(u64::from_le_bytes(sysinfo[920..928].try_into().unwrap()), 4096);

    let mut reg = [0u8; DEFAULT_REGISTRY_SIZE];
    let n_reg = encode_default_registry(&mut reg).unwrap();
    assert_eq!(n_reg, DEFAULT_REGISTRY_SIZE);
    assert_eq!(u32::from_le_bytes(reg[0..4].try_into().unwrap()), 1344);
    assert_eq!(u32::from_le_bytes(reg[4..8].try_into().unwrap()), 36);
}

#[test]
fn guest_bar0_raise_nonstall_mask_routes_gr0_and_ce_vectors() {
    use vgpu_hw::guest_boot::{
        GuestBar0Model, REG_CPU_INTR_LEAF_BASE, REG_CPU_INTR_LEAF_EN_SET_BASE,
        REG_CPU_INTR_TOP_BASE, REG_CPU_INTR_TOP_EN_SET_BASE,
    };

    let mut m = GuestBar0Model::new(4u64 << 30);

    // Before guest enables leaf0/top0, raising bit 0 (GR0) or bit 7 (CE3) must not inject.
    assert!(!m.raise_nonstall_mask(0x0000_0081, 0));
    assert_eq!(m.mmio_read32(REG_CPU_INTR_LEAF_BASE, 0), 0);
    assert_eq!(m.mmio_read32(REG_CPU_INTR_TOP_BASE, 0), 0);

    // Enable subtree 0 top bit (bit 0) and leaf0 bits 0 (GR0) + 7 (CE3), plus leaf1 bit 0.
    let _ = m.mmio_write32(REG_CPU_INTR_TOP_EN_SET_BASE, 0x0000_0001);
    let _ = m.mmio_write32(REG_CPU_INTR_LEAF_EN_SET_BASE, 0x0000_0081);
    let _ = m.mmio_write32(REG_CPU_INTR_LEAF_EN_SET_BASE + 4, 0x0000_0001);

    // Unmasked bits raise leaf0/leaf1 and set TOP0 bit 0; masked bits are ignored.
    assert!(m.raise_nonstall_mask(0x0000_0083, 0x0000_0003));
    assert_eq!(m.mmio_read32(REG_CPU_INTR_LEAF_BASE, 0), 0x0000_0081);
    assert_eq!(m.mmio_read32(REG_CPU_INTR_LEAF_BASE + 4, 0), 0x0000_0001);
    assert_eq!(m.mmio_read32(REG_CPU_INTR_TOP_BASE, 0), 0x0000_0001);

    // W1C clearing leaf0 + leaf1 clears TOP0 bit 0 cleanly.
    let _ = m.mmio_write32(REG_CPU_INTR_LEAF_BASE, 0x0000_0081);
    let _ = m.mmio_write32(REG_CPU_INTR_LEAF_BASE + 4, 0x0000_0001);
    assert_eq!(m.mmio_read32(REG_CPU_INTR_LEAF_BASE, 0), 0);
    assert_eq!(m.mmio_read32(REG_CPU_INTR_LEAF_BASE + 4, 0), 0);
    assert_eq!(m.mmio_read32(REG_CPU_INTR_TOP_BASE, 0), 0);
}
