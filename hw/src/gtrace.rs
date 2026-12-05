//! `#![no_std]` fixed-capacity `vgsp_gtrace` v1 ring buffer, ASCII formatter,
//! and golden-trace line parser.
//!
//! Matches the wire format defined by `rust-vgpu/trace/README.md` and
//! `0001-vgsp-gtrace.patch` (`vgsp_gtrace.c`):
//!
//! ```text
//! # vgsp gtrace v1 mask=0x7 records=N dropped=D keep=K ring=R
//! GT <ns> <dir> seq=<u32> fn=<u32> len=<u32> res=0x<hex> [how=E|L|T|G|F] [fields] [in|out=<hex>]
//! GT <ns> BW a=0x<addr> v=0x<val>
//! ```
//!
//! Zero heap allocation, zero `unsafe`, zero panics.

use crate::rpc_codec::{
    EV_FIRST, FN_CONTINUATION_RECORD, FN_FREE, FN_GSP_RM_ALLOC, FN_GSP_RM_CONTROL, GspFreeMeta,
    GspRmAllocMeta, GspRmControlMeta, RpcHeader,
};

/// Maximum payload head bytes stored inline per [`TraceEvent`] (no heap).
pub const TRACE_PAYLOAD_HEAD_MAX: usize = 64;

/// Direction / record kind in a `vgsp_gtrace` v1 line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceDir {
    /// Guest -> vGPU RPC request (`GQ`).
    Gq,
    /// vGPU -> guest RPC reply or event (`GR`).
    Gr,
    /// Host -> real GSP-RM RPC request (`HQ`).
    Hq,
    /// Real GSP-RM -> host RPC reply or event (`HR`).
    Hr,
    /// Stage-3e CPU sequencer BAR0 MMIO write (`BW`).
    Bw,
}

impl TraceDir {
    /// Returns the 2-character ASCII direction tag (`"GQ"`, `"GR"`, `"HQ"`,
    /// `"HR"`, or `"BW"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gq => "GQ",
            Self::Gr => "GR",
            Self::Hq => "HQ",
            Self::Hr => "HR",
            Self::Bw => "BW",
        }
    }

    /// Parses a 2-character ASCII direction tag.
    #[must_use]
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "GQ" => Some(Self::Gq),
            "GR" => Some(Self::Gr),
            "HQ" => Some(Self::Hq),
            "HR" => Some(Self::Hr),
            "BW" => Some(Self::Bw),
            _ => None,
        }
    }

    /// Returns `true` for request directions (`GQ`, `HQ`), which use `in=`.
    #[must_use]
    pub const fn is_request(self) -> bool {
        matches!(self, Self::Gq | Self::Hq)
    }

    /// Returns `true` for guest-side directions (`GQ`, `GR`).
    #[must_use]
    pub const fn is_guest(self) -> bool {
        matches!(self, Self::Gq | Self::Gr)
    }
}

/// Tag describing how a guest RPC reply was produced (`how=<c>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyHow {
    /// No `how=` tag (requests, host records, events, continuations, BAR0).
    None,
    /// Emulated handler (`E`).
    Emulated,
    /// Live GSP-RM query reply (`L`).
    Live,
    /// Captured static snapshot / canned table (`T`).
    Table,
    /// Generic-success default fallback (`G`).
    Generic,
    /// Forwarded to the per-VM host GSP-RM client (`F`).
    Forwarded,
}

impl ReplyHow {
    /// Returns the single ASCII tag character, or `None` for [`ReplyHow::None`].
    #[must_use]
    pub const fn as_char(self) -> Option<char> {
        match self {
            Self::None => None,
            Self::Emulated => Some('E'),
            Self::Live => Some('L'),
            Self::Table => Some('T'),
            Self::Generic => Some('G'),
            Self::Forwarded => Some('F'),
        }
    }

    /// Parses a single-character `how=` value.
    #[must_use]
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "E" => Some(Self::Emulated),
            "L" => Some(Self::Live),
            "T" => Some(Self::Table),
            "G" => Some(Self::Generic),
            "F" => Some(Self::Forwarded),
            _ => None,
        }
    }
}

/// Compact decoded per-event metadata stored inside a [`TraceEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceMeta {
    /// No specialized metadata fields.
    None,
    /// Decoded `FN_GSP_RM_ALLOC` (`103`) header fields.
    Alloc {
        /// Client handle (`hClient`).
        h_client: u32,
        /// Parent handle (`hParent`).
        h_parent: u32,
        /// Allocated object handle (`hObject`).
        h_object: u32,
        /// NV class ID (`hClass`).
        h_class: u32,
        /// Parameter byte count (`paramsSize`).
        params_size: u32,
        /// RM status (`status`).
        status: u32,
    },
    /// Decoded `FN_GSP_RM_CONTROL` (`76`) header fields.
    Control {
        /// Client handle (`hClient`).
        h_client: u32,
        /// Target object handle (`hObject`).
        h_object: u32,
        /// RM control command ID (`cmd`).
        cmd: u32,
        /// Parameter byte count (`paramsSize`).
        params_size: u32,
        /// RM status (`status`).
        status: u32,
    },
    /// Decoded `FN_FREE` (`10`) handle triple.
    Free {
        /// Root client handle (`hRoot`).
        h_root: u32,
        /// Parent object handle (`hParent`).
        h_parent: u32,
        /// Freed object handle (`hObject`).
        h_object: u32,
    },
    /// Stage-3e CPU sequencer BAR0 register write (`BW`).
    Bar0 {
        /// BAR0 byte offset written (`a=0x...`).
        addr: u32,
        /// 32-bit value written (`v=0x...`).
        val: u32,
    },
}

/// One compact `vgsp_gtrace` v1 event stored inline without heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceEvent {
    /// Timestamp in nanoseconds (`ktime_ns`).
    pub timestamp_ns: u64,
    /// Event direction / kind.
    pub dir: TraceDir,
    /// Queue or RPC sequence number (`0` for `BW`).
    pub seq: u32,
    /// RPC function or event number (`0` for `BW`).
    pub function: u32,
    /// Total RPC payload bytes claimed by the RPC header (`0` for `BW`).
    pub payload_len: u32,
    /// Transport RPC result (`0` for requests and `BW`).
    pub rpc_result: u32,
    /// Reply disposition tag (`how=`), if applicable.
    pub how: ReplyHow,
    /// Decoded function-specific metadata or BAR0 address/value.
    pub meta: TraceMeta,
    /// Number of valid payload head bytes stored in `head` (`0..=64`).
    pub head_len: u8,
    /// Up to 64 bytes of payload (or params) head.
    pub head: [u8; TRACE_PAYLOAD_HEAD_MAX],
}

impl TraceEvent {
    /// Empty placeholder event for initializing fixed-capacity ring buffers.
    pub const EMPTY: Self = Self {
        timestamp_ns: 0,
        dir: TraceDir::Bw,
        seq: 0,
        function: 0,
        payload_len: 0,
        rpc_result: 0,
        how: ReplyHow::None,
        meta: TraceMeta::None,
        head_len: 0,
        head: [0u8; TRACE_PAYLOAD_HEAD_MAX],
    };

    /// Returns the recorded payload head slice (`<= 64` bytes).
    #[must_use]
    pub fn payload_head(&self) -> &[u8] {
        let len = usize::from(self.head_len).min(TRACE_PAYLOAD_HEAD_MAX);
        self.head.get(..len).unwrap_or(&[])
    }
}

/// Summary fields describing an RPC record to log via [`GtraceRing::record_rpc_fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpcTraceFields {
    /// Sequence number (`seq=`).
    pub seq: u32,
    /// RPC function or event ID (`fn=`).
    pub function: u32,
    /// Transport RPC result (`res=`).
    pub rpc_result: u32,
    /// Total RPC payload length claimed by the VRPC header (`len=`).
    pub total_payload_len: u32,
    /// Reply disposition tag (`how=`).
    pub how: ReplyHow,
}

/// Fixed-capacity `#![no_std]` drop-oldest ring buffer of [`TraceEvent`]s.
///
/// Capacity `N` is chosen at compile time so the ring works in both kernel
/// FFI buffers and userspace unit / golden-trace replay tests without `alloc`.
#[derive(Debug, Clone)]
pub struct GtraceRing<const N: usize> {
    slots: [TraceEvent; N],
    write_idx: usize,
    count: usize,
    total_recorded: u64,
    dropped: u64,
}

impl<const N: usize> Default for GtraceRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> GtraceRing<N> {
    /// Creates a new empty `GtraceRing` with capacity `N`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [TraceEvent::EMPTY; N],
            write_idx: 0,
            count: 0,
            total_recorded: 0,
            dropped: 0,
        }
    }

    /// Returns the number of events currently retained in the ring (`<= N`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` iff no events are currently stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns the fixed capacity `N` of this ring.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns the total number of events pushed since creation or last `clear`.
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns the number of oldest events overwritten due to ring capacity.
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Resets the ring to empty, zeroing counters.
    pub fn clear(&mut self) {
        self.write_idx = 0;
        self.count = 0;
        self.total_recorded = 0;
        self.dropped = 0;
    }

    /// Appends `ev` to the ring, overwriting the oldest entry when full.
    pub fn push(&mut self, ev: TraceEvent) {
        self.total_recorded = self.total_recorded.saturating_add(1);
        if N == 0 {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        if let Some(slot) = self.slots.get_mut(self.write_idx) {
            *slot = ev;
        }
        let next = self.write_idx.saturating_add(1);
        self.write_idx = if next >= N { 0 } else { next };
        if self.count < N {
            self.count = self.count.saturating_add(1);
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    /// Returns the retained event at logical index `idx` (`0` = oldest retained,
    /// `self.len() - 1` = newest).
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&TraceEvent> {
        if N == 0 || idx >= self.count {
            return None;
        }
        let oldest = if self.count < N {
            0
        } else {
            self.write_idx
        };
        let shifted = oldest.checked_add(idx)?;
        let phys = if shifted >= N {
            shifted.checked_sub(N)?
        } else {
            shifted
        };
        self.slots.get(phys)
    }

    /// Records a BAR0 sequencer write event (`BW`).
    pub fn record_bar0_write(&mut self, timestamp_ns: u64, addr: u32, val: u32) {
        self.push(TraceEvent {
            timestamp_ns,
            dir: TraceDir::Bw,
            seq: 0,
            function: 0,
            payload_len: 0,
            rpc_result: 0,
            how: ReplyHow::None,
            meta: TraceMeta::Bar0 { addr, val },
            head_len: 0,
            head: [0u8; TRACE_PAYLOAD_HEAD_MAX],
        });
    }

    /// Records an RPC event from a decoded [`RpcHeader`] and available payload.
    pub fn record_rpc(
        &mut self,
        timestamp_ns: u64,
        dir: TraceDir,
        seq: u32,
        rpc: &RpcHeader,
        how: ReplyHow,
        payload: &[u8],
    ) {
        let total_payload_len = rpc.payload_len().unwrap_or(0);
        self.record_rpc_fields(
            timestamp_ns,
            dir,
            RpcTraceFields {
                seq,
                function: rpc.function,
                rpc_result: rpc.rpc_result,
                total_payload_len,
                how,
            },
            payload,
        );
    }

    /// Records an RPC event from explicit [`RpcTraceFields`] and payload slice,
    /// decoding `ALLOC`/`CONTROL`/`FREE` metadata and capturing up to 64 bytes
    /// of payload/params head following the `vgsp_gtrace` v1 rules.
    pub fn record_rpc_fields(
        &mut self,
        timestamp_ns: u64,
        dir: TraceDir,
        fields: RpcTraceFields,
        payload: &[u8],
    ) {
        let total_usize = usize::try_from(fields.total_payload_len).unwrap_or(usize::MAX);
        let avail = payload.len().min(total_usize);
        let avail_slice = payload.get(..avail).unwrap_or(&[]);

        let mut meta = TraceMeta::None;
        let head_src: &[u8];

        if fields.function == FN_GSP_RM_ALLOC {
            if let Some(alloc) = GspRmAllocMeta::decode(avail_slice) {
                meta = TraceMeta::Alloc {
                    h_client: alloc.h_client,
                    h_parent: alloc.h_parent,
                    h_object: alloc.h_object,
                    h_class: alloc.h_class,
                    params_size: alloc.params_size,
                    status: alloc.status,
                };
                head_src = alloc.params_slice(avail_slice);
            } else {
                head_src = avail_slice;
            }
        } else if fields.function == FN_GSP_RM_CONTROL {
            if let Some(ctrl) = GspRmControlMeta::decode(avail_slice) {
                meta = TraceMeta::Control {
                    h_client: ctrl.h_client,
                    h_object: ctrl.h_object,
                    cmd: ctrl.cmd,
                    params_size: ctrl.params_size,
                    status: ctrl.status,
                };
                head_src = ctrl.params_slice(avail_slice);
            } else {
                head_src = avail_slice;
            }
        } else if fields.function == FN_FREE {
            if let Some(free) = GspFreeMeta::decode(avail_slice) {
                meta = TraceMeta::Free {
                    h_root: free.h_root,
                    h_parent: free.h_parent,
                    h_object: free.h_object,
                };
            }
            head_src = avail_slice;
        } else if fields.function == FN_CONTINUATION_RECORD
            || (fields.function >= EV_FIRST && !dir.is_guest())
        {
            // Host GSP-RM events (0x1001, 0x1002, 0x1020...) and fn 71 log length only.
            head_src = &[];
        } else {
            head_src = avail_slice;
        }

        let copy_len = head_src.len().min(TRACE_PAYLOAD_HEAD_MAX);
        let mut head = [0u8; TRACE_PAYLOAD_HEAD_MAX];
        if let (Some(src), Some(dst)) = (head_src.get(..copy_len), head.get_mut(..copy_len)) {
            dst.copy_from_slice(src);
        }
        let head_len = u8::try_from(copy_len).unwrap_or(0);

        self.push(TraceEvent {
            timestamp_ns,
            dir,
            seq: fields.seq,
            function: fields.function,
            payload_len: fields.total_payload_len,
            rpc_result: fields.rpc_result,
            how: fields.how,
            meta,
            head_len,
            head,
        });
    }
}

// ---------------------------------------------------------------------------
// Panic-free ASCII formatter for vgsp_gtrace v1
// ---------------------------------------------------------------------------

struct BufWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> BufWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn write_byte(&mut self, b: u8) -> Option<()> {
        let slot = self.buf.get_mut(self.pos)?;
        *slot = b;
        self.pos = self.pos.checked_add(1)?;
        Some(())
    }

    fn write_bytes(&mut self, data: &[u8]) -> Option<()> {
        let end = self.pos.checked_add(data.len())?;
        let dst = self.buf.get_mut(self.pos..end)?;
        dst.copy_from_slice(data);
        self.pos = end;
        Some(())
    }

    fn write_str(&mut self, s: &str) -> Option<()> {
        self.write_bytes(s.as_bytes())
    }

    fn write_u64_dec(&mut self, mut val: u64) -> Option<()> {
        if val == 0 {
            return self.write_byte(b'0');
        }
        let mut tmp = [0u8; 20];
        let mut idx = tmp.len();
        while val > 0 {
            let rem = val.checked_rem(10)?;
            let digit = u8::try_from(rem).ok()?;
            idx = idx.checked_sub(1)?;
            let slot = tmp.get_mut(idx)?;
            *slot = b'0'.wrapping_add(digit);
            val = val.checked_div(10)?;
        }
        let digits = tmp.get(idx..)?;
        self.write_bytes(digits)
    }

    fn write_u32_dec(&mut self, val: u32) -> Option<()> {
        self.write_u64_dec(u64::from(val))
    }

    fn write_u32_hex(&mut self, mut val: u32, min_digits: usize) -> Option<()> {
        let mut tmp = [b'0'; 8];
        let mut idx = tmp.len();
        let mut written: usize = 0;
        while val > 0 || written < min_digits {
            if idx == 0 {
                break;
            }
            let [lo_byte, _, _, _] = val.to_le_bytes();
            idx = idx.checked_sub(1)?;
            let slot = tmp.get_mut(idx)?;
            *slot = hex_nibble(lo_byte);
            val = val.wrapping_shr(4);
            written = written.saturating_add(1);
        }
        let digits = tmp.get(idx..)?;
        self.write_bytes(digits)
    }

    fn write_hex_bytes(&mut self, bytes: &[u8]) -> Option<()> {
        for &b in bytes {
            self.write_byte(hex_nibble(b.wrapping_shr(4)))?;
            self.write_byte(hex_nibble(b))?;
        }
        Some(())
    }
}

const fn hex_nibble(n: u8) -> u8 {
    let d = n & 0x0f;
    if d < 10 {
        b'0'.wrapping_add(d)
    } else {
        b'a'.wrapping_add(d.wrapping_sub(10))
    }
}

/// Formats the `vgsp_gtrace` v1 file header line into `buf`, returning bytes
/// written, or `None` if `buf` is too small.
#[must_use]
pub fn format_header(
    mask: u32,
    records: u64,
    dropped: u64,
    keep: usize,
    ring: usize,
    buf: &mut [u8],
) -> Option<usize> {
    let mut w = BufWriter::new(buf);
    w.write_str("# vgsp gtrace v1 mask=0x")?;
    w.write_u32_hex(mask, 1)?;
    w.write_str(" records=")?;
    w.write_u64_dec(records)?;
    w.write_str(" dropped=")?;
    w.write_u64_dec(dropped)?;
    w.write_str(" keep=")?;
    w.write_u64_dec(u64::try_from(keep).ok()?)?;
    w.write_str(" ring=")?;
    w.write_u64_dec(u64::try_from(ring).ok()?)?;
    w.write_byte(b'\n')?;
    Some(w.pos)
}

fn format_meta(w: &mut BufWriter<'_>, meta: &TraceMeta) -> Option<()> {
    match *meta {
        TraceMeta::Alloc {
            h_client,
            h_parent,
            h_object,
            h_class,
            params_size,
            status,
        } => {
            w.write_str(" h=0x")?;
            w.write_u32_hex(h_client, 1)?;
            w.write_str("/0x")?;
            w.write_u32_hex(h_parent, 1)?;
            w.write_str("/0x")?;
            w.write_u32_hex(h_object, 1)?;
            w.write_str(" cls=0x")?;
            w.write_u32_hex(h_class, 1)?;
            w.write_str(" psz=")?;
            w.write_u32_dec(params_size)?;
            w.write_str(" st=0x")?;
            w.write_u32_hex(status, 1)
        }
        TraceMeta::Control {
            h_client,
            h_object,
            cmd,
            params_size,
            status,
        } => {
            w.write_str(" h=0x")?;
            w.write_u32_hex(h_client, 1)?;
            w.write_str("/0x")?;
            w.write_u32_hex(h_object, 1)?;
            w.write_str(" cmd=0x")?;
            w.write_u32_hex(cmd, 1)?;
            w.write_str(" psz=")?;
            w.write_u32_dec(params_size)?;
            w.write_str(" st=0x")?;
            w.write_u32_hex(status, 1)
        }
        TraceMeta::Free {
            h_root,
            h_parent,
            h_object,
        } => {
            w.write_str(" h=0x")?;
            w.write_u32_hex(h_root, 1)?;
            w.write_str("/0x")?;
            w.write_u32_hex(h_parent, 1)?;
            w.write_str("/0x")?;
            w.write_u32_hex(h_object, 1)
        }
        TraceMeta::None | TraceMeta::Bar0 { .. } => Some(()),
    }
}

/// Formats a single [`TraceEvent`] as an exact `vgsp_gtrace` v1 ASCII line
/// (including trailing `\n`) into `buf`, returning bytes written, or `None` if
/// `buf` is too small.
#[must_use]
pub fn format_event(ev: &TraceEvent, buf: &mut [u8]) -> Option<usize> {
    let mut w = BufWriter::new(buf);
    w.write_str("GT ")?;
    w.write_u64_dec(ev.timestamp_ns)?;
    w.write_byte(b' ')?;
    w.write_str(ev.dir.as_str())?;

    if ev.dir == TraceDir::Bw {
        let (addr, val) = match ev.meta {
            TraceMeta::Bar0 { addr, val } => (addr, val),
            _ => (0, 0),
        };
        w.write_str(" a=0x")?;
        w.write_u32_hex(addr, 6)?;
        w.write_str(" v=0x")?;
        w.write_u32_hex(val, 8)?;
        w.write_byte(b'\n')?;
        return Some(w.pos);
    }

    w.write_str(" seq=")?;
    w.write_u32_dec(ev.seq)?;
    w.write_str(" fn=")?;
    w.write_u32_dec(ev.function)?;
    w.write_str(" len=")?;
    w.write_u32_dec(ev.payload_len)?;
    w.write_str(" res=0x")?;
    w.write_u32_hex(ev.rpc_result, 1)?;

    if let Some(how_ch) = ev.how.as_char() {
        w.write_str(" how=")?;
        let how_byte = u8::try_from(u32::from(how_ch)).ok()?;
        w.write_byte(how_byte)?;
    }

    format_meta(&mut w, &ev.meta)?;

    let head = ev.payload_head();
    if !head.is_empty() {
        if ev.dir.is_request() {
            w.write_str(" in=")?;
        } else {
            w.write_str(" out=")?;
        }
        w.write_hex_bytes(head)?;
    }

    w.write_byte(b'\n')?;
    Some(w.pos)
}

// ---------------------------------------------------------------------------
// Minimal vgsp_gtrace v1 ASCII line parser (for golden-trace replay tests)
// ---------------------------------------------------------------------------

fn parse_hex_u32(s: &str) -> Option<u32> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    u32::from_str_radix(hex, 16).ok()
}

fn parse_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => b.checked_sub(b'0'),
        b'a'..=b'f' => b.checked_sub(b'a')?.checked_add(10),
        b'A'..=b'F' => b.checked_sub(b'A')?.checked_add(10),
        _ => None,
    }
}

fn decode_hex_head(hex: &str, out: &mut [u8; TRACE_PAYLOAD_HEAD_MAX]) -> Option<u8> {
    let bytes = hex.as_bytes();
    if bytes.len().checked_rem(2)? != 0 {
        return None;
    }
    let mut stored: usize = 0;
    for pair in bytes.chunks_exact(2) {
        let [hi_ch, lo_ch] = <[u8; 2]>::try_from(pair).ok()?;
        let hi = parse_hex_nibble(hi_ch)?;
        let lo = parse_hex_nibble(lo_ch)?;
        if stored < TRACE_PAYLOAD_HEAD_MAX {
            if let Some(slot) = out.get_mut(stored) {
                *slot = hi.wrapping_shl(4) | lo;
            }
            stored = stored.saturating_add(1);
        }
    }
    u8::try_from(stored).ok()
}

fn parse_bw_event(timestamp_ns: u64, tokens: &mut core::str::SplitAsciiWhitespace<'_>) -> Option<TraceEvent> {
    let mut addr: Option<u32> = None;
    let mut val: Option<u32> = None;
    for tok in tokens {
        if let Some(a_str) = tok.strip_prefix("a=") {
            addr = Some(parse_hex_u32(a_str)?);
        } else {
            let v_str = tok.strip_prefix("v=")?;
            val = Some(parse_hex_u32(v_str)?);
        }
    }
    Some(TraceEvent {
        timestamp_ns,
        dir: TraceDir::Bw,
        seq: 0,
        function: 0,
        payload_len: 0,
        rpc_result: 0,
        how: ReplyHow::None,
        meta: TraceMeta::Bar0 {
            addr: addr?,
            val: val?,
        },
        head_len: 0,
        head: [0u8; TRACE_PAYLOAD_HEAD_MAX],
    })
}

fn parse_handles(h_str: &str) -> Option<(u32, u32, Option<u32>)> {
    let mut parts = h_str.split('/');
    let h0 = parse_hex_u32(parts.next()?)?;
    let h1 = parse_hex_u32(parts.next()?)?;
    let h2 = match parts.next() {
        Some(s) => Some(parse_hex_u32(s)?),
        None => None,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((h0, h1, h2))
}

/// Parses one `vgsp_gtrace` v1 ASCII event line (`GT ...`) into a
/// [`TraceEvent`].
///
/// Comment lines (`# ...`), blank lines, and malformed lines return `None`.
/// Payloads longer than 64 bytes (e.g., 256-byte C `vgsp_gtrace` alloc/control
/// lines) are validated completely and truncated cleanly to the first 64 bytes.
#[must_use]
pub fn parse_event_line(line: &str) -> Option<TraceEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let mut tokens = trimmed.split_ascii_whitespace();
    if tokens.next()? != "GT" {
        return None;
    }
    let timestamp_ns = tokens.next()?.parse::<u64>().ok()?;
    let dir = TraceDir::from_tag(tokens.next()?)?;

    if dir == TraceDir::Bw {
        return parse_bw_event(timestamp_ns, &mut tokens);
    }

    let mut seq: Option<u32> = None;
    let mut function: Option<u32> = None;
    let mut payload_len: Option<u32> = None;
    let mut rpc_result: Option<u32> = None;
    let mut how = ReplyHow::None;
    let mut handles: Option<(u32, u32, Option<u32>)> = None;
    let mut cls: Option<u32> = None;
    let mut cmd: Option<u32> = None;
    let mut psz: Option<u32> = None;
    let mut status: Option<u32> = None;
    let mut head = [0u8; TRACE_PAYLOAD_HEAD_MAX];
    let mut head_len: u8 = 0;

    for tok in tokens {
        if let Some(v) = tok.strip_prefix("seq=") {
            seq = Some(v.parse::<u32>().ok()?);
        } else if let Some(v) = tok.strip_prefix("fn=") {
            function = Some(v.parse::<u32>().ok()?);
        } else if let Some(v) = tok.strip_prefix("len=") {
            payload_len = Some(v.parse::<u32>().ok()?);
        } else if let Some(v) = tok.strip_prefix("res=") {
            rpc_result = Some(parse_hex_u32(v)?);
        } else if let Some(v) = tok.strip_prefix("how=") {
            how = ReplyHow::from_tag(v)?;
        } else if let Some(v) = tok.strip_prefix("h=") {
            handles = Some(parse_handles(v)?);
        } else if let Some(v) = tok.strip_prefix("cls=") {
            cls = Some(parse_hex_u32(v)?);
        } else if let Some(v) = tok.strip_prefix("cmd=") {
            cmd = Some(parse_hex_u32(v)?);
        } else if let Some(v) = tok.strip_prefix("psz=") {
            psz = Some(v.parse::<u32>().ok()?);
        } else if let Some(v) = tok.strip_prefix("st=") {
            status = Some(parse_hex_u32(v)?);
        } else {
            let v = tok.strip_prefix("in=").or_else(|| tok.strip_prefix("out="))?;
            head_len = decode_hex_head(v, &mut head)?;
        }
    }

    let meta = match (handles, cls, cmd) {
        (Some((h_client, h_parent, Some(h_object))), Some(h_class), None) => TraceMeta::Alloc {
            h_client,
            h_parent,
            h_object,
            h_class,
            params_size: psz?,
            status: status?,
        },
        (Some((h_client, h_object, None)), None, Some(cmd_id)) => TraceMeta::Control {
            h_client,
            h_object,
            cmd: cmd_id,
            params_size: psz?,
            status: status?,
        },
        (Some((h_root, h_parent, Some(h_object))), None, None) => TraceMeta::Free {
            h_root,
            h_parent,
            h_object,
        },
        (None, None, None) => TraceMeta::None,
        _ => return None,
    };

    Some(TraceEvent {
        timestamp_ns,
        dir,
        seq: seq?,
        function: function?,
        payload_len: payload_len?,
        rpc_result: rpc_result?,
        how,
        meta,
        head_len,
        head,
    })
}
