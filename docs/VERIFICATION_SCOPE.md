# Verification Scope, Assumptions, and Spec Audit

Formal verification only proves `(Spec && Assumptions) => Properties`. This document states—without marketing inflation—exactly what `open-iov-rs` proves with Verus and Kani, what is **not** verified, what environmental assumptions the proofs rely on, and which known spec/wiring gaps exist today.

## 1. Codebase & Verification Split (`74,111` LoC)

| Layer | LoC | Share | Verification Status |
| :--- | ---: | ---: | :--- |
| `core/src/` (`vgpu-core`) | 14,523 | 20% | **Verus-verified** (`780` verified, `0` errors, `0` `assume`/`admit`/`external_body`/`external_fn_specification`, `#![forbid(unsafe_code)]`, **17/17 modules live-wired**) |
| `hw/src/` (`vgpu-hw`) | 23,957 | 32% | **Unverified** `#![no_std]` `#![forbid(unsafe_code)]` Rust (unit/E2E tested; exported TCB roots checked by `panic-never`) |
| `ffi/src/` (`vgpu-ffi`) | 13,358 | 18% | **Kani-checked** (`43` harnesses invoking **`85 / 85` (`100%`) `TCB_SYMS`** and **`117 / 176` (`66.5%`)** total `extern "C"` exports; `10,661` LoC wrappers + `2,697` LoC harnesses) |
| `kmod/` (`vgpu_rs.ko`) | 22,273 | 30% | **Unverified** concurrent Linux kernel C (locking, VFIO pinning/unmap, DMA, PRAMIN, shadow CE submission, VAS fast-verify) |

> **Bottom line:** ~20% of the codebase (`core/src/`, 100% live-wired after pruning ~3.5k LoC of dead verified modules) is formally verified with Verus, and **100% of `TCB_SYMS` (`85/85`)** plus `117/176` (`66.5%`) total C ABI exports are bounded-model-checked by Kani. Roughly **80%** of the total LoC (`hw/`, `kmod/`, and uncovered boot/RM `ffi/` wrappers)—including all concurrency, DMA, hardware MMIO, and Linux kernel interactions—is **not** formally verified. In practice, almost every P0/P1 bug found in adversarial review (for example, PR #28's P0 PRAMIN write to `NV_RAMIN_SC_PAGE_DIR_BASE` and PR #29's P1 GB10 fast-verify/TLB-flush/TSG-sibling bugs) lived in unverified `kmod/` C or `hw/` Rust, not inside `core/`.

---

## 2. Proved Properties vs. Unverified Assumptions (Trust Boundary)

| Security / Safety Property | What Is Actually Proved (`core/` + `ffi/`) | What Is Assumed Outside the Proof (`hw/` + `kmod/` + HW/FW) |
| :--- | :--- | :--- |
| **Disjoint VRAM slices & scrub-before-reuse** (`core/src/fbheap.rs`) | Active VM slices are pairwise disjoint, clear of RM-reserved blocks (`rm_clear`), cannot transition `FreeDirty`/`Releasing -> Assigned` without `Scrubbing -> FreeClean` (`trusted && ok`), `Quarantined` is terminal, and `vgpu_fbheap_in_slice` delegates directly to Verus-verified O(1) `FbHeap::in_slice_range_with_blocks`. | `kmod/` records *every* RM-reserved region via `note_rm_alloc`, actually scrubs all bytes with GPU/PRAMIN readback before passing `trusted=true, ok=true`, and synchronizes concurrent `vgpu_fbheap_*` calls externally. |
| **GMMU leaf relocation, kind sanitization & VA-hole protection** (`core/src/{gmmu,leaf,gmmu_ga102,gmmu_v3}.rs`) | Leaf builders keep full translated VID leaf spans (`4 KiB`/`64 KiB`/`2 MiB`) aligned and inside `VramSlice`, reject `PEER`/out-of-slice/host-VA-hole overlaps, strip compressed kinds to `0x00..=0x06`, prove VRAM PDE address roundtrip & full ancestor-chain dirty propagation, and exclude channel `inst_base` windows on BAR1/VAS leaf helpers. | Live page-table walking and mirroring in `hw/src/mdev_mmu.rs` and `kmod/mdev_mmu.c` call these helpers for every entry, snapshot guest tables without TOCTOU races, flush GPU MMU TLBs before ringing doorbells, and match NVIDIA's hardware PTE/PDE bit layouts. |
| **BAR1 ReBAR aperture & PT pool isolation** (`core/src/bar1_rebar.rs`) | Distinct VM slots receive pairwise-disjoint physical BAR1 windows, PD1 indices, and VRAM PT pool offsets, preserving GSP slot 0 (`[0, 64 MiB)`), with fallback when BAR1 `< 8 GiB`. | Host PCI BAR1 size and VRAM PT pool base/size passed by `kmod/` match hardware, and the GPU MMU isolates BAR1 slots at those offsets. |
| **Cross-VM handle, token & channel-bank isolation** (`core/src/{handles,rpc_med}.rs`) | `HandleMap`/`TokenMap` isolate lookups by `(VmId, Generation)` across `insert`/`remove`/`purge_owner`/`remove_by_host`; distinct VMs (`vm_id >= 1`, `vm_id == 0` refused) receive disjoint `chid` and `upg` banks; `patch_gsp_static_info` and `patch_pci_bar1_info` prove exact patched field bytes; non-shadow channels force `DENY_PHYSICAL_MODE_CE` and `DENY_AUTH_LEVEL_PRIV`. | `kmod/` passes truthful `vm_id >= 1` and increments `Generation` on VM teardown; host GSP-RM allocates distinct host handles/tokens per VM; `kmod/` blocks direct guest PRAMIN/BAR1 writes to channel instance blocks (`+0x200` and `+0x2a0..+0x69f`). |
| **CE shadow ring & monotonic precopy** (`core/src/{ce_shadow,ce_precopy}.rs`) | Live and pending shadow pushbuffer leases never overlap in the circular PB ring; `gpe_used < gpe_cap`; `abort_unpublished` leaves live FIFO untouched; `reset` requires `hw_isolated == true`; monotonic precopy rejects live PTE overwrite/unmap/sparse transitions. | Hardware writes completion fences strictly after fetching all GPEs (`SEM_EXECUTE` last); `hw/src/mdev_ce.rs` and `kmod/mdev_ce.c` write strictly within reserved sub-spans and pass every CE pushbuffer word through the scanner. |
| **Teardown & doorbell submission monotonicity** (`core/src/{release,submission}.rs`) | 9-state teardown FSM forbids unpinning guest sysmem before `VasFreed` and forbids slice reuse before all prior steps succeed; `Quarantined` is terminal; doorbell commits require `Active` lifecycle, matching `incarnation`, `mirror_epoch >= req_epoch`, `pre_sync_ok`, and monotonic `seq`; `evaluate_fence_progress` proves exact `spec_gp_reached` `Completed`/`Pending` semantics; failed BAR1 sync preserves `spec_bar1_needs_sync`. | `ok: bool` witnesses passed by `kmod/` truthfully reflect completed GPU preempt, MMU invalidation, VAS teardown, and VRAM scrub under canonical lock order (`unmap_lock -> chan_lock -> pt_lock -> pin_lock`). |
| **Fail-closed chip & runlist policy** (`core/src/{arch,allowlist}.rs`) | Unknown `profile_id` denies all classes, runlists, VA domains, and shadow `LAUNCH_DMA`; `PolicyMode::Enforced` never passes `Action::Deny`; SEC2 and out-of-bounds runlists are rejected. | PCI ID / `PMC_BOOT_0` / `PMC_BOOT_42` readings are genuine; chipset tables match NVIDIA `570.144`/`580.178.04` hardware and firmware. |
| **Panic-freedom of Rust TCB exports** (`kmod/Makefile`) | Link-time ELF relocation check (`rust-obj-check` + 3 negative controls) verifies all `85` `TCB_SYMS` on `x86_64` and `aarch64` have zero reachable panic paths and zero unexpected strong/weak undefined relocations. | Boot-only/non-TCB exports built with `panic-handler` still rely on defensive bounds checks rather than the `panic-never` gate. |
| **Hardware & Firmware** | *Out of scope.* | NVIDIA GPU silicon, IOMMU/VT-d/SMMUv3, Linux VFIO/KVM, and proprietary NVIDIA GSP-RM firmware (`570.144`/`580.178.04`) are trusted. |

---

## 3. Plain-English Inventory of Verus Modules (`core/src/`, 17/17 Live-Wired)

Every module in `core/src/` is imported by live runtime code in `vgpu-hw` or `vgpu-ffi` (unwired standalone models `walk.rs`, `mirror.rs`, `rpc/*`, and selftest-only `ce_guard.rs` were pruned in Issue #44):

- **`fbheap.rs` (`1,914` LoC):** Block-level VRAM allocator & lifecycle state machine (`FreeDirty`, `Scrubbing`, `FreeClean`, `Assigned`, `Releasing`, `Reserved`, `Quarantined`), plus O(1) verified `in_slice_range_with_blocks`. Proves pairwise disjointness of live slices, separation from RM reservations, scrub-before-reuse, and terminal quarantine.
- **`handles.rs` (`1,494` LoC):** Fixed-capacity (`256`) `HandleMap` and `TokenMap` keyed by `(VmId, Generation)`. Proves cross-VM and stale-generation non-interference across insert/remove/purge/host-revocation.
- **`ce_shadow.rs` (`1,466` LoC):** Circular pushbuffer + GPE lease allocator for host-owned shadow Copy Engine channels. Proves PB slot disjointness across live and pending leases, strict `submit_seq` monotonicity, abort rollback, and `hw_isolated`-gated reset.
- **`ce_precopy.rs` (`1,415` LoC):** Shadow PB header decoder, host/CE semaphore VA-hole checks, blocklinear span sizing, physical-VRAM copy bounds (`VramSlice` + `inst_base` exclusion), monotonic PTE precopy validator (`0 -> valid` only), and non-overlapping `PreCopyRangeLog` (capped at 64 ranges).
- **`arch.rs` (`1,213` LoC):** Multi-family policy tables (`Tu102`, `Ga102`, `Ad102`, `Gb202`, `Gb20b`). Proves fail-closed denial on unknown profile IDs and SEC2/OOB runlist rejection.
- **`gmmu_v3.rs` (`1,188` LoC), `gmmu_ga102.rs` (`897` LoC), `gmmu.rs` (`425` LoC), `leaf.rs` (`725` LoC):** 49-bit GMMU v2 and 57-bit GMMU v3 PDE/PTE decoders/encoders, full-size `VramSlice` + `inst_base` leaf relocation/sanitization helpers, ancestor-chain dirty propagation, and shadow VA-hole `[0x60_0000_0000, 0x80_0000_0000)` checks.
- **`rpc_med.rs` (`803` LoC):** Per-VM `chid`/`upg` bank disjointness (`vm_id >= 1`), work-token prefix locking, exact static-info / PCI-BAR1 byte patching, alloc/promote bounds checks, and channel privilege flags (`DENY_PHYSICAL_MODE_CE`, `DENY_AUTH_LEVEL_PRIV`).
- **`submission.rs` (`756` LoC):** Doorbell commit ticket state machine (`ChannelSubmitState`), 16-slot `FenceQueue` with sticky overflow, `spec_gp_reached`-backed `evaluate_fence_progress`, and `Bar1SyncState` quarantine on failed sync.
- **`release.rs` (`735` LoC):** 9-state VM teardown FSM (`Active` through `Scrubbed` / `Quarantined`), proving unpin requires `VasFreed` and reuse requires every teardown witness.
- **`allowlist.rs` (`582` LoC):** RPC function, internal control, deferred ICMD, foreign root handle, and runlist allowlist classifiers (`PolicyMode::Enforced` never passes `Deny`).
- **`bar1_rebar.rs` (`404` LoC):** ReBAR 8 GiB BAR1 and legacy 256 MiB BAR1 aperture & PT pool partitioning with pairwise slot disjointness and GSP slot-0 preservation.
- **`types.rs` (`128` LoC), `kind.rs` (`125` LoC), `range.rs` (`195` LoC):** Overflow-free range checks, 2 MiB slice alignment/bounds, host VA-hole `[4 GiB, 4.5 GiB)` check, and idempotent PTE kind sanitization (`0x00..=0x06`).

---

## 4. Kani Harness Coverage (`ffi/src/kani_proofs.rs`, `43` Harnesses)

Kani performs bounded model checking (`CBMC`) on `43` harnesses covering **`85 / 85` (`100%`) `TCB_SYMS`** and **`117 / 176` (`66.5%`)** total `extern "C"` exports:

| FFI File | Kani-Called / Total Exports | Coverage Notes & Remaining Uncovered Exports |
| :--- | :---: | :--- |
| `chip_ffi.rs` | `3 / 3` | **100%** (symbolic `VgpuChipProbeV1` and `manifest_id`) |
| `rpc_ffi.rs` | `4 / 4` | **100%** (`vgpu_mdev_handle_rpc_v2` ABI + fail-closed denial, work-token, profile alloc classifiers) |
| `mmu_ffi.rs` | `14 / 14` | **100%** (`gmmu_walk_{v1,v3}`, `decode_pde_{v1,v3}`, `encode_vram_pde*_v3`, `bar1_mirror_pd0_{v1,v3_ept}`, `vas_mirror_{pd3_v1,pd4_v3}`, `node_level_{v1,v3}`, scratch sizes) |
| `ce_ffi.rs` | `20 / 20` | **100%** (all CE shadow ring, precopy, batch init/profile/carry/finish, and `vgpu_ce_scan_pb_v1` ABI) |
| `tcb_ffi.rs` | `35 / 35` | **100%** (all `ReleaseMachine`, `ChannelSubmitState`, `FenceQueue`, `Bar1SyncState`, `bar1_layout`/`slot`, policy & runlist exports) |
| `lib.rs` | `17 / 19` | Uncovered: `vgpu_boot_init_profile`, `vgpu_decode_local_memory_range` *(note: `prove_boot_ffi_null_and_uninit_safety` checks NULL/uninit rejection + 1 concrete layout)* |
| `heap_ffi.rs` | `11 / 15` | **100% of `FbHeap` FFI (`11/11`)** (bounded to 8 blocks under `#[cfg(kani)]`, including symbolic `addr`/`len` on `vgpu_fbheap_in_slice`); uncovered: host RM discovery RPC wrappers `vgpu_rm_*` (`4`) |
| `mdev_ffi.rs` | `13 / 26` | **100% of `HandleMap` (`6/6`) and `TokenMap` (`7/7`)**; uncovered: `vgpu_guest_bar0_*` (`11`), `vgpu_rm_raw_rpc`, `vgpu_rpc_encode_reply` |
| `boot_ffi.rs` | `0 / 40` | Host boot/staging/teardown FFI (`vgpu_fw_*`, `vgpu_wpr_*`, `vgpu_gb202_*`, `vgpu_gb20b_*`, `vgpu_boot_*`; non-TCB, covered by `vgpu-hw` unit/sim tests) |

Several harnesses use bounded container sizes or traces to keep CBMC tractable (e.g., `HEAP_MAX_BLOCKS_128G = 8` under `#[cfg(kani)]`, `pb_cap = 64`/`256`, `gpe_cap = 8`, 2-entry `HandleMap`/`TokenMap`, 16-byte `PreCopy` arrays, and minimal mock callbacks for `vgpu_mdev_handle_rpc_v2` / `vgpu_ce_scan_pb_v1` / `vgpu_bar1_mirror_*` / `vgpu_vas_mirror_*`).

---

## 5. Remaining Limitations & Open Hardening Work

Issue #44 closed the earlier self-audit spec/wiring gaps (`submission.rs`, `gmmu_v3.rs`, `gmmu_ga102.rs`, `rpc_med.rs`, `fbheap.rs` / `vgpu_fbheap_in_slice`, pruning dead verified modules, reaching `85/85` Kani `TCB_SYMS` coverage, and unifying `kmod/` `NV_RAMIN_SC_PAGE_DIR_BASE(0..63)` helpers). The main remaining verification boundaries are:

1. **Unverified `kmod/` C (`22.3k` LoC) & `hw/` Rust (`24.0k` LoC):** Concurrency/locking, VFIO pinning/unmap, DMA/PRAMIN/BAR1 trapping, GB10 0FB VAS fast-verify, and the full page-table walk/mirror loops in `hw/src/mdev_mmu.rs` and `hw/src/mdev_rpc.rs` remain outside formal verification.
2. **Spec-mirroring policy tables:** All `core/src/` specs use `open spec fn`, and policy classifiers in `allowlist.rs`, `arch.rs`, and `kind.rs` largely mirror their implementation `match` arms—meaning they prove consistency against the written table and fail-closed defaults, not that the table matches undocumented NVIDIA hardware semantics.
3. **Uncovered non-TCB FFI wrappers:** `boot_ffi.rs` (`40` host-boot/firmware staging symbols), `vgpu_guest_bar0_*` (`11`), and `vgpu_rm_*` (`6`) are covered by Rust unit/sim tests and live hardware tests rather than Kani.

---

## 6. Continuous Verification

GitHub Actions (`.github/workflows/ci.yml`) runs three gates on every push and pull request to `main`:
1. **`rust-and-scripts`:** `cargo test --locked`, `cargo clippy --locked --all-targets -- -D warnings`, and `bash -n scripts/*.sh`.
2. **`verus`:** Verifies `0` `assume`/`admit`/`external_body`/`external_fn_specification`/`#[verifier::external]` in `core/src/` and runs Verus `0.2026.11.29.f823b28` on `core/src/lib.rs` (`780` verified, `0` errors).
3. **`kani`:** Runs `cargo kani -p vgpu-ffi` (`Kani 0.68.0`, all `43` harnesses).

Release builds (`.github/workflows/release.yml`) additionally enforce the `85`-symbol `panic-never` ELF relocation check and 3 negative controls on both `x86_64` and `aarch64`.
