# Verification Scope, Assumptions, and Spec Audit

Formal verification only proves `(Spec && Assumptions) => Properties`. This document states—without marketing inflation—exactly what `open-iov-rs` proves with Verus and Kani, what is **not** verified, what environmental assumptions the proofs rely on, and which known spec/wiring gaps exist today.

## 1. Codebase & Verification Split (`75,494` LoC)

| Layer | LoC | Share | Verification Status |
| :--- | ---: | ---: | :--- |
| `core/src/` (`vgpu-core`) | 16,725 | 22% | **Verus-verified** (`940` verified, `0` errors, `0` `assume`/`admit`/`external_body`/`external_fn_specification`, `#![forbid(unsafe_code)]`) |
| `hw/src/` (`vgpu-hw`) | 23,957 | 32% | **Unverified** `#![no_std]` `#![forbid(unsafe_code)]` Rust (unit/E2E tested; exported TCB roots checked by `panic-never`) |
| `ffi/src/` (`vgpu-ffi`) | 12,544 | 17% | **Partially Kani-checked** (`31` harnesses invoking `66 / 179` `extern "C"` exports, `52 / 88` `TCB_SYMS`) |
| `kmod/` (`vgpu_rs.ko`) | 22,268 | 29% | **Unverified** concurrent Linux kernel C (locking, VFIO pinning/unmap, DMA, PRAMIN, shadow CE submission, VAS fast-verify) |

> **Bottom line:** ~22% of the codebase (`core/src/`) is formally verified with Verus, and ~37% of the C ABI exports (`66/179`) are exercised by Kani. Nearly **78%** of the code (`hw/`, `kmod/`, and uncovered `ffi/` wrappers)—including all concurrency, DMA, hardware MMIO, and Linux kernel interactions—is **not** formally verified. In practice, almost every P0/P1 bug found in adversarial review (for example, PR #28's P0 PRAMIN write to `NV_RAMIN_SC_PAGE_DIR_BASE` and PR #29's P1 GB10 fast-verify/TLB-flush/TSG-sibling bugs) lived in unverified `kmod/` C or `hw/` Rust, not inside `core/`.

---

## 2. Proved Properties vs. Unverified Assumptions (Trust Boundary)

| Security / Safety Property | What Is Actually Proved (`core/` + `ffi/`) | What Is Assumed Outside the Proof (`hw/` + `kmod/` + HW/FW) |
| :--- | :--- | :--- |
| **Disjoint VRAM slices & scrub-before-reuse** (`core/src/fbheap.rs`) | Active VM slices are pairwise disjoint, clear of RM-reserved blocks (`rm_clear`), cannot transition `FreeDirty`/`Releasing -> Assigned` without `Scrubbing -> FreeClean` (`trusted && ok`), and `Quarantined` is terminal. | `kmod/` records *every* RM-reserved region via `note_rm_alloc`, actually scrubs all bytes with GPU/PRAMIN readback before passing `trusted=true, ok=true`, and calls `in_slice` consistently (see §5 regarding `vgpu_fbheap_in_slice`). |
| **GMMU leaf relocation, kind sanitization & VA-hole protection** (`core/src/{gmmu,leaf,gmmu_ga102,gmmu_v3}.rs`) | Leaf builders keep translated VID pages inside `VramSlice`, reject `PEER`/out-of-slice/host-VA-hole overlaps, strip compressed kinds to `0x00..=0x06`, and exclude channel `inst_base` windows on BAR1/VAS leaf helpers. | Live page-table walking and mirroring in `hw/src/mdev_mmu.rs` and `kmod/mdev_mmu.c` call these helpers for every entry, snapshot guest tables without TOCTOU races, flush GPU MMU TLBs before ringing doorbells, and match NVIDIA's hardware PTE/PDE bit layouts. |
| **BAR1 ReBAR aperture & PT pool isolation** (`core/src/bar1_rebar.rs`) | Distinct VM slots receive pairwise-disjoint physical BAR1 windows, PD1 indices, and VRAM PT pool offsets, preserving GSP slot 0 (`[0, 64 MiB)`), with fallback when BAR1 `< 8 GiB`. | Host PCI BAR1 size and VRAM PT pool base/size passed by `kmod/` match hardware, and the GPU MMU isolates BAR1 slots at those offsets. |
| **Cross-VM handle, token & channel-bank isolation** (`core/src/{handles,rpc_med}.rs`) | `HandleMap`/`TokenMap` isolate lookups by `(VmId, Generation)` across `insert`/`remove`/`purge_owner`/`remove_by_host`; distinct VMs (`vm_id >= 1`) receive disjoint `chid` and `upg` banks; non-shadow channels force `DENY_PHYSICAL_MODE_CE` and `DENY_AUTH_LEVEL_PRIV`. | `kmod/` passes truthful `vm_id >= 1` and increments `Generation` on VM teardown; host GSP-RM allocates distinct host handles/tokens per VM; `kmod/` blocks direct guest PRAMIN/BAR1 writes to channel instance blocks (`+0x200` and `+0x2a0..+0x69f`). |
| **CE shadow ring & monotonic precopy** (`core/src/{ce_shadow,ce_precopy}.rs`) | Live and pending shadow pushbuffer leases never overlap in the circular PB ring; `gpe_used < gpe_cap`; `abort_unpublished` leaves live FIFO untouched; `reset` requires `hw_isolated == true`; monotonic precopy rejects live PTE overwrite/unmap/sparse transitions. | Hardware writes completion fences strictly after fetching all GPEs (`SEM_EXECUTE` last); `hw/src/mdev_ce.rs` and `kmod/mdev_ce.c` write strictly within reserved sub-spans and pass every CE pushbuffer word through the scanner. |
| **Teardown & doorbell submission monotonicity** (`core/src/{release,submission}.rs`) | 9-state teardown FSM forbids unpinning guest sysmem before `VasFreed` and forbids slice reuse before all prior steps succeed; `Quarantined` is terminal; doorbell commits require `Active` lifecycle, matching `incarnation`, `mirror_epoch >= req_epoch`, `pre_sync_ok`, and monotonic `seq`. | `ok: bool` witnesses passed by `kmod/` truthfully reflect completed GPU preempt, MMU invalidation, VAS teardown, and VRAM scrub under canonical lock order (`unmap_lock -> chan_lock -> pt_lock -> pin_lock`). |
| **Fail-closed chip & runlist policy** (`core/src/{arch,allowlist}.rs`) | Unknown `profile_id` denies all classes, runlists, VA domains, and shadow `LAUNCH_DMA`; `PolicyMode::Enforced` never passes `Action::Deny`; SEC2 and out-of-bounds runlists are rejected. | PCI ID / `PMC_BOOT_0` / `PMC_BOOT_42` readings are genuine; chipset tables match NVIDIA `570.144`/`580.178.04` hardware and firmware. |
| **Panic-freedom of Rust TCB exports** (`kmod/Makefile`) | Link-time ELF relocation check (`rust-obj-check` + 3 negative controls) verifies all `88` `TCB_SYMS` on `x86_64` and `aarch64` have zero reachable panic paths and zero unexpected strong/weak undefined relocations. | Boot-only/non-TCB exports built with `panic-handler` still rely on defensive bounds checks rather than the `panic-never` gate. |
| **Hardware & Firmware** | *Out of scope.* | NVIDIA GPU silicon, IOMMU/VT-d/SMMUv3, Linux VFIO/KVM, and proprietary NVIDIA GSP-RM firmware (`570.144`/`580.178.04`) are trusted. |

---

## 3. Plain-English Inventory of Verus Modules (`core/src/`)

### Live-Wired Modules (called by `hw/` or `ffi/` on runtime paths)
- **`fbheap.rs` (`1,807` LoC):** Block-level VRAM allocator & lifecycle state machine (`FreeDirty`, `Scrubbing`, `FreeClean`, `Assigned`, `Releasing`, `Reserved`, `Quarantined`). Proves pairwise disjointness of live slices, separation from RM reservations, scrub-before-reuse, and terminal quarantine.
- **`handles.rs` (`1,494` LoC):** Fixed-capacity (`256`) `HandleMap` and `TokenMap` keyed by `(VmId, Generation)`. Proves cross-VM and stale-generation non-interference across insert/remove/purge/host-revocation.
- **`ce_shadow.rs` (`1,466` LoC):** Circular pushbuffer + GPE lease allocator for host-owned shadow Copy Engine channels. Proves PB slot disjointness across live and pending leases, strict `submit_seq` monotonicity, abort rollback, and `hw_isolated`-gated reset.
- **`ce_precopy.rs` (`1,415` LoC):** Shadow PB header decoder, host/CE semaphore VA-hole checks, blocklinear span sizing, physical-VRAM copy bounds (`VramSlice` + `inst_base` exclusion), monotonic PTE precopy validator (`0 -> valid` only), and non-overlapping `PreCopyRangeLog` (capped at 64 ranges).
- **`arch.rs` (`1,213` LoC):** Multi-family policy tables (`Tu102`, `Ga102`, `Ad102`, `Gb202`, `Gb20b`). Proves fail-closed denial on unknown profile IDs and SEC2/OOB runlist rejection.
- **`gmmu_v3.rs` (`1,092` LoC) & `gmmu_ga102.rs` (`839` LoC) & `gmmu.rs` (`425` LoC) & `leaf.rs` (`725` LoC):** 49-bit GMMU v2 and 57-bit GMMU v3 PDE/PTE decoders/encoders, `VramSlice` + `inst_base` leaf relocation/sanitization helpers, and shadow VA-hole `[0x60_0000_0000, 0x80_0000_0000)` checks.
- **`release.rs` (`735` LoC):** 9-state VM teardown FSM (`Active` through `Scrubbed` / `Quarantined`), proving unpin requires `VasFreed` and reuse requires every teardown witness.
- **`rpc_med.rs` (`722` LoC):** Per-VM `chid`/`upg` bank disjointness (`vm_id >= 1`), work-token prefix locking, alloc/promote bounds checks, and channel privilege flags (`DENY_PHYSICAL_MODE_CE`, `DENY_AUTH_LEVEL_PRIV`).
- **`submission.rs` (`694` LoC):** Doorbell commit ticket state machine (`ChannelSubmitState`), 64-slot `FenceQueue` with sticky overflow, and `Bar1SyncState` quarantine on failed sync.
- **`allowlist.rs` (`582` LoC):** RPC function, internal control, deferred ICMD, foreign root handle, and runlist allowlist classifiers (`PolicyMode::Enforced` never passes `Deny`).
- **`bar1_rebar.rs` (`404` LoC):** ReBAR 8 GiB BAR1 and legacy 256 MiB BAR1 aperture & PT pool partitioning with pairwise slot disjointness and GSP slot-0 preservation.
- **`types.rs` (`128` LoC), `kind.rs` (`125` LoC), `range.rs` (`195` LoC):** Overflow-free range checks, 2 MiB slice alignment/bounds, host VA-hole `[4 GiB, 4.5 GiB)` check, and idempotent PTE kind sanitization (`0x00..=0x06`).

### Standalone / Selftest-Only Verified Modules (NOT wired into the live data plane)
To avoid any confusion between what exists in `core/` and what actually executes on live guest workloads:
- **`core/src/walk.rs` (`758` LoC)** and **`core/src/mirror.rs` (`1,019` LoC):** Proved inductive page-table walk and window-mirroring models, **not imported by `hw/` or `ffi/`**. Live runtime walking and mirroring live in unverified `hw/src/mdev_mmu.rs` (which calls leaf/decoder helpers from `core/src/{gmmu_ga102,gmmu_v3,leaf}.rs`).
- **`core/src/rpc/{control,irq,queue}.rs` (`900` LoC total):** Ported standalone proofs of RPC buffer sizing, IRQ range overflow, and GSP command-queue ring invariants, **not imported by `hw/` or `ffi/`**.
- **`core/src/ce_guard.rs` (`807` LoC)** and **`vgpu_allowlist_decide`:** Exposed via `ffi/` and invoked in `kmod/vgpu_rs_kmod.c`'s load-time `run_verified_core_selftest()`, unit tests, and Kani—**not** on the live CE/RPC hot path (live CE uses `ce_precopy` + `ce_shadow`; live RPC uses `allowlist::{decide_rpc_fn, classify_internal_ctrl, classify_deferred_icmd}`).

---

## 4. Kani Harness Coverage (`ffi/src/kani_proofs.rs`, `31` Harnesses)

Kani performs bounded model checking (`CBMC`) on `31` harnesses covering **`66 / 179` (`36.9%`)** total `extern "C"` exports and **`52 / 88` (`59.1%`)** `TCB_SYMS`:

| FFI File | Kani-Called / Total Exports | Uncovered Hot-Path / Notable Exports |
| :--- | :---: | :--- |
| `chip_ffi.rs` | `3 / 3` | *(all covered with symbolic `VgpuChipProbeV1` and `manifest_id`)* |
| `lib.rs` | `20 / 22` | `vgpu_boot_init_profile`, `vgpu_decode_local_memory_range` *(note: `prove_boot_ffi_null_and_uninit_safety` checks NULL/uninit rejection + 1 concrete layout only)* |
| `ce_ffi.rs` | `16 / 20` | **`vgpu_ce_scan_pb_v1`**, `vgpu_ce_batch_{set_profile,carry_skip,try_skip_dw}_v1` |
| `tcb_ffi.rs` | `21 / 35` | `vgpu_release_{storage_size,can_restart_same_owner,state}`, `vgpu_chan_submit_{deactivate,quarantine}`, `vgpu_fence_queue_{storage_size,capacity,reset,retire,has_pending,has_free_slot,take_overflow}`, `vgpu_bar1_sync_{mark_dirty,mark_revoked}` |
| `mdev_ffi.rs` | `5 / 26` | **`vgpu_handlemap_*` (all 6)**, **`vgpu_guest_bar0_*` (all 11)**, `vgpu_tokenmap_{storage_size,purge_owner}`, `vgpu_rm_raw_rpc`, `vgpu_rpc_encode_reply` |
| `mmu_ffi.rs` | `1 / 14` | **`vgpu_gmmu_walk_v1`/`v3`, `vgpu_bar1_mirror_pd0_v1`/`v3_ept`, `vgpu_vas_mirror_pd3_v1`/`pd4_v3`, `vgpu_vas_mirror_node_level_v1`/`v3`, `vgpu_gmmu_decode_pde_v3`, `vgpu_gmmu_encode_vram_pde*_v3`** |
| `rpc_ffi.rs` | `0 / 4` | **`vgpu_mdev_handle_rpc_v2`**, `vgpu_rpc_guest_work_token_v1`, `vgpu_profile_{is_tracked_alloc,alloc_kind}_v1` |
| `heap_ffi.rs` | `0 / 15` | **`vgpu_fbheap_avail_slices_v1`** and all 10 other `vgpu_fbheap_*` exports, plus `vgpu_rm_*` |
| `boot_ffi.rs` | `0 / 40` | All host boot/staging/teardown FFI (`vgpu_fw_*`, `vgpu_wpr_*`, `vgpu_gb202_*`, `vgpu_gb20b_*`, `vgpu_boot_*`) |

Several harnesses also use concrete sizes/traces to keep CBMC tractable (e.g., `pb_cap=64`/`256`, `gpe_cap=8`, 2-entry `TokenMap`, 6-block `FbHeap`, concrete 16-byte `PreCopy` arrays, and concrete `release` traces); 4 harnesses check `vgpu_core` structs directly rather than FFI wrappers.

---

## 5. Known Spec & Wiring Gaps Identified by Self-Audit

An internal self-audit of `core/src/` and `ffi/src/` flagged the following real gaps, tracked for cleanup alongside shrinking the unverified `kmod/` C TCB:

1. **Tautological / unused proof items in `core/src/submission.rs`:** `lemma_bar1_failed_sync_never_drops_work` (`L680`) currently has identical `requires` and `ensures` (`P ==> P`, empty body); `spec_gp_reached` (`L276`) is not referenced in `evaluate_fence_progress`'s `ensures` (`L302`).
2. **Incomplete `ensures` on `core/src/gmmu_v3.rs`:** `spec_v3_vid_leaf_in_slice` (`L131`) checks 4 KiB (`+ 4096`) rather than `leaf_bytes` (`64 KiB` / `2 MiB`) for `v3_build_vid_leaf_aligned` (`L857`); `v3_synth_4k_from_large` (`L542`) only ensures bit 0 is set; `v3_make_pde` / `v3_make_dual_pde_small_only` / `decode_v3_pd0_big` have no `ensures`.
3. **Docstring-vs-spec gap in `core/src/gmmu_ga102.rs`:** `propagate_child_dirty_chain` (`L558`) only proves 1 parent hop and `start_idx.multi_parent`, not full ancestor-chain propagation; `encode_vram_pde{4k,_big}` (`L333, L358`) only check bits `[2:0]`, not the encoded address.
4. **Length-only `ensures` on `core/src/rpc_med.rs`:** `patch_gsp_static_info` (`L487`) and `patch_pci_bar1_info` (`L531`) prove buffer-length preservation only, not semantic correctness of patched fields.
5. **Weak `ensures` on `core/src/ce_guard.rs`:** `step_words` (`L482`) ensures only `final(self).wf()` (and `ce_guard` is selftest-only).
6. **FFI wrapper bypass in `ffi/src/heap_ffi.rs`:** `vgpu_fbheap_in_slice` (`L623`) calls `FbHeap::in_slice` plus an unverified check instead of calling the Verus-verified `FbHeap::in_slice_with_blocks`.
7. **Spec-mirroring policy proofs:** All `core/src/` specs use `open spec fn`, and policy classifiers in `allowlist.rs`, `arch.rs`, and `kind.rs` largely mirror their implementation `match` arms—meaning they prove consistency against the written table and fail-closed defaults, not that the table matches undocumented NVIDIA hardware semantics.

---

## 6. Continuous Verification

GitHub Actions (`.github/workflows/ci.yml`) runs three gates on every push and pull request to `main`:
1. **`rust-and-scripts`:** `cargo test --locked`, `cargo clippy --locked --all-targets -- -D warnings`, and `bash -n scripts/*.sh`.
2. **`verus`:** Verifies `0` `assume`/`admit`/`external_body`/`external_fn_specification`/`#[verifier::external]` in `core/src/` and runs Verus `0.2026.11.29.f823b28` on `core/src/lib.rs`.
3. **`kani`:** Runs `cargo kani -p vgpu-ffi` (`Kani 0.68.0`, all `31` harnesses).

Release builds (`.github/workflows/release.yml`) additionally enforce the `88`-symbol `panic-never` ELF relocation check and 3 negative controls on both `x86_64` and `aarch64`.
