# open-iov-rs Design

Experimental Linux `vfio-mdev` vGPU for NVIDIA GSP-based consumer and workstation GPUs across five architecture families:
- **Turing (`TU10x`/`TU11x`, `570.144`)** — verified on RTX 2080 SUPER Max-Q (`TU104`), direct Falcon PIO boot, legacy 256 MiB BAR1 EPT.
- **Ampere (`GA10x`, `570.144`)** — verified on RTX 3090 (`GA102`), Booter-Load boot, 8 GiB native ReBAR or 256 MiB legacy BAR1 EPT.
- **Ada Lovelace (`AD10x`, `570.144`)** — experimental (untested on physical hardware), Booter-Load boot.
- **Blackwell (`GB20x`, `570.144`)** — verified on RTX 5090 (`GB202`), FSP Chain-of-Trust boot, 8 GiB native ReBAR BAR1 EPT, 57-bit GMMU v3.
- **GB10 / GB20B (`580.178.04`, `aarch64`)** — verified on NVIDIA DGX Spark, SEC2-COT-v2 boot, `0FB` unified-sysmem IOMMU-pinned mode, 57-bit GMMU v3.

## Architecture Principle

Give each discrete-FB VM a contiguous, 2 MiB-aligned slice of real VRAM (`[slice_base, slice_base + size)`) — or on `0FB` unified-sysmem GPUs (`GB20B`), IOMMU-pinned guest RAM pages — and run unmodified Linux (`570.144` / `580.178.04`) and Windows (`572.83` WDDM) NVIDIA guest drivers without driver, firmware, or hypervisor patches.

Because consumer GeForce GPUs have no SR-IOV and no stage-2 GPU MMU, isolation relies on four host-enforced boundaries:

1. **Host-owned VAS & BAR1 page-table mirror:** Guest page tables are snapshotted and mirrored into host-owned tables (`hw/src/mdev_mmu.rs` + `kmod/mdev_mmu.c`, calling verified leaf/decoder/VA-hole primitives in `core/`). Every VID leaf is relocated and bounds-checked into the VM's `VramSlice`; every SYS leaf maps an IOMMU-pinned guest page; the host shadow VA hole `[0x60_0000_0000, 0x80_0000_0000)` and legacy `[4 GiB, 4.5 GiB)` hole are refused.
2. **Host-owned channel control structures & privilege:** Channel instance blocks (`+0x200` PDB and `+0x2a0..+0x69f` subcontext PDBs) are protected from guest PRAMIN/BAR1/CE/BAR1-EPT writes; non-shadowed guest channels enforce `DENY_PHYSICAL_MODE_CE` and `DENY_AUTH_LEVEL_PRIV`.
3. **Host-owned shadow Copy Engine (CE) mediation:** Physical-mode CE channels run on a host-owned circular shadow pushbuffer ring (`core/src/ce_shadow.rs`, `core/src/ce_precopy.rs`, `hw/src/mdev_ce.rs`, `kmod/mdev_ce.c`) with slice-bounded physical copy checks, monotonic PTE precopy validation, and completion semaphore retirement fences.
4. **Deny-by-default GSP-RM RPC boundary:** Single host GSP-RM boot, emulated guest BAR0/GSP per VM, and allow-listed RM forwarding (`hw/src/mdev_rpc.rs`, `core/src/{allowlist,handles,rpc_med}.rs`) with `(VmId, Generation)` handle & doorbell-token translation and disjoint per-VM `chid`/`upg` banks.

## Crate & Module Layout (`75,494` LoC)

| Layer | LoC | Role & Verification Status |
| :--- | ---: | :--- |
| **`core/` (`vgpu-core`)** | 16,725 | `#![no_std]`, `#![forbid(unsafe_code)]`, **Verus-verified** (`940` verified, `0` errors, `0` `assume`/`admit`/`external_body`) isolation primitives and sequential state machines (`arch`, `fbheap`, `handles`, `bar1_rebar`, `release`, `submission`, `ce_shadow`, `ce_precopy`, `gmmu`, `leaf`, `gmmu_ga102`, `gmmu_v3`, `rpc_med`, `allowlist`, `types`, `kind`, `range`, plus standalone/selftest-only `walk`, `mirror`, `ce_guard`, `rpc/*`). |
| **`hw/` (`vgpu-hw`)** | 23,957 | `#![no_std]`, `#![forbid(unsafe_code)]`, **unverified Rust** — chip detection, firmware/VBIOS/FMC parsers, host boot/teardown FSMs (`tu102`, `ga102`, `gb202`, `gb10`), guest emulated BAR0/GSP, RPC codec/mediator (`mdev_rpc`), unified V2/V3 VAS & BAR1 mirror engine (`mdev_mmu`), and CE shadow scanner (`mdev_ce`). |
| **`ffi/` (`vgpu-ffi`) + `staticlib/`** | 12,544 | `unsafe` C ABI (`include/vgpu_rs.h`, `179` `extern "C"` exports). **Partially Kani-checked** (`31` harnesses covering `66/179` exports and `52/88` `TCB_SYMS`). Compiled into `kmod/vgpu_rs_rust.o_shipped` with `panic-never` ELF relocation verification on all `88` `TCB_SYMS` (`x86_64` and `aarch64`). |
| **`kmod/` (`vgpu_rs.ko`)** | 22,268 | **Unverified Linux kernel C** (`vgpu_rs_kmod.c`, `mdev_vfio.c`, `mdev_mmu.c`, `mdev_ce.c`, `mdev_rpc.c`, `mdev_bar.c`, `vgpu_rs_ce_shadow.c`, `mdev_compat.c`) — VFIO-mdev lifecycle, locking (`unmap_lock -> chan_lock -> pt_lock -> pin_lock`), IOMMU pinning & `dma_unmap` revocation, PRAMIN/BAR1 trapping, GB10 0FB VAS fast-verify, and DKMS packaging. |

## Verification Scope & Environmental Assumptions

Formal proofs in `core/` and `ffi/` are sequential and rely on unverified assumptions upheld by `hw/`, `kmod/`, Linux, hardware, and NVIDIA firmware (lock ordering, TOCTOU-free guest snapshots, GPU MMU TLB flushing before doorbells, blocking guest writes to instance-block PDBs, faithful teardown witnesses, and trusted GSP-RM firmware).

See **[`docs/VERIFICATION_SCOPE.md`](docs/VERIFICATION_SCOPE.md)** for the full module-by-module Verus spec audit, Kani export coverage breakdown, explicit **Proved vs. Assumed** trust-boundary table, and known spec/wiring gaps.

## Verification Loop

CI (`.github/workflows/ci.yml`) enforces the core checks on every PR and push to `main`:
1. `cargo test --locked` (unit + integration tests)
2. `cargo clippy --locked --all-targets -- -D warnings`
3. `bash -n scripts/*.sh`
4. `verus --crate-type=lib core/src/lib.rs` (plus `0` `assume`/`admit`/`external_body` check)
5. `cargo kani -p vgpu-ffi`
6. Release/host build: `make -C kmod rust-obj-check modules elf-audit` (`panic-never` + 3/3 negative controls + `ELF AUDIT PASS` on `x86_64` and `aarch64`).
