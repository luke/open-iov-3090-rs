# open-iov-rs

> [!IMPORTANT]
> **Part of the [Open-IOV](https://open-iov.org) project by Arthur Rasmusson ([@arthurrasmusson](https://github.com/arthurrasmusson)).**
> This work builds directly on the origin of the idea and proof-of-concept in **[arthurrasmusson/open-iov](https://github.com/arthurrasmusson/open-iov)** — read Arthur's writeup **[Open-IOV: vGSP](https://vgpu.io/blog/open-iov-vgsp/)** for the pioneering RTX 2080 (TU104) breakthrough that showed unmodified NVIDIA guest drivers can run over an open-source GSP-RM VFIO-mdev layer without patching drivers, firmware, or hypervisors. This Rust implementation with a Verus-verified isolation core (`core/`) is intended to live under Open-IOV.

**Experimental Rust vGPU with a Verus-verified isolation core (`core/`, ~22% of the codebase) for NVIDIA Turing (`TU10x`/`TU11x`, verified on RTX 2080 SUPER Max-Q `TU104`), Ampere (`GA10x`, verified on RTX 3090 `GA102`), Ada Lovelace (`AD10x`), Blackwell (`GB20x`, verified on RTX 5090 `GB202`), and GB10 / GB20B (NVIDIA DGX Spark `aarch64` `0FB`) on Linux `vfio-mdev` — running unmodified Linux & Windows NVIDIA guest drivers.**

`open-iov-rs` partitions discrete RTX 20xx/30xx/40xx/50xx GPUs into isolated, contiguous 2 MiB-aligned real VRAM slices (`pci-1g`, `pci-2g`, `pci-4g`, `pci-8g`) with native 8 GiB PF ReBAR EPT BAR1 (or legacy 256 MiB BAR1 EPT), and partitions unified-memory DGX Spark GB10 (`aarch64`, `0FB`) GPUs across up to 16 isolated KVM guests over IOMMU-pinned guest sysmem — combining a Verus-verified `#![no_std]` `#![forbid(unsafe_code)]` Rust isolation core (`core/`, ~16.7k LoC), partial Kani coverage on the `unsafe` C ABI (`ffi/`, 31 harnesses across 66/179 exports), an unverified `hw/` Rust hardware/driver-protocol layer (~24.0k LoC), and an unverified Linux VFIO-mdev C kernel module (`kmod/`, ~22.3k LoC). See [`docs/VERIFICATION_SCOPE.md`](docs/VERIFICATION_SCOPE.md) for the exact proved properties, assumptions, and audit gaps.

Built as part of the **[User & Agents](https://userandagents.org)** community — an open, non-profit community shaping the future of user-agent systems and building software that gives people agency, control, and choice in their digital lives across **Web Platform Change**, **End-User Programming**, and **User-Centered AI** (private, local AI infrastructure and cognitive augmentations).

---

## Help Us Test Your GPU ([`v0.7.0-alpha.3`](https://github.com/luke/open-iov-rs/releases/tag/v0.7.0-alpha.3))

> [!TIP]
> **Have an NVIDIA RTX 20xx / GTX 16xx, RTX 30xx, RTX 40xx, or RTX 50xx GPU and a Linux host (`kernel >= 6.13`)? We would love your help testing!**

So far we have verified **4 GPUs** on real hardware (**RTX 2080 SUPER Max-Q (`TU104`)**, **RTX 3090 (`GA102`)**, **RTX 5090 (`GB202`)**, and **NVIDIA DGX Spark GB10 (`GB20B`)**). Family-level experimental admission is enabled for **231 discrete NVIDIA `570.144` PCI IDs** across desktop, workstation, and mobile cards so you can test directly without waiting for per-SKU patches:

- **Verified on real hardware:** GeForce RTX 2080 SUPER Max-Q (`TU104`), GeForce RTX 3090 (`GA102`), GeForce RTX 5090 (`GB202`), NVIDIA DGX Spark GB10 (`GB20B`, `aarch64`)
- **Needs community testing (experimental / untested):**
  - **RTX 20-series / GTX 16-series / Turing (`TU10x`/`TU11x`, 82 PCI IDs):** TITAN RTX, RTX 2080 Ti / 2080 / 2070 / 2060, GTX 1660 / 1650, Quadro RTX 8000–4000, Tesla T4, T1000–T400, and Turing Laptop GPUs
  - **RTX 30-series / Ampere (`GA10x`, 85 PCI IDs):** RTX 3080 Ti / 3080 / 3070 Ti / 3070 / 3060 Ti / 3060 / 3050, RTX A6000–A400, A40/A10/A16, and 30xx Laptop GPUs
  - **RTX 40-series / Ada Lovelace (`AD10x`, 51 PCI IDs):** RTX 4090 / 4080 / 4070 / 4060 / 4050, RTX 6000–2000 Ada, L40S/L4, and 40xx Laptop GPUs *(no physical 40-series GPU has been tested by the maintainers yet)*
  - **RTX 50-series / Blackwell (`GB20x`, 13 PCI IDs):** RTX 5080 / 5070 Ti / 5070, RTX PRO 6000 Blackwell, and 50xx Laptop GPUs
- **Not supported yet (fail-closed):** Pre-Turing (Pascal/Volta), RTX 5060 / 5050 (`GB206`/`GB207`, post-`570.144`), and datacenter compute (`A100`/`H100`/`B200`)

**How to try it & report back:**
1. Grab the prebuilt DKMS bundle from **[Release `v0.7.0-alpha.3`](https://github.com/luke/open-iov-rs/releases/tag/v0.7.0-alpha.3)** (no nightly Rust toolchain needed) and check your card in [`docs/SUPPORTED_GPUS.md`](docs/SUPPORTED_GPUS.md).
2. Load, create a slice, boot a guest (`570.144` Linux or `572.83` Windows), and unload using `./scripts/vgpu-rs-ctl.sh`.
3. **[Open a GitHub Issue](https://github.com/luke/open-iov-rs/issues)** (whether it worked or hit an error!) with:
   - `lspci -nn | grep -i nvidia` and `uname -r`
   - `dmesg | grep vgpu_rs` output
   - Guest OS + NVIDIA driver version and `nvidia-smi` / CUDA / Vulkan / OpenGL results

---

## Support Matrix

| GPU (Arch) | Firmware | BAR1 / Memory Model | Linux Guest | Windows Guest | Multi-VM Concurrent |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 2080 SUPER Max-Q** (TU104, 8 GiB, `x86_64`) | `570.144` | Legacy 256 MiB BAR1 (`3 × 64 MiB` EPT slots) | `570.144`: CUDA `sm_75` (15/15 BAT + 50× stress + concurrent + 16 MiB DMA) | Untested | Single-VM verified (up to 3 slices) |
| **GeForce RTX 3090** (GA102, 24 GiB, `x86_64`) | `570.144` | 8 GiB native ReBAR EPT (`24 × 256 MiB` slots) | `570.144`: CUDA `sm_86`, Vulkan 1.4, OpenGL 4.6, NVENC 13.0 | `572.83` WDDM: D3D11 + CUDA `sm_86` | Verified (up to 4–16 VMs, dual-OS) |
| **GeForce RTX 5090** (GB202, 32 GiB, `x86_64`) | `570.144` | 8 GiB native ReBAR EPT (`[8..248 MiB)` mmap/slot) | `570.144`: CUDA `sm_120`, Vulkan 1.4, OpenGL 4.6 | `572.83` WDDM: `nvidia-smi` + D3D/compute | Verified (Linux + Windows dual-OS) |
| **DGX Spark** (GB10 / GB20B, `0FB`, `aarch64`) | `580.178.04` | Unified `0FB` sysmem (`virtio-iommu-pci` + SMMUv3) | `580.178.04`: CUDA `sm_121`, Vulkan `1.4.312`, OpenGL `4.6.0` | Blocked on ABI mismatch (see below) | Verified (9 concurrent ARM64 VMs) |

> **Full GPU Compatibility Matrix:** See [`docs/SUPPORTED_GPUS.md`](docs/SUPPORTED_GPUS.md) for the complete list of **verified GPUs** and all **231 admitted / experimental `TU10x`/`TU11x` (RTX 20xx / GTX 16xx), `GA10x` (RTX 30xx / A-series), `AD10x` (RTX 40xx / Ada), and `GB20x` (RTX 50xx / PRO 6000) desktop, workstation, and mobile PCI IDs** supported by the `570.144` firmware family.

---

## Live 4-VM Heterogeneous Trust Reel (Single RTX 3090, `pci-4g` × 4)

![4-VM Heterogeneous RTX 3090 vGPU Trust Reel](docs/assets/heterogeneous_4vm_trust_reel.png)

All four VMs running simultaneously on disjoint 4 GiB Verus `FbHeap` slices (`16 GiB` active, reproduced by [`scripts/heterogeneous_4vm_showcase.sh`](scripts/heterogeneous_4vm_showcase.sh)) with **0 host faults, 0 Xids, and 0 IOMMU errors**:

- **VM1:** Real-time CUDA 3D 4×SSAA Raytracer (**1,661 FPS**) + cuBLAS FP16 Tensor Cores (**140.7 TFLOP/s**)
- **VM2:** Unmodified Google Chrome 147 WebGL 2.0 on RTX 3090 OpenGL 4.6
- **VM3:** Vulkan 1.4.303 compute (**211.2 GB/s**, `0` errors) + OpenGL 4.6 hardware-accelerated 3D
- **VM4:** NVENC 13.0 (`openSessionEx=0`, H.264/HEVC) + 3-Process concurrent CUDA + 128 MiB Pinned PCIe DMA (**24.13 GB/s**)

---

## Live 9-VM Concurrent Showcase (Single DGX Spark GB10, `aarch64` `0FB`)

![9-VM Concurrent DGX Spark GB10 vGPU Showcase](docs/assets/open_iov_9vm_3x3_spark_hero.png)

Nine isolated ARM64 KVM guests running simultaneously on a single NVIDIA DGX Spark GB10 (`10de:2e12`, unified `0FB` sysmem over `-device virtio-iommu-pci`, R580 `580.178.04`) with **0 host faults, 0 Xids, and 0 IOMMU errors**:

- **Top row:** VM1 XFCE + CUDA SM 12.1 3D Raytracer · VM2 LXQt + Live CUDA 80 TFLOPS Tensor Core (`cuda_bench`) · VM3 Vulkan `1.4.312` `vkcube`
- **Middle row:** VM4 OpenArena 3D FPS · VM5 Neverball 3D Physics · VM6 ExtremeTuxRacer 3D Skiing (all OpenGL 4.6 via VirtualGL)
- **Bottom row:** VM7 Vulkan `1.4.312` `vkmark` · VM8 OpenGL `4.6.0` `glmark2` · VM9 Fluxbox + CUDA Neon Julia Fractal

---

## Performance

### RTX 3090 (GA102): `vgpu_rs` vs Direct Full-GPU VFIO Passthrough

Measured on bare-metal RTX 3090 (Proxmox VE Linux 7.0, firmware `570.144`) with [`scripts/perf_profile.sh`](scripts/perf_profile.sh) and [`scripts/live_compute_bench.sh`](scripts/live_compute_bench.sh):

| Benchmark | Direct Full-GPU VFIO | `vgpu_rs` (1-VM `pci-4g`) | Ratio |
| :--- | :---: | :---: | :---: |
| **GDDR6X D2D Bandwidth** | `837.7 GB/s` | **`842.2 GB/s`** | **100.5%** |
| **cuBLAS FP32 SGEMM** | `26.12 TFLOP/s` | **`25.98 TFLOP/s`** | **99.5%** |
| **cuBLAS FP16 Tensor Core** | `137.72 TFLOP/s` | **`139.04 TFLOP/s`** | **101.0%** |
| **Pinned PCIe H2D DMA** | `26.16 GB/s` | **`25.56 GB/s`** | **97.7%** |
| **Pinned PCIe D2H DMA** | `26.29 GB/s` | **`26.36 GB/s`** | **100.2%** |
| **`cudaMalloc` + map (64 MiB)** | `0.85 ms` | **`3.94 ms`** | 70× faster vs V1 |
| **OpenGL 4.6 tiny-draw (`gl3d`)** | `28,966 FPS` | **`19,050 FPS`** | **65.8%** (11.8× vs V1) |

4-VM concurrent compute sustains up to **705 GB/s** / **134.0 TFLOP/s** peak per VM and **20k–36k FPS** OpenGL 4.6 across all 4 VMs.

### Latest vGPU Fast-Path Benchmarks: RTX 3090 (GA102) & RTX 5090 (GB202)

Measured after the hot-path optimizations (bounded `chan_hi_water` + `inst_pdb_bloom`, fixed/extended PT FNV-1a hash-caching, sibling shadow VAS deduplication, `bar1_has_pt_overlap` fast skip, and 64-entry batched guest GPE reads) with 8 GiB native PF ReBAR EPT BAR1 active on both GPUs:

| Metric | RTX 3090 (Bare-Metal Host) | RTX 5090 (Nested L2 VM) |
| :--- | :---: | :---: |
| **256 MiB CUDA D2D (`D2D_256M_GBS`)** | **`741.0–754.1 GB/s`** | **`1,012.0 GB/s`** |
| **64 MiB Pinned H2D (`H2D_PIN_64M_GBS`)** | **`25.86 GB/s`** | **`27.13–27.45 GB/s`** |
| **64 MiB Pageable H2D / D2H** | `10.78 / 7.89 GB/s` | `1.03 / 6.27 GB/s` (nested L2) |
| **4 KiB Sync H2D / D2D Latency** | **`57.8 / 41.7 µs`** (`-8%` / `-7.5%`) | **`135.0 / 133.3 µs`** (nested L2) |
| **4 KiB Async D2D Latency** | **`38.4 µs`** (`-7.5%`) | **`130.3 µs`** (nested L2) |
| **Windows `572.83` Host Overhead (`PROF`)** | `db p50` **`2.0×` lower** (`2048 -> 1024 µs`), `ce` **`2.9×` faster** (`32.4 -> 11.2 s`), D3D11 **`42.8–44.2 FPS`** + CUDA `sm_86` PASS | `vas_slow` **`2.23×` faster** (`39.7 -> 17.8 s`), `db` **`2.39×` faster** (`69.9 -> 29.3 s`), `bar3` **`2.20×` faster** (`48.4 -> 22.0 s`) |

### NVIDIA DGX Spark (GB10 / GB20B, `aarch64`, `0FB` Unified Sysmem)

Measured on bare-metal NVIDIA DGX Spark / MSI EdgeXpert (`10de:2e12`, Linux `7.0.0-1019-nvidia` `aarch64`, R580 `580.178.04`, ARM64 KVM guests with `-device virtio-iommu-pci`):

| Metric | Single ARM64 VM (`vm1`) | Multi-VM Concurrent |
| :--- | :---: | :---: |
| **CUDA SM 12.1 SAXPY Verify** | `PASS (bad=0)` | `PASS (bad=0)` across 2–9 VMs |
| **Unified-Memory D2D Effective BW** | **`227.1–230.4 GB/s`** | `201–218 GB/s` (2 VMs) |
| **cuBLAS FP32 SGEMM (`4096³`)** | **`18.72–19.21 TFLOP/s`** (avg `18.91`) | `~8.8–9.4 TFLOP/s` per VM (2–3 active VMs) |
| **cuBLAS FP16 Tensor Core (`4096³`)** | **`77.22–79.70 TFLOP/s`** (avg `78.61`) | `~36–39 TFLOP/s` per VM (2–3 active VMs) |
| **OpenGL 4.6 (`glmark2` 800×600 via `vglrun -d egl`)** | **Score `631`** (`build` 706, `texture` 697, `shading` 701, `jellyfish` 680, `terrain` 380 FPS) | 3-VM concurrent `terrain`: `593 / 517 / 589 FPS` |
| **Vulkan `1.4.312` (`vkmark` 800×600 `--present-mode immediate`)** | **Score `526`** (`vertex` 508, `cube` 551, `texture` 520 FPS) | 3-VM concurrent: `774 / 767 / 771 FPS` (**`2,312 FPS` combined**) |
| **Mid-GEMM `kill -9` Crash Containment** | N/A | 3-VM active GEMM -> `kill -9 vm2` -> `vm1`/`vm3` finish `[25/25]` cleanly, `vm2` mdev freed, replacement `vm4` passes CUDA/Vulkan/GL (**0 host faults**) |
| **9-VM Simultaneous 3×3 Showcase** | N/A | **9 concurrent ARM64 VMs** (XFCE + CUDA Raytracer, LXQt + 80 TFLOPS Tensor Core, Vulkan `vkcube`, OpenArena 3D FPS, Neverball 3D, ExtremeTuxRacer 3D, `vkmark`, `glmark2`, Fluxbox + CUDA Julia) with **0 host faults** |

> [!NOTE]
> **Windows on ARM64 (DGX Spark):** NVIDIA does not ship an R580 Windows-on-ARM64 WDDM driver for GB10 — Windows-on-ARM64 support for GB10-class RTX Spark PCs starts on the R616/R617+ driver branch, whose GSP-RM RPC ABI is incompatible with the R580 (`580.178.04`) DGX Spark host firmware. Linux ARM64 guests on `580.178.04` are fully supported.

---

## Status: experimental

> [!WARNING]
> This is experimental kernel code that takes full control of a GPU. It can crash the host or lose data. Do not rely on it to isolate guests you do not trust.

**What has been tested**

- Three GPU models: GeForce RTX 3090 (GA102, 24 GiB, `x86_64`), GeForce RTX 5090 (GB202, 32 GiB, `x86_64`), and NVIDIA DGX Spark GB10 (GB20B, `0FB` unified sysmem, `aarch64`).
- Linux `7.0` hosts: Proxmox VE `7.0` (`7.0.14-25/28-pve`, RTX 3090 bare metal), Ubuntu `7.0` (`7.0.0-44-generic`, RTX 5090 inside a nested VFIO L1 test host), and DGX OS / Ubuntu `7.0` (`7.0.0-1019-nvidia` `aarch64`, DGX Spark bare metal).
- Linux guests running unmodified NVIDIA `570.144` (GA102/GB202) and `580.178.04` (GB10 `aarch64`, up to 9 concurrent VMs covering CUDA `sm_121`, Vulkan `1.4.312`, and OpenGL `4.6.0`).
- Windows Server 2022 guests running the unmodified NVIDIA `572.83` WDDM driver on both RTX 3090 and RTX 5090 (including concurrent Windows + Linux dual-OS runs on both GPUs).

**What the results do and do not show**

- Every benchmark and isolation result here is the author's own, from the author's own machines. Nobody has independently reproduced them yet.
- Formal verification covers `core/` (~22% of LoC, Verus) and a partial subset of `ffi/` (`31` Kani harnesses across `66 / 179` exports). It does **not** cover `hw/` (~24k LoC Rust), `kmod/` (~22.3k LoC concurrent Linux C), the remaining FFI wrappers, the hardware, or NVIDIA's firmware — see [`docs/VERIFICATION_SCOPE.md`](docs/VERIFICATION_SCOPE.md) for the exact trust boundary and known spec gaps.
- Security review so far has been AI-assisted. There has been no independent human audit.

**Known limits**

- Guest driver and firmware versions are pinned (`570.144` Linux / `572.83` WDDM on GA102 & GB202; `580.178.04` Linux ARM64 on GB10); other versions are not expected to work.
- Host Linux kernel `>= 6.13` is required (`folio_add_pins()`).
- Hosts with UEFI Secure Boot enabled require either disabling Secure Boot or signing `vgpu_rs.ko` with an enrolled MOK key.
- No display output from guests (render and compute only; on GB10 headless desktops/games use VirtualGL `vglrun -d egl`).
- On discrete GPUs (GA102/GB202), VRAM is split into fixed slices, not shared dynamically. On integrated GB10 (`000f:01:00.0`), never write `1` to `pci/.../remove` (no PCIe hotplug rescan).
- The host cannot use the card while this module owns it.
- Other GPU generations (pre-Turing Pascal/Volta, Hopper/datacenter, and post-`570.144` `GB206`/`GB207`) fail closed; sibling `TU10x`/`TU11x`, `GA10x`, `AD10x`, and `GB20x` SKUs beyond the 4 verified GPUs are experimental (see [`docs/SUPPORTED_GPUS.md`](docs/SUPPORTED_GPUS.md)).

**Help wanted:** if you try this on your own hardware, please open an issue with the result, whether it worked or not.

### Author's Test & Review Results

- **5/5 live adversarial isolation & crash-containment suite ([`scripts/live_isolation_suite.sh`](scripts/live_isolation_suite.sh), author's own test suite, run on one machine):** 8 GiB 4-VM concurrent VRAM pattern stress (`errs=0`), guest BAR0 PF negative probe (`0x00000000`), mid-CUDA `kill -9` crash containment (`errs=0` on active neighbors), physical `0xDEADBEEF` WC PRAMIN scrub (`4,096 MiB` in `~3.2 s`, `deadbeef_hits=0` after reassignment), and `vgpu-rs-ctl.sh status` health audit.
- **0 Xids**, **0 MMU faults**, **0 IOMMU page faults**, and clean `M3.1 teardown CLEAN (WPR2_HI=0x00000000)` / `M3.1 GB202 teardown CLEAN` on unload in author's RTX 3090 and RTX 5090 runs.
- **Physical VRAM scrubbing & quarantine:**
  - Real write-combining (WC) PRAMIN zero-fill + readback verification on boot and on every slice release (**4 GiB in ~3.0–4.2 s / 8 GiB in ~8.5 s**), quarantining blocks on any readback mismatch.
- **AI-assisted review:** 42 findings from AI-assisted review resolved on initial GA102 bring-up, plus follow-up AI-assisted review rounds across multi-OS, ReBAR BAR1, C-TCB shrink, CE shadow ring, multi-GPU, GB202 ReBAR + WDDM, vGPU fast-path, and codebase cleanup PRs. No independent human security audit yet.

### Formal Verification & Test Suite

See [`docs/VERIFICATION_SCOPE.md`](docs/VERIFICATION_SCOPE.md) for the full module-by-module spec audit, **Proved vs. Assumed (Trust Boundary)** table, standalone-vs-live wiring status, and known spec gaps.

| Check | Result | Target & Scope |
| :--- | :--- | :--- |
| **Verus** (CI-enforced) | **940 verified, 0 errors** (`0` `assume`/`admit`/`external_body`) | `core/src/` (`16.7k` LoC, ~22% of repo; sequential invariants only) |
| **Kani** (CI-enforced) | **31 / 31 harnesses verified** | `ffi/src/` (`66 / 179` `extern "C"` exports, `52 / 88` `TCB_SYMS`; partial coverage) |
| **Unit & E2E tests** (CI-enforced) | **75 / 75 passing** (`cargo test --locked`) | Workspace (`core/`, `hw/`, `ffi/`) |
| **Clippy** (CI-enforced) | **0 warnings** (`--all-targets -- -D warnings`) | Workspace |
| **TCB_SYMS & ELF audit** | **88 / 88 exports verified** (`panic-never` + 3/3 negatives, both `x86_64` & `aarch64`), `ELF AUDIT PASS` | `ffi/` + `kmod/vgpu_rs.ko` |

---

## Architecture

- **`core/` (`vgpu-core`, `16.7k` LoC, Verus-verified):** `#![no_std]`, `#![forbid(unsafe_code)]` isolation primitives and state machines — `ArchProfile` (Turing, Ampere, Ada, Blackwell, GB10 `0FB`), `FbHeap` (disjoint VRAM slices past reserved regions, scrub & poison state machine), GMMU v2/v3 leaf relocation & sanitization helpers, ReBAR/legacy BAR1 partitioning, host-owned CE shadow ring & precopy validator, `HandleMap` & `TokenMap`, RPC allowlist, and release/submission state machines. *(Note: `core::walk`, `core::mirror`, `core::rpc::*`, and `core::ce_guard` are standalone/selftest-only models not wired into the live data plane; see [`docs/VERIFICATION_SCOPE.md`](docs/VERIFICATION_SCOPE.md).)*
- **`hw/` (`vgpu-hw`, `24.0k` LoC, unverified Rust):** `#![no_std]`, `#![forbid(unsafe_code)]` — Turing direct Falcon PIO, GA102/AD102 Booter-Load, GB202 FSP-COT (`570.144`), and GB10/GB20B SEC2-COT-v2 (`580.178.04`) GSP-RM bring-up/teardown FSMs, WPR2/sysmem layout & ELF/FMC staging, R570/R580 RPC codec & mediator (`vgpu_mdev_handle_rpc_v2`), unified `GmmuFmt` V2/V3 VAS & BAR1 mirror engine, CE shadow scanner, and guest emulated BAR0/GSP model.
- **`ffi/` (`vgpu-ffi`, `12.5k` LoC, partial Kani coverage) + `staticlib/`:** `unsafe` C ABI (`include/vgpu_rs.h`, `179` `extern "C"` exports; `31` Kani harnesses covering `66/179` exports and `52/88` `TCB_SYMS`), compiled with `panic=abort` into `kmod/vgpu_rs_rust.o_shipped` (`88` `TCB_SYMS` verified panic-free on `x86_64` and `aarch64`).
- **`kmod/` (`vgpu_rs.ko`, `22.3k` LoC, unverified Linux C):** Linux VFIO-mdev kernel module (`vgpu_rs_kmod.c`, `mdev_vfio.c`, `mdev_mmu.c`, `mdev_ce.c`, `mdev_rpc.c`, `mdev_bar.c`, `vgpu_rs_ce_shadow.c`, `mdev_compat.c`) handling locking, VFIO pinning/unmap, DMA, PRAMIN, VAS fast-verify, and DKMS packaging (`kmod/Kbuild`, `kmod/dkms.conf`).

See [`DESIGN.md`](DESIGN.md) for the full design rationale, [`docs/VERIFICATION_SCOPE.md`](docs/VERIFICATION_SCOPE.md) for the formal verification scope and trust boundary, [`docs/SUPPORTED_GPUS.md`](docs/SUPPORTED_GPUS.md) for the full verified & experimental GPU list, [`docs/PRODUCTION_GUIDE.md`](docs/PRODUCTION_GUIDE.md) for deployment, DKMS packaging, QEMU/Proxmox attachment, and troubleshooting, and [`docs/WINDOWS_GUEST_BRINGUP.md`](docs/WINDOWS_GUEST_BRINGUP.md) for Windows guest setup.

---

## Operator Quickstart

### Option A: Install from GitHub Releases (DKMS, No Nightly Rust Required)

Pre-releases ship multi-arch `vgpu_rs-<version>-<arch>-dkms.tar.gz` (`x86_64` & `aarch64`) containing the Kbuild C sources plus the prebuilt, `panic-never`-verified `vgpu_rs_rust.o_shipped` object so Proxmox VE and Ubuntu (`>= 6.13`) rebuild `vgpu_rs.ko` automatically across kernel upgrades:

```bash
VER="0.7.0-alpha.3"
ARCH="$(uname -m)"
curl -fsSLO "https://github.com/luke/open-iov-rs/releases/download/v${VER}/vgpu_rs-${VER}-${ARCH}-dkms.tar.gz"
curl -fsSLO "https://github.com/luke/open-iov-rs/releases/download/v${VER}/SHA256SUMS"
sha256sum -c --ignore-missing SHA256SUMS

sudo tar -xzf "vgpu_rs-${VER}-${ARCH}-dkms.tar.gz" -C /usr/src/
sudo dkms add -m vgpu_rs -v "${VER}"
sudo dkms build -m vgpu_rs -v "${VER}"
sudo dkms install -m vgpu_rs -v "${VER}"

# Load on your target GPU (make sure your host display is NOT on this GPU before --unbind):
sudo /usr/src/vgpu_rs-${VER}/scripts/vgpu-rs-ctl.sh load <BDF> --unbind
sudo /usr/src/vgpu_rs-${VER}/scripts/vgpu-rs-ctl.sh status <BDF>
sudo /usr/src/vgpu_rs-${VER}/scripts/vgpu-rs-ctl.sh unload <BDF> --force
# Or via modprobe directly after unbinding nvidia/nouveau:
# sudo modprobe vgpu_rs bdf=<BDF> hazard_ack=1 boot_gsp=1
```

### Option B: Build from Source & Manage with `vgpu-rs-ctl.sh`

Use [`scripts/vgpu-rs-ctl.sh`](scripts/vgpu-rs-ctl.sh) to build and manage either an RTX 3090 or RTX 5090 lifecycle:

```bash
# 1. Run formal verification and Rust test suite
./scripts/verify.sh

# 2. Build vgpu_rs_rust.o_shipped and vgpu_rs.ko
./scripts/vgpu-rs-ctl.sh build

# 3. Reset the GPU, load vgpu_rs.ko (boot_gsp=1), and verify pci-1g/2g/4g/8g types
sudo ./scripts/vgpu-rs-ctl.sh load 0000:81:00.0

# 4. Create an 8 GiB (or 4 GiB) mdev slice and print its sysfsdev path + Verus FbHeap slice
sudo ./scripts/vgpu-rs-ctl.sh create 0000:81:00.0 8g

# 5. Check module state, active mdevs, available instances, and dmesg warnings
./scripts/vgpu-rs-ctl.sh status 0000:81:00.0

# 6. Remove an mdev cleanly (triggers physical WC VRAM scrub + readback verification)
sudo ./scripts/vgpu-rs-ctl.sh remove <uuid>

# 7. Unload vgpu_rs and verify clean WPR2_HI=0x00000000 teardown in dmesg
sudo ./scripts/vgpu-rs-ctl.sh unload 0000:81:00.0
```

Attach a created mdev behind a PCIe Root Port (required for `nvidia-uvm` / CUDA PCIe link-speed detection on `x86_64`) via:

```text
-device pcie-root-port,id=rp1,slot=1 \
-device vfio-pci,bus=rp1,sysfsdev=/sys/bus/mdev/devices/<uuid>
```

### Option C: DGX Spark (GB10, `aarch64`) Quickstart

On DGX Spark (`000f:01:00.0`, Linux `aarch64`, R580 `580.178.04`), build natively with `make -C kmod rust-obj-check modules elf-audit`, stop `dgx-dashboard.service` / `dgx-dashboard-admin.service` and unload host `nvidia*` modules while testing, load `vgpu_rs.ko bdf=000f:01:00.0 boot_gsp=1 hazard_ack=1`, create `pci-1g` mdevs, and boot ARM64 KVM guests with `-device virtio-iommu-pci -device vfio-pci,sysfsdev=/sys/bus/mdev/devices/<uuid>`. Inside ARM64 guests running OpenRM `580.178.04`, use VirtualGL (`vglrun -d egl`) for headless OpenGL 4.6 desktops/3D apps; if a guest userspace library probes Tegra SoC device-tree paths, preload a `dladdr`-scoped `libopeniov_gb10_nosoc.so` shim so only NVIDIA user-mode libraries see PCIe non-SoC mode.

Reproducible host verification suites:
- [`scripts/live_isolation_suite.sh`](scripts/live_isolation_suite.sh) — 5-test live multi-VM VRAM isolation, BAR0 allowlist, `kill -9` crash containment, and `0xDEADBEEF` physical scrub audit.
- [`scripts/live_compute_bench.sh`](scripts/live_compute_bench.sh) — 1-VM / 2-VM / 4-VM GDDR6X bandwidth, cuBLAS FP32/FP16 Tensor Core, and OpenGL 4.6 scaling benchmark.

---

## Legal notice

**Not affiliated with NVIDIA.** This is an independent project. It is not affiliated with, endorsed by, or sponsored by NVIDIA Corporation. NVIDIA, GeForce, RTX and CUDA are trademarks of NVIDIA Corporation, used here only to identify the hardware and software this project works with.

**No NVIDIA software is included.** This repository contains no NVIDIA drivers, firmware, or other NVIDIA code. You must obtain firmware and drivers yourself, from NVIDIA or your distribution, and you are responsible for complying with their licence terms. Nothing here grants you any rights to NVIDIA software, patents, or other intellectual property.

---

## License

Dual-licensed under MIT / GPL for the Linux kernel module (`kmod/`); MIT for the Rust workspace.
