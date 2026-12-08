# open-iov-3090-rs

> [!IMPORTANT]
> **Part of the [Open-IOV](https://open-iov.org) project by Arthur Rasmusson ([@arthurrasmusson](https://github.com/arthurrasmusson)).**
> This work builds directly on the origin of the idea and proof-of-concept in **[arthurrasmusson/open-iov](https://github.com/arthurrasmusson/open-iov)** — read Arthur's writeup **[Open-IOV: vGSP](https://vgpu.io/blog/open-iov-vgsp/)** for the pioneering RTX 2080 (TU104) breakthrough that showed unmodified NVIDIA guest drivers can run over an open-source GSP-RM VFIO-mdev layer without patching drivers, firmware, or hypervisors. This formally verified Rust GA102 (RTX 3090) implementation is intended to live under Open-IOV.

**Experimental VRAM-only Rust vGPU with a formally verified core for NVIDIA GA102 (GeForce RTX 3090) and GB202 (GeForce RTX 5090), firmware `570.144`, on Linux `vfio-mdev` — running unmodified NVIDIA guest drivers.**

`open-iov-3090-rs` partitions a physical RTX 3090 (GA102) or RTX 5090 (GB202) into isolated, contiguous 2 MiB-aligned real VRAM slices (`pci-1g`, `pci-2g`, `pci-4g`, `pci-8g`) with a `#![no_std]` `#![forbid(unsafe_code)]` Verus-verified Rust core, a Kani-verified C ABI, and a thin Linux VFIO-mdev kernel module (`vgpu_rs.ko`).

Built as part of the **[User & Agents](https://userandagents.org)** community — an open, non-profit community shaping the future of user-agent systems and building software that gives people agency, control, and choice in their digital lives across **Web Platform Change**, **End-User Programming**, and **User-Centered AI** (private, local AI infrastructure and cognitive augmentations).

---

## Live 4-VM Heterogeneous Trust Reel (Single RTX 3090, `pci-4g` × 4)

![4-VM Heterogeneous RTX 3090 vGPU Trust Reel](docs/assets/heterogeneous_4vm_trust_reel.png)

All four VMs running simultaneously on disjoint 4 GiB Verus `FbHeap` slices (`16 GiB` active, reproduced by [`scripts/heterogeneous_4vm_showcase.sh`](scripts/heterogeneous_4vm_showcase.sh)) with **0 host faults, 0 Xids, and 0 IOMMU errors**:

- **VM1:** Real-time CUDA 3D 4×SSAA Raytracer (**1,661 FPS**) + cuBLAS FP16 Tensor Cores (**140.7 TFLOP/s**)
- **VM2:** Unmodified Google Chrome 147 WebGL 2.0 on RTX 3090 OpenGL 4.6
- **VM3:** Vulkan 1.4.303 compute (**211.2 GB/s**, `0` errors) + OpenGL 4.6 hardware-accelerated 3D
- **VM4:** NVENC 13.0 (`openSessionEx=0`, H.264/HEVC) + 3-Process concurrent CUDA + 128 MiB Pinned PCIe DMA (**24.13 GB/s**)

---

## Performance: `vgpu_rs` vs Direct Full-GPU VFIO Passthrough

Measured on real RTX 3090 (GA102, firmware `570.144`, Proxmox VE Linux 7.0) with [`scripts/perf_profile.sh`](scripts/perf_profile.sh) and [`scripts/live_compute_bench.sh`](scripts/live_compute_bench.sh):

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

---

## Status: experimental

> [!WARNING]
> This is experimental kernel code that takes full control of a GPU. It can crash the host or lose data. Do not rely on it to isolate guests you do not trust.

**What has been tested**

- Two GPU models: GeForce RTX 3090 (GA102, 24 GiB) and GeForce RTX 5090 (GB202, 32 GiB), both with GSP firmware `570.144`.
- Linux `7.0` hosts: Proxmox VE on Linux `7.0` (RTX 3090 bare metal) and Ubuntu Linux `7.0` (RTX 5090 inside a nested VFIO L1 test host).
- Linux guests running the unmodified NVIDIA `570.144` driver (up to 4 concurrent VMs on RTX 3090; 2 concurrent VMs on RTX 5090 covering CUDA SM 12.0, OpenGL 4.6, and Vulkan 1.4).
- Windows Server 2022 guests running the unmodified NVIDIA `572.83` WDDM driver on RTX 3090 (including concurrent Windows + Linux dual-OS runs). Windows guests on RTX 5090 are not yet working.

**What the results do and do not show**

- Every benchmark and isolation result here is the author's own, from the author's own machines. Nobody has independently reproduced them yet.
- Formal verification covers the Rust core (Verus) and the FFI boundary (Kani). It does not cover the C kernel module, the hardware, or NVIDIA's firmware.
- Security review so far has been AI-assisted. There has been no independent human audit.

**Known limits**

- Guest driver and firmware versions are pinned (`570.144` on Linux, `572.83` WDDM on Windows for RTX 3090); other versions are not expected to work.
- Host Linux kernel `>= 6.13` is required (`folio_add_pins()`).
- No display output from guests (render and compute only).
- VRAM is split into fixed slices, not shared dynamically.
- The host cannot use the card while this module owns it.
- On RTX 5090 (GB202), native PF ReBAR EPT BAR1 and Windows guests are not yet implemented.
- Other GPU models and generations are not supported.

**Help wanted:** if you try this on your own hardware, please open an issue with the result, whether it worked or not.

### Author's Test & Review Results

- **5/5 live adversarial isolation & crash-containment suite ([`scripts/live_isolation_suite.sh`](scripts/live_isolation_suite.sh), author's own test suite, run on one machine):** 8 GiB 4-VM concurrent VRAM pattern stress (`errs=0`), guest BAR0 PF negative probe (`0x00000000`), mid-CUDA `kill -9` crash containment (`errs=0` on active neighbors), physical `0xDEADBEEF` WC PRAMIN scrub (`4,096 MiB` in `~3.2 s`, `deadbeef_hits=0` after reassignment), and `vgpu-rs-ctl.sh status` health audit.
- **0 Xids**, **0 MMU faults**, **0 IOMMU page faults**, and clean `M3.1 teardown CLEAN (WPR2_HI=0x00000000)` on unload in author's RTX 3090 and RTX 5090 runs.
- **Physical VRAM scrubbing & quarantine:**
  - Real write-combining (WC) PRAMIN zero-fill + readback verification on boot and on every slice release (**4 GiB in ~3.0–4.2 s / 8 GiB in ~8.5 s**), quarantining blocks on any readback mismatch.
- **AI-assisted review:** 42 findings from AI-assisted review resolved on initial GA102 bring-up, plus follow-up AI-assisted review rounds across the multi-OS, ReBAR BAR1, C-TCB shrink, CE shadow ring, multi-GPU, and GB202 PRs. No independent human security audit yet.

### Formal Verification & Test Suite

| Check | Result | Target |
| :--- | :--- | :--- |
| **Verus** | **940 verified, 0 errors** (`0` `assume`/`admit`/`external_body`) | `core/` (`vgpu-core`) |
| **Kani** | **41 / 41 harnesses verified** | `ffi/` (`vgpu-ffi`) |
| **Unit & E2E tests** | **61 / 61 passing** (`cargo test --offline`) | Workspace |
| **Clippy** | **0 warnings** (`--all-targets -- -D warnings`) | Workspace |
| **TCB_SYMS & ELF audit** | **115 / 115 exports verified**, `ELF AUDIT PASS` | `ffi/` + `kmod/vgpu_rs.ko` |

---

## Architecture

- **`core/` (`vgpu-core`):** `#![no_std]`, `#![forbid(unsafe_code)]`, Verus-verified isolation primitives — `ArchProfile` (GA102 & GB202), `FbHeap` (disjoint VRAM slices past reserved regions, scrub & poison state machine), 5-level GA102 GMMU and 6-level GB202 GMMU v3 relocation/sanitization, native ReBAR BAR1 partitioning, host-owned CE shadow ring & precopy validator, `HandleMap` & `TokenMap`, RPC allowlist, and release safety.
- **`hw/` (`vgpu-hw`):** `#![no_std]`, `#![forbid(unsafe_code)]` — GA102 Booter-Load and GB202 FSP-COT `570.144` GSP-RM bring-up/teardown FSMs, WPR2 layout & ELF/FMC staging, RPC codec & mediator, GMMU v2/v3 VAS & BAR1 mirror logic, CE shadow scanner, guest emulated BAR0/GSP model, `ForwardBackend` + `VerbatimBackend`, userspace simulator, and `vgsp_gtrace` replay.
- **`ffi/` (`vgpu-ffi`) + `staticlib/`:** Minimal Kani-verified `unsafe` C ABI (`include/vgpu_rs.h`), compiled with `panic=abort` into `kmod/vgpu_rs_rust.o_shipped`.
- **`kmod/` (`vgpu_rs.ko`):** Thin Linux VFIO-mdev C shim (`vgpu_rs_kmod.c`, `mdev_vfio.c`, `mdev_mmu.c`, `mdev_ce.c`, `mdev_rpc.c`, `mdev_bar.c`, `vgpu_rs_ce_shadow.c`) with `Kbuild` and `kmod/dkms.conf` for automatic Proxmox/Ubuntu kernel-upgrade rebuilds.

See [`DESIGN.md`](DESIGN.md) for the full design rationale, [`docs/PRODUCTION_GUIDE.md`](docs/PRODUCTION_GUIDE.md) for deployment, DKMS packaging, QEMU/Proxmox attachment, and troubleshooting, and [`docs/WINDOWS_GUEST_BRINGUP.md`](docs/WINDOWS_GUEST_BRINGUP.md) for Windows guest setup on RTX 3090.

---

## Operator Quickstart

Use [`scripts/vgpu-rs-ctl.sh`](scripts/vgpu-rs-ctl.sh) to build and manage the GPU lifecycle:

```bash
# 1. Run formal verification and Rust test suite
./scripts/verify.sh

# 2. Build vgpu_rs_rust.o_shipped and vgpu_rs.ko
./scripts/vgpu-rs-ctl.sh build

# 3. Reset the RTX 3090, load vgpu_rs.ko (boot_gsp=1), and verify pci-4g / pci-8g types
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

Attach a created mdev behind a PCIe Root Port (required for `nvidia-uvm` / CUDA PCIe link-speed detection) via:

```text
-device pcie-root-port,id=rp1,slot=1 \
-device vfio-pci,bus=rp1,sysfsdev=/sys/bus/mdev/devices/<uuid>
```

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
