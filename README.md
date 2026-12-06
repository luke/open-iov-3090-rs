# open-iov-3090-rs

> [!IMPORTANT]
> **Part of the [Open-IOV](https://open-iov.org) project by Arthur Rasmusson ([@arthurrasmusson](https://github.com/arthurrasmusson)).**
> This work builds directly on the origin of the idea and proof-of-concept in **[arthurrasmusson/open-iov](https://github.com/arthurrasmusson/open-iov)** — read Arthur's writeup **[Open-IOV: vGSP](https://vgpu.io/blog/open-iov-vgsp/)** for the pioneering RTX 2080 (TU104) breakthrough that showed unmodified NVIDIA guest drivers can run over an open-source GSP-RM VFIO-mdev layer without patching drivers, firmware, or hypervisors. This formally verified Rust GA102 (RTX 3090) implementation is intended to live under Open-IOV.

**Formally verified, VRAM-only Rust vGPU for NVIDIA GA102 (GeForce RTX 3090, firmware `570.144`) on Linux `vfio-mdev` — running unmodified NVIDIA guest drivers.**

`open-iov-3090-rs` partitions a physical RTX 3090 into isolated, contiguous 2 MiB-aligned real VRAM slices (`pci-4g` × 4 or `pci-8g` × 2) with a `#![no_std]` `#![forbid(unsafe_code)]` Verus-verified Rust core, a Kani-verified C ABI, and a thin Linux VFIO-mdev kernel module (`vgpu_rs.ko`).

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

## Status — Production-Hardened & Verified on Real RTX 3090 Hardware (Up to 4 Concurrent VMs)

- **5/5 live adversarial isolation & crash-containment suite ([`scripts/live_isolation_suite.sh`](scripts/live_isolation_suite.sh)):** 8 GiB 4-VM concurrent VRAM pattern stress (`errs=0`), guest BAR0 PF negative probe (`0x00000000`), mid-CUDA `kill -9` crash containment (`errs=0` on active neighbors), physical `0xDEADBEEF` WC PRAMIN scrub (`4,096 MiB` in `~3.2 s`, `deadbeef_hits=0` after reassignment), and `vgpu-rs-ctl.sh status` health audit.
- **0 Xids**, **0 MMU faults**, **0 IOMMU page faults**, and clean `M3.1 teardown CLEAN (WPR2_HI=0x00000000)` on unload.
- **Physical VRAM scrubbing & quarantine:**
  - Real write-combining (WC) PRAMIN zero-fill + readback verification on boot (**24.2 GiB in ~9.9 s**) and on every slice release (**4 GiB in ~3.2 s / 8 GiB in ~8.5 s**), quarantining blocks on any readback mismatch.
- **Security & concurrency audit hardened (42 total Astra findings resolved):**
  - Resolved all **26 GPT-6.2-Astra (High)** findings plus all **16 Astra T3 (`pro`)** deep security & concurrency findings: atomic staged CE GPFIFO guard (`0x0fff` method mask, all CE classes `0xc0b5..0xc9b5`, explicit pitch/layout/sign checks), PRAMIN cross-core WC readback fence, CE PBDMA drain + pre-doorbell PT sync + MMU flush, strict per-VM disjoint 128-chid `TokenMap` bank binding, `hInternalClient` handle rejection across all RPCs, locked `vgpu_vfio_dma_unmap` revocation (`chan_lock -> pt_lock -> pin_lock`), channel instance-block read/write shadowing, local emulation of global UVM/RUSD telemetry singletons (`0x20800afe`, `0x20800a9b/9d/1d`), explicit BAR0 RO allowlist, and synchronous `BOOTER_UNLOADED` / reset cleanup.

### Formal Verification & Test Suite

| Check | Result | Target |
| :--- | :--- | :--- |
| **Verus** | **461 verified, 0 errors** (`0` `assume`/`admit`/`external_body`) | `core/` (`vgpu-core`) |
| **Kani** | **15 / 15 harnesses verified** | `ffi/` (`vgpu-ffi`) |
| **Unit & E2E tests** | **26 / 26 passing** (`cargo test --offline`) | Workspace |
| **Clippy** | **0 warnings** (`--all-targets -- -D warnings`) | Workspace |

---

## Architecture

- **`core/` (`vgpu-core`):** `#![no_std]`, `#![forbid(unsafe_code)]`, Verus-verified isolation primitives — `FbHeap` (disjoint VRAM slices past 96 MiB reserved `region[0]`, scrub & poison state machine), GMMU leaf relocation/sanitization, `HandleMap` & `TokenMap` (`0..127` / `128..255` host channel windows), fail-closed `ce_guard`, RPC allowlist, and release safety.
- **`hw/` (`vgpu-hw`):** `#![no_std]`, `#![forbid(unsafe_code)]` — GA102 `570.144` GSP-RM bring-up/teardown FSM, WPR2 layout & ELF/booter staging, RPC codec, guest emulated BAR0/GSP model, `ForwardBackend` + `VerbatimBackend`, userspace simulator, and `vgsp_gtrace` replay.
- **`ffi/` (`vgpu-ffi`) + `staticlib/`:** Minimal Kani-verified `unsafe` C ABI (`include/vgpu_rs.h`), compiled with `panic=abort` into `kmod/vgpu_rs_rust.o_shipped`.
- **`kmod/` (`vgpu_rs.ko`):** Thin Linux VFIO-mdev C shim (`vgpu_rs_kmod.c`, `vgpu_rs_mdev.c`) with `Kbuild` and `kmod/dkms.conf` for automatic Proxmox/Ubuntu kernel-upgrade rebuilds.

See [`DESIGN.md`](DESIGN.md) for the full design rationale and [`docs/PRODUCTION_GUIDE.md`](docs/PRODUCTION_GUIDE.md) for production deployment, DKMS packaging, QEMU/Proxmox attachment, and troubleshooting.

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

## License

Dual-licensed under MIT / GPL for the Linux kernel module (`kmod/`); MIT for the Rust workspace.
