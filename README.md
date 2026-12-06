# open-iov-lab-rs

**Formally verified, VRAM-only Rust vGPU for NVIDIA GA102 (GeForce RTX 3090, firmware `570.144`) on Linux `vfio-mdev`.**

`open-iov-lab-rs` partitions a physical RTX 3090 into isolated, contiguous 2 MiB-aligned real VRAM slices (`pci-4g` × 4 or `pci-8g` × 2) with a `#![no_std]` `#![forbid(unsafe_code)]` Verus-verified Rust core, a Kani-verified C ABI, and a thin Linux VFIO-mdev kernel module (`vgpu_rs.ko`).

---

## Status — Production-Hardened & Verified on Real RTX 3090 Hardware (Up to 4 Concurrent VMs)

- **Real 2-VM (`pci-8g` × 2) & 4-VM (`pci-4g` × 4) GA102 RTX 3090 (`570.144`) virtualization on Proxmox VE (Linux 7.0):**
  - Simultaneous 4-VM workloads verified on disjoint 4 GiB Verus `FbHeap` slices (`16 GiB` active): **OpenGL 4.6** (`2,798 FPS` aggregate), **Vulkan 1.4.303**, **Chrome WebGL 2.0** (4 concurrent raymarched renders), and **CUDA 12.8 / cuBLAS**.
  - **Bare-metal compute & bandwidth parity (with lock-free 65,536-bit page-table Bloom filter):** 1-VM `vgpu_rs` achieves **842.2 GB/s** GDDR6X bandwidth (**100.5%** of direct VFIO passthrough `838.3 GB/s`), **25.50 TFLOP/s** FP32 SGEMM (**99.96%** of direct VFIO `25.51 TFLOP/s`), and **136.54 TFLOP/s** FP16 Tensor Core HGEMM (**100.1%** of direct VFIO `136.37 TFLOP/s`); 2-VM concurrent compute splits 50/50 at **25.57 TFLOP/s** FP32 and **130.52 TFLOP/s** FP16 aggregate.
  - **5/5 live adversarial isolation & crash-containment suite ([`scripts/live_isolation_suite.sh`](scripts/live_isolation_suite.sh)):** 8 GiB 4-VM concurrent VRAM pattern stress (`errs=0`), guest BAR0 PF negative probe (`0x00000000`), mid-CUDA `kill -9` crash containment (`errs=0` on active neighbors), physical `0xDEADBEEF` WC PRAMIN scrub (`4,096 MiB` in `4.26s`, `deadbeef_hits=0` after reassignment), and `vgpu-rs-ctl.sh status` health audit.
  - **0 Xids**, **0 MMU faults**, and clean `M3.1 teardown CLEAN (WPR2_HI=0x00000000)` on unload.
- **Physical VRAM scrubbing & quarantine:**
  - Real write-combining (WC) PRAMIN zero-fill + readback verification on boot (**24.2 GiB in ~9.9 s**) and on every slice release (**4 GiB in ~4.26 s / 8 GiB in ~8.5 s**), quarantining blocks on any readback mismatch.
- **Security & concurrency audit hardened:**
  - Resolved all **26 GPT-6.2-Astra (High)** findings: fail-closed host-buffer RPC translation, pitched & cross-segment CE guard (`GRP0/GRP2` + cross-doorbell continuation), channel instance-block protection (CPU + GPU PT + CE), explicit BAR0 RO allowlist, VFIO DMA unmap revocation + physical MMU flush, synchronous reset, isolated UVM global fault/access-counter emulation, and external locking around all Rust FFI map/heap calls.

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
