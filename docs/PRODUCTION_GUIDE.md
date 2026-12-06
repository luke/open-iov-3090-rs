# Production Deployment & Verification Guide

Operator guide for building, deploying, verifying, and operating **`open-iov-lab-rs`** (`vgpu_rs.ko`) on NVIDIA GA102 (GeForce RTX 3090) hosts running Proxmox VE / Linux `vfio-mdev`.

---

## 1. Architecture Overview

`open-iov-lab-rs` partitions a single physical GA102 GPU into isolated, contiguous, 2 MiB-aligned real VRAM slices per VM — with no host-RAM VRAM shadowing, no CPU copy emulation, and no pushbuffer QMD decoding.

```text
+-------------------------------------------------------------------+
|  Guest VMs (NVIDIA 570.144 open/proprietary driver inside guest)  |
|  VM 0: /sys/bus/mdev/devices/<uuid-0>  (e.g. pci-8g)              |
|  VM 1: /sys/bus/mdev/devices/<uuid-1>  (e.g. pci-8g)              |
+-------------------------------+-----------------------------------+
                                | VFIO-mdev (PCI config, BAR0/BAR1, IRQ, DMA)
+-------------------------------v-----------------------------------+
|  kmod/ (vgpu_rs.ko — thin Linux C shim)                           |
|  - vgpu_rs_kmod.c: PCI/power lock, BAR0/PRAMIN WC, firmware, DMA  |
|  - vgpu_rs_mdev.c: VFIO-mdev lifecycle, PRAMIN/PT/RPC mediation   |
|  - Links prebuilt vgpu_rs_rust.o_shipped via Kbuild / dkms.conf   |
+-------------------------------+-----------------------------------+
                                | C ABI (include/vgpu_rs.h)
+-------------------------------v-----------------------------------+
|  ffi/ + staticlib/ (Kani-verified C ABI, panic=abort)             |
|  - Bounds/null/alignment validation & opaque storage wrappers     |
+-------------------------------+-----------------------------------+
|  hw/ (vgpu-hw, #![no_std], #![forbid(unsafe_code)])               |
|  - GA102 570.144 GSP-RM boot/teardown FSM, WPR2 layout, RPC codec |
|  - Guest emulated BAR0/GSP model, Forward/Verbatim channel proxy  |
+-------------------------------+-----------------------------------+
|  core/ (vgpu-core, #![no_std], #![forbid(unsafe_code)], Verus)    |
|  - FbHeap slice/scrub state machine, GMMU leaf relocation,        |
|    CE guard, HandleMap, TokenMap, RPC allowlist, release proofs   |
+-------------------------------------------------------------------+
                                | Physical PCIe BAR0 / DMA
+-------------------------------v-----------------------------------+
|  Physical NVIDIA GA102 (RTX 3090, 24 GiB GDDR6X, GSP-RM 570.144)  |
+-------------------------------------------------------------------+
```

---

## 2. Supported Hardware, Firmware & Profiles

| Component | Requirement / Verified Target |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3090 (GA102, 24 GiB GDDR6X) |
| **GSP Firmware** | NVIDIA `570.144` under `/lib/firmware/nvidia/ga102/gsp/`: `gsp-570.144.bin`, `bootloader-570.144.bin`, `booter_load-570.144.bin`, `booter_unload-570.144.bin` |
| **Host Kernel** | Linux 7.0 (Proxmox VE `x86_64`) with IOMMU (`intel_iommu=on` / `amd_iommu=on`), `vfio`, `vfio_iommu_type1`, and `mdev` |
| **Guest Driver** | NVIDIA Linux guest driver matching `570.144` |
| **mdev Profiles** | `pci-4g` (4 GiB real VRAM slice, max 4 instances)<br>`pci-8g` (8 GiB real VRAM slice, max 2 instances) |

> **Hardware-verified baseline (RTX 3090, `570.144`, Proxmox Linux 7.0):** Up to **4 concurrent KVM VMs** (`pci-4g` × 4, `16 GiB` disjoint VRAM) and **2 concurrent VMs** (`pci-8g` × 2) running OpenGL 4.6, Vulkan 1.4.303, Chrome WebGL 2.0, and CUDA 12.8 / cuBLAS with **0 Xids**, **0 MMU faults**, **5/5 live adversarial isolation tests passing**, **99.96%–100.5% of direct VFIO passthrough compute/bandwidth performance**, and clean `WPR2_HI=0x00000000` teardown.

---

## 3. Formal Verification Boundary & Proof Counts

Run the full verification suite locally with `./scripts/verify.sh`:

| Layer | Tool | Verified Result | Scope |
| :--- | :--- | :--- | :--- |
| `core/` (`vgpu-core`) | **Verus** | **461 verified, 0 errors** (0 `assume`, 0 `admit`, 0 `external_body`) | Range/slice arithmetic, GMMU VID/SYS leaf bounds & kind sanitization, block-level `FbHeap::in_slice` poison/RM-overlap proofs, scrub state machine, `HandleMap`/`TokenMap` (`remove_by_host`), `page_span_count`, pitched/cross-segment CE bounds, allowlist & release safety |
| `ffi/` (`vgpu-ffi`) | **Kani** | **15/15 harnesses verified** | C ABI pointer/null/slice/integer safety across all exported `extern "C"` wrappers |
| Workspace | **`cargo test --offline`** | **26/26 tests passing** | Core invariants, GA102 simulator, guest boot FSM, dual-flavor proxy, `vgsp_gtrace` replay |
| Workspace | **`cargo clippy --offline --all-targets -- -D warnings`** | **0 warnings** | Pedantic lints, `panic`/`unwrap`/`expect`/`as`/indexing/float denied |

### Trust Boundary

- **Machine-checked (Rust):** All isolation arithmetic, slice allocation/scrubbing transitions, handle/token namespace separation, GMMU leaf relocation, CE geometry checks, and FFI boundary conversions live in `core/`, `hw/`, and `ffi/`.
- **Audited TCB (Linux C shim + host):** `kmod/vgpu_rs_kmod.c` and `kmod/vgpu_rs_mdev.c` perform PCI/power management, coherent DMA setup, WC PRAMIN MMIO access, VFIO/mdev kernel callbacks, and external mutex serialization around FFI calls. Physical hardware correctness (IOMMU, PCIe root port, NVIDIA GSP firmware `570.144`) is part of the host TCB.

---

## 4. Security & Multi-VM Isolation Guarantees

All 26 High-severity findings from the **GPT-6.2-Astra** security and concurrency audit are resolved and enforced:

1. **Disjoint Physical VRAM Slices (`FbHeap`):** Every mdev receives a contiguous 2 MiB-aligned slice strictly outside GSP WPR2, RM heap allocations, and the 96 MiB reserved `region[0]`. Verus proves `FbHeap::in_slice` rejects any overlap with RM-owned, poisoned, or unowned blocks.
2. **Physical WC PRAMIN VRAM Scrubbing & Quarantine:**
   - **Boot scrub:** All allocatable VRAM (~24.2 GiB) is physically zero-filled through the write-combining PRAMIN window and readback-verified (~9.9 s on RTX 3090) before `FbHeap` marks blocks `FreeClean`.
   - **Release scrub:** Removing an mdev physically zero-fills and readback-verifies its entire slice (8 GiB in ~8.5 s) before blocks return to `FreeClean`. Any readback mismatch quarantines the affected blocks permanently.
3. **Disjoint Handle & Doorbell-Token Namespaces:** Each VM gets a distinct `HandleMap` prefix and a disjoint `TokenMap` host channel window (e.g., `0..127` for VM 0, `128..255` for VM 1), preventing cross-VM handle forgery or channel doorbell hijacking.
4. **Fail-Closed CE Guard & Instance-Block Protection:** Physical Copy Engine pushes are parsed and validated for linear, pitched, and cross-segment bounds against the VM's slice. Host channel instance blocks, RAMFC, and control structures are protected across CPU PRAMIN access, GPU page-table mirroring, and CE checks.
5. **Explicit BAR0 Read-Only Allowlist:** Guest BAR0 accesses are mediated through an explicit allowlist rather than direct passthrough of privileged host MMIO ranges.
6. **Fail-Closed RPC Translation & Concurrency Hardening:** Guest GSP-RM RPC payloads are copied and translated in a separate host-owned buffer (eliminating TOCTOU races), with external kernel locks serializing all Rust FFI map and heap operations.
7. **VFIO DMA Unmap Revocation & Synchronous Reset:** VFIO `dma_unmap` callbacks unpin guest pages and immediately flush the physical GPU MMU; VFIO device reset runs synchronously to drain in-flight state.
8. **Transactional Singleton Arbitration:** Shared GPU singleton objects (UVM fault/shadow/access-counter buffers and golden context capture) are arbitrated transactionally under dedicated locks so concurrent VMs cannot corrupt or leak shared state.

---

## 5. Operator Quickstart

### 5.1 Host Preparation

1. Enable IOMMU in BIOS/UEFI and kernel cmdline (`intel_iommu=on iommu=pt` or `amd_iommu=on iommu=pt`).
2. Blacklist host `nvidia` and `nouveau` drivers on the target RTX 3090 and bind the GPU (`0000:81:00.0` in examples below) to `vfio-pci` at boot.
3. Install the four `570.144` GA102 GSP firmware binaries under `/lib/firmware/nvidia/ga102/gsp/`.
4. Install kernel headers (`pve-headers-$(uname -r)` on Proxmox or `linux-headers-$(uname -r)` on Ubuntu) and `uuid-runtime` (`uuidgen`).
5. For building `vgpu_rs_rust.o_shipped` from source: install Rust `nightly` with the `rust-src` component (`rustup component add rust-src --toolchain nightly`).

### 5.2 Build

```bash
# Build both vgpu_rs_rust.o_shipped (Rust nightly) and vgpu_rs.ko (Kbuild)
./scripts/vgpu-rs-ctl.sh build

# Or build each stage independently:
./scripts/vgpu-rs-ctl.sh build --rust-only
KDIR=/lib/modules/$(uname -r)/build ./scripts/vgpu-rs-ctl.sh build --kmod-only
```

### 5.3 DKMS Installation (Automatic Rebuilds on Proxmox / Ubuntu Kernel Upgrades)

Once `kmod/vgpu_rs_rust.o_shipped` has been built, register the module with DKMS so future kernel upgrades rebuild `vgpu_rs.ko` automatically without needing a nightly Rust toolchain on the host:

```bash
VER=0.6.0
sudo mkdir -p "/usr/src/vgpu_rs-${VER}"
sudo cp kmod/dkms.conf kmod/Kbuild kmod/vgpu_rs_kmod.c kmod/vgpu_rs_kmod.h \
        kmod/vgpu_rs_mdev.c kmod/vgpu_rs_rust.o_shipped \
        include/vgpu_rs.h "/usr/src/vgpu_rs-${VER}/"

sudo dkms add -m vgpu_rs -v "${VER}"
sudo dkms build -m vgpu_rs -v "${VER}"
sudo dkms install -m vgpu_rs -v "${VER}"
```

Verify installation with `dkms status vgpu_rs`.

### 5.4 Load, Create mdevs, Inspect, Remove & Unload

```bash
BDF=0000:81:00.0

# 1. Reset PCI GPU, boot GA102 570.144 GSP-RM, scrub VRAM, and verify mdev types
sudo ./scripts/vgpu-rs-ctl.sh load "${BDF}"

# 2. Create two 8 GiB vGPU slices (or up to four 4g slices)
sudo ./scripts/vgpu-rs-ctl.sh create "${BDF}" 8g
sudo ./scripts/vgpu-rs-ctl.sh create "${BDF}" 8g
# Output includes sysfsdev=/sys/bus/mdev/devices/<uuid> and the Verus FbHeap slice

# 3. Inspect module state, available_instances, active UUIDs, and dmesg warnings
./scripts/vgpu-rs-ctl.sh status "${BDF}"

# 4. Remove an mdev cleanly (runs physical WC VRAM scrub + readback verify)
sudo ./scripts/vgpu-rs-ctl.sh remove <uuid>

# 5. Unload vgpu_rs and verify "M3.1 teardown CLEAN (WPR2_HI=0x00000000)"
sudo ./scripts/vgpu-rs-ctl.sh unload "${BDF}"
# Or force-remove any remaining mdevs before unloading:
sudo ./scripts/vgpu-rs-ctl.sh unload "${BDF}" --force
```

---

## 6. QEMU & Proxmox VE Attachment

### Direct QEMU Command Line

> **Important (Required for CUDA / `nvidia-uvm`):** Always attach the vGPU behind a **`pcie-root-port`** (`bus=rp1`, guest BDF `0000:01:00.0`) rather than directly on `pcie.0`. `nvidia-uvm`'s `getPCIELinkRateMBps` queries the upstream PCIe link status and fails with `NV_ERR_INVALID_STATE (0x40)` if the GPU is placed directly on the root complex.

Pass the `sysfsdev` path printed by `vgpu-rs-ctl.sh create`:

```bash
qemu-system-x86_64 \
  -machine q35,accel=kvm \
  ... \
  -device pcie-root-port,id=rp1,slot=1 \
  -device vfio-pci,bus=rp1,sysfsdev=/sys/bus/mdev/devices/<uuid>,display=off
```

### Proxmox VE (`qm`)

Attach an existing mdev via `args:` in `/etc/pve/qemu-server/<vmid>.conf` (or via `qm set`):

```bash
# Attach pre-created mdev behind a PCIe root port on VM 101:
qm set 101 --args "-device pcie-root-port,id=rp1,slot=1 -device vfio-pci,bus=rp1,sysfsdev=/sys/bus/mdev/devices/<uuid>"
```

Ensure the VM uses `machine: q35` and `bios: ovmf` (or SeaBIOS with 64-bit MMIO enabled) and runs the matching NVIDIA `570.144` guest driver.

---

## 6.5 Live Verification & Performance Benchmarks (Direct VFIO vs `vgpu_rs`)

Run the reproducible host-side suites against 4 active `pci-4g` VMs:
- `./scripts/live_isolation_suite.sh` — **5/5 PASS** (8 GiB 4-VM VRAM pattern isolation `errs=0`, BAR0 PF negative probe `0x00000000`, mid-CUDA `kill -9` crash containment with `errs=0` on active neighbors, `0xDEADBEEF` physical WC PRAMIN scrub in `4.26s` + `deadbeef_hits=0` after reassignment, and `vgpu-rs-ctl.sh status` check).
- `./scripts/live_compute_bench.sh` — Measures 1-VM, 2-VM, and 4-VM GDDR6X bandwidth, cuBLAS FP32 SGEMM, cuBLAS FP16 Tensor Core HGEMM, and OpenGL 4.6 (`gl3d`).

### Apples-to-Apples Performance on RTX 3090 (`0000:c6:00.0`, same `vm1.qcow2` & binaries)

| Benchmark | Direct VFIO Passthrough (No vGPU) | `vgpu_rs` 1-VM (`pci-4g`) | 1-VM % of Bare-VFIO | `vgpu_rs` 2-VM Concurrent (Aggregate) |
| :--- | :---: | :---: | :---: | :---: |
| **Sustained GDDR6X Bandwidth (`800×512 MiB`)** | `838.3 GB/s` | **`842.2 GB/s`** | **100.5%** | `687.0 GB/s` (`268.0 + 419.0`) |
| **Sustained cuBLAS FP32 SGEMM (`200×4096³`)** | `25.51 TFLOP/s` | **`25.50 TFLOP/s`** | **99.96%** | **`25.57 TFLOP/s`** (`12.72 + 12.85`, 50/50 fair) |
| **Sustained cuBLAS FP16 Tensor Core (`800×4096³`)** | `136.37 TFLOP/s` | **`136.54 TFLOP/s`** | **100.1%** | **`130.52 TFLOP/s`** (`65.15 + 65.37`, 50/50 fair) |
| **OpenGL 4.6 Tiny-Draw (`gl3d`, 30 frames)** | `33,570 FPS` (`0.001s`) | **`1,642.5 FPS`** (`0.018s`) | ~0.57 ms/frame trap | **`1,545.3 FPS`** (`657.0 + 888.3`) |

> **Why compute & bandwidth match bare VFIO (~100%):** A lock-free 65,536-bit page-table Bloom filter (`pt_page_bloom`) in `kmod/vgpu_rs_mdev.c` ensures unchanged compute/3D doorbells bypass redundant PRAMIN page-table walks and global MMU flushes in `< 100 ns`, while VRAM accesses execute directly on physical GDDR6X with zero shadowing. Tiny-draw graphics (`gl3d`) incurs per-frame BAR1/doorbell VM-exits (~0.57 ms/frame), leaving direct BAR1 EPT `mmap` as a clear Phase C graphics optimization path.

---

## 7. Troubleshooting

| Symptom | Cause & Resolution |
| :--- | :--- |
| `load` refuses: `bound to 'nvidia'` or `'nouveau'` | A host GPU driver owns the device. Blacklist it and bind the GPU to `vfio-pci` (or pass `--unbind` to `vgpu-rs-ctl.sh load <bdf> --unbind` once no host Xorg/compute processes use the card). |
| `load` fails: `Missing GA102 570.144 GSP firmware file(s)` | Place `gsp-570.144.bin`, `bootloader-570.144.bin`, `booter_load-570.144.bin`, and `booter_unload-570.144.bin` in `/lib/firmware/nvidia/ga102/gsp/`. |
| `vgpu_boot_check_clean FAILED` in `dmesg` | The GPU still has an active WPR2 lock (`WPR2_HI != 0`) from an earlier unclean shutdown. Perform a PCI function reset (`echo 1 > /sys/bus/pci/devices/<bdf>/reset`) or power-cycle the host if WPR2 remains latched. |
| `create` fails with `available_instances=0` or `alloc_slice FAILED` | Either the type's instance cap (`4g` × 4, `8g` × 2) is reached or contiguous 2 MiB VRAM blocks are exhausted/quarantined. Check `./scripts/vgpu-rs-ctl.sh status` and `dmesg \| grep vgpu_rs`. |
| `physical VRAM scrub FAILED — slice quarantined!` | Hardware readback after WC zero-fill saw non-zero data. `FbHeap` intentionally quarantines those blocks to prevent cross-VM leakage; inspect `dmesg`, evacuate VMs, and reload/reset the GPU. |
| `unload` reports `M3.1 teardown FAILED` | GSP-RM did not clear `WPR2_HI` on exit; the module intentionally clears bus-master and leaks DMA mappings to avoid host UAF. Do **not** reload without a full host reboot / PCIe reset. |
