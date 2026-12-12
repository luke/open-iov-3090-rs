# Supported & Potentially Supported GPUs

`open-iov-rs` admits NVIDIA GPUs strictly by matching **both** the PCI Vendor/Device ID and the live hardware silicon identity registers (`NV_PMC_BOOT_0` and `NV_PMC_BOOT_42`), failing closed before unbinding drivers, resizing BARs, or loading firmware on any mismatch or unsupported architecture.

Because NVIDIA's `570.144` GSP firmware is shared at the **silicon family** level (`nvidia/tu102/gsp/*-570.144.bin` across Turing `TU10x`, `nvidia/tu116/gsp/*-570.144.bin` across Turing `TU11x`, `nvidia/ga102/gsp/*-570.144.bin` across Ampere `GA10x`, `nvidia/ad102/gsp/*-570.144.bin` across Ada Lovelace `AD10x`, and `nvidia/gb202/gsp/*-570.144.bin` across Blackwell `GB202`/`GB203`/`GB205`), `open-iov-rs` admits the full official NVIDIA `570.144` `TU10x`/`TU11x`, `GA10x`, `AD10x`, and `GB20x` families (231 discrete PCI IDs) plus the DGX Spark `GB20B` SoC (`0x2e12`).

> [!IMPORTANT]
> Only the **4 Verified GPUs** below have been tested end-to-end on physical hardware by the maintainers. All other admitted cards are **Experimental / Untested** — they share the same silicon architecture, GSP firmware, and GMMU format, and are admitted so the community can test them without waiting for per-SKU patches. **Please open a GitHub issue or PR with your test results (whether it worked or not!) so we can update this table.**

---

## Status Legend

| Status | Meaning |
| :--- | :--- |
| **Verified** | Tested end-to-end on real hardware: host GSP-RM boot, VFIO-mdev slice creation, Linux/Windows guest driver init, CUDA/Vulkan/OpenGL workloads, and clean teardown (`WPR2_HI=0x00000000`). |
| **Experimental (Untested)** | Admitted in `hw/src/chip.rs` (`pci_expected_chip`) with family firmware (`570.144`), host-derived guest PCI/BAR0 identity, and dynamic mdev VRAM sizing — awaiting real-hardware community verification. |
| **Not Supported (Fail-Closed)** | Intentionally rejected before driver unbind or MMIO access (different architecture, different GMMU/boot protocol, or firmware newer than `570.144`). |

---

## 1. Verified on Real Hardware

| GPU | PCI ID | Silicon Die (`BOOT_42`) | VRAM / Memory Model | Firmware | Linux Guest | Windows Guest | Multi-VM Tested |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 2080 SUPER Max-Q** | `10de:1ed3` | `TU104` (`0x164`) | 8 GiB Discrete (`pci-1g/2g/4g`, legacy 256 MiB BAR1 -> `3 × 64 MiB` EPT) | `tu102` `570.144` | `570.144` (CUDA `sm_75`, 15/15 BAT + 50× stress + concurrent + 16 MiB DMA) | Untested | Single-VM verified (up to 3 slices) |
| **GeForce RTX 3090** | `10de:2204` | `GA102` (`0x172`) | 24 GiB Discrete (`pci-1g/2g/4g/8g`, 8 GiB ReBAR EPT BAR1) | `ga102` `570.144` | `570.144` (CUDA `sm_86`, Vulkan 1.4, OpenGL 4.6, NVENC 13.0) | `572.83` WDDM (D3D11 + CUDA) | Up to 16 VMs, dual-OS |
| **GeForce RTX 5090** | `10de:2b85` | `GB202` (`0x1b2`) | 32 GiB Discrete (`pci-1g/2g/4g/8g`, 8 GiB ReBAR EPT BAR1) | `gb202` `570.144` | `570.144` (CUDA `sm_120`, Vulkan 1.4, OpenGL 4.6) | `572.83` WDDM (`nvidia-smi` + D3D/CUDA) | Linux + Windows dual-OS |
| **NVIDIA DGX Spark (GB10)** | `10de:2e12` | `GB20B` (`0x1bb`) | Unified `0FB` Sysmem (`aarch64`, SMMUv3 + `virtio-iommu-pci`) | `gb20b` `580.178.04` | `580.178.04` (CUDA `sm_121`, Vulkan `1.4.312`, OpenGL 4.6) | Blocked on R580/R616+ ABI mismatch | 9 concurrent ARM64 VMs |

---

## 2. Admitted / Experimental — Turing `TU10x` / `TU11x` Family (`570.144`)

All Turing `TU10x` (`TU102`/`TU104`/`TU106`) cards use `nvidia/tu102/gsp/*-570.144.bin` (with `.fwsignature_tu10x`), and `TU11x` (`TU116`/`TU117`) cards use `nvidia/tu116/gsp/*-570.144.bin` (with `.fwsignature_tu11x`). Turing boots via pure-Rust VBIOS FWSEC V2 parsing and AES-128 SEC2 Booter-Load/Unload over direct Falcon PIO (no HS DMA / BROM required), runs 5-level GMMU v2 with legacy 256 MiB BAR1 (`3 × 64 MiB` EPT slots) or native ReBAR where supported, and enforces the Turing `NV_PTOP_DEVICE_INFO` engine runlist policy (`GR=0`, `NVDEC=1/6/7`, `NVENC=2/4`, async `CE=8..10`; `SEC2=3` and `NVJPG=5` unconditionally denied).

### `TU102` (`0x162`) — 8 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:1e02` | TITAN RTX (24 GB) | Desktop | Experimental (Untested) |
| `10de:1e04` | GeForce RTX 2080 Ti (11 GB) | Desktop | Experimental (Untested) |
| `10de:1e07` | GeForce RTX 2080 Ti Rev. A (11 GB) | Desktop | Experimental (Untested) |
| `10de:1e09` | CMP 50HX | Mining / Compute | Experimental (Untested) |
| `10de:1e30` | Quadro RTX 8000 / RTX 6000 | Workstation | Experimental (Untested) |
| `10de:1e36` | Quadro RTX 6000 | Workstation | Experimental (Untested) |
| `10de:1e37` | Tesla T10 | Server / Data Center | Experimental (Untested) |
| `10de:1e78` | Quadro RTX 8000 / 6000 Passive | Server / Workstation | Experimental (Untested) |

### `TU104` (`0x164`) — 19 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:1ed3` | GeForce RTX 2080 SUPER Max-Q | Mobile | **Verified** |
| `10de:1e81` | GeForce RTX 2080 SUPER | Desktop | Experimental (Untested) |
| `10de:1e82` | GeForce RTX 2080 | Desktop | Experimental (Untested) |
| `10de:1e84` | GeForce RTX 2070 SUPER | Desktop | Experimental (Untested) |
| `10de:1e87` | GeForce RTX 2080 Rev. A | Desktop | Experimental (Untested) |
| `10de:1e89` | GeForce RTX 2060 (TU104) | Desktop | Experimental (Untested) |
| `10de:1e90` | GeForce RTX 2080 Mobile | Mobile | Experimental (Untested) |
| `10de:1e91` | GeForce RTX 2070 SUPER Mobile / Max-Q | Mobile | Experimental (Untested) |
| `10de:1e93` | GeForce RTX 2080 SUPER Mobile / Max-Q | Mobile | Experimental (Untested) |
| `10de:1eb0` | Quadro RTX 5000 (16 GB) | Workstation | Experimental (Untested) |
| `10de:1eb1` | Quadro RTX 4000 (8 GB) | Workstation | Experimental (Untested) |
| `10de:1eb5` | Quadro RTX 5000 Mobile / Max-Q | Mobile Workstation | Experimental (Untested) |
| `10de:1eb6` | Quadro RTX 4000 Mobile / Max-Q | Mobile Workstation | Experimental (Untested) |
| `10de:1eb8` | Tesla T4 (16 GB) | Server / Data Center | Experimental (Untested) |
| `10de:1ec2` | GeForce RTX 2070 SUPER | Desktop | Experimental (Untested) |
| `10de:1ec7` | GeForce RTX 2070 SUPER | Desktop | Experimental (Untested) |
| `10de:1ed0` | GeForce RTX 2080 Mobile | Mobile | Experimental (Untested) |
| `10de:1ed1` | GeForce RTX 2070 SUPER Mobile / Max-Q | Mobile | Experimental (Untested) |
| `10de:1ef5` | Quadro RTX 5000 Mobile | Mobile Workstation | Experimental (Untested) |

### `TU106` (`0x166`) — 20 PCI IDs

`10de:1f02`, `10de:1f03`, `10de:1f06`, `10de:1f07`, `10de:1f08`, `10de:1f0a`, `10de:1f0b`, `10de:1f10`, `10de:1f11`, `10de:1f12`, `10de:1f14`, `10de:1f15`, `10de:1f36`, `10de:1f42`, `10de:1f47`, `10de:1f50`, `10de:1f51`, `10de:1f54`, `10de:1f55`, `10de:1f76` (RTX 2070 / 2060 SUPER / 2060 / 2060 12GB, CMP 40HX, RTX 2070/2060 Mobile & Max-Q, Quadro RTX 3000 Mobile — all Experimental / Untested).

### `TU116` (`0x168`) — 9 PCI IDs

`10de:2182`, `10de:2184`, `10de:2187`, `10de:2188`, `10de:2189`, `10de:2191`, `10de:2192`, `10de:21c4`, `10de:21d1` (GTX 1660 Ti / 1660 SUPER / 1660 / 1650 SUPER / 1650 TU116, CMP 30HX, GTX 1660 Ti / 1650 Ti Mobile — all Experimental / Untested; uses `nvidia/tu116/gsp/*-570.144.bin`).

### `TU117` (`0x167`) — 26 PCI IDs

`10de:1f82`, `10de:1f83`, `10de:1f91`, `10de:1f95`, `10de:1f96`, `10de:1f97`, `10de:1f98`, `10de:1f99`, `10de:1f9c`, `10de:1f9d`, `10de:1f9f`, `10de:1fa0`, `10de:1fb0`, `10de:1fb1`, `10de:1fb2`, `10de:1fb6`, `10de:1fb7`, `10de:1fb8`, `10de:1fb9`, `10de:1fba`, `10de:1fbb`, `10de:1fbc`, `10de:1fdd`, `10de:1ff0`, `10de:1ff2`, `10de:1ff9` (GTX 1650 / 1630, GTX 1650 Ti / MX550 / MX450 Mobile, T1000 / T600 / T400 / T2000 / T1200 / T550 / T500 — all Experimental / Untested; uses `nvidia/tu116/gsp/*-570.144.bin`).

---

## 3. Admitted / Experimental — Ampere `GA10x` Family (`570.144`)

All Ampere `GA10x` cards below use the `nvidia/ga102/gsp/*-570.144.bin` firmware set (`gsp`, `bootloader`, `booter_load`, `booter_unload`), Booter-Load HS boot, and 5-level GMMU v2. Mdev slice counts (`pci-1g` / `pci-2g` / `pci-4g` / `pci-8g`) are computed dynamically from the card's usable VRAM (for example, a 4 GiB card exposes `pci-1g` ×3 and `pci-2g` ×1; a 12 GiB card exposes up to `pci-8g` ×1).

> [!NOTE]
> **Laptop / Mobile GPUs (`3D controller [0302]`):** Mobile `GA10xM` / `AD10xM` / `GB20xM` GPUs are admitted below, but laptops frequently involve ACPI Optimus power management (`D3cold`), muxless PCIe topologies, or non-standard VBIOS/FWSEC behavior. If you test on a laptop, please report your `lspci -nn`, `uname -r`, and `dmesg | grep vgpu_rs`.

### `GA102` (`0x172`) — 16 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2204` | GeForce RTX 3090 | Desktop | **Verified** |
| `10de:2203` | GeForce RTX 3090 Ti | Desktop | Experimental (Untested) |
| `10de:2206` | GeForce RTX 3080 (10 GB) | Desktop | Experimental (Untested) |
| `10de:2207` | GeForce RTX 3070 Ti (GA102) | Desktop | Experimental (Untested) |
| `10de:2208` | GeForce RTX 3080 Ti | Desktop | Experimental (Untested) |
| `10de:220a` | GeForce RTX 3080 (12 GB) | Desktop | Experimental (Untested) |
| `10de:220d` | CMP 90HX | Mining / Compute | Experimental (Untested) |
| `10de:2216` | GeForce RTX 3080 LHR | Desktop | Experimental (Untested) |
| `10de:2230` | RTX A6000 (48 GB) | Workstation | Experimental (Untested) |
| `10de:2231` | RTX A5000 (24 GB) | Workstation | Experimental (Untested) |
| `10de:2232` | RTX A4500 (20 GB) | Workstation | Experimental (Untested) |
| `10de:2233` | RTX A5500 (24 GB) | Workstation | Experimental (Untested) |
| `10de:2235` | NVIDIA A40 (48 GB) | Server / Data Center | Experimental (Untested) |
| `10de:2236` | NVIDIA A10 (24 GB) | Server / Data Center | Experimental (Untested) |
| `10de:2237` | NVIDIA A10G (24 GB) | Server / Data Center | Experimental (Untested) |
| `10de:2238` | NVIDIA A10M | Server / Data Center | Experimental (Untested) |

### `GA103` (`0x173`) — 4 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2414` | GeForce RTX 3060 Ti (GA103) | Desktop | Experimental (Untested) |
| `10de:2420` | GeForce RTX 3080 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2438` | RTX A5500 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:2460` | GeForce RTX 3080 Ti Laptop GPU | Mobile | Experimental (Untested) |

### `GA104` (`0x174`) — 24 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2482` | GeForce RTX 3070 Ti | Desktop | Experimental (Untested) |
| `10de:2484` | GeForce RTX 3070 | Desktop | Experimental (Untested) |
| `10de:2486` | GeForce RTX 3060 Ti | Desktop | Experimental (Untested) |
| `10de:2487` | GeForce RTX 3060 (GA104) | Desktop | Experimental (Untested) |
| `10de:2488` | GeForce RTX 3070 LHR | Desktop | Experimental (Untested) |
| `10de:2489` | GeForce RTX 3060 Ti LHR | Desktop | Experimental (Untested) |
| `10de:248a` | CMP 70HX | Mining / Compute | Experimental (Untested) |
| `10de:249c` | GeForce RTX 3080 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:249d` | GeForce RTX 3070 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:24a0` | GeForce RTX 3070 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:24b0` | RTX A4000 (16 GB) | Workstation | Experimental (Untested) |
| `10de:24b1` | RTX A4000H | Workstation | Experimental (Untested) |
| `10de:24b6` | RTX A5000 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:24b7` | RTX A4000 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:24b8` | RTX A3000 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:24b9` | RTX A3000 12GB Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:24ba` | RTX A4500 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:24bb` | RTX A3000 12GB Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:24c7` | GeForce RTX 3060 (8 GB) | Desktop | Experimental (Untested) |
| `10de:24c9` | GeForce RTX 3060 Ti GDDR6X | Desktop | Experimental (Untested) |
| `10de:24dc` | GeForce RTX 3080 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:24dd` | GeForce RTX 3070 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:24e0` | GeForce RTX 3070 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:24fa` | RTX A4500 Embedded GPU | Embedded | Experimental (Untested) |

### `GA106` (`0x176`) — 12 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2503` | GeForce RTX 3060 (12 GB) | Desktop | Experimental (Untested) |
| `10de:2504` | GeForce RTX 3060 LHR (12 GB) | Desktop | Experimental (Untested) |
| `10de:2507` | GeForce RTX 3050 (8 GB) | Desktop | Experimental (Untested) |
| `10de:2508` | GeForce RTX 3050 OEM | Desktop | Experimental (Untested) |
| `10de:2520` | GeForce RTX 3060 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2521` | GeForce RTX 3060 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2523` | GeForce RTX 3050 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2531` | RTX A2000 (6 GB) | Workstation | Experimental (Untested) |
| `10de:2544` | GeForce RTX 3060 | Desktop | Experimental (Untested) |
| `10de:2560` | GeForce RTX 3060 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2563` | GeForce RTX 3050 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2571` | RTX A2000 12GB | Workstation | Experimental (Untested) |

### `GA107` (`0x177`) — 29 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2582` | GeForce RTX 3050 (8 GB) | Desktop | Experimental (Untested) |
| `10de:2584` | GeForce RTX 3050 (6 GB) | Desktop | Experimental (Untested) |
| `10de:25a0` | GeForce RTX 3050 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25a2` | GeForce RTX 3050 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25a5` | GeForce RTX 3050 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25a6` | GeForce MX570 | Mobile | Experimental (Untested) |
| `10de:25a7` | GeForce RTX 2050 / MX570 | Mobile | Experimental (Untested) |
| `10de:25a9` | GeForce RTX 2050 | Mobile | Experimental (Untested) |
| `10de:25aa` | GeForce MX570 A | Mobile | Experimental (Untested) |
| `10de:25ab` | GeForce RTX 3050 4GB Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25ac` | GeForce RTX 3050 6GB Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25ad` | GeForce RTX 2050 | Mobile | Experimental (Untested) |
| `10de:25b0` | RTX A1000 (8 GB) | Workstation | Experimental (Untested) |
| `10de:25b2` | RTX A400 (4 GB) | Workstation | Experimental (Untested) |
| `10de:25b6` | NVIDIA A2 / A16 | Server / Data Center | Experimental (Untested) |
| `10de:25b8` | RTX A2000 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:25b9` | RTX A1000 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:25ba` | RTX A2000 8GB Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:25bb` | RTX A500 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:25bc` | RTX A1000 6GB Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:25bd` | RTX A500 Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:25e0` | GeForce RTX 3050 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25e2` | GeForce RTX 3050 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25e5` | GeForce RTX 3050 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25ec` | GeForce RTX 3050 6GB Laptop GPU | Mobile | Experimental (Untested) |
| `10de:25ed` | GeForce RTX 2050 | Mobile | Experimental (Untested) |
| `10de:25f9` | RTX A1000 Embedded GPU | Embedded | Experimental (Untested) |
| `10de:25fa` | RTX A2000 Embedded GPU | Embedded | Experimental (Untested) |
| `10de:25fb` | RTX A500 Embedded GPU | Embedded | Experimental (Untested) |

---

## 4. Admitted / Experimental — Ada Lovelace `AD10x` Family (`570.144`)

All Ada Lovelace `AD10x` cards below use the `nvidia/ad102/gsp/*-570.144.bin` firmware set (`gsp` with `.fwsignature_ad10x`, `bootloader`, `booter_load`, `booter_unload`), FWSEC-FRTS + SEC2 Booter-Load HS boot, Ada engine classes (`ADA_A` / `ADA_COMPUTE_A` / `NVC9B0` / `NVC9B7` / `NVC9D1` / `NVC9FA`), and 5-level GMMU v2.

> [!IMPORTANT]
> **No physical RTX 40-series card has been tested by the maintainers yet.** Ada `AD10x` is admitted experimentally so community testers can try it directly and report `dmesg | grep vgpu_rs` (including the `AD10x diag BSI_SECURE_SCRATCH_15` line logged on clean-board probe).

### `AD102` (`0x192`) — 9 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2684` | GeForce RTX 4090 (24 GB) | Desktop | Experimental (Untested) |
| `10de:2685` | GeForce RTX 4090 D (24 GB) | Desktop | Experimental (Untested) |
| `10de:2689` | GeForce RTX 4070 Ti SUPER (AD102) | Desktop | Experimental (Untested) |
| `10de:26b1` | RTX 6000 Ada Generation (48 GB) | Workstation | Experimental (Untested) |
| `10de:26b2` | RTX 5000 Ada Generation (32 GB) | Workstation | Experimental (Untested) |
| `10de:26b3` | RTX 5880 Ada Generation (48 GB) | Workstation | Experimental (Untested) |
| `10de:26b5` | NVIDIA L40 (48 GB) | Server / Data Center | Experimental (Untested) |
| `10de:26b9` | NVIDIA L40S (48 GB) | Server / Data Center | Experimental (Untested) |
| `10de:26ba` | NVIDIA L20 (48 GB) | Server / Data Center | Experimental (Untested) |

### `AD103` (`0x193`) — 8 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2702` | GeForce RTX 4080 SUPER (16 GB) | Desktop | Experimental (Untested) |
| `10de:2704` | GeForce RTX 4080 (16 GB) | Desktop | Experimental (Untested) |
| `10de:2705` | GeForce RTX 4070 Ti SUPER (16 GB) | Desktop | Experimental (Untested) |
| `10de:2709` | GeForce RTX 4070 (AD103) | Desktop | Experimental (Untested) |
| `10de:2717` | GeForce RTX 4090 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2730` | RTX 5000 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:2757` | GeForce RTX 4090 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2770` | RTX 5000 Ada Generation Embedded GPU | Embedded | Experimental (Untested) |

### `AD104` (`0x194`) — 14 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2782` | GeForce RTX 4070 Ti (12 GB) | Desktop | Experimental (Untested) |
| `10de:2783` | GeForce RTX 4070 SUPER (12 GB) | Desktop | Experimental (Untested) |
| `10de:2786` | GeForce RTX 4070 (12 GB) | Desktop | Experimental (Untested) |
| `10de:2788` | GeForce RTX 4060 Ti (AD104) | Desktop | Experimental (Untested) |
| `10de:27a0` | GeForce RTX 4080 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:27b0` | RTX 4000 SFF Ada Generation (20 GB) | Workstation | Experimental (Untested) |
| `10de:27b1` | RTX 4500 Ada Generation (24 GB) | Workstation | Experimental (Untested) |
| `10de:27b2` | RTX 4000 Ada Generation (20 GB) | Workstation | Experimental (Untested) |
| `10de:27b6` | NVIDIA L2 (24 GB) | Server / Data Center | Experimental (Untested) |
| `10de:27b8` | NVIDIA L4 (24 GB) | Server / Data Center | Experimental (Untested) |
| `10de:27ba` | RTX 4000 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:27bb` | RTX 3500 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:27e0` | GeForce RTX 4080 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:27fb` | RTX 3500 Ada Generation Embedded GPU | Embedded | Experimental (Untested) |

### `AD106` (`0x196`) — 7 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2803` | GeForce RTX 4060 Ti (8 GB) | Desktop | Experimental (Untested) |
| `10de:2805` | GeForce RTX 4060 Ti (16 GB) | Desktop | Experimental (Untested) |
| `10de:2808` | GeForce RTX 4060 (AD106) | Desktop | Experimental (Untested) |
| `10de:2820` | GeForce RTX 4070 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2822` | GeForce RTX 3050 A Laptop GPU (AD106M) | Mobile | Experimental (Untested) |
| `10de:2838` | RTX 3000 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:2860` | GeForce RTX 4070 Laptop GPU | Mobile | Experimental (Untested) |

### `AD107` (`0x197`) — 13 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2882` | GeForce RTX 4060 (8 GB) | Desktop | Experimental (Untested) |
| `10de:28a0` | GeForce RTX 4060 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:28a1` | GeForce RTX 4050 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:28a3` | GeForce RTX 3050 A Laptop GPU (AD107M) | Mobile | Experimental (Untested) |
| `10de:28b0` | RTX 2000 / 2000E Ada Generation (16 GB) | Workstation | Experimental (Untested) |
| `10de:28b8` | RTX 2000 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:28b9` | RTX 1000 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:28ba` | RTX 500 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:28bb` | RTX 500 Ada Generation Laptop GPU | Mobile Workstation | Experimental (Untested) |
| `10de:28e0` | GeForce RTX 4060 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:28e1` | GeForce RTX 4050 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:28e3` | GeForce RTX 3050 A Laptop GPU (AD107M) | Mobile | Experimental (Untested) |
| `10de:28f8` | RTX 2000 Ada Generation Embedded GPU | Embedded | Experimental (Untested) |

---

## 5. Admitted / Experimental — Blackwell `GB20x` Family (`570.144`)

All discrete Blackwell `GB20x` cards below use the `nvidia/gb202/gsp/*-570.144.bin` firmware set (`gsp`, `bootloader`, `fmc`), FSP Chain-of-Trust boot, and 6-level GMMU v3.

### `GB202` (`0x1b2`) — 4 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2b85` | GeForce RTX 5090 (32 GB) | Desktop | **Verified** |
| `10de:2b87` | GeForce RTX 5090 D (32 GB) | Desktop | Experimental (Untested) |
| `10de:2bb1` | RTX PRO 6000 Blackwell Workstation Edition (96 GB) | Workstation | Experimental (Untested) |
| `10de:2bb4` | RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB) | Workstation | Experimental (Untested) |

### `GB203` (`0x1b3`) — 6 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2c02` | GeForce RTX 5080 (16 GB) | Desktop | Experimental (Untested) |
| `10de:2c05` | GeForce RTX 5070 Ti (16 GB) | Desktop | Experimental (Untested) |
| `10de:2c18` | GeForce RTX 5090 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2c19` | GeForce RTX 5080 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2c58` | GeForce RTX 5090 Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2c59` | GeForce RTX 5080 Laptop GPU | Mobile | Experimental (Untested) |

### `GB205` (`0x1b5`) — 3 PCI IDs

| PCI ID | Model | Form Factor | Status |
| :---: | :--- | :---: | :---: |
| `10de:2f04` | GeForce RTX 5070 (12 GB) | Desktop | Experimental (Untested) |
| `10de:2f18` | GeForce RTX 5070 Ti Laptop GPU | Mobile | Experimental (Untested) |
| `10de:2f58` | GeForce RTX 5070 Ti Laptop GPU | Mobile | Experimental (Untested) |

---

## 6. Not Currently Supported (Fail-Closed)

The following GPU families are **intentionally rejected** at PCI probe time (`-EOPNOTSUPP`) before driver unbind, BAR resize, or MMIO writes:

| Family / Generation | Example Cards | Reason |
| :--- | :--- | :--- |
| **Pre-Turing (Pascal / Volta / Maxwell)** | GTX 10xx, TITAN V | No GSP-RM support. |
| **Blackwell `GB206` / `GB207`** | RTX 5060 Ti, RTX 5060, RTX 5050 | Not supported by NVIDIA `570.144` GSP firmware (requires newer R575+ firmware ABI). |
| **Data Center Compute (`GA100`, `GH100`, `GB100`/`GB102`)** | A100, H100, H200, B200 | Different hardware architecture / MIG / Hopper-Blackwell datacenter boot path. |

---

## 7. How to Test Your GPU & Submit a Report

1. Confirm host prerequisites: Linux kernel `>= 6.13` and `570.144` GSP firmware installed under `/lib/firmware/nvidia/tu102/gsp/` (for `TU10x`), `/lib/firmware/nvidia/tu116/gsp/` (for `TU11x`), `/lib/firmware/nvidia/ga102/gsp/` (for `GA10x`), `/lib/firmware/nvidia/ad102/gsp/` (for `AD10x`), or `/lib/firmware/nvidia/gb202/gsp/` (for `GB20x`).
2. Check your card's PCI ID and firmware:
   ```bash
   lspci -nn | grep -i nvidia
   uname -r
   ls -la /lib/firmware/nvidia/{tu102,tu116,ga102,ad102,gb202}/gsp/*570.144*
   ```
3. Build, load, create a slice, test a guest (`570.144` Linux or `572.83` Windows), and unload cleanly using [`scripts/vgpu-rs-ctl.sh`](../scripts/vgpu-rs-ctl.sh):
   ```bash
   ./scripts/vgpu-rs-ctl.sh build
   sudo ./scripts/vgpu-rs-ctl.sh load <BDF>
   sudo ./scripts/vgpu-rs-ctl.sh create <BDF> 2g
   sudo ./scripts/vgpu-rs-ctl.sh status <BDF>
   sudo ./scripts/vgpu-rs-ctl.sh unload <BDF> --force
   ```
4. Open an issue or PR updating this table with:
   - Exact card model & `lspci -nn` line
   - Host kernel (`uname -r`) and whether ReBAR was active
   - `dmesg | grep vgpu_rs` output (boot, mdev creation, guest run, and teardown)
   - Guest OS + NVIDIA driver version tested (`nvidia-smi`, CUDA/Vulkan/OpenGL results)
