# Windows Guest vGPU Bringup — Empirical Findings (`feat/windows-guest`)

Live hardware bringup of **Windows Server 2022 Evaluation (Desktop Experience)** with **NVIDIA Game Ready / WDDM `572.83` (`nvlddmkm.sys`)** on a real **NVIDIA GeForce RTX 3090 (GA102, firmware `570.144`)** running `open-iov-lab-rs` (`vgpu_rs.ko`, `pci-4g` slice).

---

## 1. Key Discovery: Windows `nvlddmkm.sys` Supports GA102 GSP-RM Out of the Box

Inspecting the official NVIDIA `572.83` Windows DCH driver (`nv_dispi.inf` / `Display.Driver/`):
- Ships **`gsp_ga10x.bin` (`63.5 MB`)** and **`gsp_tu10x.bin` (`28.5 MB`)** alongside `nvlddmkm.sys` (`95.9 MB`).
- `nvlddmkm.sys` contains built-in UTF-16 registry keys **`EnableGpuFirmware`** and **`EnableGpuFirmwareLogs`** plus full GA102 GSP-RM client code (`gsp_ga10x`, `GSP_INIT_DONE`, `RmDisableDisplay`, `DisplayLessPolicy`, `AdapterType`, `TCCSupported`).
- **Default behavior (without `EnableGpuFirmware=1`):** `nvlddmkm.sys` boots in legacy CPU-side RM mode, reads privileged `NV_PFUSE` (`0x00820xxx`) BAR0 registers blocked by the Verus BAR0 allowlist, and bugchecks (`0x0000007e` / `0xc0000005`).
- **With `EnableGpuFirmware=1` (DWORD under the adapter's Display Class key `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\000x`):**
  Windows `nvlddmkm.sys` **cleanly boots full GSP-RM on `vgpu_rs.ko` with zero kernel-module changes and zero BSODs**:
  1. `guest Booter Load` -> `guest queues linked (cmd_mc=63 stat_mc=63 slice=[0x6200000..0x106200000))`
  2. `GSP_INIT_DONE (0x1001)` -> `SET_GUEST_SYSTEM_INFO` -> `GET_GSP_STATIC_INFO` (patched to `4096 MiB`)
  3. **2,343+ GSP RPCs** executed cleanly (`UPDATE_BAR_PDE`, VAS page-table mirroring to `h_pd3`, golden `PROMOTE_CTX` capture/emulation, `BAR1` discovery)
  4. Windows Device Manager & WMI (`Win32_VideoController`) enumerate:
     - `FriendlyName: NVIDIA GeForce RTX 3090`
     - `DriverVersion: 32.0.15.7283`
     - `AdapterRAM: 4293918720` (**4,096 MiB** — exact Verus `FbHeap` `pci-4g` slice)
     - `Status: OK`, `Problem: CM_PROB_NONE` (no Error Code 43 when using `-cpu host,kvm=off,hv_vendor_id=1234567890ab`)

---

## 2. Two Engineering Gaps Required for Full Production Windows WDDM Compute/3D

Empirical `PROF` counters and `WIN_RPC` traces from live Windows Server 2022 boots isolated the exact two remaining Phase C items:

1. **BAR1 Trapped MMIO Throughput (2.1M ops / 30.5 s WDDM init):**
   - Immediately after BAR1 discovery, Windows WDDM `nvlddmkm.sys` writes **16 MiB** (`2,101,248` 8-byte trapped MMIO ops) through BAR1 during `DxgkDdiStartDevice`.
   - Over trapped VFIO `vgpu_vfio_write`, `2,101,248` VM-exits take **30.5 seconds** (`8.16 s` in kernel PRAMIN WC fence + `22.3 s` in KVM/QEMU VM-exit round-trips), tripping Windows WDDM's 30-second start watchdog (`CM_PROB_FAILED_POST_START`) and causing `nvlddmkm.sys` to cleanly unload (`fn=47 UNLOADING_GUEST_DRIVER`).
   - **Why Linux is unaffected:** Linux `nvidia-open` issues ~2,000 BAR1 accesses on init (milliseconds) and uses physical Copy Engine DMA (`25.5–26.4 GB/s`) for bulk VRAM transfers.
   - **Phase C fix:** Expose a slice-scoped `VFIO_REGION_INFO_FLAG_MMAP` BAR1 sub-aperture (EPT direct-mapped to a partitioned physical BAR1 window backed strictly by the VM's Verus `FbHeap` VRAM slice), reducing the 16 MiB WDDM init from `30.5 s` to `< 5 ms` (and also lifting Linux tiny-draw OpenGL toward bare-metal `28,966 FPS`).

2. **WDDM Display Engine & Primary-Adapter Mediation:**
   - Standard consumer GeForce WDDM allocates `0xc670` (`NVC670_DISPLAY`) + `0xc67d` (`NVC67D_CORE_CHANNEL_DMA`), queries display channel/EDID state (`0x50700117`, `0x730404`), and refuses WDDM compute/NVML when QEMU's Bochs VGA (`Microsoft Basic Display Adapter`) is primary display.
   - **Phase C fix:** Either expose a virtual displayless/render-only PCI class (`0x030200` 3D Controller) with TCC/WDDM render-only mode or emulate virtual display/EDID responses on `0x0073`/`0x5070` cleanly per tenant.

---

## 3. Reproduction Script

See [`scripts/win_guest_bringup.sh`](../scripts/win_guest_bringup.sh) for the unattended UEFI OVMF Windows Server 2022 Evaluation + OpenSSH provisioning harness used on `kpg-epyc-01`.
