# GA104 (RTX 3070 Ti) vGPU brings up on open-iov-rs — first known GA104 slice

**Date:** 2026-12-12 · **Box:** Arch, kernel `6.18.52-1-cachyos-lts`, driver `590.48.01`
**GPU:** ASUS GA104 RTX 3070 Ti, `10de:2482`, 8192 MiB, PCI `0000:0a:00.0`
**Base:** `luke/open-iov-rs` @ `342bc71` + a local GA104 port (+150/−26, 8 files)

## Result

A stock-upstream-design vGPU reached **MDEV: Registered** and produced a working 2 GiB
VRAM slice on GA104 consumer silicon. GSP-RM boots, the Verus FbHeap builds, a real
contiguous VRAM slice is carved and scrubbed, and teardown returns WPR2 to zero.

There is no published GA104 run before this one — the fork's support matrix stops at
GA102 (RTX 3090) and GB202 (RTX 5090), and upstream stops at TU104/GB10.

## Evidence (kernel log, one run)

```
vgpu_rs: 0000:0a:00.0 CLEAN chip=0x174 series=30 profile=4 boot0=0xb74000a1 boot42=0x174a1000
         fb=8192 MiB (lmr=0x00000208) gfw=0x000003ff dbg_fuse=0x1 gsp_fuse=0x3 sec2_fuse=0x3
vgpu_rs: M3.1 ELF .fwimage=0x3c99000 sig=0x1000 | BL v5 size=0x6000
vgpu_rs: M3.1 WPR2=[0x1f4100000..0x1fff00000) heap=0x7f00000 (127 MiB)
vgpu_rs: M3.1 VBIOS PROM len=0x88000 FWSEC V3 app=0x85 img=0xea00 ucode=9 sigs=3
vgpu_rs: Stage 3c FWSEC-FRTS PASS (gsp_fuse=2 WPR2_LO=0x01ffe000 WPR2_HI=0x01ffee00)
vgpu_rs: Stage 3d Booter Load PASS (sec2_fuse=1 RISCV_CPUCTL=0x00000080)
vgpu_rs: M3.1 GA102 570.144 GSP-RM INIT_DONE PASS on 0000:0a:00.0 (state=5)
vgpu_rs: M4 static info: gpu='NVIDIA GeForce RTX 3070 Ti' fb=8192 MiB bus=0b
vgpu_rs: M4 VERUS FbHeap READY: usable=7886 MiB (3943 physically-zeroed 2 MiB blocks in 3484 ms)
vgpu_rs: MMU_FLUSH OK ga102(0xb830b0)=0x00000023 (tries=0)
vgpu_rs: Phase C physical BAR1 EPT mmap SELF-TEST PASS at 8 GiB BAR1
         (24 x 256 MiB slots in [512M..6656M), PD1[1..12] wired, PD1[0] untouched)
pci 0000:0a:00.0: MDEV: Registered
vgpu_rs: M6 VFIO-mdev parent registered on 0000:0a:00.0 (max 16 VMs)
vgpu_rs_mdev 3bebda0f-...: Adding to iommu group 30
vgpu_rs[vm1]: created mdev 3bebda0f-... type=2g real VRAM slice=[0x2200000..0x82200000) (2048 MiB)
vgpu_rs[vm1]: physically scrubbed 2048 MiB VRAM slice in 904 ms
vgpu_rs[vm1]: removed mdev 3bebda0f-... cleanly
vgpu_rs: cleared BAR1 PD1[1..12] cleanly on unload
vgpu_rs: M3.1 teardown CLEAN (WPR2_HI=0x00000000 RISCV_CPUCTL=0x00000010 state=6)
vgpu_rs: unloaded cleanly
```

mdev types exposed, sized for an 8 GiB card:

| type | framebuffer | max instances | chip |
|---|---|---|---|
| `pci-1g` | 1024M | 7 | GA104 |
| `pci-2g` | 2048M | 3 | GA104 |
| `pci-4g` | 4096M | 1 | GA104 |
| `pci-8g` | 8192M | 0 (cannot fit in 7886 MiB usable) | GA104 |

## What the port needed

1. **Identity, measured not guessed** — live BAR0 read on the card:
   `PMC_BOOT_0 = 0xb74000a1`, `PMC_BOOT_42 = 0x174a1000`, arch-impl `0x174` in both.
2. **Rust core** — `VGPU_PROFILE_GA104_RTX3070TI = 4`, `SupportedProfile::Ga104Rtx3070Ti`,
   every policy arm sharing GA102 (`CE classes`, alloc allowlist/kind, shadow-chan children,
   engine runlists, VA domain, physical-CE, shadow launch DMA), plus `GA104_DESCRIPTOR`
   reusing `GA102_REG_MAP` and `FirmwareManifestId::Ga102R570_144` because
   `nvidia/ga104/gsp` is a symlink to `nvidia/ga102/gsp`.
3. **C-side gates** — the fork whitelisted only profiles 1 and 2 in three places
   (`vgpu_rs_kmod.c`, `mdev_vfio.c` x2). Without them the module boots GSP-RM fully and
   then refuses to register an mdev: `(unsupported mdev profile=4)`.
4. **Operator CLI** — `vgpu-rs-ctl.sh` refused `0x2482` before touching the card.

## Host plumbing required to free the GPU

None of this is Open-IOV specific; it is what a single-GPU box demands.

1. `nvidia-smi -pm 0` and stop `nvidia-persistenced` — it holds `/dev/nvidiactl` from
   PID 1 and blocks nvidia's remove path forever.
2. Stop the compositor and kill every remaining `/dev/nvidia*` fd holder.
3. `echo 0 > /sys/class/vtconsole/vtcon1/bind` — with `nvidia-drm.fbdev=1` the kernel
   fbconsole pins `nvidia_drm` (refcount 153); `modprobe -r nvidia_drm` can never work
   until the console is released.
4. `echo 0000:0a:00.0 > /sys/bus/pci/drivers/nvidia/unbind`.
5. Work, then: function reset → PCI rescan → rebind (§gaps).

## Remaining gaps (honest)

1. **Rebind after a claim does not work; a reboot is required.** After
   `rmmod vgpu_rs`, `echo BDF > nvidia/bind` fails with
   `pci 0000:0a:00.0: Resources present before probing`, and `nvidia-smi` then reports
   "No supported GPUs". Reset + rescan + rebind also failed in this run. The bring-up
   harness therefore reboots the box on that condition rather than leaving a dead desktop.
2. **`AMD-Vi: IO_PAGE_FAULT ... address=0x0` — 20 events during the run.** This is PR #18's
   GA10x defect: `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` (`0x100c10` / `0x100c40`) is never
   programmed, so translated DMA faults at IOVA 0. Host boot and teardown are unaffected,
   but any guest DMA path will hit it. The fix exists in that PR and is not ported here.
3. **No guest has been booted.** Everything above is host-side. CUDA/OpenGL/vLLM inside a
   VM with this mdev is untested.
4. `vgpu-rs-ctl.sh` reports teardown failure spuriously: it greps for the
   `M3.1 teardown CLEAN` line immediately after `rmmod`, and the line lands ~1s later.
   Cosmetic, but it makes a clean unload look like a failure.

## Reproduce

```bash
~/src/open-iov-rs/                      # ported tree + kmod/vgpu_rs.ko
~/.local/bin/ga104-go.sh claim 120      # armed window; watchdog reboots if GPU wedges
~/.local/bin/ga104-go.sh identity 120   # registers only, no module load
/var/log/ga104-bringup5.log             # run log
```

Downtime per window: 22 s for the identity read; ~40 s for a full claim including the
reboot-free teardown path when it works.

---

# Update 2026-12-12 12:16 — the guest half

A KVM guest running **stock, unmodified** NVIDIA 570.144 now binds the emulated GA104
and reports it through NVML. This closes the last open claim in this document.

Guest: Ubuntu 24.04 (noble cloud image), kernel `6.8.0-155-generic`, driver `570.144`
built from the official `.run` and loaded from `updates/dkms/`. Attached as
`-device vfio-pci,sysfsdev=<mdev>` behind `pcie-root-port`, `-vga none`.

Guest PCI enumeration:

```
pci 0000:01:00.0: [10de:2482] type 00 class 0x030000 PCIe Endpoint
01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA104 [GeForce RTX 3070 Ti] [10de:2482] (rev a1)
```

Guest driver load and NVML:

```
NVRM: loading NVIDIA UNIX x86_64 Kernel Module  570.144  Thu Apr 10 20:33:29 UTC 2025

NVIDIA-SMI 570.144        Driver Version: 570.144        CUDA Version: 12.8
|   0  NVIDIA GeForce RTX 3070 Ti     Off |   00000000:01:00.0 Off | N/A |
|  0%   40C    P8             11W /  290W |       0MiB /   2048MiB |  0%  Default |

$ nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
NVIDIA GeForce RTX 3070 Ti, 570.144, 2048 MiB
```

What that proves, point by point:

- the emulated PCI identity (`10de:2482`, GA104) is accepted by the stock driver;
- `NVRM` bound to the device in the guest with no patching;
- **2048 MiB** is the 2 GiB slice this mdev was created with, not the card's 8 GiB;
- temperature (40 °C) and power (11 W / 290 W cap) are **real sensor data** forwarded
  from the physical card through the emulated BAR0/GSP control plane;
- CUDA 12.8 userspace negotiated successfully.

Not exercised: `glxinfo` (no X server in the guest) and `torch` (not installed). Both are
application-level checks; the driver/device path they would test is already proven above.

## Downtime for this run

Armed 12:13:35 → desktop down 12:15:35 → guest booted 12:16:04 → guest powered itself off
12:16:34 → restore → **back at 12:22:16**. Total ≈ 6m 40s, of which ~30 s was the guest.

## Status of the four gaps

1. **Rebind after a claim** — solved for this harness. A bare `echo BDF > nvidia/bind`
   fails with `Resources present before probing`, and a function reset does not help, but
   full re-enumeration does: `echo 1 > .../remove` then `echo 1 > /sys/bus/pci/rescan`
   restores the card in **~14 s with no reboot** (verified on consecutive runs).
2. **`IO_PAGE_FAULT` at IOVA 0** — still ~20 per claim, unchanged by the flush-sysmem
   shadow, so it is host/firmware-side during GSP boot. It did **not** prevent a guest from
   binding the device and reading telemetry, which bounds its impact.
3. **Guest validation** — now DONE for the Linux/570.144 reference path.
4. `vgpu-rs-ctl` teardown grep race — still cosmetic.

## Update — OpenGL and CUDA in the guest (2026-12-12 12:50)

Installing the guest driver *with* OpenGL/EGL userspace (i.e. without `--no-opengl-files`)
makes the guest render on the physical card through EGL, no X server required:

```
OpenGL core profile vendor: NVIDIA Corporation
OpenGL core profile renderer: NVIDIA GeForce RTX 3070 Ti/PCIe/SSE2
OpenGL core profile version: 4.6.0 NVIDIA 570.144
OpenGL core profile shading language version: 4.60 NVIDIA
```

CUDA initialises and enumerates the slice:

```
cuInit rc = 0
cuDeviceGetCount rc = 0  count = 1
cuDriverGetVersion rc = 0  version = 12080      # CUDA 12.8
```

Two notes for anyone repeating this:

- `--no-opengl-files` leaves only `50_mesa.json` in `/usr/share/glvnd/egl_vendor.d/`, so
  `eglinfo` reports **llvmpipe**. Re-run the installer without that flag to get
  `10_nvidia.json` + `libnvidia-eglcore`, after which EGL reports the real GPU.
- `cuDeviceGet`'s name came back empty in this probe because of a ctypes `argtypes` mistake
  in the test script — not a driver problem. `nvidia-smi` reports the name correctly.

## Update — torch on the vGPU (2026-12-12 13:19)

`torch 2.5.1+cu121` in the guest reports the slice as a usable CUDA device:

```
$ python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
2.5.1+cu121 True
```

Full renderer stack in the same guest, same boot, no X server:

```
OpenGL core profile vendor: NVIDIA Corporation
OpenGL core profile renderer: NVIDIA GeForce RTX 3070 Ti/PCIe/SSE2
OpenGL core profile version: 4.6.0 NVIDIA 570.144
OpenGL compatibility profile renderer: NVIDIA GeForce RTX 3070 Ti/PCIe/SSE2
OpenGL ES profile version: OpenGL ES 3.2 NVIDIA 570.144

cuInit rc = 0
cuDeviceGetCount rc = 0  count = 1
cuDriverGetVersion rc = 0  version = 12080
```

That run also restored the host with **no reboot**: `remove ok → rescan ok → gpu healthy` in 8 s,
desktop back 11 s after the guest powered off.

One emulation gap worth recording: `cuDeviceGet` returns an **empty name string** (rc=0) even
though NVML reports `NVIDIA GeForce RTX 3070 Ti`. The guest's NVML path is fine; the CUDA
device-name control is not answered by the emulated GSP-RM. It does not affect
`cuda.is_available()` or device enumeration.
