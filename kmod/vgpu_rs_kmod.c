// SPDX-License-Identifier: MIT
/*
 * vgpu_rs_kmod.c - Thin Linux kernel module wrapper for open-iov-lab-rs.
 *
 * M3.0 hardware probe on RTX 3090 (GA102, firmware 570.144):
 *   1. Power-locks root port + sibling functions + target GPU BEFORE unbind.
 *   2. Claims ONLY the explicitly requested BDF (when hazard_ack=1).
 *   3. Maps BAR0 and calls Rust vgpu_boot_check_clean() BEFORE pci_set_master().
 *   4. Verifies 570.144 firmware blobs and computes GA102 WPR2 layout in Rust.
 *   5. Runs in-kernel Verus-verified FFI self-checks.
 *   6. Unloads cleanly leaving WPR2 down.
 */

#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/firmware.h>
#include <linux/io.h>
#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/pm_runtime.h>

#include "vgpu_rs.h"

static char *bdf = "";
module_param(bdf, charp, 0444);
MODULE_PARM_DESC(bdf, "Target GA102 PCI BDF (e.g. 0000:81:00.0)");

static bool hazard_ack;
module_param(hazard_ack, bool, 0444);
MODULE_PARM_DESC(hazard_ack, "Must be set to 1 to claim physical GPU");

#define REG_LOCAL_MEMORY_RANGE  0x00100ce0u
#define REG_USABLE_FB_SIZE_MB   0x001183a4u
#define REG_GFW_BOOT_PROGRESS   0x00118234u
#define REG_FUSE_GSP_DEBUG_DIS  0x0082074cu
#define REG_GSP_UCODE_FUSE0     0x008241c0u
#define REG_SEC2_UCODE_FUSE0    0x00824140u

struct vgpu_rs_dev {
	struct pci_dev *pdev;
	struct pci_dev *bridge;
	struct pci_dev *sibling;
	void __iomem *bar0;
	struct vgpu_host_boot boot;
	bool region_req;
	bool dev_enabled;
	bool pm_locked;
};

static struct vgpu_rs_dev *g_dev;

static uint32_t kmod_mmio_read32(void *ctx, uint32_t off)
{
	struct vgpu_rs_dev *d = ctx;

	if (!d || !d->bar0 || off >= 0x01000000u || (off & 3u))
		return 0xbadf0000u;
	return ioread32(d->bar0 + off);
}

static void kmod_mmio_write32(void *ctx, uint32_t off, uint32_t val)
{
	struct vgpu_rs_dev *d = ctx;

	if (!d || !d->bar0 || off >= 0x01000000u || (off & 3u))
		return;
	iowrite32(val, d->bar0 + off);
}

static int run_verified_core_selftest(void)
{
	uint64_t slice_base = 0x2000000ULL;  /* 32 MiB */
	uint64_t slice_size = 0x10000000ULL; /* 256 MiB */
	uint64_t gpte_vid = 0x1ULL | ((0x40000ULL >> 12) << 8) | (0x08ULL << 56);
	uint64_t hpte = 0;
	uint8_t changed = 0, unknown = 0, sk;
	struct vgpu_ce_guard guard;
	struct vgpu_ce_hit hit;
	struct vgpu_phys_ce_plan plan;
	struct vgpu_allowlist_decision dec;
	int32_t rc;

	if (vgpu_range_ok(0xFFFFFFFFFFFFFE00ULL, 0x200ULL, 0x200000000ULL))
		return -EINVAL;
	if (!vgpu_slice_ok(slice_base, slice_size))
		return -EINVAL;
	if (!vgpu_window_in_host_va_hole(0x100000000ULL))
		return -EINVAL;

	rc = vgpu_vid_leaf_build(slice_base, slice_size, gpte_vid,
				 VGPU_VOL_FORCE1, &hpte);
	if (rc != VGPU_OK || !vgpu_vid_leaf_in_slice(slice_base, slice_size, hpte))
		return -EFAULT;

	sk = vgpu_sanitize_kind(0x08u, &changed, &unknown);
	if (sk != 0x06u || !changed || unknown)
		return -EINVAL;

	if (vgpu_ce_guard_init(&guard) != VGPU_OK)
		return -EINVAL;
	/* INC(1) subch=0 method=0x300 (LAUNCH_DMA) + SRC_PHYS (1<<12) -> must refuse */
	if (vgpu_ce_guard_step(&guard, 0x200100c0u, &hit) != VGPU_OK)
		return -EINVAL;
	if (vgpu_ce_guard_step(&guard, (1u << 12), &hit) != VGPU_ERR_DENIED ||
	    hit.verdict != VGPU_CE_VERDICT_PHYS_LAUNCH)
		return -EACCES;

	rc = vgpu_phys_ce_plan(slice_base, slice_size, 0x1000ULL, 0x2000ULL,
			       0x1000ULL, &plan);
	if (rc != VGPU_OK || plan.host_src != slice_base + 0x1000ULL ||
	    plan.host_dst != slice_base + 0x2000ULL)
		return -EFAULT;

	rc = vgpu_allowlist_decide(VGPU_POLICY_ENFORCED, VGPU_ALLOW_KIND_RM_CONTROL,
				   0xdeadbeefu, &dec);
	if (rc != VGPU_OK || dec.action != VGPU_ACTION_DENY || !dec.would_deny)
		return -EACCES;

	return 0;
}

static void power_lock_dev(struct pci_dev *p)
{
	if (!p)
		return;
	pci_d3cold_disable(p);
	pm_runtime_get_sync(&p->dev);
	pci_set_power_state(p, PCI_D0);
}

static void power_unlock_dev(struct pci_dev *p)
{
	if (!p)
		return;
	pm_runtime_put_sync(&p->dev);
	pci_d3cold_enable(p);
}

static int parse_bdf(const char *s, int *dom, unsigned int *bus,
		     unsigned int *dev, unsigned int *fn)
{
	if (!s || !s[0])
		return -EINVAL;
	if (sscanf(s, "%x:%x:%x.%x", dom, bus, dev, fn) == 4)
		return 0;
	*dom = 0;
	if (sscanf(s, "%x:%x.%x", bus, dev, fn) == 3)
		return 0;
	return -EINVAL;
}

static int probe_target_gpu(struct vgpu_rs_dev *d)
{
	struct vgpu_mmio_ops mmio = {
		.ctx = d,
		.read32 = kmod_mmio_read32,
		.write32 = kmod_mmio_write32,
	};
	const struct firmware *fw_gsp = NULL, *fw_bl = NULL;
	const struct firmware *fw_load = NULL, *fw_unload = NULL;
	struct vgpu_wpr_layout wpr;
	uint32_t boot0 = 0;
	uint32_t fb_mb, lmr, gfw, dbg, gsp_fuse, sec2_fuse;
	uint64_t fb_bytes;
	int rc;

	rc = pci_enable_device(d->pdev);
	if (rc)
		return rc;
	d->dev_enabled = true;

	rc = dma_set_mask_and_coherent(&d->pdev->dev, DMA_BIT_MASK(64));
	if (rc)
		return rc;

	rc = pci_request_region(d->pdev, 0, "vgpu_rs_bar0");
	if (rc)
		return rc;
	d->region_req = true;

	d->bar0 = pci_ioremap_bar(d->pdev, 0);
	if (!d->bar0)
		return -ENOMEM;

	/* Rule #2: check clean board via Rust FSM BEFORE pci_set_master(). */
	rc = vgpu_boot_init(&d->boot);
	if (rc != VGPU_OK)
		return rc;
	rc = vgpu_boot_check_clean(&d->boot, &mmio, &boot0);
	if (rc != VGPU_OK) {
		pr_err("vgpu_rs: vgpu_boot_check_clean FAILED rc=%d\n", rc);
		return rc;
	}

	/* Rule #5: restore bus mastering after clean-board check. */
	pci_set_master(d->pdev);

	lmr = kmod_mmio_read32(d, REG_LOCAL_MEMORY_RANGE);
	fb_mb = kmod_mmio_read32(d, REG_USABLE_FB_SIZE_MB);
	gfw = kmod_mmio_read32(d, REG_GFW_BOOT_PROGRESS);
	dbg = kmod_mmio_read32(d, REG_FUSE_GSP_DEBUG_DIS);
	gsp_fuse = kmod_mmio_read32(d, REG_GSP_UCODE_FUSE0);
	sec2_fuse = kmod_mmio_read32(d, REG_SEC2_UCODE_FUSE0);
	fb_bytes = (uint64_t)fb_mb << 20;

	pr_info("vgpu_rs: %s CLEAN GA102 boot0=0x%08x fb=%u MiB (lmr=0x%08x) gfw=0x%08x dbg_fuse=0x%x gsp_fuse=0x%x sec2_fuse=0x%x\n",
		pci_name(d->pdev), boot0, fb_mb, lmr, gfw, dbg, gsp_fuse, sec2_fuse);

	rc = request_firmware(&fw_gsp, "nvidia/ga102/gsp/gsp-570.144.bin", &d->pdev->dev);
	if (rc)
		return rc;
	rc = request_firmware(&fw_bl, "nvidia/ga102/gsp/bootloader-570.144.bin", &d->pdev->dev);
	if (rc)
		goto out_fw;
	rc = request_firmware(&fw_load, "nvidia/ga102/gsp/booter_load-570.144.bin", &d->pdev->dev);
	if (rc)
		goto out_fw;
	rc = request_firmware(&fw_unload, "nvidia/ga102/gsp/booter_unload-570.144.bin", &d->pdev->dev);
	if (rc)
		goto out_fw;

	rc = vgpu_boot_wpr_layout(&d->boot, fb_bytes, fw_bl->size, fw_gsp->size, &wpr);
	if (rc != VGPU_OK) {
		pr_err("vgpu_rs: vgpu_boot_wpr_layout failed rc=%d\n", rc);
		goto out_fw;
	}

	pr_info("vgpu_rs: 570.144 fw ok (gsp=%zu bl=%zu load=%zu unload=%zu)\n",
		fw_gsp->size, fw_bl->size, fw_load->size, fw_unload->size);
	pr_info("vgpu_rs: Rust WPR2 layout: wpr=[0x%llx..0x%llx) heap=%llu MiB fw=0x%llx bl=0x%llx frts=0x%llx\n",
		wpr.wpr_start, wpr.wpr_end, wpr.wpr_heap_size >> 20,
		wpr.fwimage_offset, wpr.bootloader_offset, wpr.frts_offset);

	rc = run_verified_core_selftest();
	if (rc) {
		pr_err("vgpu_rs: verified core selftest failed rc=%d\n", rc);
		goto out_fw;
	}

	pr_info("vgpu_rs: M3.0 HARDWARE PROBE PASS on %s (state=%u)\n",
		pci_name(d->pdev), vgpu_boot_state(&d->boot));

out_fw:
	release_firmware(fw_unload);
	release_firmware(fw_load);
	release_firmware(fw_bl);
	release_firmware(fw_gsp);
	return rc;
}

static void cleanup_dev(struct vgpu_rs_dev *d)
{
	if (!d)
		return;
	if (d->bar0)
		iounmap(d->bar0);
	if (d->region_req)
		pci_release_region(d->pdev, 0);
	if (d->dev_enabled)
		pci_disable_device(d->pdev);
	if (d->pm_locked) {
		power_unlock_dev(d->pdev);
		power_unlock_dev(d->sibling);
		power_unlock_dev(d->bridge);
	}
	pci_dev_put(d->sibling);
	pci_dev_put(d->bridge);
	pci_dev_put(d->pdev);
	kfree(d);
}

static int __init vgpu_rs_init(void)
{
	struct vgpu_rs_dev *d;
	int dom = 0, rc;
	unsigned int bus = 0, dev = 0, fn = 0;

	if (!hazard_ack) {
		pr_err("vgpu_rs: refusing load without hazard_ack=1\n");
		return -EPERM;
	}
	rc = parse_bdf(bdf, &dom, &bus, &dev, &fn);
	if (rc) {
		pr_err("vgpu_rs: invalid bdf='%s'\n", bdf);
		return rc;
	}

	d = kzalloc(sizeof(*d), GFP_KERNEL);
	if (!d)
		return -ENOMEM;

	d->pdev = pci_get_domain_bus_and_slot(dom, bus, PCI_DEVFN(dev, fn));
	if (!d->pdev) {
		kfree(d);
		return -ENODEV;
	}
	d->sibling = pci_get_domain_bus_and_slot(dom, bus, PCI_DEVFN(dev, 1));
	if (d->pdev->bus && d->pdev->bus->self)
		d->bridge = pci_dev_get(d->pdev->bus->self);

	/* Rule #1: power-lock root port + sibling + GPU BEFORE unbinding driver. */
	power_lock_dev(d->bridge);
	power_lock_dev(d->sibling);
	power_lock_dev(d->pdev);
	d->pm_locked = true;

	device_release_driver(&d->pdev->dev);

	rc = probe_target_gpu(d);
	if (rc) {
		cleanup_dev(d);
		return rc;
	}

	g_dev = d;
	return 0;
}

static void __exit vgpu_rs_exit(void)
{
	cleanup_dev(g_dev);
	g_dev = NULL;
	pr_info("vgpu_rs: unloaded cleanly\n");
}

module_init(vgpu_rs_init);
module_exit(vgpu_rs_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("open-iov-lab-rs");
MODULE_DESCRIPTION("Verus-verified GA102 VRAM-only vGPU (M3.0 probe)");
