// SPDX-License-Identifier: MIT
/*
 * vgpu_rs_mdev.c - Linux 7.0 VFIO-mdev mediated device & Guest GSP-RM proxy
 * for open-iov-lab-rs (GA102 RTX 3090, 570.144).
 *
 * Every mdev owns a disjoint real RTX 3090 VRAM slice allocated from the
 * Verus-verified FbHeap (`vgpu_fbheap_alloc_slice`), a pure-Rust GA102
 * GuestBar0Model (`vgpu_guest_bar0_*`), and isolated Verus HandleMap/TokenMap
 * namespaces. Guest PRAMIN (BAR0+0x700000) and BAR1 accesses land directly in
 * real RTX 3090 VRAM inside `[slice.base .. slice.base + slice.size)`.
 */

#include <linux/atomic.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/eventfd.h>
#include <linux/iommu.h>
#include <linux/iommufd.h>
#include <linux/kernel.h>
#include <linux/kthread.h>
#include <linux/ktime.h>
#include <linux/list.h>
#include <linux/mdev.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/uaccess.h>
#include <linux/unaligned.h>
#include <linux/version.h>
#include <linux/vfio.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>

#include "vgpu_rs_kmod.h"

#define VGPU_MDEV_BAR0_SIZE        (16ULL << 20)
#define VGPU_MDEV_BAR1_SIZE        (256ULL << 20)
#define VGPU_MDEV_BAR3_SIZE        (32ULL << 20)
#define VGPU_MDEV_CFG_SIZE         4096u
#define VGPU_MDEV_MAX_IRQS         32u

#define VGPU_MDEV_MSIX_TBL_OFF     0x002000u
#define VGPU_MDEV_MSIX_TBL_SIZE    (VGPU_MDEV_MAX_IRQS * 16u)
#define VGPU_MDEV_MSIX_PBA_OFF     0x003000u
#define VGPU_MDEV_MSIX_PBA_SIZE    8u
#define VGPU_MDEV_PCFG_OFF         0x088000u
#define VGPU_MDEV_PCFG_SIZE        0x001000u
#define VGPU_MDEV_PROM_OFF         0x300000u
#define VGPU_MDEV_PROM_SIZE        0x100000u
#define VGPU_MDEV_PRAMIN_OFF       0x700000u
#define VGPU_MDEV_PRAMIN_SIZE      0x100000u

/* Guest GSP message queue ABI constants (570.144) */
#define GSPRM_LIBOS_ID_RMARGS      0x524D41524753ULL
#define GSPRM_MAX_LIBOS_REGIONS    32u
#define GSPRM_ELEM_SIZE            0x1000u
#define GSPRM_MSGQ_VERSION         0u
#define GSPRM_MSGQ_FLAGS_SWAP_RX   1u
#define GSPRM_RECORD_PAYLOAD_OFF   0x50u

#define RPC_FN_SET_GUEST_SYS_INFO  1u
#define RPC_FN_ALLOC_MEMORY        4u
#define RPC_FN_FREE                10u
#define RPC_FN_DUP_OBJECT          21u
#define RPC_FN_UNLOAD_GUEST        47u
#define RPC_FN_SET_PAGE_DIR        54u
#define RPC_FN_GET_GSP_STATIC_INFO 65u
#define RPC_FN_UPDATE_BAR_PDE      70u
#define RPC_FN_CONTINUATION        71u
#define RPC_FN_GSP_SET_SYS_INFO    72u
#define RPC_FN_SET_REGISTRY        73u
#define RPC_FN_GSP_RM_CONTROL      76u
#define RPC_FN_UNSET_PAGE_DIR      79u
#define RPC_FN_GSP_RM_ALLOC        103u
#define RPC_EVT_GSP_INIT_DONE      0x1001u

struct gsprm_libos_region {
	u64 id8;
	u64 pa;
	u64 size;
	u8 kind;
	u8 loc;
	u8 pad[6];
};

struct gsprm_mq_init_args {
	u64 shared_mem_pa;
	u32 pte_count;
	u32 pad0;
	u64 cmd_queue_off;
	u64 stat_queue_off;
	u64 elem_hdr_size;
	u64 elem_size_min;
	u64 elem_size_max;
	u32 hdr_align;
	u32 elem_align;
};

struct gsprm_tx_hdr {
	u32 version;
	u32 size;
	u32 msg_size;
	u32 msg_count;
	u32 write_ptr;
	u32 flags;
	u32 rx_hdr_off;
	u32 entry_off;
};

struct vgpu_mdev_type_desc {
	struct mdev_type mtype;
	u64 vram_bytes;
	u32 max_instances;
};

struct vgpu_rs_mdev {
	struct vfio_device vdev;
	struct mdev_device *mdev;
	struct vgpu_rs_dev *parent;
	struct list_head list;
	struct vgpu_mdev_type_desc *type_desc;

	u32 vm_id;
	u64 generation;
	struct vgpu_slice_handle slice;
	bool slice_valid;

	/* Pure-Rust GA102 guest BAR0 state machine */
	struct vgpu_guest_bar0 *bar0_model;
	spinlock_t bar0_lock;

	/* Emulated PCI config space & MSI-X table */
	u8 pci_cfg[VGPU_MDEV_CFG_SIZE];
	u32 msix_table[VGPU_MDEV_MAX_IRQS * 4];
	u64 msix_pba;

	/* VFIO open state & IRQ eventfds */
	atomic_t open_count;
	bool vfio_registered;
	spinlock_t irq_lock;
	struct eventfd_ctx *intx_efd;
	struct eventfd_ctx *msi_efd;
	struct eventfd_ctx *msix_efds[VGPU_MDEV_MAX_IRQS];
	bool msix_enabled;
	bool msi_enabled;

	/* Guest GSP queue & proxy thread */
	struct task_struct *gsp_thread;
	wait_queue_head_t gsp_wq;
	atomic_t gsp_kick;
	atomic_t reset_pending;
	u64 pending_rmargs_gpa;
	bool queue_linked;
	u64 *q_ptes;
	u32 q_pte_count;
	u64 q_cmd_off;
	u64 q_stat_off;
	u32 q_cmd_size;
	u32 q_stat_size;
	u32 q_cmd_mc;
	u32 q_stat_mc;
	u32 q_entry_off;
	u32 q_cmd_rp;
	u32 q_stat_wp;
	u32 q_stat_seq;

	/* Guest BAR1/BAR2 PDE3[0] latched from UPDATE_BAR_PDE (fn 70) */
	u64 bar1_pd3e;
	u64 bar2_pd3e;

	/* Per-VM pinned guest sysmem pages (O(1) hash table, IOMMU dma_map_page safe) */
	struct mutex pin_lock;
	struct hlist_head pin_ht[1024];
	struct list_head pin_list;
	u32 pin_count;

	/* Per-VM handle namespace base & tracked root clients for clean unload */
	u32 handle_prefix;
	u32 root_clients[128];
	u32 root_client_count;
	bool teardown_quarantined;
	struct completion reset_done;
	u64 rpc_count;
	u8 *rpc_req_buf;
	u8 *rpc_tx_host_buf;
	u8 *rpc_rsp_buf;
	u8 *rpc_frame_buf;
	u32 split_fn;
	u32 split_seq;
	size_t split_rem;
	u8 split_hdr[32];

	/* Per-mdev channel & SET_PAGE_DIR lock (protects chans[] and set_pd3[] across RPC + VFIO) */
	struct mutex chan_lock;
	spinlock_t pdb_lock; /* leaf spinlock for inst+0x200 PDB & inst-overlap checks */
	/* Tracked guest channels (physical CE + virtual user channels) */
	struct vgpu_guest_chan {
		bool active;
		bool is_phys_ce;
		u32 hc;
		u32 ho;
		u32 flags;
		u32 h_vaspace;
		u32 cid;
		u32 guest_token;
		u32 work_token;
		u64 gp_offset;
		u32 gp_entries;
		u64 inst_base;
		bool inst_is_sys;
		u64 errn_base;
		bool errn_is_sys;
		u64 userd_base;
		u64 userd_alt;
		u64 userd_active;
		bool userd_is_sys;
		u32 gp_get;
		u32 last_gp_put;
		u32 carry_non_ce_skip;
		bool is_ce_chan;
		bool has_gr_obj;
		u8 ce_subch_mask;
		bool guest_pdb_valid;
		bool mirror_installed;
		bool is_golden_emul;
		u8 guest_pdb[8];
		u64 mirror_pd3_dma;
	} chans[64];
	u32 emul_golden_hc;
	u32 emul_golden_ho;

	/* Tracked SET_PAGE_DIRECTORY VAS roots (UVM / user VASes populated after SET_PAGE_DIR) */
	struct {
		bool active;
		u32 hc;
		u32 hd;
		u32 hvas;
		u64 gpa;
		bool is_sys;
		u64 mirror_dma;
	} set_pd3[32];

	/* Verus-verified host GMMU v2 mirror page table pool (stable heap nodes, O(1) hash) */
	struct mutex pt_lock;
	struct hlist_head pt_ht[256];
	struct list_head pt_list;
	u32 pt_node_count;
	atomic_t pt_vram_dirty;
	bool has_sys_pt;
	bool pt_any_changed;
	DECLARE_BITMAP(pt_page_bloom, 65536);

	/* Contiguous host DMA scratch buffers for multi-page non-contiguous guest buffers */
	struct list_head contig_list;
	u32 contig_buf_count;
};

struct vgpu_contig_entry {
	struct list_head lnode;
	void *cpu;
	dma_addr_t dma;
	size_t size;
};

struct vgpu_pin_entry {
	struct hlist_node hnode;
	struct list_head lnode;
	u64 iova;
	struct page *page;
	dma_addr_t dma;
};

struct vgpu_pt_node {
	struct hlist_node hnode;
	struct list_head lnode;
	u64 guest_pa;
	bool guest_sys;
	u8 level; /* 3=PD3, 2=PD2, 1=PD1, 0=PD0, 4=PT_SMALL, 5=PT_BIG */
	void *cpu;
	dma_addr_t dma;
	s32 reserved_slot; /* >= 0: slot index owned by GSP-RM via 0x90f10106 */
	bool hash_valid;
	u64 last_hash;
};

#define VGPU_PT_MAX_NODES 16384u

static int mdev_guest_mem_rw(struct vgpu_rs_mdev *m, u64 pa, bool is_sys,
			     void *buf, size_t len, bool write);
static int mdev_gmmu_v2_walk(struct vgpu_rs_mdev *m, u64 pd3e, u64 va,
			     u64 *out_pa, bool *out_sys);

enum vgpu_singleton_state {
	VGPU_SGL_UNCLAIMED = 0,
	VGPU_SGL_PENDING = 1,
	VGPU_SGL_ACTIVE = 2,
	VGPU_SGL_QUARANTINED = 3,
};

struct vgpu_singleton_slot {
	enum vgpu_singleton_state state;
	u32 owner_vm_id;
	u64 owner_gen;
};

static struct vgpu_rs_dev *g_mdev_parent_dev;
static DEFINE_MUTEX(g_singleton_lock);
static struct vgpu_singleton_slot g_sgl_0afe;
static struct vgpu_singleton_slot g_sgl_0a9f;
static struct vgpu_singleton_slot g_sgl_uvm_fault_buf;    /* 0x20800a9b / 0x20800a9c */
static struct vgpu_singleton_slot g_sgl_uvm_shadow_fault; /* 0x20800a9d / 0x20800a9e */
static struct vgpu_singleton_slot g_sgl_uvm_access_cntr;  /* 0x20800a1d / 0x20800a1e */
static bool g_golden_ctx_done;
static u32 g_golden_owner_vm_id;
static DEFINE_MUTEX(g_golden_lock);
static struct {
	u16 bid;
	bool is_sys;
	u64 gpa;
	u64 host_dma;
	u64 sz;
	size_t snap_len; /* immutable allocated byte length of data (Astra #7) */
	void *data;
} g_golden_bufs[3]; /* bid 9 (PRIV_ACCESS_MAP), 10 (GLOBAL_BUNDLE_CB), 11 (GLOBAL_PAGEPOOL) */

/* Synchronized wrapper around Verus FbHeap in_slice (Astra #14: Rust &/&mut soundness) */
static bool mdev_fbheap_in_slice(struct vgpu_rs_dev *d, const struct vgpu_slice_handle *slice,
				 u64 phys_addr, u64 len)
{
	bool ok;

	if (!d || !d->fbheap || !slice || len == 0 || phys_addr + len < phys_addr)
		return false;
	mutex_lock(&d->heap_lock);
	ok = vgpu_fbheap_in_slice(d->fbheap, slice, phys_addr, len);
	mutex_unlock(&d->heap_lock);
	return ok;
}

/* -------------------------------------------------------------------------
 * mdev type definitions (4 GiB and 8 GiB real RTX 3090 VRAM slices)
 * ------------------------------------------------------------------------- */

static struct vgpu_mdev_type_desc g_mdev_types[2] = {
	{
		.mtype = {
			.sysfs_name = "4g",
			.pretty_name = "RTX 3090 4GiB VRAM Slice (Verus-verified)",
		},
		.vram_bytes = 4ULL << 30,
		.max_instances = 4,
	},
	{
		.mtype = {
			.sysfs_name = "8g",
			.pretty_name = "RTX 3090 8GiB VRAM Slice (Verus-verified)",
		},
		.vram_bytes = 8ULL << 30,
		.max_instances = 2,
	},
};

static struct mdev_type *g_mdev_type_ptrs[2] = {
	&g_mdev_types[0].mtype,
	&g_mdev_types[1].mtype,
};

/* -------------------------------------------------------------------------
 * IRQ injection helpers
 * ------------------------------------------------------------------------- */

static void mdev_inject_irq(struct vgpu_rs_mdev *m, u32 vector)
{
	unsigned long flags;
	struct eventfd_ctx *efd = NULL;

	spin_lock_irqsave(&m->irq_lock, flags);
	if (m->msix_enabled && vector < VGPU_MDEV_MAX_IRQS && m->msix_efds[vector])
		efd = m->msix_efds[vector];
	else if (m->msix_enabled && m->msix_efds[0])
		efd = m->msix_efds[0];
	else if (m->msi_enabled && m->msi_efd)
		efd = m->msi_efd;
	else if (m->intx_efd)
		efd = m->intx_efd;
	if (efd)
		eventfd_signal(efd);
	spin_unlock_irqrestore(&m->irq_lock, flags);
}

static void mdev_clear_irqs(struct vgpu_rs_mdev *m)
{
	unsigned long flags;
	struct eventfd_ctx *old_intx, *old_msi;
	struct eventfd_ctx *old_msix[VGPU_MDEV_MAX_IRQS];
	u32 i;

	spin_lock_irqsave(&m->irq_lock, flags);
	old_intx = m->intx_efd;
	m->intx_efd = NULL;
	old_msi = m->msi_efd;
	m->msi_efd = NULL;
	for (i = 0; i < VGPU_MDEV_MAX_IRQS; i++) {
		old_msix[i] = m->msix_efds[i];
		m->msix_efds[i] = NULL;
	}
	m->msix_enabled = false;
	m->msi_enabled = false;
	spin_unlock_irqrestore(&m->irq_lock, flags);

	if (old_intx)
		eventfd_ctx_put(old_intx);
	if (old_msi)
		eventfd_ctx_put(old_msi);
	for (i = 0; i < VGPU_MDEV_MAX_IRQS; i++) {
		if (old_msix[i])
			eventfd_ctx_put(old_msix[i]);
	}
}

/* -------------------------------------------------------------------------
 * Guest RAM queue buffer helpers (via vfio_dma_rw + non-contiguous PTEs)
 * ------------------------------------------------------------------------- */

static int guest_q_rw(struct vgpu_rs_mdev *m, u64 q_off, void *buf,
		      size_t len, bool write)
{
	u8 *p = buf;
	size_t done = 0;

	if (!m->q_ptes || !m->q_pte_count || atomic_read(&m->open_count) <= 0)
		return -ENODEV;

	while (done < len) {
		u64 cur = q_off + done;
		u32 pte_idx = (u32)(cur >> 12);
		u32 pg_off = (u32)(cur & 0xfffu);
		size_t chunk = min_t(size_t, len - done, 0x1000u - pg_off);
		u64 gpa;
		int rc;

		if (pte_idx >= m->q_pte_count)
			return -ERANGE;
		gpa = (m->q_ptes[pte_idx] & ~0xfffULL) + pg_off;
		rc = vfio_dma_rw(&m->vdev, gpa, p + done, chunk, write);
		if (rc)
			return rc;
		done += chunk;
	}
	return 0;
}

static int guest_post_status_record(struct vgpu_rs_mdev *m, u32 function,
				    u32 rpc_result, u32 rpc_seq,
				    const void *payload, size_t payload_len)
{
	size_t total_len = 0;
	u32 elem_count, i;
	int rc;

	if (!m->queue_linked || !m->rpc_frame_buf)
		return -ENODEV;

	rc = vgpu_rpc_encode_reply(m->q_stat_seq, function, rpc_result, rpc_seq,
				   payload, payload_len,
				   m->rpc_frame_buf, VGPU_RX_BUF_SIZE,
				   &total_len);
	if (rc != VGPU_OK) {
		pr_err("vgpu_rs[vm%u]: encode reply fn=%u len=%zu failed rc=%d\n",
		       m->vm_id, function, payload_len, rc);
		return rc;
	}
	elem_count = (u32)(total_len / GSPRM_ELEM_SIZE);
	if (!elem_count || elem_count >= m->q_stat_mc)
		return -EMSGSIZE;

	/* Verify consumer space in status ring before writing (SWAP_RX: guest status rp is at q_cmd_off + 0x20, Astra #18). */
	{
		u32 tries;
		bool has_space = false;

		for (tries = 0; tries < 20u; tries++) {
			__le32 srp_le = 0;
			u32 srp, used, free_slots;

			if (guest_q_rw(m, m->q_cmd_off + 0x20u, &srp_le, 4, false))
				return -EIO;
			srp = le32_to_cpu(srp_le);
			if (srp >= m->q_stat_mc)
				return -EINVAL;
			used = (m->q_stat_wp >= srp) ? (m->q_stat_wp - srp)
						     : (m->q_stat_mc - srp + m->q_stat_wp);
			free_slots = (m->q_stat_mc - 1u) - used;
			if (free_slots >= elem_count) {
				has_space = true;
				break;
			}
			usleep_range(500, 1000);
		}
		if (!has_space) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: status queue full (need=%u mc=%u)\n",
					    m->vm_id, elem_count, m->q_stat_mc);
			return -ENOSPC;
		}
	}

	for (i = 0; i < elem_count; i++) {
		u32 slot = (m->q_stat_wp + i) % m->q_stat_mc;
		u64 off = m->q_stat_off + m->q_entry_off +
			  (u64)slot * GSPRM_ELEM_SIZE;
		rc = guest_q_rw(m, off, m->rpc_frame_buf + (size_t)i * GSPRM_ELEM_SIZE,
				GSPRM_ELEM_SIZE, true);
		if (rc)
			return rc;
	}
	m->q_stat_wp = (m->q_stat_wp + elem_count) % m->q_stat_mc;
	m->q_stat_seq++;

	/* Publish writePtr into status queue TX header (+0x10) */
	{
		__le32 wp_le = cpu_to_le32(m->q_stat_wp);
		rc = guest_q_rw(m, m->q_stat_off + 0x10u, &wp_le, 4, true);
		if (rc)
			return rc;
	}

	/* Raise GSP event IRQ (vector 155) + signal MSI-X */
	{
		unsigned long flags;
		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_raise_gsp_irq(m->bar0_model);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
	}
	mdev_inject_irq(m, 0);
	return 0;
}

static int mdev_flush_phys_mmu(struct vgpu_rs_dev *d);

static void mdev_unpin_all(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pin_entry *pe, *pe_tmp;
	struct vgpu_pt_node *pt, *pt_tmp;
	struct vgpu_contig_entry *ce, *ce_tmp;

	mutex_lock(&m->chan_lock);
	memset(m->chans, 0, sizeof(m->chans));
	memset(m->set_pd3, 0, sizeof(m->set_pd3));
	mutex_unlock(&m->chan_lock);

	/* Revoke all host mirror PTEs and flush physical GPU TLB before freeing DMA pages (Astra #9). */
	mutex_lock(&m->pt_lock);
	list_for_each_entry(pt, &m->pt_list, lnode) {
		if (pt->cpu)
			memset(pt->cpu, 0, 4096);
	}
	wmb();
	if (mdev_flush_phys_mmu(d) != 0)
		m->teardown_quarantined = true;

	if (m->teardown_quarantined) {
		pr_err("vgpu_rs[vm%u]: teardown quarantined (unconfirmed GPU drain/TLB flush) — retaining DMA mappings to prevent UAF\n",
		       m->vm_id);
		mutex_unlock(&m->pt_lock);
		return;
	}

	list_for_each_entry_safe(pt, pt_tmp, &m->pt_list, lnode) {
		hlist_del(&pt->hnode);
		list_del(&pt->lnode);
		if (pt->cpu)
			dma_free_coherent(&d->pdev->dev, 4096, pt->cpu, pt->dma);
		kfree(pt);
	}
	m->pt_node_count = 0;
	m->has_sys_pt = false;
	bitmap_zero(m->pt_page_bloom, 65536);
	atomic_set(&m->pt_vram_dirty, 1);
	mutex_unlock(&m->pt_lock);

	mutex_lock(&m->pin_lock);
	list_for_each_entry_safe(pe, pe_tmp, &m->pin_list, lnode) {
		hlist_del(&pe->hnode);
		list_del(&pe->lnode);
		dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
		vfio_unpin_pages(&m->vdev, pe->iova, 1);
		kfree(pe);
	}
	m->pin_count = 0;
	list_for_each_entry_safe(ce, ce_tmp, &m->contig_list, lnode) {
		list_del(&ce->lnode);
		if (ce->cpu)
			dma_free_coherent(&d->pdev->dev, ce->size, ce->cpu, ce->dma);
		kfree(ce);
	}
	m->contig_buf_count = 0;
	mutex_unlock(&m->pin_lock);
}

static int mdev_pin_gpa(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma)
{
	struct vgpu_rs_dev *d = m->parent;
	u64 iova = gpa & ~0xfffULL;
	u64 pg_off = gpa & 0xfffULL;
	u32 bkt = (u32)((iova >> 12) & 1023u);
	struct vgpu_pin_entry *pe;
	struct page *pg = NULL;
	dma_addr_t dma;
	int rc;

	if (atomic_read(&m->open_count) <= 0)
		return -ENODEV;

	mutex_lock(&m->pin_lock);
	hlist_for_each_entry(pe, &m->pin_ht[bkt], hnode) {
		if (pe->iova == iova) {
			*out_dma = (u64)pe->dma + pg_off;
			mutex_unlock(&m->pin_lock);
			return 0;
		}
	}
	rc = vfio_pin_pages(&m->vdev, iova, 1, IOMMU_READ | IOMMU_WRITE, &pg);
	if (rc != 1 || !pg) {
		mutex_unlock(&m->pin_lock);
		return rc < 0 ? rc : -EFAULT;
	}
	dma = dma_map_page(&d->pdev->dev, pg, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
	if (dma_mapping_error(&d->pdev->dev, dma)) {
		vfio_unpin_pages(&m->vdev, iova, 1);
		mutex_unlock(&m->pin_lock);
		return -EIO;
	}
	pe = kzalloc(sizeof(*pe), GFP_KERNEL);
	if (!pe) {
		dma_unmap_page(&d->pdev->dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
		vfio_unpin_pages(&m->vdev, iova, 1);
		mutex_unlock(&m->pin_lock);
		return -ENOMEM;
	}
	pe->iova = iova;
	pe->page = pg;
	pe->dma = dma;
	hlist_add_head(&pe->hnode, &m->pin_ht[bkt]);
	list_add_tail(&pe->lnode, &m->pin_list);
	m->pin_count++;
	*out_dma = (u64)dma + pg_off;
	mutex_unlock(&m->pin_lock);
	return 0;
}

static struct vgpu_contig_entry *mdev_alloc_contig_dma_entry(struct vgpu_rs_mdev *m, size_t size)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_contig_entry *ce;
	size_t alen;
	dma_addr_t dma = 0;
	void *cpu;

	if (size == 0 || size > (64u << 20))
		return NULL;
	alen = PAGE_ALIGN(size);
	if (alen < size)
		return NULL;

	ce = kzalloc(sizeof(*ce), GFP_KERNEL);
	if (!ce)
		return NULL;
	cpu = dma_alloc_coherent(&d->pdev->dev, alen, &dma, GFP_KERNEL);
	if (!cpu) {
		kfree(ce);
		return NULL;
	}
	memset(cpu, 0, alen);
	ce->cpu = cpu;
	ce->dma = dma;
	ce->size = alen;
	mutex_lock(&m->pin_lock);
	if (m->contig_buf_count >= 512u) {
		mutex_unlock(&m->pin_lock);
		dma_free_coherent(&d->pdev->dev, alen, cpu, dma);
		kfree(ce);
		return NULL;
	}
	list_add_tail(&ce->lnode, &m->contig_list);
	m->contig_buf_count++;
	mutex_unlock(&m->pin_lock);
	return ce;
}

static int mdev_pin_contig_or_dma(struct vgpu_rs_mdev *m, u64 gpa, u64 size,
				  const char *tag, u64 *out_dma)
{
	uint64_t first_pg = 0, npages = 0;
	u64 p;
	u64 pg_off = gpa & 0xfffULL;
	u64 hpa0 = 0;
	bool contig = true;
	int rc;

	/* Verified Rust/Kani page-span calculation (covers unaligned final page & overflow, Astra #10). */
	if (vgpu_page_span_count(gpa, size, &first_pg, &npages) != VGPU_OK ||
	    npages == 0 || npages > 65536ULL)
		return -EINVAL;

	/* Pin every page in the exact [first_pg .. last_pg] interval (Astra #10). */
	rc = mdev_pin_gpa(m, first_pg, &hpa0);
	if (rc)
		return rc;
	for (p = 1ULL; p < npages; p++) {
		u64 hpa = 0;
		rc = mdev_pin_gpa(m, first_pg + (p << 12), &hpa);
		if (rc)
			return rc;
		if (hpa != hpa0 + (p << 12))
			contig = false;
	}
	if (!contig) {
		struct vgpu_contig_entry *ce;
		if (size > (64ULL << 20))
			return -ENOMEM;
		ce = mdev_alloc_contig_dma_entry(m, (size_t)size);
		if (!ce) {
			/* Never fall back to non-contiguous hpa0 on allocation failure (Astra #10). */
			pr_warn("vgpu_rs[vm%u]: %s non-contig SYSMEM sz=0x%llx coherent alloc FAILED\n",
				m->vm_id, tag, size);
			return -ENOMEM;
		}
		/* Copy existing guest bytes into coherent bounce buffer */
		if (atomic_read(&m->open_count) > 0)
			(void)vfio_dma_rw(&m->vdev, gpa, ce->cpu, (size_t)size, false);
		*out_dma = (u64)ce->dma;
		return 0;
	}
	*out_dma = hpa0 + pg_off;
	return 0;
}

static int mdev_translate_mem_desc(struct vgpu_rs_mdev *m, u8 *desc, const char *tag)
{
	struct vgpu_rs_dev *d = m->parent;
	u64 base = get_unaligned_le64(desc + 0);
	u64 size = get_unaligned_le64(desc + 8);
	u32 aspace = get_unaligned_le32(desc + 16);

	if (size == 0)
		return 0;
	if (base + size < base)
		return -EINVAL;

	/* NV_ADDRESS_SPACE: ADDR_SYSMEM = 1, ADDR_FBMEM = 2 */
	if (aspace == 2u) { /* ADDR_FBMEM */
		u64 host_fb = m->slice.base + base;
		if (host_fb < m->slice.base ||
		    !mdev_fbheap_in_slice(d, &m->slice, host_fb, size)) {
			pr_warn("vgpu_rs[vm%u]: %s FBMEM [0x%llx + 0x%llx] OUT OF SLICE!\n",
				m->vm_id, tag, base, size);
			return -EACCES;
		}
		put_unaligned_le64(host_fb, desc + 0);
		return 0;
	}
	if (aspace == 1u) { /* ADDR_SYSMEM */
		u64 hpa = 0;
		int rc = mdev_pin_contig_or_dma(m, base, size, tag, &hpa);
		if (rc) {
			pr_warn("vgpu_rs[vm%u]: %s SYSMEM pin gpa=0x%llx failed rc=%d\n",
				m->vm_id, tag, base, rc);
			return rc;
		}
		put_unaligned_le64(hpa, desc + 0);
		return 0;
	}
	pr_warn("vgpu_rs[vm%u]: %s unsupported aspace=%u\n", m->vm_id, tag, aspace);
	return -EINVAL;
}

/* -------------------------------------------------------------------------
 * Verus-verified GA102 GMMU v2 5-level VAS mirror (guest PDB -> host DMA PDB)
 * ------------------------------------------------------------------------- */

static u32 mdev_pt_hash(u64 guest_pa, bool guest_sys, u8 level)
{
	return (u32)(((guest_pa >> 12) ^ (guest_pa >> 20) ^ ((u64)level << 4) ^ (u64)guest_sys) & 255u);
}

static struct vgpu_pt_node *mdev_pt_get_or_alloc(struct vgpu_rs_mdev *m,
						 u64 guest_pa, bool guest_sys, u8 level)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 bkt = mdev_pt_hash(guest_pa, guest_sys, level);
	struct vgpu_pt_node *node;
	void *cpu;
	dma_addr_t dma = 0;

	hlist_for_each_entry(node, &m->pt_ht[bkt], hnode) {
		if (node->guest_pa == guest_pa &&
		    node->guest_sys == guest_sys &&
		    node->level == level)
			return node;
	}
	if (m->pt_node_count >= VGPU_PT_MAX_NODES)
		return NULL;
	node = kzalloc(sizeof(*node), GFP_KERNEL);
	if (!node)
		return NULL;
	cpu = dma_alloc_coherent(&d->pdev->dev, 4096, &dma, GFP_KERNEL);
	if (!cpu) {
		kfree(node);
		return NULL;
	}
	memset(cpu, 0, 4096);
	node->guest_pa = guest_pa;
	node->guest_sys = guest_sys;
	node->level = level;
	node->cpu = cpu;
	node->dma = dma;
	node->reserved_slot = -1;
	hlist_add_head(&node->hnode, &m->pt_ht[bkt]);
	list_add_tail(&node->lnode, &m->pt_list);
	m->pt_node_count++;
	if (guest_sys)
		m->has_sys_pt = true;
	else
		set_bit((unsigned long)((guest_pa >> 12) & 0xffffULL), m->pt_page_bloom);
	return node;
}

static bool mdev_pt_reverse_dma(struct vgpu_rs_mdev *m, u64 dma_pa, u8 level,
				u64 *out_guest_pa, bool *out_guest_sys)
{
	struct vgpu_pt_node *node;
	mutex_lock(&m->pt_lock);
	list_for_each_entry(node, &m->pt_list, lnode) {
		if ((u64)node->dma == dma_pa && node->level == level) {
			*out_guest_pa = node->guest_pa;
			*out_guest_sys = node->guest_sys;
			mutex_unlock(&m->pt_lock);
			return true;
		}
	}
	mutex_unlock(&m->pt_lock);
	return false;
}

static bool mdev_overlaps_chan_inst(struct vgpu_rs_mdev *m, u64 g_fb, u64 len)
{
	unsigned long flags;
	u32 ci;

	if (g_fb + len < g_fb)
		return true;
	spin_lock_irqsave(&m->pdb_lock, flags);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		const struct vgpu_guest_chan *ch = &m->chans[ci];
		if (!ch->active || ch->is_phys_ce || ch->inst_is_sys || !ch->inst_base)
			continue;
		if (g_fb < ch->inst_base + 0x1000ULL && g_fb + len > ch->inst_base) {
			spin_unlock_irqrestore(&m->pdb_lock, flags);
			return true;
		}
	}
	spin_unlock_irqrestore(&m->pdb_lock, flags);
	return false;
}

static u64 mdev_sanitize_sys_pte(u64 gpte, u64 hdma)
{
	/* Preserve only safe GA102 leaf bits: VALID(0), AP(1..2), VOL(3), RO(6),
	 * ATOMIC_DIS(7), KIND(56..63). Clear PRIV(5) and reserved bits (Astra #11). */
	const u64 safe_attr_mask = 0xff000000000000cfULL;
	return (gpte & safe_attr_mask) | (((hdma >> 12) & 0x0fffffffffffULL) << 8);
}

static u64 mdev_mirror_leaf_pte(struct vgpu_rs_mdev *m, u64 gpte, u64 leaf_bytes,
				u32 *vid_cnt, u32 *sys_cnt, bool *out_need_split)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 ap;

	*out_need_split = false;
	if (!(gpte & 1ULL)) {
		/* Preserve explicit sparse PTE (VALID=0, VOL=1) */
		return (gpte & 0x8ULL) ? gpte : 0ULL;
	}
	ap = (u32)((gpte >> 1) & 3ULL);
	if (ap == 0u) { /* VID_MEM -> Verus-verified vgpu_vid_leaf_build + slice check */
		u64 hpte = 0;
		u64 g_fb = ((gpte >> 8) & 0x01ffffffULL) << 12;
		u64 h_fb = m->slice.base + g_fb;
		if (h_fb < m->slice.base ||
		    !mdev_fbheap_in_slice(d, &m->slice, h_fb, leaf_bytes)) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED VID PTE (oob) gpte=0x%llx g_fb=0x%llx leaf=0x%llx\n",
					    m->vm_id, gpte, g_fb, leaf_bytes);
			return 0ULL;
		}
		if (vgpu_vid_leaf_build(m->slice.base, m->slice.size, gpte, 0u, &hpte) != VGPU_OK) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED VID PTE (build) gpte=0x%llx g_fb=0x%llx leaf=0x%llx\n",
					    m->vm_id, gpte, g_fb, leaf_bytes);
			return 0ULL;
		}
		/* Prevent guest GPU shaders/CE from writing channel instance block PDB (Astra #6). */
		if (mdev_overlaps_chan_inst(m, g_fb, leaf_bytes))
			hpte |= (1ULL << 6); /* READ_ONLY */
		(*vid_cnt)++;
		return hpte;
	}
	if (ap == 2u || ap == 3u) { /* SYS_MEM -> pin guest GPA -> IOMMU-safe DMA */
		u64 g_gpa = ((gpte >> 8) & 0x0fffffffffffULL) << 12;
		u64 dma0 = 0, off;
		if (mdev_pin_gpa(m, g_gpa, &dma0)) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED SYS PTE (pin0) gpte=0x%llx gpa=0x%llx leaf=0x%llx\n",
					    m->vm_id, gpte, g_gpa, leaf_bytes);
			return 0ULL;
		}
		/* Check 44-bit PFN representability & alignment (Astra #11). */
		if ((dma0 & 0xfffULL) != 0ULL || (dma0 >> 56) != 0ULL) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED SYS PTE (unrepresentable dma=0x%llx)\n",
					    m->vm_id, dma0);
			return 0ULL;
		}
		/* Large SYS leaf requires base alignment to leaf_bytes; split if unaligned (Astra #11). */
		if (leaf_bytes > 0x1000ULL && (dma0 & (leaf_bytes - 1ULL)) != 0ULL) {
			*out_need_split = true;
			return 0ULL;
		}
		for (off = 0x1000ULL; off < leaf_bytes; off += 0x1000ULL) {
			u64 dma = 0;
			if (mdev_pin_gpa(m, g_gpa + off, &dma)) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED SYS PTE (pin+0x%llx) gpte=0x%llx gpa=0x%llx\n",
						    m->vm_id, off, gpte, g_gpa);
				return 0ULL;
			}
			if ((dma & 0xfffULL) != 0ULL || (dma >> 56) != 0ULL || dma != dma0 + off) {
				*out_need_split = true;
				return 0ULL;
			}
		}
		(*sys_cnt)++;
		return mdev_sanitize_sys_pte(gpte, dma0);
	}
	/* Refuse PEER (ap == 1) */
	return 0ULL;
}

static u64 mdev_hash_u64s(const u64 *arr, u32 count)
{
	u64 h = 0xcbf29ce484222325ULL;
	u32 i;
	for (i = 0; i < count; i++) {
		h ^= arr[i];
		h *= 0x100000001b3ULL;
	}
	return h;
}

static u64 mdev_encode_sys_pde4k(u64 guest_pde, dma_addr_t child_dma)
{
	return (guest_pde & 0xfff00000000000f8ULL) | (1ULL << 3) | (2ULL << 1) |
	       (((u64)child_dma >> 4) & 0x000fffffffffff00ULL);
}

static u64 mdev_encode_sys_pde_big(u64 guest_pde, dma_addr_t child_dma)
{
	return (guest_pde & 0xfff0000000000008ULL) | (1ULL << 3) | (2ULL << 1) |
	       (((u64)child_dma >> 4) & 0x000ffffffffffff0ULL);
}

static int mdev_mirror_pd0(struct vgpu_rs_mdev *m, u64 pd0_pa, bool pd0_sys,
			   dma_addr_t *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_pt_node *node;
	u64 *g_pd0, *h_pd0;
	u32 i;

	g_pd0 = kmalloc(4096, GFP_KERNEL);
	if (!g_pd0)
		return -ENOMEM;
	if (mdev_guest_mem_rw(m, pd0_pa, pd0_sys, g_pd0, 4096, false)) {
		kfree(g_pd0);
		return -EIO;
	}
	node = mdev_pt_get_or_alloc(m, pd0_pa, pd0_sys, 0);
	if (!node) {
		kfree(g_pd0);
		return -ENOMEM;
	}
	h_pd0 = (u64 *)node->cpu;

	for (i = 0; i < 256u; i++) {
		u64 g_big = g_pd0[i * 2u];
		u64 g_sml = g_pd0[i * 2u + 1u];
		u64 h_big = 0, h_sml = 0;
		struct vgpu_pt_node *sml_node = NULL;
		u64 *h_sml_tbl = NULL;

		/* 1. 4 KiB PT_SMALL */
		if (!(g_sml & 1ULL)) {
			u32 sap = (u32)((g_sml >> 1) & 3ULL);
			if (sap == 0u && (g_sml & 0x8ULL)) {
				h_sml = g_sml; /* Sparse 4 KiB PDE */
			} else if (sap == 1u || sap == 2u || sap == 3u) {
				bool s_sys = (sap >= 2u);
				u64 s_pa = s_sys ? (((g_sml >> 8) & 0x0fffffffffffULL) << 12)
						 : (((g_sml >> 8) & 0x01ffffffULL) << 12);
				u64 *g_pt = kmalloc(4096, GFP_KERNEL);
				if (g_pt) {
					if (!mdev_guest_mem_rw(m, s_pa, s_sys, g_pt, 4096, false)) {
						sml_node = mdev_pt_get_or_alloc(m, s_pa, s_sys, 4);
						if (sml_node) {
							u64 h = mdev_hash_u64s(g_pt, 512u);
							h_sml_tbl = (u64 *)sml_node->cpu;
							if (!sml_node->hash_valid || sml_node->last_hash != h) {
								u32 j;
								for (j = 0; j < 512u; j++) {
									bool spl = false;
									u64 nv = mdev_mirror_leaf_pte(m, g_pt[j], 0x1000ULL,
												      vid_cnt, sys_cnt, &spl);
									if (h_sml_tbl[j] != nv) {
										WRITE_ONCE(h_sml_tbl[j], nv);
										m->pt_any_changed = true;
									}
								}
								wmb();
								sml_node->last_hash = h;
								sml_node->hash_valid = true;
							}
							h_sml = mdev_encode_sys_pde4k(g_sml, sml_node->dma);
						}
					}
					kfree(g_pt);
				}
			}
		}

		/* 2. 2 MiB leaf OR 64 KiB PT_BIG */
		if (g_big & 1ULL) {
			bool spl = false;
			h_big = mdev_mirror_leaf_pte(m, g_big, 0x200000ULL, vid_cnt, sys_cnt, &spl);
			if (spl) {
				/* Non-contiguous 2 MiB sysmem -> split into 512 x 4 KiB PT_SMALL */
				u64 synth_key = pd0_pa + (u64)i * 16ULL + 1ULL;
				if (!sml_node) {
					sml_node = mdev_pt_get_or_alloc(m, synth_key, pd0_sys, 4);
					if (sml_node) {
						h_sml_tbl = (u64 *)sml_node->cpu;
						h_sml = mdev_encode_sys_pde4k(0, sml_node->dma);
					}
				}
				if (h_sml_tbl) {
					u64 base_gpa = ((g_big >> 8) & 0x0fffffffffffULL) << 12;
					u32 j;
					for (j = 0; j < 512u; j++) {
						u64 hdma = 0;
						u64 nv = 0ULL;
						if (!mdev_pin_gpa(m, base_gpa + (u64)j * 0x1000ULL, &hdma) &&
						    (hdma & 0xfffULL) == 0ULL && (hdma >> 56) == 0ULL) {
							nv = mdev_sanitize_sys_pte(g_big, hdma);
							(*sys_cnt)++;
						}
						if (h_sml_tbl[j] != nv) {
							WRITE_ONCE(h_sml_tbl[j], nv);
							m->pt_any_changed = true;
						}
					}
					wmb();
					/* Invalidate cached guest small-table hash after synthesized writes (Astra #20). */
					if (sml_node)
						sml_node->hash_valid = false;
				}
				h_big = 0;
			}
		} else if ((g_big & 0x8ULL) && (((g_big >> 1) & 3ULL) == 0u)) {
			/* Sparse 2 MiB: IS_PTE=0, APERTURE=INVALID(0), VOL=1 */
			h_big = g_big;
		} else {
			u32 bap = (u32)((g_big >> 1) & 3ULL);
			if (bap == 1u || bap == 2u || bap == 3u) {
				bool b_sys = (bap >= 2u);
				u64 b_pa = b_sys ? (((g_big >> 4) & 0x0ffffffffffffULL) << 8)
						 : (((g_big >> 4) & 0x1fffffffULL) << 8);
				u64 g_pt[32];
				if (!mdev_guest_mem_rw(m, b_pa, b_sys, g_pt, sizeof(g_pt), false)) {
					struct vgpu_pt_node *bnode = mdev_pt_get_or_alloc(m, b_pa, b_sys, 5);
					if (bnode) {
						u64 *h_pt = (u64 *)bnode->cpu;
						u64 tmp_pt[32];
						u32 j;
						bool any_split = false;
						memset(tmp_pt, 0, sizeof(tmp_pt));
						for (j = 0; j < 32u; j++) {
							bool spl = false;
							tmp_pt[j] = mdev_mirror_leaf_pte(m, g_pt[j], 0x10000ULL,
											 vid_cnt, sys_cnt, &spl);
							if (spl)
								any_split = true;
						}
						if (!any_split) {
							for (j = 0; j < 32u; j++) {
								if (h_pt[j] != tmp_pt[j]) {
									WRITE_ONCE(h_pt[j], tmp_pt[j]);
									m->pt_any_changed = true;
								}
							}
							wmb();
						}
						if (any_split) {
							/* Promote entire 2 MiB PT_BIG into 512 x 4 KiB PT_SMALL
							 * and clear h_big=0 so GA102 hardware never sees dual-PDE
							 * conflicts between PT_BIG and PT_SMALL. Update in-place
							 * with WRITE_ONCE so concurrent GPU engines never see a
							 * transient zeroed page table! */
							u64 synth_key = pd0_pa + (u64)i * 16ULL + 1ULL;
							bool had_g_sml = (sml_node != NULL);
							if (!sml_node) {
								sml_node = mdev_pt_get_or_alloc(m, synth_key, pd0_sys, 4);
								if (sml_node) {
									h_sml_tbl = (u64 *)sml_node->cpu;
									h_sml = mdev_encode_sys_pde4k(0, sml_node->dma);
								}
							}
							if (h_sml_tbl) {
								for (j = 0; j < 32u; j++) {
									u64 gp = g_pt[j];
									u32 ap, s;
									if (!(gp & 1ULL)) {
										if (gp & 0x8ULL) {
											for (s = 0; s < 16u; s++) {
												u32 idx = j * 16u + s;
												if (!h_sml_tbl[idx]) {
													WRITE_ONCE(h_sml_tbl[idx], gp);
													m->pt_any_changed = true;
												}
											}
										} else if (!had_g_sml) {
											for (s = 0; s < 16u; s++) {
												u32 idx = j * 16u + s;
												if (h_sml_tbl[idx] != 0ULL) {
													WRITE_ONCE(h_sml_tbl[idx], 0ULL);
													m->pt_any_changed = true;
												}
											}
										}
										continue;
									}
									ap = (u32)((gp >> 1) & 3ULL);
									if (ap == 2u || ap == 3u) {
										u64 bg = ((gp >> 8) & 0x0fffffffffffULL) << 12;
										for (s = 0; s < 16u; s++) {
											u32 idx = j * 16u + s;
											u64 hdma = 0, nv = 0ULL;
											if (!mdev_pin_gpa(m, bg + (u64)s * 0x1000ULL, &hdma) &&
											    (hdma & 0xfffULL) == 0ULL && (hdma >> 56) == 0ULL) {
												nv = mdev_sanitize_sys_pte(gp, hdma);
												(*sys_cnt)++;
											}
											if (h_sml_tbl[idx] != nv) {
												WRITE_ONCE(h_sml_tbl[idx], nv);
												m->pt_any_changed = true;
											}
										}
									} else if (ap == 0u) {
										u64 g_fb0 = ((gp >> 8) & 0x01ffffffULL) << 12;
										for (s = 0; s < 16u; s++) {
											u32 idx = j * 16u + s;
											u64 g_fb = g_fb0 + (u64)s * 0x1000ULL;
											u64 sub_gp = (gp & ~0x00000001ffffff00ULL) |
												     (((g_fb >> 12) & 0x01ffffffULL) << 8);
											bool spl2 = false;
											u64 nv = mdev_mirror_leaf_pte(m, sub_gp, 0x1000ULL,
														      vid_cnt, sys_cnt, &spl2);
											if (h_sml_tbl[idx] != nv) {
												WRITE_ONCE(h_sml_tbl[idx], nv);
												m->pt_any_changed = true;
											}
										}
									}
								}
								wmb();
								if (sml_node)
									sml_node->hash_valid = false;
							}
							h_big = 0;
						} else {
							h_big = mdev_encode_sys_pde_big(g_big, bnode->dma);
						}
					}
				}
			}
		}

		if (h_pd0[i * 2u] != h_big) {
			WRITE_ONCE(h_pd0[i * 2u], h_big);
			m->pt_any_changed = true;
		}
		if (h_pd0[i * 2u + 1u] != h_sml) {
			WRITE_ONCE(h_pd0[i * 2u + 1u], h_sml);
			m->pt_any_changed = true;
		}
	}

	*out_dma = node->dma;
	kfree(g_pd0);
	return 0;
}

static int mdev_mirror_pd1(struct vgpu_rs_mdev *m, u64 pd1_pa, bool pd1_sys,
			   dma_addr_t *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_pt_node *node;
	u64 *g_pd1, *h_pd1;
	u32 i;

	g_pd1 = kmalloc(4096, GFP_KERNEL);
	if (!g_pd1)
		return -ENOMEM;
	if (mdev_guest_mem_rw(m, pd1_pa, pd1_sys, g_pd1, 4096, false)) {
		kfree(g_pd1);
		return -EIO;
	}
	node = mdev_pt_get_or_alloc(m, pd1_pa, pd1_sys, 1);
	if (!node) {
		kfree(g_pd1);
		return -ENOMEM;
	}
	h_pd1 = (u64 *)node->cpu;

	for (i = 0; i < 512u; i++) {
		u64 e = g_pd1[i];
		u64 h_new = 0ULL;
		u32 ap;
		if ((i & 31u) == 0)
			cond_resched();
		if ((s32)i == node->reserved_slot && h_pd1[i] != 0ULL)
			continue;
		if (e && !(e & 1ULL)) {
			ap = (u32)((e >> 1) & 3ULL);
			if (ap == 0u && (e & 0x8ULL)) {
				h_new = e;
			} else if (ap == 1u || ap == 2u || ap == 3u) {
				bool c_sys = (ap >= 2u);
				u64 c_pa = c_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
						 : (((e >> 8) & 0x01ffffffULL) << 12);
				dma_addr_t cdma = 0;
				if (!mdev_mirror_pd0(m, c_pa, c_sys, &cdma, vid_cnt, sys_cnt))
					h_new = mdev_encode_sys_pde4k(e, cdma);
			}
		}
		if (h_pd1[i] != h_new) {
			WRITE_ONCE(h_pd1[i], h_new);
			m->pt_any_changed = true;
		}
	}
	*out_dma = node->dma;
	kfree(g_pd1);
	return 0;
}

static int mdev_mirror_pd2(struct vgpu_rs_mdev *m, u64 pd2_pa, bool pd2_sys,
			   dma_addr_t *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_pt_node *node;
	u64 *g_pd2, *h_pd2;
	u32 i;

	g_pd2 = kmalloc(4096, GFP_KERNEL);
	if (!g_pd2)
		return -ENOMEM;
	if (mdev_guest_mem_rw(m, pd2_pa, pd2_sys, g_pd2, 4096, false)) {
		kfree(g_pd2);
		return -EIO;
	}
	node = mdev_pt_get_or_alloc(m, pd2_pa, pd2_sys, 2);
	if (!node) {
		kfree(g_pd2);
		return -ENOMEM;
	}
	h_pd2 = (u64 *)node->cpu;

	for (i = 0; i < 512u; i++) {
		u64 e = g_pd2[i];
		u64 h_new = 0ULL;
		u32 ap;
		if (e && !(e & 1ULL)) {
			ap = (u32)((e >> 1) & 3ULL);
			if (ap == 0u && (e & 0x8ULL)) {
				h_new = e;
			} else if (ap == 1u || ap == 2u || ap == 3u) {
				bool c_sys = (ap >= 2u);
				u64 c_pa = c_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
						 : (((e >> 8) & 0x01ffffffULL) << 12);
				dma_addr_t cdma = 0;
				if (!mdev_mirror_pd1(m, c_pa, c_sys, &cdma, vid_cnt, sys_cnt))
					h_new = mdev_encode_sys_pde4k(e, cdma);
			}
		}
		if (h_pd2[i] != h_new) {
			WRITE_ONCE(h_pd2[i], h_new);
			m->pt_any_changed = true;
		}
	}
	*out_dma = node->dma;
	kfree(g_pd2);
	return 0;
}

static int mdev_flush_phys_mmu(struct vgpu_rs_dev *d)
{
	static u32 mmu_inv_log = 0;
	u32 v_ga = 0, tries;
	bool ok = false;

	if (!d)
		return -ENODEV;

	/* Serialize PF MMU invalidations across VMs and require completion (Astra #12).
	 * GA102 NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET (0x00b80000) + 0x30a0/30a4/30b0.
	 * Bit 0 = ALL_VA, Bit 1 = ALL_PDB, Bit 5 = SYS_MEMBAR, Bit 31 = TRIGGER. */
	mutex_lock(&d->mmu_inv_lock);
	vgpu_rs_phys_write32(d, 0x00b830a0u, 0u);
	vgpu_rs_phys_write32(d, 0x00b830a4u, 0u);
	vgpu_rs_phys_write32(d, 0x00b830b0u, 0x80000023u);
	for (tries = 0; tries < 1000u; tries++) {
		v_ga = vgpu_rs_phys_read32(d, 0x00b830b0u);
		if (!(v_ga & 0x80000000u)) {
			ok = true;
			break;
		}
		udelay(1);
	}
	mutex_unlock(&d->mmu_inv_lock);

	if (!ok) {
		pr_err_ratelimited("vgpu_rs: MMU_FLUSH TIMEOUT ga102(0xb830b0)=0x%08x\n", v_ga);
		return -ETIMEDOUT;
	}
	if (mmu_inv_log < 1u) {
		pr_info("vgpu_rs: MMU_FLUSH OK ga102(0xb830b0)=0x%08x (tries=%u)\n",
			v_ga, tries);
		mmu_inv_log++;
	}
	return 0;
}

static int mdev_sync_chan_vas(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pt_node *pd3_node;
	u32 pdb_lo, pdb_hi, target;
	u64 pdb_pa;
	bool pdb_sys;
	u64 g_pd3[4] = { 0, 0, 0, 0 };
	u64 *h_pd3;
	u32 i, vid_cnt = 0, sys_cnt = 0;
	u32 new_pdb[2];

	if (!ch || !ch->active || ch->is_phys_ce || !ch->inst_base)
		return 0;

	if (!ch->guest_pdb_valid) {
		if (mdev_guest_mem_rw(m, ch->inst_base + 0x200u, ch->inst_is_sys,
				      ch->guest_pdb, 8, false))
			return -EIO;
		pdb_lo = get_unaligned_le32(ch->guest_pdb + 0);
		pdb_hi = get_unaligned_le32(ch->guest_pdb + 4);
		if (!pdb_lo && !pdb_hi)
			return 0;
		ch->guest_pdb_valid = true;
	}
	pdb_lo = get_unaligned_le32(ch->guest_pdb + 0);
	pdb_hi = get_unaligned_le32(ch->guest_pdb + 4);
	target = pdb_lo & 3u;
	if (target == 1u)
		return -EINVAL;
	pdb_sys = (target >= 2u);
	pdb_pa = ((u64)pdb_hi << 32) | (u64)(pdb_lo & ~0xfffu);
	if (!pdb_pa)
		return 0;
	if (pdb_sys) {
		u64 orig_pa = 0;
		bool orig_sys = false;
		if (mdev_pt_reverse_dma(m, pdb_pa, 3, &orig_pa, &orig_sys)) {
			pdb_pa = orig_pa;
			pdb_sys = orig_sys;
		}
	}

	if (mdev_guest_mem_rw(m, pdb_pa, pdb_sys, g_pd3, sizeof(g_pd3), false))
		return -EIO;

	mutex_lock(&m->pt_lock);
	pd3_node = mdev_pt_get_or_alloc(m, pdb_pa, pdb_sys, 3);
	if (!pd3_node) {
		mutex_unlock(&m->pt_lock);
		return -ENOMEM;
	}
	h_pd3 = (u64 *)pd3_node->cpu;

	for (i = 0; i < 4u; i++) {
		u64 e = g_pd3[i];
		u64 h_new = 0ULL;
		u32 ap;
		if (e && !(e & 1ULL)) {
			ap = (u32)((e >> 1) & 3ULL);
			if (ap == 0u && (e & 0x8ULL)) {
				h_new = e;
			} else if (ap == 1u || ap == 2u || ap == 3u) {
				bool c_sys = (ap >= 2u);
				u64 c_pa = c_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
						 : (((e >> 8) & 0x01ffffffULL) << 12);
				dma_addr_t cdma = 0;
				if (!mdev_mirror_pd2(m, c_pa, c_sys, &cdma, &vid_cnt, &sys_cnt))
					h_new = mdev_encode_sys_pde4k(e, cdma);
			}
		}
		if (h_pd3[i] != h_new) {
			WRITE_ONCE(h_pd3[i], h_new);
			m->pt_any_changed = true;
		}
	}
	wmb();
	{
		bool need_install = !ch->mirror_installed ||
				    ch->mirror_pd3_dma != (u64)pd3_node->dma;

		ch->mirror_pd3_dma = (u64)pd3_node->dma;
		/* Install host mirror PD3 into REAL RTX 3090 VRAM inst+0x200 while holding pt_lock (Astra #12). */
		new_pdb[0] = (u32)(ch->mirror_pd3_dma & ~0xfffULL) | (pdb_lo & 0xff8u) | 0x6u; /* VOL=1 | SYS_COH */
		new_pdb[1] = (u32)(ch->mirror_pd3_dma >> 32);
		if (!ch->inst_is_sys &&
		    mdev_fbheap_in_slice(d, &m->slice, m->slice.base + ch->inst_base + 0x200u, 8)) {
			if (need_install) {
				unsigned long pflags;
				vgpu_rs_phys_vram_rw(d, m->slice.base + ch->inst_base + 0x200u, new_pdb, 8, true);
				spin_lock_irqsave(&m->pdb_lock, pflags);
				ch->mirror_installed = true;
				spin_unlock_irqrestore(&m->pdb_lock, pflags);
				m->pt_any_changed = true;
			}
			mutex_unlock(&m->pt_lock);
			if (need_install)
				pr_info("vgpu_rs[vm%u]: mirrored VAS ho=0x%x inst=0x%llx g_pdb=0x%llx(%s) -> h_pd3=0x%llx (vid=%u sys=%u)\n",
					m->vm_id, ch->ho, ch->inst_base, pdb_pa, pdb_sys ? "SYS" : "VID",
					ch->mirror_pd3_dma, vid_cnt, sys_cnt);
			return 0;
		}
		mutex_unlock(&m->pt_lock);
	}
	return 0;
}

static int mdev_mirror_pd3_root(struct vgpu_rs_mdev *m, u64 gpa, bool pdb_sys,
				u64 *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	u64 g_pd3[4] = { 0, 0, 0, 0 };
	struct vgpu_pt_node *pd3_node;
	u64 *h_pd3;
	u32 i;

	if (mdev_guest_mem_rw(m, gpa, pdb_sys, g_pd3, sizeof(g_pd3), false))
		return -EIO;
	mutex_lock(&m->pt_lock);
	pd3_node = mdev_pt_get_or_alloc(m, gpa, pdb_sys, 3);
	if (!pd3_node) {
		mutex_unlock(&m->pt_lock);
		return -ENOMEM;
	}
	h_pd3 = (u64 *)pd3_node->cpu;
	for (i = 0; i < 4u; i++) {
		u64 e = g_pd3[i];
		u64 h_new = 0ULL;
		u32 eap;
		if (e && !(e & 1ULL)) {
			eap = (u32)((e >> 1) & 3ULL);
			if (eap == 0u && (e & 0x8ULL)) {
				h_new = e;
			} else if (eap == 1u || eap == 2u || eap == 3u) {
				bool c_sys = (eap >= 2u);
				u64 c_pa = c_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
						 : (((e >> 8) & 0x01ffffffULL) << 12);
				dma_addr_t cdma = 0;
				if (!mdev_mirror_pd2(m, c_pa, c_sys, &cdma, vid_cnt, sys_cnt))
					h_new = mdev_encode_sys_pde4k(e, cdma);
			}
		}
		if (h_pd3[i] != h_new) {
			WRITE_ONCE(h_pd3[i], h_new);
			m->pt_any_changed = true;
		}
	}
	wmb();
	if (out_dma)
		*out_dma = (u64)pd3_node->dma;
	mutex_unlock(&m->pt_lock);
	return 0;
}

static int mdev_sync_all_vas(struct vgpu_rs_mdev *m)
{
	u64 done_pa[16];
	bool done_sys[16];
	u32 done_cnt = 0;
	u32 i, j;
	bool need_walk = false;
	bool any_changed = false;
	int ret = 0;

	mutex_lock(&m->chan_lock);
	/* Fast path: when all page tables live in VID_MEM (!has_sys_pt), every active
	 * non-phys-CE channel with a valid PDB is already mirrored, and no VRAM PT write,
	 * CE DMA, or RM RPC occurred since the last sync, skip redundant PRAMIN reads
	 * and MMU flushes (<100 ns). */
	if (atomic_read(&m->pt_vram_dirty) == 0 && !m->has_sys_pt) {
		for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
			const struct vgpu_guest_chan *ch = &m->chans[i];
			if (ch->active && !ch->is_phys_ce && ch->inst_base &&
			    ch->guest_pdb_valid && !ch->mirror_installed) {
				need_walk = true;
				break;
			}
		}
		if (!need_walk) {
			mutex_unlock(&m->chan_lock);
			return 0;
		}
	}
	/* Clear dirty bit BEFORE walking so any concurrent VRAM write re-arms it. */
	atomic_xchg(&m->pt_vram_dirty, 0);
	m->pt_any_changed = false;

	for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
		struct vgpu_guest_chan *ch = &m->chans[i];
		if (!ch->active || ch->is_phys_ce)
			continue;
		if (ch->guest_pdb_valid && ch->mirror_installed) {
			u32 lo = get_unaligned_le32(ch->guest_pdb + 0);
			u32 hi = get_unaligned_le32(ch->guest_pdb + 4);
			u64 pa = ((u64)hi << 32) | (u64)(lo & ~0xfffu);
			bool is_sys = ((lo & 3u) >= 2u);
			bool seen = false;
			for (j = 0; j < done_cnt; j++) {
				if (done_pa[j] == pa && done_sys[j] == is_sys) {
					seen = true;
					break;
				}
			}
			if (seen)
				continue;
			if (done_cnt < ARRAY_SIZE(done_pa)) {
				done_pa[done_cnt] = pa;
				done_sys[done_cnt] = is_sys;
				done_cnt++;
			}
		}
		{
			int rc = mdev_sync_chan_vas(m, ch);
			if (rc == -ETIMEDOUT)
				ret = rc;
		}
	}
	for (i = 0; i < ARRAY_SIZE(m->set_pd3); i++) {
		if (m->set_pd3[i].active) {
			u32 vc = 0, sc = 0;
			bool seen = false;
			for (j = 0; j < done_cnt; j++) {
				if (done_pa[j] == m->set_pd3[i].gpa &&
				    done_sys[j] == m->set_pd3[i].is_sys) {
					seen = true;
					break;
				}
			}
			if (seen)
				continue;
			if (done_cnt < ARRAY_SIZE(done_pa)) {
				done_pa[done_cnt] = m->set_pd3[i].gpa;
				done_sys[done_cnt] = m->set_pd3[i].is_sys;
				done_cnt++;
			}
			(void)mdev_mirror_pd3_root(m, m->set_pd3[i].gpa, m->set_pd3[i].is_sys,
						   &m->set_pd3[i].mirror_dma, &vc, &sc);
		}
	}
	any_changed = m->pt_any_changed;
	mutex_unlock(&m->chan_lock);
	if (any_changed) {
		int rc = mdev_flush_phys_mmu(m->parent);
		if (rc) {
			atomic_set(&m->pt_vram_dirty, 1);
			ret = rc;
		}
	}
	return ret;
}

/* Walk a channel's own GMMU v2 VAS (from NV_RAMIN_PAGE_DIR_BASE at inst+0x200) */
static int mdev_chan_gmmu_walk(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			       u64 va, u64 *out_pa, bool *out_sys)
{
	u32 pdb[2] = { 0, 0 };
	u64 pdb_pa, pd3e = 0;
	bool pdb_sys;
	u32 target;

	if (!ch || !ch->inst_base)
		return -ENOENT;
	if (mdev_guest_mem_rw(m, ch->inst_base + 0x200u, ch->inst_is_sys, pdb, 8, false))
		return -ENOENT;
	target = pdb[0] & 3u;
	if (target == 1u)
		return -ENOENT;
	pdb_sys = (target >= 2u);
	pdb_pa = ((u64)pdb[1] << 32) | (u64)(pdb[0] & ~0xfffu);
	if (!pdb_pa)
		return -ENOENT;
	if (pdb_sys) {
		u64 orig_pa = 0;
		bool orig_sys = false;
		if (mdev_pt_reverse_dma(m, pdb_pa, 3, &orig_pa, &orig_sys)) {
			pdb_pa = orig_pa;
			pdb_sys = orig_sys;
		}
	}
	if (mdev_guest_mem_rw(m, pdb_pa + ((va >> 47) & 3ULL) * 8ULL, pdb_sys, &pd3e, 8, false))
		return -ENOENT;
	if (!pd3e) {
		pr_info_ratelimited("vgpu_rs[vm%u]:   chan_gmmu inst=0x%llx pdb_lo=0x%08x pdb_hi=0x%08x pd3e=0 va=0x%llx\n",
				    m->vm_id, ch->inst_base, pdb[0], pdb[1], va);
		return -ENOENT;
	}
	return mdev_gmmu_v2_walk(m, pd3e, va & ((1ULL << 47) - 1ULL), out_pa, out_sys);
}

static int mdev_ce_rw_va(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			 u64 va, void *buf, size_t len, bool write)
{
	u8 *p = buf;
	size_t done = 0;
	u64 bar2_pd3e = READ_ONCE(m->bar2_pd3e);

	while (done < len) {
		u64 cur = va + done;
		u64 pa = 0;
		bool is_sys = false;
		size_t chunk = min_t(size_t, len - done, 0x1000u - (size_t)(cur & 0xfffu));
		int rc;

		if (ch && !mdev_chan_gmmu_walk(m, ch, cur, &pa, &is_sys)) {
			rc = mdev_guest_mem_rw(m, pa, is_sys, p + done, chunk, write);
		} else if (bar2_pd3e && !mdev_gmmu_v2_walk(m, bar2_pd3e, cur, &pa, &is_sys)) {
			rc = mdev_guest_mem_rw(m, pa, is_sys, p + done, chunk, write);
		} else {
			rc = mdev_guest_mem_rw(m, cur, true, p + done, chunk, write);
			if (rc)
				rc = mdev_guest_mem_rw(m, cur, false, p + done, chunk, write);
		}
		if (rc)
			return rc;
		done += chunk;
	}
	return 0;
}

/* Translate and validate physical-addressing NVC7B5 Copy Engine methods (and NVC56F
 * TLB_INVALIDATE) inside a virtual CE channel's new GPFIFO pushbuffers before ringing
 * the real GPU doorbell. Fail-closed: returns false on ANY rejected range, pitch overflow,
 * non-contiguity, inst-block overlap, or writeback failure so doorbell is never rung (Astra #3). */
static bool mdev_translate_ce_gpfifo(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 gp_put = 0, entries, cur, steps = 0;
	u32 carry_non_ce_skip = ch ? ch->carry_non_ce_skip : 0;

	if (!ch || !ch->active || ch->is_phys_ce || !ch->is_ce_chan || !ch->gp_offset)
		return true;
	if (mdev_guest_mem_rw(m, ch->userd_base + 0x8cu, ch->userd_is_sys, &gp_put, 4, false))
		return false;
	entries = ch->gp_entries ? ch->gp_entries : 1024u;
	if (gp_put >= entries)
		return false;

	cur = ch->last_gp_put;
	while (cur != gp_put && steps < entries) {
		u32 gpe[2] = { 0, 0 };
		u64 pb_va;
		u32 dw;

		if (mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)cur * 8ULL, gpe, 8, false))
			return false;
		pb_va = ((u64)(gpe[1] & 0xffu) << 32) | (u64)(gpe[0] & ~3u);
		dw = (gpe[1] >> 10) & 0x1fffffu;
		if (dw > 65536u)
			return false;
		if (dw > 0) {
			u32 *pb;
			u32 i = 0;
			u32 src_pm = 0, dst_pm = 0;
			u32 in_hi = 0, in_lo = 0, out_hi = 0, out_lo = 0;
			s32 in_hi_p = -1, in_lo_p = -1, out_hi_p = -1, out_lo_p = -1;
			u32 pitch_in = 0, pitch_out = 0;
			u32 line_len = 0, line_cnt = 1;
			u32 mem_op_c = 0;
			s32 mem_op_c_p = -1;
			bool dirty = false;
			bool batch_ok = true;

			/* Skip continuation data dwords from a non-CE (e.g. 3D INLINE_DATA) method
			 * that spanned into this GPFIFO segment. */
			if (carry_non_ce_skip >= dw) {
				carry_non_ce_skip -= dw;
				cur = (cur + 1u) % entries;
				steps++;
				continue;
			}
			pb = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
			if (!pb)
				return false;
			if (mdev_ce_rw_va(m, ch, pb_va, pb, (size_t)dw * 4u, false)) {
				kvfree(pb);
				return false;
			}
			i = carry_non_ce_skip;
			carry_non_ce_skip = 0;

			while (i < dw && batch_ok) {
				u32 hdr = pb[i++];
				u32 op = (hdr >> 29) & 7u;
				u32 subch = (hdr >> 13) & 7u;
				u32 meth = (hdr & 0x1fffu) << 2;
				u32 cnt, k;

				if (op == 7u) /* END_PB_SEGMENT */
					break;
				if (op == 6u)
					continue;
				if (op == 4u) { /* IMMD */
					u32 val = (hdr >> 16) & 0x1fffu;
					if (ch->ce_subch_mask & BIT(subch)) {
						if (meth == 0x0260u)
							src_pm = val & 3u;
						else if (meth == 0x0264u)
							dst_pm = val & 3u;
						else if (meth == 0x0410u)
							pitch_in = val;
						else if (meth == 0x0414u)
							pitch_out = val;
						else if (meth == 0x0418u)
							line_len = val;
						else if (meth == 0x041cu)
							line_cnt = val ? val : 1u;
						else if (meth == 0x0300u) {
							if (val & (BIT(12) | BIT(13))) {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE IMMD phys LAUNCH_DMA blocked val=0x%x\n",
										    m->vm_id, val);
								batch_ok = false;
							} else {
								atomic_set(&m->pt_vram_dirty, 1);
							}
						}
					}
					continue;
				}
				if (op == 0u) { /* GRP0_USE_TERT: tert==0 -> GRP0_INC_METHOD */
					u32 tert = (hdr >> 16) & 3u;
					if (tert != 0u)
						continue;
					cnt = (hdr >> 18) & 0x7ffu;
					if (cnt == 0u)
						continue;
				} else if (op == 2u) { /* GRP2_USE_TERT -> GRP2_NON_INC_METHOD */
					cnt = (hdr >> 18) & 0x7ffu;
					if (cnt == 0u)
						continue;
				} else {
					/* op == 1 (INC), 3 (NON_INC), 5 (ONE_INC) */
					cnt = (hdr >> 16) & 0x1fffu;
				}
				if (i + cnt > dw) {
					if (!(ch->ce_subch_mask & BIT(subch)) && meth >= 0x0080u) {
						/* Non-CE zero-copy inline data spanning into next GPFIFO entry */
						carry_non_ce_skip = (i + cnt) - dw;
						i = dw;
						break;
					}
					pr_warn_ratelimited("vgpu_rs[vm%u]: CE pb truncated hdr=0x%08x op=%u subch=%u i=%u cnt=%u dw=%u\n",
							    m->vm_id, hdr, op, subch, i, cnt, dw);
					batch_ok = false;
					break;
				}
				for (k = 0; k < cnt && batch_ok; k++) {
					u32 mcur = (op == 1u || op == 0u) ? (meth + k * 4u) :
						   (op == 5u) ? (k == 0 ? meth : meth + 4u) :
						   meth;
					s32 pos = (s32)(i + k);
					u32 val = pb[pos];

					if (mcur == 0x0000u) { /* SET_OBJECT */
						u32 cls16 = val & 0xffffu;
						if (cls16 == 0xc7b5u || cls16 == 0xc6b5u || cls16 == 0xc5b5u)
							ch->ce_subch_mask |= BIT(subch);
						else if (cls16 == 0xc797u || cls16 == 0xc7c0u ||
							 cls16 == 0xc597u || cls16 == 0xc5c0u)
							ch->ce_subch_mask &= ~BIT(subch);
						continue;
					}
					if (mcur == 0x0030u) {
						mem_op_c = val;
						mem_op_c_p = pos;
						continue;
					}
					if (mcur == 0x0034u) {
						if (((val >> 27) & 0x1fu) == 1u &&
						    mem_op_c_p >= 0 && (mem_op_c & 1u) == 0u) {
							pb[mem_op_c_p] = mem_op_c | 1u; /* PDB_ALL */
							dirty = true;
						}
						continue;
					}
					if (!(ch->ce_subch_mask & BIT(subch)))
						continue;

					switch (mcur) {
					case 0x0260u: src_pm = val & 3u; break;
					case 0x0264u: dst_pm = val & 3u; break;
					case 0x0400u: in_hi = val; in_hi_p = pos; break;
					case 0x0404u: in_lo = val; in_lo_p = pos; break;
					case 0x0408u: out_hi = val; out_hi_p = pos; break;
					case 0x040cu: out_lo = val; out_lo_p = pos; break;
					case 0x0410u: pitch_in = val; break;
					case 0x0414u: pitch_out = val; break;
					case 0x0418u: line_len = val; break;
					case 0x041cu: line_cnt = val ? val : 1u; break;
					case 0x0300u: {
						u64 lc = (val & BIT(9)) ? max_t(u64, line_cnt, 1ULL) : 1ULL;
						u64 ll = max_t(u64, line_len, 1ULL);
						u64 src_stride = max_t(u64, pitch_in, ll);
						u64 dst_stride = max_t(u64, pitch_out, ll);
						u64 src_span, dst_span;

						if (lc > 1ULL &&
						    (src_stride > (U64_MAX - ll) / (lc - 1ULL) ||
						     dst_stride > (U64_MAX - ll) / (lc - 1ULL))) {
							batch_ok = false;
							break;
						}
						src_span = (lc - 1ULL) * src_stride + ll;
						dst_span = (lc - 1ULL) * dst_stride + ll;

						if (val & BIT(12)) {
							u64 g_pa = ((u64)(in_hi & 0x1ffffu) << 32) | (u64)in_lo;
							u64 h_pa = 0;
							bool ok = false;
							if (in_lo_p < 0) {
								ok = false;
							} else if (src_pm == 0u) {
								h_pa = m->slice.base + g_pa;
								ok = (h_pa >= m->slice.base) &&
								     mdev_fbheap_in_slice(d, &m->slice, h_pa, src_span);
							} else if (src_pm == 1u || src_pm == 2u) {
								if (g_pa + src_span >= g_pa && !mdev_pin_gpa(m, g_pa, &h_pa)) {
									u64 first_pg = g_pa & ~0xfffULL;
									u64 last_pg = (g_pa + src_span - 1ULL) & ~0xfffULL;
									u64 off;
									ok = true;
									for (off = 0x1000ULL; first_pg + off <= last_pg; off += 0x1000ULL) {
										u64 h2 = 0;
										if (mdev_pin_gpa(m, first_pg + off, &h2) ||
										    h2 != (h_pa & ~0xfffULL) + off) {
											ok = false;
											break;
										}
									}
								}
							}
							if (ok) {
								if (in_hi_p >= 0)
									pb[in_hi_p] = (u32)(h_pa >> 32);
								pb[in_lo_p] = (u32)h_pa;
								dirty = true;
							} else {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE phys SRC BLOCKED pm=%u gpa=0x%llx span=0x%llx\n",
										    m->vm_id, src_pm, g_pa, src_span);
								batch_ok = false;
							}
						}
						if (batch_ok && (val & BIT(13))) {
							u64 g_pa = ((u64)(out_hi & 0x1ffffu) << 32) | (u64)out_lo;
							u64 h_pa = 0;
							bool ok = false;
							if (out_lo_p < 0) {
								ok = false;
							} else if (dst_pm == 0u) {
								h_pa = m->slice.base + g_pa;
								ok = (h_pa >= m->slice.base) &&
								     mdev_fbheap_in_slice(d, &m->slice, h_pa, dst_span) &&
								     !mdev_overlaps_chan_inst(m, g_pa, dst_span);
							} else if (dst_pm == 1u || dst_pm == 2u) {
								if (g_pa + dst_span >= g_pa && !mdev_pin_gpa(m, g_pa, &h_pa)) {
									u64 first_pg = g_pa & ~0xfffULL;
									u64 last_pg = (g_pa + dst_span - 1ULL) & ~0xfffULL;
									u64 off;
									ok = true;
									for (off = 0x1000ULL; first_pg + off <= last_pg; off += 0x1000ULL) {
										u64 h2 = 0;
										if (mdev_pin_gpa(m, first_pg + off, &h2) ||
										    h2 != (h_pa & ~0xfffULL) + off) {
											ok = false;
											break;
										}
									}
								}
							}
							if (ok) {
								if (out_hi_p >= 0)
									pb[out_hi_p] = (u32)(h_pa >> 32);
								pb[out_lo_p] = (u32)h_pa;
								dirty = true;
							} else {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE phys DST BLOCKED pm=%u gpa=0x%llx span=0x%llx\n",
										    m->vm_id, dst_pm, g_pa, dst_span);
								batch_ok = false;
							}
						}
						atomic_set(&m->pt_vram_dirty, 1);
						in_hi_p = -1;
						in_lo_p = -1;
						out_hi_p = -1;
						out_lo_p = -1;
						break;
					}
					default:
						break;
					}
				}
				i += cnt;
			}
			if (!batch_ok) {
				kvfree(pb);
				return false;
			}
			if (dirty) {
				if (mdev_ce_rw_va(m, ch, pb_va, pb, (size_t)dw * 4u, true)) {
					kvfree(pb);
					return false;
				}
				wmb();
			}
			kvfree(pb);
		}
		cur = (cur + 1u) % entries;
		steps++;
	}
	ch->last_gp_put = cur;
	ch->carry_non_ce_skip = carry_non_ce_skip;
	return true;
}

static void mdev_ce_write_sem(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			      u64 addr, u32 payload_lo, u32 payload_hi,
			      bool is_64, bool with_ts)
{
	u32 words[4] = { payload_lo, is_64 ? payload_hi : 0, 0, 0 };
	size_t wlen = with_ts ? 16u : (is_64 ? 8u : 4u);

	if (with_ts) {
		u64 ts = ktime_get_ns();
		words[2] = (u32)ts;
		words[3] = (u32)(ts >> 32);
	}
	mdev_ce_rw_va(m, ch, addr, words, wlen, true);
}

static void mdev_ce_do_launch(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			      u32 lval, u64 src_off, u64 dst_off,
			      u32 pitch_in, u32 pitch_out,
			      u32 line_len, u32 line_cnt,
			      u32 src_mode, u32 dst_mode,
			      u32 remap_a, u32 remap_comp,
			      u64 sem_off, u32 sem_lo, u32 sem_hi)
{
	bool remap = (lval & (1u << 10)) != 0;
	u32 xfer = lval & 3u;
	u32 stype = (lval >> 3) & 3u;
	u32 itype = (lval >> 5) & 3u;
	u32 lines = (lval & (1u << 9)) ? max(line_cnt, 1u) : 1u;
	bool src_phys = (lval & (1u << 12)) != 0;
	bool dst_phys = (lval & (1u << 13)) != 0;
	bool src_sys = (src_mode == 1u || src_mode == 2u);
	bool dst_sys = (dst_mode == 1u || dst_mode == 2u);

	if (xfer != 0 && line_len > 0) {
		u64 comp_sz = ((remap_comp >> 16) & 3u) + 1u;
		u64 dst_comps = ((remap_comp >> 24) & 3u) + 1u;
		u32 dst_x = remap_comp & 7u;
		u64 bytes64 = remap ? ((u64)line_len * comp_sz * dst_comps) : (u64)line_len;
		u64 total_budget;
		u32 chunk_max;
		u8 *tmp;
		u32 l;
		int err = 0;

		/* Checked bounds & work budget; zeroed temp buffer prevents kernel heap leak (Astra #8). */
		if (bytes64 == 0 || bytes64 > (64ULL << 20))
			return;
		if (lines > 65536u || bytes64 > (256ULL << 20) / lines)
			return;
		total_budget = bytes64 * lines;
		if (total_budget > (256ULL << 20))
			return;
		chunk_max = (u32)min_t(u64, bytes64, 65536ULL);
		tmp = kzalloc(chunk_max, GFP_KERNEL);
		if (!tmp)
			return;
		for (l = 0; l < lines && !err; l++) {
			u64 done = 0;
			u64 s_cur = src_off + (u64)l * pitch_in;
			u64 d_cur = dst_off + (u64)l * pitch_out;
			while (done < bytes64) {
				u32 ch_sz = (u32)min_t(u64, bytes64 - done, chunk_max);
				if (remap && dst_x == 4u) {
					u32 j;
					for (j = 0; j + 4 <= ch_sz; j += 4)
						put_unaligned_le32(remap_a, tmp + j);
					for (; j < ch_sz; j++)
						tmp[j] = (u8)(remap_a >> ((j & 3) * 8));
				} else if (src_phys) {
					err = mdev_guest_mem_rw(m, s_cur + done, src_sys, tmp, ch_sz, false);
				} else {
					err = mdev_ce_rw_va(m, ch, s_cur + done, tmp, ch_sz, false);
				}
				if (err)
					break;
				if (dst_phys)
					err = mdev_guest_mem_rw(m, d_cur + done, dst_sys, tmp, ch_sz, true);
				else
					err = mdev_ce_rw_va(m, ch, d_cur + done, tmp, ch_sz, true);
				if (err)
					break;
				done += ch_sz;
			}
		}
		kfree(tmp);
		if (err) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: SW CE transfer failed rc=%d (skipping completion)\n",
					    m->vm_id, err);
			return;
		}
	}
	if (stype != 0)
		mdev_ce_write_sem(m, ch, sem_off, sem_lo, sem_hi, false, stype == 2u);
	if (itype != 0)
		mdev_inject_irq(m, 0);
}

static void mdev_exec_phys_ce_pb(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				 u64 pb_addr, u32 pb_dwords)
{
	u32 *pb;
	u32 idx = 0;
	u64 src_off = 0, dst_off = 0, sem_off = 0, host_sem_off = 0;
	u32 pitch_in = 0, pitch_out = 0, line_len = 0, line_cnt = 1;
	u32 src_mode = 0, dst_mode = 0;
	u32 sem_lo = 0, sem_hi = 0, host_sem_lo = 0, host_sem_hi = 0;
	u32 remap_a = 0, remap_comp = 0;

	if (!pb_dwords || pb_dwords > 4096u)
		return;
	pb = kmalloc_array(pb_dwords, sizeof(u32), GFP_KERNEL);
	if (!pb)
		return;
	if (mdev_ce_rw_va(m, ch, pb_addr, pb, (size_t)pb_dwords * 4u, false)) {
		pr_warn("vgpu_rs[vm%u]: phys CE pb read failed addr=0x%llx dw=%u\n",
			m->vm_id, pb_addr, pb_dwords);
		kfree(pb);
		return;
	}

	while (idx < pb_dwords) {
		u32 hdr = pb[idx++];
		u32 mode = (hdr >> 29) & 7u;
		u32 cnt = (hdr >> 16) & 0xfffu;
		u32 mthd = (hdr & 0xfffu) << 2;
		u32 k;

		if (hdr == 0)
			continue;
		if (mode == 4u) { /* IMMD */
			u32 val = cnt;
			if (mthd == 0x0300u)
				mdev_ce_do_launch(m, ch, val, src_off, dst_off, pitch_in, pitch_out,
						  line_len, line_cnt, src_mode, dst_mode,
						  remap_a, remap_comp, sem_off, sem_lo, sem_hi);
			else if (mthd == 0x0260u)
				src_mode = val & 3u;
			else if (mthd == 0x0264u)
				dst_mode = val & 3u;
			continue;
		}
		for (k = 0; k < cnt && idx < pb_dwords; k++) {
			u32 cur_m = (mode == 1u) ? (mthd + k * 4u) :
				    (mode == 5u && k > 0) ? (mthd + 4u) : mthd;
			u32 val = pb[idx++];

			switch (cur_m) {
			case 0x005cu: host_sem_off = (host_sem_off & ~0xffffffffULL) | val; break;
			case 0x0060u: host_sem_off = (host_sem_off & 0xffffffffULL) | ((u64)(val & 0xffu) << 32); break;
			case 0x0064u: host_sem_lo = val; break;
			case 0x0068u: host_sem_hi = val; break;
			case 0x006cu:
				if ((val & 7u) == 1u) { /* RELEASE */
					mdev_ce_write_sem(m, ch, host_sem_off, host_sem_lo, host_sem_hi,
							  (val & (1u << 24)) != 0, (val & (1u << 25)) != 0);
				}
				break;
			case 0x0240u: sem_off = (sem_off & 0xffffffffULL) | ((u64)(val & 0x1ffffu) << 32); break;
			case 0x0244u: sem_off = (sem_off & ~0xffffffffULL) | val; break;
			case 0x0248u: sem_lo = val; break;
			case 0x024cu: sem_hi = val; break;
			case 0x0260u: src_mode = val & 3u; break;
			case 0x0264u: dst_mode = val & 3u; break;
			case 0x0400u: src_off = (src_off & 0xffffffffULL) | ((u64)(val & 0x1ffffu) << 32); break;
			case 0x0404u: src_off = (src_off & ~0xffffffffULL) | val; break;
			case 0x0408u: dst_off = (dst_off & 0xffffffffULL) | ((u64)(val & 0x1ffffu) << 32); break;
			case 0x040cu: dst_off = (dst_off & ~0xffffffffULL) | val; break;
			case 0x0410u: pitch_in = val; break;
			case 0x0414u: pitch_out = val; break;
			case 0x0418u: line_len = val; break;
			case 0x041cu: line_cnt = val; break;
			case 0x0700u: remap_a = val; break;
			case 0x0708u: remap_comp = val; break;
			case 0x0300u:
				mdev_ce_do_launch(m, ch, val, src_off, dst_off, pitch_in, pitch_out,
						  line_len, line_cnt, src_mode, dst_mode,
						  remap_a, remap_comp, sem_off, sem_lo, sem_hi);
				break;
			default:
				break;
			}
		}
	}
	kfree(pb);
}

static bool mdev_service_phys_ce(struct vgpu_rs_mdev *m, u32 token)
{
	bool serviced = false;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
		struct vgpu_guest_chan *ch = &m->chans[i];
		u32 gp_put = 0;
		u64 uaddr;

		if (!ch->active || !ch->is_phys_ce || !ch->gp_entries)
			continue;

		uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
		if (mdev_guest_mem_rw(m, uaddr + 0x8cu, ch->userd_is_sys, &gp_put, 4, false))
			continue;
		if (gp_put == ch->gp_get && ch->userd_alt && !ch->userd_active) {
			u32 alt_put = 0;
			if (!mdev_guest_mem_rw(m, ch->userd_alt + 0x8cu, ch->userd_is_sys, &alt_put, 4, false) &&
			    alt_put != ch->gp_get) {
				uaddr = ch->userd_alt;
				gp_put = alt_put;
				ch->userd_active = uaddr;
			}
		}
		if (gp_put >= ch->gp_entries || gp_put == ch->gp_get)
			continue;
		if (!ch->userd_active)
			ch->userd_active = uaddr;

		pr_debug("vgpu_rs[vm%u]: phys CE kick tok=0x%x ho=0x%x inst=0x%llx uaddr=0x%llx gp_get=%u gp_put=%u gp_off=0x%llx\n",
			 m->vm_id, token, ch->ho, ch->inst_base, uaddr, ch->gp_get, gp_put, ch->gp_offset);

		while (ch->gp_get != gp_put) {
			u32 gpe[2] = { 0, 0 };
			u64 gp_addr = ch->gp_offset + (u64)ch->gp_get * 8ULL;
			u64 pb_addr;
			u32 pb_dw;

			if (mdev_ce_rw_va(m, ch, gp_addr, gpe, 8, false) == 0) {
				pb_addr = ((u64)(gpe[1] & 0xffu) << 32) | (u64)(gpe[0] & ~3u);
				pb_dw = (gpe[1] >> 10) & 0x1fffffu;
				pr_debug("vgpu_rs[vm%u]:   phys CE gpe[%u]=[0x%08x,0x%08x] pb=0x%llx dw=%u\n",
					 m->vm_id, ch->gp_get, gpe[0], gpe[1], pb_addr, pb_dw);
				mdev_exec_phys_ce_pb(m, ch, pb_addr, pb_dw);
			}
			ch->gp_get = (ch->gp_get + 1u) % ch->gp_entries;
			mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &ch->gp_get, 4, true);
		}
		serviced = true;
	}
	return serviced;
}

static void guest_free_all_root_clients(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	bool timed_out = false;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		u32 hc = m->root_clients[i];
		if (hc) {
			int rc = vgpu_rs_host_free_object(d, hc, hc, hc);
			pr_info("vgpu_rs[vm%u]: freed guest root client 0x%08x rc=%d\n",
				m->vm_id, hc, rc);
			if (rc == -ETIMEDOUT) {
				timed_out = true;
				m->teardown_quarantined = true;
				break;
			}
			m->root_clients[i] = 0;
		}
	}
	if (!timed_out)
		m->root_client_count = 0;

	mutex_lock(&g_singleton_lock);
	if (g_sgl_uvm_fault_buf.owner_vm_id == m->vm_id) {
		g_sgl_uvm_fault_buf.state = timed_out ? VGPU_SGL_QUARANTINED : VGPU_SGL_UNCLAIMED;
		if (!timed_out)
			g_sgl_uvm_fault_buf.owner_vm_id = 0;
	}
	if (g_sgl_uvm_shadow_fault.owner_vm_id == m->vm_id) {
		g_sgl_uvm_shadow_fault.state = timed_out ? VGPU_SGL_QUARANTINED : VGPU_SGL_UNCLAIMED;
		if (!timed_out)
			g_sgl_uvm_shadow_fault.owner_vm_id = 0;
	}
	if (g_sgl_uvm_access_cntr.owner_vm_id == m->vm_id) {
		g_sgl_uvm_access_cntr.state = timed_out ? VGPU_SGL_QUARANTINED : VGPU_SGL_UNCLAIMED;
		if (!timed_out)
			g_sgl_uvm_access_cntr.owner_vm_id = 0;
	}
	mutex_unlock(&g_singleton_lock);

	mutex_lock(&d->heap_lock);
	if (d->hmap)
		vgpu_handlemap_purge_owner(d->hmap, m->vm_id, m->generation);
	if (d->tmap)
		vgpu_tokenmap_purge_owner(d->tmap, m->vm_id, m->generation);
	mutex_unlock(&d->heap_lock);
}

static bool guest_has_root_slot(const struct vgpu_rs_mdev *m)
{
	u32 i;
	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		if (m->root_clients[i] == 0)
			return true;
	}
	return false;
}

static bool guest_track_root_client(struct vgpu_rs_mdev *m, u32 host_client)
{
	u32 i;
	s32 empty_slot = -1;

	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		if (m->root_clients[i] == host_client)
			return true;
		if (m->root_clients[i] == 0 && empty_slot < 0)
			empty_slot = (s32)i;
	}
	if (empty_slot >= 0) {
		m->root_clients[empty_slot] = host_client;
		if ((u32)(empty_slot + 1) > m->root_client_count)
			m->root_client_count = (u32)(empty_slot + 1);
		return true;
	}
	return false;
}

/* -------------------------------------------------------------------------
 * Guest queue chain parser (LibOS -> RMARGS -> MESSAGE_QUEUE_INIT_ARGUMENTS)
 * ------------------------------------------------------------------------- */

static int guest_parse_and_link_queues(struct vgpu_rs_mdev *m, u64 rmargs_gpa)
{
	struct gsprm_libos_region *regions;
	struct gsprm_mq_init_args mq;
	struct gsprm_tx_hdr tx;
	u64 gsp_args_gpa = 0;
	u32 total_size, i, zero = 0;
	int rc;

	if (!rmargs_gpa || atomic_read(&m->open_count) <= 0)
		return -EINVAL;

	regions = kcalloc(GSPRM_MAX_LIBOS_REGIONS, sizeof(*regions), GFP_KERNEL);
	if (!regions)
		return -ENOMEM;

	rc = vfio_dma_rw(&m->vdev, rmargs_gpa, regions,
			 GSPRM_MAX_LIBOS_REGIONS * sizeof(*regions), false);
	if (rc) {
		pr_err("vgpu_rs[vm%u]: libos regions read failed gpa=0x%llx rc=%d\n",
		       m->vm_id, rmargs_gpa, rc);
		kfree(regions);
		return rc;
	}

	for (i = 0; i < GSPRM_MAX_LIBOS_REGIONS; i++) {
		if (regions[i].id8 == 0)
			break;
		if (regions[i].id8 == GSPRM_LIBOS_ID_RMARGS) {
			gsp_args_gpa = regions[i].pa;
			break;
		}
	}
	kfree(regions);

	if (!gsp_args_gpa) {
		pr_err("vgpu_rs[vm%u]: RMARGS region not found at 0x%llx\n",
		       m->vm_id, rmargs_gpa);
		return -ENOENT;
	}

	rc = vfio_dma_rw(&m->vdev, gsp_args_gpa, &mq, sizeof(mq), false);
	if (rc)
		return rc;

	if (!mq.shared_mem_pa || !mq.pte_count || mq.pte_count > 1024u) {
		pr_err("vgpu_rs[vm%u]: invalid MQ args pa=0x%llx ptes=%u\n",
		       m->vm_id, mq.shared_mem_pa, mq.pte_count);
		return -EINVAL;
	}

	kfree(m->q_ptes);
	m->q_ptes = kmalloc_array(mq.pte_count, sizeof(u64), GFP_KERNEL);
	if (!m->q_ptes)
		return -ENOMEM;

	rc = vfio_dma_rw(&m->vdev, mq.shared_mem_pa, m->q_ptes,
			 mq.pte_count * sizeof(u64), false);
	if (rc) {
		kfree(m->q_ptes);
		m->q_ptes = NULL;
		return rc;
	}

	/* Validate both queue intervals in full 64-bit width before narrowing (Astra #18). */
	{
		u64 total64 = (u64)mq.pte_count << 12;
		u64 cmd_sz64, stat_sz64;
		if (mq.cmd_queue_off >= mq.stat_queue_off || mq.stat_queue_off >= total64) {
			kfree(m->q_ptes);
			m->q_ptes = NULL;
			return -EINVAL;
		}
		cmd_sz64 = mq.stat_queue_off - mq.cmd_queue_off;
		stat_sz64 = total64 - mq.stat_queue_off;
		if (cmd_sz64 < 0x1000ULL + GSPRM_ELEM_SIZE ||
		    stat_sz64 < 0x1000ULL + GSPRM_ELEM_SIZE ||
		    cmd_sz64 > U32_MAX || stat_sz64 > U32_MAX) {
			kfree(m->q_ptes);
			m->q_ptes = NULL;
			return -EINVAL;
		}
		total_size = (u32)total64;
		m->q_pte_count = mq.pte_count;
		m->q_cmd_off = mq.cmd_queue_off;
		m->q_stat_off = mq.stat_queue_off;
		m->q_cmd_size = (u32)cmd_sz64;
		m->q_stat_size = (u32)stat_sz64;
		m->q_entry_off = 0x1000u;
		m->q_cmd_mc = (m->q_cmd_size - m->q_entry_off) / GSPRM_ELEM_SIZE;
		m->q_stat_mc = (m->q_stat_size - m->q_entry_off) / GSPRM_ELEM_SIZE;
		m->q_cmd_rp = 0;
		m->q_stat_wp = 0;
		m->q_stat_seq = 0;
	}

	if (!m->q_cmd_mc || !m->q_stat_mc)
		return -EINVAL;

	/* Write status TX header + RX header (SWAP_RX) */
	memset(&tx, 0, sizeof(tx));
	tx.version = GSPRM_MSGQ_VERSION;
	tx.size = m->q_stat_size;
	tx.msg_size = GSPRM_ELEM_SIZE;
	tx.msg_count = m->q_stat_mc;
	tx.write_ptr = 0;
	tx.flags = GSPRM_MSGQ_FLAGS_SWAP_RX;
	tx.rx_hdr_off = 0x20u;
	tx.entry_off = m->q_entry_off;

	rc = guest_q_rw(m, m->q_stat_off, &tx, sizeof(tx), true);
	if (rc)
		return rc;
	rc = guest_q_rw(m, m->q_stat_off + tx.rx_hdr_off, &zero, sizeof(zero), true);
	if (rc)
		return rc;

	m->queue_linked = true;

	{
		unsigned long flags;
		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_mark_queue_ready(m->bar0_model);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
	}

	pr_info("vgpu_rs[vm%u]: guest queues linked (cmd_mc=%u stat_mc=%u slice=[0x%llx..0x%llx))\n",
		m->vm_id, m->q_cmd_mc, m->q_stat_mc,
		m->slice.base, m->slice.base + m->slice.size);

	/* Post GSP_INIT_DONE (0x1001, 4-byte bIsD3Hot=0) event immediately */
	{
		u32 b_is_d3hot = 0;
		rc = guest_post_status_record(m, RPC_EVT_GSP_INIT_DONE, 0, 0,
					      &b_is_d3hot, sizeof(b_is_d3hot));
	}
	if (rc)
		pr_err("vgpu_rs[vm%u]: failed to post GSP_INIT_DONE rc=%d\n", m->vm_id, rc);
	else
		pr_info("vgpu_rs[vm%u]: posted GSP_INIT_DONE (0x1001) to guest\n", m->vm_id);
	return rc;
}

/* -------------------------------------------------------------------------
 * Guest RPC dispatcher (forwards to real RTX 3090 GSP-RM with slice & handle isolation)
 * ------------------------------------------------------------------------- */

static void mdev_query_and_bind_token(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				      u32 host_hc)
{
	struct vgpu_rs_dev *d = m->parent;
	u8 req[28];
	u8 rsp[64];
	u32 rpc_res = 0;
	size_t rsp_len = 0;
	int rc;

	if (!ch || !ch->active || ch->is_phys_ce || ch->work_token)
		return;

	memset(req, 0, sizeof(req));
	put_unaligned_le32(host_hc, req + 0);
	put_unaligned_le32(ch->ho, req + 4);
	put_unaligned_le32(0xc36f0108u, req + 8); /* NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN */
	put_unaligned_le32(0u, req + 12);
	put_unaligned_le32(4u, req + 16); /* paramsSize = 4 */
	put_unaligned_le32(0u, req + 20);

	rc = vgpu_rs_host_raw_rpc(d, RPC_FN_GSP_RM_CONTROL, req, sizeof(req),
				  &rpc_res, rsp, sizeof(rsp), &rsp_len);
	if (rc == VGPU_OK && rpc_res == 0 && rsp_len >= 28 &&
	    get_unaligned_le32(rsp + 12) == 0) {
		u32 host_tok = get_unaligned_le32(rsp + 24);
		u32 guest_chid = (((ch->flags >> 12) & 0x1ffu) * 8u) + ((ch->flags >> 8) & 7u);
		u32 guest_tok = (host_tok & 0xffff0000u) | (guest_chid & 0xffffu);
		int irc;

		mutex_lock(&d->heap_lock);
		irc = vgpu_tokenmap_insert(d->tmap, m->vm_id, m->generation, guest_tok, host_tok);
		mutex_unlock(&d->heap_lock);
		if (irc == VGPU_OK) {
			ch->guest_token = guest_tok;
			ch->work_token = host_tok;
		} else {
			pr_warn("vgpu_rs[vm%u]: TokenMap insert FAILED ho=0x%x guest=0x%x host=0x%x rc=%d\n",
				m->vm_id, ch->ho, guest_tok, host_tok, irc);
		}
	}
}

static u32 mdev_remap_handle_in(struct vgpu_rs_mdev *m, u32 gh);

static void mdev_query_all_unbound_tokens(struct vgpu_rs_mdev *m)
{
	u32 k;
	for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
		if (m->chans[k].active && !m->chans[k].is_phys_ce && !m->chans[k].work_token) {
			u32 hhc = mdev_remap_handle_in(m, m->chans[k].hc);
			mdev_query_and_bind_token(m, &m->chans[k], hhc);
		}
	}
}

static bool mdev_is_internal_handle(struct vgpu_rs_dev *d, u32 gh)
{
	return gh && (gh == d->static_info.h_internal_client ||
		      gh == d->static_info.h_internal_device ||
		      gh == d->static_info.h_internal_subdevice);
}

/* Reject any guest handle targeting another VM's or host's 0xc1dXxxxx root prefix (Astra #4). */
static bool mdev_is_foreign_root_handle(struct vgpu_rs_mdev *m, u32 gh)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 pfx = gh & 0xffff0000u;

	if (!gh)
		return false;
	if (mdev_is_internal_handle(d, gh))
		return false;
	/* Host client is 0xc1d00001; guest VMs use 0xc1d1xxxx..0xc1dfxxxx.
	 * Guest-visible roots always use 0xc1d0xxxx (remapped via HandleMap to m->handle_prefix).
	 * A raw 0xc1d1xxxx..0xc1dfxxxx from a guest is never a valid guest handle — reject it! */
	if (pfx >= 0xc1d10000u && pfx <= 0xc1df0000u)
		return true;
	if (gh == d->host_client) {
		/* Allow only if this VM itself owns guest handle 0xc1d00001 in HandleMap (remapped to 0xc1d<vm>0001). */
		u32 hh = 0;
		bool owned;
		mutex_lock(&d->heap_lock);
		owned = (vgpu_handlemap_lookup(d->hmap, m->vm_id, m->generation, gh, &hh, NULL) == VGPU_OK);
		mutex_unlock(&d->heap_lock);
		return !owned;
	}
	return false;
}

static u32 mdev_remap_handle_in(struct vgpu_rs_mdev *m, u32 gh)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 hh = 0;
	int rc;

	if (!gh)
		return 0;
	if (mdev_is_internal_handle(d, gh))
		return gh;
	mutex_lock(&d->heap_lock);
	rc = vgpu_handlemap_lookup(d->hmap, m->vm_id, m->generation, gh, &hh, NULL);
	mutex_unlock(&d->heap_lock);
	if (rc == VGPU_OK)
		return hh;
	/* Never let a miss pass through a foreign 0xc1dXxxxx root handle (Astra #4). */
	if (mdev_is_foreign_root_handle(m, gh))
		return 0u;
	return gh;
}

static bool mdev_internal_ctrl_allowed(u32 cmd)
{
	u32 cls = cmd & 0xffff0000u;
	/* OpenRM 570.144 legitimately issues NV0000/NV0080/NV2080 discovery & internal
	 * subdevice CTRLs on hInternalClient during boot and UVM init; block all other
	 * classes (e.g. foreign channel/ctx/display/debug classes) on hInternalClient. */
	return cls == 0x20800000u || cls == 0x00800000u || cls == 0x00000000u;
}

static void guest_handle_one_rpc(struct vgpu_rs_mdev *m, u32 fn, u32 rpc_seq,
				 u8 *payload, size_t payload_len)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 rpc_res = 0;
	size_t rsp_len = 0;

	/* Any RM RPC may allocate/free/rebind VAS or page tables. */
	atomic_set(&m->pt_vram_dirty, 1);
	int rc;

	m->rpc_count++;

	switch (fn) {
	case RPC_FN_GSP_SET_SYS_INFO:
	case RPC_FN_SET_REGISTRY:
		/* Preboot fire-and-forget commands: GSP-RM consumes silently (no reply). */
		pr_info("vgpu_rs[vm%u]: RPC #%llu fn=%u (preboot len=%zu) -> consumed silently\n",
			m->vm_id, m->rpc_count, fn, payload_len);
		return;

	case RPC_FN_SET_GUEST_SYS_INFO:
		pr_info("vgpu_rs[vm%u]: RPC #%llu fn=1 (SET_GUEST_SYSTEM_INFO len=%zu) -> ACK OK\n",
			m->vm_id, m->rpc_count, payload_len);
		guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
		return;

	case RPC_FN_UPDATE_BAR_PDE:
		if (payload_len >= 24) {
			u32 bar_type = get_unaligned_le32(payload + 0);
			u64 entry = get_unaligned_le64(payload + 8);
			u64 shift = get_unaligned_le64(payload + 16);

			pr_info("vgpu_rs[vm%u]: RPC #%llu UPDATE_BAR_PDE type=%u entry=0x%llx shift=%llu\n",
				m->vm_id, m->rpc_count, bar_type, entry, shift);
			if (bar_type == 1u) {
				WRITE_ONCE(m->bar2_pd3e, entry);
			} else if (bar_type == 0u || bar_type == 2u) {
				WRITE_ONCE(m->bar1_pd3e, entry);
			}
		}
		guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
		return;

	case RPC_FN_UNLOAD_GUEST:
		pr_info("vgpu_rs[vm%u]: RPC #%llu fn=47 (UNLOADING_GUEST_DRIVER) -> freeing VM clients\n",
			m->vm_id, m->rpc_count);
		WRITE_ONCE(m->bar1_pd3e, 0);
		guest_free_all_root_clients(m);
		guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
		return;

	case RPC_FN_GET_GSP_STATIC_INFO: {
		/* Serve directly from the validated host boot snapshot (Astra #26: eliminates unused cache
		 * and redundant firmware round trip per VM). */
		if (d->static_info_raw && d->static_info_raw_len >= 1656u &&
		    d->static_info_raw_len <= VGPU_RX_BUF_SIZE - 0x100u) {
			rsp_len = d->static_info_raw_len;
			memcpy(m->rpc_rsp_buf, d->static_info_raw, rsp_len);
		} else {
			rc = vgpu_rs_host_raw_rpc(d, fn, payload, payload_len, &rpc_res,
						  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
			if (rc != VGPU_OK || rpc_res != 0 || rsp_len < 1656u) {
				pr_warn("vgpu_rs[vm%u]: fn=65 live forward rc=%d res=0x%x len=%zu\n",
					m->vm_id, rc, rpc_res, rsp_len);
				guest_post_status_record(m, fn, rpc_res ? rpc_res : 0x1fu, rpc_seq,
							 m->rpc_rsp_buf, rsp_len);
				return;
			}
		}
		/* Patch fbRegionInfoParams (offset 344, 776 B) -> single ISO-capable slice [0 .. slice.size - 1] */
		memset(m->rpc_rsp_buf + 344, 0, 776);
		put_unaligned_le32(1u, m->rpc_rsp_buf + 344);
		put_unaligned_le64(0ULL, m->rpc_rsp_buf + 344 + 8);
		put_unaligned_le64(m->slice.size - 1ULL, m->rpc_rsp_buf + 344 + 16);
		put_unaligned_le64(0ULL, m->rpc_rsp_buf + 344 + 24);
		put_unaligned_le32(0u, m->rpc_rsp_buf + 344 + 32);
		m->rpc_rsp_buf[344 + 36] = 0; /* supportCompressed */
		m->rpc_rsp_buf[344 + 37] = 1; /* supportISO */
		m->rpc_rsp_buf[344 + 38] = 0; /* bProtected */
		/* Patch fb_length (1224), bar1PdeBase (1536), bar2PdeBase (1544) */
		put_unaligned_le64(m->slice.size, m->rpc_rsp_buf + 1224);
		put_unaligned_le64(m->slice.size - 0x200000ULL, m->rpc_rsp_buf + 1536);
		put_unaligned_le64(m->slice.size - 0x1ff000ULL, m->rpc_rsp_buf + 1544);
		/* Patch usable/reserved WPR bounds inside slice */
		put_unaligned_le64(m->slice.size - (16ULL << 20), m->rpc_rsp_buf + 1640);
		put_unaligned_le64(m->slice.size - (1ULL << 20), m->rpc_rsp_buf + 1648);
		pr_info("vgpu_rs[vm%u]: RPC #%llu fn=65 (GET_GSP_STATIC_INFO req=%zu rsp=%zu) -> patched fb=%llu MiB\n",
			m->vm_id, m->rpc_count, payload_len, rsp_len, m->slice.size >> 20);
		guest_post_status_record(m, fn, 0, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_ALLOC_MEMORY: {
		u32 hc, hcls, pg_cnt, host_hc, i;
		u8 *tx = m->rpc_tx_host_buf;
		bool ok = true;

		if (!tx || payload_len < 56u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hc = get_unaligned_le32(payload + 0);
		hcls = get_unaligned_le32(payload + 12);
		pg_cnt = get_unaligned_le32(payload + 40);
		host_hc = mdev_remap_handle_in(m, hc);
		if ((hc && !host_hc) || pg_cnt > (payload_len - 56u) / 8u) {
			pr_warn("vgpu_rs[vm%u]: ALLOC_MEM REJECTED hc=0x%x cls=0x%x pg_cnt=%u len=%zu\n",
				m->vm_id, hc, hcls, pg_cnt, payload_len);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}

		/* Translate into separate host request buffer; fail-closed on ANY entry error (Astra #2). */
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(host_hc, tx + 0);
		for (i = 0; i < pg_cnt; i++) {
			u64 p = get_unaligned_le64(tx + 56u + (size_t)i * 8u);
			if (hcls == 0x82u) { /* NV01_MEMORY_LIST_FBMEM */
				u64 host_fb = m->slice.base + p;
				if (host_fb < m->slice.base ||
				    !mdev_fbheap_in_slice(d, &m->slice, host_fb, 0x1000u)) {
					ok = false;
					break;
				}
				put_unaligned_le64(host_fb, tx + 56u + (size_t)i * 8u);
			} else if (hcls == 0x81u) { /* NV01_MEMORY_LIST_SYSTEM */
				u64 hpa = 0;
				if (mdev_pin_gpa(m, p, &hpa)) {
					ok = false;
					break;
				}
				put_unaligned_le64(hpa, tx + 56u + (size_t)i * 8u);
			} else if (pg_cnt > 0) {
				ok = false;
				break;
			}
		}
		if (!ok) {
			pr_warn("vgpu_rs[vm%u]: ALLOC_MEM translation failed cls=0x%x pg=%u/%u — blocked\n",
				m->vm_id, hcls, i, pg_cnt);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (rsp_len >= 4)
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_GSP_RM_ALLOC: {
		u32 hc = payload_len >= 16 ? get_unaligned_le32(payload + 0) : 0;
		u32 hp = payload_len >= 16 ? get_unaligned_le32(payload + 4) : 0;
		u32 ho = payload_len >= 16 ? get_unaligned_le32(payload + 8) : 0;
		u32 hcls = payload_len >= 16 ? get_unaligned_le32(payload + 12) : 0;
		u32 host_hc = hc, host_hp = hp, host_ho = ho;
		u32 saved_ev_hc = 0, saved_ev_src = 0, saved_dev_share = 0, saved_ret_hc = 0;
		u32 saved_cflags = 0;
		bool patched_cflags = false;
		u8 saved_descs[6][24];
		u8 *tx = m->rpc_tx_host_buf;
		bool is_chan = (hcls == 0xc56fu || hcls == 0xc46fu || hcls == 0xc36fu);
		bool is_event = (hcls == 0x0005u || hcls == 0x0078u ||
				 hcls == 0x0079u || hcls == 0x007eu || hcls == 0x83deu);

		if (!tx || payload_len < 16u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}

		/* Headless vGPU has no physical display outputs: return NV_ERR_NOT_SUPPORTED (0x56)
		 * on display engine / core channel allocations so nvidia-modeset / nvidia-drm do not
		 * hold drm_global_mutex waiting on 0xc67d progress. */
		if (hcls == 0xc670u || hcls == 0xc67du || hcls == 0xc372u) {
			if (payload_len >= 20)
				put_unaligned_le32(0x56u, payload + 16);
			guest_post_status_record(m, fn, 0x56u, rpc_seq, payload, payload_len);
			return;
		}

		memcpy(tx, payload, payload_len);

		/* Disjoint client handle prefix per VM so VM1 and VM2 never collide */
		if (hcls == 0x0000u && payload_len >= 32) {
			if (!guest_has_root_slot(m)) {
				pr_warn("vgpu_rs[vm%u]: root client table full — rejecting ALLOC_ROOT\n", m->vm_id);
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			if (hc) {
				u32 pfx = hc & 0xffff0000u;
				/* Guest root handles live in 0xc1d0xxxx (including 0xc1d00001) and are
				 * unconditionally rewritten into this VM's disjoint prefix (0xc1d<vm>xxxx).
				 * Reject forged cross-VM prefixes (0xc1d1..0xc1df) and internal GSP handles. */
				if ((pfx >= 0xc1d10000u && pfx <= 0xc1df0000u) ||
				    mdev_is_internal_handle(d, hc)) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				host_hc = (hc & 0x0000ffffu) | m->handle_prefix;
				host_hp = host_hc;
				host_ho = host_hc;
				put_unaligned_le32(host_hc, tx + 0);
				put_unaligned_le32(host_hp, tx + 4);
				put_unaligned_le32(host_ho, tx + 8);
				if (payload_len >= 36)
					put_unaligned_le32(host_hc, tx + 32);
			}
		} else {
			host_hc = mdev_remap_handle_in(m, hc);
			host_hp = mdev_remap_handle_in(m, hp);
			if ((hc && !host_hc) || (hp && !host_hp)) {
				pr_warn("vgpu_rs[vm%u]: ALLOC foreign handle blocked cls=0x%x hc=0x%x hp=0x%x\n",
					m->vm_id, hcls, hc, hp);
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			put_unaligned_le32(host_hc, tx + 0);
			put_unaligned_le32(host_hp, tx + 4);
			if (hcls == 0x0080u && payload_len >= 40) {
				saved_dev_share = get_unaligned_le32(tx + 36);
				if (saved_dev_share) {
					u32 rh = mdev_remap_handle_in(m, saved_dev_share);
					if (!rh) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, tx + 36);
				}
			}
			if (hcls == 0xc574u && payload_len >= 36) {
				saved_ret_hc = get_unaligned_le32(tx + 32);
				if (saved_ret_hc) {
					u32 rh = mdev_remap_handle_in(m, saved_ret_hc);
					if (!rh) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, tx + 32);
				}
			}
			if (is_event && payload_len >= 40) {
				saved_ev_hc = get_unaligned_le32(tx + 32);
				saved_ev_src = get_unaligned_le32(tx + 36);
				if (saved_ev_hc) {
					u32 rh = mdev_remap_handle_in(m, saved_ev_hc);
					if (!rh) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, tx + 32);
				}
				if (saved_ev_src) {
					u32 rh = mdev_remap_handle_in(m, saved_ev_src);
					if (!rh) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, tx + 36);
				}
			}
			if (is_chan) {
				static const u32 offs[6] = { 144, 168, 192, 216, 248, 272 };
				static const char *const names[6] = {
					"inst", "userd", "ramfc", "mthd", "errN", "eccN"
				};
				u32 vm_upg_off = (m->vm_id > 1u) ? ((m->vm_id - 1u) * 16u) : 0u;
				bool has_slot = false;
				u32 k;

				if (payload_len < 32u + 296u) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				/* Reserve channel tracking capacity BEFORE forwarding to GSP (Astra #13). */
				mutex_lock(&m->chan_lock);
				for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
					if (!m->chans[k].active) {
						has_slot = true;
						break;
					}
				}
				mutex_unlock(&m->chan_lock);
				if (!has_slot) {
					pr_warn("vgpu_rs[vm%u]: channel table full — rejecting ALLOC 0x%x\n",
						m->vm_id, hcls);
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				saved_cflags = get_unaligned_le32(tx + 32 + 20);
				if (vm_upg_off && (saved_cflags & 0x200000u)) {
					u32 upg = (saved_cflags >> 12) & 0x1ffu;
					u32 host_upg = (upg + vm_upg_off) & 0x1ffu;
					u32 host_cflags = (saved_cflags & ~0x001ff000u) | (host_upg << 12);
					put_unaligned_le32(host_cflags, tx + 32 + 20);
					patched_cflags = true;
				}
				/* Fail-closed if ANY channel descriptor fails translation (Astra #2). */
				for (k = 0; k < 6; k++) {
					u8 *dp = tx + 32 + offs[k];
					memcpy(saved_descs[k], dp, 24);
					if (mdev_translate_mem_desc(m, dp, names[k]) != 0) {
						pr_warn("vgpu_rs[vm%u]: chan ALLOC descriptor %s failed — blocked\n",
							m->vm_id, names[k]);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
				}
			}
			if (hcls == 0xc797u || hcls == 0xc7c0u || hcls == 0xc7b5u ||
			    hcls == 0xc597u || hcls == 0xc5c0u || hcls == 0xc5b5u) {
				bool is_gemul = false;
				u32 ck;
				mutex_lock(&m->chan_lock);
				for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
					if (m->chans[ck].active && m->chans[ck].is_golden_emul &&
					    m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
						is_gemul = true;
						break;
					}
				}
				mutex_unlock(&m->chan_lock);
				if (is_gemul) {
					m->emul_golden_hc = hc;
					m->emul_golden_ho = ho;
					if (payload_len >= 20)
						put_unaligned_le32(0u, payload + 16);
					guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
					return;
				}
				mdev_sync_all_vas(m);
				mutex_lock(&m->chan_lock);
				if (hcls == 0xc7b5u || hcls == 0xc5b5u) {
					for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
						if (m->chans[ck].active && !m->chans[ck].is_phys_ce &&
						    m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
							m->chans[ck].is_ce_chan = true;
							m->chans[ck].ce_subch_mask |= BIT(4);
							if (!m->chans[ck].has_gr_obj)
								m->chans[ck].ce_subch_mask |= BIT(0);
							break;
						}
					}
				} else if (hcls == 0xc797u || hcls == 0xc7c0u ||
					   hcls == 0xc597u || hcls == 0xc5c0u) {
					for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
						if (m->chans[ck].active && !m->chans[ck].is_phys_ce &&
						    m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
							m->chans[ck].has_gr_obj = true;
							m->chans[ck].ce_subch_mask &= ~BIT(0);
							break;
						}
					}
				}
				mutex_unlock(&m->chan_lock);
			}
		}

		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			pr_warn("vgpu_rs[vm%u]: ALLOC cls=0x%x host_rpc rc=%d\n", m->vm_id, hcls, rc);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (hcls == 0x0000u && rsp_len >= 20 && get_unaligned_le32(m->rpc_rsp_buf + 16) == 0) {
			u32 chosen = rsp_len >= 36 ? get_unaligned_le32(m->rpc_rsp_buf + 32) : host_hc;
			int hrc;
			if (!chosen)
				chosen = host_hc;
			mutex_lock(&d->heap_lock);
			hrc = vgpu_handlemap_insert(d->hmap, m->vm_id, m->generation, hc, chosen, hcls);
			mutex_unlock(&d->heap_lock);
			if (hrc != VGPU_OK || !guest_track_root_client(m, chosen)) {
				pr_err("vgpu_rs[vm%u]: HandleMap/root tracking full for 0x%x — freeing\n",
				       m->vm_id, chosen);
				vgpu_rs_host_free_object(d, chosen, chosen, chosen);
				if (hrc == VGPU_OK) {
					mutex_lock(&d->heap_lock);
					vgpu_handlemap_remove(d->hmap, m->vm_id, m->generation, hc, NULL);
					mutex_unlock(&d->heap_lock);
				}
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			/* Restore guest's expected handle in reply */
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(hc, m->rpc_rsp_buf + 4);
			put_unaligned_le32(hc, m->rpc_rsp_buf + 8);
			if (rsp_len >= 36)
				put_unaligned_le32(hc, m->rpc_rsp_buf + 32);
		} else if (rsp_len >= 20) {
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(hp, m->rpc_rsp_buf + 4);
			if (hcls == 0x0080u && saved_dev_share && rsp_len >= 40)
				put_unaligned_le32(saved_dev_share, m->rpc_rsp_buf + 36);
			if (hcls == 0xc574u && saved_ret_hc && rsp_len >= 36)
				put_unaligned_le32(saved_ret_hc, m->rpc_rsp_buf + 32);
			if (is_event && rsp_len >= 40) {
				if (saved_ev_hc)
					put_unaligned_le32(saved_ev_hc, m->rpc_rsp_buf + 32);
				if (saved_ev_src)
					put_unaligned_le32(saved_ev_src, m->rpc_rsp_buf + 36);
			}
			if (is_chan && rsp_len >= 32 + 296) {
				static const u32 offs[6] = { 144, 168, 192, 216, 248, 272 };
				u32 k;
				if (patched_cflags)
					put_unaligned_le32(saved_cflags, m->rpc_rsp_buf + 32 + 20);
				for (k = 0; k < 6; k++)
					memcpy(m->rpc_rsp_buf + 32 + offs[k], saved_descs[k], 24);

				if (get_unaligned_le32(m->rpc_rsp_buf + 16) == 0) {
					struct vgpu_guest_chan *bound_ch = NULL;
					mutex_lock(&m->chan_lock);
					for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
						if (!m->chans[k].active) {
							struct vgpu_guest_chan *ch = &m->chans[k];
							unsigned long pflags;
							u32 cflags = get_unaligned_le32(m->rpc_rsp_buf + 32 + 20);
							u32 hvas = get_unaligned_le32(m->rpc_rsp_buf + 32 + 28);
							u32 uidx = (cflags >> 8) & 7u;
							u32 upg = (cflags >> 12) & 0x1ffu;
							u64 ubase = get_unaligned_le64(saved_descs[1] + 0);
							u32 uas = get_unaligned_le32(saved_descs[1] + 16);

							/* Populate complete record BEFORE setting active = true (Astra #13). */
							spin_lock_irqsave(&m->pdb_lock, pflags);
							memset(ch, 0, sizeof(*ch));
							ch->is_phys_ce = ((cflags & 0x800000u) != 0);
							ch->hc = hc;
							ch->ho = ho;
							ch->flags = cflags;
							ch->h_vaspace = hvas;
							ch->cid = get_unaligned_le32(m->rpc_rsp_buf + 32 + 132);
							ch->gp_offset = get_unaligned_le64(m->rpc_rsp_buf + 32 + 8);
							ch->gp_entries = get_unaligned_le32(m->rpc_rsp_buf + 32 + 16);
							ch->inst_base = get_unaligned_le64(saved_descs[0] + 0);
							ch->inst_is_sys = (get_unaligned_le32(saved_descs[0] + 16) == 1u);
							ch->errn_base = get_unaligned_le64(saved_descs[4] + 0);
							ch->errn_is_sys = (get_unaligned_le32(saved_descs[4] + 16) == 1u);
							ch->userd_base = ubase;
							ch->userd_alt = (ubase & ~0xfffULL) + ((u64)upg << 12) + ((u64)uidx * 0x200ULL);
							ch->userd_is_sys = (uas == 1u);
							ch->active = true;
							spin_unlock_irqrestore(&m->pdb_lock, pflags);
							if (!ch->is_phys_ce)
								bound_ch = ch;
							break;
						}
					}
					if (bound_ch)
						mdev_query_and_bind_token(m, bound_ch, host_hc);
					mutex_unlock(&m->chan_lock);
				}
			}
		}
		if (hcls == 0xc797u && hp == 0xbaba0045u && rsp_len >= 20 &&
		    get_unaligned_le32(m->rpc_rsp_buf + 16) == 0) {
			u32 gk;
			mutex_lock(&g_golden_lock);
			if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
				for (gk = 0; gk < 3u; gk++) {
					u64 sz = g_golden_bufs[gk].sz;
					if (!sz || sz > (2ULL << 20) || !g_golden_bufs[gk].gpa)
						continue;
					kvfree(g_golden_bufs[gk].data);
					g_golden_bufs[gk].snap_len = 0;
					g_golden_bufs[gk].data = kvzalloc(sz, GFP_KERNEL);
					if (g_golden_bufs[gk].data) {
						u32 nz = 0, w;
						u32 *dw = (u32 *)g_golden_bufs[gk].data;
						g_golden_bufs[gk].snap_len = (size_t)sz;
						mdev_guest_mem_rw(m, g_golden_bufs[gk].gpa,
								  g_golden_bufs[gk].is_sys,
								  g_golden_bufs[gk].data, sz, false);
						for (w = 0; w < sz / 4u; w++)
							if (dw[w])
								nz++;
						if (nz == 0 && g_golden_bufs[gk].is_sys && g_golden_bufs[gk].host_dma) {
							struct vgpu_contig_entry *cb;
							/* Synchronize contig_list traversal under pin_lock (Astra #19). */
							mutex_lock(&m->pin_lock);
							list_for_each_entry(cb, &m->contig_list, lnode) {
								if ((u64)cb->dma == g_golden_bufs[gk].host_dma &&
								    cb->size >= sz) {
									memcpy(g_golden_bufs[gk].data, cb->cpu, sz);
									break;
								}
							}
							mutex_unlock(&m->pin_lock);
							for (w = 0; w < sz / 4u; w++)
								if (dw[w])
									nz++;
							if (nz > 0)
								mdev_guest_mem_rw(m, g_golden_bufs[gk].gpa, true,
										  g_golden_bufs[gk].data, sz, true);
						}
						pr_info("vgpu_rs[vm%u]: snapshotted golden bid=%u sz=0x%llx nz_dw=%u\n",
							m->vm_id, g_golden_bufs[gk].bid, sz, nz);
					}
				}
				g_golden_ctx_done = true;
			}
			mutex_unlock(&g_golden_lock);
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_GSP_RM_CONTROL: {
		u32 hc, ho, cmd, host_hc, host_ho;
		u32 saved_p_hc = 0, saved_p_chc = 0;
		u64 saved_promote_pa[16];
		u32 saved_promote_cnt = 0;
		u64 saved_vas_pa[6];
		u32 saved_vas_ap[6];
		u32 saved_vas_cnt = 0;
		struct vgpu_pt_node *saved_vas_nodes[6] = { NULL };
		u64 *saved_fb_ptes = NULL;
		u32 saved_fb_cnt = 0;
		u64 saved_fb_q = 0, saved_fb_shm = 0;
		u32 saved_fb_hc = 0, saved_fb_ho = 0;
		u32 saved_gr_hc = 0;
		u32 saved_gr_hc_off = 0;
		struct vgpu_singleton_slot *sgl_claim = NULL;
		struct vgpu_singleton_slot *sgl_unreg = NULL;
		bool sgl_was_unclaimed = false;
		u8 *tx = m->rpc_tx_host_buf;

		if (!tx || payload_len < 12u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hc = get_unaligned_le32(payload + 0);
		ho = get_unaligned_le32(payload + 4);
		cmd = get_unaligned_le32(payload + 8);
		if (mdev_is_internal_handle(d, hc) && !mdev_internal_ctrl_allowed(cmd)) {
			pr_warn("vgpu_rs[vm%u]: BLOCKED internal CTRL cmd=0x%08x on hInternalClient\n",
				m->vm_id, cmd);
			guest_post_status_record(m, fn, 0x56u, rpc_seq, payload, payload_len);
			return;
		}
		host_hc = mdev_remap_handle_in(m, hc);
		host_ho = mdev_remap_handle_in(m, ho);
		if ((hc && !host_hc) || (ho && !host_ho)) {
			pr_warn("vgpu_rs[vm%u]: CTRL foreign handle blocked cmd=0x%08x hc=0x%x ho=0x%x\n",
				m->vm_id, cmd, hc, ho);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}

		/* Transactional one-shot global singletons (0x20800afe / 0x20800a9f, Astra #24). */
		if (cmd == 0x20800afeu || cmd == 0x20800a9fu) {
			struct vgpu_singleton_slot *slot = (cmd == 0x20800afeu) ? &g_sgl_0afe : &g_sgl_0a9f;
			bool emulate_ok = false;
			bool fail_busy = false;
			mutex_lock(&g_singleton_lock);
			if (slot->state == VGPU_SGL_ACTIVE) {
				emulate_ok = true;
			} else if (slot->state == VGPU_SGL_UNCLAIMED) {
				slot->state = VGPU_SGL_PENDING;
				slot->owner_vm_id = m->vm_id;
				slot->owner_gen = m->generation;
				sgl_claim = slot;
				sgl_was_unclaimed = true;
			} else {
				/* PENDING by another VM or QUARANTINED */
				emulate_ok = (slot->state == VGPU_SGL_PENDING);
				fail_busy = (slot->state == VGPU_SGL_QUARANTINED);
			}
			mutex_unlock(&g_singleton_lock);
			if (fail_busy) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			if (emulate_ok) {
				if (payload_len >= 16)
					put_unaligned_le32(0u, payload + 12);
				guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
				return;
			}
		}
		/* Global hardware-singleton UVM fault & access-counter buffers
		 * (0a9b/9c replayable fault, 0a9d/9e shadow fault, 0a1d/1e access counter).
		 * In multi-tenant vGPU, never register any tenant's guest DMA buffer onto
		 * GSP's global hInternalSubdevice (which causes cross-VM fault leakage,
		 * stale-DMA IO_PAGE_FAULTs on VM kill -9, and 0x56 re-registration failures
		 * after driver unload). Emulate cleanly locally for every VM. */
		if (cmd == 0x20800a9bu || cmd == 0x20800a9du || cmd == 0x20800a1du ||
		    cmd == 0x20800a9cu || cmd == 0x20800a9eu || cmd == 0x20800a1eu) {
			if (payload_len >= 16)
				put_unaligned_le32(0u, payload + 12);
			pr_debug("vgpu_rs[vm%u]: emulated UVM global buffer cmd=0x%08x\n",
				 m->vm_id, cmd);
			guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
			return;
		}

		/* Build host-facing request in separate buffer so error replies never leak host addrs (Astra #2). */
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(host_hc, tx + 0);
		put_unaligned_le32(host_ho, tx + 4);

		if (cmd == 0x90f10106u) {
			u8 *p = tx + 24;
			u64 va_lo;
			u32 num, k;
			bool ok = true;

			if (payload_len < 24u + 40u) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			va_lo = get_unaligned_le64(p + 16);
			num = get_unaligned_le32(p + 32);
			if (num > 6u || 24u + 40u + (size_t)num * 24u > payload_len) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			mutex_lock(&m->pt_lock);
			for (k = 0; k < num; k++) {
				u8 *lv = p + 40u + (size_t)k * 24u;
				u64 gpa = get_unaligned_le64(lv + 0);
				u32 ap = get_unaligned_le32(lv + 16);
				u8 pshift = lv[20];
				u8 lvl = (pshift == 47u) ? 3u :
					 (pshift == 38u) ? 2u :
					 (pshift == 29u) ? 1u : 0u;
				bool is_sys = (ap == 4u || ap == 5u);
				struct vgpu_pt_node *nd;

				saved_vas_pa[k] = gpa;
				saved_vas_ap[k] = ap;
				saved_vas_cnt = k + 1u;
				nd = mdev_pt_get_or_alloc(m, gpa, is_sys, lvl);
				saved_vas_nodes[k] = nd;
				if (!nd) {
					ok = false;
					break;
				}
				memset(nd->cpu, 0, 4096);
				nd->hash_valid = false;
				nd->reserved_slot = -1;
				put_unaligned_le64((u64)nd->dma, lv + 0);
				put_unaligned_le32(4u, lv + 16); /* GMMU_APERTURE_SYS_COH */
			}
			if (ok) {
				for (k = 0; k + 1u < saved_vas_cnt; k++) {
					u8 pshift = p[40u + (size_t)k * 24u + 20u];
					u32 mask = (pshift == 47u) ? 3u : 0x1ffu;
					u32 idx = (u32)((va_lo >> pshift) & mask);
					((u64 *)saved_vas_nodes[k]->cpu)[idx] =
						mdev_encode_sys_pde4k(0ULL, saved_vas_nodes[k + 1u]->dma);
				}
				if (saved_vas_cnt > 0 && saved_vas_nodes[saved_vas_cnt - 1u]) {
					u8 lshift = p[40u + (size_t)(saved_vas_cnt - 1u) * 24u + 20u];
					u32 lmask = (lshift == 47u) ? 3u : 0x1ffu;
					saved_vas_nodes[saved_vas_cnt - 1u]->reserved_slot =
						(s32)((va_lo >> lshift) & lmask);
				}
				wmb();
			}
			mutex_unlock(&m->pt_lock);
			if (!ok) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
		}
		if ((cmd == 0x2080012bu || cmd == 0x2080012cu || cmd == 0x2080012du) &&
		    payload_len >= 24 + 16) {
			u8 *p = tx + 24;
			saved_p_hc = get_unaligned_le32(p + 4);
			saved_p_chc = get_unaligned_le32(p + 12);
			if (saved_p_hc) {
				u32 rh = mdev_remap_handle_in(m, saved_p_hc);
				if (!rh) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, p + 4);
			}
			if (saved_p_chc) {
				u32 rh = mdev_remap_handle_in(m, saved_p_chc);
				if (!rh) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, p + 12);
			}

			if (cmd == 0x2080012bu && payload_len >= 24 + 48) {
				u32 cnt = get_unaligned_le32(p + 40);
				u32 ch_ho = get_unaligned_le32(p + 16);
				bool is_golden_promote = false;
				bool golden_emul = false;
				u32 k;

				if (cnt > 16u || 24u + 48u + (size_t)cnt * 32u > payload_len) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				saved_promote_cnt = cnt;
				for (k = 0; k < cnt; k++) {
					u16 bid = get_unaligned_le16(p + 48u + (size_t)k * 32u + 28u);
					if (bid == 10u || bid == 11u)
						is_golden_promote = true;
				}
				if (ch_ho == 0xbaba0045u && is_golden_promote) {
					u32 copied = 0;
					mutex_lock(&g_golden_lock);
					if (g_golden_ctx_done) {
						golden_emul = true;
						for (k = 0; k < cnt; k++) {
							u8 *e = p + 48u + (size_t)k * 32u;
							u64 gpa = get_unaligned_le64(e + 0);
							u64 esz = get_unaligned_le64(e + 16);
							u32 pattr = get_unaligned_le32(e + 24);
							u16 bid = get_unaligned_le16(e + 28);
							if (bid >= 9u && bid <= 11u && gpa && esz) {
								u32 idx = bid - 9u;
								/* Use immutable snap_len to prevent OOB read (Astra #7). */
								if (g_golden_bufs[idx].data &&
								    g_golden_bufs[idx].snap_len == (size_t)esz) {
									mdev_guest_mem_rw(m, gpa, (pattr & 0x3u) != 0u,
											  g_golden_bufs[idx].data,
											  g_golden_bufs[idx].snap_len, true);
									copied++;
								}
							}
						}
					} else if (g_golden_owner_vm_id == 0u) {
						g_golden_owner_vm_id = m->vm_id;
					}
					mutex_unlock(&g_golden_lock);
					if (golden_emul) {
						mutex_lock(&m->chan_lock);
						for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
							if (m->chans[k].active && m->chans[k].ho == ch_ho)
								m->chans[k].is_golden_emul = true;
						}
						mutex_unlock(&m->chan_lock);
						if (payload_len >= 16)
							put_unaligned_le32(0u, payload + 12);
						pr_info("vgpu_rs[vm%u]: emulated golden PROMOTE_CTX ho=0x%x (copied %u global bufs)\n",
							m->vm_id, ch_ho, copied);
						guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
						return;
					}
				}
				/* Fail-closed if ANY PROMOTE_CTX buffer fails translation (Astra #2). */
				for (k = 0; k < cnt; k++) {
					u8 *e = p + 48u + (size_t)k * 32u;
					u64 gpa = get_unaligned_le64(e + 0);
					u64 esz = get_unaligned_le64(e + 16);
					u32 pattr = get_unaligned_le32(e + 24);
					u16 bid = get_unaligned_le16(e + 28);
					u64 hdma_out = 0;
					saved_promote_pa[k] = gpa;
					if (gpa && esz) {
						if ((pattr & 0x3u) == 0u) {
							u64 hfb = m->slice.base + gpa;
							if (hfb < m->slice.base ||
							    !mdev_fbheap_in_slice(d, &m->slice, hfb, esz)) {
								pr_warn("vgpu_rs[vm%u]: PROMOTE[%u] FBMEM OOB — blocked\n", m->vm_id, k);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hfb, e + 0);
						} else {
							if (mdev_pin_contig_or_dma(m, gpa, esz, "promote", &hdma_out)) {
								pr_warn("vgpu_rs[vm%u]: PROMOTE[%u] SYSMEM pin failed — blocked\n", m->vm_id, k);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hdma_out, e + 0);
						}
						if (ch_ho == 0xbaba0045u && bid >= 9u && bid <= 11u) {
							u32 idx = bid - 9u;
							mutex_lock(&g_golden_lock);
							if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
								g_golden_bufs[idx].bid = bid;
								g_golden_bufs[idx].is_sys = ((pattr & 0x3u) != 0u);
								g_golden_bufs[idx].gpa = gpa;
								g_golden_bufs[idx].host_dma = hdma_out;
								g_golden_bufs[idx].sz = esz;
							}
							mutex_unlock(&g_golden_lock);
						}
					}
				}
			}
			mdev_sync_all_vas(m);
		}
		if ((cmd == 0x20801208u || cmd == 0x20801209u || cmd == 0x2080123au) &&
		    payload_len >= 24u + 8u) {
			saved_gr_hc_off = 0u;
			saved_gr_hc = get_unaligned_le32(tx + 24u);
			if (saved_gr_hc) {
				u32 rh = mdev_remap_handle_in(m, saved_gr_hc);
				if (!rh) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, tx + 24u);
			}
		}
		if (cmd == 0x20801211u && payload_len >= 24u + 12u) {
			saved_gr_hc_off = 4u;
			saved_gr_hc = get_unaligned_le32(tx + 24u + 4u);
			if (saved_gr_hc) {
				u32 rh = mdev_remap_handle_in(m, saved_gr_hc);
				if (!rh) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, tx + 24u + 4u);
			}
		}
		if (cmd == 0x20800a56u && payload_len >= 24u + 88u) {
			u8 *p = tx + 24;
			u32 xid = get_unaligned_le32(p + 0);
			pr_warn("vgpu_rs[vm%u]: OOB_XID xid=%u msg='%.80s'\n",
				m->vm_id, xid, (const char *)(p + 4));
		}
		if (cmd == 0x20800a1du) {
			u8 *p = tx + 24;
			u32 k;
			bool ok = (payload_len >= 24u + 520u);
			if (ok) {
				saved_fb_ptes = kmalloc_array(64u, sizeof(u64), GFP_KERNEL);
				if (!saved_fb_ptes) {
					ok = false;
				} else {
					saved_fb_cnt = 64u;
					for (k = 0; k < 64u; k++) {
						u64 gpa = get_unaligned_le64(p + 8u + (size_t)k * 8u);
						u64 hdma = 0;
						saved_fb_ptes[k] = gpa;
						if (gpa) {
							if (mdev_pin_gpa(m, gpa, &hdma)) {
								ok = false;
								break;
							}
							put_unaligned_le64(hdma, p + 8u + (size_t)k * 8u);
						}
					}
				}
			}
			if (!ok) {
				kfree(saved_fb_ptes);
				if (sgl_claim && sgl_was_unclaimed) {
					mutex_lock(&g_singleton_lock);
					if (sgl_claim->owner_vm_id == m->vm_id && sgl_claim->state == VGPU_SGL_PENDING) {
						sgl_claim->state = VGPU_SGL_UNCLAIMED;
						sgl_claim->owner_vm_id = 0;
					}
					mutex_unlock(&g_singleton_lock);
				}
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
		}
		if (cmd == 0x20800a9bu) {
			u8 *p = tx + 24;
			u32 k;
			bool ok = (payload_len >= 24u + 2064u);
			if (ok) {
				saved_fb_hc = get_unaligned_le32(p + 0);
				saved_fb_ho = get_unaligned_le32(p + 4);
				if (saved_fb_hc) {
					u32 rh = mdev_remap_handle_in(m, saved_fb_hc);
					if (!rh)
						ok = false;
					else
						put_unaligned_le32(rh, p + 0);
				}
				if (ok && saved_fb_ho) {
					u32 rh = mdev_remap_handle_in(m, saved_fb_ho);
					if (!rh)
						ok = false;
					else
						put_unaligned_le32(rh, p + 4);
				}
			}
			if (ok) {
				saved_fb_ptes = kmalloc_array(256u, sizeof(u64), GFP_KERNEL);
				if (!saved_fb_ptes) {
					ok = false;
				} else {
					saved_fb_cnt = 256u;
					for (k = 0; k < 256u; k++) {
						u64 gpa = get_unaligned_le64(p + 16u + (size_t)k * 8u);
						u64 hdma = 0;
						saved_fb_ptes[k] = gpa;
						if (gpa) {
							if (mdev_pin_gpa(m, gpa, &hdma)) {
								ok = false;
								break;
							}
							put_unaligned_le64(hdma, p + 16u + (size_t)k * 8u);
						}
					}
				}
			}
			if (!ok) {
				kfree(saved_fb_ptes);
				if (sgl_claim && sgl_was_unclaimed) {
					mutex_lock(&g_singleton_lock);
					if (sgl_claim->owner_vm_id == m->vm_id && sgl_claim->state == VGPU_SGL_PENDING) {
						sgl_claim->state = VGPU_SGL_UNCLAIMED;
						sgl_claim->owner_vm_id = 0;
					}
					mutex_unlock(&g_singleton_lock);
				}
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
		}
		if (cmd == 0x20800a9du) {
			u8 *p = tx + 24;
			u32 k;
			u64 hdma = 0;
			bool ok = (payload_len >= 24u + 24032u);
			if (ok) {
				saved_fb_q = get_unaligned_le64(p + 0);
				saved_fb_shm = get_unaligned_le64(p + 24024);
				if (saved_fb_q) {
					if (mdev_pin_gpa(m, saved_fb_q, &hdma))
						ok = false;
					else
						put_unaligned_le64(hdma, p + 0);
				}
				if (ok && saved_fb_shm) {
					if (mdev_pin_gpa(m, saved_fb_shm, &hdma))
						ok = false;
					else
						put_unaligned_le64(hdma, p + 24024);
				}
			}
			if (ok) {
				saved_fb_ptes = kmalloc_array(3000u, sizeof(u64), GFP_KERNEL);
				if (!saved_fb_ptes) {
					ok = false;
				} else {
					saved_fb_cnt = 3000u;
					for (k = 0; k < 3000u; k++) {
						u64 gpa = get_unaligned_le64(p + 16u + (size_t)k * 8u);
						saved_fb_ptes[k] = gpa;
						if (gpa) {
							if (mdev_pin_gpa(m, gpa, &hdma)) {
								ok = false;
								break;
							}
							put_unaligned_le64(hdma, p + 16u + (size_t)k * 8u);
						}
					}
				}
			}
			if (!ok) {
				kfree(saved_fb_ptes);
				if (sgl_claim && sgl_was_unclaimed) {
					mutex_lock(&g_singleton_lock);
					if (sgl_claim->owner_vm_id == m->vm_id && sgl_claim->state == VGPU_SGL_PENDING) {
						sgl_claim->state = VGPU_SGL_UNCLAIMED;
						sgl_claim->owner_vm_id = 0;
					}
					mutex_unlock(&g_singleton_lock);
				}
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
		}
		if (cmd == 0xa06f0104u || cmd == 0xa06f0103u || cmd == 0xa06c0107u)
			mdev_sync_all_vas(m);
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			/* Transactional rollback / quarantine on transport error (Astra #24). */
			if (sgl_claim && sgl_was_unclaimed) {
				mutex_lock(&g_singleton_lock);
				if (sgl_claim->owner_vm_id == m->vm_id && sgl_claim->state == VGPU_SGL_PENDING) {
					sgl_claim->state = VGPU_SGL_QUARANTINED;
				}
				mutex_unlock(&g_singleton_lock);
			}
			if (sgl_unreg) {
				mutex_lock(&g_singleton_lock);
				if (sgl_unreg->owner_vm_id == m->vm_id)
					sgl_unreg->state = VGPU_SGL_QUARANTINED;
				mutex_unlock(&g_singleton_lock);
			}
			kfree(saved_fb_ptes);
			pr_warn("vgpu_rs[vm%u]: CTRL cmd=0x%08x host_rpc rc=%d\n", m->vm_id, cmd, rc);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		{
			u32 ctrl_st = rsp_len >= 16 ? get_unaligned_le32(m->rpc_rsp_buf + 12) : 0xdead;
			if (sgl_claim && sgl_was_unclaimed) {
				mutex_lock(&g_singleton_lock);
				if (sgl_claim->owner_vm_id == m->vm_id && sgl_claim->state == VGPU_SGL_PENDING) {
					if (ctrl_st == 0u) {
						sgl_claim->state = VGPU_SGL_ACTIVE;
					} else {
						sgl_claim->state = VGPU_SGL_UNCLAIMED;
						sgl_claim->owner_vm_id = 0;
					}
				}
				mutex_unlock(&g_singleton_lock);
			}
			if (sgl_unreg) {
				mutex_lock(&g_singleton_lock);
				if (sgl_unreg->owner_vm_id == m->vm_id) {
					if (ctrl_st == 0u) {
						sgl_unreg->state = VGPU_SGL_UNCLAIMED;
						sgl_unreg->owner_vm_id = 0;
					} else {
						/* Firmware rejected unregister — keep quarantined, never transfer (Astra #24). */
						sgl_unreg->state = VGPU_SGL_QUARANTINED;
					}
				}
				mutex_unlock(&g_singleton_lock);
			}
		}
		if (rsp_len >= 12) {
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(ho, m->rpc_rsp_buf + 4);
		}
		if (saved_gr_hc && rsp_len >= 24u + saved_gr_hc_off + 4u)
			put_unaligned_le32(saved_gr_hc, m->rpc_rsp_buf + 24u + saved_gr_hc_off);
		if (cmd == 0x20800a1du && saved_fb_ptes && rsp_len >= 24u + 520u) {
			u8 *p = m->rpc_rsp_buf + 24;
			u32 k;
			for (k = 0; k < saved_fb_cnt; k++)
				put_unaligned_le64(saved_fb_ptes[k], p + 8u + (size_t)k * 8u);
		}
		if (cmd == 0x20800a9bu && rsp_len >= 24u + 2064u) {
			u8 *p = m->rpc_rsp_buf + 24;
			u32 k;
			if (saved_fb_hc)
				put_unaligned_le32(saved_fb_hc, p + 0);
			if (saved_fb_ho)
				put_unaligned_le32(saved_fb_ho, p + 4);
			if (saved_fb_ptes) {
				for (k = 0; k < saved_fb_cnt; k++)
					put_unaligned_le64(saved_fb_ptes[k], p + 16u + (size_t)k * 8u);
			}
		}
		if (cmd == 0x20800a9du && rsp_len >= 24u + 24032u) {
			u8 *p = m->rpc_rsp_buf + 24;
			u32 k;
			if (saved_fb_q)
				put_unaligned_le64(saved_fb_q, p + 0);
			if (saved_fb_shm)
				put_unaligned_le64(saved_fb_shm, p + 24024);
			if (saved_fb_ptes) {
				for (k = 0; k < saved_fb_cnt; k++)
					put_unaligned_le64(saved_fb_ptes[k], p + 16u + (size_t)k * 8u);
			}
		}
		kfree(saved_fb_ptes);
		if (cmd == 0x90f10106u && saved_vas_cnt > 0) {
			u32 k;
			for (k = 0; k < saved_vas_cnt && 24u + 40u + (size_t)(k + 1) * 24u <= rsp_len; k++) {
				u8 *lv = m->rpc_rsp_buf + 24u + 40u + (size_t)k * 24u;
				put_unaligned_le64(saved_vas_pa[k], lv + 0);
				put_unaligned_le32(saved_vas_ap[k], lv + 16);
			}
		}
		if ((cmd == 0x2080012bu || cmd == 0x2080012cu || cmd == 0x2080012du) &&
		    rsp_len >= 24 + 16) {
			u8 *p = m->rpc_rsp_buf + 24;
			u32 k;
			if (saved_p_hc)
				put_unaligned_le32(saved_p_hc, p + 4);
			if (saved_p_chc)
				put_unaligned_le32(saved_p_chc, p + 12);
			for (k = 0; k < saved_promote_cnt && 24u + 48u + (size_t)(k + 1) * 32u <= rsp_len; k++)
				put_unaligned_le64(saved_promote_pa[k], p + 48u + (size_t)k * 32u);
		}
		if ((cmd == 0xa06f0103u || cmd == 0xa06f0104u || cmd == 0xa06c0107u) &&
		    rsp_len >= 16 && get_unaligned_le32(m->rpc_rsp_buf + 12) == 0) {
			mutex_lock(&m->chan_lock);
			mdev_query_all_unbound_tokens(m);
			mutex_unlock(&m->chan_lock);
		}
		if (cmd == 0xc36f0108u && rsp_len >= 28 &&
		    get_unaligned_le32(m->rpc_rsp_buf + 12) == 0) {
			u32 tok = get_unaligned_le32(m->rpc_rsp_buf + 24);
			u32 k;
			bool found = false;
			bool is_phys = false;

			mutex_lock(&m->chan_lock);
			for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
				if (m->chans[k].active && m->chans[k].hc == hc && m->chans[k].ho == ho) {
					found = true;
					is_phys = m->chans[k].is_phys_ce;
					if (!is_phys) {
						int irc;
						mutex_lock(&d->heap_lock);
						irc = vgpu_tokenmap_insert(d->tmap, m->vm_id, m->generation, tok, tok);
						mutex_unlock(&d->heap_lock);
						if (irc == VGPU_OK) {
							m->chans[k].guest_token = tok;
							m->chans[k].work_token = tok;
						}
					} else {
						m->chans[k].work_token = tok;
					}
					break;
				}
			}
			mutex_unlock(&m->chan_lock);
			if (!found)
				pr_warn("vgpu_rs[vm%u]: work_submit_token for untracked ho=0x%x ignored\n",
					m->vm_id, ho);
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_DUP_OBJECT: {
		u32 hc, hp, hcs, r_hc, r_hp, r_hcs;
		u8 *tx = m->rpc_tx_host_buf;

		if (!tx || payload_len < 20u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hc = get_unaligned_le32(payload + 0);
		hp = get_unaligned_le32(payload + 4);
		hcs = get_unaligned_le32(payload + 12);
		r_hc = mdev_remap_handle_in(m, hc);
		r_hp = mdev_remap_handle_in(m, hp);
		r_hcs = mdev_remap_handle_in(m, hcs);
		if ((hc && !r_hc) || (hp && !r_hp) || (hcs && !r_hcs)) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(r_hc, tx + 0);
		put_unaligned_le32(r_hp, tx + 4);
		put_unaligned_le32(r_hcs, tx + 12);
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (rsp_len >= 20) {
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(hp, m->rpc_rsp_buf + 4);
			put_unaligned_le32(hcs, m->rpc_rsp_buf + 12);
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_FREE: {
		u32 hr, hp, ho, host_hr, host_hp, host_ho;
		u8 *tx = m->rpc_tx_host_buf;

		if (!tx || payload_len < 12u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hr = get_unaligned_le32(payload + 0);
		hp = get_unaligned_le32(payload + 4);
		ho = get_unaligned_le32(payload + 8);
		host_hr = mdev_remap_handle_in(m, hr);
		host_hp = mdev_remap_handle_in(m, hp);
		host_ho = mdev_remap_handle_in(m, ho);
		if ((hr && !host_hr) || (hp && !host_hp) || (ho && !host_ho)) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}

		if (m->emul_golden_ho && hr == m->emul_golden_hc && ho == m->emul_golden_ho) {
			m->emul_golden_hc = 0;
			m->emul_golden_ho = 0;
			if (payload_len >= 16)
				put_unaligned_le32(0u, payload + 12);
			guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
			return;
		}

		memcpy(tx, payload, payload_len);
		put_unaligned_le32(host_hr, tx + 0);
		put_unaligned_le32(host_hp, tx + 4);
		put_unaligned_le32(host_ho, tx + 8);
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (hr == ho) {
			u32 k;
			mutex_lock(&d->heap_lock);
			vgpu_handlemap_remove(d->hmap, m->vm_id, m->generation, hr, NULL);
			mutex_unlock(&d->heap_lock);
			for (k = 0; k < ARRAY_SIZE(m->root_clients); k++) {
				if (m->root_clients[k] == host_hr)
					m->root_clients[k] = 0;
			}
			mutex_lock(&m->chan_lock);
			for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
				if (m->chans[k].active && m->chans[k].hc == hr) {
					unsigned long pflags;
					mutex_lock(&d->heap_lock);
					if (m->chans[k].guest_token)
						vgpu_tokenmap_remove(d->tmap, m->vm_id, m->generation,
								     m->chans[k].guest_token);
					if (m->chans[k].work_token)
						vgpu_tokenmap_remove_by_host(d->tmap, m->chans[k].work_token);
					mutex_unlock(&d->heap_lock);
					spin_lock_irqsave(&m->pdb_lock, pflags);
					m->chans[k].active = false;
					spin_unlock_irqrestore(&m->pdb_lock, pflags);
				}
			}
			for (k = 0; k < ARRAY_SIZE(m->set_pd3); k++) {
				if (m->set_pd3[k].active && m->set_pd3[k].hc == hr)
					m->set_pd3[k].active = false;
			}
			mutex_unlock(&m->chan_lock);
		} else {
			u32 k;
			mutex_lock(&m->chan_lock);
			for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
				struct vgpu_guest_chan *ch = &m->chans[k];
				if (ch->active && ch->hc == hr && ch->ho == ho) {
					unsigned long pflags;
					if (!ch->is_phys_ce) {
						mutex_lock(&d->heap_lock);
						if (ch->guest_token)
							vgpu_tokenmap_remove(d->tmap, m->vm_id, m->generation,
									     ch->guest_token);
						if (ch->work_token)
							vgpu_tokenmap_remove_by_host(d->tmap, ch->work_token);
						mutex_unlock(&d->heap_lock);
					}
					spin_lock_irqsave(&m->pdb_lock, pflags);
					ch->active = false;
					spin_unlock_irqrestore(&m->pdb_lock, pflags);
				}
			}
			mutex_unlock(&m->chan_lock);
		}
		if (rsp_len >= 12) {
			put_unaligned_le32(hr, m->rpc_rsp_buf + 0);
			put_unaligned_le32(hp, m->rpc_rsp_buf + 4);
			put_unaligned_le32(ho, m->rpc_rsp_buf + 8);
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_SET_PAGE_DIR: {
		u32 hc, hd, pflags, hvas, ap, r_hc, r_hd;
		u64 gpa, mirror_dma = 0;
		bool pdb_sys;
		u32 vid_cnt = 0, sys_cnt = 0, i;
		s32 slot_idx = -1;
		u8 *tx = m->rpc_tx_host_buf;

		if (!tx || payload_len < 40u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hc = get_unaligned_le32(payload + 0);
		hd = get_unaligned_le32(payload + 4);
		gpa = get_unaligned_le64(payload + 16);
		pflags = get_unaligned_le32(payload + 28);
		hvas = get_unaligned_le32(payload + 32);
		ap = pflags & 3u;
		pdb_sys = (ap == 1u || ap == 2u);
		r_hc = mdev_remap_handle_in(m, hc);
		r_hd = mdev_remap_handle_in(m, hd);
		if (!gpa || (hc && !r_hc) || (hd && !r_hd)) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		/* Check set_pd3 capacity BEFORE forwarding to GSP (Astra #13). */
		mutex_lock(&m->chan_lock);
		for (i = 0; i < ARRAY_SIZE(m->set_pd3); i++) {
			if (m->set_pd3[i].active && m->set_pd3[i].hc == hc &&
			    m->set_pd3[i].hvas == hvas && m->set_pd3[i].gpa == gpa) {
				slot_idx = (s32)i;
				break;
			}
			if (!m->set_pd3[i].active && slot_idx < 0)
				slot_idx = (s32)i;
		}
		mutex_unlock(&m->chan_lock);
		if (slot_idx < 0) {
			pr_warn("vgpu_rs[vm%u]: set_pd3 table full — rejecting SET_PAGE_DIR\n", m->vm_id);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (mdev_mirror_pd3_root(m, gpa, pdb_sys, &mirror_dma, &vid_cnt, &sys_cnt)) {
			pr_warn("vgpu_rs[vm%u]: SET_PAGE_DIR mirror failed gpa=0x%llx sys=%d\n",
				m->vm_id, gpa, pdb_sys);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(r_hc, tx + 0);
		put_unaligned_le32(r_hd, tx + 4);
		put_unaligned_le64(mirror_dma, tx + 16);
		put_unaligned_le32((pflags & ~3u) | 1u, tx + 28); /* SYS_COH */
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		/* Commit set_pd3 record ONLY after GSP accepts it, setting active last (Astra #13). */
		if (rpc_res == 0) {
			mutex_lock(&m->chan_lock);
			m->set_pd3[slot_idx].hc = hc;
			m->set_pd3[slot_idx].hd = hd;
			m->set_pd3[slot_idx].hvas = hvas;
			m->set_pd3[slot_idx].gpa = gpa;
			m->set_pd3[slot_idx].is_sys = pdb_sys;
			m->set_pd3[slot_idx].mirror_dma = mirror_dma;
			m->set_pd3[slot_idx].active = true;
			mutex_unlock(&m->chan_lock);
		}
		if (rsp_len >= 40) {
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(hd, m->rpc_rsp_buf + 4);
			put_unaligned_le64(gpa, m->rpc_rsp_buf + 16);
			put_unaligned_le32(pflags, m->rpc_rsp_buf + 28);
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	case RPC_FN_UNSET_PAGE_DIR: {
		u32 hc, hd, hvas, r_hc, r_hd, i;
		u8 *tx = m->rpc_tx_host_buf;

		if (!tx || payload_len < 8u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hc = get_unaligned_le32(payload + 0);
		hd = get_unaligned_le32(payload + 4);
		hvas = payload_len >= 16u ? get_unaligned_le32(payload + 12) : 0;
		r_hc = mdev_remap_handle_in(m, hc);
		r_hd = mdev_remap_handle_in(m, hd);
		if ((hc && !r_hc) || (hd && !r_hd)) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(r_hc, tx + 0);
		put_unaligned_le32(r_hd, tx + 4);
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		/* Retire set_pd3 ONLY after firmware confirms UNSET_PAGE_DIR (Astra #13). */
		if (rpc_res == 0) {
			mutex_lock(&m->chan_lock);
			for (i = 0; i < ARRAY_SIZE(m->set_pd3); i++) {
				if (m->set_pd3[i].active && m->set_pd3[i].hc == hc &&
				    (!hvas || m->set_pd3[i].hvas == hvas))
					m->set_pd3[i].active = false;
			}
			mutex_unlock(&m->chan_lock);
		}
		if (rsp_len >= 8) {
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(hd, m->rpc_rsp_buf + 4);
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}

	default: {
		/* Enforce Verus-verified RPC function allowlist; reject unknown RPCs by default (Astra #4). */
		struct vgpu_allowlist_decision dec;
		memset(&dec, 0, sizeof(dec));
		vgpu_allowlist_decide(VGPU_POLICY_ENFORCED, VGPU_ALLOW_KIND_RPC_FN, fn, &dec);
		if (dec.action != VGPU_ACTION_FORWARD && fn != 66u && fn != 82u) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED unallowlisted RPC fn=%u (act=%u len=%zu)\n",
					    m->vm_id, fn, dec.action, payload_len);
			guest_post_status_record(m, fn, 0x56u, rpc_seq, payload, payload_len);
			return;
		}
		rc = vgpu_rs_host_raw_rpc(d, fn, payload, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			pr_warn("vgpu_rs[vm%u]: RPC #%llu fn=%u len=%zu FAILED rc=%d\n",
				m->vm_id, m->rpc_count, fn, payload_len, rc);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		guest_post_status_record(m, fn, rpc_res, rpc_seq, m->rpc_rsp_buf, rsp_len);
		return;
	}
	}
}

static void guest_poll_cmd_queue(struct vgpu_rs_mdev *m)
{
	__le32 wp_le = 0;
	u32 wp;

	if (!m->queue_linked || atomic_read(&m->open_count) <= 0)
		return;

	/* Command queue TX header writePtr is at cmd_off + 0x10 */
	if (guest_q_rw(m, m->q_cmd_off + 0x10u, &wp_le, 4, false))
		return;
	wp = le32_to_cpu(wp_le);
	if (wp >= m->q_cmd_mc)
		return;

	while (m->q_cmd_rp != wp && !kthread_should_stop()) {
		u32 slot = m->q_cmd_rp;
		u64 off0 = m->q_cmd_off + m->q_entry_off + (u64)slot * GSPRM_ELEM_SIZE;
		u32 elem_count, fn = 0, res = 0, rpc_seq = 0, i;
		size_t payload_len = 0, total_bytes;
		int rc;

		if (guest_q_rw(m, off0, m->rpc_req_buf, GSPRM_ELEM_SIZE, false))
			return;

		elem_count = get_unaligned_le32(m->rpc_req_buf + 0x28u);
		{
			u32 pending = (wp >= slot) ? (wp - slot) : (m->q_cmd_mc - slot + wp);
			if (!elem_count || elem_count > 16u || elem_count > pending) {
				pr_err("vgpu_rs[vm%u]: bad guest cmd elem_count=%u pending=%u at slot=%u\n",
				       m->vm_id, elem_count, pending, slot);
				return;
			}
		}
		for (i = 1; i < elem_count; i++) {
			u32 s = (slot + i) % m->q_cmd_mc;
			u64 offi = m->q_cmd_off + m->q_entry_off + (u64)s * GSPRM_ELEM_SIZE;
			if (guest_q_rw(m, offi, m->rpc_req_buf + (size_t)i * GSPRM_ELEM_SIZE,
				       GSPRM_ELEM_SIZE, false))
				return;
		}
		total_bytes = (size_t)elem_count * GSPRM_ELEM_SIZE;
		m->q_cmd_rp = (m->q_cmd_rp + elem_count) % m->q_cmd_mc;

		/* Publish our updated cmd readPtr into status RX header (stat_off + 0x20) */
		{
			__le32 rp_le = cpu_to_le32(m->q_cmd_rp);
			guest_q_rw(m, m->q_stat_off + 0x20u, &rp_le, 4, true);
		}

		rc = vgpu_rpc_decode_record(m->rpc_req_buf, total_bytes,
					    &fn, &res, &payload_len);
		if (rc != VGPU_OK) {
			pr_err("vgpu_rs[vm%u]: guest cmd decode failed rc=%d slot=%u elems=%u\n",
			       m->vm_id, rc, slot, elem_count);
			continue;
		}
		/* OpenRM's rpcRmApiAlloc_GSP writes rpc_hdr.length = 64 (header only) and
		 * appends paramsSize bytes right after the 32-byte alloc header! */
		if (fn == RPC_FN_GSP_RM_ALLOC && payload_len >= 24) {
			u32 psize = get_unaligned_le32(m->rpc_req_buf + GSPRM_RECORD_PAYLOAD_OFF + 20);
			size_t full_len = 32u + (size_t)psize;
			if (full_len > payload_len &&
			    GSPRM_RECORD_PAYLOAD_OFF + full_len <= total_bytes)
				payload_len = full_len;
		}
		rpc_seq = get_unaligned_le32(m->rpc_req_buf + 0x30u + 0x18u);
		{
			size_t expected_pl = payload_len;
			if (fn == RPC_FN_GSP_RM_CONTROL && payload_len >= 20 &&
			    elem_count == 16u) {
				u32 ps = get_unaligned_le32(m->rpc_req_buf + GSPRM_RECORD_PAYLOAD_OFF + 16);
				if (24u + (size_t)ps > expected_pl)
					expected_pl = 24u + (size_t)ps;
			}
			if (fn == RPC_FN_CONTINUATION) {
				if (m->split_rem > 0) {
					if (payload_len >= m->split_rem || elem_count < 16u) {
						m->split_rem = 0;
						guest_post_status_record(m, m->split_fn, 0x56u, m->split_seq,
									 m->split_hdr, 24);
					} else {
						m->split_rem -= payload_len;
					}
				}
				continue;
			}
			if (expected_pl > payload_len) {
				u32 cmd = payload_len >= 12 ?
					  get_unaligned_le32(m->rpc_req_buf + GSPRM_RECORD_PAYLOAD_OFF + 8) : 0;
				m->split_fn = fn;
				m->split_seq = rpc_seq;
				m->split_rem = expected_pl - payload_len;
				memset(m->split_hdr, 0, sizeof(m->split_hdr));
				memcpy(m->split_hdr, m->rpc_req_buf + GSPRM_RECORD_PAYLOAD_OFF,
				       min_t(size_t, payload_len, 24u));
				if (fn == RPC_FN_GSP_RM_CONTROL) {
					put_unaligned_le32(0x56u, m->split_hdr + 12); /* NV_ERR_NOT_SUPPORTED */
					put_unaligned_le32(0u, m->split_hdr + 16);
				}
				pr_info("vgpu_rs[vm%u]: draining split >64K RPC fn=%u cmd=0x%08x pl=%zu exp=%zu rem=%zu\n",
					m->vm_id, fn, cmd, payload_len, expected_pl, m->split_rem);
				continue;
			}
		}
		guest_handle_one_rpc(m, fn, rpc_seq,
				     m->rpc_req_buf + GSPRM_RECORD_PAYLOAD_OFF,
				     payload_len);

		/* Re-read guest writePtr in case more commands arrived */
		if (guest_q_rw(m, m->q_cmd_off + 0x10u, &wp_le, 4, false))
			break;
		wp = le32_to_cpu(wp_le);
		if (wp >= m->q_cmd_mc)
			break;
	}
}

static int vgpu_rs_gsp_thread(void *data)
{
	struct vgpu_rs_mdev *m = data;

	pr_info("vgpu_rs[vm%u]: GSP proxy kthread started\n", m->vm_id);
	while (!kthread_should_stop()) {
		if (atomic_xchg(&m->reset_pending, 0)) {
			unsigned long pflags;
			guest_free_all_root_clients(m);
			mutex_lock(&m->chan_lock);
			spin_lock_irqsave(&m->pdb_lock, pflags);
			memset(m->chans, 0, sizeof(m->chans));
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
			memset(m->set_pd3, 0, sizeof(m->set_pd3));
			mutex_unlock(&m->chan_lock);
			WRITE_ONCE(m->bar1_pd3e, 0);
			WRITE_ONCE(m->bar2_pd3e, 0);
			m->queue_linked = false;
			m->pending_rmargs_gpa = 0;
			kfree(m->q_ptes);
			m->q_ptes = NULL;
			m->q_pte_count = 0;
			complete_all(&m->reset_done);
		}

		if (m->pending_rmargs_gpa && !m->queue_linked &&
		    atomic_read(&m->open_count) > 0) {
			u64 gpa = xchg(&m->pending_rmargs_gpa, 0);
			if (gpa)
				guest_parse_and_link_queues(m, gpa);
		}

		if (m->queue_linked)
			guest_poll_cmd_queue(m);

		wait_event_interruptible_timeout(
			m->gsp_wq,
			kthread_should_stop() ||
			atomic_xchg(&m->gsp_kick, 0) ||
			atomic_read(&m->reset_pending) ||
			m->pending_rmargs_gpa != 0,
			msecs_to_jiffies(2));
	}
	pr_info("vgpu_rs[vm%u]: GSP proxy kthread stopped\n", m->vm_id);
	return 0;
}

/* -------------------------------------------------------------------------
 * PCI config space init & access (GA102 RTX 3090 10de:2204)
 * ------------------------------------------------------------------------- */

static void mdev_init_pci_cfg(struct vgpu_rs_mdev *m)
{
	u8 *cfg = m->pci_cfg;

	memset(cfg, 0, sizeof(m->pci_cfg));

	/* Vendor 0x10de (NVIDIA), Device 0x2204 (GA102 GeForce RTX 3090) */
	cfg[0x00] = 0xde;
	cfg[0x01] = 0x10;
	cfg[0x02] = 0x04;
	cfg[0x03] = 0x22;

	/* Command: IO + Mem + BusMaster; Status: Capabilities list */
	cfg[0x04] = 0x07;
	cfg[0x06] = 0x10;

	/* Revision A1, Class 03:00:00 (VGA compatible controller) */
	cfg[0x08] = 0xa1;
	cfg[0x0b] = 0x03;
	cfg[0x0c] = 0x10; /* Cache line size */

	/* BAR0: 16 MiB 32-bit; BAR1: 256 MiB 64-bit pref; BAR3: 32 MiB 64-bit pref */
	cfg[0x10] = 0x00;
	cfg[0x14] = 0x0c;
	cfg[0x20] = 0x0c;

	/* Subsystem Vendor 0x1458, Device 0x4044 (RTX 3090) */
	cfg[0x2c] = 0x58;
	cfg[0x2d] = 0x14;
	cfg[0x2e] = 0x44;
	cfg[0x2f] = 0x40;

	/* Capabilities Pointer -> 0x40 (PM) */
	cfg[0x34] = 0x40;
	cfg[0x3d] = 0x01; /* INTA */

	/* 0x40: Power Management Cap -> next 0x48 */
	cfg[0x40] = 0x01;
	cfg[0x41] = 0x48;
	cfg[0x42] = 0x03;

	/* 0x48: MSI Cap (64-bit, 1 vector) -> next 0x68 */
	cfg[0x48] = 0x05;
	cfg[0x49] = 0x68;
	cfg[0x4a] = 0x80;

	/* 0x68: MSI-X Cap (32 vectors, table BAR0+0x2000, PBA BAR0+0x3000) -> next 0x78 */
	cfg[0x68] = 0x11;
	cfg[0x69] = 0x78;
	cfg[0x6a] = (u8)(VGPU_MDEV_MAX_IRQS - 1);
	cfg[0x6d] = 0x20; /* Table BIR=0, off=0x2000 */
	cfg[0x71] = 0x30; /* PBA BIR=0, off=0x3000 */

	/* 0x78: PCIe Endpoint Cap v2 (Gen4 x16 at 0x84 / 0x8a) */
	cfg[0x78] = 0x10;
	cfg[0x79] = 0x00;
	cfg[0x7a] = 0x02;
	cfg[0x82] = 0x10;
	cfg[0x84] = 0x04;
	cfg[0x85] = 0x01;
	cfg[0x8a] = 0x04;
	cfg[0x8b] = 0x01;
}

static void mdev_cfg_write_bytes(struct vgpu_rs_mdev *m, loff_t off,
				 const u8 *src, size_t len)
{
	u32 val32;

	if (off + len > VGPU_MDEV_CFG_SIZE)
		return;

	/* BAR0 / BAR1 sizing probes */
	if (off == 0x10 && len == 4) {
		val32 = get_unaligned_le32(src);
		if (val32 == 0xffffffffu)
			val32 = (u32)(~(VGPU_MDEV_BAR0_SIZE - 1));
		else
			val32 &= (u32)(~(VGPU_MDEV_BAR0_SIZE - 1));
		put_unaligned_le32(val32, m->pci_cfg + 0x10);
		return;
	}
	if (off == 0x14 && len == 4) {
		val32 = get_unaligned_le32(src);
		if (val32 == 0xffffffffu)
			val32 = (u32)(~(VGPU_MDEV_BAR1_SIZE - 1)) | 0x0cu;
		else
			val32 = (val32 & (u32)(~(VGPU_MDEV_BAR1_SIZE - 1))) | 0x0cu;
		put_unaligned_le32(val32, m->pci_cfg + 0x14);
		return;
	}
	if (off == 0x18 && len == 4) {
		val32 = get_unaligned_le32(src);
		if (val32 == 0xffffffffu)
			val32 = 0xffffffffu;
		put_unaligned_le32(val32, m->pci_cfg + 0x18);
		return;
	}
	if (off == 0x20 && len == 4) {
		val32 = get_unaligned_le32(src);
		if (val32 == 0xffffffffu)
			val32 = (u32)(~(VGPU_MDEV_BAR3_SIZE - 1)) | 0x0cu;
		else
			val32 = (val32 & (u32)(~(VGPU_MDEV_BAR3_SIZE - 1))) | 0x0cu;
		put_unaligned_le32(val32, m->pci_cfg + 0x20);
		return;
	}
	if (off == 0x24 && len == 4) {
		val32 = get_unaligned_le32(src);
		if (val32 == 0xffffffffu)
			val32 = 0xffffffffu;
		put_unaligned_le32(val32, m->pci_cfg + 0x24);
		return;
	}
	/* Command, cache line, latency, interrupt line, PM, MSI, MSI-X control,
	 * and writable PCIe Cap registers (never overwrite RO LinkCap 0x84 or LinkSta 0x8a) */
	if (off == 0x04 || off == 0x0c || off == 0x3c ||
	    (off >= 0x44 && off < 0x60) || (off >= 0x6a && off < 0x6c) ||
	    (off >= 0x80 && off < 0x84) || (off >= 0x88 && off < 0x8a) ||
	    (off >= 0x98 && off < 0x9c) || (off >= 0xa0 && off < 0xb0)) {
		memcpy(m->pci_cfg + off, src, len);
	}
}

/* -------------------------------------------------------------------------
 * BAR0 & BAR1 trapped access handlers
 * ------------------------------------------------------------------------- */

static bool phys_bar0_ro_safe(u32 off)
{
	/* Explicit allowlist of documented, side-effect-free GA102 identity, fuse,
	 * strap, and capability registers (Astra #17). Never exposes physical MMU
	 * fault registers (0x100c80..0x100cff), GSP falcons, WPR2, or other VMs. */
	if (off <= 0x00000100u) /* NV_PMC_BOOT_0 / BOOT_42 / PMC identity */
		return true;
	if (off >= 0x00009400u && off < 0x00009500u) /* NV_PTIMER */
		return true;
	if (off == 0x00bb0080u || off == 0x00bb0084u) /* NV_VIRTUAL_FUNCTION_TIME_0/1 (read-only PTIMER) */
		return true;
	if (off >= 0x00021000u && off < 0x00022000u) /* NV_FUSE / opt_* straps */
		return true;
	if (off >= 0x00022400u && off < 0x00022800u) /* NV_PTOP device/chip config */
		return true;
	if (off >= 0x00101000u && off < 0x00101200u) /* NV_PEXTDEV_BOOT_0 straps */
		return true;
	if (off >= 0x00120000u && off < 0x00124000u) /* NV_PGRAPH_PRI_GPCS_CONFIG / fuse topology */
		return true;
	if (off >= 0x00100c00u && off < 0x00100c80u) /* NV_PFB_FBHUB non-fault config only */
		return true;
	if (off >= 0x00001000u && off < 0x00001800u) /* NV_PBUS identity/config */
		return true;
	pr_info_ratelimited("vgpu_rs: BAR0 read blocked by allowlist off=0x%08x\n", off);
	return false;
}

/* -------------------------------------------------------------------------
 * Guest VRAM / Sysmem + GA102 GMMU v2 walker (for PRAMIN, BAR1, BAR2/BAR3)
 * ------------------------------------------------------------------------- */

static int mdev_guest_mem_rw(struct vgpu_rs_mdev *m, u64 pa, bool is_sys,
			     void *buf, size_t len, bool write)
{
	struct vgpu_rs_dev *d = m->parent;

	if (is_sys) {
		if (atomic_read(&m->open_count) <= 0)
			return -ENODEV;
		return vfio_dma_rw(&m->vdev, pa, buf, len, write);
	}
	if (pa + len < pa || !mdev_fbheap_in_slice(d, &m->slice, m->slice.base + pa, len))
		return -ERANGE;
	/* Protect EVERY active channel's inst+0x200..0x207 PDB across arbitrary overlaps (Astra #6). */
	{
		unsigned long pflags;
		u32 ci;
		bool any_protected = false;

		if (write) {
			u64 pg = pa & ~0xfffULL;
			u64 last_pg = (pa + (len ? len - 1ULL : 0ULL)) & ~0xfffULL;
			while (pg <= last_pg) {
				if (test_bit((unsigned long)((pg >> 12) & 0xffffULL), m->pt_page_bloom)) {
					atomic_set(&m->pt_vram_dirty, 1);
					break;
				}
				if (pg > last_pg - 0x1000ULL)
					break;
				pg += 0x1000ULL;
			}
			spin_lock_irqsave(&m->pdb_lock, pflags);
			for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
				struct vgpu_guest_chan *ch = &m->chans[ci];
				u64 pdb_start;
				if (!ch->active || ch->is_phys_ce || ch->inst_is_sys || !ch->inst_base)
					continue;
				pdb_start = ch->inst_base + 0x200u;
				if (pa < pdb_start + 8ULL && pa + len > pdb_start) {
					u64 ov_lo = max(pa, pdb_start);
					u64 ov_hi = min(pa + len, pdb_start + 8ULL);
					memcpy(ch->guest_pdb + (ov_lo - pdb_start),
					       (const u8 *)buf + (ov_lo - pa),
					       (size_t)(ov_hi - ov_lo));
					ch->guest_pdb_valid = true;
					atomic_set(&m->pt_vram_dirty, 1);
					if (ch->mirror_installed)
						any_protected = true;
				}
			}
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
			if (any_protected) {
				size_t off = 0;
				while (off < len) {
					u64 cur = pa + off;
					bool blocked = false;
					spin_lock_irqsave(&m->pdb_lock, pflags);
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						const struct vgpu_guest_chan *ch = &m->chans[ci];
						u64 ps;
						if (!ch->active || ch->is_phys_ce || ch->inst_is_sys ||
						    !ch->inst_base || !ch->mirror_installed)
							continue;
						ps = ch->inst_base + 0x200u;
						if (cur >= ps && cur < ps + 8ULL) {
							blocked = true;
							break;
						}
					}
					spin_unlock_irqrestore(&m->pdb_lock, pflags);
					if (!blocked)
						vgpu_rs_phys_vram_rw(d, m->slice.base + cur,
								     (u8 *)buf + off, 1, true);
					off++;
				}
				return 0;
			}
		} else {
			vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, false);
			spin_lock_irqsave(&m->pdb_lock, pflags);
			for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
				const struct vgpu_guest_chan *ch = &m->chans[ci];
				u64 pdb_start;
				if (!ch->active || ch->is_phys_ce || ch->inst_is_sys ||
				    !ch->inst_base || !ch->mirror_installed || !ch->guest_pdb_valid)
					continue;
				pdb_start = ch->inst_base + 0x200u;
				if (pa < pdb_start + 8ULL && pa + len > pdb_start) {
					u64 ov_lo = max(pa, pdb_start);
					u64 ov_hi = min(pa + len, pdb_start + 8ULL);
					memcpy((u8 *)buf + (ov_lo - pa),
					       ch->guest_pdb + (ov_lo - pdb_start),
					       (size_t)(ov_hi - ov_lo));
				}
			}
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
			return 0;
		}
	}
	vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, write);
	return 0;
}

/* GMMU v2 PDE aperture (bits [2:1]): 1=VID, 2/3=SYS, 0=invalid */
static int gmmu_v2_pde_ap(u64 entry)
{
	u32 ap = (u32)((entry >> 1) & 3ULL);
	if (ap == 1u)
		return 0; /* VID */
	if (ap == 2u || ap == 3u)
		return 1; /* SYS */
	return -1;
}

/* GMMU v2 PTE leaf aperture (bits [2:1]): 0=VID, 2/3=SYS, 1=PEER (refused) */
static int gmmu_v2_pte_ap(u64 entry)
{
	u32 ap = (u32)((entry >> 1) & 3ULL);
	if (ap == 0u)
		return 0; /* VID */
	if (ap == 2u || ap == 3u)
		return 1; /* SYS */
	return -1;
}

static u64 gmmu_v2_addr4k(u64 entry, bool is_sys)
{
	/* VID: bits [35:8] << 12; SYS: bits [51:8] << 12 */
	u64 mask = is_sys ? 0x00000fffffffff00ULL : 0x0000000fffffff00ULL;
	return (entry & mask) << 4;
}

static u64 gmmu_v2_big_pt_addr(u64 entry, bool is_sys)
{
	/* 64 KiB PT_BIG base is 256 B aligned: bits [35:4]/[51:4] << 4 -> << 8 */
	u64 mask = is_sys ? 0x00000ffffffffff0ULL : 0x0000000ffffffff0ULL;
	return (entry & mask) << 4;
}

static int mdev_gmmu_v2_walk(struct vgpu_rs_mdev *m, u64 pd3e, u64 va,
			     u64 *out_pa, bool *out_sys)
{
	int ap2, ap1, ap0, sap, bap, lap;
	u64 pd2_pa, e2 = 0, pd1_pa, e1 = 0, pd0_pa;
	u64 dual[2] = { 0, 0 }, big, small;

	if (!pd3e || (pd3e & 1ULL) || (va >> 47))
		return -ENOENT;
	ap2 = gmmu_v2_pde_ap(pd3e);
	if (ap2 < 0)
		return -ENOENT;
	pd2_pa = gmmu_v2_addr4k(pd3e, ap2 != 0);

	if (mdev_guest_mem_rw(m, pd2_pa + ((va >> 38) & 0x1ffULL) * 8ULL,
			      ap2 != 0, &e2, 8, false))
		return -ENOENT;
	if (!e2 || (e2 & 1ULL))
		return -ENOENT;
	ap1 = gmmu_v2_pde_ap(e2);
	if (ap1 < 0)
		return -ENOENT;
	pd1_pa = gmmu_v2_addr4k(e2, ap1 != 0);

	if (mdev_guest_mem_rw(m, pd1_pa + ((va >> 29) & 0x1ffULL) * 8ULL,
			      ap1 != 0, &e1, 8, false))
		return -ENOENT;
	if (!e1 || (e1 & 1ULL))
		return -ENOENT;
	ap0 = gmmu_v2_pde_ap(e1);
	if (ap0 < 0)
		return -ENOENT;
	pd0_pa = gmmu_v2_addr4k(e1, ap0 != 0);

	if (mdev_guest_mem_rw(m, pd0_pa + ((va >> 21) & 0xffULL) * 16ULL,
			      ap0 != 0, dual, 16, false))
		return -ENOENT;
	big = dual[0];
	small = dual[1];

	/* 1. 4 KiB PT_SMALL takes precedence */
	sap = gmmu_v2_pde_ap(small);
	if (!(small & 1ULL) && sap >= 0) {
		u64 pt = gmmu_v2_addr4k(small, sap != 0);
		u64 pte = 0;

		if (pt && !mdev_guest_mem_rw(m, pt + ((va >> 12) & 0x1ffULL) * 8ULL,
					     sap != 0, &pte, 8, false) && (pte & 1ULL)) {
			lap = gmmu_v2_pte_ap(pte);
			if (lap >= 0) {
				*out_sys = (lap != 0);
				*out_pa = gmmu_v2_addr4k(pte, lap != 0) + (va & 0xfffULL);
				return 0;
			}
		}
	}

	/* 2. 2 MiB leaf in big half */
	if (big & 1ULL) {
		lap = gmmu_v2_pte_ap(big);
		if (lap >= 0) {
			*out_sys = (lap != 0);
			*out_pa = gmmu_v2_addr4k(big, lap != 0) + (va & 0x1fffffULL);
			return 0;
		}
	}

	/* 3. 64 KiB PT_BIG */
	bap = gmmu_v2_pde_ap(big);
	if (!(big & 1ULL) && bap >= 0) {
		u64 pt = gmmu_v2_big_pt_addr(big, bap != 0);
		u64 pte = 0;

		if (pt && !mdev_guest_mem_rw(m, pt + ((va >> 16) & 0x1fULL) * 8ULL,
					     bap != 0, &pte, 8, false) && (pte & 1ULL)) {
			lap = gmmu_v2_pte_ap(pte);
			if (lap >= 0) {
				*out_sys = (lap != 0);
				*out_pa = gmmu_v2_addr4k(pte, lap != 0) + (va & 0xffffULL);
				return 0;
			}
		}
	}
	return -ENOENT;
}

static void mdev_pramin_rw(struct vgpu_rs_mdev *m, u32 pramin_off,
			   void *buf, size_t count, bool write)
{
	unsigned long flags;
	u32 win, target;
	u64 pa;

	spin_lock_irqsave(&m->bar0_lock, flags);
	win = vgpu_guest_bar0_window(m->bar0_model);
	spin_unlock_irqrestore(&m->bar0_lock, flags);

	target = (win >> 24) & 3u;
	pa = ((u64)(win & 0x00ffffffu) << 16) + (u64)pramin_off;
	if (target == 0u)
		mdev_guest_mem_rw(m, pa, false, buf, count, write);
	else if (target >= 2u)
		mdev_guest_mem_rw(m, pa, true, buf, count, write);
}

static void mdev_bar0_read(struct vgpu_rs_mdev *m, u32 off, void *dst, size_t count)
{
	struct vgpu_rs_dev *d = m->parent;

	memset(dst, 0, count);

	/* 1. MSI-X table & PBA */
	if (off >= VGPU_MDEV_MSIX_TBL_OFF &&
	    off + count <= VGPU_MDEV_MSIX_TBL_OFF + VGPU_MDEV_MSIX_TBL_SIZE) {
		memcpy(dst, (u8 *)m->msix_table + (off - VGPU_MDEV_MSIX_TBL_OFF), count);
		return;
	}
	if (off >= VGPU_MDEV_MSIX_PBA_OFF &&
	    off + count <= VGPU_MDEV_MSIX_PBA_OFF + VGPU_MDEV_MSIX_PBA_SIZE) {
		memcpy(dst, (u8 *)&m->msix_pba + (off - VGPU_MDEV_MSIX_PBA_OFF), count);
		return;
	}

	/* 2. NV_PCFG mirror (BAR0+0x88000 -> PCI config space) */
	if (off >= VGPU_MDEV_PCFG_OFF &&
	    off + count <= VGPU_MDEV_PCFG_OFF + VGPU_MDEV_PCFG_SIZE) {
		memcpy(dst, m->pci_cfg + (off - VGPU_MDEV_PCFG_OFF), count);
		return;
	}

	/* 3. VBIOS PROM (BAR0+0x300000..0x400000 -> real RTX 3090 VBIOS) */
	if (off >= VGPU_MDEV_PROM_OFF &&
	    off + count <= VGPU_MDEV_PROM_OFF + VGPU_MDEV_PROM_SIZE) {
		u32 rom_off = off - VGPU_MDEV_PROM_OFF;
		if (d->vbios_rom && rom_off + count <= d->vbios_len)
			memcpy(dst, d->vbios_rom + rom_off, count);
		return;
	}

	/* 4. PRAMIN window (BAR0+0x700000..0x800000 -> real RTX 3090 VRAM slice or guest sysmem!) */
	if (off >= VGPU_MDEV_PRAMIN_OFF &&
	    off + count <= VGPU_MDEV_PRAMIN_OFF + VGPU_MDEV_PRAMIN_SIZE) {
		mdev_pramin_rw(m, off - VGPU_MDEV_PRAMIN_OFF, dst, count, false);
		return;
	}

	/* 5. Pure-Rust GA102 GuestBar0Model (32-bit aligned registers) */
	if (count == 4 && (off & 3u) == 0) {
		unsigned long flags;
		u32 val = 0;
		int handled;

		spin_lock_irqsave(&m->bar0_lock, flags);
		handled = vgpu_guest_bar0_read32(m->bar0_model, off, ktime_get_ns(), &val);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
		if (handled == 1) {
			put_unaligned_le32(val, dst);
			return;
		}
		if (phys_bar0_ro_safe(off)) {
			val = vgpu_rs_phys_read32(d, off);
			put_unaligned_le32(val, dst);
		}
		return;
	}
}

static void mdev_bar0_write(struct vgpu_rs_mdev *m, u32 off, const void *src, size_t count)
{
	struct vgpu_rs_dev *d = m->parent;

	/* 1. MSI-X table */
	if (off >= VGPU_MDEV_MSIX_TBL_OFF &&
	    off + count <= VGPU_MDEV_MSIX_TBL_OFF + VGPU_MDEV_MSIX_TBL_SIZE) {
		memcpy((u8 *)m->msix_table + (off - VGPU_MDEV_MSIX_TBL_OFF), src, count);
		return;
	}

	/* 2. NV_PCFG mirror writes */
	if (off >= VGPU_MDEV_PCFG_OFF &&
	    off + count <= VGPU_MDEV_PCFG_OFF + VGPU_MDEV_PCFG_SIZE) {
		mdev_cfg_write_bytes(m, off - VGPU_MDEV_PCFG_OFF, src, count);
		return;
	}

	/* 3. PRAMIN window writes -> real RTX 3090 VRAM slice or guest sysmem! */
	if (off >= VGPU_MDEV_PRAMIN_OFF &&
	    off + count <= VGPU_MDEV_PRAMIN_OFF + VGPU_MDEV_PRAMIN_SIZE) {
		mdev_pramin_rw(m, off - VGPU_MDEV_PRAMIN_OFF, (void *)src, count, true);
		return;
	}

	if (count == 4 && (off == 0x00001704u || off == 0x00001714u)) {
		pr_info("vgpu_rs[vm%u]: BAR0_BLOCK off=0x%x val=0x%08x\n",
			m->vm_id, off, get_unaligned_le32(src));
	}
	/* 4. Pure-Rust GA102 GuestBar0Model */
	if (count == 4 && (off & 3u) == 0) {
		struct vgpu_guest_trap_action act;
		unsigned long flags;
		u32 val = get_unaligned_le32(src);

		memset(&act, 0, sizeof(act));
		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_write32(m->bar0_model, off, val, &act);
		spin_unlock_irqrestore(&m->bar0_lock, flags);

		switch (act.kind) {
		case VGPU_TRAP_RAISE_MSIX0:
			mdev_inject_irq(m, 0);
			break;
		case VGPU_TRAP_BOOTER_LOADED:
			pr_info("vgpu_rs[vm%u]: guest Booter Load -> rmargs_gpa=0x%llx\n",
				m->vm_id, act.arg_u64);
			m->pending_rmargs_gpa = act.arg_u64;
			atomic_set(&m->gsp_kick, 1);
			wake_up_interruptible(&m->gsp_wq);
			break;
		case VGPU_TRAP_BOOTER_UNLOADED:
			pr_info("vgpu_rs[vm%u]: guest Booter Unload -> cold reset\n", m->vm_id);
			atomic_set(&m->reset_pending, 1);
			wake_up_interruptible(&m->gsp_wq);
			break;
		case VGPU_TRAP_GSP_QUEUE_KICK:
			atomic_set(&m->gsp_kick, 1);
			wake_up_interruptible(&m->gsp_wq);
			break;
		case VGPU_TRAP_MMU_INVALIDATE:
			mdev_sync_all_vas(m);
			break;
		case VGPU_TRAP_DOORBELL: {
			u32 host_tok = 0;
			int tlk_rc;
			bool safe = false;

			if (mdev_service_phys_ce(m, act.arg_u32))
				break;
			if (mdev_sync_all_vas(m) != 0) {
				pr_err_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (MMU invalidate timeout)\n",
						   m->vm_id, act.arg_u32);
				break;
			}
			mutex_lock(&d->heap_lock);
			tlk_rc = vgpu_tokenmap_lookup(d->tmap, m->vm_id, m->generation,
						      act.arg_u32, &host_tok);
			mutex_unlock(&d->heap_lock);
			if (tlk_rc != VGPU_OK) {
				mutex_lock(&m->chan_lock);
				mdev_query_all_unbound_tokens(m);
				{
					u32 req_chid = act.arg_u32 & 0xffffu;
					u32 vm_chid_off = (m->vm_id > 1u) ? ((m->vm_id - 1u) * 128u) : 0u;
					u32 calc_host_tok = (act.arg_u32 & 0xffff0000u) |
							    ((req_chid + vm_chid_off) & 0xffffu);
					u32 ci;
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						struct vgpu_guest_chan *ch = &m->chans[ci];
						u32 gchid;
						if (!ch->active || ch->is_phys_ce || ch->work_token)
							continue;
						gchid = (((ch->flags >> 12) & 0x1ffu) * 8u) + ((ch->flags >> 8) & 7u);
						if (gchid == req_chid && ch->mirror_installed) {
							int irc;
							mutex_lock(&d->heap_lock);
							irc = vgpu_tokenmap_insert(d->tmap, m->vm_id, m->generation,
										   act.arg_u32, calc_host_tok);
							mutex_unlock(&d->heap_lock);
							if (irc == VGPU_OK) {
								ch->guest_token = act.arg_u32;
								ch->work_token = calc_host_tok;
							}
							break;
						}
					}
				}
				mutex_unlock(&m->chan_lock);

				mutex_lock(&d->heap_lock);
				tlk_rc = vgpu_tokenmap_lookup(d->tmap, m->vm_id, m->generation,
							      act.arg_u32, &host_tok);
				mutex_unlock(&d->heap_lock);
			}
			if (tlk_rc == VGPU_OK) {
				/* Fail-closed: safe starts false and becomes true ONLY when a live,
				 * owned, mirrored channel matches host_tok AND CE validation passes (Astra #3, #5). */
				u32 ci;
				mutex_lock(&m->chan_lock);
				for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
					struct vgpu_guest_chan *ch = &m->chans[ci];
					if (ch->active && !ch->is_phys_ce &&
					    ch->work_token == host_tok) {
						if (!ch->mirror_installed) {
							pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (unmirrored)\n",
									    m->vm_id, host_tok);
						} else if (ch->is_ce_chan && !mdev_translate_ce_gpfifo(m, ch)) {
							pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (CE guard rejected)\n",
									    m->vm_id, host_tok);
						} else {
							safe = true;
						}
						break;
					}
				}
				mutex_unlock(&m->chan_lock);
				if (safe)
					vgpu_rs_phys_write32(d, 0x00bb0090u, host_tok);
			} else {
				pr_info_ratelimited("vgpu_rs[vm%u]: DOORBELL off=0x%x tok=0x%x (unmapped — blocked)\n",
						    m->vm_id, off, act.arg_u32);
			}
			break;
		}
		default:
			break;
		}
	}
}

/* -------------------------------------------------------------------------
 * VFIO device operations (Linux 7.0 emulated IOMMU mdev)
 * ------------------------------------------------------------------------- */

static int vgpu_vfio_init(struct vfio_device *vdev)
{
	return 0;
}

static void vgpu_vfio_release(struct vfio_device *vdev)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);

	kvfree(m->bar0_model);
	m->bar0_model = NULL;
	kvfree(m->rpc_req_buf);
	kvfree(m->rpc_tx_host_buf);
	kvfree(m->rpc_rsp_buf);
	kvfree(m->rpc_frame_buf);
	kfree(m->q_ptes);
}

static int vgpu_vfio_open(struct vfio_device *vdev)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);

	if (atomic_inc_return(&m->open_count) == 1) {
		unsigned long flags;

		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_reset(m->bar0_model);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
		m->queue_linked = false;
		m->pending_rmargs_gpa = 0;
		m->bar1_pd3e = 0;
		m->bar2_pd3e = 0;
		m->rpc_count = 0;
		m->gsp_thread = kthread_run(vgpu_rs_gsp_thread, m,
					    "vgpu_rs_vm%u", m->vm_id);
		if (IS_ERR(m->gsp_thread)) {
			int rc = PTR_ERR(m->gsp_thread);
			m->gsp_thread = NULL;
			atomic_dec(&m->open_count);
			return rc;
		}
		pr_info("vgpu_rs[vm%u]: VFIO open (slice=[0x%llx..0x%llx) %llu MiB)\n",
			m->vm_id, m->slice.base, m->slice.base + m->slice.size,
			m->slice.size >> 20);
	}
	return 0;
}

static void vgpu_vfio_close(struct vfio_device *vdev)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);

	if (atomic_dec_and_test(&m->open_count)) {
		if (m->gsp_thread) {
			kthread_stop(m->gsp_thread);
			m->gsp_thread = NULL;
		}
		guest_free_all_root_clients(m);
		mdev_unpin_all(m);
		mdev_clear_irqs(m);
		m->queue_linked = false;
		m->pending_rmargs_gpa = 0;
		kfree(m->q_ptes);
		m->q_ptes = NULL;
		m->q_pte_count = 0;
		pr_info("vgpu_rs[vm%u]: VFIO close cleanly completed\n", m->vm_id);
	}
}

/* Discover guest BAR1 PD3E (PD2 -> PD1 -> PD0 with 256 MiB BAR1 signature:
 * PD0[0].big = valid PT_BIG, PD0[127].small = valid PT_SMALL) when GSP-client
 * OpenRM sets up BAR1 without sending RPC_FN_UPDATE_BAR_PDE(type=0). */
static u64 mdev_ensure_bar1_pd3e(struct vgpu_rs_mdev *m)
{
	u64 pd3e = READ_ONCE(m->bar1_pd3e);
	u64 b2 = READ_ONCE(m->bar2_pd3e);
	u64 b2_pd2 = 0, b2_pd1 = 0, b2_pd0 = 0, b2_pt = 0;
	u64 e = 0, dual[2] = { 0, 0 };
	u32 j;

	if (pd3e || !b2)
		return pd3e;
	if (gmmu_v2_pde_ap(b2) != 0)
		return 0;
	b2_pd2 = gmmu_v2_addr4k(b2, false);
	if (mdev_guest_mem_rw(m, b2_pd2, false, &e, 8, false) || gmmu_v2_pde_ap(e) != 0)
		return 0;
	b2_pd1 = gmmu_v2_addr4k(e, false);
	if (mdev_guest_mem_rw(m, b2_pd1, false, &e, 8, false) || gmmu_v2_pde_ap(e) != 0)
		return 0;
	b2_pd0 = gmmu_v2_addr4k(e, false);
	if (mdev_guest_mem_rw(m, b2_pd0, false, dual, 16, false) || gmmu_v2_pde_ap(dual[1]) != 0)
		return 0;
	b2_pt = gmmu_v2_addr4k(dual[1], false);

	for (j = 0; j < 256u; j++) {
		u64 pte = 0, cand_pd2, e1 = 0, pd1, e0 = 0, pd0, pd0_0[2] = { 0, 0 }, pd0_127[2] = { 0, 0 };
		if (mdev_guest_mem_rw(m, b2_pt + (u64)j * 8ULL, false, &pte, 8, false))
			continue;
		if (!(pte & 1ULL) || gmmu_v2_pte_ap(pte) != 0)
			continue;
		cand_pd2 = gmmu_v2_addr4k(pte, false);
		if (cand_pd2 == b2_pd2)
			continue;
		if (mdev_guest_mem_rw(m, cand_pd2, false, &e1, 8, false) || (e1 & 1ULL) || gmmu_v2_pde_ap(e1) != 0)
			continue;
		pd1 = gmmu_v2_addr4k(e1, false);
		if (pd1 == b2_pd1)
			continue;
		if (mdev_guest_mem_rw(m, pd1, false, &e0, 8, false) || (e0 & 1ULL) || gmmu_v2_pde_ap(e0) != 0)
			continue;
		pd0 = gmmu_v2_addr4k(e0, false);
		if (!pd0 || pd0 == b2_pd0)
			continue;
		if (mdev_guest_mem_rw(m, pd0, false, pd0_0, 16, false))
			continue;
		if (mdev_guest_mem_rw(m, pd0 + 127ULL * 16ULL, false, pd0_127, 16, false))
			continue;
		if (!(pd0_0[0] & 1ULL) && gmmu_v2_pde_ap(pd0_0[0]) == 0 &&
		    !(pd0_127[1] & 1ULL) && gmmu_v2_pde_ap(pd0_127[1]) == 0) {
			pd3e = ((cand_pd2 >> 4) & 0x0000000fffffff00ULL) | 0x2ULL;
			WRITE_ONCE(m->bar1_pd3e, pd3e);
			pr_info("vgpu_rs[vm%u]: discovered BAR1 pd3e=0x%llx (PD2=0x%llx -> PD1=0x%llx -> PD0=0x%llx)\n",
				m->vm_id, pd3e, cand_pd2, pd1, pd0);
			return pd3e;
		}
	}
	return 0;
}

static ssize_t vgpu_vfio_read(struct vfio_device *vdev, char __user *buf,
			      size_t count, loff_t *ppos)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	u64 pos = (u64)*ppos;
	u32 region = (u32)(pos >> 40);
	u64 off = pos & ((1ULL << 40) - 1ULL);
	u8 tmp[8];

	if (region == VFIO_PCI_CONFIG_REGION_INDEX) {
		size_t n;
		if (off >= VGPU_MDEV_CFG_SIZE)
			return -EINVAL;
		n = min_t(size_t, count, VGPU_MDEV_CFG_SIZE - off);
		if (copy_to_user(buf, m->pci_cfg + off, n))
			return -EFAULT;
		*ppos += n;
		return n;
	}
	if (region == VFIO_PCI_BAR0_REGION_INDEX) {
		if (off + count > VGPU_MDEV_BAR0_SIZE || count > sizeof(tmp))
			return -EINVAL;
		mdev_bar0_read(m, (u32)off, tmp, count);
		if (copy_to_user(buf, tmp, count))
			return -EFAULT;
		*ppos += count;
		return count;
	}
	if (region == VFIO_PCI_BAR1_REGION_INDEX) {
		u64 pd3e = mdev_ensure_bar1_pd3e(m);
		size_t done = 0;
		if (off + count > VGPU_MDEV_BAR1_SIZE || count > sizeof(tmp))
			return -EINVAL;
		memset(tmp, 0, count);
		/* Split at 4 KiB page boundaries and translate each chunk independently (Astra #21). */
		while (done < count) {
			u64 cur = off + done;
			size_t chunk = min_t(size_t, count - done, 0x1000u - (size_t)(cur & 0xfffu));
			if (pd3e) {
				u64 pa = 0;
				bool is_sys = false;
				if (!mdev_gmmu_v2_walk(m, pd3e, cur, &pa, &is_sys))
					mdev_guest_mem_rw(m, pa, is_sys, tmp + done, chunk, false);
			} else {
				mdev_guest_mem_rw(m, cur, false, tmp + done, chunk, false);
			}
			done += chunk;
		}
		if (copy_to_user(buf, tmp, count))
			return -EFAULT;
		*ppos += count;
		return count;
	}
	if (region == VFIO_PCI_BAR3_REGION_INDEX) {
		u64 pd3e = READ_ONCE(m->bar2_pd3e);
		size_t done = 0;
		if (off + count > VGPU_MDEV_BAR3_SIZE || count > sizeof(tmp))
			return -EINVAL;
		memset(tmp, 0, count);
		while (done < count) {
			u64 cur = off + done;
			size_t chunk = min_t(size_t, count - done, 0x1000u - (size_t)(cur & 0xfffu));
			u64 pa = 0;
			bool is_sys = false;
			if (pd3e && !mdev_gmmu_v2_walk(m, pd3e, cur, &pa, &is_sys))
				mdev_guest_mem_rw(m, pa, is_sys, tmp + done, chunk, false);
			done += chunk;
		}
		if (copy_to_user(buf, tmp, count))
			return -EFAULT;
		*ppos += count;
		return count;
	}
	return -EINVAL;
}

static ssize_t vgpu_vfio_write(struct vfio_device *vdev, const char __user *buf,
			       size_t count, loff_t *ppos)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	u64 pos = (u64)*ppos;
	u32 region = (u32)(pos >> 40);
	u64 off = pos & ((1ULL << 40) - 1ULL);
	u8 tmp[8];

	if (region == VFIO_PCI_CONFIG_REGION_INDEX) {
		size_t n;
		u8 kbuf[64];
		if (off >= VGPU_MDEV_CFG_SIZE)
			return -EINVAL;
		n = min_t(size_t, count, min_t(size_t, sizeof(kbuf), VGPU_MDEV_CFG_SIZE - off));
		if (copy_from_user(kbuf, buf, n))
			return -EFAULT;
		mdev_cfg_write_bytes(m, (loff_t)off, kbuf, n);
		*ppos += n;
		return n;
	}
	if (region == VFIO_PCI_BAR0_REGION_INDEX) {
		if (off + count > VGPU_MDEV_BAR0_SIZE || count > sizeof(tmp))
			return -EINVAL;
		if (copy_from_user(tmp, buf, count))
			return -EFAULT;
		mdev_bar0_write(m, (u32)off, tmp, count);
		*ppos += count;
		return count;
	}
	if (region == VFIO_PCI_BAR1_REGION_INDEX) {
		u64 pd3e = mdev_ensure_bar1_pd3e(m);
		size_t done = 0;
		if (off + count > VGPU_MDEV_BAR1_SIZE || count > sizeof(tmp))
			return -EINVAL;
		if (copy_from_user(tmp, buf, count))
			return -EFAULT;
		while (done < count) {
			u64 cur = off + done;
			size_t chunk = min_t(size_t, count - done, 0x1000u - (size_t)(cur & 0xfffu));
			if (pd3e) {
				u64 pa = 0;
				bool is_sys = false;
				if (!mdev_gmmu_v2_walk(m, pd3e, cur, &pa, &is_sys))
					mdev_guest_mem_rw(m, pa, is_sys, tmp + done, chunk, true);
			} else {
				mdev_guest_mem_rw(m, cur, false, tmp + done, chunk, true);
			}
			done += chunk;
		}
		*ppos += count;
		return count;
	}
	if (region == VFIO_PCI_BAR3_REGION_INDEX) {
		u64 pd3e = READ_ONCE(m->bar2_pd3e);
		size_t done = 0;
		if (off + count > VGPU_MDEV_BAR3_SIZE || count > sizeof(tmp))
			return -EINVAL;
		if (copy_from_user(tmp, buf, count))
			return -EFAULT;
		while (done < count) {
			u64 cur = off + done;
			size_t chunk = min_t(size_t, count - done, 0x1000u - (size_t)(cur & 0xfffu));
			u64 pa = 0;
			bool is_sys = false;
			if (pd3e && !mdev_gmmu_v2_walk(m, pd3e, cur, &pa, &is_sys))
				mdev_guest_mem_rw(m, pa, is_sys, tmp + done, chunk, true);
			done += chunk;
		}
		*ppos += count;
		return count;
	}
	return -EINVAL;
}

static int vgpu_fill_region_info(struct vfio_region_info *info)
{
	info->cap_offset = 0;
	info->offset = (u64)info->index << 40;
	switch (info->index) {
	case VFIO_PCI_BAR0_REGION_INDEX:
		info->size = VGPU_MDEV_BAR0_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		return 0;
	case VFIO_PCI_BAR1_REGION_INDEX:
		info->size = VGPU_MDEV_BAR1_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		return 0;
	case VFIO_PCI_BAR3_REGION_INDEX:
		info->size = VGPU_MDEV_BAR3_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		return 0;
	case VFIO_PCI_BAR2_REGION_INDEX:
	case VFIO_PCI_BAR4_REGION_INDEX:
	case VFIO_PCI_BAR5_REGION_INDEX:
	case VFIO_PCI_ROM_REGION_INDEX:
	case VFIO_PCI_VGA_REGION_INDEX:
		info->size = 0;
		info->flags = 0;
		return 0;
	case VFIO_PCI_CONFIG_REGION_INDEX:
		info->size = VGPU_MDEV_CFG_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		return 0;
	default:
		return -EINVAL;
	}
}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
static int vgpu_vfio_get_region_info_caps(struct vfio_device *vdev,
					  struct vfio_region_info *info,
					  struct vfio_info_cap *caps)
{
	return vgpu_fill_region_info(info);
}
#endif

static int vgpu_vfio_set_irqs(struct vgpu_rs_mdev *m, unsigned long arg)
{
	struct vfio_irq_set hdr;
	unsigned long minsz = offsetof(struct vfio_irq_set, data);
	s32 *fds = NULL;
	unsigned long flags;
	u32 i;

	if (copy_from_user(&hdr, (void __user *)arg, minsz))
		return -EFAULT;
	if (hdr.argsz < minsz || hdr.index >= VFIO_PCI_NUM_IRQS)
		return -EINVAL;
	if (hdr.flags & VFIO_IRQ_SET_DATA_NONE) {
		if (hdr.count == 0) {
			spin_lock_irqsave(&m->irq_lock, flags);
			if (hdr.index == VFIO_PCI_MSIX_IRQ_INDEX)
				m->msix_enabled = false;
			else if (hdr.index == VFIO_PCI_MSI_IRQ_INDEX)
				m->msi_enabled = false;
			spin_unlock_irqrestore(&m->irq_lock, flags);
		}
		return 0;
	}
	if (!(hdr.flags & VFIO_IRQ_SET_DATA_EVENTFD))
		return 0;
	if (hdr.count == 0 || hdr.start >= VGPU_MDEV_MAX_IRQS ||
	    hdr.count > VGPU_MDEV_MAX_IRQS - hdr.start)
		return -EINVAL;
	if (hdr.argsz < minsz + hdr.count * sizeof(s32))
		return -EINVAL;

	fds = kmalloc_array(hdr.count, sizeof(s32), GFP_KERNEL);
	if (!fds)
		return -ENOMEM;
	if (copy_from_user(fds, (void __user *)(arg + minsz), hdr.count * sizeof(s32))) {
		kfree(fds);
		return -EFAULT;
	}

	for (i = 0; i < hdr.count; i++) {
		struct eventfd_ctx *efd = NULL, *old = NULL;
		u32 vec = hdr.start + i;

		if (fds[i] >= 0) {
			efd = eventfd_ctx_fdget(fds[i]);
			if (IS_ERR(efd)) {
				kfree(fds);
				return PTR_ERR(efd);
			}
		}
		spin_lock_irqsave(&m->irq_lock, flags);
		if (hdr.index == VFIO_PCI_INTX_IRQ_INDEX && vec == 0) {
			old = m->intx_efd;
			m->intx_efd = efd;
		} else if (hdr.index == VFIO_PCI_MSI_IRQ_INDEX && vec == 0) {
			old = m->msi_efd;
			m->msi_efd = efd;
			m->msi_enabled = (efd != NULL);
		} else if (hdr.index == VFIO_PCI_MSIX_IRQ_INDEX) {
			old = m->msix_efds[vec];
			m->msix_efds[vec] = efd;
			if (efd)
				m->msix_enabled = true;
		} else {
			old = efd;
		}
		spin_unlock_irqrestore(&m->irq_lock, flags);
		if (old)
			eventfd_ctx_put(old);
	}
	kfree(fds);
	return 0;
}

static long vgpu_vfio_ioctl(struct vfio_device *vdev, unsigned int cmd, unsigned long arg)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	unsigned long minsz;

	if (cmd == VFIO_DEVICE_GET_INFO) {
		struct vfio_device_info info;
		minsz = offsetofend(struct vfio_device_info, num_irqs);
		if (copy_from_user(&info, (void __user *)arg, minsz))
			return -EFAULT;
		if (info.argsz < minsz)
			return -EINVAL;
		info.flags = VFIO_DEVICE_FLAGS_PCI | VFIO_DEVICE_FLAGS_RESET;
		info.num_regions = VFIO_PCI_NUM_REGIONS;
		info.num_irqs = VFIO_PCI_NUM_IRQS;
		return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
	}
	if (cmd == VFIO_DEVICE_RESET) {
		unsigned long flags;
		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_reset(m->bar0_model);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
		reinit_completion(&m->reset_done);
		atomic_set(&m->reset_pending, 1);
		wake_up_interruptible(&m->gsp_wq);
		/* Complete reset synchronously so caller never races worker cleanup (Astra #13). */
		if (m->gsp_thread) {
			if (!wait_for_completion_timeout(&m->reset_done, msecs_to_jiffies(5000)))
				return -ETIMEDOUT;
		}
		return 0;
	}
	if (cmd == VFIO_DEVICE_GET_REGION_INFO) {
		struct vfio_region_info info;
		int rc;
		minsz = offsetofend(struct vfio_region_info, offset);
		if (copy_from_user(&info, (void __user *)arg, minsz))
			return -EFAULT;
		if (info.argsz < minsz)
			return -EINVAL;
		rc = vgpu_fill_region_info(&info);
		if (rc)
			return rc;
		return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
	}
	if (cmd == VFIO_DEVICE_GET_IRQ_INFO) {
		struct vfio_irq_info info;
		minsz = offsetofend(struct vfio_irq_info, count);
		if (copy_from_user(&info, (void __user *)arg, minsz))
			return -EFAULT;
		if (info.argsz < minsz)
			return -EINVAL;
		switch (info.index) {
		case VFIO_PCI_INTX_IRQ_INDEX:
		case VFIO_PCI_MSI_IRQ_INDEX:
			info.flags = VFIO_IRQ_INFO_EVENTFD;
			info.count = 1;
			break;
		case VFIO_PCI_MSIX_IRQ_INDEX:
			info.flags = VFIO_IRQ_INFO_EVENTFD | VFIO_IRQ_INFO_AUTOMASKED;
			info.count = VGPU_MDEV_MAX_IRQS;
			break;
		default:
			info.flags = 0;
			info.count = 0;
			break;
		}
		return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
	}
	if (cmd == VFIO_DEVICE_SET_IRQS)
		return vgpu_vfio_set_irqs(m, arg);

	return -ENOTTY;
}

static void vgpu_vfio_dma_unmap(struct vfio_device *vdev, u64 iova, u64 length)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pin_entry *pe, *pe_tmp;
	u64 end;
	bool unmapped_any = false;

	if (!length || iova + length < iova)
		return;
	end = iova + length;

	/* Revoke matching entries from pin_cache, flush GPU TLB, and unpin (Astra #9). */
	mutex_lock(&m->pin_lock);
	list_for_each_entry_safe(pe, pe_tmp, &m->pin_list, lnode) {
		if (pe->iova >= iova && pe->iova < end) {
			hlist_del(&pe->hnode);
			list_del(&pe->lnode);
			dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
			vfio_unpin_pages(&m->vdev, pe->iova, 1);
			kfree(pe);
			if (m->pin_count > 0)
				m->pin_count--;
			unmapped_any = true;
		}
	}
	mutex_unlock(&m->pin_lock);
	if (unmapped_any) {
		atomic_set(&m->pt_vram_dirty, 1);
		(void)mdev_flush_phys_mmu(d);
	}
}

static const struct vfio_device_ops vgpu_rs_vfio_ops = {
	.name = "vgpu_rs_vfio",
	.init = vgpu_vfio_init,
	.release = vgpu_vfio_release,
	.open_device = vgpu_vfio_open,
	.close_device = vgpu_vfio_close,
	.read = vgpu_vfio_read,
	.write = vgpu_vfio_write,
	.ioctl = vgpu_vfio_ioctl,
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
	.get_region_info_caps = vgpu_vfio_get_region_info_caps,
#endif
	.dma_unmap = vgpu_vfio_dma_unmap,
	.bind_iommufd = vfio_iommufd_emulated_bind,
	.unbind_iommufd = vfio_iommufd_emulated_unbind,
	.attach_ioas = vfio_iommufd_emulated_attach_ioas,
	.detach_ioas = vfio_iommufd_emulated_detach_ioas,
};

/* -------------------------------------------------------------------------
 * mdev_driver probe / remove / sysfs callbacks
 * ------------------------------------------------------------------------- */

static struct vgpu_mdev_type_desc *find_type_desc(struct mdev_type *mt)
{
	return container_of(mt, struct vgpu_mdev_type_desc, mtype);
}

static unsigned int vgpu_mdev_get_available(struct mdev_type *mtype)
{
	struct vgpu_mdev_type_desc *td = find_type_desc(mtype);
	struct vgpu_rs_dev *d = g_mdev_parent_dev;
	struct vgpu_rs_mdev *m;
	u32 active = 0;

	if (!d)
		return 0;
	mutex_lock(&d->mdev_lock);
	list_for_each_entry(m, &d->mdev_list, list) {
		if (m->type_desc == td)
			active++;
	}
	mutex_unlock(&d->mdev_lock);
	return active >= td->max_instances ? 0 : td->max_instances - active;
}

static ssize_t vgpu_mdev_show_description(struct mdev_type *mtype, char *buf)
{
	struct vgpu_mdev_type_desc *td = find_type_desc(mtype);

	return sysfs_emit(buf, "framebuffer=%lluM, max_instance=%u, chip=GA102\n",
			  td->vram_bytes >> 20, td->max_instances);
}

static int vgpu_mdev_probe(struct mdev_device *mdev)
{
	struct vgpu_rs_dev *d = g_mdev_parent_dev;
	struct vgpu_mdev_type_desc *td = find_type_desc(mdev->type);
	struct vgpu_rs_mdev *m;
	int rc;

	if (!d || !d->gsp_booted || !d->fbheap)
		return -ENODEV;

	m = vfio_alloc_device(vgpu_rs_mdev, vdev, &mdev->dev, &vgpu_rs_vfio_ops);
	if (IS_ERR(m))
		return PTR_ERR(m);

	m->mdev = mdev;
	m->parent = d;
	m->type_desc = td;
	spin_lock_init(&m->bar0_lock);
	spin_lock_init(&m->irq_lock);
	spin_lock_init(&m->pdb_lock);
	mutex_init(&m->chan_lock);
	mutex_init(&m->pin_lock);
	mutex_init(&m->pt_lock);
	init_completion(&m->reset_done);
	INIT_LIST_HEAD(&m->pin_list);
	INIT_LIST_HEAD(&m->contig_list);
	INIT_LIST_HEAD(&m->pt_list);
	bitmap_zero(m->pt_page_bloom, 65536);
	atomic_set(&m->pt_vram_dirty, 1);
	m->has_sys_pt = false;
	{
		u32 hi;
		for (hi = 0; hi < ARRAY_SIZE(m->pin_ht); hi++)
			INIT_HLIST_HEAD(&m->pin_ht[hi]);
		for (hi = 0; hi < ARRAY_SIZE(m->pt_ht); hi++)
			INIT_HLIST_HEAD(&m->pt_ht[hi]);
	}
	init_waitqueue_head(&m->gsp_wq);
	atomic_set(&m->open_count, 0);
	atomic_set(&m->gsp_kick, 0);
	atomic_set(&m->reset_pending, 0);

	m->bar0_model = kvzalloc(vgpu_guest_bar0_storage_size(), GFP_KERNEL);
	m->rpc_req_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_tx_host_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_rsp_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_frame_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	if (!m->bar0_model || !m->rpc_req_buf || !m->rpc_tx_host_buf ||
	    !m->rpc_rsp_buf || !m->rpc_frame_buf) {
		rc = -ENOMEM;
		goto err_put;
	}

	mutex_lock(&d->mdev_lock);
	m->vm_id = ++d->next_vm_id;
	m->generation = ++d->next_generation;
	m->handle_prefix = 0xc1d00000u | ((m->vm_id & 0x0fu) << 16);
	mutex_unlock(&d->mdev_lock);

	/* Allocate disjoint real RTX 3090 VRAM slice via Verus-verified FbHeap! */
	mutex_lock(&d->heap_lock);
	rc = vgpu_fbheap_alloc_slice(d->fbheap, m->vm_id, m->generation,
				     td->vram_bytes, &m->slice);
	mutex_unlock(&d->heap_lock);
	if (rc != VGPU_OK) {
		pr_err("vgpu_rs[vm%u]: Verus FbHeap alloc_slice(%llu MiB) FAILED rc=%d\n",
		       m->vm_id, td->vram_bytes >> 20, rc);
		goto err_put;
	}
	m->slice_valid = true;

	rc = vgpu_guest_bar0_init(m->bar0_model, m->slice.size);
	if (rc != VGPU_OK)
		goto err_slice;

	mdev_init_pci_cfg(m);
	dev_set_drvdata(&mdev->dev, m);

	rc = vfio_register_emulated_iommu_dev(&m->vdev);
	if (rc) {
		pr_err("vgpu_rs[vm%u]: vfio_register_emulated_iommu_dev FAILED rc=%d\n",
		       m->vm_id, rc);
		goto err_slice;
	}
	m->vfio_registered = true;

	mutex_lock(&d->mdev_lock);
	list_add_tail(&m->list, &d->mdev_list);
	mutex_unlock(&d->mdev_lock);

	pr_info("vgpu_rs[vm%u]: created mdev %s type=%s real VRAM slice=[0x%llx..0x%llx) (%llu MiB)\n",
		m->vm_id, dev_name(&mdev->dev), td->mtype.sysfs_name,
		m->slice.base, m->slice.base + m->slice.size, m->slice.size >> 20);
	return 0;

err_slice:
	if (m->slice_valid) {
		mutex_lock(&d->heap_lock);
		vgpu_fbheap_release_slice(d->fbheap, &m->slice, 1);
		mutex_unlock(&d->heap_lock);
		m->slice_valid = false;
	}
err_put:
	vfio_put_device(&m->vdev);
	return rc;
}

static void vgpu_mdev_remove(struct mdev_device *mdev)
{
	struct vgpu_rs_mdev *m = dev_get_drvdata(&mdev->dev);
	struct vgpu_rs_dev *d;

	if (!m)
		return;
	d = m->parent;

	if (m->vfio_registered) {
		vfio_unregister_group_dev(&m->vdev);
		m->vfio_registered = false;
	}

	mutex_lock(&d->mdev_lock);
	list_del(&m->list);
	mutex_unlock(&d->mdev_lock);

	guest_free_all_root_clients(m);
	mdev_clear_irqs(m);

	if (m->slice_valid && d->fbheap) {
		u32 first_blk = (u32)(m->slice.base >> 21);
		u32 blk_cnt = (u32)(m->slice.size >> 21);
		struct vgpu_scrub_ticket t;
		uint64_t fence = 0;
		bool scrub_started = false;
		int zrc = -EIO;

		mutex_lock(&d->heap_lock);
		vgpu_fbheap_release_slice(d->fbheap, &m->slice, 1);
		if (!m->teardown_quarantined &&
		    vgpu_fbheap_scrub_begin(d->fbheap, first_blk, blk_cnt, &t) == VGPU_OK &&
		    vgpu_fbheap_scrub_submit(d->fbheap, &t, &fence) == VGPU_OK)
			scrub_started = true;
		mutex_unlock(&d->heap_lock);

		/* Physically zero-fill and readback-verify the released VRAM slice BEFORE
		 * marking blocks FreeClean; quarantine on failure (Astra #1). */
		if (scrub_started) {
			ktime_t t0 = ktime_get();
			zrc = vgpu_rs_phys_vram_zero(d, m->slice.base, m->slice.size);
			mutex_lock(&d->heap_lock);
			vgpu_fbheap_scrub_done(d->fbheap, &t, fence,
					       zrc == 0 ? 1 : 0,
					       zrc == 0 ? 1 : 0);
			mutex_unlock(&d->heap_lock);
			if (zrc == 0)
				pr_info("vgpu_rs[vm%u]: physically scrubbed %llu MiB VRAM slice in %lld ms\n",
					m->vm_id, m->slice.size >> 20, ktime_ms_delta(ktime_get(), t0));
			else
				pr_err("vgpu_rs[vm%u]: physical VRAM scrub FAILED rc=%d — slice quarantined!\n",
				       m->vm_id, zrc);
		}
		m->slice_valid = false;
	}

	pr_info("vgpu_rs[vm%u]: removed mdev %s cleanly\n", m->vm_id, dev_name(&mdev->dev));
	vfio_put_device(&m->vdev);
}

static struct mdev_driver vgpu_rs_mdev_driver = {
	.device_api = VFIO_DEVICE_API_PCI_STRING,
	.max_instances = 4,
	.probe = vgpu_mdev_probe,
	.remove = vgpu_mdev_remove,
	.get_available = vgpu_mdev_get_available,
	.show_description = vgpu_mdev_show_description,
	.driver = {
		.name = "vgpu_rs_mdev",
	},
};

int vgpu_rs_mdev_init(struct vgpu_rs_dev *d)
{
	int rc;

	g_mdev_parent_dev = d;
	mutex_lock(&g_singleton_lock);
	memset(&g_sgl_0afe, 0, sizeof(g_sgl_0afe));
	memset(&g_sgl_0a9f, 0, sizeof(g_sgl_0a9f));
	memset(&g_sgl_uvm_fault_buf, 0, sizeof(g_sgl_uvm_fault_buf));
	memset(&g_sgl_uvm_shadow_fault, 0, sizeof(g_sgl_uvm_shadow_fault));
	memset(&g_sgl_uvm_access_cntr, 0, sizeof(g_sgl_uvm_access_cntr));
	mutex_unlock(&g_singleton_lock);
	mutex_lock(&g_golden_lock);
	g_golden_ctx_done = false;
	g_golden_owner_vm_id = 0;
	memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
	mutex_unlock(&g_golden_lock);
	INIT_LIST_HEAD(&d->mdev_list);
	mutex_init(&d->mdev_lock);

	rc = mdev_register_driver(&vgpu_rs_mdev_driver);
	if (rc) {
		pr_err("vgpu_rs: mdev_register_driver FAILED rc=%d\n", rc);
		return rc;
	}
	d->mdev_driver_registered = true;

	rc = mdev_register_parent(&d->mdev_parent, &d->pdev->dev,
				  &vgpu_rs_mdev_driver,
				  g_mdev_type_ptrs, ARRAY_SIZE(g_mdev_type_ptrs));
	if (rc) {
		pr_err("vgpu_rs: mdev_register_parent FAILED rc=%d\n", rc);
		mdev_unregister_driver(&vgpu_rs_mdev_driver);
		d->mdev_driver_registered = false;
		return rc;
	}
	d->mdev_parent_registered = true;
	pr_info("vgpu_rs: M6 VFIO-mdev parent registered on %s (types: 4g x4, 8g x2)\n",
		pci_name(d->pdev));
	return 0;
}

void vgpu_rs_mdev_exit(struct vgpu_rs_dev *d)
{
	u32 gk;

	if (!d)
		return;
	/* Unregister mdev parent & driver FIRST so all mdev users drain before freeing golden bufs (Astra #7). */
	if (d->mdev_parent_registered) {
		mdev_unregister_parent(&d->mdev_parent);
		d->mdev_parent_registered = false;
	}
	if (d->mdev_driver_registered) {
		mdev_unregister_driver(&vgpu_rs_mdev_driver);
		d->mdev_driver_registered = false;
	}
	mutex_lock(&g_golden_lock);
	for (gk = 0; gk < 3u; gk++) {
		kvfree(g_golden_bufs[gk].data);
		g_golden_bufs[gk].data = NULL;
		g_golden_bufs[gk].snap_len = 0;
	}
	g_golden_ctx_done = false;
	g_golden_owner_vm_id = 0;
	mutex_unlock(&g_golden_lock);
	g_mdev_parent_dev = NULL;
}
