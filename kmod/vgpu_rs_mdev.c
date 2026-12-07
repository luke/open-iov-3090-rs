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
#include <linux/highmem.h>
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
#include <linux/scatterlist.h>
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

#define VGPU_MDEV_BAR0_SIZE             (16ULL << 20)
#define VGPU_MDEV_BAR1_SIZE             (256ULL << 20) /* full 256 MiB PCI BAR1 required by Windows WDDM */
#define VGPU_MDEV_BAR1_MAX_PD0_SLOTS    128u /* 256 MiB / 2 MiB (full BAR1 in ReBAR mode) */
#define VGPU_MDEV_BAR1_MAX_SLOTS_CAP    24u  /* up to 24 x 256 MiB = 6 GiB in 8 GiB PF BAR1 */
#define VGPU_MDEV_BAR1_LEGACY_MMAP_SIZE (64ULL << 20) /* 256 MiB PF fallback: [0..64 MiB) per VM */
#define VGPU_MDEV_BAR1_LEGACY_PD0_SLOTS 32u  /* 64 MiB / 2 MiB */
#define VGPU_MDEV_BAR1_LEGACY_BASE_SLOT 32u  /* reserve phys [0..64 MiB) untouched for GSP-RM */
#define VGPU_MDEV_BAR1_LEGACY_MAX_SLOTS 3u   /* 3 x 64 MiB disjoint EPT windows in phys [64M..256M) */
#define VGPU_MDEV_BAR1_REBAR_PD1_BASE   1u   /* leave GSP-RM PD1[0] ([0..512 MiB)) 100% untouched */
#define VGPU_MDEV_BAR1_REBAR_MAX_PD1    12u  /* PD1[1..12] = 6 GiB = 24 x 256 MiB inside [512M..6.5G) */
#define VGPU_MDEV_BAR1_REBAR_SLOT_STRIDE (544ULL << 10) /* 512 KiB PT_SMALL + 32 KiB PT_BIG per VM */
#define VGPU_MDEV_BAR1_REBAR_PD0_OFF     (13ULL << 20)  /* 12 x 4 KiB host VRAM PD0 pages */
#define VGPU_MDEV_BAR1_REBAR_SCRATCH_OFF (14ULL << 20)  /* 2 MiB-aligned self-test scratch */
#define VGPU_MDEV_BAR3_SIZE             (32ULL << 20)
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
	u32 bar1_slot;       /* disjoint hardware BAR1 EPT slot (0..d->bar1_max_slots-1) */
	u64 bar1_hw_off;     /* ReBAR: 512 MiB + slot*256 MiB; legacy: 64 MiB + slot*64 MiB */
	u64 bar1_pd0_cache[VGPU_MDEV_BAR1_MAX_PD0_SLOTS * 2u];
	u64 bar1_pt_hash[VGPU_MDEV_BAR1_MAX_PD0_SLOTS * 2u];
	DECLARE_BITMAP(bar1_pt_bloom, 65536);
	DECLARE_BITMAP(bar1_4k_bloom, 65536);
	u64 bar1_2m_pa[VGPU_MDEV_BAR1_MAX_PD0_SLOTS];
	u64 bar1_new_2m_pa[VGPU_MDEV_BAR1_MAX_PD0_SLOTS]; /* scratch under pt_lock (off stack) */
	u32 bar1_2m_cnt;
	bool bar1_has_mapped_vram;
	bool bar1_revoked;
	u32 xp_cya1;
	bool xp_cya1_init;
	spinlock_t bar1_sync_lock;
	struct vgpu_bar1_sync_state bar1_sync;
	atomic_t doorbell_seen;

	/* Per-VM pinned guest sysmem pages (O(1) hash table, IOMMU dma_map_page safe) */
	struct mutex pin_lock;
	struct hlist_head pin_ht[1024];
	struct list_head pin_list;
	u32 pin_count;
	struct hlist_head run_ht[256];
	struct list_head run_list;
	u32 run_count;

	/* Per-VM handle namespace base, Verus HandleMap/TokenMap, & tracked root clients */
	u32 handle_prefix;
	struct mutex map_lock;
	void *hmap;
	void *tmap;
	u32 root_clients[256];
	u32 root_client_count;
	bool teardown_quarantined;
	struct vgpu_release_fsm *rel_fsm;
	struct vgpu_fence_queue *fence_q;
	u64 chan_inc_gen;
	u64 mirror_epoch;
	u64 submit_seq;
	struct completion reset_done;
	u64 rpc_count;
	u8 *rpc_req_buf;
	u8 *rpc_tx_host_buf;
	u8 *rpc_rsp_buf;
	u8 *rpc_frame_buf;
	u32 split_fn;
	u32 split_seq;
	size_t split_rem;
	size_t split_first_len;
	size_t split_exp_rem;
	u8 split_hdr[32];

	/* Per-mdev channel & SET_PAGE_DIR lock (protects chans[] and set_pd3[] across RPC + VFIO) */
	struct mutex chan_lock;
	spinlock_t pdb_lock; /* leaf spinlock for inst+0x200 PDB & inst-overlap checks */
	/* Tracked guest channels (physical CE + virtual user channels) */
	struct vgpu_guest_chan {
		bool active;
		bool is_phys_ce;
		u32 hc;
		u32 hp;
		u32 h_dev;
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
		u32 last_gp_put;
		u32 carry_non_ce_skip;
		u32 ce_src_pm;
		u32 ce_dst_pm;
		u32 ce_in_hi;
		u32 ce_in_lo;
		u32 ce_out_hi;
		u32 ce_out_lo;
		u32 ce_pitch_in;
		u32 ce_pitch_out;
		u32 ce_line_len;
		u32 ce_line_cnt;
		u32 ce_remap_ca;
		u32 ce_remap_cb;
		u32 ce_remap_comp;
		u32 ce_sem_hi;
		u32 ce_sem_lo;
		u32 ce_sem_pay;
		u32 host_sem_hi;
		u32 host_sem_lo;
		u32 host_sem_pay;
		u32 host_sem_hi2;
		u32 host_sem_lo2;
		u32 host_sem_pay2;
		bool is_ce_chan;
		bool has_gr_obj;
		bool is_nvdec_chan;
		bool is_nvenc_chan;
		bool runlist_locked;
		u8 ce_subch_mask;
		u8 ce_dirty_state; /* 0=idle, 1=in-flight CE PT write waiting completion */
		u32 ce_dirty_put;
		bool ce_sem_valid;
		u64 ce_sem_va;
		u32 ce_sem_val;
		bool ce_dirty_bar;
		bool ce_dirty_full;
		u32 ce_dirty_cnt;
		u64 ce_dirty_pages[32];
		bool guest_pdb_valid;
		bool mirror_installed;
		bool inst_protected;
		bool is_golden_emul;
		struct vgpu_chan_submit_state submit;
		u8 guest_pdb[8];
		u64 mirror_pd3_dma;
		u64 pd3_cache[4];
		u32 pd3_cache_gen;
	} chans[256];
	struct {
		bool active;
		u32 hc;
		u32 hp;
		u32 ho;
	} tsgs[128];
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
	} set_pd3[64];

	/* Verus-verified host GMMU v2 mirror page table pool (stable heap nodes, O(1) hash) */
	struct mutex pt_lock;
	struct hlist_head pt_ht[256];
	struct list_head pt_list;
	u32 pt_node_count;
	atomic_t pt_vram_dirty;
	bool has_sys_pt;
	bool pt_any_changed;
	DECLARE_BITMAP(pt_page_bloom, 65536);

	/* Per-page dirty tracker for VRAM page tables (avoids re-reading clean PTs over PRAMIN) */
	spinlock_t dirty_pt_lock;
	u64 dirty_pt_pages[512];
	u64 drain_pt_pages[512]; /* scratch buffer under pt_lock (keeps kernel stack tiny) */
	u32 dirty_pt_cnt;
	bool pt_full_resync;
	u64 ce_batch_dirty_pages[32]; /* scratch under chan_lock (keeps kernel stack <1024B) */
	u64 ce_batch_miss_vas[16];

	/* Unified direct-mapped software VA->PA TLB for BAR1, BAR3, and CE GPFIFO/PB walks */
	spinlock_t va_tlb_lock;
	atomic_t va_tlb_gen;
	atomic_t bar_tlb_gen;
	DECLARE_BITMAP(bar_pt_bloom, 65536);
	struct {
		u64 pd3e;
		u64 va_pg;
		u64 pa_pg;
		u32 gen;
		bool is_sys;
		bool is_bar;
	} va_tlb[256];

	/* Contiguous host DMA scratch buffers for multi-page non-contiguous guest buffers */
	struct list_head contig_list;
	u32 contig_buf_count;

	/* Lightweight per-VM lock-free microsecond profiler counters (printed on VFIO close) */
	atomic64_t prof_bar1_ops;
	atomic64_t prof_bar1_ns;
	atomic64_t prof_bar3_ops;
	atomic64_t prof_bar3_ns;
	atomic64_t prof_pramin_ops;
	atomic64_t prof_pramin_ns;
	atomic64_t prof_db_ops;
	atomic64_t prof_db_ns;
	atomic64_t prof_vas_fast;
	atomic64_t prof_vas_slow;
	atomic64_t prof_vas_slow_ns;
	atomic64_t prof_full_resync;
	atomic64_t prof_ce_ops;
	atomic64_t prof_ce_ns;
	atomic64_t prof_mmu_ops;
	atomic64_t prof_mmu_ns;
	atomic64_t prof_large_sys_ok;
	atomic64_t prof_large_sys_fallback;
};

struct vgpu_run_entry {
	struct hlist_node hnode;
	struct list_head lnode;
	u64 iova;
	u32 npages;
	struct page **pages;
	struct sg_table sgt;
	dma_addr_t dma;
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
	struct vgpu_pt_node *parent;
	u64 guest_pa;
	bool guest_sys;
	u8 level; /* 3=PD3, 2=PD2, 1=PD1, 0=PD0, 4=PT_SMALL, 5=PT_BIG */
	void *cpu;
	dma_addr_t dma;
	void *gcopy;      /* cached host RAM copy of guest VRAM PT (zero PRAMIN reads when clean) */
	bool gcopy_valid;
	bool dirty;
	bool child_dirty;
	bool has_sys_desc;
	bool multi_parent;
	s32 reserved_slot; /* >= 0: slot index owned by GSP-RM via 0x90f10106 */
	bool hash_valid;
	u64 last_hash;
};

#define VGPU_PT_MAX_NODES 16384u

static int mdev_guest_mem_rw(struct vgpu_rs_mdev *m, u64 pa, bool is_sys,
			     void *buf, size_t len, bool write);
static int mdev_gmmu_v2_walk(struct vgpu_rs_mdev *m, u64 pd3e, u64 va,
			     bool is_bar, u64 *out_pa, bool *out_sys);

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
static bool g_golden_ctx_done;
static u32 g_golden_owner_vm_id;
static DEFINE_MUTEX(g_golden_lock);
static struct {
	u16 bid;
	bool is_sys;
	u64 gpa;
	u64 host_dma;
	u64 sz;
	u32 nz_dw;       /* non-zero dword count; 0 means leave guest buffer intact */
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

static void mdev_bar1_mark_dirty(struct vgpu_rs_mdev *m)
{
	unsigned long flags;

	spin_lock_irqsave(&m->bar1_sync_lock, flags);
	(void)vgpu_bar1_sync_mark_dirty(&m->bar1_sync);
	spin_unlock_irqrestore(&m->bar1_sync_lock, flags);
}

static bool mdev_bar1_needs_sync(struct vgpu_rs_mdev *m)
{
	unsigned long flags;
	bool need;

	spin_lock_irqsave(&m->bar1_sync_lock, flags);
	need = vgpu_bar1_sync_needs(&m->bar1_sync) != 0u;
	spin_unlock_irqrestore(&m->bar1_sync_lock, flags);
	return need;
}

static bool mdev_bar1_is_synced(struct vgpu_rs_mdev *m)
{
	unsigned long flags;
	bool synced;

	spin_lock_irqsave(&m->bar1_sync_lock, flags);
	synced = (m->bar1_sync.synced != 0u);
	spin_unlock_irqrestore(&m->bar1_sync_lock, flags);
	return synced;
}

static bool mdev_bar1_slot_info(const struct vgpu_rs_dev *d, u32 slot,
				struct vgpu_bar1_slot *out)
{
	if (!d || !d->bar1_hw_ready || !out)
		return false;
	return vgpu_bar1_slot_v1(&d->bar1_layout, slot, d->bar1_vram_pd0_pa,
				 d->bar1_vram_pt_pool, out) == VGPU_OK;
}

static void mdev_push_pending_fence(struct vgpu_rs_mdev *m, u32 chan_idx,
				    u64 chan_incarnation, u64 uaddr,
				    bool userd_sys, u32 entries, u32 put_target,
				    bool sem_valid, u64 sem_pa, bool sem_sys,
				    u32 sem_val, bool dirty_full,
				    const u64 *pages, u32 page_cnt)
{
	struct vgpu_pending_fence pf;
	u32 k;

	if (!m->fence_q)
		return;
	memset(&pf, 0, sizeof(pf));
	pf.active = 1u;
	pf.chan_idx = chan_idx;
	pf.chan_incarnation = chan_incarnation;
	pf.uaddr = uaddr;
	pf.userd_is_sys = userd_sys ? 1u : 0u;
	pf.gp_entries = entries ? entries : 1024u;
	pf.put_target = put_target;
	pf.sem_valid = sem_valid ? 1u : 0u;
	pf.sem_pa = sem_pa;
	pf.sem_is_sys = sem_sys ? 1u : 0u;
	pf.sem_val = sem_val;
	if (dirty_full || page_cnt > VGPU_FENCE_MAX_DIRTY_PAGES) {
		pf.dirty_full = 1u;
		pf.dirty_cnt = 0u;
	} else {
		pf.dirty_full = 0u;
		pf.dirty_cnt = page_cnt;
		for (k = 0; k < page_cnt; k++)
			pf.dirty_pages[k] = pages[k];
	}
	(void)vgpu_fence_queue_push(m->fence_q, &pf, NULL);
}

/* -------------------------------------------------------------------------
 * mdev type definitions (1/2/4/8 GiB real RTX 3090 VRAM slices, up to 24 VMs)
 * ------------------------------------------------------------------------- */

#define VGPU_MDEV_MAX_VMS 24u

static struct vgpu_mdev_type_desc g_mdev_types[4] = {
	{
		.mtype = {
			.sysfs_name = "1g",
			.pretty_name = "RTX 3090 1GiB VRAM Slice (Verus-verified)",
		},
		.vram_bytes = 1ULL << 30,
		.max_instances = 20,
	},
	{
		.mtype = {
			.sysfs_name = "2g",
			.pretty_name = "RTX 3090 2GiB VRAM Slice (Verus-verified)",
		},
		.vram_bytes = 2ULL << 30,
		.max_instances = 10,
	},
	{
		.mtype = {
			.sysfs_name = "4g",
			.pretty_name = "RTX 3090 4GiB VRAM Slice (Verus-verified)",
		},
		.vram_bytes = 4ULL << 30,
		.max_instances = 5,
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

static struct mdev_type *g_mdev_type_ptrs[4] = {
	&g_mdev_types[0].mtype,
	&g_mdev_types[1].mtype,
	&g_mdev_types[2].mtype,
	&g_mdev_types[3].mtype,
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

static void mdev_revoke_bar1_hw(struct vgpu_rs_mdev *m);
static int mdev_sync_bar1_hw(struct vgpu_rs_mdev *m);
static void mdev_mark_bar1_mapped_pts_dirty(struct vgpu_rs_mdev *m);

static int guest_post_status_record(struct vgpu_rs_mdev *m, u32 function,
				    u32 rpc_result, u32 rpc_seq,
				    const void *payload, size_t payload_len)
{
	size_t total_len = 0;
	u32 elem_count, i;
	int rc;

	if (!READ_ONCE(m->queue_linked) || !m->rpc_frame_buf)
		return -ENODEV;

	if (mdev_bar1_needs_sync(m) &&
	    READ_ONCE(m->bar2_pd3e) && !READ_ONCE(m->bar1_revoked))
		(void)mdev_sync_bar1_hw(m);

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
	struct vgpu_run_entry *re, *re_tmp;
	struct vgpu_pt_node *pt, *pt_tmp;
	struct vgpu_contig_entry *ce, *ce_tmp;

	{
		unsigned long pflags;
		mutex_lock(&m->chan_lock);
		spin_lock_irqsave(&m->pdb_lock, pflags);
		memset(m->chans, 0, sizeof(m->chans));
		spin_unlock_irqrestore(&m->pdb_lock, pflags);
		memset(m->set_pd3, 0, sizeof(m->set_pd3));
		mutex_unlock(&m->chan_lock);
	}

	/* Revoke all host mirror PTEs (including BAR1 sub-aperture) and flush physical GPU TLB before freeing DMA pages (Astra #9). */
	mutex_lock(&m->pt_lock);
	{
		struct vgpu_bar1_slot bslot;
		if (mdev_bar1_slot_info(d, m->bar1_slot, &bslot)) {
			memset(m->bar1_pd0_cache, 0, (size_t)bslot.pd0_bytes);
			memset(m->bar1_pt_hash, 0, (size_t)bslot.pd0_bytes);
			(void)vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache,
						   (size_t)bslot.pd0_bytes, true);
		}
	}
	bitmap_zero(m->bar1_4k_bloom, 65536);
	m->bar1_2m_cnt = 0;
	m->bar1_has_mapped_vram = false;
	list_for_each_entry(pt, &m->pt_list, lnode) {
		if (pt->cpu)
			memset(pt->cpu, 0, 4096);
	}
	wmb();
	if (m->rel_fsm)
		(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_MARK_LEAVES_CLEARED, 1);
	{
		bool inv_ok = (mdev_flush_phys_mmu(d) == 0);
		unsigned long bflags;

		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_mark_revoked(&m->bar1_sync, inv_ok ? 1u : 0u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		if (!inv_ok)
			m->teardown_quarantined = true;
		if (m->rel_fsm) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_INVALIDATE, inv_ok ? 1u : 0u);
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_VAS_FREED,
						(!m->teardown_quarantined && inv_ok) ? 1u : 0u);
		}
	}

	if (m->teardown_quarantined || (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm))) {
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
		kfree(pt->gcopy);
		kfree(pt);
	}
	m->pt_node_count = 0;
	m->has_sys_pt = false;
	bitmap_zero(m->pt_page_bloom, 65536);
	bitmap_zero(m->bar_pt_bloom, 65536);
	bitmap_zero(m->bar1_pt_bloom, 65536);
	{
		unsigned long dflags;
		spin_lock_irqsave(&m->dirty_pt_lock, dflags);
		m->dirty_pt_cnt = 0;
		m->pt_full_resync = true;
		spin_unlock_irqrestore(&m->dirty_pt_lock, dflags);
	}
	if (m->fence_q)
		(void)vgpu_fence_queue_reset(m->fence_q);
	atomic_inc(&m->va_tlb_gen);
	atomic_inc(&m->bar_tlb_gen);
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
	list_for_each_entry_safe(re, re_tmp, &m->run_list, lnode) {
		u32 off = 0;
		hlist_del(&re->hnode);
		list_del(&re->lnode);
		dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
		sg_free_table(&re->sgt);
		while (off < re->npages) {
			u32 step = min_t(u32, re->npages - off, 512u);
			vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
			off += step;
		}
		kfree(re->pages);
		kfree(re);
	}
	m->run_count = 0;
	list_for_each_entry_safe(ce, ce_tmp, &m->contig_list, lnode) {
		list_del(&ce->lnode);
		if (ce->cpu)
			dma_free_coherent(&d->pdev->dev, ce->size, ce->cpu, ce->dma);
		kfree(ce);
	}
	m->contig_buf_count = 0;
	mutex_unlock(&m->pin_lock);
	if (m->rel_fsm)
		(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_MARK_SYS_UNPINNED, 1);
}

static int mdev_pin_gpa_ex(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma,
			   bool *out_in_2m_run)
{
	struct vgpu_rs_dev *d = m->parent;
	u64 iova = gpa & ~0xfffULL;
	u64 pg_off = gpa & 0xfffULL;
	u64 base2m = iova & ~0x1fffffULL;
	u32 rbkt = (u32)(((base2m >> 21) ^ (base2m >> 29)) & 255ULL);
	u32 bkt = (u32)((iova >> 12) & 1023u);
	struct vgpu_run_entry *re;
	struct vgpu_pin_entry *pe;
	struct page *pg = NULL;
	dma_addr_t dma;
	int rc;

	if (atomic_read(&m->open_count) <= 0)
		return -ENODEV;

	mutex_lock(&m->pin_lock);
	/* Fast path 1: O(1) hit in aligned 2 MiB coalesced IOMMU run cache */
	hlist_for_each_entry(re, &m->run_ht[rbkt], hnode) {
		if (re->iova == base2m && re->npages == 512u) {
			*out_dma = (u64)re->dma + (gpa - base2m);
			if (out_in_2m_run)
				*out_in_2m_run = true;
			mutex_unlock(&m->pin_lock);
			return 0;
		}
	}
	/* Fast path 2: O(1) hit in 4 KiB fallback page cache */
	hlist_for_each_entry(pe, &m->pin_ht[bkt], hnode) {
		if (pe->iova == iova) {
			*out_dma = (u64)pe->dma + pg_off;
			if (out_in_2m_run)
				*out_in_2m_run = false;
			mutex_unlock(&m->pin_lock);
			return 0;
		}
	}

	/* Slow path A: lazily pin and IOMMU-coalesce the enclosing aligned 2 MiB
	 * guest RAM block via dma_map_sgtable so AMD-Vi/VT-d installs a single
	 * contiguous ascending 2 MiB IOVA (and 2 MiB IOMMU hugepage on THP RAM). */
	{
		struct page **pages = kmalloc_array(512u, sizeof(struct page *), GFP_KERNEL);
		u32 pinned = 0;

		if (pages) {
			while (pinned < 512u) {
				rc = vfio_pin_pages(&m->vdev, base2m + ((u64)pinned << 12),
						    512u - pinned,
						    IOMMU_READ | IOMMU_WRITE,
						    pages + pinned);
				if (rc <= 0)
					break;
				pinned += (u32)rc;
			}
			if (pinned == 512u) {
				re = kzalloc(sizeof(*re), GFP_KERNEL);
				if (re) {
					rc = sg_alloc_table_from_pages(&re->sgt, pages, 512u, 0,
								       2UL << 20, GFP_KERNEL);
					if (!rc) {
						rc = dma_map_sgtable(&d->pdev->dev, &re->sgt,
								     DMA_BIDIRECTIONAL, 0);
						if (!rc) {
							dma = sg_dma_address(re->sgt.sgl);
							if (re->sgt.nents == 1 &&
							    sg_dma_len(re->sgt.sgl) == (2u << 20) &&
							    ((u64)dma & 0xfffULL) == 0ULL &&
							    ((u64)dma >> 56) == 0ULL) {
								re->iova = base2m;
								re->npages = 512u;
								re->pages = pages;
								re->dma = dma;
								hlist_add_head(&re->hnode, &m->run_ht[rbkt]);
								list_add_tail(&re->lnode, &m->run_list);
								m->run_count++;
								*out_dma = (u64)dma + (gpa - base2m);
								if (out_in_2m_run)
									*out_in_2m_run = true;
								mutex_unlock(&m->pin_lock);
								atomic64_inc(&m->prof_large_sys_ok);
								return 0;
							}
							dma_unmap_sgtable(&d->pdev->dev, &re->sgt,
									  DMA_BIDIRECTIONAL, 0);
						}
						sg_free_table(&re->sgt);
					}
					kfree(re);
				}
			}
			if (pinned > 0)
				vfio_unpin_pages(&m->vdev, base2m, pinned);
			kfree(pages);
			atomic64_inc(&m->prof_large_sys_fallback);
		}
	}

	/* Slow path B: 4 KiB single-page fallback (e.g. near guest MMIO holes) */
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
	if (out_in_2m_run)
		*out_in_2m_run = false;
	mutex_unlock(&m->pin_lock);
	return 0;
}

static int mdev_pin_gpa(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma)
{
	return mdev_pin_gpa_ex(m, gpa, out_dma, NULL);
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
	node->gcopy = !guest_sys ? kmalloc(level == 5 ? 256u : 4096u, GFP_KERNEL) : NULL;
	node->gcopy_valid = false;
	node->dirty = true;
	node->child_dirty = true;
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

static void mdev_mark_pt_page_dirty(struct vgpu_rs_mdev *m, u64 pg)
{
	unsigned long flags;
	u32 i;

	spin_lock_irqsave(&m->dirty_pt_lock, flags);
	if (!m->pt_full_resync) {
		bool found = false;
		for (i = 0; i < m->dirty_pt_cnt; i++) {
			if (m->dirty_pt_pages[i] == pg) {
				found = true;
				break;
			}
		}
		if (!found) {
			if (m->dirty_pt_cnt < ARRAY_SIZE(m->dirty_pt_pages))
				m->dirty_pt_pages[m->dirty_pt_cnt++] = pg;
			else
				m->pt_full_resync = true;
		}
	}
	spin_unlock_irqrestore(&m->dirty_pt_lock, flags);
	atomic_inc(&m->va_tlb_gen);
	atomic_set(&m->pt_vram_dirty, 1);
}

static void mdev_mark_pt_full_resync(struct vgpu_rs_mdev *m)
{
	unsigned long flags;

	spin_lock_irqsave(&m->dirty_pt_lock, flags);
	m->pt_full_resync = true;
	m->dirty_pt_cnt = 0;
	spin_unlock_irqrestore(&m->dirty_pt_lock, flags);
	atomic_inc(&m->va_tlb_gen);
	atomic_inc(&m->bar_tlb_gen);
	atomic_set(&m->pt_vram_dirty, 1);
}

static bool mdev_propagate_child_dirty(struct vgpu_pt_node *node)
{
	struct vgpu_pt_node *p = node->parent;
	bool saw_multi = node->multi_parent;
	u32 depth = 0;

	while (p && depth < 8u) {
		if (p->multi_parent)
			saw_multi = true;
		p->child_dirty = true;
		p = p->parent;
		depth++;
	}
	return saw_multi;
}

/* Drain recorded dirty VRAM PT pages into per-node dirty flags (caller holds pt_lock). */
static void mdev_drain_dirty_pt_pages(struct vgpu_rs_mdev *m)
{
	unsigned long flags;
	u32 cnt = 0, i;
	bool full = false;
	struct vgpu_pt_node *node;

	spin_lock_irqsave(&m->dirty_pt_lock, flags);
	full = m->pt_full_resync;
	m->pt_full_resync = false;
	if (!full && m->dirty_pt_cnt > 0) {
		cnt = m->dirty_pt_cnt;
		memcpy(m->drain_pt_pages, m->dirty_pt_pages, cnt * sizeof(u64));
	}
	m->dirty_pt_cnt = 0;
	spin_unlock_irqrestore(&m->dirty_pt_lock, flags);

	if (full) {
		atomic64_inc(&m->prof_full_resync);
		list_for_each_entry(node, &m->pt_list, lnode) {
			node->dirty = true;
			node->child_dirty = true;
			node->hash_valid = false;
		}
		return;
	}
	{
		bool any_multi = false;
		for (i = 0; i < cnt; i++) {
			u64 pg = m->drain_pt_pages[i];
			/* A 4 KiB VRAM page may hold a 4 KiB PT/PD or up to sixteen 256 B PT_BIG tables. */
			list_for_each_entry(node, &m->pt_list, lnode) {
				if (!node->guest_sys && (node->guest_pa & ~0xfffULL) == pg) {
					node->dirty = true;
					if (mdev_propagate_child_dirty(node))
						any_multi = true;
				}
			}
		}
		if (any_multi) {
			list_for_each_entry(node, &m->pt_list, lnode) {
				if (node->level <= 2u)
					node->child_dirty = true;
			}
		}
	}
}

/* Read guest PT contents from host RAM cache when clean, else refresh from PRAMIN. */
static int mdev_read_pt_cached(struct vgpu_rs_mdev *m, struct vgpu_pt_node *node,
			       size_t sz, u64 **out_ptr, void **out_tmp)
{
	*out_tmp = NULL;
	if (!node->guest_sys && node->gcopy) {
		if (!node->gcopy_valid || node->dirty) {
			if (mdev_guest_mem_rw(m, node->guest_pa, false, node->gcopy, sz, false))
				return -EIO;
			node->gcopy_valid = true;
			node->dirty = false;
		}
		*out_ptr = (u64 *)node->gcopy;
		return 0;
	}
	*out_tmp = kmalloc(sz, GFP_KERNEL);
	if (!*out_tmp)
		return -ENOMEM;
	if (mdev_guest_mem_rw(m, node->guest_pa, node->guest_sys, *out_tmp, sz, false)) {
		kfree(*out_tmp);
		*out_tmp = NULL;
		return -EIO;
	}
	*out_ptr = (u64 *)*out_tmp;
	return 0;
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

/* Downgrade any already-mirrored writable VID leaf PTE overlapping a newly
 * allocated channel's inst_base to READ_ONLY in-place + flush MMU (Astra #6). */
static void mdev_protect_inst_base_ptes(struct vgpu_rs_mdev *m, u64 inst_base)
{
	struct vgpu_pt_node *node;
	u64 target_lo = m->slice.base + inst_base;
	u64 target_hi = target_lo + 0x1000ULL;
	bool changed = false;

	if (!inst_base)
		return;
	mutex_lock(&m->pt_lock);
	list_for_each_entry(node, &m->pt_list, lnode) {
		u64 *tbl = (u64 *)node->cpu;
		u32 j;
		if (!tbl)
			continue;
		if (node->level == 4u) { /* 4 KiB PT_SMALL */
			for (j = 0; j < 512u; j++) {
				u64 e = tbl[j];
				if ((e & 1ULL) && (((e >> 1) & 3ULL) == 0u) && !(e & (1ULL << 6))) {
					u64 pa = ((e >> 8) & 0x01ffffffULL) << 12;
					if (pa < target_hi && pa + 0x1000ULL > target_lo) {
						WRITE_ONCE(tbl[j], e | (1ULL << 6));
						changed = true;
					}
				}
			}
		} else if (node->level == 5u) { /* 64 KiB PT_BIG */
			for (j = 0; j < 32u; j++) {
				u64 e = tbl[j];
				if ((e & 1ULL) && (((e >> 1) & 3ULL) == 0u) && !(e & (1ULL << 6))) {
					u64 pa = (((e >> 8) & 0x01ffffffULL) << 12) & ~0xffffULL;
					if (pa < target_hi && pa + 0x10000ULL > target_lo) {
						WRITE_ONCE(tbl[j], e | (1ULL << 6));
						changed = true;
					}
				}
			}
		} else if (node->level == 0u) { /* 2 MiB leaf in PD0 big half */
			for (j = 0; j < 256u; j++) {
				u64 e = tbl[j * 2u];
				if ((e & 1ULL) && (((e >> 1) & 3ULL) == 0u) && !(e & (1ULL << 6))) {
					u64 pa = (((e >> 8) & 0x01ffffffULL) << 12) & ~0x1fffffULL;
					if (pa < target_hi && pa + 0x200000ULL > target_lo) {
						WRITE_ONCE(tbl[j * 2u], e | (1ULL << 6));
						changed = true;
					}
				}
			}
		}
	}
	if (changed)
		wmb();
	/* Also invalidate Phase C BAR1 HW PT cache so any pre-existing EPT BAR1 mapping
	 * overlapping this channel's inst_base is immediately revoked (Astra C1). */
	memset(m->bar1_pt_hash, 0, sizeof(m->bar1_pt_hash));
	mdev_bar1_mark_dirty(m);
	mutex_unlock(&m->pt_lock);
	if (mdev_bar1_is_synced(m))
		(void)mdev_sync_bar1_hw(m);
	if (changed && mdev_flush_phys_mmu(m->parent) != 0)
		m->teardown_quarantined = true;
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
		if (!ch->active || ch->inst_is_sys || !ch->inst_base)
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
		u64 g_fb_aligned = g_fb & ~(leaf_bytes - 1ULL);
		u64 h_fb = m->slice.base + g_fb;
		u64 h_fb_aligned = m->slice.base + g_fb_aligned;
		/* Large VID leaf must be naturally aligned (Astra T3 #5). */
		if (leaf_bytes > 0x1000ULL && g_fb != g_fb_aligned) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED unaligned VID leaf gpte=0x%llx g_fb=0x%llx leaf=0x%llx\n",
					    m->vm_id, gpte, g_fb, leaf_bytes);
			return 0ULL;
		}
		if (h_fb < m->slice.base || h_fb_aligned < m->slice.base ||
		    !mdev_fbheap_in_slice(d, &m->slice, h_fb_aligned, leaf_bytes)) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED VID PTE (oob) gpte=0x%llx g_fb=0x%llx leaf=0x%llx\n",
					    m->vm_id, gpte, g_fb, leaf_bytes);
			return 0ULL;
		}
		if (vgpu_vid_leaf_build(m->slice.base, m->slice.size, gpte, 0u, &hpte) != VGPU_OK) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: DROPPED VID PTE (build) gpte=0x%llx g_fb=0x%llx leaf=0x%llx\n",
					    m->vm_id, gpte, g_fb, leaf_bytes);
			return 0ULL;
		}
		/* Prevent guest GPU shaders/CE from writing channel instance block PDB (Astra #6, T3 #5). */
		if (mdev_overlaps_chan_inst(m, g_fb_aligned, leaf_bytes))
			hpte |= (1ULL << 6); /* READ_ONLY */
		(*vid_cnt)++;
		return hpte;
	}
	if (ap == 2u || ap == 3u) { /* SYS_MEM -> pin guest GPA -> IOMMU-safe DMA */
		u64 g_gpa = ((gpte >> 8) & 0x0fffffffffffULL) << 12;
		u64 dma0 = 0, off;
		bool in_2m = false;
		if (mdev_pin_gpa_ex(m, g_gpa, &dma0, &in_2m)) {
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
		if (leaf_bytes > 0x1000ULL) {
			if ((dma0 & (leaf_bytes - 1ULL)) != 0ULL) {
				*out_need_split = true;
				return 0ULL;
			}
			/* Aligned <= 2 MiB leaf inside a contiguous 2 MiB IOMMU run is already verified. */
			if (!in_2m || (g_gpa & (leaf_bytes - 1ULL)) != 0ULL) {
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

static int mdev_mirror_pd0(struct vgpu_rs_mdev *m, struct vgpu_pt_node *parent_node,
			   u64 pd0_pa, bool pd0_sys,
			   dma_addr_t *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_pt_node *node;
	u64 *g_pd0, *h_pd0;
	void *pd0_tmp = NULL;
	bool pd0_was_dirty;
	u32 i;
	int rc;

	node = mdev_pt_get_or_alloc(m, pd0_pa, pd0_sys, 0);
	if (!node)
		return -ENOMEM;
	if (parent_node) {
		if (node->parent && node->parent != parent_node)
			node->multi_parent = true;
		node->parent = parent_node;
	}
	if (!pd0_sys && node->gcopy_valid && !node->dirty && !node->child_dirty && !node->has_sys_desc) {
		*out_dma = node->dma;
		return 0;
	}
	pd0_was_dirty = pd0_sys || !node->gcopy_valid || node->dirty;
	rc = mdev_read_pt_cached(m, node, 4096, &g_pd0, &pd0_tmp);
	if (rc)
		return rc;
	h_pd0 = (u64 *)node->cpu;
	node->has_sys_desc = false;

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
				sml_node = mdev_pt_get_or_alloc(m, s_pa, s_sys, 4);
				if (sml_node) {
					if (s_sys)
						node->has_sys_desc = true;
					if (sml_node->parent && sml_node->parent != node)
						sml_node->multi_parent = true;
					sml_node->parent = node;
					h_sml_tbl = (u64 *)sml_node->cpu;
					if (!s_sys && sml_node->gcopy_valid && !sml_node->dirty && sml_node->hash_valid) {
						/* Clean VRAM PT_SMALL: skip PRAMIN read & 512-entry mirror */
						h_sml = mdev_encode_sys_pde4k(g_sml, sml_node->dma);
					} else {
						u64 *g_pt = NULL;
						void *pt_tmp = NULL;
						if (!mdev_read_pt_cached(m, sml_node, 4096, &g_pt, &pt_tmp)) {
							u64 h = mdev_hash_u64s(g_pt, 512u);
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
							kfree(pt_tmp);
						}
					}
				}
			}
		}

		/* 2. 2 MiB leaf OR 64 KiB PT_BIG */
		if (g_big & 1ULL) {
			if (!pd0_was_dirty && (h_pd0[i * 2u] != 0ULL || h_pd0[i * 2u + 1u] != 0ULL)) {
				/* Clean PD0: preserve already-mirrored/split 2 MiB leaf without re-pinning 512 pages */
				h_big = h_pd0[i * 2u];
				h_sml = h_pd0[i * 2u + 1u];
			} else {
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
				struct vgpu_pt_node *bnode = mdev_pt_get_or_alloc(m, b_pa, b_sys, 5);
				if (bnode) {
					if (b_sys)
						node->has_sys_desc = true;
					if (bnode->parent && bnode->parent != node)
						bnode->multi_parent = true;
					bnode->parent = node;
				}
				if (bnode && !b_sys && bnode->gcopy_valid && !bnode->dirty && bnode->hash_valid) {
					/* Clean non-split VRAM PT_BIG: skip PRAMIN read & 32-entry mirror */
					h_big = mdev_encode_sys_pde_big(g_big, bnode->dma);
				} else if (bnode) {
					u64 *g_pt = NULL;
					void *b_tmp = NULL;
					if (!mdev_read_pt_cached(m, bnode, 256, &g_pt, &b_tmp)) {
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
							bnode->hash_valid = true;
						} else {
							bnode->hash_valid = false;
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
						kfree(b_tmp);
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

	node->child_dirty = false;
	if (parent_node && (pd0_sys || node->has_sys_desc))
		parent_node->has_sys_desc = true;
	*out_dma = node->dma;
	kfree(pd0_tmp);
	return 0;
}

static int mdev_mirror_pd1(struct vgpu_rs_mdev *m, struct vgpu_pt_node *parent_node,
			   u64 pd1_pa, bool pd1_sys,
			   dma_addr_t *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_pt_node *node;
	u64 *g_pd1, *h_pd1;
	void *pd1_tmp = NULL;
	u32 i;
	int rc;

	node = mdev_pt_get_or_alloc(m, pd1_pa, pd1_sys, 1);
	if (!node)
		return -ENOMEM;
	if (parent_node) {
		if (node->parent && node->parent != parent_node)
			node->multi_parent = true;
		node->parent = parent_node;
	}
	if (!pd1_sys && node->gcopy_valid && !node->dirty && !node->child_dirty && !node->has_sys_desc) {
		*out_dma = node->dma;
		return 0;
	}
	rc = mdev_read_pt_cached(m, node, 4096, &g_pd1, &pd1_tmp);
	if (rc)
		return rc;
	h_pd1 = (u64 *)node->cpu;
	node->has_sys_desc = false;

	for (i = 0; i < 512u; i++) {
		u64 e = g_pd1[i];
		u64 h_new = 0ULL;
		u32 ap;
		if ((i & 31u) == 0)
			cond_resched();
		/* Only skip a GSP-RM server-reserved slot (0x90f10106) when the guest has no
		 * PDE here (!e) or GSP-RM installed a host VID_MEM server PDE ((h_pd1 & 6)==2).
		 * Never freeze our own SYS_COH mirrored guest PD0 (e.g. Windows PD1[0] 0..512M)! */
		if ((s32)i == node->reserved_slot && h_pd1[i] != 0ULL &&
		    (!e || (h_pd1[i] & 6ULL) == 2ULL))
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
				if (!mdev_mirror_pd0(m, node, c_pa, c_sys, &cdma, vid_cnt, sys_cnt))
					h_new = mdev_encode_sys_pde4k(e, cdma);
			}
		}
		if (h_pd1[i] != h_new) {
			WRITE_ONCE(h_pd1[i], h_new);
			m->pt_any_changed = true;
		}
	}
	node->child_dirty = false;
	if (parent_node && (pd1_sys || node->has_sys_desc))
		parent_node->has_sys_desc = true;
	*out_dma = node->dma;
	kfree(pd1_tmp);
	return 0;
}

static int mdev_mirror_pd2(struct vgpu_rs_mdev *m, struct vgpu_pt_node *parent_node,
			   u64 pd2_pa, bool pd2_sys,
			   dma_addr_t *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_pt_node *node;
	u64 *g_pd2, *h_pd2;
	void *pd2_tmp = NULL;
	u32 i;
	int rc;

	node = mdev_pt_get_or_alloc(m, pd2_pa, pd2_sys, 2);
	if (!node)
		return -ENOMEM;
	if (parent_node) {
		if (node->parent && node->parent != parent_node)
			node->multi_parent = true;
		node->parent = parent_node;
	}
	if (!pd2_sys && node->gcopy_valid && !node->dirty && !node->child_dirty && !node->has_sys_desc) {
		*out_dma = node->dma;
		return 0;
	}
	rc = mdev_read_pt_cached(m, node, 4096, &g_pd2, &pd2_tmp);
	if (rc)
		return rc;
	h_pd2 = (u64 *)node->cpu;
	node->has_sys_desc = false;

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
				if (!mdev_mirror_pd1(m, node, c_pa, c_sys, &cdma, vid_cnt, sys_cnt))
					h_new = mdev_encode_sys_pde4k(e, cdma);
			}
		}
		if (h_pd2[i] != h_new) {
			WRITE_ONCE(h_pd2[i], h_new);
			m->pt_any_changed = true;
		}
	}
	node->child_dirty = false;
	if (parent_node && (pd2_sys || node->has_sys_desc))
		parent_node->has_sys_desc = true;
	*out_dma = node->dma;
	kfree(pd2_tmp);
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
	u8 snap_pdb[8];
	unsigned long pflags;
	bool pdb_valid;

	if (!ch || !ch->active || !ch->inst_base)
		return 0;

	spin_lock_irqsave(&m->pdb_lock, pflags);
	pdb_valid = ch->guest_pdb_valid;
	memcpy(snap_pdb, ch->guest_pdb, sizeof(snap_pdb));
	spin_unlock_irqrestore(&m->pdb_lock, pflags);

	if (!pdb_valid) {
		if (mdev_guest_mem_rw(m, ch->inst_base + 0x200u, ch->inst_is_sys,
				      snap_pdb, 8, false))
			return -EIO;
		pdb_lo = get_unaligned_le32(snap_pdb + 0);
		pdb_hi = get_unaligned_le32(snap_pdb + 4);
		if (!pdb_lo && !pdb_hi)
			return 0;
		spin_lock_irqsave(&m->pdb_lock, pflags);
		if (!ch->guest_pdb_valid) {
			memcpy(ch->guest_pdb, snap_pdb, sizeof(snap_pdb));
			ch->guest_pdb_valid = true;
		} else {
			memcpy(snap_pdb, ch->guest_pdb, sizeof(snap_pdb));
		}
		spin_unlock_irqrestore(&m->pdb_lock, pflags);
	}
	pdb_lo = get_unaligned_le32(snap_pdb + 0);
	pdb_hi = get_unaligned_le32(snap_pdb + 4);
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
				if (!mdev_mirror_pd2(m, pd3_node, c_pa, c_sys, &cdma, &vid_cnt, &sys_cnt))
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
				vgpu_rs_phys_vram_rw(d, m->slice.base + ch->inst_base + 0x200u, new_pdb, 8, true);
				spin_lock_irqsave(&m->pdb_lock, pflags);
				if (memcmp(ch->guest_pdb, snap_pdb, sizeof(snap_pdb)) == 0)
					ch->mirror_installed = true;
				else
					atomic_set(&m->pt_vram_dirty, 1);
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
				if (!mdev_mirror_pd2(m, pd3_node, c_pa, c_sys, &cdma, vid_cnt, sys_cnt))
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

static void mdev_chan_note_ce_dirty_page(struct vgpu_guest_chan *ch, u64 pg)
{
	u32 i;

	if (ch->ce_dirty_full)
		return;
	for (i = 0; i < ch->ce_dirty_cnt; i++) {
		if (ch->ce_dirty_pages[i] == pg)
			return;
	}
	if (ch->ce_dirty_cnt < ARRAY_SIZE(ch->ce_dirty_pages))
		ch->ce_dirty_pages[ch->ce_dirty_cnt++] = pg;
	else
		ch->ce_dirty_full = true;
}

static int mdev_chan_gmmu_walk(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			       u64 va, u64 *out_pa, bool *out_sys);
static int mdev_ce_rw_va(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			 u64 va, void *buf, size_t len, bool write);

/* Wait for any in-flight CE VRAM PT write (from kernel RM is_phys_ce or UVM
 * 0xcaf0xxxx CE channels) to finish on the GPU Copy Engine and re-mark its
 * exact target pages dirty before mirroring. Prefers polling the batch's actual
 * hardware SEMAPHORE_RELEASE word (written after CE DMA + MEMBAR commits to VRAM),
 * falling back to USERD.gp_get when no semaphore is present. */
static bool mdev_drain_inflight_ce_pt(struct vgpu_rs_mdev *m)
{
	static u32 wait_to_log = 0;
	bool any_pending = false;
	u32 i, j;

	for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
		struct vgpu_guest_chan *ch = &m->chans[i];
		bool done = false;

		if (!ch->active || !ch->ce_dirty_state)
			continue;

		if (ch->ce_sem_valid && ch->ce_sem_va) {
			static u32 sem_ok_log = 0;
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			u32 entries = ch->gp_entries ? ch->gp_entries : 1024u;
			bool gp_done = (uaddr == 0ULL);
			bool sem_done = false;
			u32 sv = 0, gp_get = 0, tries;

			for (tries = 0; tries < 2500u && (!gp_done || !sem_done); tries++) {
				if (!gp_done) {
					if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, false))
						break;
					if (((gp_get + entries - ch->ce_dirty_put) % entries) < entries / 2u)
						gp_done = true;
				}
				if (!sem_done) {
					if (mdev_ce_rw_va(m, ch, ch->ce_sem_va, &sv, 4, false))
						break;
					if ((s32)(sv - ch->ce_sem_val) >= 0)
						sem_done = true;
				}
				if (gp_done && sem_done) {
					done = true;
					break;
				}
				if (tries < 250u)
					udelay(2);
				else
					usleep_range(50, 100);
			}
			if (done && tries <= 2u)
				usleep_range(600, 900);
			if (done && sem_ok_log < 3u) {
				pr_info("vgpu_rs[vm%u]: ce_pt sem OK ho=0x%x tries=%u pages=%u\n",
					m->vm_id, ch->ho, tries, ch->ce_dirty_cnt);
				sem_ok_log++;
			}
			if (!done && wait_to_log < 4u) {
				pr_info("vgpu_rs[vm%u]: ce_pt sem wait timeout ho=0x%x va=0x%llx got=0x%x want=0x%x gp=%u/%u\n",
					m->vm_id, ch->ho, ch->ce_sem_va, sv, ch->ce_sem_val, gp_get, ch->ce_dirty_put);
				wait_to_log++;
			}
		} else {
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			if (uaddr) {
				u32 entries = ch->gp_entries ? ch->gp_entries : 1024u;
				u32 gp_get = 0, tries;
				for (tries = 0; tries < 2500u; tries++) {
					u32 ahead;
					if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, false))
						break;
					ahead = (gp_get + entries - ch->ce_dirty_put) % entries;
					if (ahead < entries / 2u) {
						done = true;
						break;
					}
					if (tries < 250u)
						udelay(2);
					else
						usleep_range(50, 100);
				}
				if (done)
					usleep_range(600, 900);
				else if (wait_to_log < 4u) {
					pr_info("vgpu_rs[vm%u]: ce_pt gp_get wait timeout ho=0x%x gp_get=%u want=%u\n",
						m->vm_id, ch->ho, gp_get, ch->ce_dirty_put);
					wait_to_log++;
				}
			}
		}

		if (ch->ce_dirty_full) {
			mdev_mark_pt_full_resync(m);
		} else {
			for (j = 0; j < ch->ce_dirty_cnt; j++)
				mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
		}
		if (!done && (ch->ce_dirty_full || ch->ce_dirty_cnt > 0u)) {
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			u64 sem_pa = 0;
			bool sem_sys = false;
			bool sem_ok = false;

			if (ch->ce_sem_valid && ch->ce_sem_va &&
			    !mdev_chan_gmmu_walk(m, ch, ch->ce_sem_va, &sem_pa, &sem_sys))
				sem_ok = true;
			mdev_push_pending_fence(m, i, ch->submit.incarnation,
						uaddr, ch->userd_is_sys, ch->gp_entries,
						ch->ce_dirty_put, sem_ok, sem_pa, sem_sys,
						ch->ce_sem_val, ch->ce_dirty_full,
						ch->ce_dirty_pages, ch->ce_dirty_cnt);
		}
		if (ch->ce_dirty_bar) {
			atomic_inc(&m->bar_tlb_gen);
			mdev_bar1_mark_dirty(m);
		}

		/* Always clear ce_dirty_state after draining/handing off to fence_q so a
		 * cross-channel semaphore dependency can never permanently stall doorbells. */
		ch->ce_dirty_state = 0u;
		ch->ce_sem_valid = false;
		ch->ce_dirty_bar = false;
		ch->ce_dirty_full = false;
		ch->ce_dirty_cnt = 0u;
		if (!done)
			any_pending = true;
	}
	return any_pending;
}

static int mdev_sync_all_vas(struct vgpu_rs_mdev *m)
{
	u64 done_pa[64];
	bool done_sys[64];
	u32 done_cnt = 0;
	u32 i, j;
	bool need_walk = false;
	bool any_changed = false;
	int ret = 0;

	mutex_lock(&m->chan_lock);
	if (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) {
		u32 cap = vgpu_fence_queue_capacity();
		u32 fi;

		if (vgpu_fence_queue_take_overflow(m->fence_q, 1u))
			mdev_mark_pt_full_resync(m);
		for (fi = 0; fi < cap; fi++) {
			struct vgpu_pending_fence pf;
			u32 gp_get = 0, sv = 0, prog;
			bool gp_ok = false, sem_ok = false;

			if (vgpu_fence_queue_get(m->fence_q, fi, &pf) != 1)
				continue;
			if (pf.uaddr != 0ULL)
				gp_ok = (mdev_guest_mem_rw(m, pf.uaddr + 0x88u,
							   pf.userd_is_sys != 0u,
							   &gp_get, 4, false) == 0);
			if (pf.sem_valid != 0u)
				sem_ok = (mdev_guest_mem_rw(m, pf.sem_pa,
							    pf.sem_is_sys != 0u,
							    &sv, 4, false) == 0);
			prog = vgpu_fence_eval_progress(pf.uaddr != 0ULL ? 1u : 0u,
							gp_ok ? 1u : 0u, gp_get,
							pf.put_target, pf.gp_entries,
							pf.sem_valid, sem_ok ? 1u : 0u,
							sv, pf.sem_val);
			if (pf.dirty_full != 0u) {
				if (prog == VGPU_FENCE_COMPLETED)
					mdev_mark_pt_full_resync(m);
			} else {
				for (j = 0; j < pf.dirty_cnt && j < VGPU_FENCE_MAX_DIRTY_PAGES; j++)
					mdev_mark_pt_page_dirty(m, pf.dirty_pages[j]);
			}
			if (prog == VGPU_FENCE_COMPLETED)
				(void)vgpu_fence_queue_retire(m->fence_q, fi);
		}
		need_walk = true;
	}
	/* Fast path: when all page tables live in VID_MEM (!has_sys_pt), every active
	 * non-phys-CE channel with a valid PDB is already mirrored, and no VRAM PT write,
	 * CE DMA, or RM RPC occurred since the last sync, skip redundant PRAMIN reads
	 * and MMU flushes (<100 ns). */
	if (!need_walk && atomic_read(&m->pt_vram_dirty) == 0 && !m->has_sys_pt) {
		for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
			const struct vgpu_guest_chan *ch = &m->chans[i];
			if (ch->active && (ch->ce_dirty_state != 0u ||
			    (ch->submit.lifecycle == VGPU_CHAN_LC_PREPARING &&
			     ch->inst_protected && ch->mirror_installed) ||
			    (ch->inst_base && !ch->mirror_installed &&
			     (ch->guest_pdb_valid || ch->is_phys_ce)))) {
				need_walk = true;
				break;
			}
		}
		if (!need_walk) {
			atomic64_inc(&m->prof_vas_fast);
			mutex_unlock(&m->chan_lock);
			return 0;
		}
	}
	/* Clear dirty bit BEFORE walking so any concurrent VRAM write re-arms it. */
	{
	u64 vas_t0 = ktime_get_ns();
	bool ce_still_pending;
	atomic_xchg(&m->pt_vram_dirty, 0);
	ce_still_pending = mdev_drain_inflight_ce_pt(m);
	if (ce_still_pending)
		atomic_set(&m->pt_vram_dirty, 1);
	m->pt_any_changed = false;
	mutex_lock(&m->pt_lock);
	mdev_drain_dirty_pt_pages(m);
	mutex_unlock(&m->pt_lock);

	for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
		struct vgpu_guest_chan *ch = &m->chans[i];
		if (!ch->active)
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
	atomic64_inc(&m->prof_vas_slow);
	atomic64_add(ktime_get_ns() - vas_t0, &m->prof_vas_slow_ns);
	}
	/* Flush physical GA102 MMU TLB BEFORE releasing chan_lock so no concurrent
	 * vCPU/doorbell can take the fast-path skip and ring a GPU channel before
	 * the TLB invalidation for these mirrored PDE/PTE writes has completed. */
	if (any_changed) {
		u64 mf_t0 = ktime_get_ns();
		int rc = mdev_flush_phys_mmu(m->parent);
		atomic64_inc(&m->prof_mmu_ops);
		atomic64_add(ktime_get_ns() - mf_t0, &m->prof_mmu_ns);
		if (rc) {
			atomic_set(&m->pt_vram_dirty, 1);
			ret = rc;
		} else {
			m->mirror_epoch++;
		}
	}
	/* Publish Preparing channels to Active only after inst_base protection,
	 * mirror install, and MMU flush all succeeded (Verus submission contract). */
	if (ret == 0) {
		for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
			struct vgpu_guest_chan *ch = &m->chans[i];
			if (!ch->active)
				continue;
			if (ch->submit.lifecycle == VGPU_CHAN_LC_PREPARING &&
			    ch->inst_protected && ch->mirror_installed)
				(void)vgpu_chan_submit_publish_active(&ch->submit, 1u, 1u, 1u);
			if (ch->submit.lifecycle == VGPU_CHAN_LC_ACTIVE)
				(void)vgpu_chan_submit_note_flushed(&ch->submit, m->mirror_epoch);
		}
	}
	mutex_unlock(&m->chan_lock);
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
	if (ch->guest_pdb_valid) {
		pdb[0] = get_unaligned_le32(ch->guest_pdb + 0);
		pdb[1] = get_unaligned_le32(ch->guest_pdb + 4);
	} else {
		if (mdev_guest_mem_rw(m, ch->inst_base + 0x200u, ch->inst_is_sys, pdb, 8, false))
			return -ENOENT;
	}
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
	{
		u32 gen = (u32)atomic_read(&m->va_tlb_gen);
		u32 idx = (u32)((va >> 47) & 3ULL);
		if (!pdb_sys && ch->pd3_cache_gen == gen && ch->pd3_cache[idx]) {
			pd3e = ch->pd3_cache[idx];
		} else {
			u64 g_pd3[4] = { 0, 0, 0, 0 };
			if (mdev_guest_mem_rw(m, pdb_pa, pdb_sys, g_pd3, sizeof(g_pd3), false))
				return -ENOENT;
			if (!pdb_sys) {
				memcpy(ch->pd3_cache, g_pd3, sizeof(g_pd3));
				ch->pd3_cache_gen = gen;
			}
			pd3e = g_pd3[idx];
		}
	}
	if (!pd3e) {
		pr_info_ratelimited("vgpu_rs[vm%u]:   chan_gmmu inst=0x%llx pdb_lo=0x%08x pdb_hi=0x%08x pd3e=0 va=0x%llx\n",
				    m->vm_id, ch->inst_base, pdb[0], pdb[1], va);
		return -ENOENT;
	}
	return mdev_gmmu_v2_walk(m, pd3e, va & ((1ULL << 47) - 1ULL), false, out_pa, out_sys);
}

/* Mark the exact 5-level guest GMMU page-table path (PD3->PD2->PD1->PD0->PT) for `va`
 * in `ch`'s VAS dirty so the upcoming mdev_sync_all_vas() mirrors newly created/updated
 * page tables in <0.2 ms without a full-VM VAS resync. */
static void mdev_mark_va_path_dirty(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch, u64 va)
{
	u32 pdb[2] = { 0, 0 };
	u64 pdb_pa, e = 0, pa;
	bool pdb_sys, is_sys;
	u32 target, ap;
	u64 pd0_ent[2] = { 0, 0 };

	if (!ch || !ch->inst_base)
		return;
	if (ch->guest_pdb_valid) {
		pdb[0] = get_unaligned_le32(ch->guest_pdb + 0);
		pdb[1] = get_unaligned_le32(ch->guest_pdb + 4);
	} else {
		if (mdev_guest_mem_rw(m, ch->inst_base + 0x200u, ch->inst_is_sys, pdb, 8, false))
			return;
	}
	target = pdb[0] & 3u;
	if (target == 1u)
		return;
	pdb_sys = (target >= 2u);
	pdb_pa = ((u64)pdb[1] << 32) | (u64)(pdb[0] & ~0xfffu);
	if (!pdb_pa)
		return;
	if (pdb_sys) {
		u64 orig_pa = 0;
		bool orig_sys = false;
		if (mdev_pt_reverse_dma(m, pdb_pa, 3, &orig_pa, &orig_sys)) {
			pdb_pa = orig_pa;
			pdb_sys = orig_sys;
		}
	}
	if (!pdb_sys)
		mdev_mark_pt_page_dirty(m, pdb_pa & ~0xfffULL);

	/* PD3 -> PD2 */
	if (mdev_guest_mem_rw(m, pdb_pa + ((va >> 47) & 3ULL) * 8ULL, pdb_sys, &e, 8, false))
		return;
	if (!e || (e & 1ULL))
		return;
	ap = (u32)((e >> 1) & 3ULL);
	if (ap == 0u)
		return;
	is_sys = (ap >= 2u);
	pa = is_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
		    : (((e >> 8) & 0x01ffffffULL) << 12);
	if (!is_sys)
		mdev_mark_pt_page_dirty(m, pa & ~0xfffULL);

	/* PD2 -> PD1 */
	e = 0;
	if (mdev_guest_mem_rw(m, pa + ((va >> 38) & 0x1ffULL) * 8ULL, is_sys, &e, 8, false))
		return;
	if (!e || (e & 1ULL))
		return;
	ap = (u32)((e >> 1) & 3ULL);
	if (ap == 0u)
		return;
	is_sys = (ap >= 2u);
	pa = is_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
		    : (((e >> 8) & 0x01ffffffULL) << 12);
	if (!is_sys)
		mdev_mark_pt_page_dirty(m, pa & ~0xfffULL);

	/* PD1 -> PD0 */
	e = 0;
	if (mdev_guest_mem_rw(m, pa + ((va >> 29) & 0x1ffULL) * 8ULL, is_sys, &e, 8, false))
		return;
	if (!e || (e & 1ULL))
		return;
	ap = (u32)((e >> 1) & 3ULL);
	if (ap == 0u)
		return;
	is_sys = (ap >= 2u);
	pa = is_sys ? (((e >> 8) & 0x0fffffffffffULL) << 12)
		    : (((e >> 8) & 0x01ffffffULL) << 12);
	if (!is_sys)
		mdev_mark_pt_page_dirty(m, pa & ~0xfffULL);

	/* PD0 dual PDE -> PT_BIG / PT_SMALL (256 entries x 16 B = 4 KiB -> 8-bit index) */
	if (mdev_guest_mem_rw(m, pa + ((va >> 21) & 0xffULL) * 16ULL, is_sys, pd0_ent, 16, false))
		return;
	if (pd0_ent[0] && !(pd0_ent[0] & 1ULL)) {
		u32 bap = (u32)((pd0_ent[0] >> 1) & 3ULL);
		if (bap == 1u) {
			u64 b_pa = ((pd0_ent[0] >> 4) & 0x01fffffffULL) << 8;
			mdev_mark_pt_page_dirty(m, b_pa & ~0xfffULL);
		}
	}
	if (pd0_ent[1] && !(pd0_ent[1] & 1ULL)) {
		u32 sap = (u32)((pd0_ent[1] >> 1) & 3ULL);
		if (sap == 1u) {
			u64 s_pa = ((pd0_ent[1] >> 8) & 0x01ffffffULL) << 12;
			mdev_mark_pt_page_dirty(m, s_pa & ~0xfffULL);
		}
	}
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
		} else if (bar2_pd3e && !mdev_gmmu_v2_walk(m, bar2_pd3e, cur, true, &pa, &is_sys)) {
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

struct vgpu_ce_staged_pb {
	struct list_head lnode;
	u64 pb_va;
	u32 dw;
	u32 *pb;
};

struct vgpu_ce_staged_pre {
	struct list_head lnode;
	u64 h_pa;
	size_t len;
	u8 *data;
};

/* Only pre-copy a PT write when it installs at least one valid PTE/PDE (bit 0..2 != 0;
 * never pre-copy 0x0 invalid or 0x8 sparse unmaps before an earlier DST_VIRT finishes!)
 * and does not overwrite an earlier staged pre-copy in the same GPFIFO batch. */
static bool mdev_ce_precopy_safe(struct list_head *staged_pres, u64 h_pa,
				 const u8 *data, size_t len)
{
	struct vgpu_ce_staged_pre *p;
	size_t off;
	bool has_valid = false;

	if (!data || len < 8u || (len & 7u) != 0u)
		return false;
	list_for_each_entry(p, staged_pres, lnode) {
		if (h_pa < p->h_pa + p->len && h_pa + len > p->h_pa)
			return false;
	}
	for (off = 0; off < len; off += 8u) {
		u64 e = get_unaligned_le64(data + off);
		if ((e & 7ULL) != 0ULL) {
			has_valid = true;
			break;
		}
	}
	return has_valid;
}

static bool mdev_is_ce_class(u32 cls16)
{
	return ((cls16 & 0xffu) == 0xb5u) && (cls16 >= 0xc0b5u && cls16 <= 0xc9b5u);
}

struct vgpu_ce_retry_sem {
	bool needed;
	bool is_va_miss;
	u64 pa;
	bool is_sys;
	u32 val;
	u32 miss_va_cnt;
	u64 miss_vas[8];
};

/* Translate and validate physical-addressing Copy Engine methods (and NVC56F
 * TLB_INVALIDATE) inside a channel's new GPFIFO pushbuffers before ringing the
 * real GPU doorbell. Fail-closed & atomic: stages all PB writebacks and pre-apply
 * VRAM copies until the ENTIRE GPFIFO batch passes so failed entries never leak
 * host physical addresses or leave partial state (Astra #3, T3 #1-#4, #8). */
static bool mdev_translate_ce_gpfifo(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				     bool *out_touched_pt, bool *out_did_phys,
				     bool *out_pre_copied, bool *out_unapplied_pt,
				     struct vgpu_ce_retry_sem *retry_sem)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 gp_put = 0, entries, cur, steps = 0;
	u32 carry_non_ce_skip = ch ? ch->carry_non_ce_skip : 0;
	bool batch_sem_valid = false;
	u64 batch_sem_va = 0;
	u32 batch_sem_val = 0;
	bool batch_unsat_acq = false;
	u64 unsat_sva = 0;
	u32 unsat_want = 0;
	bool batch_pre_copied = false;
	bool batch_unapplied_pt = false;
	bool batch_touched_pt = false;
	bool batch_did_phys = false;
	bool batch_dirty_bar = false;
	bool batch_dirty_full = false;
	u32 batch_dirty_cnt = 0;
	u64 *batch_dirty_pages = m->ce_batch_dirty_pages;
	u32 batch_miss_va_cnt = 0;
	u64 *batch_miss_vas = m->ce_batch_miss_vas;
	u8 subch_mask;
	u32 src_pm, dst_pm, in_hi, in_lo, out_hi, out_lo;
	u32 pitch_in, pitch_out, line_len, line_cnt;
	u32 remap_ca, remap_cb, remap_comp;
	u32 ce_sem_hi, ce_sem_lo, ce_sem_pay;
	u32 host_sem_hi, host_sem_lo, host_sem_pay;
	u32 host_sem_hi2, host_sem_lo2, host_sem_pay2;
	LIST_HEAD(staged_pbs);
	LIST_HEAD(staged_pres);
	struct vgpu_ce_staged_pb *spb, *spb_tmp;
	struct vgpu_ce_staged_pre *spre, *spre_tmp;
	bool ok_all = true;

	if (out_touched_pt)
		*out_touched_pt = false;
	if (out_did_phys)
		*out_did_phys = false;
	if (out_pre_copied)
		*out_pre_copied = false;
	if (out_unapplied_pt)
		*out_unapplied_pt = false;
	if (!ch || !ch->active || !ch->gp_offset)
		return true;

	/* Working copies of persistent CE register state; committed ONLY on full batch pass. */
	subch_mask = ch->ce_subch_mask;
	src_pm = ch->ce_src_pm;
	dst_pm = ch->ce_dst_pm;
	in_hi = ch->ce_in_hi;
	in_lo = ch->ce_in_lo;
	out_hi = ch->ce_out_hi;
	out_lo = ch->ce_out_lo;
	pitch_in = ch->ce_pitch_in;
	pitch_out = ch->ce_pitch_out;
	line_len = ch->ce_line_len;
	line_cnt = ch->ce_line_cnt ? ch->ce_line_cnt : 1u;
	remap_ca = ch->ce_remap_ca;
	remap_cb = ch->ce_remap_cb;
	remap_comp = ch->ce_remap_comp;
	ce_sem_hi = ch->ce_sem_hi;
	ce_sem_lo = ch->ce_sem_lo;
	ce_sem_pay = ch->ce_sem_pay;
	host_sem_hi = ch->host_sem_hi;
	host_sem_lo = ch->host_sem_lo;
	host_sem_pay = ch->host_sem_pay;
	host_sem_hi2 = ch->host_sem_hi2;
	host_sem_lo2 = ch->host_sem_lo2;
	host_sem_pay2 = ch->host_sem_pay2;

	{
		u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
		if (mdev_guest_mem_rw(m, uaddr + 0x8cu, ch->userd_is_sys, &gp_put, 4, false)) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: userd read uaddr=0x%llx\n", m->vm_id, uaddr);
			return false;
		}
		if (ch->is_phys_ce && gp_put == ch->last_gp_put &&
		    ch->userd_alt && !ch->userd_active) {
			u32 alt_put = 0;
			if (!mdev_guest_mem_rw(m, ch->userd_alt + 0x8cu, ch->userd_is_sys, &alt_put, 4, false) &&
			    alt_put != ch->last_gp_put) {
				gp_put = alt_put;
				ch->userd_active = ch->userd_alt;
			}
		}
	}
	entries = ch->gp_entries ? ch->gp_entries : 1024u;
	if (gp_put >= entries) {
		pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: gp_put=%u >= entries=%u\n", m->vm_id, gp_put, entries);
		return false;
	}

	cur = ch->last_gp_put;
	while (cur != gp_put && steps < entries && ok_all) {
		u32 gpe[2] = { 0, 0 };
		u64 pb_va;
		u32 dw;

		if (mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)cur * 8ULL, gpe, 8, false)) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: gpe read va=0x%llx cur=%u\n",
					    m->vm_id, ch->gp_offset + (u64)cur * 8ULL, cur);
			ok_all = false;
			break;
		}
		if (carry_non_ce_skip > 0 && (gpe[0] & 3u) != 0u) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: conditional GPE with carry_skip\n", m->vm_id);
			ok_all = false;
			break;
		}
		pb_va = ((u64)(gpe[1] & 0xffu) << 32) | (u64)(gpe[0] & ~3u);
		dw = (gpe[1] >> 10) & 0x1fffffu;
		if (dw > 65536u) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: dw=%u gpe=[0x%x,0x%x]\n",
					    m->vm_id, dw, gpe[0], gpe[1]);
			ok_all = false;
			break;
		}
		if (dw > 0) {
			u32 stack_pb[64];
			u32 *pb;
			bool pb_heap = false;
			u32 i = 0;
			s32 in_hi_p = -1, in_lo_p = -1, out_hi_p = -1, out_lo_p = -1;
			u32 mem_op_c = 0;
			s32 mem_op_c_p = -1;
			bool dirty = false;
			bool batch_ok = true;

			if (carry_non_ce_skip >= dw) {
				carry_non_ce_skip -= dw;
				cur = (cur + 1u) % entries;
				steps++;
				continue;
			}
			if (dw <= ARRAY_SIZE(stack_pb)) {
				pb = stack_pb;
			} else {
				pb = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
				if (!pb) {
					ok_all = false;
					break;
				}
				pb_heap = true;
			}
			if (mdev_ce_rw_va(m, ch, pb_va, pb, (size_t)dw * 4u, false)) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: pb read va=0x%llx dw=%u\n",
						    m->vm_id, pb_va, dw);
				if (pb_heap)
					kvfree(pb);
				ok_all = false;
				break;
			}
			i = carry_non_ce_skip;
			carry_non_ce_skip = 0;

			while (i < dw && batch_ok) {
				u32 hdr = pb[i++];
				u32 op = (hdr >> 29) & 7u;
				u32 subch = (hdr >> 13) & 7u;
				/* GA102 PBDMA METHOD_ADDRESS is 12 bits [11:0] (Astra T3 #1). */
				u32 meth = (hdr & 0x0fffu) << 2;
				u32 cnt, k;

				if (op == 7u) /* END_PB_SEGMENT */
					break;
				if (op == 6u) {
					pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: unsupported op=6 hdr=0x%08x\n",
							    m->vm_id, hdr);
					batch_ok = false;
					break;
				}
				if (op == 4u) { /* IMMD */
					u32 val = (hdr >> 16) & 0x1fffu;
					if (subch_mask & BIT(subch)) {
						if (meth == 0x0260u) {
							src_pm = val & 3u;
						} else if (meth == 0x0264u) {
							dst_pm = val & 3u;
						} else if (meth == 0x0400u || meth == 0x0404u ||
							   meth == 0x0408u || meth == 0x040cu) {
							pr_warn_ratelimited("vgpu_rs[vm%u]: CE IMMD addr write blocked meth=0x%x\n",
									    m->vm_id, meth);
							batch_ok = false;
						} else if (meth == 0x0410u) {
							pitch_in = val;
						} else if (meth == 0x0414u) {
							pitch_out = val;
						} else if (meth == 0x0418u) {
							line_len = val;
						} else if (meth == 0x041cu) {
							line_cnt = val ? val : 1u;
						} else if (meth == 0x0700u) {
							remap_ca = val;
						} else if (meth == 0x0704u) {
							remap_cb = val;
						} else if (meth == 0x0708u) {
							remap_comp = val;
						} else if (meth == 0x0300u) {
							if (val & (BIT(12) | BIT(13))) {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE IMMD phys LAUNCH_DMA blocked val=0x%x\n",
										    m->vm_id, val);
								batch_ok = false;
							} else if ((val & 3u) != 0u) {
								u64 dst_va = ((u64)(out_hi & 0x1ffffu) << 32) | (u64)out_lo;
								u64 lc_i = (val & BIT(9)) ? max_t(u64, line_cnt, 1ULL) : 1ULL;
								u64 cm_i = (val & BIT(10))
									? ((u64)(((remap_comp >> 16) & 3u) + 1u) *
									   (u64)(((remap_comp >> 24) & 3u) + 1u))
									: 1ULL;
								u64 ll_i = max_t(u64, (u64)line_len * cm_i, 1ULL);
								u64 ds_i = max_t(u64, pitch_out, ll_i);
								u64 dspan_i = (lc_i > 1ULL && ds_i > (U64_MAX - ll_i) / (lc_i - 1ULL))
									? U64_MAX : ((lc_i - 1ULL) * ds_i + ll_i);
								if (dst_va && dspan_i <= 0x10000ULL) {
									u64 vp = dst_va & ~0xfffULL;
									u64 ve = (dst_va + dspan_i - 1ULL) & ~0xfffULL;
									while (vp <= ve) {
										u64 dst_pa = 0;
										bool dst_sys = false;
										if (!mdev_chan_gmmu_walk(m, ch, vp, &dst_pa, &dst_sys)) {
											if (!dst_sys) {
												unsigned long bit = (unsigned long)((dst_pa >> 12) & 0xffffULL);
												if (test_bit(bit, m->pt_page_bloom)) {
													u64 dpg = dst_pa & ~0xfffULL;
													if (batch_dirty_cnt < ARRAY_SIZE(m->ce_batch_dirty_pages))
														batch_dirty_pages[batch_dirty_cnt++] = dpg;
													else
														batch_dirty_full = true;
													batch_sem_valid = false;
													batch_touched_pt = true;
													batch_unapplied_pt = true;
												}
												if (test_bit(bit, m->bar_pt_bloom) ||
												    test_bit(bit, m->bar1_pt_bloom)) {
													batch_dirty_bar = true;
													batch_sem_valid = false;
													batch_touched_pt = true;
													batch_unapplied_pt = true;
												}
											}
										} else {
											batch_dirty_full = true;
											batch_sem_valid = false;
											batch_touched_pt = true;
											batch_unapplied_pt = true;
											break;
										}
										if (vp > ve - 0x1000ULL)
											break;
										vp += 0x1000ULL;
									}
								} else if (dst_va) {
									batch_dirty_full = true;
									batch_sem_valid = false;
									batch_touched_pt = true;
									batch_unapplied_pt = true;
								}
							}
							if (batch_ok && ((val >> 3) & 3u) != 0u) {
								u64 sva = ((u64)(ce_sem_hi & 0x1ffffu) << 32) | (u64)ce_sem_lo;
								if (sva) {
									batch_sem_va = sva;
									batch_sem_val = ce_sem_pay;
									batch_sem_valid = true;
								}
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
					u32 tert = (hdr >> 16) & 3u;
					if (tert != 0u) {
						pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: op=2 tert=%u\n", m->vm_id, tert);
						batch_ok = false;
						break;
					}
					cnt = (hdr >> 18) & 0x7ffu;
					if (cnt == 0u)
						continue;
				} else {
					/* op == 1 (INC), 3 (NON_INC), 5 (ONE_INC) */
					cnt = (hdr >> 16) & 0x1fffu;
				}
				if (i + cnt > dw) {
					if (!(subch_mask & BIT(subch)) && meth >= 0x0080u) {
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
					u32 mcur = ((op == 1u || op == 0u) ? (meth + k * 4u) :
						    (op == 5u) ? (k == 0 ? meth : meth + 4u) :
						    meth) & 0x3ffcu;
					s32 pos = (s32)(i + k);
					u32 val = pb[pos];

					if (mcur == 0x0000u) { /* SET_OBJECT */
						u32 cls16 = val & 0xffffu;
						if (mdev_is_ce_class(cls16)) {
							if (!ch->is_ce_chan) {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE SET_OBJECT 0x%x on non-CE chan blocked\n",
										    m->vm_id, cls16);
								batch_ok = false;
								break;
							}
							subch_mask |= BIT(subch);
						} else if (cls16 == 0xc797u || cls16 == 0xc7c0u ||
							   cls16 == 0xc597u || cls16 == 0xc5c0u) {
							subch_mask &= ~BIT(subch);
						}
						continue;
					}
					if (mcur == 0x0010u) { host_sem_hi2 = val; continue; }
					if (mcur == 0x0014u) { host_sem_lo2 = val; continue; }
					if (mcur == 0x0018u) { host_sem_pay2 = val; continue; }
					if (mcur == 0x001cu) {
						u32 sop = val & 0xfu;
						u64 sva = ((u64)(host_sem_hi2 & 0x1ffffu) << 32) | (u64)host_sem_lo2;
						if (sop == 2u) { /* NVC56F legacy SEMAPHORE_D RELEASE */
							/* Only trust as post-CE fence when RELEASE_WFI is enabled (bit 20 == 0). */
							if (((val >> 20) & 1u) == 0u) {
								batch_sem_va = sva;
								batch_sem_val = host_sem_pay2;
								batch_sem_valid = (batch_sem_va != 0ULL);
							}
						} else if (sop == 1u || sop == 4u) { /* ACQUIRE / ACQ_GEQ */
							u32 cur_sv = 0;
							if (!sva || mdev_ce_rw_va(m, ch, sva, &cur_sv, 4, false) ||
							    (s32)(cur_sv - host_sem_pay2) < 0) {
								int aw;
								bool sat = false;
								for (aw = 0; sva && aw < 20; aw++) {
									usleep_range(40, 80);
									if (!mdev_ce_rw_va(m, ch, sva, &cur_sv, 4, false) &&
									    (s32)(cur_sv - host_sem_pay2) >= 0) {
										sat = true;
										break;
									}
								}
								if (!sat) {
									batch_unsat_acq = true;
									if (!unsat_sva && sva) {
										unsat_sva = sva;
										unsat_want = host_sem_pay2;
									}
								}
							}
						}
						continue;
					}
					if (mcur == 0x005cu) { host_sem_lo = val; continue; }
					if (mcur == 0x0060u) { host_sem_hi = val; continue; }
					if (mcur == 0x0064u) { host_sem_pay = val; continue; }
					if (mcur == 0x006cu) {
						u32 sop = val & 0x7u;
						u64 sva = ((u64)(host_sem_hi & 0x1ffffu) << 32) | (u64)host_sem_lo;
						if (sop == 1u) { /* NVC56F SEM_EXECUTE: 1=RELEASE */
							/* Only trust as post-CE fence when RELEASE_WFI is enabled (bit 16 == 0). */
							if (((val >> 16) & 1u) == 0u) {
								batch_sem_va = sva;
								batch_sem_val = host_sem_pay;
								batch_sem_valid = (batch_sem_va != 0ULL);
							}
						} else if (sop == 0u || sop == 2u || sop == 3u) { /* ACQUIRE variants */
							u32 cur_sv = 0;
							if (!sva || mdev_ce_rw_va(m, ch, sva, &cur_sv, 4, false) ||
							    (s32)(cur_sv - host_sem_pay) < 0) {
								int aw;
								bool sat = false;
								for (aw = 0; sva && aw < 20; aw++) {
									usleep_range(40, 80);
									if (!mdev_ce_rw_va(m, ch, sva, &cur_sv, 4, false) &&
									    (s32)(cur_sv - host_sem_pay) >= 0) {
										sat = true;
										break;
									}
								}
								if (!sat) {
									batch_unsat_acq = true;
									if (!unsat_sva && sva) {
										unsat_sva = sva;
										unsat_want = host_sem_pay;
									}
								}
							}
						}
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
					if (!(subch_mask & BIT(subch)))
						continue;

					switch (mcur) {
					case 0x0240u: ce_sem_hi = val; break;
					case 0x0244u: ce_sem_lo = val; break;
					case 0x0248u: ce_sem_pay = val; break;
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
					case 0x0700u: remap_ca = val; break;
					case 0x0704u: remap_cb = val; break;
					case 0x0708u: remap_comp = val; break;
					case 0x0300u: {
						u64 lc = (val & BIT(9)) ? max_t(u64, line_cnt, 1ULL) : 1ULL;
						u64 csz = (u64)(((remap_comp >> 16) & 3u) + 1u);
						u64 src_cm = (val & BIT(10)) ? (csz * (u64)(((remap_comp >> 20) & 3u) + 1u)) : 1ULL;
						u64 dst_cm = (val & BIT(10)) ? (csz * (u64)(((remap_comp >> 24) & 3u) + 1u)) : 1ULL;
						u64 src_ll = max_t(u64, (u64)line_len * src_cm, 1ULL);
						u64 dst_ll = max_t(u64, (u64)line_len * dst_cm, 1ULL);
						u64 src_stride = max_t(u64, pitch_in, src_ll);
						u64 dst_stride = max_t(u64, pitch_out, dst_ll);
						u64 src_span, dst_span;

						if (lc > 1ULL &&
						    (src_stride > (U64_MAX - src_ll) / (lc - 1ULL) ||
						     dst_stride > (U64_MAX - dst_ll) / (lc - 1ULL))) {
							pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: stride ovf lc=%llu\n",
									    m->vm_id, lc);
							batch_ok = false;
							break;
						}
						src_span = (lc - 1ULL) * src_stride + src_ll;
						dst_span = (lc - 1ULL) * dst_stride + dst_ll;

						if (val & BIT(12)) {
							u64 g_pa = ((u64)(in_hi & 0x1ffffu) << 32) | (u64)in_lo;
							u64 h_pa = 0;
							bool ok = false;
							/* Require explicit UPPER+LOWER, PITCH layout (BIT(7)=1), and non-negative 2D pitch (Astra T3 #4). */
							if (in_hi_p < 0 || in_lo_p < 0 ||
							    !(val & BIT(7)) ||
							    (lc > 1ULL && (pitch_in & 0x80000000u))) {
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
								pb[in_hi_p] = (u32)(h_pa >> 32);
								pb[in_lo_p] = (u32)h_pa;
								dirty = true;
								batch_did_phys = true;
							} else {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE phys SRC BLOCKED pm=%u gpa=0x%llx span=0x%llx val=0x%x\n",
										    m->vm_id, src_pm, g_pa, src_span, val);
								batch_ok = false;
							}
						}
						if (batch_ok && (val & BIT(13))) {
							u64 g_pa = ((u64)(out_hi & 0x1ffffu) << 32) | (u64)out_lo;
							u64 h_pa = 0;
							bool ok = false;
							/* Require explicit UPPER+LOWER, PITCH layout (BIT(8)=1), and non-negative 2D pitch (Astra T3 #4). */
							if (out_hi_p < 0 || out_lo_p < 0 ||
							    !(val & BIT(8)) ||
							    (lc > 1ULL && (pitch_out & 0x80000000u))) {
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
								pb[out_hi_p] = (u32)(h_pa >> 32);
								pb[out_lo_p] = (u32)h_pa;
								dirty = true;
								batch_did_phys = true;
								if (dst_pm == 0u) {
									u64 pg = g_pa & ~0xfffULL;
									u64 last_pg = (g_pa + dst_span - 1ULL) & ~0xfffULL;
									bool small_phys_dst = (dst_span <= 0x40000ULL);
									bool this_pre_copied = false;
									bool can_pre_copy = !batch_unsat_acq;
									if (!can_pre_copy && small_phys_dst && lc == 1ULL &&
									    (val & 3u) != 0u && dst_span <= 4096ULL) {
										/* Even behind an unsatisfied ACQUIRE, mapping a currently-zero
										 * (invalid) PTE slot cannot interfere with in-flight GR0 work. */
										u8 *cur_v = kmalloc((size_t)dst_span, GFP_KERNEL);
										if (cur_v) {
											vgpu_rs_phys_vram_rw(d, h_pa, cur_v, (size_t)dst_span, false);
											if (!memchr_inv(cur_v, 0, (size_t)dst_span))
												can_pre_copy = true;
											kfree(cur_v);
										}
									}
									/* Stage CPU-written sysmem->VRAM PT updates for commit AFTER full batch passes. */
									if (small_phys_dst && can_pre_copy && lc == 1ULL &&
									    (val & 3u) != 0u) {
										if (!(val & BIT(10)) && (val & BIT(12)) &&
										    (src_pm == 1u || src_pm == 2u)) {
											u64 g_src_pa = ((u64)(in_hi & 0x1ffffu) << 32) | (u64)in_lo;
											if (g_src_pa + dst_span >= g_src_pa) {
												spre = kmalloc(sizeof(*spre), GFP_KERNEL);
												if (spre) {
													spre->data = kmalloc((size_t)dst_span, GFP_KERNEL);
													if (spre->data &&
													    !vfio_dma_rw(&m->vdev, g_src_pa, spre->data,
															 (size_t)dst_span, false) &&
													    mdev_ce_precopy_safe(&staged_pres, h_pa, spre->data, (size_t)dst_span)) {
														spre->h_pa = h_pa;
														spre->len = (size_t)dst_span;
														list_add_tail(&spre->lnode, &staged_pres);
														this_pre_copied = true;
														batch_pre_copied = true;
													} else {
														kfree(spre->data);
														kfree(spre);
													}
												}
											}
										} else if (!(val & BIT(10)) && !(val & BIT(12))) {
											u64 src_va = ((u64)(in_hi & 0x1ffffu) << 32) | (u64)in_lo;
											u64 s_pa = 0;
											bool s_sys = false;
											if (src_va &&
											    !mdev_chan_gmmu_walk(m, ch, src_va, &s_pa, &s_sys) &&
											    s_sys) {
												spre = kmalloc(sizeof(*spre), GFP_KERNEL);
												if (spre) {
													spre->data = kmalloc((size_t)dst_span, GFP_KERNEL);
													if (spre->data &&
													    !mdev_ce_rw_va(m, ch, src_va, spre->data, (size_t)dst_span, false) &&
													    mdev_ce_precopy_safe(&staged_pres, h_pa, spre->data, (size_t)dst_span)) {
														spre->h_pa = h_pa;
														spre->len = (size_t)dst_span;
														list_add_tail(&spre->lnode, &staged_pres);
														this_pre_copied = true;
														batch_pre_copied = true;
													} else {
														kfree(spre->data);
														kfree(spre);
													}
												}
											}
										} else if ((val & BIT(10)) && !(val & BIT(12))) {
											u32 dst_x = remap_comp & 7u;
											u32 dst_y = (remap_comp >> 4) & 7u;
											u32 csz_r = ((remap_comp >> 16) & 3u) + 1u;
											u32 ndst_r = ((remap_comp >> 24) & 3u) + 1u;
											if (dst_x == 4u && csz_r == 4u &&
											    ((ndst_r == 1u && (remap_ca & 7u) != 0u && (dst_span & 3ULL) == 0ULL) ||
											     (ndst_r == 2u && dst_y == 5u && (remap_ca & 7u) != 0u && (dst_span & 7ULL) == 0ULL))) {
												spre = kmalloc(sizeof(*spre), GFP_KERNEL);
												if (spre) {
													spre->data = kmalloc((size_t)dst_span, GFP_KERNEL);
													if (spre->data) {
														size_t off2;
														if (ndst_r == 1u) {
															for (off2 = 0; off2 < (size_t)dst_span; off2 += 4)
																put_unaligned_le32(remap_ca, spre->data + off2);
														} else {
															for (off2 = 0; off2 < (size_t)dst_span; off2 += 8) {
																put_unaligned_le32(remap_ca, spre->data + off2);
																put_unaligned_le32(remap_cb, spre->data + off2 + 4);
															}
														}
														spre->h_pa = h_pa;
														spre->len = (size_t)dst_span;
														list_add_tail(&spre->lnode, &staged_pres);
														this_pre_copied = true;
														batch_pre_copied = true;
													} else {
														kfree(spre);
													}
												}
											}
										}
									}
									while (pg <= last_pg) {
										unsigned long bit = (unsigned long)((pg >> 12) & 0xffffULL);
										if (small_phys_dst || test_bit(bit, m->pt_page_bloom)) {
											if (batch_dirty_cnt < ARRAY_SIZE(m->ce_batch_dirty_pages))
												batch_dirty_pages[batch_dirty_cnt++] = pg;
											else
												batch_dirty_full = true;
											batch_sem_valid = false;
											batch_touched_pt = true;
											if (!this_pre_copied)
												batch_unapplied_pt = true;
										}
										if (test_bit(bit, m->bar_pt_bloom) ||
										    test_bit(bit, m->bar1_pt_bloom)) {
											batch_dirty_bar = true;
											batch_sem_valid = false;
											batch_touched_pt = true;
											if (!this_pre_copied)
												batch_unapplied_pt = true;
										}
										if (pg > last_pg - 0x1000ULL)
											break;
										pg += 0x1000ULL;
									}
								}
							} else {
								pr_warn_ratelimited("vgpu_rs[vm%u]: CE phys DST BLOCKED pm=%u gpa=0x%llx span=0x%llx val=0x%x\n",
										    m->vm_id, dst_pm, g_pa, dst_span, val);
								batch_ok = false;
							}
						} else if (batch_ok && !(val & BIT(13)) && (val & 3u) != 0u) {
							u64 dst_va = ((u64)(out_hi & 0x1ffffu) << 32) | (u64)out_lo;
							if (dst_va && dst_span <= 0x10000ULL) {
								u64 va_pg = dst_va & ~0xfffULL;
								u64 va_end = (dst_va + dst_span - 1ULL) & ~0xfffULL;
								while (va_pg <= va_end) {
									u64 dst_pa = 0;
									bool dst_sys = false;
									if (!mdev_chan_gmmu_walk(m, ch, va_pg, &dst_pa, &dst_sys)) {
										if (!dst_sys) {
											unsigned long bit = (unsigned long)((dst_pa >> 12) & 0xffffULL);
											if (test_bit(bit, m->pt_page_bloom)) {
												u64 dpg = dst_pa & ~0xfffULL;
												if (batch_dirty_cnt < ARRAY_SIZE(m->ce_batch_dirty_pages))
													batch_dirty_pages[batch_dirty_cnt++] = dpg;
												else
													batch_dirty_full = true;
												batch_sem_valid = false;
												batch_touched_pt = true;
												batch_unapplied_pt = true;
											}
											if (test_bit(bit, m->bar_pt_bloom) ||
											    test_bit(bit, m->bar1_pt_bloom)) {
												batch_dirty_bar = true;
												batch_sem_valid = false;
												batch_touched_pt = true;
												batch_unapplied_pt = true;
											}
										}
										if (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) {
											u64 sv = va_pg & ~0x1fffffULL;
											if (batch_miss_va_cnt < ARRAY_SIZE(m->ce_batch_miss_vas))
												batch_miss_vas[batch_miss_va_cnt++] = sv;
											batch_pre_copied = true;
										}
									} else {
										u64 slot_lo = dst_va & ~0x1fffffULL;
										u64 slot_hi = (dst_va + dst_span - 1ULL) & ~0x1fffffULL;
										u64 sv;
										for (sv = slot_lo; sv <= slot_hi; sv += 0x200000ULL) {
											if (batch_miss_va_cnt < ARRAY_SIZE(m->ce_batch_miss_vas))
												batch_miss_vas[batch_miss_va_cnt++] = sv;
											else
												batch_dirty_full = true;
											if (sv > slot_hi - 0x200000ULL)
												break;
										}
										batch_pre_copied = true;
										break;
									}
									if (va_pg > va_end - 0x1000ULL)
										break;
									va_pg += 0x1000ULL;
								}
							} else if (dst_va) {
								u64 dst_pa = 0;
								bool dst_sys = false;
								if (mdev_chan_gmmu_walk(m, ch, dst_va, &dst_pa, &dst_sys)) {
									u64 slot_lo = dst_va & ~0x1fffffULL;
									u64 slot_hi = (dst_va + dst_span - 1ULL) & ~0x1fffffULL;
									u64 sv;
									for (sv = slot_lo; sv <= slot_hi; sv += 0x200000ULL) {
										if (batch_miss_va_cnt < ARRAY_SIZE(m->ce_batch_miss_vas))
											batch_miss_vas[batch_miss_va_cnt++] = sv;
										if (sv > slot_hi - 0x200000ULL)
											break;
									}
									batch_dirty_full = true;
									batch_pre_copied = true;
								} else if (!dst_sys && test_bit((unsigned long)((dst_pa >> 12) & 0xffffULL), m->pt_page_bloom)) {
									batch_dirty_full = true;
									batch_sem_valid = false;
									batch_touched_pt = true;
									batch_unapplied_pt = true;
								} else if (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) {
									u64 slot_lo = dst_va & ~0x1fffffULL;
									u64 slot_hi = (dst_va + dst_span - 1ULL) & ~0x1fffffULL;
									u64 sv;
									for (sv = slot_lo; sv <= slot_hi; sv += 0x200000ULL) {
										if (batch_miss_va_cnt < ARRAY_SIZE(m->ce_batch_miss_vas))
											batch_miss_vas[batch_miss_va_cnt++] = sv;
										if (sv > slot_hi - 0x200000ULL)
											break;
									}
									batch_pre_copied = true;
								}
							}
						}
						if (batch_ok && ((val >> 3) & 3u) != 0u) {
							u64 sva = ((u64)(ce_sem_hi & 0x1ffffu) << 32) | (u64)ce_sem_lo;
							if (sva) {
								batch_sem_va = sva;
								batch_sem_val = ce_sem_pay;
								batch_sem_valid = true;
							}
						}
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
				if (pb_heap)
					kvfree(pb);
				ok_all = false;
				break;
			}
			if (dirty) {
				spb = kmalloc(sizeof(*spb), GFP_KERNEL);
				if (!spb) {
					if (pb_heap)
						kvfree(pb);
					ok_all = false;
					break;
				}
				spb->pb_va = pb_va;
				spb->dw = dw;
				if (pb_heap) {
					spb->pb = pb;
					pb_heap = false;
				} else {
					spb->pb = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
					if (!spb->pb) {
						kfree(spb);
						ok_all = false;
						break;
					}
					memcpy(spb->pb, pb, (size_t)dw * 4u);
				}
				list_add_tail(&spb->lnode, &staged_pbs);
			}
			if (pb_heap)
				kvfree(pb);
		}
		cur = (cur + 1u) % entries;
		steps++;
	}

	/* If an unsatisfied leading ACQUIRE blocked PT pre-copy OR guards a currently-unmapped
	 * DST_VIRT (cross-channel paging fence), abort cleanly without committing so the caller
	 * can wait for the semaphore with chan_lock unlocked (deadlock-free), mirror the newly
	 * landed PTE path, and re-translate once satisfied. */
	if (ok_all && retry_sem && batch_unsat_acq &&
	    (batch_unapplied_pt || batch_miss_va_cnt > 0u) && unsat_sva) {
		u64 rpa = 0;
		bool rsys = false;
		if (!mdev_chan_gmmu_walk(m, ch, unsat_sva, &rpa, &rsys)) {
			u32 mi;
			retry_sem->needed = true;
			retry_sem->is_va_miss = (batch_miss_va_cnt > 0u);
			retry_sem->pa = rpa;
			retry_sem->is_sys = rsys;
			retry_sem->val = unsat_want;
			retry_sem->miss_va_cnt = min_t(u32, batch_miss_va_cnt, ARRAY_SIZE(retry_sem->miss_vas));
			for (mi = 0; mi < retry_sem->miss_va_cnt; mi++)
				retry_sem->miss_vas[mi] = batch_miss_vas[mi];
			list_for_each_entry_safe(spb, spb_tmp, &staged_pbs, lnode) {
				list_del(&spb->lnode);
				kvfree(spb->pb);
				kfree(spb);
			}
			list_for_each_entry_safe(spre, spre_tmp, &staged_pres, lnode) {
				list_del(&spre->lnode);
				kfree(spre->data);
				kfree(spre);
			}
			return true;
		}
	}

	/* Commit staged writebacks & pre-apply copies ONLY when ENTIRE batch passed (Astra T3 #3). */
	if (ok_all) {
		list_for_each_entry(spb, &staged_pbs, lnode) {
			if (mdev_ce_rw_va(m, ch, spb->pb_va, spb->pb, (size_t)spb->dw * 4u, true)) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: pb writeback va=0x%llx dw=%u\n",
						    m->vm_id, spb->pb_va, spb->dw);
				ok_all = false;
				break;
			}
		}
		if (ok_all && !list_empty(&staged_pbs))
			wmb();
	}
	if (ok_all) {
		list_for_each_entry(spre, &staged_pres, lnode) {
			vgpu_rs_phys_vram_rw(d, spre->h_pa, spre->data, spre->len, true);
		}
		if (!list_empty(&staged_pres))
			wmb();
	}

	list_for_each_entry_safe(spb, spb_tmp, &staged_pbs, lnode) {
		list_del(&spb->lnode);
		kvfree(spb->pb);
		kfree(spb);
	}
	list_for_each_entry_safe(spre, spre_tmp, &staged_pres, lnode) {
		list_del(&spre->lnode);
		kfree(spre->data);
		kfree(spre);
	}

	if (!ok_all)
		return false;

	/* Commit persistent channel CE register state + dirty page tracking. */
	ch->ce_subch_mask = subch_mask;
	ch->ce_src_pm = src_pm;
	ch->ce_dst_pm = dst_pm;
	ch->ce_in_hi = in_hi;
	ch->ce_in_lo = in_lo;
	ch->ce_out_hi = out_hi;
	ch->ce_out_lo = out_lo;
	ch->ce_pitch_in = pitch_in;
	ch->ce_pitch_out = pitch_out;
	ch->ce_line_len = line_len;
	ch->ce_line_cnt = line_cnt;
	ch->ce_remap_ca = remap_ca;
	ch->ce_remap_cb = remap_cb;
	ch->ce_remap_comp = remap_comp;
	ch->ce_sem_hi = ce_sem_hi;
	ch->ce_sem_lo = ce_sem_lo;
	ch->ce_sem_pay = ce_sem_pay;
	ch->host_sem_hi = host_sem_hi;
	ch->host_sem_lo = host_sem_lo;
	ch->host_sem_pay = host_sem_pay;
	ch->host_sem_hi2 = host_sem_hi2;
	ch->host_sem_lo2 = host_sem_lo2;
	ch->host_sem_pay2 = host_sem_pay2;
	ch->last_gp_put = cur;
	ch->carry_non_ce_skip = carry_non_ce_skip;

	if (batch_dirty_full) {
		mdev_mark_pt_full_resync(m);
		ch->ce_dirty_full = true;
	} else {
		u32 di;
		for (di = 0; di < batch_dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, batch_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, batch_dirty_pages[di]);
		}
		for (di = 0; di < batch_miss_va_cnt; di++)
			mdev_mark_va_path_dirty(m, ch, batch_miss_vas[di]);
	}
	if (batch_dirty_bar) {
		ch->ce_dirty_bar = true;
		atomic_inc(&m->bar_tlb_gen);
	}
	if (batch_touched_pt || batch_did_phys) {
		ch->ce_sem_valid = batch_sem_valid;
		ch->ce_sem_va = batch_sem_va;
		ch->ce_sem_val = batch_sem_val;
	}
	if (out_touched_pt)
		*out_touched_pt = batch_touched_pt;
	if (out_did_phys)
		*out_did_phys = batch_did_phys;
	if (out_pre_copied)
		*out_pre_copied = batch_pre_copied;
	if (out_unapplied_pt)
		*out_unapplied_pt = batch_unapplied_pt;
	return true;
}

static bool guest_free_all_root_clients(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	bool all_ok = true;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		u32 hc = m->root_clients[i];
		if (hc) {
			int rc = vgpu_rs_host_free_object(d, hc, hc, hc);
			pr_info("vgpu_rs[vm%u]: freed guest root client 0x%08x rc=%d\n",
				m->vm_id, hc, rc);
			if (rc != 0) {
				all_ok = false;
				m->teardown_quarantined = true;
				if (rc == -ETIMEDOUT)
					break;
				continue;
			}
			m->root_clients[i] = 0;
		}
	}
	if (all_ok)
		m->root_client_count = 0;

	mutex_lock(&m->map_lock);
	if (m->hmap)
		vgpu_handlemap_purge_owner(m->hmap, m->vm_id, m->generation);
	if (m->tmap)
		vgpu_tokenmap_purge_owner(m->tmap, m->vm_id, m->generation);
	mutex_unlock(&m->map_lock);

	/* Release unfinished golden-context ownership & stale metadata if this VM unloaded/crashed mid-init (Astra M4). */
	mutex_lock(&g_golden_lock);
	if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
		g_golden_owner_vm_id = 0u;
		memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
	}
	mutex_unlock(&g_golden_lock);
	return all_ok;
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

static void mdev_query_and_bind_token_force(struct vgpu_rs_mdev *m,
					    struct vgpu_guest_chan *ch,
					    u32 host_hc, bool force_requery)
{
	struct vgpu_rs_dev *d = m->parent;
	u8 req[28];
	u8 rsp[64];
	u32 rpc_res = 0;
	size_t rsp_len = 0;
	int rc;

	if (!ch || !ch->active || (ch->work_token && !force_requery))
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
	if (!(rc == VGPU_OK && rpc_res == 0 && rsp_len >= 28 &&
	      get_unaligned_le32(rsp + 12) == 0)) {
		/* Try GSP-RM internal NVC36F_CTRL_CMD_INTERNAL_GPFIFO_GET_WORK_SUBMIT_TOKEN (0xc36f0301). */
		put_unaligned_le32(0xc36f0301u, req + 8);
		rsp_len = 0;
		rc = vgpu_rs_host_raw_rpc(d, RPC_FN_GSP_RM_CONTROL, req, sizeof(req),
					  &rpc_res, rsp, sizeof(rsp), &rsp_len);
	}
	if (rc == VGPU_OK && rpc_res == 0 && rsp_len >= 28 &&
	    get_unaligned_le32(rsp + 12) == 0) {
		u32 host_tok = get_unaligned_le32(rsp + 24);
		u32 guest_tok;
		int irc;

		if (ch->flags & 0x200000u) {
			u32 guest_chid = (((ch->flags >> 12) & 0x1ffu) * 8u) + ((ch->flags >> 8) & 7u);
			guest_tok = (host_tok & 0xffff0000u) | (guest_chid & 0xffffu);
		} else {
			guest_tok = host_tok;
		}
		if (ch->work_token == host_tok && ch->guest_token == guest_tok)
			return;

		mutex_lock(&m->map_lock);
		if (ch->guest_token)
			(void)vgpu_tokenmap_remove(m->tmap, m->vm_id, m->generation, ch->guest_token);
		irc = vgpu_tokenmap_insert(m->tmap, m->vm_id, m->generation, guest_tok, host_tok);
		mutex_unlock(&m->map_lock);
		if (irc == VGPU_OK) {
			ch->guest_token = guest_tok;
			ch->work_token = host_tok;
		} else {
			pr_warn("vgpu_rs[vm%u]: TokenMap insert FAILED ho=0x%x guest=0x%x host=0x%x rc=%d\n",
				m->vm_id, ch->ho, guest_tok, host_tok, irc);
		}
	} else if (ch->is_phys_ce && ch->ho == 0x2u && (ch->flags & 0x200000u)) {
		/* Kernel RM boot physical-CE channel (ho=0x2) fallback: CE runlist 0x10000 + VM bank. */
		u32 guest_chid = (((ch->flags >> 12) & 0x1ffu) * 8u) + ((ch->flags >> 8) & 7u);
		u32 vm_chid_off = (m->vm_id > 1u) ? ((m->vm_id - 1u) * 128u) : 0u;
		u32 guest_tok = 0x00010000u | (guest_chid & 0xffffu);
		u32 host_tok = 0x00010000u | ((guest_chid + vm_chid_off) & 0xffffu);
		int irc;

		mutex_lock(&m->map_lock);
		irc = vgpu_tokenmap_insert(m->tmap, m->vm_id, m->generation, guest_tok, host_tok);
		mutex_unlock(&m->map_lock);
		if (irc == VGPU_OK) {
			ch->guest_token = guest_tok;
			ch->work_token = host_tok;
		}
	}
}

static void mdev_query_and_bind_token(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				      u32 host_hc)
{
	mdev_query_and_bind_token_force(m, ch, host_hc, false);
}

static bool mdev_deferred_icmd_allowed(u32 icmd)
{
	switch (icmd) {
	case 0x2080012bu: /* GPU_PROMOTE_CTX */
	case 0x2080012cu: /* GPU_EVICT_CTX */
	case 0x2080012du: /* GPU_INITIALIZE_CTX */
	case 0x20801207u:
	case 0x20801208u:
	case 0x20801209u:
	case 0x2080120au:
	case 0x20801211u:
	case 0x2080123au:
		return true;
	default:
		return false;
	}
}

static u32 mdev_remap_handle_in(struct vgpu_rs_mdev *m, u32 gh);

static void mdev_query_all_unbound_tokens(struct vgpu_rs_mdev *m)
{
	u32 k;
	for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
		if (m->chans[k].active &&
		    (!m->chans[k].work_token || (m->chans[k].work_token >> 16) == 0u)) {
			u32 hhc = mdev_remap_handle_in(m, m->chans[k].hc);
			mdev_query_and_bind_token_force(m, &m->chans[k], hhc, true);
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
	/* Host client is 0xc1d00001; guest VMs use disjoint 0xc1a1xxxx..0xc1b8xxxx (24 VMs).
	 * Guest-visible roots always use 0xc1d0xxxx (remapped via per-VM HandleMap to m->handle_prefix).
	 * Any raw VM prefix (0xc1a1..0xc1b8 or 0xc1d1..0xc1df) from a guest is forged — reject it! */
	if ((pfx >= 0xc1a10000u && pfx <= 0xc1b80000u) ||
	    (pfx >= 0xc1d10000u && pfx <= 0xc1df0000u))
		return true;
	if (gh == d->host_client) {
		/* Allow only if this VM itself owns guest handle 0xc1d00001 in its HandleMap. */
		u32 hh = 0;
		bool owned;
		mutex_lock(&m->map_lock);
		owned = (vgpu_handlemap_lookup(m->hmap, m->vm_id, m->generation, gh, &hh, NULL) == VGPU_OK);
		mutex_unlock(&m->map_lock);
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
	mutex_lock(&m->map_lock);
	rc = vgpu_handlemap_lookup(m->hmap, m->vm_id, m->generation, gh, &hh, NULL);
	mutex_unlock(&m->map_lock);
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
				mdev_bar1_mark_dirty(m);
			}
			atomic_inc(&m->bar_tlb_gen);
			atomic_inc(&m->va_tlb_gen);
			if (entry == 0ULL && (bar_type == 0u || bar_type == 2u)) {
				WRITE_ONCE(m->bar1_revoked, true);
				mdev_revoke_bar1_hw(m);
			} else {
				WRITE_ONCE(m->bar1_revoked, false);
				mdev_sync_bar1_hw(m);
			}
		}
		guest_post_status_record(m, fn, 0, rpc_seq, payload, payload_len);
		return;

	case RPC_FN_UNLOAD_GUEST:
		pr_info("vgpu_rs[vm%u]: RPC #%llu fn=47 (UNLOADING_GUEST_DRIVER) -> freeing VM clients\n",
			m->vm_id, m->rpc_count);
		WRITE_ONCE(m->bar1_revoked, true);
		WRITE_ONCE(m->bar1_pd3e, 0);
		WRITE_ONCE(m->bar2_pd3e, 0);
		mdev_revoke_bar1_hw(m);
		mutex_lock(&m->chan_lock);
		memset(m->tsgs, 0, sizeof(m->tsgs));
		if (m->fence_q)
			(void)vgpu_fence_queue_reset(m->fence_q);
		mutex_unlock(&m->chan_lock);
		(void)guest_free_all_root_clients(m);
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
		if ((hc && (!host_hc || mdev_is_internal_handle(d, hc))) ||
		    pg_cnt > (payload_len - 56u) / 8u) {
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
			pr_warn("vgpu_rs[vm%u]: RPC fn=%u host_rpc rc=%d\n",
				m->vm_id, fn, rc);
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
		u32 saved_cflags = 0, saved_eng_type = 0;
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

		/* Displayless multi-VM vGPU: physical Display Engine cannot be shared across VMs (Astra M2). */
		if (hcls == 0xc670u || hcls == 0xc67du || hcls == 0xc372u) {
			pr_info("vgpu_rs[vm%u]: RPC #%llu displayless reject class 0x%x -> 0x56\n",
				m->vm_id, m->rpc_count, hcls);
			memcpy(tx, payload, payload_len);
			if (payload_len >= 20u)
				put_unaligned_le32(0x56u, tx + 16);
			guest_post_status_record(m, fn, 0x56u, rpc_seq, tx, payload_len);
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
				 * unconditionally rewritten into this VM's disjoint prefix (0xc1a00000 + vm_id<<16).
				 * Reject forged cross-VM prefixes and internal GSP handles. */
				if ((pfx >= 0xc1a10000u && pfx <= 0xc1b80000u) ||
				    (pfx >= 0xc1d10000u && pfx <= 0xc1df0000u) ||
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
			if ((hc && (!host_hc || mdev_is_internal_handle(d, hc))) ||
			    (hp && (!host_hp || mdev_is_internal_handle(d, hp)))) {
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
				saved_eng_type = get_unaligned_le32(tx + 32 + 128);
				if (saved_cflags & 0x200000u) {
					u32 upg = (saved_cflags >> 12) & 0x1ffu;
					if (upg >= 16u || upg + vm_upg_off >= 512u) {
						pr_warn("vgpu_rs[vm%u]: chan ALLOC upg=%u out of VM bank (off=%u) — blocked\n",
							m->vm_id, upg, vm_upg_off);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					if (vm_upg_off) {
						u32 host_upg = upg + vm_upg_off;
						u32 host_cflags = (saved_cflags & ~0x001ff000u) | (host_upg << 12);
						put_unaligned_le32(host_cflags, tx + 32 + 20);
						patched_cflags = true;
					}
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
			if (hcls == 0xc797u || hcls == 0xc7c0u ||
			    hcls == 0xc597u || hcls == 0xc5c0u ||
			    hcls == 0xc7b0u || hcls == 0xc6b0u || hcls == 0xc4b0u || hcls == 0xb8b0u ||
			    hcls == 0xc7b7u || hcls == 0xc6b7u || hcls == 0xc4b7u ||
			    mdev_is_ce_class(hcls)) {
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
				if (mdev_is_ce_class(hcls)) {
					for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
						if (m->chans[ck].active &&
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
						if (m->chans[ck].active &&
						    m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
							m->chans[ck].has_gr_obj = true;
							m->chans[ck].ce_subch_mask &= ~BIT(0);
							break;
						}
					}
				} else if (hcls == 0xc7b0u || hcls == 0xc6b0u || hcls == 0xc4b0u || hcls == 0xb8b0u) {
					for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
						if (m->chans[ck].active &&
						    m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
							m->chans[ck].is_nvdec_chan = true;
							break;
						}
					}
				} else if (hcls == 0xc7b7u || hcls == 0xc6b7u || hcls == 0xc4b7u) {
					for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
						if (m->chans[ck].active &&
						    m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
							m->chans[ck].is_nvenc_chan = true;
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
			mutex_lock(&m->map_lock);
			hrc = vgpu_handlemap_insert(m->hmap, m->vm_id, m->generation, hc, chosen, hcls);
			mutex_unlock(&m->map_lock);
			if (hrc != VGPU_OK || !guest_track_root_client(m, chosen)) {
				pr_err("vgpu_rs[vm%u]: HandleMap/root tracking full for 0x%x — freeing\n",
				       m->vm_id, chosen);
				vgpu_rs_host_free_object(d, chosen, chosen, chosen);
				if (hrc == VGPU_OK) {
					mutex_lock(&m->map_lock);
					vgpu_handlemap_remove(m->hmap, m->vm_id, m->generation, hc, NULL);
					mutex_unlock(&m->map_lock);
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
			if (hcls == 0xa06cu && rsp_len >= 20 && get_unaligned_le32(m->rpc_rsp_buf + 16) == 0) {
				u32 tk;
				mutex_lock(&m->chan_lock);
				for (tk = 0; tk < ARRAY_SIZE(m->tsgs); tk++) {
					if (!m->tsgs[tk].active) {
						m->tsgs[tk].hc = hc;
						m->tsgs[tk].hp = hp;
						m->tsgs[tk].ho = ho;
						m->tsgs[tk].active = true;
						break;
					}
				}
				mutex_unlock(&m->chan_lock);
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
						if (!m->chans[k].active &&
						    m->chans[k].submit.lifecycle != VGPU_CHAN_LC_QUARANTINED) {
							struct vgpu_guest_chan *ch = &m->chans[k];
							struct vgpu_chan_submit_state prev_submit;
							unsigned long pflags;
							u32 cflags = get_unaligned_le32(m->rpc_rsp_buf + 32 + 20);
							u32 hvas = get_unaligned_le32(m->rpc_rsp_buf + 32 + 28);
							u32 uidx = (cflags >> 8) & 7u;
							u32 upg = (cflags >> 12) & 0x1ffu;
							u64 ubase = get_unaligned_le64(saved_descs[1] + 0);
							u32 uas = get_unaligned_le32(saved_descs[1] + 16);

							u32 ch_h_dev = hp;
							u32 tk;
							for (tk = 0; tk < ARRAY_SIZE(m->tsgs); tk++) {
								if (m->tsgs[tk].active &&
								    m->tsgs[tk].hc == hc &&
								    m->tsgs[tk].ho == hp) {
									ch_h_dev = m->tsgs[tk].hp;
									break;
								}
							}
							/* Populate complete record BEFORE setting active = true (Astra #13)
							 * and enter Preparing lifecycle until inst_base protection + mirror install. */
							spin_lock_irqsave(&m->pdb_lock, pflags);
							prev_submit = ch->submit;
							memset(ch, 0, sizeof(*ch));
							ch->submit = prev_submit;
							(void)vgpu_chan_submit_begin_prepare(&ch->submit, ++m->chan_inc_gen);
							ch->is_phys_ce = ((cflags & 0x800000u) != 0);
							ch->hc = hc;
							ch->hp = hp;
							ch->h_dev = ch_h_dev;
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
							{
								u32 eng_type = get_unaligned_le32(m->rpc_rsp_buf + 32 + 128);
								if (!eng_type)
									eng_type = saved_eng_type;
								if (ch->is_phys_ce ||
								    (eng_type >= 0x09u && eng_type <= 0x12u)) {
									/* NV2080_ENGINE_TYPE_COPY0..COPY9 */
									ch->is_ce_chan = true;
									ch->ce_subch_mask = BIT(4) | BIT(0);
								} else if (eng_type >= 0x13u && eng_type <= 0x1au) {
									/* NV2080_ENGINE_TYPE_NVDEC0..NVDEC7 */
									ch->is_nvdec_chan = true;
								} else if (eng_type >= 0x1bu && eng_type <= 0x1du) {
									/* NV2080_ENGINE_TYPE_NVENC0..NVENC2 */
									ch->is_nvenc_chan = true;
								}
							}
							ch->active = true;
							spin_unlock_irqrestore(&m->pdb_lock, pflags);
							bound_ch = ch;
							break;
						}
					}
					mutex_unlock(&m->chan_lock);
					if (bound_ch) {
						u64 inst_base = 0;
						bool inst_sys = false;
						mutex_lock(&m->chan_lock);
						inst_base = bound_ch->inst_base;
						inst_sys = bound_ch->inst_is_sys;
						mutex_unlock(&m->chan_lock);
						if (!inst_sys && inst_base)
							mdev_protect_inst_base_ptes(m, inst_base);
						mutex_lock(&m->chan_lock);
						if (bound_ch->active) {
							bound_ch->inst_protected = true;
							mdev_query_and_bind_token(m, bound_ch, host_hc);
						}
						mutex_unlock(&m->chan_lock);
						atomic_set(&m->pt_vram_dirty, 1);
					}
				}
			}
		}
		/* Re-query authentic GSP-RM work_submit_token when an engine object binds to a channel (Astra C4). */
		if ((hcls == 0xc7b5u || hcls == 0xc6b5u || hcls == 0xc5b5u ||
		     hcls == 0xc797u || hcls == 0xc7c0u ||
		     hcls == 0xc7b0u || hcls == 0xc6b0u || hcls == 0xc4b0u || hcls == 0xb8b0u ||
		     hcls == 0xc7b7u || hcls == 0xc6b7u || hcls == 0xc4b7u) &&
		    rsp_len >= 20 && get_unaligned_le32(m->rpc_rsp_buf + 16) == 0) {
			u32 ck;
			mutex_lock(&m->chan_lock);
			for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
				if (m->chans[ck].active && m->chans[ck].hc == hc && m->chans[ck].ho == hp) {
					mdev_query_and_bind_token_force(m, &m->chans[ck], host_hc, true);
					break;
				}
			}
			mutex_unlock(&m->chan_lock);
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
						g_golden_bufs[gk].nz_dw = nz;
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
		u32 saved_p_hc = 0, saved_p_chc = 0, saved_p_chid = 0;
		bool saved_p_chid_off = false;
		u64 saved_promote_pa[16];
		u32 saved_promote_cnt = 0;
		u64 saved_rusd_pa = 0;
		u64 saved_fault_pa[2] = { 0, 0 };
		bool saved_fault_set = false;
		u32 saved_def_icmd = 0, saved_def_hc_va = 0, saved_def_hd_va = 0;
		u32 saved_def_bhc = 0, saved_def_bchc = 0, saved_def_chid = 0;
		u64 saved_def_init_pa = 0;
		bool saved_def_chid_off = false;
		u64 saved_vas_pa[6];
		u32 saved_vas_ap[6];
		u32 saved_vas_cnt = 0;
		struct vgpu_pt_node *saved_vas_nodes[6] = { NULL };
		u32 saved_gr_hc = 0;
		u32 saved_gr_hc_off = 0;
		struct vgpu_singleton_slot *sgl_claim = NULL;
		bool sgl_was_unclaimed = false;
		u8 *tx = m->rpc_tx_host_buf;

		if (!tx || payload_len < 12u || payload_len > VGPU_RX_BUF_SIZE) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		hc = get_unaligned_le32(payload + 0);
		ho = get_unaligned_le32(payload + 4);
		cmd = get_unaligned_le32(payload + 8);
		/* Displayless multi-VM vGPU: advertise no display engine cleanly to CPU-RM
		 * (kdispStatePreInitLocked / kdispStateInitLocked) so both Windows and Linux
		 * skip NVC670_DISPLAY / NVC67D_CORE_CHANNEL_DMA cleanly. */
		if (cmd == 0x20800a4bu || cmd == 0x20800a01u) {
			pr_info("vgpu_rs[vm%u]: RPC #%llu displayless CTRL 0x%08x -> NV_ERR_NOT_SUPPORTED\n",
				m->vm_id, m->rpc_count, cmd);
			memcpy(tx, payload, payload_len);
			if (payload_len >= 16u)
				put_unaligned_le32(0x56u, tx + 12);
			guest_post_status_record(m, fn, 0u, rpc_seq, tx, payload_len);
			return;
		}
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
			u32 waits;
			for (waits = 0; waits < 1000u; waits++) {
				mutex_lock(&g_singleton_lock);
				if (slot->state == VGPU_SGL_ACTIVE) {
					emulate_ok = true;
					mutex_unlock(&g_singleton_lock);
					break;
				} else if (slot->state == VGPU_SGL_UNCLAIMED) {
					slot->state = VGPU_SGL_PENDING;
					slot->owner_vm_id = m->vm_id;
					slot->owner_gen = m->generation;
					sgl_claim = slot;
					sgl_was_unclaimed = true;
					mutex_unlock(&g_singleton_lock);
					break;
				} else if (slot->state == VGPU_SGL_QUARANTINED) {
					fail_busy = true;
					mutex_unlock(&g_singleton_lock);
					break;
				}
				/* VGPU_SGL_PENDING by another VM: wait for it to settle */
				mutex_unlock(&g_singleton_lock);
				usleep_range(2000, 5000);
			}
			if (!emulate_ok && !sgl_was_unclaimed && !fail_busy)
				fail_busy = true;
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
		/* Physical NVLink link-training / RXDET internal RPCs (0x20800a24).
		 * Multi-tenant vGPU guests have no physical NVLink peers; forwarding
		 * concurrent link-training RPCs from multiple VMs deadlocks GSP-RM's
		 * NVLink controller and wastes 4s per unload on link shutdown. */
		if (cmd == 0x20800a24u) {
			if (payload_len >= 16)
				put_unaligned_le32(0x56u, payload + 12); /* NV_ERR_NOT_SUPPORTED */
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
				nd->gcopy_valid = false;
				nd->dirty = true;
				nd->child_dirty = true;
				nd->hash_valid = false;
				nd->reserved_slot = -1;
				mdev_propagate_child_dirty(nd);
				put_unaligned_le64((u64)nd->dma, lv + 0);
				put_unaligned_le32(4u, lv + 16); /* GMMU_APERTURE_SYS_COH */
			}
			if (ok) {
				for (k = 0; k < saved_vas_cnt; k++) {
					u8 ps = p[40u + (size_t)k * 24u + 20u];
					if (ps != 47u && ps != 38u && ps != 29u && ps != 21u) {
						ok = false;
						break;
					}
				}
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
		if (cmd == 0x2080012bu || cmd == 0x2080012cu || cmd == 0x2080012du) {
			u8 *p = tx + 24;
			u32 p_chid;
			u32 vm_chid_off = (m->vm_id > 1u) ? ((m->vm_id - 1u) * 128u) : 0u;
			size_t min_len = (cmd == 0x2080012bu) ? (24u + 48u) :
					 (cmd == 0x2080012du) ? (24u + 56u) : (24u + 16u);
			if (payload_len < min_len) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			saved_p_hc = get_unaligned_le32(p + 4);
			p_chid = get_unaligned_le32(p + 8);
			saved_p_chc = get_unaligned_le32(p + 12);
			saved_p_chid = p_chid;
			if (saved_p_hc) {
				u32 rh = mdev_remap_handle_in(m, saved_p_hc);
				if (!rh || mdev_is_internal_handle(d, saved_p_hc)) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, p + 4);
			}
			if (saved_p_chc) {
				u32 rh = mdev_remap_handle_in(m, saved_p_chc);
				if (!rh || mdev_is_internal_handle(d, saved_p_chc)) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, p + 12);
			}
			if (p_chid != 0xffffffffu) {
				if (p_chid >= 128u) {
					pr_warn("vgpu_rs[vm%u]: CTRL 0x%x ChID=%u out of VM bank — blocked\n",
						m->vm_id, cmd, p_chid);
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				if (vm_chid_off) {
					put_unaligned_le32(p_chid + vm_chid_off, p + 8);
					saved_p_chid_off = true;
				}
			}

			if (cmd == 0x2080012bu) {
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
					u32 copied = 0, waits;
					bool claimed_golden = false;
					for (waits = 0; waits < 1000u; waits++) {
						mutex_lock(&g_golden_lock);
						if (g_golden_ctx_done) {
							golden_emul = true;
							for (k = 0; k < cnt; k++) {
								u8 *e = p + 48u + (size_t)k * 32u;
								u64 gpa = get_unaligned_le64(e + 0);
								u64 esz = get_unaligned_le64(e + 16);
								u32 pattr = get_unaligned_le32(e + 24);
								u16 bid = get_unaligned_le16(e + 28);
								if ((bid == 10u || bid == 11u) && gpa && esz) {
									u32 idx = bid - 9u;
									/* Use immutable snap_len to prevent OOB read (Astra #7).
									 * Only replay GSP-RM populated golden buffers (bid=10/11);
									 * leave guest-owned bid=9 (PRIV_ACCESS_MAP) untouched so
									 * Linux and Windows are 100% boot-order independent. */
									if (g_golden_bufs[idx].data &&
									    g_golden_bufs[idx].nz_dw > 0u &&
									    g_golden_bufs[idx].snap_len == (size_t)esz) {
										if (mdev_guest_mem_rw(m, gpa, (pattr & 0x3u) != 0u,
												      g_golden_bufs[idx].data,
												      g_golden_bufs[idx].snap_len, true) == 0)
											copied++;
									}
								}
							}
							mutex_unlock(&g_golden_lock);
							break;
						}
						if (g_golden_owner_vm_id == 0u || g_golden_owner_vm_id == m->vm_id) {
							if (g_golden_owner_vm_id == 0u)
								memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
							g_golden_owner_vm_id = m->vm_id;
							claimed_golden = true;
							mutex_unlock(&g_golden_lock);
							break;
						}
						mutex_unlock(&g_golden_lock);
						usleep_range(3000, 5000);
					}
					if (!golden_emul && !claimed_golden) {
						pr_warn("vgpu_rs[vm%u]: PROMOTE_CTX timed out waiting on golden owner — rejecting\n",
							m->vm_id);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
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
				/* Fail-closed if ANY PROMOTE_CTX buffer fails translation (Astra #2, T3 #16, C3). */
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
							    !mdev_fbheap_in_slice(d, &m->slice, hfb, esz) ||
							    mdev_overlaps_chan_inst(m, gpa, esz)) {
								mutex_lock(&g_golden_lock);
								if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
									g_golden_owner_vm_id = 0;
									memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
								}
								mutex_unlock(&g_golden_lock);
								pr_warn("vgpu_rs[vm%u]: PROMOTE[%u] FBMEM OOB/inst — blocked\n", m->vm_id, k);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hfb, e + 0);
						} else {
							if (mdev_pin_contig_or_dma(m, gpa, esz, "promote", &hdma_out)) {
								mutex_lock(&g_golden_lock);
								if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
									g_golden_owner_vm_id = 0;
									memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
								}
								mutex_unlock(&g_golden_lock);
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
			} else if (cmd == 0x2080012du) {
				/* Direct NV2080_CTRL_CMD_GPU_INITIALIZE_CTX (0x2080012d):
				 * +24 physAddress (u64), +32 physAttr (u32), +48 size (u64). */
				u64 gpa = get_unaligned_le64(p + 24);
				u32 pattr = get_unaligned_le32(p + 32);
				u64 esz = get_unaligned_le64(p + 48);
				saved_def_init_pa = gpa;
				if (gpa && esz) {
					if ((pattr & 0x3u) == 0u) {
						u64 hfb = m->slice.base + gpa;
						if (hfb < m->slice.base ||
						    !mdev_fbheap_in_slice(d, &m->slice, hfb, esz) ||
						    mdev_overlaps_chan_inst(m, gpa, esz)) {
							guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
							return;
						}
						put_unaligned_le64(hfb, p + 24);
					} else {
						u64 hdma_out = 0;
						if (mdev_pin_contig_or_dma(m, gpa, esz, "initctx", &hdma_out)) {
							guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
							return;
						}
						put_unaligned_le64(hdma_out, p + 24);
					}
				}
			}
			mdev_sync_all_vas(m);
		}
		if (cmd == 0x20801208u || cmd == 0x20801209u || cmd == 0x2080123au) {
			if (payload_len < 24u + 8u) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			saved_gr_hc_off = 0u;
			saved_gr_hc = get_unaligned_le32(tx + 24u);
			if (saved_gr_hc) {
				u32 rh = mdev_remap_handle_in(m, saved_gr_hc);
				if (!rh || mdev_is_internal_handle(d, saved_gr_hc)) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, tx + 24u);
			}
		}
		/* Remap NV5080_CTRL_CMD_DEFERRED_API (0x50800101 / 0x50800102) inner handles
		 * and translate inner PROMOTE_CTX / EVICT_CTX / INITIALIZE_CTX with strict
		 * icmd allowlist, handle checks, size checks, and ChID bank enforcement (Astra C3). */
		if (cmd == 0x50800101u || cmd == 0x50800102u) {
			u8 *p = tx + 24u;
			u32 hapi, icmd, hc_va, hd_va;
			u8 *b;
			size_t blen;

			if (payload_len < 24u + 48u) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			hapi = get_unaligned_le32(p + 0);
			icmd = get_unaligned_le32(p + 4);
			hc_va = get_unaligned_le32(p + 12);
			hd_va = get_unaligned_le32(p + 16);
			b = p + 24u; /* 8-byte aligned api_bundle */
			blen = payload_len - 48u;

			if (!mdev_deferred_icmd_allowed(icmd)) {
				pr_warn("vgpu_rs[vm%u]: DEFERRED_API blocked non-allowlisted icmd=0x%08x\n",
					m->vm_id, icmd);
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}

			saved_def_icmd = icmd;
			saved_def_hc_va = hc_va;
			saved_def_hd_va = hd_va;
			(void)hapi;
			if (hc_va) {
				u32 rh = mdev_remap_handle_in(m, hc_va);
				if (!rh || mdev_is_internal_handle(d, hc_va)) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, p + 12);
			}
			if (hd_va) {
				u32 rh = mdev_remap_handle_in(m, hd_va);
				if (!rh || mdev_is_internal_handle(d, hd_va)) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				put_unaligned_le32(rh, p + 16);
			}
			if (icmd == 0x20801207u || icmd == 0x20801208u || icmd == 0x20801209u ||
			    icmd == 0x2080120au || icmd == 0x2080123au) {
				u32 bhc;
				if (blen < 4u) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				bhc = get_unaligned_le32(b + 0);
				saved_def_bhc = bhc;
				if (bhc) {
					u32 rh = mdev_remap_handle_in(m, bhc);
					if (!rh || mdev_is_internal_handle(d, bhc)) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, b + 0);
				}
			} else if (icmd == 0x20801211u) {
				u32 bhc;
				if (blen < 8u) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				bhc = get_unaligned_le32(b + 4);
				saved_def_bhc = bhc;
				if (bhc) {
					u32 rh = mdev_remap_handle_in(m, bhc);
					if (!rh || mdev_is_internal_handle(d, bhc)) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, b + 4);
				}
			} else if (icmd == 0x2080012bu || icmd == 0x2080012cu || icmd == 0x2080012du) {
				u32 bhc, bchid, bchc;
				u32 vm_chid_off = (m->vm_id > 1u) ? ((m->vm_id - 1u) * 128u) : 0u;
				size_t req_blen = (icmd == 0x2080012bu) ? 48u :
						  (icmd == 0x2080012du) ? 56u : 16u;

				if (blen < req_blen) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				bhc = get_unaligned_le32(b + 4);
				bchid = get_unaligned_le32(b + 8);
				bchc = get_unaligned_le32(b + 12);

				saved_def_bhc = bhc;
				saved_def_chid = bchid;
				saved_def_bchc = bchc;
				if (bhc) {
					u32 rh = mdev_remap_handle_in(m, bhc);
					if (!rh || mdev_is_internal_handle(d, bhc)) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, b + 4);
				}
				if (bchc) {
					u32 rh = mdev_remap_handle_in(m, bchc);
					if (!rh || mdev_is_internal_handle(d, bchc)) {
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le32(rh, b + 12);
				}
				if (bchid != 0xffffffffu) {
					if (bchid >= 128u) {
						pr_warn("vgpu_rs[vm%u]: DEFERRED 0x%x ChID=%u out of VM bank — blocked\n",
							m->vm_id, icmd, bchid);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					if (vm_chid_off) {
						put_unaligned_le32(bchid + vm_chid_off, b + 8);
						saved_def_chid_off = true;
					}
				}
				if (icmd == 0x2080012bu) {
					u32 cnt = get_unaligned_le32(b + 40);
					u32 k;
					if (cnt > 16u || 48u + (size_t)cnt * 32u > blen) {
						pr_warn("vgpu_rs[vm%u]: DEFERRED PROMOTE_CTX bad cnt=%u blen=%zu\n",
							m->vm_id, cnt, blen);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					saved_promote_cnt = cnt;
					for (k = 0; k < cnt; k++) {
						u8 *e = b + 48u + (size_t)k * 32u;
						u64 gpa = get_unaligned_le64(e + 0);
						u64 esz = get_unaligned_le64(e + 16);
						u32 pattr = get_unaligned_le32(e + 24);
						u16 bid = get_unaligned_le16(e + 28);
						u64 hdma_out = 0;

						saved_promote_pa[k] = gpa;
						if (!gpa || !esz)
							continue;
						if ((pattr & 0x3u) == 0u) {
							u64 hfb = m->slice.base + gpa;
							if (hfb < m->slice.base ||
							    !mdev_fbheap_in_slice(d, &m->slice, hfb, esz) ||
							    mdev_overlaps_chan_inst(m, gpa, esz)) {
								pr_warn("vgpu_rs[vm%u]: DEF_PROMOTE[%u] FBMEM OOB/inst gpa=0x%llx sz=0x%llx\n",
									m->vm_id, k, gpa, esz);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hfb, e + 0);
						} else {
							if (mdev_pin_contig_or_dma(m, gpa, esz, "def_promote", &hdma_out)) {
								pr_warn("vgpu_rs[vm%u]: DEF_PROMOTE[%u] SYSMEM pin failed gpa=0x%llx sz=0x%llx\n",
									m->vm_id, k, gpa, esz);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hdma_out, e + 0);
						}
						(void)bid;
					}
					mdev_sync_all_vas(m);
				} else if (icmd == 0x2080012du) {
					/* NV2080_CTRL_CMD_GPU_INITIALIZE_CTX (0x2080012d):
					 * +24 physAddress (u64), +32 physAttr (u32), +48 size (u64). */
					u64 gpa = get_unaligned_le64(b + 24);
					u32 pattr = get_unaligned_le32(b + 32);
					u64 esz = get_unaligned_le64(b + 48);
					saved_def_init_pa = gpa;
					if (gpa && esz) {
						if ((pattr & 0x3u) == 0u) {
							u64 hfb = m->slice.base + gpa;
							if (hfb < m->slice.base ||
							    !mdev_fbheap_in_slice(d, &m->slice, hfb, esz) ||
							    mdev_overlaps_chan_inst(m, gpa, esz)) {
								pr_warn("vgpu_rs[vm%u]: DEF_INIT_CTX FBMEM OOB/inst gpa=0x%llx sz=0x%llx\n",
									m->vm_id, gpa, esz);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hfb, b + 24);
						} else {
							u64 hdma_out = 0;
							if (mdev_pin_contig_or_dma(m, gpa, esz, "def_initctx", &hdma_out)) {
								pr_warn("vgpu_rs[vm%u]: DEF_INIT_CTX SYSMEM pin failed gpa=0x%llx sz=0x%llx\n",
									m->vm_id, gpa, esz);
								guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
								return;
							}
							put_unaligned_le64(hdma_out, b + 24);
						}
					}
					mdev_sync_all_vas(m);
				}
			}
		}
		if (cmd == 0x20801211u) {
			if (payload_len < 24u + 12u) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			saved_gr_hc_off = 4u;
			saved_gr_hc = get_unaligned_le32(tx + 24u + 4u);
			if (saved_gr_hc) {
				u32 rh = mdev_remap_handle_in(m, saved_gr_hc);
				if (!rh || mdev_is_internal_handle(d, saved_gr_hc)) {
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
		/* Redirect global singleton 0x20800afe (INIT_USER_SHARED_DATA) to host-owned DMA page;
		 * fail-closed on missing rusd_va or short payload and restore guest PA in reply (Astra M1). */
		if (cmd == 0x20800afeu) {
			u64 g_pa;
			if (!d->rusd_va || payload_len < 32u) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			g_pa = get_unaligned_le64(tx + 24);
			saved_rusd_pa = g_pa;
			if (g_pa)
				put_unaligned_le64((u64)d->rusd_dma, tx + 24);
		}
		/* Translate 0xa06c010a (PROMOTE_FAULT_METHOD_BUFFERS) memdesc entries (2 x 32B);
		 * strictly fail-closed on OOB/inst/invalid asp/pin error and restore guest PA (Astra C2). */
		if (cmd == 0xa06c010au) {
			u32 k;
			if (payload_len < 24u + 64u) {
				guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
				return;
			}
			for (k = 0; k < 2u; k++) {
				u8 *e = tx + 24u + (size_t)k * 32u;
				u64 gpa = get_unaligned_le64(e + 0);
				u64 esz = get_unaligned_le64(e + 8);
				u32 asp = get_unaligned_le32(e + 24);
				saved_fault_pa[k] = gpa;
				if (!gpa && !esz)
					continue;
				if (!gpa || !esz || gpa + esz < gpa) {
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
				if (asp == 2u) {
					u64 hfb = m->slice.base + gpa;
					if (hfb < m->slice.base ||
					    !mdev_fbheap_in_slice(d, &m->slice, hfb, esz) ||
					    mdev_overlaps_chan_inst(m, gpa, esz)) {
						pr_warn("vgpu_rs[vm%u]: PROMOTE_FAULT_MTHD[%u] FBMEM OOB/inst — blocked\n",
							m->vm_id, k);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le64(hfb, e + 0);
				} else if (asp == 1u) {
					u64 hdma = 0;
					if (mdev_pin_contig_or_dma(m, gpa, esz, "fault_mthd", &hdma)) {
						pr_warn("vgpu_rs[vm%u]: PROMOTE_FAULT_MTHD[%u] SYSMEM pin failed — blocked\n",
							m->vm_id, k);
						guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
						return;
					}
					put_unaligned_le64(hdma, e + 0);
				} else {
					pr_warn("vgpu_rs[vm%u]: PROMOTE_FAULT_MTHD[%u] invalid asp=%u — blocked\n",
						m->vm_id, k, asp);
					guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
					return;
				}
			}
			saved_fault_set = true;
		}
		if (cmd == 0xa06f0104u || cmd == 0xa06f0103u || cmd == 0xa06c0107u ||
		    cmd == 0x20801207u || cmd == 0x20801208u || cmd == 0x20801209u ||
		    cmd == 0x2080120au || cmd == 0x20801211u || cmd == 0x2080123au ||
		    cmd == 0x50800101u || cmd == 0x50800102u) {
			mdev_mark_bar1_mapped_pts_dirty(m);
			mdev_sync_all_vas(m);
		}
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			if (cmd == 0x2080012bu) {
				mutex_lock(&g_golden_lock);
				if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
					g_golden_owner_vm_id = 0;
					memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
				}
				mutex_unlock(&g_golden_lock);
			}
			/* Transactional rollback / quarantine on transport error (Astra #24). */
			if (sgl_claim && sgl_was_unclaimed) {
				mutex_lock(&g_singleton_lock);
				if (sgl_claim->owner_vm_id == m->vm_id && sgl_claim->state == VGPU_SGL_PENDING)
					sgl_claim->state = VGPU_SGL_QUARANTINED;
				mutex_unlock(&g_singleton_lock);
			}
			pr_warn("vgpu_rs[vm%u]: CTRL cmd=0x%08x host_rpc rc=%d\n", m->vm_id, cmd, rc);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (cmd == 0x2080012bu &&
		    (rsp_len < 16u || get_unaligned_le32(m->rpc_rsp_buf + 12) != 0u)) {
			mutex_lock(&g_golden_lock);
			if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
				g_golden_owner_vm_id = 0;
				memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
			}
			mutex_unlock(&g_golden_lock);
		}
		if (sgl_claim && sgl_was_unclaimed) {
			u32 ctrl_st = rsp_len >= 16 ? get_unaligned_le32(m->rpc_rsp_buf + 12) : 0xdead;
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
		if (rsp_len >= 12) {
			put_unaligned_le32(hc, m->rpc_rsp_buf + 0);
			put_unaligned_le32(ho, m->rpc_rsp_buf + 4);
		}
		if (saved_gr_hc && rsp_len >= 24u + saved_gr_hc_off + 4u)
			put_unaligned_le32(saved_gr_hc, m->rpc_rsp_buf + 24u + saved_gr_hc_off);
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
			if (saved_p_chid_off)
				put_unaligned_le32(saved_p_chid, p + 8);
			if (saved_p_chc)
				put_unaligned_le32(saved_p_chc, p + 12);
			for (k = 0; k < saved_promote_cnt && 24u + 48u + (size_t)(k + 1) * 32u <= rsp_len; k++)
				put_unaligned_le64(saved_promote_pa[k], p + 48u + (size_t)k * 32u);
			if (cmd == 0x2080012du && saved_def_init_pa && rsp_len >= 24u + 32u)
				put_unaligned_le64(saved_def_init_pa, p + 24);
		}
		if (cmd == 0x20801803u && rsp_len >= 24u + 8u + 48u &&
		    get_unaligned_le32(m->rpc_rsp_buf + 12) == 0u) {
			/* NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO: patch BAR1 (pciBarInfo[1])
			 * barSize (MiB at +36) and barSizeBytes (bytes at +40) to the guest's
			 * virtual 256 MiB PCI BAR1 when host PF BAR1 is expanded via ReBAR. */
			u32 bar_cnt = get_unaligned_le32(m->rpc_rsp_buf + 24u);
			if (bar_cnt >= 2u) {
				u8 *b1 = m->rpc_rsp_buf + 24u + 8u + 24u;
				put_unaligned_le32((u32)(VGPU_MDEV_BAR1_SIZE >> 20), b1 + 4);
				put_unaligned_le64(VGPU_MDEV_BAR1_SIZE, b1 + 8);
			}
		}
		if (cmd == 0x20800afeu && saved_rusd_pa && rsp_len >= 32u)
			put_unaligned_le64(saved_rusd_pa, m->rpc_rsp_buf + 24);
		if (cmd == 0xa06c010au && saved_fault_set && rsp_len >= 24u + 64u) {
			put_unaligned_le64(saved_fault_pa[0], m->rpc_rsp_buf + 24u);
			put_unaligned_le64(saved_fault_pa[1], m->rpc_rsp_buf + 24u + 32u);
		}
		if ((cmd == 0x50800101u || cmd == 0x50800102u) && rsp_len >= 24u + 48u) {
			u8 *p = m->rpc_rsp_buf + 24u;
			u8 *b = p + 24u;
			u32 k;
			if (saved_def_hc_va)
				put_unaligned_le32(saved_def_hc_va, p + 12);
			if (saved_def_hd_va)
				put_unaligned_le32(saved_def_hd_va, p + 16);
			if ((saved_def_icmd == 0x20801207u || saved_def_icmd == 0x20801208u ||
			     saved_def_icmd == 0x20801209u || saved_def_icmd == 0x2080120au ||
			     saved_def_icmd == 0x2080123au) && saved_def_bhc) {
				put_unaligned_le32(saved_def_bhc, b + 0);
			} else if (saved_def_icmd == 0x20801211u && saved_def_bhc) {
				put_unaligned_le32(saved_def_bhc, b + 4);
			} else if (saved_def_icmd == 0x2080012bu || saved_def_icmd == 0x2080012cu ||
				   saved_def_icmd == 0x2080012du) {
				if (saved_def_bhc)
					put_unaligned_le32(saved_def_bhc, b + 4);
				if (saved_def_chid_off)
					put_unaligned_le32(saved_def_chid, b + 8);
				if (saved_def_bchc)
					put_unaligned_le32(saved_def_bchc, b + 12);
				if (saved_def_icmd == 0x2080012bu) {
					for (k = 0; k < saved_promote_cnt &&
						    48u + 48u + (size_t)(k + 1) * 32u <= rsp_len; k++)
						put_unaligned_le64(saved_promote_pa[k],
								   b + 48u + (size_t)k * 32u);
				} else if (saved_def_icmd == 0x2080012du && saved_def_init_pa &&
					   rsp_len >= 48u + 32u) {
					put_unaligned_le64(saved_def_init_pa, b + 24);
				}
			}
		}
		if ((cmd == 0xa06f0103u || cmd == 0xa06f0104u || cmd == 0xa06c0107u) &&
		    rsp_len >= 16 && get_unaligned_le32(m->rpc_rsp_buf + 12) == 0) {
			mutex_lock(&m->chan_lock);
			mdev_query_all_unbound_tokens(m);
			mutex_unlock(&m->chan_lock);
		}
		if ((cmd == 0xc36f0108u || cmd == 0xc36f0301u) && rsp_len >= 28 &&
		    get_unaligned_le32(m->rpc_rsp_buf + 12) == 0) {
			u32 host_tok = get_unaligned_le32(m->rpc_rsp_buf + 24);
			u32 guest_tok = host_tok;
			u32 k;
			bool found = false;

			mutex_lock(&m->chan_lock);
			for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
				if (m->chans[k].active && m->chans[k].hc == hc && m->chans[k].ho == ho) {
					int irc;
					found = true;
					if (m->chans[k].flags & 0x200000u) {
						u32 gchid = (((m->chans[k].flags >> 12) & 0x1ffu) * 8u) +
							    ((m->chans[k].flags >> 8) & 7u);
						guest_tok = (host_tok & 0xffff0000u) | (gchid & 0xffffu);
					}
					mutex_lock(&m->map_lock);
					if (m->chans[k].guest_token)
						(void)vgpu_tokenmap_remove(m->tmap, m->vm_id,
									   m->generation,
									   m->chans[k].guest_token);
					irc = vgpu_tokenmap_insert(m->tmap, m->vm_id, m->generation,
								   guest_tok, host_tok);
					mutex_unlock(&m->map_lock);
					if (irc == VGPU_OK) {
						m->chans[k].guest_token = guest_tok;
						m->chans[k].work_token = host_tok;
					}
					break;
				}
			}
			mutex_unlock(&m->chan_lock);
			if (found && guest_tok != host_tok)
				put_unaligned_le32(guest_tok, m->rpc_rsp_buf + 24);
			if (!found)
				pr_warn("vgpu_rs[vm%u]: work_submit_token(0x%x) for untracked ho=0x%x ignored\n",
					m->vm_id, cmd, ho);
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
		if ((hc && (!r_hc || mdev_is_internal_handle(d, hc))) ||
		    (hp && (!r_hp || mdev_is_internal_handle(d, hp))) ||
		    (hcs && (!r_hcs || mdev_is_internal_handle(d, hcs)))) {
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
			pr_warn("vgpu_rs[vm%u]: RPC fn=%u host_rpc rc=%d\n",
				m->vm_id, fn, rc);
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
		if ((hr && (!host_hr || mdev_is_internal_handle(d, hr))) ||
		    (hp && (!host_hp || mdev_is_internal_handle(d, hp))) ||
		    (ho && (!host_ho || mdev_is_internal_handle(d, ho)))) {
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
			pr_warn("vgpu_rs[vm%u]: RPC fn=%u host_rpc rc=%d\n",
				m->vm_id, fn, rc);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (hr == ho) {
			u32 k;
			mutex_lock(&m->map_lock);
			vgpu_handlemap_remove(m->hmap, m->vm_id, m->generation, hr, NULL);
			mutex_unlock(&m->map_lock);
			for (k = 0; k < ARRAY_SIZE(m->root_clients); k++) {
				if (m->root_clients[k] == host_hr)
					m->root_clients[k] = 0;
			}
			mutex_lock(&m->chan_lock);
			for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
				if (m->chans[k].active && m->chans[k].hc == hr) {
					unsigned long pflags;
					mutex_lock(&m->map_lock);
					if (m->chans[k].guest_token)
						vgpu_tokenmap_remove(m->tmap, m->vm_id, m->generation,
								     m->chans[k].guest_token);
					if (m->chans[k].work_token)
						vgpu_tokenmap_remove_by_host(m->tmap, m->chans[k].work_token);
					mutex_unlock(&m->map_lock);
					spin_lock_irqsave(&m->pdb_lock, pflags);
					m->chans[k].active = false;
					m->chans[k].inst_base = 0;
					spin_unlock_irqrestore(&m->pdb_lock, pflags);
				}
			}
			for (k = 0; k < ARRAY_SIZE(m->tsgs); k++) {
				if (m->tsgs[k].active && m->tsgs[k].hc == hr)
					m->tsgs[k].active = false;
			}
			for (k = 0; k < ARRAY_SIZE(m->set_pd3); k++) {
				if (m->set_pd3[k].active && m->set_pd3[k].hc == hr)
					m->set_pd3[k].active = false;
			}
			mutex_unlock(&m->chan_lock);
		} else {
			u32 k;
			mutex_lock(&m->chan_lock);
			for (k = 0; k < ARRAY_SIZE(m->tsgs); k++) {
				if (m->tsgs[k].active && m->tsgs[k].hc == hr &&
				    (m->tsgs[k].ho == ho || m->tsgs[k].hp == ho))
					m->tsgs[k].active = false;
			}
			for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
				struct vgpu_guest_chan *ch = &m->chans[k];
				if (ch->active && ch->hc == hr &&
				    (ch->ho == ho || ch->hp == ho || (ch->h_dev && ch->h_dev == ho))) {
					unsigned long pflags;
					mutex_lock(&m->map_lock);
					if (ch->guest_token)
						vgpu_tokenmap_remove(m->tmap, m->vm_id, m->generation,
								     ch->guest_token);
					if (ch->work_token)
						vgpu_tokenmap_remove_by_host(m->tmap, ch->work_token);
					mutex_unlock(&m->map_lock);
					spin_lock_irqsave(&m->pdb_lock, pflags);
					ch->active = false;
					ch->inst_base = 0;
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
		if (!gpa || (hc && (!r_hc || mdev_is_internal_handle(d, hc))) ||
		    (hd && (!r_hd || mdev_is_internal_handle(d, hd)))) {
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
		mutex_lock(&m->chan_lock);
		m->pt_any_changed = false;
		if (mdev_mirror_pd3_root(m, gpa, pdb_sys, &mirror_dma, &vid_cnt, &sys_cnt)) {
			mutex_unlock(&m->chan_lock);
			pr_warn("vgpu_rs[vm%u]: SET_PAGE_DIR mirror failed gpa=0x%llx sys=%d\n",
				m->vm_id, gpa, pdb_sys);
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		if (m->pt_any_changed)
			(void)mdev_flush_phys_mmu(d);
		mutex_unlock(&m->chan_lock);
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(r_hc, tx + 0);
		put_unaligned_le32(r_hd, tx + 4);
		put_unaligned_le64(mirror_dma, tx + 16);
		put_unaligned_le32((pflags & ~3u) | 1u, tx + 28); /* SYS_COH */
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			pr_warn("vgpu_rs[vm%u]: RPC fn=%u host_rpc rc=%d\n",
				m->vm_id, fn, rc);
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
			atomic_set(&m->pt_vram_dirty, 1);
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
		if ((hc && (!r_hc || mdev_is_internal_handle(d, hc))) ||
		    (hd && (!r_hd || mdev_is_internal_handle(d, hd)))) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
		memcpy(tx, payload, payload_len);
		put_unaligned_le32(r_hc, tx + 0);
		put_unaligned_le32(r_hd, tx + 4);
		rc = vgpu_rs_host_raw_rpc(d, fn, tx, payload_len, &rpc_res,
					  m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u, &rsp_len);
		if (rc != VGPU_OK) {
			pr_warn("vgpu_rs[vm%u]: RPC fn=%u host_rpc rc=%d\n",
				m->vm_id, fn, rc);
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
				pr_err_ratelimited("vgpu_rs[vm%u]: bad guest cmd elem_count=%u pending=%u at slot=%u\n",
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
				if (ps <= (4u << 20) && 24u + (size_t)ps > expected_pl)
					expected_pl = 24u + (size_t)ps;
			}
			if (fn == RPC_FN_CONTINUATION) {
				if (m->split_rem > 0) {
					if (payload_len >= m->split_rem || elem_count < 16u) {
						size_t first_len = min_t(size_t, m->split_first_len,
									 VGPU_RX_BUF_SIZE - GSPRM_RECORD_PAYLOAD_OFF);
						size_t rem = (m->split_first_len + m->split_exp_rem) - first_len;
						u32 seq = m->split_seq;
						m->split_rem = 0;
						/* Bidirectional >64K RPCs require the full multi-record
						 * reply sequence (first record + CONTINUATION_RECORDs)
						 * so rpcRecvPoll completes immediately with NV_ERR_NOT_SUPPORTED.
						 * Guard against DoS / stuck loops (Astra H5). */
						if (first_len > 0) {
							memset(m->rpc_rsp_buf, 0, first_len);
							memcpy(m->rpc_rsp_buf, m->split_hdr,
							       min_t(size_t, 24u, first_len));
							if (guest_post_status_record(m, m->split_fn, 0u, seq,
										     m->rpc_rsp_buf, first_len) == 0) {
								while (rem > 0 && !kthread_should_stop()) {
									size_t chunk = min_t(size_t, rem, first_len);
									seq++;
									memset(m->rpc_rsp_buf, 0, chunk);
									if (guest_post_status_record(m, RPC_FN_CONTINUATION, 0u,
												     seq, m->rpc_rsp_buf, chunk) != 0)
										break;
									rem -= chunk;
								}
							}
						}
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
				m->split_first_len = payload_len;
				m->split_exp_rem = expected_pl - payload_len;
				memset(m->split_hdr, 0, sizeof(m->split_hdr));
				memcpy(m->split_hdr, m->rpc_req_buf + GSPRM_RECORD_PAYLOAD_OFF,
				       min_t(size_t, payload_len, 24u));
				if (fn == RPC_FN_GSP_RM_CONTROL) {
					put_unaligned_le32(0x56u, m->split_hdr + 12); /* NV_ERR_NOT_SUPPORTED */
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

static DEFINE_SPINLOCK(g_nonstall_lock);
static struct vgpu_rs_mdev *g_active_mdevs[32];

static void mdev_poll_phys_nonstall_irqs(struct vgpu_rs_dev *d)
{
	unsigned long flags;
	u32 l0, l1, i;

	if (!d || !d->bar0_lo)
		return;

	spin_lock_irqsave(&g_nonstall_lock, flags);
	l0 = vgpu_rs_phys_read32(d, 0x00b81000u);
	l1 = vgpu_rs_phys_read32(d, 0x00b81004u);
	if (l0)
		vgpu_rs_phys_write32(d, 0x00b81000u, l0);
	if (l1)
		vgpu_rs_phys_write32(d, 0x00b81004u, l1);
	if (l0 || l1) {
		for (i = 0; i < ARRAY_SIZE(g_active_mdevs); i++) {
			struct vgpu_rs_mdev *vm = g_active_mdevs[i];
			unsigned long bflags;
			int inj;

			if (!vm || vm->parent != d || !READ_ONCE(vm->queue_linked) ||
			    !vm->bar0_model || atomic_read(&vm->doorbell_seen) == 0)
				continue;
			spin_lock_irqsave(&vm->bar0_lock, bflags);
			inj = vgpu_guest_bar0_raise_nonstall(vm->bar0_model, l0, l1);
			spin_unlock_irqrestore(&vm->bar0_lock, bflags);
			if (inj == 1)
				mdev_inject_irq(vm, 0);
		}
	}
	spin_unlock_irqrestore(&g_nonstall_lock, flags);
}

static int vgpu_rs_gsp_thread(void *data)
{
	struct vgpu_rs_mdev *m = data;
	unsigned long ns_flags;

	spin_lock_irqsave(&g_nonstall_lock, ns_flags);
	if (m->vm_id < ARRAY_SIZE(g_active_mdevs))
		g_active_mdevs[m->vm_id] = m;
	spin_unlock_irqrestore(&g_nonstall_lock, ns_flags);

	pr_info("vgpu_rs[vm%u]: GSP proxy kthread started\n", m->vm_id);
	while (!kthread_should_stop()) {
		if (atomic_xchg(&m->reset_pending, 0)) {
			guest_free_all_root_clients(m);
			mdev_unpin_all(m);
			m->emul_golden_hc = 0;
			m->emul_golden_ho = 0;
			m->split_rem = 0;
			m->xp_cya1_init = false;
			atomic_set(&m->doorbell_seen, 0);
			WRITE_ONCE(m->bar1_revoked, true);
			WRITE_ONCE(m->bar1_pd3e, 0);
			WRITE_ONCE(m->bar2_pd3e, 0);
			mdev_revoke_bar1_hw(m);
			mutex_lock(&m->chan_lock);
			memset(m->tsgs, 0, sizeof(m->tsgs));
			if (m->fence_q)
				(void)vgpu_fence_queue_reset(m->fence_q);
			mutex_unlock(&m->chan_lock);
			WRITE_ONCE(m->queue_linked, false);
			kfree(m->q_ptes);
			m->q_ptes = NULL;
			m->q_pte_count = 0;
			complete_all(&m->reset_done);
		}

		if (m->pending_rmargs_gpa && atomic_read(&m->open_count) > 0) {
			u64 gpa = xchg(&m->pending_rmargs_gpa, 0);
			if (gpa) {
				if (READ_ONCE(m->queue_linked)) {
					/* Guest reloaded driver without an explicit Booter Unload;
					 * cleanly unlink old queues and free stale clients first. */
					guest_free_all_root_clients(m);
					mdev_unpin_all(m);
					WRITE_ONCE(m->queue_linked, false);
					kfree(m->q_ptes);
					m->q_ptes = NULL;
					m->q_pte_count = 0;
				}
				guest_parse_and_link_queues(m, gpa);
			}
		}

		if (READ_ONCE(m->queue_linked)) {
			guest_poll_cmd_queue(m);
			mdev_poll_phys_nonstall_irqs(m->parent);
		}

		wait_event_interruptible_timeout(
			m->gsp_wq,
			kthread_should_stop() ||
			atomic_xchg(&m->gsp_kick, 0) ||
			atomic_read(&m->reset_pending) ||
			m->pending_rmargs_gpa != 0,
			msecs_to_jiffies(1));
	}
	spin_lock_irqsave(&g_nonstall_lock, ns_flags);
	if (m->vm_id < ARRAY_SIZE(g_active_mdevs) && g_active_mdevs[m->vm_id] == m)
		g_active_mdevs[m->vm_id] = NULL;
	spin_unlock_irqrestore(&g_nonstall_lock, ns_flags);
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
	if (off == 0x0008c300u) /* NV_XP_PL_CYA_1 PCIe link config (read-only) */
		return true;
	if (off != 0x00110094u)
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
		/* Fast path: already-pinned single-page guest SYSMEM access via kmap_local_page
		 * avoids vfio_dma_rw pin/unpin overhead (~50 ns vs ~20 us). */
		if (len > 0 && ((pa & 0xfffULL) + len) <= 4096ULL) {
			u64 iova = pa & ~0xfffULL;
			u64 base2m = iova & ~0x1fffffULL;
			u32 rbkt = (u32)(((base2m >> 21) ^ (base2m >> 29)) & 255ULL);
			u32 bkt = (u32)((iova >> 12) & 1023u);
			struct vgpu_run_entry *re;
			struct vgpu_pin_entry *pe;
			struct page *hit_pg = NULL;

			mutex_lock(&m->pin_lock);
			hlist_for_each_entry(re, &m->run_ht[rbkt], hnode) {
				if (re->iova == base2m && re->npages == 512u) {
					hit_pg = re->pages[(iova - base2m) >> 12];
					break;
				}
			}
			if (!hit_pg) {
				hlist_for_each_entry(pe, &m->pin_ht[bkt], hnode) {
					if (pe->iova == iova) {
						hit_pg = pe->page;
						break;
					}
				}
			}
			if (hit_pg) {
				void *va = kmap_local_page(hit_pg);
				if (write)
					memcpy((u8 *)va + (pa & 0xfffULL), buf, len);
				else
					memcpy(buf, (u8 *)va + (pa & 0xfffULL), len);
				kunmap_local(va);
				mutex_unlock(&m->pin_lock);
				return 0;
			}
			mutex_unlock(&m->pin_lock);
		}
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
			spin_lock_irqsave(&m->pdb_lock, pflags);
			for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
				struct vgpu_guest_chan *ch = &m->chans[ci];
				u64 pdb_start;
				if (!ch->active || ch->inst_is_sys || !ch->inst_base)
					continue;
				pdb_start = ch->inst_base + 0x200u;
				if (pa < pdb_start + 8ULL && pa + len > pdb_start) {
					u64 ov_lo = max(pa, pdb_start);
					u64 ov_hi = min(pa + len, pdb_start + 8ULL);
					u8 old_pdb[8];
					memcpy(old_pdb, ch->guest_pdb, sizeof(old_pdb));
					memcpy(ch->guest_pdb + (ov_lo - pdb_start),
					       (const u8 *)buf + (ov_lo - pa),
					       (size_t)(ov_hi - ov_lo));
					/* Never allow raw guest bytes into physical inst+0x200 for any active channel (Astra T3 #6). */
					any_protected = true;
					if (memcmp(old_pdb, ch->guest_pdb, sizeof(old_pdb)) != 0) {
						ch->mirror_installed = false;
						ch->pd3_cache_gen = 0;
					}
					ch->guest_pdb_valid = true;
					atomic_set(&m->pt_vram_dirty, 1);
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
						if (!ch->active || ch->inst_is_sys || !ch->inst_base)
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
			} else {
				vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, true);
			}
			/* Mark dirty AFTER physical PRAMIN write completes so a concurrent
			 * mdev_sync_all_vas() cannot drain the dirty flag and cache stale
			 * pre-write VRAM while this thread waits on d->pramin_lock. */
			wmb();
			{
				u64 pg = pa & ~0xfffULL;
				u64 last_pg = (pa + (len ? len - 1ULL : 0ULL)) & ~0xfffULL;
				while (pg <= last_pg) {
					unsigned long bit = (unsigned long)((pg >> 12) & 0xffffULL);
					if (test_bit(bit, m->pt_page_bloom)) {
						mdev_mark_pt_page_dirty(m, pg);
						mdev_bar1_mark_dirty(m);
					}
					if (test_bit(bit, m->bar_pt_bloom)) {
						atomic_inc(&m->bar_tlb_gen);
						mdev_bar1_mark_dirty(m);
					}
					if (m->slice.size > 0x200000ULL && pg == m->slice.size - 0x200000ULL) {
						WRITE_ONCE(m->bar1_pd3e, 0);
						WRITE_ONCE(m->bar1_revoked, false);
						mdev_bar1_mark_dirty(m);
					} else if (test_bit(bit, m->bar1_pt_bloom)) {
						mdev_bar1_mark_dirty(m);
					}
					if (pg > last_pg - 0x1000ULL)
						break;
					pg += 0x1000ULL;
				}
			}
			return 0;
		} else {
			vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, false);
			spin_lock_irqsave(&m->pdb_lock, pflags);
			for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
				const struct vgpu_guest_chan *ch = &m->chans[ci];
				u64 pdb_start;
				if (!ch->active || ch->inst_is_sys ||
				    !ch->inst_base || !ch->guest_pdb_valid)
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
			     bool is_bar, u64 *out_pa, bool *out_sys)
{
	int ap2, ap1, ap0, sap, bap, lap;
	u64 pd2_pa, e2 = 0, pd1_pa, e1 = 0, pd0_pa;
	u64 dual[2] = { 0, 0 }, big, small;
	u64 va_pg = va & ~0xfffULL;
	atomic_t *gen_ptr = is_bar ? &m->bar_tlb_gen : &m->va_tlb_gen;
	unsigned long *bloom = is_bar ? m->bar_pt_bloom : m->pt_page_bloom;
	u32 gen;
	u32 tlb_idx = (u32)(((va_pg >> 12) ^ (va_pg >> 20) ^ (pd3e >> 12)) & 255ULL);
	unsigned long tflags;
	u64 res_pa_pg = 0;
	bool res_sys = false;

	if (!pd3e || (pd3e & 1ULL) || (va >> 47))
		return -ENOENT;

	/* Unified software VA->PA TLB lookup (read gen under va_tlb_lock, Astra T3 #14) */
	spin_lock_irqsave(&m->va_tlb_lock, tflags);
	gen = (u32)atomic_read(gen_ptr);
	if (m->va_tlb[tlb_idx].is_bar == is_bar &&
	    m->va_tlb[tlb_idx].gen == gen &&
	    m->va_tlb[tlb_idx].pd3e == pd3e &&
	    m->va_tlb[tlb_idx].va_pg == va_pg) {
		*out_pa = m->va_tlb[tlb_idx].pa_pg + (va & 0xfffULL);
		*out_sys = m->va_tlb[tlb_idx].is_sys;
		spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
		return 0;
	}
	spin_unlock_irqrestore(&m->va_tlb_lock, tflags);

	ap2 = gmmu_v2_pde_ap(pd3e);
	if (ap2 < 0)
		return -ENOENT;
	pd2_pa = gmmu_v2_addr4k(pd3e, ap2 != 0);
	if (ap2 == 0)
		set_bit((unsigned long)((pd2_pa >> 12) & 0xffffULL), bloom);

	if (mdev_guest_mem_rw(m, pd2_pa + ((va >> 38) & 0x1ffULL) * 8ULL,
			      ap2 != 0, &e2, 8, false))
		return -ENOENT;
	if (!e2 || (e2 & 1ULL))
		return -ENOENT;
	ap1 = gmmu_v2_pde_ap(e2);
	if (ap1 < 0)
		return -ENOENT;
	pd1_pa = gmmu_v2_addr4k(e2, ap1 != 0);
	if (ap1 == 0)
		set_bit((unsigned long)((pd1_pa >> 12) & 0xffffULL), bloom);

	if (mdev_guest_mem_rw(m, pd1_pa + ((va >> 29) & 0x1ffULL) * 8ULL,
			      ap1 != 0, &e1, 8, false))
		return -ENOENT;
	if (!e1 || (e1 & 1ULL))
		return -ENOENT;
	ap0 = gmmu_v2_pde_ap(e1);
	if (ap0 < 0)
		return -ENOENT;
	pd0_pa = gmmu_v2_addr4k(e1, ap0 != 0);
	if (ap0 == 0)
		set_bit((unsigned long)((pd0_pa >> 12) & 0xffffULL), bloom);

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

		if (pt && sap == 0)
			set_bit((unsigned long)((pt >> 12) & 0xffffULL), bloom);
		if (pt && !mdev_guest_mem_rw(m, pt + ((va >> 12) & 0x1ffULL) * 8ULL,
					     sap != 0, &pte, 8, false) && (pte & 1ULL)) {
			lap = gmmu_v2_pte_ap(pte);
			if (lap >= 0) {
				res_sys = (lap != 0);
				res_pa_pg = gmmu_v2_addr4k(pte, res_sys);
				bap = sap; /* reuse bap as leaf PT aperture: 0=VID, !=0=SYS */
				goto hit_fill;
			}
		}
	}

	/* 2. 2 MiB leaf in big half */
	if (big & 1ULL) {
		lap = gmmu_v2_pte_ap(big);
		if (lap >= 0) {
			res_sys = (lap != 0);
			res_pa_pg = gmmu_v2_addr4k(big, res_sys) + (va_pg & 0x1ff000ULL);
			bap = 0; /* leaf is inside PD0 (ap0 already checked) */
			goto hit_fill;
		}
	}

	/* 3. 64 KiB PT_BIG */
	bap = gmmu_v2_pde_ap(big);
	if (!(big & 1ULL) && bap >= 0) {
		u64 pt = gmmu_v2_big_pt_addr(big, bap != 0);
		u64 pte = 0;

		if (pt && bap == 0)
			set_bit((unsigned long)((pt >> 12) & 0xffffULL), bloom);
		if (pt && !mdev_guest_mem_rw(m, pt + ((va >> 16) & 0x1fULL) * 8ULL,
					     bap != 0, &pte, 8, false) && (pte & 1ULL)) {
			lap = gmmu_v2_pte_ap(pte);
			if (lap >= 0) {
				res_sys = (lap != 0);
				res_pa_pg = gmmu_v2_addr4k(pte, res_sys) + (va_pg & 0xf000ULL);
				goto hit_fill;
			}
		}
	}
	return -ENOENT;

hit_fill:
	/* Only cache when generation did not advance and ALL PT levels (including leaf PT) are VID. */
	if ((u32)atomic_read(gen_ptr) == gen && ap2 == 0 && ap1 == 0 && ap0 == 0 && bap == 0) {
		spin_lock_irqsave(&m->va_tlb_lock, tflags);
		m->va_tlb[tlb_idx].pd3e = pd3e;
		m->va_tlb[tlb_idx].va_pg = va_pg;
		m->va_tlb[tlb_idx].pa_pg = res_pa_pg;
		m->va_tlb[tlb_idx].is_sys = res_sys;
		m->va_tlb[tlb_idx].is_bar = is_bar;
		m->va_tlb[tlb_idx].gen = gen;
		spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
	}
	*out_sys = res_sys;
	*out_pa = res_pa_pg + (va & 0xfffULL);
	return 0;
}

static void mdev_pramin_rw(struct vgpu_rs_mdev *m, u32 pramin_off,
			   void *buf, size_t count, bool write)
{
	unsigned long flags;
	u32 win, target;
	u64 pa;
	u64 t0 = ktime_get_ns();

	spin_lock_irqsave(&m->bar0_lock, flags);
	win = vgpu_guest_bar0_window(m->bar0_model);
	spin_unlock_irqrestore(&m->bar0_lock, flags);

	target = (win >> 24) & 3u;
	pa = ((u64)(win & 0x00ffffffu) << 16) + (u64)pramin_off;
	if (target == 0u)
		mdev_guest_mem_rw(m, pa, false, buf, count, write);
	else if (target >= 2u)
		mdev_guest_mem_rw(m, pa, true, buf, count, write);
	atomic64_inc(&m->prof_pramin_ops);
	atomic64_add(ktime_get_ns() - t0, &m->prof_pramin_ns);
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

		/* NV_FUSE_STATUS_OPT_DISPLAY (GA102 0x820c04 / legacy 0x21c04):
		 * bit 0 = 1 (DISABLE) advertises a clean displayless multi-VM GPU. */
		if (off == 0x00820c04u || off == 0x00021c04u) {
			put_unaligned_le32(0x00000001u, dst);
			return;
		}
		if (off == 0x0008c300u) {
			if (!m->xp_cya1_init) {
				m->xp_cya1 = vgpu_rs_phys_read32(d, 0x0008c300u);
				m->xp_cya1_init = true;
			}
			put_unaligned_le32(m->xp_cya1, dst);
			return;
		}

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

	if (count == 4 && off == 0x0008c300u) {
		m->xp_cya1 = get_unaligned_le32(src);
		m->xp_cya1_init = true;
		return;
	}
	if (count == 4 && off == 0x00001704u) {
		u32 bval = get_unaligned_le32(src);
		if (bval & 0x80000000u) {
			mdev_bar1_mark_dirty(m);
			mdev_sync_bar1_hw(m);
		}
	}
	if (count == 4 && (off == 0x00100cb0u || off == 0x00100cb8u)) {
		mdev_sync_bar1_hw(m);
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
			reinit_completion(&m->reset_done);
			m->pending_rmargs_gpa = 0;
			atomic_set(&m->reset_pending, 1);
			wake_up_interruptible(&m->gsp_wq);
			if (m->gsp_thread)
				(void)wait_for_completion_timeout(&m->reset_done, msecs_to_jiffies(5000));
			break;
		case VGPU_TRAP_GSP_QUEUE_KICK:
			atomic_set(&m->gsp_kick, 1);
			wake_up_interruptible(&m->gsp_wq);
			break;
		case VGPU_TRAP_MMU_INVALIDATE:
			mdev_sync_bar1_hw(m);
			mdev_mark_bar1_mapped_pts_dirty(m);
			mdev_sync_all_vas(m);
			break;
		case VGPU_TRAP_DOORBELL: {
			u32 host_tok = 0;
			int tlk_rc;
			u64 db_t0 = ktime_get_ns();

			if (mdev_bar1_needs_sync(m))
				mdev_sync_bar1_hw(m);
			mdev_mark_bar1_mapped_pts_dirty(m);
			if (mdev_sync_all_vas(m) != 0) {
				pr_err_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (MMU invalidate timeout)\n",
						   m->vm_id, act.arg_u32);
				break;
			}
			mutex_lock(&m->map_lock);
			tlk_rc = vgpu_tokenmap_lookup(m->tmap, m->vm_id, m->generation,
						      act.arg_u32, &host_tok);
			mutex_unlock(&m->map_lock);
			if (tlk_rc != VGPU_OK) {
				/* Try GSP-RM token query first; for GA102 OpenRM channels where GSP-RM
				 * returns NV_ERR_NOT_SUPPORTED (0x40), bind strictly within this VM's
				 * disjoint 128-channel bank (req_chid < 128, matching owned gchid) and
				 * valid GA102 hardware runlist IDs (0..6) only (Astra T3 #12). */
				u32 req_runlist = act.arg_u32 >> 16;
				u32 req_chid = act.arg_u32 & 0xffffu;
				u32 vm_chid_off = (m->vm_id > 1u) ? ((m->vm_id - 1u) * 128u) : 0u;

				mutex_lock(&m->chan_lock);
				mdev_query_all_unbound_tokens(m);
				if (req_runlist <= 6u) {
					u32 ci;
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						struct vgpu_guest_chan *ch = &m->chans[ci];
						bool matched_gchid = false;
						bool matched_cid = false;
						u32 gchid;
						bool rl_ok = false;
						if (!ch->active || !ch->mirror_installed || ch->runlist_locked)
							continue;
						if (ch->work_token && (ch->work_token >> 16) != 0u)
							continue;
						/* Strict per-engine hardware runlist allowlist (Astra C4):
						 * GR channels only runlist 0; async CE (LCE3/4) only 1..2;
						 * NVDEC only 3..4; NVENC only 4 or 6 (GA102 NVENC0=6); one-time lock after binding. */
						if (req_runlist == 0u)
							rl_ok = (!ch->work_token);
						else if ((req_runlist == 1u || req_runlist == 2u) &&
							 (ch->is_ce_chan || ch->is_phys_ce) && !ch->has_gr_obj)
							rl_ok = true;
						else if ((req_runlist == 3u || req_runlist == 4u) && ch->is_nvdec_chan)
							rl_ok = true;
						else if ((req_runlist == 4u || req_runlist == 6u) && ch->is_nvenc_chan)
							rl_ok = true;
						if (!rl_ok)
							continue;
						gchid = (((ch->flags >> 12) & 0x1ffu) * 8u) + ((ch->flags >> 8) & 7u);
						if ((ch->flags & 0x200000u) && req_chid < 128u && gchid == req_chid)
							matched_gchid = true;
						else if (!(ch->flags & 0x200000u) && ch->cid == req_chid)
							matched_cid = true;
						if (matched_gchid || matched_cid) {
							u32 host_chid = matched_gchid ? (req_chid + vm_chid_off) : ch->cid;
							u32 bound_host_tok = (req_runlist << 16) | (host_chid & 0xffffu);
							int irc;
							mutex_lock(&m->map_lock);
							if (ch->guest_token && ch->guest_token != act.arg_u32)
								(void)vgpu_tokenmap_remove(m->tmap, m->vm_id,
											   m->generation,
											   ch->guest_token);
							irc = vgpu_tokenmap_insert(m->tmap, m->vm_id, m->generation,
										   act.arg_u32, bound_host_tok);
							mutex_unlock(&m->map_lock);
							if (irc == VGPU_OK) {
								ch->guest_token = act.arg_u32;
								ch->work_token = bound_host_tok;
								ch->runlist_locked = true;
							}
							break;
						}
					}
				}
				mutex_unlock(&m->chan_lock);

				mutex_lock(&m->map_lock);
				tlk_rc = vgpu_tokenmap_lookup(m->tmap, m->vm_id, m->generation,
							      act.arg_u32, &host_tok);
				mutex_unlock(&m->map_lock);
			}
			if (tlk_rc == VGPU_OK) {
				/* Fail-closed: safe starts false and becomes true ONLY when a live,
				 * owned, mirrored channel matches host_tok AND GPFIFO guard passes (Astra #3, #5, T3 #2). */
				u32 ci;
				bool wait_ce = false;
				bool wait_ce_touched_pt = false;
				bool wait_ce_unapplied_pt = false;
				u32 wait_ci = 0;
				u64 wait_uaddr = 0;
				bool wait_userd_sys = false;
				u32 wait_entries = 1024u;
				u32 wait_put = 0;
				bool wait_sem_valid = false;
				u64 wait_sem_pa = 0;
				bool wait_sem_sys = false;
				u32 wait_sem_val = 0;
				bool need_pre_sync = false;
				bool ring_db = false;
				u32 pre_sync_ci = 0;
				struct vgpu_doorbell_ticket pre_ticket;
				int db_try;

				memset(&pre_ticket, 0, sizeof(pre_ticket));
				for (db_try = 0; db_try < 2; db_try++) {
					struct vgpu_ce_retry_sem rsem;

					memset(&rsem, 0, sizeof(rsem));
					mutex_lock(&m->chan_lock);
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						struct vgpu_guest_chan *ch = &m->chans[ci];
						if (ch->active && ch->work_token == host_tok) {
							bool safe = false;
							bool ce_touched_pt = false;
							bool ce_did_phys = false;
							bool ce_pre_copied = false;
							bool ce_unapplied_pt = false;
							if (!ch->mirror_installed ||
							    ch->submit.lifecycle != VGPU_CHAN_LC_ACTIVE) {
								pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (unmirrored/lifecycle=%u)\n",
										    m->vm_id, host_tok, ch->submit.lifecycle);
							} else if (ch->gp_offset) {
								u64 ce_t0 = ktime_get_ns();
								bool ce_ok;
								if (ch->ce_dirty_state)
									(void)mdev_drain_inflight_ce_pt(m);
								ce_ok = mdev_translate_ce_gpfifo(m, ch, &ce_touched_pt,
												 &ce_did_phys, &ce_pre_copied,
												 &ce_unapplied_pt,
												 db_try == 0 ? &rsem : NULL);
								atomic64_inc(&m->prof_ce_ops);
								atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);
								if (rsem.needed)
									break;
								if (!ce_ok) {
									pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (CE guard rejected)\n",
											    m->vm_id, host_tok);
								} else {
									safe = true;
								}
							} else {
								safe = true;
							}
							if (safe) {
								bool vm_quar = m->teardown_quarantined ||
									       (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm) != 0u);
								bool committed = false;

								if (ce_pre_copied) {
									/* Capture incarnation-bound ticket before dropping chan_lock;
									 * commit_doorbell runs AFTER mdev_sync_all_vas confirms flush. */
									pre_ticket.incarnation = ch->submit.incarnation;
									pre_ticket.seq = ++m->submit_seq;
									pre_ticket.required_mirror_epoch = m->mirror_epoch;
									pre_ticket.pre_sync_ok = 0u;
									pre_ticket.vm_quarantined = vm_quar ? 1u : 0u;
									pre_sync_ci = ci;
									need_pre_sync = true;
									ring_db = true;
									committed = true;
								} else {
									struct vgpu_doorbell_ticket tk;
									tk.incarnation = ch->submit.incarnation;
									tk.seq = ++m->submit_seq;
									tk.required_mirror_epoch = m->mirror_epoch;
									tk.pre_sync_ok = 1u;
									tk.vm_quarantined = vm_quar ? 1u : 0u;
									if (vgpu_chan_submit_commit_doorbell(&ch->submit, &tk) == 1u) {
										atomic_set(&m->doorbell_seen, 1);
										vgpu_rs_phys_write32(d, 0x00bb0090u, host_tok);
										committed = true;
									} else {
										pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (Verus submit_commit rejected)\n",
												    m->vm_id, host_tok);
									}
								}
								if (committed && (ce_touched_pt || ce_did_phys)) {
									ch->ce_dirty_put = ch->last_gp_put;
									/* Leave ce_dirty_state=0 until doorbell is actually rung (Astra T3 #8). */
									if (!need_pre_sync)
										ch->ce_dirty_state = 1u;
									if (ce_touched_pt)
										atomic_set(&m->pt_vram_dirty, 1);
									wait_ce = true;
									wait_ce_touched_pt = ce_touched_pt;
									wait_ce_unapplied_pt = ce_unapplied_pt || (ce_touched_pt && !ce_pre_copied);
									wait_ci = ci;
									wait_uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
									wait_userd_sys = ch->userd_is_sys;
									wait_entries = ch->gp_entries ? ch->gp_entries : 1024u;
									wait_put = ch->last_gp_put;
									if (ch->ce_sem_valid && ch->ce_sem_va &&
									    !mdev_chan_gmmu_walk(m, ch, ch->ce_sem_va,
												 &wait_sem_pa, &wait_sem_sys)) {
										wait_sem_valid = true;
										wait_sem_val = ch->ce_sem_val;
									}
								}
							}
							break;
						}
					}
					mutex_unlock(&m->chan_lock);

					if (rsem.needed) {
						u32 rtry, rmax = rsem.is_va_miss ? 1500u : 30u;
						u32 mi;
						for (rtry = 0; rtry < rmax && !fatal_signal_pending(current); rtry++) {
							u32 sv = 0;
							if (!mdev_guest_mem_rw(m, rsem.pa, rsem.is_sys, &sv, 4, false) &&
							    (s32)(sv - rsem.val) >= 0)
								break;
							usleep_range(300, 600);
						}
						if (rsem.miss_va_cnt > 0u) {
							mutex_lock(&m->chan_lock);
							for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
								struct vgpu_guest_chan *ch = &m->chans[ci];
								if (ch->active && ch->work_token == host_tok) {
									for (mi = 0; mi < rsem.miss_va_cnt; mi++)
										mdev_mark_va_path_dirty(m, ch, rsem.miss_vas[mi]);
									break;
								}
							}
							mutex_unlock(&m->chan_lock);
							(void)mdev_sync_all_vas(m);
						}
						continue;
					}
					break;
				}

				if (need_pre_sync) {
					int pre_rc = mdev_sync_all_vas(m);
					bool pre_committed = false;

					mutex_lock(&m->chan_lock);
					if (ring_db && pre_sync_ci < ARRAY_SIZE(m->chans)) {
						struct vgpu_guest_chan *pch = &m->chans[pre_sync_ci];
						bool vm_quar = m->teardown_quarantined ||
							       (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm) != 0u);
						pre_ticket.required_mirror_epoch = m->mirror_epoch;
						pre_ticket.pre_sync_ok = (pre_rc == 0) ? 1u : 0u;
						pre_ticket.vm_quarantined = vm_quar ? 1u : 0u;
						if (pch->active && pch->work_token == host_tok &&
						    vgpu_chan_submit_commit_doorbell(&pch->submit, &pre_ticket) == 1u) {
							if (wait_ce && wait_ci == pre_sync_ci &&
							    pch->ce_dirty_put == wait_put)
								pch->ce_dirty_state = 1u;
							atomic_set(&m->doorbell_seen, 1);
							vgpu_rs_phys_write32(d, 0x00bb0090u, host_tok);
							pre_committed = true;
						} else {
							pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED deferred DOORBELL tok=0x%x (pre_rc=%d inc=%llu/%llu lc=%u)\n",
									    m->vm_id, host_tok, pre_rc,
									    pre_ticket.incarnation, pch->submit.incarnation,
									    pch->submit.lifecycle);
							wait_ce = false;
						}
					} else {
						wait_ce = false;
					}
					mutex_unlock(&m->chan_lock);
					(void)pre_committed;
				}

				if (wait_ce) {
					bool gp_done = (wait_uaddr == 0ULL);
					bool sem_done = !wait_sem_valid;
					u32 tries;
					u32 max_tries = wait_ce_unapplied_pt ? 2500u : 500u;

					for (tries = 0; tries < max_tries && (!gp_done || !sem_done); tries++) {
						if (!gp_done) {
							u32 gp_get = 0;
							if (!mdev_guest_mem_rw(m, wait_uaddr + 0x88u, wait_userd_sys, &gp_get, 4, false)) {
								u32 ahead = (gp_get + wait_entries - wait_put) % wait_entries;
								if (ahead < wait_entries / 2u)
									gp_done = true;
							}
						}
						if (!sem_done) {
							u32 sv = 0;
							if (!mdev_guest_mem_rw(m, wait_sem_pa, wait_sem_sys, &sv, 4, false)) {
								if ((s32)(sv - wait_sem_val) >= 0)
									sem_done = true;
							}
						}
						if (gp_done && sem_done)
							break;
						if (gp_done && !wait_ce_unapplied_pt && tries >= 400u)
							break;
						if (tries < 250u)
							udelay(2);
						else
							usleep_range(50, 100);
					}
					{
						u32 j;
						bool fully_done = (gp_done && sem_done);
						/* Wait for async CE DMA writes to flush to VRAM when no WFI semaphore
						 * verified completion (prevents premature PRAMIN readback of stale zero PTEs). */
						if (fully_done && (!wait_sem_valid || tries <= 2u))
							usleep_range(800, 1200);
						mutex_lock(&m->chan_lock);
						if (m->chans[wait_ci].active &&
						    m->chans[wait_ci].work_token == host_tok &&
						    m->chans[wait_ci].ce_dirty_put == wait_put) {
							struct vgpu_guest_chan *ch = &m->chans[wait_ci];
							if (wait_ce_unapplied_pt || !fully_done) {
								if (ch->ce_dirty_full) {
									mdev_mark_pt_full_resync(m);
								} else {
									for (j = 0; j < ch->ce_dirty_cnt; j++)
										mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
								}
								if (!fully_done) {
									mdev_push_pending_fence(m, wait_ci,
												ch->submit.incarnation,
												wait_uaddr, wait_userd_sys,
												wait_entries, wait_put,
												wait_sem_valid, wait_sem_pa,
												wait_sem_sys, wait_sem_val,
												ch->ce_dirty_full,
												ch->ce_dirty_pages, ch->ce_dirty_cnt);
								}
							}
							if (ch->ce_dirty_bar) {
								atomic_inc(&m->bar_tlb_gen);
								mdev_bar1_mark_dirty(m);
							}
							ch->ce_dirty_state = 0u;
							ch->ce_sem_valid = false;
							ch->ce_dirty_bar = false;
							ch->ce_dirty_full = false;
							ch->ce_dirty_cnt = 0u;
						}
						mutex_unlock(&m->chan_lock);
						if (wait_ce_unapplied_pt || !fully_done)
							(void)mdev_sync_all_vas(m);
					}
				}
			} else {
				static u32 unmap_dump = 0;
				pr_info_ratelimited("vgpu_rs[vm%u]: DOORBELL off=0x%x tok=0x%x (unmapped — blocked)\n",
						    m->vm_id, off, act.arg_u32);
				if (unmap_dump++ == 0u) {
					u32 ci;
					mutex_lock(&m->chan_lock);
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						const struct vgpu_guest_chan *c = &m->chans[ci];
						if (!c->active)
							continue;
						pr_info("vgpu_rs[vm%u]: CHAN[%u] ho=0x%x cid=%u flags=0x%x gtok=0x%x htok=0x%x mir=%d\n",
							m->vm_id, ci, c->ho, c->cid, c->flags,
							c->guest_token, c->work_token, c->mirror_installed);
					}
					mutex_unlock(&m->chan_lock);
				}
			}
			atomic64_inc(&m->prof_db_ops);
			atomic64_add(ktime_get_ns() - db_t0, &m->prof_db_ns);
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
	kvfree(m->hmap);
	m->hmap = NULL;
	kvfree(m->tmap);
	m->tmap = NULL;
	kvfree(m->rel_fsm);
	m->rel_fsm = NULL;
	kvfree(m->fence_q);
	m->fence_q = NULL;
	kvfree(m->rpc_req_buf);
	kvfree(m->rpc_tx_host_buf);
	kvfree(m->rpc_rsp_buf);
	kvfree(m->rpc_frame_buf);
	kfree(m->q_ptes);
}

static int vgpu_vfio_open(struct vfio_device *vdev)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);

	if (m->teardown_quarantined ||
	    (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm) != 0u))
		return -EIO;

	if (atomic_inc_return(&m->open_count) == 1) {
		unsigned long flags;

		if (m->rel_fsm)
			(void)vgpu_release_init(m->rel_fsm, m->vm_id, m->generation,
						m->slice.base, m->slice.size);
		if (m->fence_q)
			(void)vgpu_fence_queue_reset(m->fence_q);
		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_reset(m->bar0_model);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
		WRITE_ONCE(m->queue_linked, false);
		m->pending_rmargs_gpa = 0;
		m->emul_golden_hc = 0;
		m->emul_golden_ho = 0;
		m->split_rem = 0;
		m->xp_cya1_init = false;
		atomic_set(&m->doorbell_seen, 0);
		atomic_set(&m->reset_pending, 0);
		WRITE_ONCE(m->bar1_revoked, false);
		WRITE_ONCE(m->bar1_pd3e, 0);
		WRITE_ONCE(m->bar2_pd3e, 0);
		spin_lock_irqsave(&m->bar1_sync_lock, flags);
		(void)vgpu_bar1_sync_init(&m->bar1_sync);
		(void)vgpu_bar1_sync_mark_dirty(&m->bar1_sync);
		spin_unlock_irqrestore(&m->bar1_sync_lock, flags);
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
		bool freed_ok;
		if (m->gsp_thread) {
			kthread_stop(m->gsp_thread);
			m->gsp_thread = NULL;
		}
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CLOSE_ADMISSION, 1u);
		freed_ok = guest_free_all_root_clients(m);
		if (m->rel_fsm) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_PREEMPT,
						freed_ok ? 1u : 0u);
			if (!freed_ok)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			if (vgpu_release_is_quarantined(m->rel_fsm) != 0u)
				m->teardown_quarantined = true;
		}
		mdev_unpin_all(m);
		mdev_clear_irqs(m);
		WRITE_ONCE(m->queue_linked, false);
		atomic_set(&m->doorbell_seen, 0);
		m->pending_rmargs_gpa = 0;
		kfree(m->q_ptes);
		m->q_ptes = NULL;
		m->q_pte_count = 0;
		pr_info("vgpu_rs[vm%u]: PROF bar1=%lld(%lldms) bar3=%lld(%lldms) pramin=%lld(%lldms) db=%lld(%lldms) vas_fast=%lld vas_slow=%lld(%lldms full=%lld) ce=%lld(%lldms) mmu=%lld(%lldms) lg_sys=%lld/%lld\n",
			m->vm_id,
			atomic64_read(&m->prof_bar1_ops), atomic64_read(&m->prof_bar1_ns) / 1000000LL,
			atomic64_read(&m->prof_bar3_ops), atomic64_read(&m->prof_bar3_ns) / 1000000LL,
			atomic64_read(&m->prof_pramin_ops), atomic64_read(&m->prof_pramin_ns) / 1000000LL,
			atomic64_read(&m->prof_db_ops), atomic64_read(&m->prof_db_ns) / 1000000LL,
			atomic64_read(&m->prof_vas_fast),
			atomic64_read(&m->prof_vas_slow), atomic64_read(&m->prof_vas_slow_ns) / 1000000LL,
			atomic64_read(&m->prof_full_resync),
			atomic64_read(&m->prof_ce_ops), atomic64_read(&m->prof_ce_ns) / 1000000LL,
			atomic64_read(&m->prof_mmu_ops), atomic64_read(&m->prof_mmu_ns) / 1000000LL,
			atomic64_read(&m->prof_large_sys_ok), atomic64_read(&m->prof_large_sys_fallback));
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

	if (pd3e)
		return pd3e;
	/* 1. Direct read from guest bar1PdeBase (slice.size - 2 MiB) reported in GET_GSP_STATIC_INFO!
	 * Both Linux nvidia.ko and Windows nvlddmkm.sys write BAR1 PD3[0] directly here via kbusPatchBar1Pdb. */
	if (m->slice.size > 0x200000ULL) {
		u64 b1_base = m->slice.size - 0x200000ULL;
		u64 cand = 0;
		if (!mdev_guest_mem_rw(m, b1_base, false, &cand, 8, false) &&
		    !(cand & 1ULL) && gmmu_v2_pde_ap(cand) >= 0) {
			WRITE_ONCE(m->bar1_pd3e, cand);
			pr_info("vgpu_rs[vm%u]: latched BAR1 pd3e=0x%llx from bar1PdeBase=0x%llx\n",
				m->vm_id, cand, b1_base);
			return cand;
		}
	}
	if (!b2)
		return 0;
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
		u64 pte = 0, cand_pd2, e1 = 0, pd1, e0 = 0, pd0, pd0_0[2] = { 0, 0 }, pd0_last[2] = { 0, 0 };
		u64 last_idx = 127ULL;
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
		if (mdev_guest_mem_rw(m, pd0 + last_idx * 16ULL, false, pd0_last, 16, false))
			continue;
		if (!(pd0_0[0] & 1ULL) && gmmu_v2_pde_ap(pd0_0[0]) == 0 &&
		    !(pd0_last[1] & 1ULL) && gmmu_v2_pde_ap(pd0_last[1]) == 0) {
			pd3e = ((cand_pd2 >> 4) & 0x0000000fffffff00ULL) | 0x2ULL;
			WRITE_ONCE(m->bar1_pd3e, pd3e);
			pr_info("vgpu_rs[vm%u]: discovered BAR1 pd3e=0x%llx (PD2=0x%llx -> PD1=0x%llx -> PD0=0x%llx)\n",
				m->vm_id, pd3e, cand_pd2, pd1, pd0);
			return pd3e;
		}
	}
	return 0;
}

/* Phase C: Partitioned physical BAR1 hardware aperture (single Verus-proved layout source):
 * - Native PF ReBAR mode (4 GiB / 8 GiB): Multi-PD0 layout via PD1[1..12],
 *   providing up to 24 x 256 MiB full-BAR1 EPT slots in [512 MiB..6.5 GiB)
 *   while leaving GSP-RM's PD1[0] ([0..512 MiB)) 100% untouched.
 * - Legacy 256 MiB fallback: 3 x 64 MiB EPT slots inside GSP-RM PD0[32..127]. */
static void vgpu_hw_bar1_fini(struct vgpu_rs_dev *d)
{
	if (!d)
		return;
	if (d->bar1_hw_ready) {
		if (d->bar1_rebar_mode && d->bar1_vram_pd1_pa && d->bar1_pd1_count) {
			u64 zeros[VGPU_MDEV_BAR1_REBAR_MAX_PD1];
			u32 cnt = min_t(u32, d->bar1_pd1_count, VGPU_MDEV_BAR1_REBAR_MAX_PD1);
			memset(zeros, 0, sizeof(zeros));
			(void)vgpu_rs_phys_vram_rw(d,
						   d->bar1_vram_pd1_pa +
						   (u64)VGPU_MDEV_BAR1_REBAR_PD1_BASE * 8ULL,
						   zeros, (size_t)cnt * 8u, true);
			(void)mdev_flush_phys_mmu(d);
			pr_info("vgpu_rs: cleared BAR1 PD1[1..%u] cleanly on unload\n", cnt);
		} else if (d->bar1_vram_pd0_pa) {
			u8 zeros[32u * 16u];
			u32 s;
			memset(zeros, 0, sizeof(zeros));
			for (s = VGPU_MDEV_BAR1_LEGACY_BASE_SLOT; s < 128u; s += 32u) {
				u32 n = min_t(u32, 32u, 128u - s);
				(void)vgpu_rs_phys_vram_rw(d, d->bar1_vram_pd0_pa + (u64)s * 16ULL,
							   zeros, (size_t)n * 16u, true);
			}
			(void)mdev_flush_phys_mmu(d);
		}
	}
	d->bar1_hw_ready = false;
	d->bar1_rebar_mode = false;
	d->bar1_vram_pd1_pa = 0;
	d->bar1_vram_pd0_pa = 0;
	d->bar1_pd1_count = 0;
	d->bar1_max_slots = 0;
	d->bar1_pd0_slots = 0;
	d->bar1_mmap_size = 0;
}

static bool vgpu_hw_bar1_selftest_slot(struct vgpu_rs_dev *d, u64 pd0_entry_pa,
				       u64 bar1_va_off, u64 test_vram_pa,
				       u64 test_vram_pt_pa, bool full_3level)
{
	void __iomem *test_map = NULL;
	u64 leaf2m = ((test_vram_pa >> 4) & 0x000fffffffffff00ULL) | 0x09ULL;
	u64 zero64 = 0ULL;
	u32 test_init = 0xc0ffee42u, got2m = 0, back2m = 0, got4k = 0, back4k = 0, zero32 = 0;

	/* 1. 2 MiB VID_MEM leaf */
	(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &test_init, 4, true);
	(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa, &leaf2m, 8, true);
	(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa + 8ULL, &zero64, 8, true);
	(void)mdev_flush_phys_mmu(d);

	test_map = ioremap_wc(d->bar1_phys_base + bar1_va_off, 4096);
	if (test_map) {
		got2m = readl(test_map);
		if (got2m == 0xc0ffee42u) {
			writel(0x12345678u, test_map);
			mb();
			(void)readl(test_map);
			rmb();
			(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &back2m, 4, false);
		}
		iounmap(test_map);
		test_map = NULL;
	}
	(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa, &zero64, 8, true);
	(void)mdev_flush_phys_mmu(d);

	if (got2m != 0xc0ffee42u || back2m != 0x12345678u) {
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &zero32, 4, true);
		return false;
	}
	if (!full_3level) {
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &zero32, 4, true);
		return true;
	}

	/* 2. 4 KiB VID_MEM PT_SMALL + 3. 64 KiB VID_MEM PT_BIG */
	{
		u64 pde_sml = ((test_vram_pt_pa >> 4) & 0x000fffffffffff00ULL) | 0x02ULL;
		u64 pde_big = ((test_vram_pt_pa >> 4) & 0x000ffffffffffff0ULL) | 0x02ULL;
		u64 pte0 = ((test_vram_pa >> 4) & 0x000fffffffffff00ULL) | 0x09ULL;
		u32 got64k = 0, back64k = 0;

		test_init = 0xfeedfaceu;
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &test_init, 4, true);
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pt_pa, &pte0, 8, true);
		(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa, &zero64, 8, true);
		(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa + 8ULL, &pde_sml, 8, true);
		(void)mdev_flush_phys_mmu(d);

		test_map = ioremap_wc(d->bar1_phys_base + bar1_va_off, 4096);
		if (test_map) {
			got4k = readl(test_map);
			if (got4k == 0xfeedfaceu) {
				writel(0x87654321u, test_map);
				mb();
				(void)readl(test_map);
				rmb();
				(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &back4k, 4, false);
			}
			iounmap(test_map);
			test_map = NULL;
		}
		(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa + 8ULL, &zero64, 8, true);
		(void)mdev_flush_phys_mmu(d);

		test_init = 0xcafebabeu;
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &test_init, 4, true);
		(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa, &pde_big, 8, true);
		(void)mdev_flush_phys_mmu(d);
		test_map = ioremap_wc(d->bar1_phys_base + bar1_va_off, 4096);
		if (test_map) {
			got64k = readl(test_map);
			if (got64k == 0xcafebabeu) {
				writel(0x13572468u, test_map);
				mb();
				(void)readl(test_map);
				rmb();
				(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &back64k, 4, false);
			}
			iounmap(test_map);
		}
		(void)vgpu_rs_phys_vram_rw(d, pd0_entry_pa, &zero64, 8, true);
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pt_pa, &zero64, 8, true);
		(void)mdev_flush_phys_mmu(d);
		(void)vgpu_rs_phys_vram_rw(d, test_vram_pa, &zero32, 4, true);

		if (got64k != 0xcafebabeu || back64k != 0x13572468u) {
			pr_warn("vgpu_rs: BAR1 64K PT_BIG self-test FAILED @ 0x%llx (got=0x%08x back=0x%08x)\n",
				bar1_va_off, got64k, back64k);
			return false;
		}
	}
	return got4k == 0xfeedfaceu && back4k == 0x87654321u;
}

static void vgpu_hw_bar1_init(struct vgpu_rs_dev *d)
{
	u64 bar1_pde_pa = d->static_info.bar1_pde_base;
	u64 orig_pd3e = 0, orig_pd2e0 = 0, orig_pd1_pa = 0, orig_pd1e0 = 0, orig_pd0_pa = 0;
	struct vgpu_bar1_layout lay;

	d->bar1_hw_ready = false;
	d->bar1_rebar_mode = false;
	d->bar1_vram_pd1_pa = 0;
	d->bar1_vram_pd0_pa = 0;
	d->bar1_pd1_count = 0;
	d->bar1_max_slots = 0;
	d->bar1_pd0_slots = 0;
	d->bar1_mmap_size = 0;
	memset(&d->bar1_layout, 0, sizeof(d->bar1_layout));
	d->bar1_phys_base = pci_resource_start(d->pdev, 1);
	d->bar1_phys_len = pci_resource_len(d->pdev, 1);
	if (!d->bar1_phys_base || d->bar1_phys_len < (256ULL << 20) ||
	    !bar1_pde_pa || !d->bar1_vram_pt_pool ||
	    (d->bar1_vram_pt_pool & 0x1fffffULL) != 0ULL) {
		pr_info("vgpu_rs: physical BAR1 unavailable (%pa len=0x%llx pde=0x%llx pool=0x%llx) — using trapped BAR1\n",
			&d->bar1_phys_base, (u64)d->bar1_phys_len, bar1_pde_pa, d->bar1_vram_pt_pool);
		return;
	}

	/* Walk GSP-RM's live bar1_pde (PD3 -> PD2 -> PD1 -> PD0[0]). */
	(void)vgpu_rs_phys_vram_rw(d, bar1_pde_pa, &orig_pd3e, 8, false);
	if ((orig_pd3e & 7ULL) == 2ULL) {
		u64 p2 = ((orig_pd3e >> 8) & 0x01ffffffULL) << 12;
		(void)vgpu_rs_phys_vram_rw(d, p2, &orig_pd2e0, 8, false);
		if ((orig_pd2e0 & 7ULL) == 2ULL) {
			orig_pd1_pa = ((orig_pd2e0 >> 8) & 0x01ffffffULL) << 12;
			(void)vgpu_rs_phys_vram_rw(d, orig_pd1_pa, &orig_pd1e0, 8, false);
			if ((orig_pd1e0 & 7ULL) == 2ULL)
				orig_pd0_pa = ((orig_pd1e0 >> 8) & 0x01ffffffULL) << 12;
		}
	}
	if (!orig_pd1_pa || !orig_pd0_pa) {
		pr_warn("vgpu_rs: BAR1 VRAM PD1/PD0 not found (orig_pd3=0x%llx) — using trapped BAR1\n",
			orig_pd3e);
		return;
	}

	/* Path A: Native PF ReBAR Multi-PD0 mode via Verus-proved vgpu_bar1_layout_v1. */
	if (vgpu_bar1_layout_v1(d->bar1_phys_len, d->bar1_vram_pt_pool_size,
				VGPU_BAR1_MODE_CAP_FULL, &lay) == VGPU_OK &&
	    lay.rebar_mode != 0u && lay.pd1_count > 0u && lay.max_slots > 0u) {
		u32 avail_pd1 = (u32)((d->bar1_phys_len - lay.gsp_reserved_bytes) >> 29);
		u32 check_pd1 = min_t(u32, avail_pd1, 15u);
		u32 pd1_cnt = min_t(u32, lay.pd1_count, VGPU_MDEV_BAR1_REBAR_MAX_PD1);
		u64 chk_pd1[15];
		u64 new_pd1[VGPU_MDEV_BAR1_REBAR_MAX_PD1];
		u64 pd0_pool_pa = d->bar1_vram_pt_pool + lay.pd0_pool_off;
		u64 test_vram_pa = d->bar1_vram_pt_pool + lay.scratch_off;
		u64 test_vram_pt_pa = test_vram_pa + 0x100000ULL;
		struct vgpu_bar1_slot first_slot, last_slot;
		bool pd1_clean = true;
		u32 k;

		memset(chk_pd1, 0, sizeof(chk_pd1));
		(void)vgpu_rs_phys_vram_rw(d, orig_pd1_pa + (u64)VGPU_MDEV_BAR1_REBAR_PD1_BASE * 8ULL,
					   chk_pd1, (size_t)check_pd1 * 8u, false);
		for (k = 0; k < check_pd1; k++) {
			if (chk_pd1[k] != 0ULL) {
				pr_warn("vgpu_rs: BAR1 PD1[%u] non-zero (0x%llx) — falling back from ReBAR Multi-PD0\n",
					VGPU_MDEV_BAR1_REBAR_PD1_BASE + k, chk_pd1[k]);
				pd1_clean = false;
				break;
			}
		}

		if (pd1_clean &&
		    vgpu_bar1_slot_v1(&lay, 0u, pd0_pool_pa, d->bar1_vram_pt_pool, &first_slot) == VGPU_OK &&
		    vgpu_bar1_slot_v1(&lay, lay.max_slots - 1u, pd0_pool_pa, d->bar1_vram_pt_pool, &last_slot) == VGPU_OK) {
			bool ok_first, ok_last;

			for (k = 0; k < pd1_cnt; k++) {
				u64 pd0_k_pa = pd0_pool_pa + (u64)k * 4096ULL;
				new_pd1[k] = ((pd0_k_pa >> 4) & 0x000fffffffffff00ULL) | 0x02ULL;
			}
			(void)vgpu_rs_phys_vram_rw(d, orig_pd1_pa + (u64)VGPU_MDEV_BAR1_REBAR_PD1_BASE * 8ULL,
						   new_pd1, (size_t)pd1_cnt * 8u, true);
			(void)mdev_flush_phys_mmu(d);

			ok_first = vgpu_hw_bar1_selftest_slot(d, first_slot.pd0_pa, first_slot.hw_bar1_off,
							      test_vram_pa, test_vram_pt_pa, true);
			ok_last = ok_first &&
				  vgpu_hw_bar1_selftest_slot(d, last_slot.pd0_pa, last_slot.hw_bar1_off,
							     test_vram_pa, test_vram_pt_pa, false);
			if (ok_first && ok_last) {
				d->bar1_layout = lay;
				d->bar1_rebar_mode = true;
				d->bar1_vram_pd1_pa = orig_pd1_pa;
				d->bar1_vram_pd0_pa = pd0_pool_pa;
				d->bar1_pd1_count = pd1_cnt;
				d->bar1_mmap_size = lay.mmap_size_per_vm;
				d->bar1_pd0_slots = lay.pd0_slots_per_vm;
				d->bar1_max_slots = lay.max_slots;
				d->bar1_hw_ready = true;
				pr_info("vgpu_rs: Phase C physical BAR1 EPT mmap SELF-TEST PASS at %llu GiB BAR1 (%u x 256 MiB slots in [512M..%lluM), PD1[1..%u] wired, PD1[0] untouched, BAR1=%pa pool=0x%llx/16M)\n",
					(u64)d->bar1_phys_len >> 30,
					d->bar1_max_slots,
					(lay.gsp_reserved_bytes >> 20) + (u64)d->bar1_max_slots * (lay.mmap_size_per_vm >> 20),
					pd1_cnt, &d->bar1_phys_base, d->bar1_vram_pt_pool);
				return;
			}

			/* Fail closed: clear PD1[1..pd1_cnt] and flush MMU before fallback. */
			memset(new_pd1, 0, sizeof(new_pd1));
			(void)vgpu_rs_phys_vram_rw(d, orig_pd1_pa + (u64)VGPU_MDEV_BAR1_REBAR_PD1_BASE * 8ULL,
						   new_pd1, (size_t)pd1_cnt * 8u, true);
			(void)mdev_flush_phys_mmu(d);
			pr_warn("vgpu_rs: ReBAR Multi-PD0 BAR1 self-test FAILED (first=%u last=%u) — trying legacy 3x64M fallback\n",
				ok_first ? 1u : 0u, ok_last ? 1u : 0u);
		}
	}

	/* Path B: Legacy 256 MiB fallback (3 x 64 MiB inside GSP-RM's PD0[32..127]) via vgpu_bar1_layout_v1. */
	if (vgpu_bar1_layout_v1(d->bar1_phys_len, d->bar1_vram_pt_pool_size,
				VGPU_BAR1_MODE_CAP_LEGACY, &lay) == VGPU_OK &&
	    lay.max_slots > 0u) {
		struct vgpu_bar1_slot s0;
		size_t total_pd0_bytes = (size_t)lay.max_slots * (size_t)lay.pd0_slots_per_vm * 16u;
		u64 *chk_pd0;
		u32 si;

		if (vgpu_bar1_slot_v1(&lay, 0u, orig_pd0_pa, d->bar1_vram_pt_pool, &s0) != VGPU_OK)
			return;
		chk_pd0 = kmalloc(total_pd0_bytes, GFP_KERNEL);
		if (!chk_pd0)
			return;
		(void)vgpu_rs_phys_vram_rw(d, s0.pd0_pa, chk_pd0, total_pd0_bytes, false);
		for (si = 0; si < (u32)(total_pd0_bytes / 8u); si++) {
			if (chk_pd0[si] != 0ULL) {
				pr_warn("vgpu_rs: BAR1 PD0 slot %u non-zero (0x%llx) — disabling hw BAR1\n",
					VGPU_MDEV_BAR1_LEGACY_BASE_SLOT + si / 2u, chk_pd0[si]);
				kfree(chk_pd0);
				return;
			}
		}
		kfree(chk_pd0);

		if (vgpu_hw_bar1_selftest_slot(d, s0.pd0_pa, s0.hw_bar1_off,
					       d->bar1_vram_pt_pool + lay.scratch_off,
					       d->bar1_vram_pt_pool + lay.scratch_off + 0x100000ULL, true)) {
			d->bar1_layout = lay;
			d->bar1_rebar_mode = false;
			d->bar1_vram_pd1_pa = orig_pd1_pa;
			d->bar1_vram_pd0_pa = orig_pd0_pa;
			d->bar1_mmap_size = lay.mmap_size_per_vm;
			d->bar1_pd0_slots = lay.pd0_slots_per_vm;
			d->bar1_max_slots = lay.max_slots;
			d->bar1_hw_ready = true;
			pr_info("vgpu_rs: Phase C physical BAR1 EPT mmap SELF-TEST PASS (2M+64K+4K VRAM-PT OK, BAR1=%pa 3x64M in [64M..256M), PD0=0x%llx pool=0x%llx)\n",
				&d->bar1_phys_base, orig_pd0_pa, d->bar1_vram_pt_pool);
		} else {
			pr_warn("vgpu_rs: Phase C physical BAR1 legacy self-test FAILED — using trapped BAR1\n");
		}
	}
}

static void mdev_revoke_bar1_hw(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_bar1_slot bslot;
	unsigned long bflags;
	bool flush_ok;

	if (!mdev_bar1_slot_info(d, m->bar1_slot, &bslot))
		return;
	mutex_lock(&m->pt_lock);
	memset(m->bar1_pd0_cache, 0, (size_t)bslot.pd0_bytes);
	memset(m->bar1_pt_hash, 0, (size_t)bslot.pd0_bytes);
	(void)vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache, (size_t)bslot.pd0_bytes, true);
	bitmap_zero(m->bar1_4k_bloom, 65536);
	m->bar1_2m_cnt = 0;
	m->bar1_has_mapped_vram = false;
	flush_ok = (mdev_flush_phys_mmu(d) == 0);
	spin_lock_irqsave(&m->bar1_sync_lock, bflags);
	(void)vgpu_bar1_sync_mark_revoked(&m->bar1_sync, flush_ok ? 1u : 0u);
	spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
	if (!flush_ok)
		m->teardown_quarantined = true;
	mutex_unlock(&m->pt_lock);
}

static bool mdev_pa_in_bar1_mapped_locked(const struct vgpu_rs_mdev *m, u64 pa)
{
	u32 i;

	if (test_bit((unsigned long)((pa >> 12) & 0xffffULL), m->bar1_4k_bloom))
		return true;
	for (i = 0u; i < m->bar1_2m_cnt; i++) {
		u64 base = m->bar1_2m_pa[i];
		if (pa >= base && pa < base + 0x200000ULL)
			return true;
	}
	return false;
}

static void mdev_mark_bar1_mapped_pts_dirty_locked(struct vgpu_rs_mdev *m)
{
	struct vgpu_pt_node *node;
	u32 hits = 0;
	bool any_multi = false;

	if (!m->bar1_has_mapped_vram)
		return;
	list_for_each_entry(node, &m->pt_list, lnode) {
		u64 pa;
		if (node->guest_sys)
			continue;
		pa = node->guest_pa & ~0xfffULL;
		if (mdev_pa_in_bar1_mapped_locked(m, pa)) {
			node->dirty = true;
			hits++;
			if (mdev_propagate_child_dirty(node))
				any_multi = true;
		}
	}
	if (any_multi) {
		list_for_each_entry(node, &m->pt_list, lnode) {
			if (node->level <= 2u)
				node->child_dirty = true;
		}
	}
	if (hits > 0u) {
		static u32 b1_hit_log = 0;
		if (b1_hit_log++ < 8u)
			pr_info("vgpu_rs[vm%u]: bar1_mapped_pt dirty hits=%u (pt_nodes=%u 2m=%u)\n",
				m->vm_id, hits, m->pt_node_count, m->bar1_2m_cnt);
		atomic_inc(&m->va_tlb_gen);
		atomic_set(&m->pt_vram_dirty, 1);
	}
}

static void mdev_mark_bar1_mapped_pts_dirty(struct vgpu_rs_mdev *m)
{
	mutex_lock(&m->pt_lock);
	mdev_mark_bar1_mapped_pts_dirty_locked(m);
	mutex_unlock(&m->pt_lock);
}

static int mdev_sync_bar1_hw(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_bar1_slot bslot;
	u64 pd3e, pd2_pa, e1 = 0, pd1_pa, e0 = 0, pd0_pa;
	int ap2, ap1, ap0;
	bool pd0_sys;
	u32 vid_cnt = 0, sys_cnt = 0, i;
	u64 *g_pd0 = NULL;
	u64 *tmp_sml = NULL, *tmp_pt = NULL, *h_pt = NULL;
	unsigned long *new_4k_bloom = NULL;
	u32 new_2m_cnt = 0;
	bool new_has_vram = false;
	bool changed = false;
	u64 slot_pool_base, pt_big_base, pt_big_stride;
	u32 pd0_slots;
	uint64_t target_gen = 0;
	unsigned long bflags;
	bool was_synced;

	if (!mdev_bar1_slot_info(d, m->bar1_slot, &bslot) ||
	    READ_ONCE(m->bar1_revoked) || atomic_read(&m->open_count) <= 0)
		return 0;
	pd0_slots = bslot.pd0_slots;

	/* Snapshot dirty_gen BEFORE walking guest BAR1 PTs so concurrent writes advance
	 * dirty_gen past target_gen, while failed alloc/PD0-read/flush never clear dirty! */
	spin_lock_irqsave(&m->bar1_sync_lock, bflags);
	(void)vgpu_bar1_sync_begin(&m->bar1_sync, &target_gen);
	was_synced = (m->bar1_sync.synced != 0u);
	spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);

	pd3e = mdev_ensure_bar1_pd3e(m);
	if (!pd3e) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}

	ap2 = gmmu_v2_pde_ap(pd3e);
	if (ap2 < 0) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	pd2_pa = gmmu_v2_addr4k(pd3e, ap2 != 0);
	if (ap2 == 0)
		set_bit((unsigned long)((pd2_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (mdev_guest_mem_rw(m, pd2_pa, ap2 != 0, &e1, 8, false) || (e1 & 1ULL)) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	ap1 = gmmu_v2_pde_ap(e1);
	if (ap1 < 0) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	pd1_pa = gmmu_v2_addr4k(e1, ap1 != 0);
	if (ap1 == 0)
		set_bit((unsigned long)((pd1_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (mdev_guest_mem_rw(m, pd1_pa, ap1 != 0, &e0, 8, false) || (e0 & 1ULL)) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	ap0 = gmmu_v2_pde_ap(e0);
	if (ap0 < 0) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	pd0_sys = (ap0 != 0);
	pd0_pa = gmmu_v2_addr4k(e0, pd0_sys);

	g_pd0 = kmalloc((size_t)bslot.pd0_bytes, GFP_KERNEL);
	tmp_sml = kmalloc(4096, GFP_KERNEL);
	tmp_pt = kmalloc(4096, GFP_KERNEL);
	h_pt = kmalloc(4096, GFP_KERNEL);
	new_4k_bloom = bitmap_zalloc(65536, GFP_KERNEL);
	if (!g_pd0 || !tmp_sml || !tmp_pt || !h_pt || !new_4k_bloom) {
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_finish(&m->bar1_sync, target_gen, 0u, 0u, 1u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		kfree(g_pd0);
		kfree(tmp_sml);
		kfree(tmp_pt);
		kfree(h_pt);
		bitmap_free(new_4k_bloom);
		return -ENOMEM;
	}

	mutex_lock(&m->pt_lock);
	if (READ_ONCE(m->bar1_revoked) || atomic_read(&m->open_count) <= 0 ||
	    mdev_guest_mem_rw(m, pd0_pa, pd0_sys, g_pd0, (size_t)bslot.pd0_bytes, false)) {
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_finish(&m->bar1_sync, target_gen, 1u, 0u, 1u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		mutex_unlock(&m->pt_lock);
		kfree(g_pd0);
		kfree(tmp_sml);
		kfree(tmp_pt);
		kfree(h_pt);
		bitmap_free(new_4k_bloom);
		return 0;
	}

	/* Track guest BAR1 PD2/PD1/PD0 in Bloom filter so subsequent PRAMIN/BAR2 updates sync immediately. */
	if (ap2 == 0)
		set_bit((unsigned long)((pd2_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (ap1 == 0)
		set_bit((unsigned long)((pd1_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (!pd0_sys) {
		set_bit((unsigned long)((pd0_pa >> 12) & 0xffffULL), m->pt_page_bloom);
		set_bit((unsigned long)((pd0_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	}

	slot_pool_base = bslot.pt_small_pa;
	pt_big_base = bslot.pt_big_pa;
	pt_big_stride = bslot.pt_big_stride;

	for (i = 0u; i < pd0_slots; i++) {
		u64 g_big = g_pd0[i * 2u];
		u64 g_sml = g_pd0[i * 2u + 1u];
		u64 h_big = 0, h_sml = 0;
		bool g_sml_present = false, g_sml_sparse = false;
		bool split_2m = false;
		u32 split_big_mask = 0u;
		u64 g_sml_hash = 0ULL;
		u64 big_pt_hash = 0ULL;
		u64 vram_sml_pa = slot_pool_base + (u64)i * 4096ULL;
		u32 j;

		/* 1. Read guest 4 KiB PT_SMALL (deferred write so overlapping 64K/2M leaves
		 *    can split down to 4K excluding only channel inst_base pages — Astra C1). */
		if (!(g_sml & 1ULL)) {
			u32 sap = (u32)((g_sml >> 1) & 3ULL);
			if (sap == 0u && (g_sml & 0x8ULL)) {
				g_sml_sparse = true;
				g_sml_hash = 0x5a5a0009ULL;
			} else if (sap == 1u || sap == 2u || sap == 3u) {
				bool s_sys = (sap >= 2u);
				u64 s_pa = s_sys ? (((g_sml >> 8) & 0x0fffffffffffULL) << 12)
						 : (((g_sml >> 8) & 0x01ffffffULL) << 12);
				if (!s_sys) {
					set_bit((unsigned long)((s_pa >> 12) & 0xffffULL), m->pt_page_bloom);
					set_bit((unsigned long)((s_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
				}
				if (!mdev_guest_mem_rw(m, s_pa, s_sys, tmp_sml, 4096, false)) {
					g_sml_present = true;
					g_sml_hash = mdev_hash_u64s(tmp_sml, 512u) ^ 0x5a5a0001ULL;
				}
			}
		}

		/* 2. 2 MiB leaf OR 64 KiB PT_BIG -> VID_MEM only in host VRAM PT pool.
		 *    Any 2M/64K leaf overlapping a channel inst_base is split to 4K in PT_SMALL
		 *    so neighboring 4K VAS PT pages remain accessible while inst_base stays blocked. */
		if (g_big & 1ULL) {
			if (((g_big >> 1) & 3ULL) == 0ULL) {
				u64 gpa = ((g_big >> 8) & 0x01ffffffULL) << 12;
				if (!mdev_overlaps_chan_inst(m, gpa, 0x200000ULL)) {
					bool spl = false;
					u64 nv = mdev_mirror_leaf_pte(m, g_big, 0x200000ULL, &vid_cnt, &sys_cnt, &spl);
					if ((nv & 1ULL) && (((nv >> 1) & 3ULL) == 0ULL)) {
						if (new_2m_cnt < ARRAY_SIZE(m->bar1_new_2m_pa))
							m->bar1_new_2m_pa[new_2m_cnt++] = gpa;
						new_has_vram = true;
						h_big = nv;
					}
				} else {
					split_2m = true;
				}
			}
		} else {
			u32 bap = (u32)((g_big >> 1) & 3ULL);
			if (bap == 0u && (g_big & 0x8ULL)) {
				h_big = g_big; /* sparse */
			} else if (bap == 1u || bap == 2u || bap == 3u) {
				bool b_sys = (bap >= 2u);
				u64 b_pa = b_sys ? (((g_big >> 4) & 0x0ffffffffffffULL) << 8)
						 : (((g_big >> 4) & 0x01fffffffULL) << 8);
				if (!b_sys) {
					set_bit((unsigned long)((b_pa >> 12) & 0xffffULL), m->pt_page_bloom);
					set_bit((unsigned long)((b_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
				}
				if (!mdev_guest_mem_rw(m, b_pa, b_sys, tmp_pt, 256, false)) {
					u64 vram_pt_pa = pt_big_base + (u64)i * pt_big_stride;
					for (j = 0; j < 32u; j++) {
						u64 gp = tmp_pt[j];
						if ((gp & 1ULL) && (((gp >> 1) & 3ULL) == 0ULL)) {
							u64 gpa = ((gp >> 8) & 0x01ffffffULL) << 12;
							if (mdev_overlaps_chan_inst(m, gpa, 0x10000ULL))
								split_big_mask |= (1u << j);
						}
					}
					big_pt_hash = mdev_hash_u64s(tmp_pt, 32u) ^ 0xa5a50002ULL ^
						      ((u64)split_big_mask << 32);
					if (m->bar1_pt_hash[i * 2u] != big_pt_hash) {
						for (j = 0; j < 32u; j++) {
							u64 gp = tmp_pt[j];
							u64 nv = 0ULL;
							if ((gp & 1ULL) && (((gp >> 1) & 3ULL) == 0ULL) &&
							    !(split_big_mask & (1u << j))) {
								bool spl = false;
								nv = mdev_mirror_leaf_pte(m, gp, 0x10000ULL,
											  &vid_cnt, &sys_cnt, &spl);
								if ((nv & 1ULL) && (((nv >> 1) & 3ULL) != 0ULL))
									nv = 0ULL;
							}
							h_pt[j] = nv;
						}
						(void)vgpu_rs_phys_vram_rw(d, vram_pt_pa, h_pt, 256, true);
						m->bar1_pt_hash[i * 2u] = big_pt_hash;
						changed = true;
					}
					for (j = 0; j < 32u; j++) {
						u64 gp = tmp_pt[j];
						if ((gp & 1ULL) && (((gp >> 1) & 3ULL) == 0ULL) &&
						    !(split_big_mask & (1u << j))) {
							u64 gpa = ((gp >> 8) & 0x01ffffffULL) << 12;
							if (gpa + 0x10000ULL <= m->slice.size) {
								u32 p;
								for (p = 0; p < 16u; p++)
									set_bit((unsigned long)(((gpa >> 12) + p) & 0xffffULL), new_4k_bloom);
								new_has_vram = true;
							}
						}
					}
					h_big = (g_big & 0xfff0000000000008ULL) | 0x02ULL |
						((vram_pt_pa >> 4) & 0x000ffffffffffff0ULL);
				}
			}
		}

		/* 3. Materialize PT_SMALL (guest 4K leaves + any split 64K/2M inst_base windows). */
		if (g_sml_present || split_2m || split_big_mask != 0u) {
			u64 sml_key = g_sml_hash;
			if (split_2m)
				sml_key ^= g_big ^ 0x20000001ULL;
			if (split_big_mask != 0u)
				sml_key ^= big_pt_hash ^ 0x64000001ULL;
			if (m->bar1_pt_hash[i * 2u + 1u] != sml_key) {
				if (g_sml_present) {
					for (j = 0; j < 512u; j++) {
						u64 gp = tmp_sml[j];
						u64 nv = 0ULL;
						if ((gp & 1ULL) && (((gp >> 1) & 3ULL) == 0ULL)) {
							u64 gpa = ((gp >> 8) & 0x01ffffffULL) << 12;
							if (!mdev_overlaps_chan_inst(m, gpa, 0x1000ULL)) {
								bool spl = false;
								nv = mdev_mirror_leaf_pte(m, gp, 0x1000ULL,
											  &vid_cnt, &sys_cnt, &spl);
								if ((nv & 1ULL) && (((nv >> 1) & 3ULL) != 0ULL))
									nv = 0ULL;
							}
						} else if ((gp & 1ULL) && (((gp >> 1) & 3ULL) >= 2ULL)) {
							sys_cnt++;
						}
						h_pt[j] = nv;
					}
				} else if (g_sml_sparse) {
					for (j = 0; j < 512u; j++)
						h_pt[j] = 0x8ULL;
				} else {
					memset(h_pt, 0, 4096);
				}

				if (split_2m) {
					u64 base_gpa = ((g_big >> 8) & 0x01ffffffULL) << 12;
					for (j = 0; j < 512u; j++) {
						u64 sub_gpa = base_gpa + ((u64)j << 12);
						u64 nv = 0ULL;
						if (!mdev_overlaps_chan_inst(m, sub_gpa, 0x1000ULL)) {
							u64 sub_gp = (g_big & ~0x00000001ffffff00ULL) |
								     (((sub_gpa >> 12) & 0x01ffffffULL) << 8);
							bool spl = false;
							nv = mdev_mirror_leaf_pte(m, sub_gp, 0x1000ULL,
										  &vid_cnt, &sys_cnt, &spl);
							if ((nv & 1ULL) && (((nv >> 1) & 3ULL) != 0ULL))
								nv = 0ULL;
						}
						h_pt[j] = nv;
					}
				} else if (split_big_mask != 0u) {
					for (j = 0; j < 32u; j++) {
						u64 gp, base_gpa;
						u32 k;
						if (!(split_big_mask & (1u << j)))
							continue;
						gp = tmp_pt[j];
						base_gpa = ((gp >> 8) & 0x01ffffffULL) << 12;
						for (k = 0; k < 16u; k++) {
							u64 sub_gpa = base_gpa + ((u64)k << 12);
							u64 nv = 0ULL;
							if (!mdev_overlaps_chan_inst(m, sub_gpa, 0x1000ULL)) {
								u64 sub_gp = (gp & ~0x00000001ffffff00ULL) |
									     (((sub_gpa >> 12) & 0x01ffffffULL) << 8);
								bool spl = false;
								nv = mdev_mirror_leaf_pte(m, sub_gp, 0x1000ULL,
											  &vid_cnt, &sys_cnt, &spl);
								if ((nv & 1ULL) && (((nv >> 1) & 3ULL) != 0ULL))
									nv = 0ULL;
							}
							h_pt[j * 16u + k] = nv;
						}
					}
				}
				(void)vgpu_rs_phys_vram_rw(d, vram_sml_pa, h_pt, 4096, true);
				m->bar1_pt_hash[i * 2u + 1u] = sml_key;
				changed = true;
			}
			/* Update new_4k_bloom for all mapped 4K pages (native + split). */
			if (g_sml_present) {
				for (j = 0; j < 512u; j++) {
					u64 gp = tmp_sml[j];
					if ((gp & 1ULL) && (((gp >> 1) & 3ULL) == 0ULL)) {
						u64 gpa = ((gp >> 8) & 0x01ffffffULL) << 12;
						if (gpa + 0x1000ULL <= m->slice.size &&
						    !mdev_overlaps_chan_inst(m, gpa, 0x1000ULL)) {
							set_bit((unsigned long)((gpa >> 12) & 0xffffULL), new_4k_bloom);
							new_has_vram = true;
						}
					}
				}
			}
			if (split_2m) {
				u64 base_gpa = ((g_big >> 8) & 0x01ffffffULL) << 12;
				for (j = 0; j < 512u; j++) {
					u64 sub_gpa = base_gpa + ((u64)j << 12);
					if (sub_gpa + 0x1000ULL <= m->slice.size &&
					    !mdev_overlaps_chan_inst(m, sub_gpa, 0x1000ULL)) {
						set_bit((unsigned long)((sub_gpa >> 12) & 0xffffULL), new_4k_bloom);
						new_has_vram = true;
					}
				}
			} else if (split_big_mask != 0u) {
				for (j = 0; j < 32u; j++) {
					u64 base_gpa;
					u32 k;
					if (!(split_big_mask & (1u << j)))
						continue;
					base_gpa = ((tmp_pt[j] >> 8) & 0x01ffffffULL) << 12;
					for (k = 0; k < 16u; k++) {
						u64 sub_gpa = base_gpa + ((u64)k << 12);
						if (sub_gpa + 0x1000ULL <= m->slice.size &&
						    !mdev_overlaps_chan_inst(m, sub_gpa, 0x1000ULL)) {
							set_bit((unsigned long)((sub_gpa >> 12) & 0xffffULL), new_4k_bloom);
							new_has_vram = true;
						}
					}
				}
			}
			h_sml = (g_sml_present ? (g_sml & 0xfff00000000000f8ULL) : 0ULL) | 0x02ULL |
				((vram_sml_pa >> 4) & 0x000fffffffffff00ULL);
		} else {
			h_sml = g_sml_sparse ? g_sml : 0ULL;
			m->bar1_pt_hash[i * 2u + 1u] = 0ULL;
		}

		if (m->bar1_pd0_cache[i * 2u] != h_big) {
			m->bar1_pd0_cache[i * 2u] = h_big;
			changed = true;
		}
		if (m->bar1_pd0_cache[i * 2u + 1u] != h_sml) {
			m->bar1_pd0_cache[i * 2u + 1u] = h_sml;
			changed = true;
		}
	}

	if (changed) {
		/* Flush any final BAR1 writes to PT pages that are being unmapped before swapping sets. */
		mdev_mark_bar1_mapped_pts_dirty_locked(m);
		bitmap_copy(m->bar1_4k_bloom, new_4k_bloom, 65536);
		memcpy(m->bar1_2m_pa, m->bar1_new_2m_pa, new_2m_cnt * sizeof(u64));
		m->bar1_2m_cnt = new_2m_cnt;
		m->bar1_has_mapped_vram = new_has_vram;
	}

	{
		bool flush_ok = true;
		bool now_synced = mdev_bar1_is_synced(m);

		if (changed || !now_synced) {
			(void)vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache,
						   (size_t)bslot.pd0_bytes, true);
			if (mdev_flush_phys_mmu(d) != 0) {
				flush_ok = false;
				m->teardown_quarantined = true;
			}
			if (flush_ok && (!now_synced || vid_cnt > 0 || sys_cnt > 0)) {
				static u32 b1_dbg = 0;
				if (!now_synced || b1_dbg++ < 15u)
					pr_info("vgpu_rs[vm%u]: synced hw BAR1 slot=%u [0x%llx..+%lluM) VRAM-PT (vid=%u sys_skip=%u pd0[0]=%llx/%llx pd0[1]=%llx/%llx)\n",
						m->vm_id, m->bar1_slot, m->bar1_hw_off,
						bslot.mmap_size >> 20, vid_cnt, sys_cnt,
						m->bar1_pd0_cache[0], m->bar1_pd0_cache[1],
						m->bar1_pd0_cache[2], m->bar1_pd0_cache[3]);
			}
		}
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_finish(&m->bar1_sync, target_gen, 1u, 1u,
					    flush_ok ? 1u : 0u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
	}
	mutex_unlock(&m->pt_lock);
	kfree(g_pd0);
	kfree(tmp_sml);
	kfree(tmp_pt);
	kfree(h_pt);
	bitmap_free(new_4k_bloom);
	return 0;
}

/* Translate a BAR1 or BAR3 (BAR2) guest MMIO read/write through its GMMU v2
 * page table, splitting at 4 KiB boundaries (Astra #21). */
static void mdev_bar_aperture_rw(struct vgpu_rs_mdev *m, u64 pd3e, u64 off,
				 void *buf, size_t count, bool write,
				 bool flat_fb_fallback,
				 atomic64_t *ops_cnt, atomic64_t *ns_cnt)
{
	size_t done = 0;
	u64 t0 = ktime_get_ns();

	while (done < count) {
		u64 cur = off + done;
		size_t chunk = min_t(size_t, count - done, 0x1000u - (size_t)(cur & 0xfffu));
		if (pd3e) {
			u64 pa = 0;
			bool is_sys = false;
			if (!mdev_gmmu_v2_walk(m, pd3e, cur, true, &pa, &is_sys))
				mdev_guest_mem_rw(m, pa, is_sys, (u8 *)buf + done, chunk, write);
		} else if (flat_fb_fallback) {
			mdev_guest_mem_rw(m, cur, false, (u8 *)buf + done, chunk, write);
		}
		done += chunk;
	}
	atomic64_inc(ops_cnt);
	atomic64_add(ktime_get_ns() - t0, ns_cnt);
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
	if (region == VFIO_PCI_BAR1_REGION_INDEX || region == VFIO_PCI_BAR3_REGION_INDEX) {
		bool is_bar1 = (region == VFIO_PCI_BAR1_REGION_INDEX);
		u64 max_sz = is_bar1 ? VGPU_MDEV_BAR1_SIZE : VGPU_MDEV_BAR3_SIZE;
		u64 pd3e;
		if (off + count > max_sz || count > sizeof(tmp))
			return -EINVAL;
		memset(tmp, 0, count);
		pd3e = is_bar1 ? mdev_ensure_bar1_pd3e(m) : READ_ONCE(m->bar2_pd3e);
		mdev_bar_aperture_rw(m, pd3e, off, tmp, count, false, is_bar1,
				     is_bar1 ? &m->prof_bar1_ops : &m->prof_bar3_ops,
				     is_bar1 ? &m->prof_bar1_ns : &m->prof_bar3_ns);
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
	if (region == VFIO_PCI_BAR1_REGION_INDEX || region == VFIO_PCI_BAR3_REGION_INDEX) {
		bool is_bar1 = (region == VFIO_PCI_BAR1_REGION_INDEX);
		u64 max_sz = is_bar1 ? VGPU_MDEV_BAR1_SIZE : VGPU_MDEV_BAR3_SIZE;
		u64 pd3e;
		if (off + count > max_sz || count > sizeof(tmp))
			return -EINVAL;
		if (copy_from_user(tmp, buf, count))
			return -EFAULT;
		pd3e = is_bar1 ? mdev_ensure_bar1_pd3e(m) : READ_ONCE(m->bar2_pd3e);
		mdev_bar_aperture_rw(m, pd3e, off, tmp, count, true, is_bar1,
				     is_bar1 ? &m->prof_bar1_ops : &m->prof_bar3_ops,
				     is_bar1 ? &m->prof_bar1_ns : &m->prof_bar3_ns);
		*ppos += count;
		return count;
	}
	return -EINVAL;
}

static int vgpu_fill_region_info(struct vgpu_rs_mdev *m, struct vfio_region_info *info)
{
	struct vgpu_rs_dev *d = m->parent;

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
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
		if (d && d->bar1_hw_ready && m->bar1_slot < d->bar1_max_slots)
			info->flags |= VFIO_REGION_INFO_FLAG_MMAP | VFIO_REGION_INFO_FLAG_CAPS;
#else
		(void)d;
#endif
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
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	struct vgpu_rs_dev *d = m->parent;
	int rc = vgpu_fill_region_info(m, info);

	if (rc)
		return rc;
	if (info->index == VFIO_PCI_BAR1_REGION_INDEX &&
	    d && d->bar1_hw_ready && m->bar1_slot < d->bar1_max_slots) {
		struct {
			struct vfio_region_info_cap_sparse_mmap hdr;
			struct vfio_region_sparse_mmap_area area;
		} sparse = {
			.hdr = {
				.header = {
					.id = VFIO_REGION_INFO_CAP_SPARSE_MMAP,
					.version = 1,
				},
				.nr_areas = 1,
			},
			.area = {
				.offset = 0ULL,
				.size = d->bar1_mmap_size,
			},
		};
		rc = vfio_info_add_capability(caps, &sparse.hdr.header, sizeof(sparse));
		if (rc)
			return rc;
	}
	return 0;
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
		m->pending_rmargs_gpa = 0;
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
		rc = vgpu_fill_region_info(m, &info);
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
	struct vgpu_run_entry *re, *re_tmp;
	struct vgpu_pt_node *pt;
	u64 end;
	bool has_overlap = false;

	if (!length || iova + length < iova)
		return;
	end = iova + length;

	/* Hold chan_lock -> pt_lock -> pin_lock across revocation, physical MMU
	 * flush, and DMA unmap/unpin so mdev_sync_all_vas cannot re-populate PTEs
	 * in the lock gap before unpinning (Astra T3 #9). */
	mutex_lock(&m->chan_lock);
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);
	list_for_each_entry(pe, &m->pin_list, lnode) {
		if (pe->iova >= iova && pe->iova < end) {
			has_overlap = true;
			break;
		}
	}
	if (!has_overlap) {
		list_for_each_entry(re, &m->run_list, lnode) {
			u64 r_end = re->iova + ((u64)re->npages << 12);
			if (re->iova < end && r_end > iova) {
				has_overlap = true;
				break;
			}
		}
	}
	if (!has_overlap) {
		mutex_unlock(&m->pin_lock);
		mutex_unlock(&m->pt_lock);
		mutex_unlock(&m->chan_lock);
		return;
	}

	{
		struct vgpu_bar1_slot bslot;
		if (mdev_bar1_slot_info(d, m->bar1_slot, &bslot)) {
			memset(m->bar1_pd0_cache, 0, (size_t)bslot.pd0_bytes);
			memset(m->bar1_pt_hash, 0, (size_t)bslot.pd0_bytes);
			(void)vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache,
						   (size_t)bslot.pd0_bytes, true);
		}
	}
	bitmap_zero(m->bar1_4k_bloom, 65536);
	m->bar1_2m_cnt = 0;
	m->bar1_has_mapped_vram = false;
	list_for_each_entry(pt, &m->pt_list, lnode) {
		if (pt->cpu)
			memset(pt->cpu, 0, 4096);
		pt->dirty = true;
		pt->child_dirty = true;
		pt->hash_valid = false;
	}
	wmb();
	{
		unsigned long bflags;
		bool flush_ok = (mdev_flush_phys_mmu(d) == 0);
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_mark_revoked(&m->bar1_sync, flush_ok ? 1u : 0u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		if (!flush_ok)
			m->teardown_quarantined = true;
	}
	mdev_mark_pt_full_resync(m);

	if (m->teardown_quarantined) {
		pr_err("vgpu_rs[vm%u]: dma_unmap quarantined (TLB flush failed) — retaining pins\n",
		       m->vm_id);
		mutex_unlock(&m->pin_lock);
		mutex_unlock(&m->pt_lock);
		mutex_unlock(&m->chan_lock);
		return;
	}

	list_for_each_entry_safe(pe, pe_tmp, &m->pin_list, lnode) {
		if (pe->iova >= iova && pe->iova < end) {
			hlist_del(&pe->hnode);
			list_del(&pe->lnode);
			dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
			vfio_unpin_pages(&m->vdev, pe->iova, 1);
			kfree(pe);
			if (m->pin_count > 0)
				m->pin_count--;
		}
	}
	list_for_each_entry_safe(re, re_tmp, &m->run_list, lnode) {
		u64 r_end = re->iova + ((u64)re->npages << 12);
		if (re->iova < end && r_end > iova) {
			u32 off = 0;
			hlist_del(&re->hnode);
			list_del(&re->lnode);
			dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
			sg_free_table(&re->sgt);
			while (off < re->npages) {
				u32 step = min_t(u32, re->npages - off, 512u);
				vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
				off += step;
			}
			kfree(re->pages);
			kfree(re);
			if (m->run_count > 0)
				m->run_count--;
		}
	}
	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->pt_lock);
	mutex_unlock(&m->chan_lock);
}

static int vgpu_vfio_mmap(struct vfio_device *vdev, struct vm_area_struct *vma)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	struct vgpu_rs_dev *d = m->parent;
	u64 pgoff = vma->vm_pgoff;
	u64 region = pgoff >> (40 - PAGE_SHIFT);
	u64 off = (pgoff & ((1ULL << (40 - PAGE_SHIFT)) - 1ULL)) << PAGE_SHIFT;
	u64 len = vma->vm_end - vma->vm_start;
	phys_addr_t phys_base;
	unsigned long pfn;

	if (region != VFIO_PCI_BAR1_REGION_INDEX || !d || !d->bar1_hw_ready ||
	    m->bar1_slot >= d->bar1_max_slots)
		return -EINVAL;
	if (off >= d->bar1_mmap_size || len == 0 ||
	    len > d->bar1_mmap_size - off)
		return -EINVAL;
	if ((vma->vm_flags & VM_SHARED) == 0)
		return -EINVAL;

	phys_base = d->bar1_phys_base + m->bar1_hw_off + off;
	pfn = phys_base >> PAGE_SHIFT;
	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
	pr_info("vgpu_rs[vm%u]: VFIO sparse mmap BAR1 guest[0x%llx..+0x%llx) -> phys=0x%llx\n",
		m->vm_id, off, len, (u64)phys_base);
	return remap_pfn_range(vma, vma->vm_start, pfn, len, vma->vm_page_prot);
}

static const struct vfio_device_ops vgpu_rs_vfio_ops = {
	.name = "vgpu_rs_vfio",
	.init = vgpu_vfio_init,
	.release = vgpu_vfio_release,
	.open_device = vgpu_vfio_open,
	.close_device = vgpu_vfio_close,
	.read = vgpu_vfio_read,
	.write = vgpu_vfio_write,
	.mmap = vgpu_vfio_mmap,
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
	spin_lock_init(&m->bar1_sync_lock);
	mutex_init(&m->chan_lock);
	mutex_init(&m->pin_lock);
	mutex_init(&m->pt_lock);
	mutex_init(&m->map_lock);
	init_completion(&m->reset_done);
	INIT_LIST_HEAD(&m->pin_list);
	INIT_LIST_HEAD(&m->run_list);
	INIT_LIST_HEAD(&m->contig_list);
	INIT_LIST_HEAD(&m->pt_list);
	bitmap_zero(m->pt_page_bloom, 65536);
	bitmap_zero(m->bar_pt_bloom, 65536);
	bitmap_zero(m->bar1_pt_bloom, 65536);
	spin_lock_init(&m->dirty_pt_lock);
	spin_lock_init(&m->va_tlb_lock);
	atomic_set(&m->va_tlb_gen, 1);
	atomic_set(&m->bar_tlb_gen, 1);
	m->pt_full_resync = true;
	atomic_set(&m->pt_vram_dirty, 1);
	m->has_sys_pt = false;
	{
		u32 hi;
		for (hi = 0; hi < ARRAY_SIZE(m->pin_ht); hi++)
			INIT_HLIST_HEAD(&m->pin_ht[hi]);
		for (hi = 0; hi < ARRAY_SIZE(m->run_ht); hi++)
			INIT_HLIST_HEAD(&m->run_ht[hi]);
		for (hi = 0; hi < ARRAY_SIZE(m->pt_ht); hi++)
			INIT_HLIST_HEAD(&m->pt_ht[hi]);
	}
	init_waitqueue_head(&m->gsp_wq);
	atomic_set(&m->open_count, 0);
	atomic_set(&m->gsp_kick, 0);
	atomic_set(&m->reset_pending, 0);

	m->bar0_model = kvzalloc(vgpu_guest_bar0_storage_size(), GFP_KERNEL);
	m->hmap = kvzalloc(vgpu_handlemap_storage_size(), GFP_KERNEL);
	m->tmap = kvzalloc(vgpu_tokenmap_storage_size(), GFP_KERNEL);
	m->rel_fsm = kvzalloc(vgpu_release_storage_size(), GFP_KERNEL);
	m->fence_q = kvzalloc(vgpu_fence_queue_storage_size(), GFP_KERNEL);
	m->rpc_req_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_tx_host_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_rsp_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_frame_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->bar1_slot = VGPU_MDEV_BAR1_MAX_SLOTS_CAP;
	if (!m->bar0_model || !m->hmap || !m->tmap || !m->rel_fsm || !m->fence_q ||
	    !m->rpc_req_buf || !m->rpc_tx_host_buf || !m->rpc_rsp_buf || !m->rpc_frame_buf) {
		rc = -ENOMEM;
		goto err_put;
	}
	if (vgpu_handlemap_init(m->hmap) != VGPU_OK ||
	    vgpu_tokenmap_init(m->tmap) != VGPU_OK ||
	    vgpu_fence_queue_init(m->fence_q) != VGPU_OK) {
		rc = -EINVAL;
		goto err_put;
	}

	mutex_lock(&d->mdev_lock);
	{
		unsigned long bit = find_first_zero_bit(&d->vm_id_bitmap, VGPU_MDEV_MAX_VMS);
		unsigned long bslot;
		if (bit >= VGPU_MDEV_MAX_VMS) {
			mutex_unlock(&d->mdev_lock);
			rc = -ENOSPC;
			goto err_put;
		}
		set_bit(bit, &d->vm_id_bitmap);
		m->vm_id = (u32)(bit + 1);
		d->next_vm_id = m->vm_id;
		bslot = (d->bar1_hw_ready && d->bar1_max_slots > 0u)
			? find_first_zero_bit(&d->bar1_slot_bitmap, d->bar1_max_slots)
			: VGPU_MDEV_BAR1_MAX_SLOTS_CAP;
		if (bslot < d->bar1_max_slots) {
			set_bit(bslot, &d->bar1_slot_bitmap);
			m->bar1_slot = (u32)bslot;
		} else {
			m->bar1_slot = VGPU_MDEV_BAR1_MAX_SLOTS_CAP;
		}
	}
	m->generation = ++d->next_generation;
	m->handle_prefix = 0xc1a00000u + (m->vm_id << 16);
	{
		struct vgpu_bar1_slot bslot;
		if (mdev_bar1_slot_info(d, m->bar1_slot, &bslot))
			m->bar1_hw_off = bslot.hw_bar1_off;
		else
			m->bar1_hw_off = 0ULL;
	}
	memset(m->bar1_pd0_cache, 0, sizeof(m->bar1_pd0_cache));
	(void)vgpu_bar1_sync_init(&m->bar1_sync);
	(void)vgpu_bar1_sync_mark_dirty(&m->bar1_sync);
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
	(void)vgpu_release_init(m->rel_fsm, m->vm_id, m->generation,
				m->slice.base, m->slice.size);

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
	if (m->vm_id >= 1u && m->vm_id <= VGPU_MDEV_MAX_VMS) {
		mutex_lock(&d->mdev_lock);
		clear_bit(m->vm_id - 1u, &d->vm_id_bitmap);
		if (m->bar1_slot < d->bar1_max_slots)
			clear_bit(m->bar1_slot, &d->bar1_slot_bitmap);
		mutex_unlock(&d->mdev_lock);
	}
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

	{
		bool freed_ok;
		/* If mdev was never opened/closed, drive ReleaseMachine through preempt + unpin. */
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CLOSE_ADMISSION, 1u);
		freed_ok = guest_free_all_root_clients(m);
		if (m->rel_fsm) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_PREEMPT,
						freed_ok ? 1u : 0u);
			if (!freed_ok)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			if (vgpu_release_is_quarantined(m->rel_fsm) != 0u)
				m->teardown_quarantined = true;
		}
		mdev_unpin_all(m);
	}
	mdev_clear_irqs(m);

	if (m->slice_valid && d->fbheap) {
		u32 first_blk = (u32)(m->slice.base >> 21);
		u32 blk_cnt = (u32)(m->slice.size >> 21);
		struct vgpu_scrub_ticket t;
		uint64_t fence = 0;
		bool scrub_started = false;
		bool quar = m->teardown_quarantined ||
			    (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm) != 0u);
		int zrc = -EIO;

		mutex_lock(&d->heap_lock);
		vgpu_fbheap_release_slice(d->fbheap, &m->slice, quar ? 0 : 1);
		if (!quar &&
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
		if (m->rel_fsm) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_SCRUB,
						(scrub_started && zrc == 0) ? 1u : 0u);
			if (vgpu_release_is_quarantined(m->rel_fsm) != 0u)
				m->teardown_quarantined = true;
		}
		m->slice_valid = false;
	}

	/* Only release vm_id and bar1_slot AFTER ReleaseMachine reaches Reusable (Astra Finding #5). */
	if (!m->teardown_quarantined &&
	    (!m->rel_fsm || vgpu_release_is_reusable(m->rel_fsm) == 1u)) {
		mutex_lock(&d->mdev_lock);
		if (m->vm_id >= 1u && m->vm_id <= VGPU_MDEV_MAX_VMS)
			clear_bit(m->vm_id - 1u, &d->vm_id_bitmap);
		if (m->bar1_slot < d->bar1_max_slots)
			clear_bit(m->bar1_slot, &d->bar1_slot_bitmap);
		mutex_unlock(&d->mdev_lock);
	} else {
		pr_err("vgpu_rs[vm%u]: teardown quarantined — withholding vm_id and bar1_slot %u\n",
		       m->vm_id, m->bar1_slot);
	}

	pr_info("vgpu_rs[vm%u]: removed mdev %s cleanly\n", m->vm_id, dev_name(&mdev->dev));
	vfio_put_device(&m->vdev);
}

static struct mdev_driver vgpu_rs_mdev_driver = {
	.device_api = VFIO_DEVICE_API_PCI_STRING,
	.max_instances = VGPU_MDEV_MAX_VMS,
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
	mutex_unlock(&g_singleton_lock);
	mutex_lock(&g_golden_lock);
	g_golden_ctx_done = false;
	g_golden_owner_vm_id = 0;
	memset(g_golden_bufs, 0, sizeof(g_golden_bufs));
	mutex_unlock(&g_golden_lock);
	INIT_LIST_HEAD(&d->mdev_list);
	mutex_init(&d->mdev_lock);

	/* Initialize & self-test physical BAR1 BEFORE exposing mdev creation in sysfs (Astra H4). */
	vgpu_hw_bar1_init(d);

	rc = mdev_register_driver(&vgpu_rs_mdev_driver);
	if (rc) {
		pr_err("vgpu_rs: mdev_register_driver FAILED rc=%d\n", rc);
		vgpu_hw_bar1_fini(d);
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
		vgpu_hw_bar1_fini(d);
		return rc;
	}
	d->mdev_parent_registered = true;
	pr_info("vgpu_rs: M6 VFIO-mdev parent registered on %s (types: 1g x20, 2g x10, 4g x5, 8g x2; max %u VMs)\n",
		pci_name(d->pdev), VGPU_MDEV_MAX_VMS);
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
	vgpu_hw_bar1_fini(d);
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
