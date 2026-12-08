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
#include <linux/workqueue.h>

#include "vgpu_rs_kmod.h"
#include "vgpu_rs_ce_shadow.h"
#include "vgpu_rs_fault_test.h"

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
	spinlock_t bar_root_lock;  /* atomic BAR1/BAR2 root + revocation + epoch (Astra R9 #3) */
	u32 bar_root_epoch;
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
	/* Dedicated read-only 4 KiB external VFIO pins for guest SYS PT metadata
	 * (no GPU DMA mapping, refcounted per mirror PT node, Astra PR4 R5 #2/#3). */
	struct hlist_head meta_pin_ht[256];
	struct list_head meta_pin_list;
	u32 meta_pin_count;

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
	u64 fence_overlay_seq[16]; /* exact overlay owner_seq per fence_q slot (Astra R6 #8) */
	bool fence_unapplied_pt[16]; /* unapplied-PT obligation per fence_q slot (Astra PR4 R4) */
	bool rpc_alloc_inflight;   /* pin_lock-protected: active RPC_FN_GSP_RM_ALLOC (Astra R7/R8 #10) */
	bool rpc_alloc_canceled;   /* pin_lock-protected: canceled by overlapping unmap before submit */
	bool rpc_alloc_submitted;  /* pin_lock-protected: ALLOC currently in host_raw_rpc */
	bool rpc_alloc_committed;  /* pin_lock-protected: channel published via alloc_chan_commit */
	bool rpc_alloc_definitely_rejected; /* pin_lock-protected: firmware explicitly rejected ALLOC */
	bool rpc_alloc_ambiguous_reply; /* pin_lock-protected: ALLOC transport error or truncated <20B reply */
	bool rpc_alloc_untracked;  /* pin_lock-protected: submitted ALLOC ended ambiguously (transport err / short reply) */
	bool root_alloc_ambiguous; /* pin_lock-protected: ALLOC_ROOT itself ended ambiguously (PR #4 M2) */
	u64 rpc_alloc_tx_id;       /* pin_lock-protected: monotonic ALLOC transaction ID for scoped wait (Astra R9 #10) */
	u32 rpc_alloc_host_hc;
	u32 rpc_alloc_hp;
	u32 rpc_alloc_ho;
	u64 rpc_alloc_pin_lo[16];
	u64 rpc_alloc_pin_hi[16];
	u32 rpc_alloc_pin_cnt;
	bool rpc_alloc_pin_ovf;
	u64 unmap_inval_lo;        /* pin_lock-protected: active VFIO unmap invalidation window (Astra R8 #10) */
	u64 unmap_inval_hi;
	bool unmap_inval_active;
	wait_queue_head_t alloc_wq;
	wait_queue_head_t reconcile_wq;
	u32 ce_reconcile_pending;  /* chan_lock-protected: active post-CE overlay-detach reconciliations (Astra R8 #8) */
	struct vgpu_bar1_scratch *bar1_scratch;
	struct vgpu_vas_scratch *vas_scratch;
	struct vgpu_ce_batch_state *ce_batch_state;
	u64 inst_snap[128];
	u64 ce_inst_snap[128];
	u64 rpc_inst_snap[128];
	u64 chan_inc_gen;
	u64 mirror_epoch;
	bool mmu_flush_pending;
	u64 submit_seq;
	u64 dma_unmap_gen; /* bumped under chan_lock on VFIO DMA unmap (Astra R3 #10) */
	u32 active_doorbells; /* in-flight doorbells including BAR1/VAS sync (Astra R4 #4) */
	wait_queue_head_t doorbell_wq;
	atomic_t drain_readers; /* driver-owned refcount for PF-stop sibling drain; wakes d->drain_readers_wq (Astra R12 #10) */
	bool in_mdev_list;
	u32 *ce_orig_scratch; /* reusable under chan_lock; avoids alloc on clean PBs (Astra R4) */
	size_t ce_orig_scratch_dw;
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
		u32 host_sem_pay_hi;
		u32 host_sem_hi2;
		u32 host_sem_lo2;
		u32 host_sem_pay2;
		u32 ce_dst_blk_size;
		u32 ce_dst_width;
		u32 ce_dst_height;
		u32 ce_dst_depth;
		u32 ce_dst_layer;
		u32 ce_dst_origin;
		u32 ce_src_blk_size;
		u32 ce_src_width;
		u32 ce_src_height;
		u32 ce_src_depth;
		u32 ce_src_layer;
		u32 ce_src_origin;
		bool is_ce_chan;
		bool has_gr_obj;
		bool is_nvdec_chan;
		bool is_nvenc_chan;
		bool runlist_locked;
		u8 ce_subch_mask;
		u8 ce_addr_domain_flags; /* relocated OFFSET_IN/OUT domain bits (Astra PR4 R3 #1) */
		u8 ce_dirty_state; /* 0=idle, 1=in-flight CE PT write waiting completion */
		u32 ce_dirty_put;
		u64 ce_dirty_seq;
		u64 ce_dirty_overlay_seq; /* exact overlay owner_seq bound to ce_dirty_state (Astra R6 #8) */
		bool ce_dirty_unapplied_pt;
		u64 pending_submit_seq;
		bool pending_submit_canceled; /* set by dma_unmap; owner retains lock until rollback (Astra R4 #10) */
		bool rescan_requested; /* latched if a second doorbell arrives during pending_submit_seq (Astra PR4 R2 #9) */
		bool ce_ever_rung;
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
		bool is_shadowed;
		bool shadow_sem_restore_pending; /* emit 5-dw sticky host_sem prefix on next shadow batch (Astra PR4 R5 #1) */
		struct vgpu_ce_shadow_chan *shadow;
		struct vgpu_chan_submit_state submit;
		struct {
			u64 lo;
			u64 hi;
		} phys_sys_ranges[256]; /* coalesced physical-SYS DMA ranges pinned by this channel (Astra R6/R7 #10) */
		u32 phys_sys_cnt;
		bool phys_sys_overflow;
		struct {
			u64 lo;
			u64 hi;
		} ctrl_sys_ranges[16]; /* actual multi-page sysmem descriptor ranges from alloc_chan (Astra R6 #10) */
		u32 ctrl_sys_cnt;
		bool ctrl_sys_overflow;
		u8 guest_pdb[8];
		u32 pdb_epoch;         /* pdb_lock-protected authoritative PDB change epoch (Astra R8 #3) */
		u64 mirror_pd3_dma;
		u64 pd3_cache[4];
		u32 pd3_cache_gen;
		u32 pd3_cache_pdb_epoch;
	} chans[256];
	struct {
		bool active;
		u32 hc;
		u32 hp;
		u32 ho;
	} tsgs[128];
	u32 emul_golden_hc;
	u32 emul_golden_ho;
	struct work_struct shadow_rescan_work;
	bool rescan_work_stop;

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
	struct list_head ce_pre_overlays; /* host-exclusive monotonic PT overlays during pre-sync (Astra R4 #8) */
	u32 pt_node_count;
	atomic_t pt_vram_dirty;
	bool has_sys_pt;
	bool pt_any_changed;
	u64 pt_mirror_gen;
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

	/* PR #4: Host-owned physical-CE shadow channels & lifetime tracking */
	atomic_t shadow_chan_cnt;
	struct list_head shadow_confirmed_free;  /* protected by chan_lock: confirmed destroyed in FW */
	struct list_head shadow_unresolved_free; /* protected by chan_lock: ambiguous FW ownership */
	u32 rpc_alloc_guest_hc;                  /* protected by pin_lock: guest root of active ALLOC */
	struct vgpu_db_lat_hist prof_db_lat;
	u64 prof_shadow_copied_bytes;
	u64 prof_shadow_stalls;
	u32 prof_shadow_peak_pb_dw;
	u32 prof_shadow_peak_gpe;
	size_t prof_shadow_max_retained_bytes;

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

struct vgpu_meta_pin_entry {
	struct hlist_node hnode;
	struct list_head lnode;
	u64 iova;
	struct page *page;
	u32 refcnt;
};

struct vgpu_pt_node {
	struct hlist_node hnode;
	struct list_head lnode;
	struct vgpu_pt_node *parent;
	struct vgpu_meta_pin_entry *meta_pin; /* read-only 4 KiB VFIO pin when guest_sys */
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

struct vgpu_ce_staged_pre {
	struct list_head lnode;
	u64 owner_seq;
	u32 chan_idx;
	u64 chan_incarnation;
	u64 h_pa;
	size_t len;
	u8 *data;
	u8 *old_data; /* VRAM snapshot at validation time for monotonic 0->valid check (Astra R4 #8) */
};

#define VGPU_PT_MAX_NODES 16384u

static int mdev_guest_mem_rw(struct vgpu_rs_mdev *m, u64 pa, bool is_sys,
			     void *buf, size_t len, bool write);
static int mdev_gmmu_v2_walk_once(struct vgpu_rs_mdev *m, u64 pd3e, u64 va,
				  bool is_bar, u32 gen, u64 *out_pa, bool *out_sys,
				  bool *out_gen_changed);
static int mdev_bar_gmmu_walk(struct vgpu_rs_mdev *m, bool is_bar2, u64 va,
			      u64 *out_pa, bool *out_sys);
static void mdev_rpc_note_alloc_sys_range_locked(struct vgpu_rs_mdev *m, u64 gpa, u64 len);
static bool mdev_interval_overlaps(u64 lo, u64 hi, u64 u_lo, u64 u_hi);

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
static bool g_golden_quarantined; /* firmware-visible buffers kept allocated until unload (Astra R3 #11) */
static u32 g_golden_owner_vm_id;
static DEFINE_MUTEX(g_golden_lock);
static struct {
	u16 bid;
	bool is_sys;
	u64 gpa;
	u64 host_dma;
	u64 sz;
	void *pf_cpu;      /* PF-owned coherent buffer for SYS golden capture (never mapped to VM) */
	dma_addr_t pf_dma;
	u64 pf_vram_pa;    /* PF-owned VRAM capture address outside FbHeap (never mapped to VM) */
	size_t pf_sz;
	bool fw_visible;   /* true once sent to GSP-RM; never freed until confirmed FW stop (Astra R4 #11) */
	u32 nz_dw;         /* non-zero dword count; 0 means leave guest buffer intact */
	size_t snap_len;   /* immutable allocated byte length of data (Astra #7) */
	void *data;
} g_golden_bufs[3]; /* bid 9 (PRIV_ACCESS_MAP), 10 (GLOBAL_BUNDLE_CB), 11 (GLOBAL_PAGEPOOL) */

static void mdev_golden_reset_unlocked(struct vgpu_rs_dev *d, bool force_hw_stopped);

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

static bool mdev_slice_lease_valid(struct vgpu_rs_mdev *m)
{
	if (!m || !m->parent || !m->slice.size)
		return false;
	return mdev_fbheap_in_slice(m->parent, &m->slice, m->slice.base, m->slice.size);
}

static bool mdev_retire_completed_fences_locked(struct vgpu_rs_mdev *m);

static bool mdev_push_pending_fence(struct vgpu_rs_mdev *m, u32 chan_idx,
				    u64 chan_incarnation, u64 uaddr,
				    bool userd_sys, u32 entries, u32 put_target,
				    bool sem_valid, u64 sem_pa, bool sem_sys,
				    u32 sem_val, bool dirty_full,
				    const u64 *pages, u32 page_cnt,
				    u64 overlay_seq, bool unapplied_pt)
{
	struct vgpu_pending_fence pf;
	uint32_t slot = 0u;
	u32 k;

	lockdep_assert_held(&m->chan_lock);
	if (!m->fence_q)
		return false;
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
	if (vgpu_fence_queue_push(m->fence_q, &pf, &slot) == VGPU_OK) {
		if (slot < ARRAY_SIZE(m->fence_overlay_seq)) {
			m->fence_overlay_seq[slot] = overlay_seq;
			m->fence_unapplied_pt[slot] = unapplied_pt;
		}
		return true;
	}
	/* Queue full: try retiring completed entries first, then retry once (Astra #9). */
	if (mdev_retire_completed_fences_locked(m) &&
	    vgpu_fence_queue_push(m->fence_q, &pf, &slot) == VGPU_OK) {
		if (slot < ARRAY_SIZE(m->fence_overlay_seq)) {
			m->fence_overlay_seq[slot] = overlay_seq;
			m->fence_unapplied_pt[slot] = unapplied_pt;
		}
		return true;
	}
	return false;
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

static bool mdev_revoke_bar1_hw(struct vgpu_rs_mdev *m);
static int mdev_sync_bar1_hw(struct vgpu_rs_mdev *m);
static void mdev_mark_bar1_mapped_pts_dirty(struct vgpu_rs_mdev *m);
static bool mdev_wait_or_run_pf_stop(struct vgpu_rs_dev *d);

static DEFINE_SPINLOCK(g_dma_quarantine_lock);
static LIST_HEAD(g_dma_quarantined_pins);
static LIST_HEAD(g_dma_quarantined_runs);
static LIST_HEAD(g_dma_quarantined_pts);
static LIST_HEAD(g_dma_quarantined_contigs);
static struct pci_dev *g_dma_quarantine_pdev;
static bool g_dma_quarantine_mod_pinned;

/* Acquire and verify the single persistent module + pci_dev reference BEFORE
 * publishing any entry to the global quarantine lists (called from VFIO close
 * or dma_unmap while VFIO holds a live module reference, Astra R12 #10). */
static bool mdev_quarantine_ensure_owner(struct vgpu_rs_dev *d)
{
	unsigned long flags;
	bool have_pin;

	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	have_pin = g_dma_quarantine_mod_pinned;
	if (!g_dma_quarantine_pdev && d && d->pdev)
		g_dma_quarantine_pdev = pci_dev_get(d->pdev);
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
	if (have_pin)
		return true;

	if (!try_module_get(THIS_MODULE)) {
		pr_err("vgpu_rs: failed to acquire module reference for DMA quarantine\n");
		return false;
	}
	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	if (g_dma_quarantine_mod_pinned) {
		spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
		module_put(THIS_MODULE);
		return true;
	}
	g_dma_quarantine_mod_pinned = true;
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
	return true;
}

static bool mdev_hw_admitted_locked(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m ? m->parent : NULL;

	if (!m || !d)
		return false;
	if (m->teardown_quarantined)
		return false;
	if (READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)
		return false;
	if (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE)
		return false;
	return true;
}

/* Acquire a real driver-owned FOLL_PIN via Linux 7.0 folio_add_pins() BEFORE
 * installing any DMA mapping, rejecting reserved/zone-device/zero/unpinned
 * pages upfront so catastrophic PF-stop failure can discharge VFIO's external
 * pin without losing Linux DMA-pin semantics (Astra R11/R12 #10). */
static int mdev_acquire_drv_dma_pin(struct page *page)
{
	struct folio *folio;

	if (!page || PageReserved(page) || is_zone_device_page(page))
		return -EOPNOTSUPP;
	folio = page_folio(page);
	if (is_zero_folio(folio) || !folio_maybe_dma_pinned(folio))
		return -EOPNOTSUPP;
	return folio_add_pins(folio, 1);
}

static void mdev_release_drv_dma_pin(struct page *page)
{
	if (page)
		unpin_user_page(page);
}

static void mdev_quarantine_pin_entry(struct vgpu_pin_entry *pe)
{
	unsigned long flags;

	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	list_add_tail(&pe->lnode, &g_dma_quarantined_pins);
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
}

static void mdev_quarantine_run_entry(struct vgpu_run_entry *re)
{
	unsigned long flags;

	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	list_add_tail(&re->lnode, &g_dma_quarantined_runs);
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
}

static void mdev_quarantine_pt_entry(struct vgpu_pt_node *pt)
{
	unsigned long flags;

	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	list_add_tail(&pt->lnode, &g_dma_quarantined_pts);
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
}

static void mdev_quarantine_contig_entry(struct vgpu_contig_entry *ce)
{
	unsigned long flags;

	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	list_add_tail(&ce->lnode, &g_dma_quarantined_contigs);
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);
}

static int guest_post_status_record(struct vgpu_rs_mdev *m, u32 function,
				    u32 rpc_result, u32 rpc_seq,
				    const void *payload, size_t payload_len)
{
	size_t total_len = 0;
	u32 elem_count, i;
	int rc;

	if (!READ_ONCE(m->queue_linked) || !m->rpc_frame_buf)
		return -ENODEV;

	/* Keep status delivery independent of BAR1 programming on error/quarantine paths;
	 * on normal success replies, put optional BAR1 sync behind hardware admission (Astra R8 #4, R11 #10). */
	if (rpc_result == 0u && mdev_bar1_needs_sync(m) &&
	    READ_ONCE(m->bar2_pd3e) && !READ_ONCE(m->bar1_revoked)) {
		bool admitted;

		mutex_lock(&m->chan_lock);
		admitted = mdev_hw_admitted_locked(m);
		if (admitted)
			m->active_doorbells++;
		mutex_unlock(&m->chan_lock);
		if (admitted) {
			(void)mdev_sync_bar1_hw(m);
			mutex_lock(&m->chan_lock);
			if (m->active_doorbells > 0u)
				m->active_doorbells--;
			if (m->active_doorbells == 0u)
				wake_up_all(&m->doorbell_wq);
			mutex_unlock(&m->chan_lock);
		}
	}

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

static void mdev_shadow_record_stats_locked(struct vgpu_rs_mdev *m,
					    const struct vgpu_ce_shadow_chan *sc)
{
	struct vgpu_ce_shadow_stats st;

	if (!m || !sc || !sc->ring)
		return;
	if (vgpu_ce_shadow_stats_v1(sc->ring, &st) != VGPU_OK)
		return;
	m->prof_shadow_copied_bytes += st.total_copied_bytes;
	m->prof_shadow_stalls += st.total_stalls;
	if (st.peak_pb_used_dw > m->prof_shadow_peak_pb_dw)
		m->prof_shadow_peak_pb_dw = st.peak_pb_used_dw;
	if (st.peak_gpe_used > m->prof_shadow_peak_gpe)
		m->prof_shadow_peak_gpe = st.peak_gpe_used;
}

static void mdev_shadow_clear_hw_maps(struct vgpu_ce_shadow_chan *sc)
{
	if (!sc)
		return;
	if (sc->priv_pd3_cpu)
		memset(sc->priv_pd3_cpu, 0, PAGE_SIZE);
	if (sc->priv_pt_cpu)
		memset(sc->priv_pt_cpu, 0, PAGE_SIZE);
	if (sc->hw_inst_cpu)
		memset((u8 *)sc->hw_inst_cpu + 0x200u, 0, 8u);
	sc->priv_vas_installed = false;
}

static void mdev_note_unresolved_shadow_stats_locked(struct vgpu_rs_mdev *m)
{
	struct vgpu_ce_shadow_chan *sc;
	u32 cnt = 0;
	size_t bytes = 0;

	lockdep_assert_held(&m->chan_lock);
	list_for_each_entry(sc, &m->shadow_unresolved_free, lnode) {
		cnt++;
		bytes += sc->total_dma_bytes;
	}
	vgpu_fault_note_unresolved_shadow(cnt, bytes);
}

static void mdev_detach_chan_shadow_locked(struct vgpu_rs_mdev *m,
					   struct vgpu_guest_chan *ch,
					   bool fw_confirmed)
{
	struct vgpu_ce_shadow_chan *sc;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->shadow)
		return;
	sc = ch->shadow;
	ch->shadow = NULL;
	ch->is_shadowed = false;
	mdev_shadow_record_stats_locked(m, sc);
	mdev_shadow_clear_hw_maps(sc);
	sc->fw_unresolved = !fw_confirmed;
	if (fw_confirmed)
		list_add_tail(&sc->lnode, &m->shadow_confirmed_free);
	else
		list_add_tail(&sc->lnode, &m->shadow_unresolved_free);
	mdev_note_unresolved_shadow_stats_locked(m);
}

static void mdev_revoke_shadows_locked(struct vgpu_rs_mdev *m, bool revoke_active_shadows)
{
	struct vgpu_ce_shadow_chan *sc;
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (!m->chans[ci].shadow)
			continue;
		if (revoke_active_shadows)
			mdev_shadow_clear_hw_maps(m->chans[ci].shadow);
		else
			vgpu_ce_shadow_clear_guest_vas(m->chans[ci].shadow);
	}
	list_for_each_entry(sc, &m->shadow_confirmed_free, lnode)
		mdev_shadow_clear_hw_maps(sc);
	list_for_each_entry(sc, &m->shadow_unresolved_free, lnode)
		mdev_shadow_clear_hw_maps(sc);
	dma_wmb();
}

static void mdev_dispose_shadow_list_locked(struct vgpu_rs_mdev *m,
					    struct list_head *head,
					    bool allow_dma_release,
					    bool owner_ok)
{
	struct vgpu_ce_shadow_chan *sc, *sc_tmp;
	size_t retained = 0;

	lockdep_assert_held(&m->chan_lock);
	list_for_each_entry_safe(sc, sc_tmp, head, lnode) {
		list_del_init(&sc->lnode);
		if (allow_dma_release) {
			vgpu_ce_shadow_free_isolated(sc);
		} else {
			retained += sc->total_dma_bytes;
			if (owner_ok)
				vgpu_ce_shadow_quarantine_handoff(sc);
		}
	}
	if (retained > m->prof_shadow_max_retained_bytes)
		m->prof_shadow_max_retained_bytes = retained;
}

static void mdev_dispose_confirmed_shadows_locked(struct vgpu_rs_mdev *m,
						  bool allow_dma_release,
						  bool owner_ok)
{
	mdev_dispose_shadow_list_locked(m, &m->shadow_confirmed_free,
					allow_dma_release, owner_ok);
	mdev_note_unresolved_shadow_stats_locked(m);
}

static void mdev_dispose_all_shadows_locked(struct vgpu_rs_mdev *m,
					    bool allow_dma_release,
					    bool owner_ok)
{
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].shadow)
			mdev_detach_chan_shadow_locked(m, &m->chans[ci], allow_dma_release);
	}
	mdev_dispose_shadow_list_locked(m, &m->shadow_confirmed_free,
					allow_dma_release, owner_ok);
	mdev_dispose_shadow_list_locked(m, &m->shadow_unresolved_free,
					allow_dma_release, owner_ok);
	mdev_note_unresolved_shadow_stats_locked(m);
}

static bool mdev_has_any_shadow_locked(struct vgpu_rs_mdev *m)
{
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	if (!list_empty(&m->shadow_confirmed_free) ||
	    !list_empty(&m->shadow_unresolved_free))
		return true;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].shadow)
			return true;
	}
	return false;
}

/* Expects m->chan_lock held (strict lock order: chan_lock -> pt_lock -> pin_lock,
 * Astra Round-2 #4). Drives ReleaseMachine from PreemptConfirmed through SysUnpinned,
 * checking every return code and never repeating already-completed transitions. */
static void mdev_unpin_all_locked(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pin_entry *pe, *pe_tmp;
	struct vgpu_meta_pin_entry *me, *me_tmp;
	struct vgpu_run_entry *re, *re_tmp;
	struct vgpu_pt_node *pt, *pt_tmp;
	struct vgpu_contig_entry *ce, *ce_tmp;

	lockdep_assert_held(&m->chan_lock);

	{
		unsigned long pflags;
		u32 ci;
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			if (m->chans[ci].shadow)
				mdev_detach_chan_shadow_locked(m, &m->chans[ci], true);
		}
		spin_lock_irqsave(&m->pdb_lock, pflags);
		memset(m->chans, 0, sizeof(m->chans));
		spin_unlock_irqrestore(&m->pdb_lock, pflags);
		memset(m->set_pd3, 0, sizeof(m->set_pd3));
		if (m->fence_q)
			(void)vgpu_fence_queue_reset(m->fence_q);
		memset(m->fence_overlay_seq, 0, sizeof(m->fence_overlay_seq));
		memset(m->fence_unapplied_pt, 0, sizeof(m->fence_unapplied_pt));
		m->mmu_flush_pending = false;
	}

	/* Revoke all host mirror PTEs (including BAR1 sub-aperture and shadow fetch
	 * tables) and flush physical GPU TLB before freeing DMA pages (Astra #9, PR #4). */
	mutex_lock(&m->pt_lock);
	mdev_revoke_shadows_locked(m, true);
	{
		struct vgpu_bar1_slot bslot;
		bool bar1_wr_ok = true;
		if (mdev_bar1_slot_info(d, m->bar1_slot, &bslot)) {
			memset(m->bar1_pd0_cache, 0, (size_t)bslot.pd0_bytes);
			memset(m->bar1_pt_hash, 0, (size_t)bslot.pd0_bytes);
			if (vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache,
						 (size_t)bslot.pd0_bytes, true) != 0)
				bar1_wr_ok = false;
		}
		if (!bar1_wr_ok)
			m->teardown_quarantined = true;
	}
	bitmap_zero(m->bar1_4k_bloom, 65536);
	m->bar1_2m_cnt = 0;
	m->bar1_has_mapped_vram = false;
	list_for_each_entry(pt, &m->pt_list, lnode) {
		if (pt->cpu)
			memset(pt->cpu, 0, 4096);
	}
	wmb();
	if (m->rel_fsm) {
		u32 st = vgpu_release_state(m->rel_fsm);
		if (st == VGPU_REL_STATE_PREEMPT_CONFIRMED) {
			if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_MARK_LEAVES_CLEARED, 1) != VGPU_OK) {
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
			}
		} else if (st < VGPU_REL_STATE_LEAVES_CLEARED || st == VGPU_REL_STATE_QUARANTINED) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
		}
	}
	{
		bool inv_ok = (!m->teardown_quarantined &&
			       !READ_ONCE(d->pf_fatal_reset) &&
			       READ_ONCE(d->pf_stop_state) == VGPU_PF_STOP_RUNNING &&
			       mdev_flush_phys_mmu(d) == 0);
		unsigned long bflags;

		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_mark_revoked(&m->bar1_sync, inv_ok ? 1u : 0u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		if (!inv_ok)
			m->teardown_quarantined = true;
		if (m->rel_fsm) {
			if (vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_LEAVES_CLEARED) {
				if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_INVALIDATE,
						      inv_ok ? 1u : 0u) != VGPU_OK)
					m->teardown_quarantined = true;
			}
			if (vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_TLB_INVALIDATED) {
				if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_VAS_FREED,
						      (!m->teardown_quarantined && inv_ok) ? 1u : 0u) != VGPU_OK)
					m->teardown_quarantined = true;
			}
		}
	}

	if (m->teardown_quarantined ||
	    READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING ||
	    (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm))) {
		pr_err("vgpu_rs[vm%u]: teardown quarantined (unconfirmed GPU drain/TLB flush or PF stop) — retaining DMA mappings to prevent UAF\n",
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
	{
		struct vgpu_ce_staged_pre *spre, *spre_tmp;
		list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
			list_del(&spre->lnode);
			kfree(spre->old_data);
			kfree(spre->data);
			kfree(spre);
		}
	}
	m->pt_node_count = 0;
	m->has_sys_pt = false;
	mdev_dispose_all_shadows_locked(m, true, true);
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
	atomic_inc(&m->va_tlb_gen);
	atomic_inc(&m->bar_tlb_gen);
	atomic_set(&m->pt_vram_dirty, 1);
	mutex_unlock(&m->pt_lock);

	mutex_lock(&m->pin_lock);
	list_for_each_entry_safe(pe, pe_tmp, &m->pin_list, lnode) {
		hlist_del(&pe->hnode);
		list_del(&pe->lnode);
		dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
		mdev_release_drv_dma_pin(pe->page);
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
		if (re->pages && re->npages > 0u)
			unpin_user_pages(re->pages, re->npages);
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
	list_for_each_entry_safe(me, me_tmp, &m->meta_pin_list, lnode) {
		hlist_del(&me->hnode);
		list_del(&me->lnode);
		vfio_unpin_pages(&m->vdev, me->iova, 1);
		kfree(me);
	}
	m->meta_pin_count = 0;
	mutex_unlock(&m->pin_lock);
	if (m->rel_fsm && vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_VAS_FREED) {
		if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_MARK_SYS_UNPINNED, 1) != VGPU_OK) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
		}
	}
}

static int mdev_pin_gpa_ex(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma,
			   bool *out_in_2m_run, bool record_alloc)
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

	if (atomic_read(&m->open_count) <= 0 ||
	    READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)
		return -ENODEV;

	mutex_lock(&m->pin_lock);
	/* Reject new pins overlapping an active VFIO unmap invalidation window (Astra R8 #10). */
	if (m->unmap_inval_active &&
	    mdev_interval_overlaps(iova, iova + PAGE_SIZE,
				   m->unmap_inval_lo, m->unmap_inval_hi)) {
		mutex_unlock(&m->pin_lock);
		return -EBUSY;
	}
	/* Fast path 1: O(1) hit in aligned 2 MiB coalesced IOMMU run cache */
	hlist_for_each_entry(re, &m->run_ht[rbkt], hnode) {
		if (re->iova == base2m && re->npages == 512u) {
			if (record_alloc && m->rpc_alloc_inflight)
				mdev_rpc_note_alloc_sys_range_locked(m, iova, PAGE_SIZE);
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
			if (record_alloc && m->rpc_alloc_inflight)
				mdev_rpc_note_alloc_sys_range_locked(m, iova, PAGE_SIZE);
			*out_dma = (u64)pe->dma + pg_off;
			if (out_in_2m_run)
				*out_in_2m_run = false;
			mutex_unlock(&m->pin_lock);
			return 0;
		}
	}

	/* Slow path A: lazily pin and IOMMU-coalesce the enclosing aligned 2 MiB
	 * guest RAM block via dma_map_sgtable so AMD-Vi/VT-d installs a single
	 * contiguous ascending 2 MiB IOVA (and 2 MiB IOMMU hugepage on THP RAM).
	 * Skip 2 MiB coalescing if the enclosing 2 MiB block overlaps an active
	 * VFIO unmap invalidation window (fall through to 4 KiB pin, Astra R8 #10). */
	if (!(m->unmap_inval_active &&
	      mdev_interval_overlaps(base2m, base2m + (2ULL << 20),
				     m->unmap_inval_lo, m->unmap_inval_hi))) {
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
				u32 drv_pinned = 0;

				while (drv_pinned < 512u) {
					if (mdev_acquire_drv_dma_pin(pages[drv_pinned]) != 0)
						break;
					drv_pinned++;
				}
				if (drv_pinned == 512u) {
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
									if (record_alloc && m->rpc_alloc_inflight)
										mdev_rpc_note_alloc_sys_range_locked(m, iova, PAGE_SIZE);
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
				if (drv_pinned > 0u)
					unpin_user_pages(pages, drv_pinned);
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
	rc = mdev_acquire_drv_dma_pin(pg);
	if (rc) {
		vfio_unpin_pages(&m->vdev, iova, 1);
		mutex_unlock(&m->pin_lock);
		return rc;
	}
	dma = dma_map_page(&d->pdev->dev, pg, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
	if (dma_mapping_error(&d->pdev->dev, dma)) {
		mdev_release_drv_dma_pin(pg);
		vfio_unpin_pages(&m->vdev, iova, 1);
		mutex_unlock(&m->pin_lock);
		return -EIO;
	}
	pe = kzalloc(sizeof(*pe), GFP_KERNEL);
	if (!pe) {
		dma_unmap_page(&d->pdev->dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
		mdev_release_drv_dma_pin(pg);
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
	if (record_alloc && m->rpc_alloc_inflight)
		mdev_rpc_note_alloc_sys_range_locked(m, iova, PAGE_SIZE);
	*out_dma = (u64)dma + pg_off;
	if (out_in_2m_run)
		*out_in_2m_run = false;
	mutex_unlock(&m->pin_lock);
	return 0;
}

static int mdev_pin_gpa(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma)
{
	return mdev_pin_gpa_ex(m, gpa, out_dma, NULL, false);
}

static int mdev_pin_gpa_alloc(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma)
{
	return mdev_pin_gpa_ex(m, gpa, out_dma, NULL, true);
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
				  const char *tag, bool record_alloc, u64 *out_dma)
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
	rc = mdev_pin_gpa_ex(m, first_pg, &hpa0, NULL, record_alloc);
	if (rc)
		return rc;
	for (p = 1ULL; p < npages; p++) {
		u64 hpa = 0;
		rc = mdev_pin_gpa_ex(m, first_pg + (p << 12), &hpa, NULL, record_alloc);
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

/* -------------------------------------------------------------------------
 * Verus-verified GA102 GMMU v2 5-level VAS mirror (guest PDB -> host DMA PDB)
 * ------------------------------------------------------------------------- */

static u32 mdev_pt_hash(u64 guest_pa, bool guest_sys, u8 level)
{
	return (u32)(((guest_pa >> 12) ^ (guest_pa >> 20) ^ ((u64)level << 4) ^ (u64)guest_sys) & 255u);
}

static u32 mdev_meta_pin_hash(u64 iova)
{
	return (u32)(((iova >> 12) ^ (iova >> 20)) & 255u);
}

/* Acquire a shared, read-only 4 KiB external VFIO pin for a guest SYS page-table
 * metadata page (NO device DMA mapping, NO 2 MiB coalescing, NO IOMMU_WRITE).
 * Safe under canonical pt_lock -> pin_lock order (Astra PR #4 Round-5 #2/#3). */
static int mdev_meta_pin_acquire(struct vgpu_rs_mdev *m, u64 gpa,
				 struct vgpu_meta_pin_entry **out_me)
{
	u64 iova = gpa & ~0xfffULL;
	u32 bkt = mdev_meta_pin_hash(iova);
	struct vgpu_meta_pin_entry *me;
	struct page *pg = NULL;
	int rc;

	mutex_lock(&m->pin_lock);
	if (m->unmap_inval_active &&
	    mdev_interval_overlaps(iova, iova + PAGE_SIZE,
				   m->unmap_inval_lo, m->unmap_inval_hi)) {
		mutex_unlock(&m->pin_lock);
		return -EAGAIN;
	}
	hlist_for_each_entry(me, &m->meta_pin_ht[bkt], hnode) {
		if (me->iova == iova) {
			me->refcnt++;
			if (out_me)
				*out_me = me;
			mutex_unlock(&m->pin_lock);
			return 0;
		}
	}
	me = kzalloc(sizeof(*me), GFP_KERNEL);
	if (!me) {
		mutex_unlock(&m->pin_lock);
		return -ENOMEM;
	}
	rc = vfio_pin_pages(&m->vdev, iova, 1, IOMMU_READ, &pg);
	if (rc != 1 || !pg) {
		kfree(me);
		mutex_unlock(&m->pin_lock);
		return rc < 0 ? rc : -EFAULT;
	}
	if (PageReserved(pg) || is_zone_device_page(pg)) {
		vfio_unpin_pages(&m->vdev, iova, 1);
		kfree(me);
		mutex_unlock(&m->pin_lock);
		return -EOPNOTSUPP;
	}
	me->iova = iova;
	me->page = pg;
	me->refcnt = 1u;
	hlist_add_head(&me->hnode, &m->meta_pin_ht[bkt]);
	list_add_tail(&me->lnode, &m->meta_pin_list);
	m->meta_pin_count++;
	if (out_me)
		*out_me = me;
	mutex_unlock(&m->pin_lock);
	return 0;
}

static void mdev_meta_pin_release(struct vgpu_rs_mdev *m, u64 gpa)
{
	u64 iova = gpa & ~0xfffULL;
	u32 bkt = mdev_meta_pin_hash(iova);
	struct vgpu_meta_pin_entry *me;

	mutex_lock(&m->pin_lock);
	hlist_for_each_entry(me, &m->meta_pin_ht[bkt], hnode) {
		if (me->iova == iova) {
			if (me->refcnt > 1u) {
				me->refcnt--;
			} else {
				hlist_del(&me->hnode);
				list_del(&me->lnode);
				vfio_unpin_pages(&m->vdev, me->iova, 1);
				kfree(me);
				if (m->meta_pin_count > 0u)
					m->meta_pin_count--;
			}
			break;
		}
	}
	mutex_unlock(&m->pin_lock);
}

static struct vgpu_pt_node *mdev_pt_get_or_alloc(struct vgpu_rs_mdev *m,
						 u64 guest_pa, bool guest_sys, u8 level)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 bkt = mdev_pt_hash(guest_pa, guest_sys, level);
	struct vgpu_pt_node *node;
	struct vgpu_meta_pin_entry *meta_pin = NULL;
	void *cpu;
	dma_addr_t dma = 0;

	hlist_for_each_entry(node, &m->pt_ht[bkt], hnode) {
		if (node->guest_pa == guest_pa &&
		    node->guest_sys == guest_sys &&
		    node->level == level) {
			if (guest_sys && !node->meta_pin) {
				if (mdev_meta_pin_acquire(m, guest_pa, &meta_pin) != 0)
					return NULL;
				node->meta_pin = meta_pin;
			}
			return node;
		}
	}
	/* Check node capacity and allocate host mirror resources BEFORE acquiring
	 * any read-only VFIO metadata pin so rejected nodes leave the VFIO pin
	 * count completely unchanged (Astra PR #4 Round-5 #3). */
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
	if (guest_sys) {
		if (mdev_meta_pin_acquire(m, guest_pa, &meta_pin) != 0) {
			dma_free_coherent(&d->pdev->dev, 4096, cpu, dma);
			kfree(node);
			return NULL;
		}
	}
	memset(cpu, 0, 4096);
	node->guest_pa = guest_pa;
	node->guest_sys = guest_sys;
	node->level = level;
	node->meta_pin = meta_pin;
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
				if ((node->level & 0x7fu) <= 2u)
					node->child_dirty = true;
			}
		}
	}
}

/* Deleted: mdev_read_pt_cached replaced by zero-kmalloc mdev_vas_read_guest_cb. */

static bool mdev_pt_reverse_dma(struct vgpu_rs_mdev *m, u64 dma_pa, u8 level,
				u64 *out_guest_pa, bool *out_guest_sys)
{
	struct vgpu_pt_node *node;
	mutex_lock(&m->pt_lock);
	list_for_each_entry(node, &m->pt_list, lnode) {
		if ((u64)node->dma == dma_pa && (node->level & 0x7fu) == level) {
			*out_guest_pa = node->guest_pa;
			*out_guest_sys = node->guest_sys;
			mutex_unlock(&m->pt_lock);
			return true;
		}
	}
	mutex_unlock(&m->pt_lock);
	return false;
}

static const u64 *mdev_pt_find_cpu_by_dma_locked(struct vgpu_rs_mdev *m, u64 dma_pa, u8 level)
{
	struct vgpu_pt_node *node;

	lockdep_assert_held(&m->pt_lock);
	list_for_each_entry(node, &m->pt_list, lnode) {
		if ((u64)node->dma == dma_pa && (node->level & 0x7fu) == level)
			return (const u64 *)node->cpu;
	}
	return NULL;
}

/* Downgrade any already-mirrored writable VID leaf PTE overlapping a newly
 * allocated channel's inst_base to READ_ONLY in-place + flush MMU (Astra #6). */
static int mdev_protect_inst_base_ptes(struct vgpu_rs_mdev *m, u64 inst_base)
{
	struct vgpu_pt_node *node;
	u64 target_lo = m->slice.base + inst_base;
	u64 target_hi = target_lo + 0x1000ULL;
	bool changed = false;
	int rc = 0;

	if (!inst_base)
		return 0;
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
	if (mdev_bar1_is_synced(m)) {
		int brc = mdev_sync_bar1_hw(m);
		if (brc != 0)
			rc = brc;
	}
	if (changed) {
		int frc = mdev_flush_phys_mmu(m->parent);
		if (frc != 0) {
			m->teardown_quarantined = true;
			rc = frc;
		}
	}
	return rc;
}

/* Snapshot active VID channel inst_base addresses under pdb_lock for Astra C1 checks. */
static u32 mdev_snapshot_inst_bases(struct vgpu_rs_mdev *m, u64 *dst, u32 cap)
{
	unsigned long flags;
	u32 ci, cnt = 0;

	spin_lock_irqsave(&m->pdb_lock, flags);
	for (ci = 0; ci < ARRAY_SIZE(m->chans) && cnt < cap; ci++) {
		const struct vgpu_guest_chan *ch = &m->chans[ci];
		if (!ch->active || ch->inst_is_sys || !ch->inst_base)
			continue;
		dst[cnt++] = ch->inst_base;
	}
	spin_unlock_irqrestore(&m->pdb_lock, flags);
	return cnt;
}

static int32_t mdev_read_guest_cb(void *ctx, uint64_t pa, uint32_t is_sys,
				  uint8_t *dst, size_t len)
{
	struct vgpu_rs_mdev *m = (struct vgpu_rs_mdev *)ctx;
	return mdev_guest_mem_rw(m, pa, is_sys != 0u, dst, len, false);
}

static u64 mdev_encode_sys_pde4k(u64 guest_pde, dma_addr_t child_dma)
{
	return (guest_pde & 0xfff00000000000f8ULL) | (1ULL << 3) | (2ULL << 1) |
	       (((u64)child_dma >> 4) & 0x000fffffffffff00ULL);
}

static int32_t mdev_vas_acquire_cb(void *ctx, uint64_t guest_pa, uint32_t is_sys,
				   uint8_t level, uint64_t parent_hdl,
				   struct vgpu_vas_pt_info *out_info)
{
	struct vgpu_rs_mdev *m = (struct vgpu_rs_mdev *)ctx;
	struct vgpu_pt_node *parent_node = (struct vgpu_pt_node *)(uintptr_t)parent_hdl;
	struct vgpu_pt_node *node;

	node = mdev_pt_get_or_alloc(m, guest_pa, is_sys != 0u, level);
	if (!node)
		return -ENOMEM;
	if (parent_node) {
		if (node->parent && node->parent != parent_node)
			node->multi_parent = true;
		node->parent = parent_node;
	}
	out_info->hdl = (uint64_t)(uintptr_t)node;
	out_info->host_dma = (uint64_t)node->dma;
	out_info->dirty = node->dirty ? 1u : 0u;
	out_info->child_dirty = node->child_dirty ? 1u : 0u;
	out_info->has_sys_desc = node->has_sys_desc ? 1u : 0u;
	out_info->gcopy_valid = node->gcopy_valid ? 1u : 0u;
	out_info->hash_valid = node->hash_valid ? 1u : 0u;
	out_info->reserved_slot = node->reserved_slot;
	out_info->last_hash = node->last_hash;
	return 0;
}

/* Apply host-exclusive monotonic (live==0 -> valid) CE PT overlays ONLY in host
 * RAM before Verus VAS translation — NEVER writes guest VRAM, and covers ALL
 * 5 GMMU levels including PD3 root snapshots (Astra R4 #8 & R5 #8). */
static bool mdev_apply_ce_pre_overlays_locked(struct vgpu_rs_mdev *m, u64 guest_pa,
					      u64 *dst_u64, size_t count_u64)
{
	struct vgpu_ce_staged_pre *spre;
	u64 node_lo = guest_pa;
	u64 node_hi = node_lo + (u64)(count_u64 * sizeof(u64));
	bool any_overlaid = false;

	if (list_empty(&m->ce_pre_overlays))
		return false;
	list_for_each_entry(spre, &m->ce_pre_overlays, lnode) {
		u64 g_lo, g_hi, ov_lo, ov_hi, cur;
		if (spre->h_pa < m->slice.base)
			continue;
		g_lo = spre->h_pa - m->slice.base;
		if (g_lo >= m->slice.size || spre->len > m->slice.size - g_lo)
			continue;
		g_hi = g_lo + (u64)spre->len;
		if (g_lo >= node_hi || g_hi <= node_lo)
			continue;
		ov_lo = max(g_lo, node_lo);
		ov_hi = min(g_hi, node_hi);
		for (cur = ov_lo; cur + 8ULL <= ov_hi; cur += 8ULL) {
			size_t s_off = (size_t)(cur - g_lo);
			size_t slot = (size_t)((cur - node_lo) >> 3);
			u64 old_w = get_unaligned_le64(spre->old_data + s_off);
			u64 new_w = get_unaligned_le64(spre->data + s_off);
			if (slot < count_u64 && dst_u64[slot] == 0ULL &&
			    old_w == 0ULL && (new_w & 7ULL) != 0ULL) {
				dst_u64[slot] = new_w;
				any_overlaid = true;
			}
		}
	}
	return any_overlaid;
}

static int32_t mdev_vas_read_guest_cb(void *ctx, uint64_t hdl, uint64_t *dst_u64,
				      size_t count_u64)
{
	struct vgpu_rs_mdev *m = (struct vgpu_rs_mdev *)ctx;
	struct vgpu_pt_node *node = (struct vgpu_pt_node *)(uintptr_t)hdl;
	size_t sz = count_u64 * sizeof(u64);
	int rc;

	if (!node)
		return -EINVAL;
	if (node->guest_sys) {
		size_t pg_off = (size_t)(node->guest_pa & 0xfffULL);
		if (!node->meta_pin || !node->meta_pin->page ||
		    sz > PAGE_SIZE || pg_off > PAGE_SIZE - sz)
			return -EIO;
		memcpy_from_page((char *)dst_u64, node->meta_pin->page, pg_off, sz);
		rc = 0;
	} else if (node->gcopy) {
		if (!node->gcopy_valid || node->dirty) {
			if (mdev_guest_mem_rw(m, node->guest_pa, false, node->gcopy, sz, false))
				return -EIO;
			node->gcopy_valid = true;
			node->dirty = false;
		}
		memcpy(dst_u64, node->gcopy, sz);
		rc = 0;
	} else {
		rc = mdev_guest_mem_rw(m, node->guest_pa, false, dst_u64, sz, false);
	}
	if (rc == 0 && !node->guest_sys &&
	    mdev_apply_ce_pre_overlays_locked(m, node->guest_pa, dst_u64, count_u64)) {
		node->dirty = true;
		node->gcopy_valid = false;
		node->hash_valid = false;
	}
	return rc;
}

static uint64_t mdev_vas_read_host_cb(void *ctx, uint64_t hdl, size_t idx)
{
	struct vgpu_pt_node *node = (struct vgpu_pt_node *)(uintptr_t)hdl;
	(void)ctx;
	if (!node || !node->cpu || idx >= 512u)
		return 0ULL;
	return ((const u64 *)node->cpu)[idx];
}

static void mdev_vas_write_host_cb(void *ctx, uint64_t hdl, size_t idx, uint64_t val)
{
	struct vgpu_rs_mdev *m = (struct vgpu_rs_mdev *)ctx;
	struct vgpu_pt_node *node = (struct vgpu_pt_node *)(uintptr_t)hdl;
	u64 *htbl;

	if (!node || !node->cpu || idx >= 512u)
		return;
	htbl = (u64 *)node->cpu;
	if (htbl[idx] != val) {
		WRITE_ONCE(htbl[idx], val);
		m->pt_any_changed = true;
		m->pt_mirror_gen++;
	}
}

static void mdev_vas_finish_cb(void *ctx, uint64_t hdl, uint64_t parent_hdl,
			       uint32_t is_sys_node, uint32_t has_sys_desc,
			       uint32_t set_hash, uint64_t new_hash,
			       uint32_t hash_valid, uint32_t clear_child_dirty,
			       uint32_t barrier)
{
	struct vgpu_pt_node *node = (struct vgpu_pt_node *)(uintptr_t)hdl;
	struct vgpu_pt_node *parent_node = (struct vgpu_pt_node *)(uintptr_t)parent_hdl;
	(void)ctx;

	if (barrier)
		wmb();
	if (!node)
		return;
	if (set_hash) {
		node->last_hash = new_hash;
		node->hash_valid = (hash_valid != 0u);
	}
	if (clear_child_dirty) {
		node->has_sys_desc = (has_sys_desc != 0u);
		node->child_dirty = false;
	}
	if (parent_node && (is_sys_node != 0u || has_sys_desc != 0u))
		parent_node->has_sys_desc = true;
}

static int32_t mdev_vas_pin_gpa_cb(void *ctx, uint64_t gpa, uint64_t *out_dma,
				   uint32_t *out_in_2m)
{
	struct vgpu_rs_mdev *m = (struct vgpu_rs_mdev *)ctx;
	u64 dma = 0;
	bool in_2m = false;
	int rc = mdev_pin_gpa_ex(m, gpa, &dma, &in_2m, false);
	if (rc != 0)
		return rc;
	*out_dma = dma;
	*out_in_2m = in_2m ? 1u : 0u;
	return 0;
}

static void mdev_vas_cond_resched_cb(void *ctx)
{
	(void)ctx;
	cond_resched();
}

static int mdev_run_vas_mirror_locked(struct vgpu_rs_mdev *m, u64 pdb_pa, bool pdb_sys,
				      const u64 g_pd3[4], struct vgpu_vas_mirror_result *out_res)
{
	struct vgpu_vas_mirror_ops ops = {
		.ctx = m,
		.pt_acquire = mdev_vas_acquire_cb,
		.pt_read_guest = mdev_vas_read_guest_cb,
		.pt_read_host = mdev_vas_read_host_cb,
		.pt_write_host = mdev_vas_write_host_cb,
		.pt_finish = mdev_vas_finish_cb,
		.pin_gpa = mdev_vas_pin_gpa_cb,
		.cond_resched = mdev_vas_cond_resched_cb,
	};
	u32 inst_cnt;

	if (!m->vas_scratch)
		return -ENOMEM;
	if (!mdev_slice_lease_valid(m))
		return -ESTALE;
	inst_cnt = mdev_snapshot_inst_bases(m, m->inst_snap, ARRAY_SIZE(m->inst_snap));
	return vgpu_vas_mirror_pd3_v1(&ops, m->slice.base, m->slice.size,
				      pdb_pa, pdb_sys ? 1u : 0u, g_pd3,
				      m->inst_snap, inst_cnt, m->vas_scratch, out_res);
}

static int mdev_flush_phys_mmu(struct vgpu_rs_dev *d)
{
	static u32 mmu_inv_log = 0;
	u32 v_ga = 0, tries;
	bool ok = false;

	if (!d)
		return -ENODEV;

	/* Serialize PF MMU invalidations across VMs and require completion (Astra #12).
	 * Register offsets & trigger word come from the validated PF chip descriptor. */
	mutex_lock(&d->mmu_inv_lock);
	vgpu_rs_phys_write32(d, d->chip.reg_mmu_inv_lo, 0u);
	vgpu_rs_phys_write32(d, d->chip.reg_mmu_inv_hi, 0u);
	vgpu_rs_phys_write32(d, d->chip.reg_mmu_inv_trigger, d->chip.mmu_inv_trigger_val);
	for (tries = 0; tries < 1000u; tries++) {
		v_ga = vgpu_rs_phys_read32(d, d->chip.reg_mmu_inv_trigger);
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

/* Unified PD3 root snapshot & mirror helper called under m->pt_lock by BOTH
 * mdev_sync_chan_vas() and mdev_mirror_pd3_root(). For guest SYS roots, this
 * acquires the read-only 4 KiB external VFIO metadata pin FIRST, reads the
 * 32-byte PD3 directly from that pinned struct page, and mirrors/publishes
 * under the SAME pt_lock so type1 can never swap the backing between read and
 * pin (Astra PR #4 Round-5 #2). */
static int mdev_snapshot_and_mirror_pd3_locked(struct vgpu_rs_mdev *m,
					       u64 pdb_pa, bool pdb_sys,
					       struct vgpu_vas_mirror_result *out_mres)
{
	u64 g_pd3[4] = { 0, 0, 0, 0 };
	int mrc;

	lockdep_assert_held(&m->pt_lock);
	memset(out_mres, 0, sizeof(*out_mres));

	if (pdb_sys) {
		struct vgpu_meta_pin_entry *root_me = NULL;
		size_t pg_off = (size_t)(pdb_pa & 0xfffULL);
		int prc;

		if (pg_off > PAGE_SIZE - sizeof(g_pd3))
			return -EINVAL;
		prc = mdev_meta_pin_acquire(m, pdb_pa, &root_me);
		if (prc != 0)
			return prc;
		memcpy_from_page((char *)g_pd3, root_me->page, pg_off, sizeof(g_pd3));
		mrc = mdev_run_vas_mirror_locked(m, pdb_pa, true, g_pd3, out_mres);
		/* Release temporary snapshot ref: on success pd3_node holds refcnt>=1
		 * continuously; on failure before node creation refcnt drops to 0. */
		mdev_meta_pin_release(m, pdb_pa);
		if (mrc != VGPU_OK || !out_mres->ok)
			return -ENOMEM;
		return 0;
	}

	if (mdev_guest_mem_rw(m, pdb_pa, false, g_pd3, sizeof(g_pd3), false))
		return -EIO;
	/* Cover PD3 root entries with the host-RAM monotonic overlay (Astra R5 #8). */
	if (mdev_apply_ce_pre_overlays_locked(m, pdb_pa, g_pd3, 4u))
		atomic_set(&m->pt_vram_dirty, 1);
	mrc = mdev_run_vas_mirror_locked(m, pdb_pa, false, g_pd3, out_mres);
	if (mrc != VGPU_OK || !out_mres->ok)
		return -ENOMEM;
	return 0;
}

static int mdev_sync_chan_vas(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_vas_mirror_result mres;
	u32 pdb_lo, pdb_hi, target;
	u64 pdb_pa;
	bool pdb_sys;
	u32 new_pdb[2];
	u8 snap_pdb[8];
	unsigned long pflags;
	bool pdb_valid;
	int snap_rc;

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
		if (!pdb_lo && !pdb_hi && ch->shadow && ch->shadow->hw_inst_cpu) {
			/* If GSP-RM itself wrote PDB into host-owned hw_inst during ALLOC,
			 * recover guest PDB by checking hw_inst+0x200 against priv_pd3_dma. */
			u32 hlo = get_unaligned_le32((const u8 *)ch->shadow->hw_inst_cpu + 0x200u);
			u32 hhi = get_unaligned_le32((const u8 *)ch->shadow->hw_inst_cpu + 0x204u);
			u64 hpa = ((u64)hhi << 32) | (u64)(hlo & ~0xfffu);
			if (hpa && hpa != (u64)ch->shadow->priv_pd3_dma) {
				u32 htgt = hlo & 3u;
				if (htgt == 0u && hpa >= m->slice.base &&
				    hpa < m->slice.base + m->slice.size) {
					u64 gpa = hpa - m->slice.base;
					pdb_lo = (u32)(gpa & ~0xfffULL) | (hlo & 0xfffu);
					pdb_hi = (u32)(gpa >> 32);
					put_unaligned_le32(pdb_lo, snap_pdb + 0);
					put_unaligned_le32(pdb_hi, snap_pdb + 4);
				} else if (htgt >= 2u) {
					pdb_lo = hlo;
					pdb_hi = hhi;
					put_unaligned_le32(pdb_lo, snap_pdb + 0);
					put_unaligned_le32(pdb_hi, snap_pdb + 4);
				}
			}
		}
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

	mutex_lock(&m->pt_lock);
	snap_rc = mdev_snapshot_and_mirror_pd3_locked(m, pdb_pa, pdb_sys, &mres);
	if (snap_rc != 0) {
		mutex_unlock(&m->pt_lock);
		return snap_rc;
	}
	{
		u64 install_pd3_dma = mres.pd3_dma;
		bool need_install = !ch->mirror_installed ||
				    ch->mirror_pd3_dma != mres.pd3_dma;

		/* For shadowed physical-CE channels, splice the private host-only
		 * PD3[0]->PD2[3]->PD1[511] shadow VA hole on top of the verified
		 * guest mirror and install priv_pd3_dma into hardware! */
		if (ch->shadow) {
			const u64 *h_pd3 = mdev_pt_find_cpu_by_dma_locked(m, mres.pd3_dma, 3);
			const u64 *h_pd2 = NULL;
			const u64 *h_pd1 = NULL;
			u64 h_pd2_e = 0, h_pd1_e = 0;

			if (h_pd3) {
				h_pd2_e = h_pd3[0];
				if ((h_pd2_e & 1ULL) == 0ULL && ((h_pd2_e >> 1) & 3ULL) >= 2ULL) {
					u64 pd2_dma = ((h_pd2_e >> 8) & 0x0fffffffffffULL) << 12;
					h_pd2 = mdev_pt_find_cpu_by_dma_locked(m, pd2_dma, 2);
				}
			}
			if (h_pd2) {
				h_pd1_e = h_pd2[3];
				if ((h_pd1_e & 1ULL) == 0ULL && ((h_pd1_e >> 1) & 3ULL) >= 2ULL) {
					u64 pd1_dma = ((h_pd1_e >> 8) & 0x0fffffffffffULL) << 12;
					h_pd1 = mdev_pt_find_cpu_by_dma_locked(m, pd1_dma, 1);
				}
			}
			vgpu_ce_shadow_sync_priv_vas(ch->shadow,
						     h_pd3, mres.pd3_dma,
						     h_pd2, h_pd2_e,
						     h_pd1, h_pd1_e,
						     m->pt_mirror_gen,
						     need_install);
			install_pd3_dma = (u64)ch->shadow->priv_pd3_dma;
			if (!ch->mirror_installed)
				need_install = true;
		}

		/* Compute new_pdb from local install_pd3_dma and publish ch->mirror_pd3_dma
		 * ONLY AFTER physical inst+0x200 write succeeds (Astra R4 #6). */
		new_pdb[0] = (u32)(install_pd3_dma & ~0xfffULL) | (pdb_lo & 0xff8u) | 0x6u; /* VOL=1 | SYS_COH */
		new_pdb[1] = (u32)(install_pd3_dma >> 32);
		if (ch->shadow && ch->shadow->hw_inst_cpu) {
			u32 cur_pdb[2];
			memcpy(cur_pdb, (const u8 *)ch->shadow->hw_inst_cpu + 0x200u, 8u);
			if (!need_install && (cur_pdb[0] != new_pdb[0] || cur_pdb[1] != new_pdb[1])) {
				pr_warn("vgpu_rs[vm%u]: SHADOW hw_inst+0x200 drifted ho=0x%x cur=%08x:%08x want=%08x:%08x -> restoring\n",
					m->vm_id, ch->ho, cur_pdb[1], cur_pdb[0], new_pdb[1], new_pdb[0]);
				need_install = true;
			}
			if (need_install) {
				memcpy((u8 *)ch->shadow->hw_inst_cpu + 0x200u, new_pdb, 8u);
				dma_wmb();
				ch->mirror_pd3_dma = mres.pd3_dma;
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
				pr_info("vgpu_rs[vm%u]: mirrored SHADOW VAS ho=0x%x hw_inst=0x%llx g_pdb=0x%llx(%s) -> priv_pd3=0x%llx (vid=%u sys=%u)\n",
					m->vm_id, ch->ho, (u64)ch->shadow->hw_inst_dma, pdb_pa,
					pdb_sys ? "SYS" : "VID", install_pd3_dma,
					mres.vid_cnt, mres.sys_cnt);
			return 0;
		}
		if (!ch->inst_is_sys &&
		    mdev_fbheap_in_slice(d, &m->slice, m->slice.base + ch->inst_base + 0x200u, 8)) {
			if (need_install) {
				if (vgpu_rs_phys_vram_rw(d, m->slice.base + ch->inst_base + 0x200u,
							 new_pdb, 8, true) != 0) {
					mutex_unlock(&m->pt_lock);
					return -EIO;
				}
				ch->mirror_pd3_dma = mres.pd3_dma;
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
					install_pd3_dma, mres.vid_cnt, mres.sys_cnt);
			return 0;
		}
		mutex_unlock(&m->pt_lock);
	}
	return 0;
}

static int mdev_mirror_pd3_root(struct vgpu_rs_mdev *m, u64 gpa, bool pdb_sys,
				u64 *out_dma, u32 *vid_cnt, u32 *sys_cnt)
{
	struct vgpu_vas_mirror_result mres;
	int snap_rc;

	mutex_lock(&m->pt_lock);
	snap_rc = mdev_snapshot_and_mirror_pd3_locked(m, gpa, pdb_sys, &mres);
	if (snap_rc != 0) {
		mutex_unlock(&m->pt_lock);
		return snap_rc;
	}
	if (out_dma)
		*out_dma = mres.pd3_dma;
	if (vid_cnt)
		*vid_cnt += mres.vid_cnt;
	if (sys_cnt)
		*sys_cnt += mres.sys_cnt;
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
static void mdev_detach_ce_pre_overlays(struct vgpu_rs_mdev *m, u64 owner_seq);
static void mdev_detach_ce_pre_overlays_chan(struct vgpu_rs_mdev *m, u32 chan_idx,
					     u64 chan_incarnation);

/* Wait for any in-flight CE VRAM PT write (from kernel RM is_phys_ce or UVM
 * 0xcaf0xxxx CE channels) to finish on the GPU Copy Engine and re-mark its
 * exact target pages dirty before mirroring. Prefers polling the batch's actual
 * hardware SEMAPHORE_RELEASE word (written after CE DMA + MEMBAR commits to VRAM),
 * falling back to USERD.gp_get when no semaphore is present. */
/* Unified chan_lock-held live-overlay retirement helper (Astra R9 #8):
 * Detaches `owner_seq` under chan_lock -> pt_lock, advances mirror_epoch, marks
 * mmu_flush_pending + pt_vram_dirty, and optionally increments ce_reconcile_pending
 * (when called outside mdev_sync_all_vas) so NO doorbell can pass commit against
 * a pre-detachment mirror across waiter, drain, or fence retirement paths. */
static void mdev_retire_overlay_locked(struct vgpu_rs_mdev *m, u64 owner_seq,
				       bool bump_reconcile)
{
	lockdep_assert_held(&m->chan_lock);
	if (owner_seq)
		mdev_detach_ce_pre_overlays(m, owner_seq);
	m->mirror_epoch++;
	m->mmu_flush_pending = true;
	atomic_set(&m->pt_vram_dirty, 1);
	if (bump_reconcile)
		m->ce_reconcile_pending++;
}

static u32 mdev_reap_shadow_chan_locked(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch);
static void mdev_finish_ce_reconcile(struct vgpu_rs_mdev *m, u32 pending_claims);

/* Single chan_lock-held dirty-owner retirement rule shared by drain, waiter,
 * and doorbell re-entry (Astra PR #4 Round-3 #3):
 * Consumes an active dirty owner EXACTLY ONCE, takes BOTH the overlay AND
 * unapplied-PT reconciliation obligations, marks dirty pages/BAR1, and bumps
 * ce_reconcile_pending BEFORE clearing ce_dirty_state.
 * Returns true iff the caller now owns 1 ce_reconcile_pending claim and MUST
 * complete VAS reconciliation (either via mdev_finish_ce_reconcile after
 * dropping chan_lock, or inline inside mdev_sync_all_vas). */
static bool mdev_consume_completed_dirty_owner_locked(struct vgpu_rs_mdev *m,
						      struct vgpu_guest_chan *ch,
						      bool extra_unapplied_pt)
{
	u32 j;
	bool unapplied;
	bool need_rec;
	u64 owned_ov;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->active || ch->ce_dirty_state == 0u)
		return false;

	unapplied = ch->ce_dirty_unapplied_pt || extra_unapplied_pt;
	owned_ov = ch->ce_dirty_overlay_seq;
	if (unapplied) {
		if (ch->ce_dirty_full) {
			mdev_mark_pt_full_resync(m);
		} else {
			for (j = 0; j < ch->ce_dirty_cnt; j++)
				mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
		}
	}
	if (ch->ce_dirty_bar) {
		atomic_inc(&m->bar_tlb_gen);
		mdev_bar1_mark_dirty(m);
	}
	need_rec = (owned_ov != 0ULL) || unapplied;
	if (need_rec)
		mdev_retire_overlay_locked(m, owned_ov, true);

	ch->ce_dirty_overlay_seq = 0ULL;
	ch->ce_dirty_unapplied_pt = false;
	ch->ce_dirty_state = 0u;
	ch->ce_sem_valid = false;
	ch->ce_dirty_bar = false;
	ch->ce_dirty_full = false;
	ch->ce_dirty_cnt = 0u;
	return need_rec;
}

static bool mdev_drain_inflight_ce_pt(struct vgpu_rs_mdev *m, u32 *out_reconcile_claims)
{
	static u32 wait_to_log = 0;
	bool any_pending = false;
	u32 i, j, claims = 0u;

	for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
		struct vgpu_guest_chan *ch = &m->chans[i];
		bool done = false;

		if (!ch->active || !ch->ce_dirty_state)
			continue;

		if (ch->shadow) {
			u32 tries;
			u64 cseq = 0;
			for (tries = 0; tries < 2500u; tries++) {
				cseq = vgpu_ce_shadow_read_completed_seq(ch->shadow);
				if (cseq >= ch->ce_dirty_seq) {
					(void)mdev_reap_shadow_chan_locked(m, ch);
					done = true;
					break;
				}
				if (tries < 250u)
					udelay(2);
				else
					usleep_range(50, 100);
			}
			if (!done && wait_to_log < 4u) {
				pr_info("vgpu_rs[vm%u]: ce_pt shadow wait timeout ho=0x%x cseq=%llu want=%llu\n",
					m->vm_id, ch->ho, cseq, ch->ce_dirty_seq);
				wait_to_log++;
			}
		} else if (ch->ce_sem_valid && ch->ce_sem_va) {
			static u32 sem_ok_log = 0;
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			u32 entries = ch->gp_entries ? ch->gp_entries : 1024u;
			bool gp_done = (uaddr == 0ULL);
			bool sem_done = false;
			u32 sv = 0, gp_get = 0, tries;
			u64 sem_pa = 0;
			bool sem_sys = false;
			/* Poll required semaphore strictly through its validated channel GMMU
			 * translation — never through fallback-capable mdev_ce_rw_va (Astra R3 #9). */
			bool sem_tr_ok = (mdev_chan_gmmu_walk(m, ch, ch->ce_sem_va, &sem_pa, &sem_sys) == 0);

			for (tries = 0; tries < 2500u && (!gp_done || !sem_done); tries++) {
				if (!gp_done) {
					if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, false))
						break;
					if (((gp_get + entries - ch->ce_dirty_put) % entries) < entries / 2u)
						gp_done = true;
				}
				if (!sem_done) {
					if (!sem_tr_ok ||
					    mdev_guest_mem_rw(m, sem_pa, sem_sys, &sv, 4, false))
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

		bool keep_dirty = false;
		if (ch->ce_dirty_full) {
			mdev_mark_pt_full_resync(m);
		} else {
			for (j = 0; j < ch->ce_dirty_cnt; j++)
				mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
		}
		/* Retain completion evidence on timeout independently of whether the PT
		 * dirty list is non-empty (e.g. non-PT physical CE DMA, Astra R3 #9). */
		if (!done && ch->shadow) {
			/* Shadowed physical-CE channel: retain dirty state until trusted
			 * host comp_cpu reaches ce_dirty_seq (never poll guest memory). */
			keep_dirty = true;
		} else if (!done) {
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			u64 sem_pa = 0;
			bool sem_sys = false;
			bool sem_ok = false;

			if (ch->ce_sem_valid && ch->ce_sem_va &&
			    !mdev_chan_gmmu_walk(m, ch, ch->ce_sem_va, &sem_pa, &sem_sys))
				sem_ok = true;
			/* Never weaken a semaphore-required submission into a GP_GET-only
			 * queue entry when the semaphore VA fails translation (Astra R2 #9). */
			if (ch->ce_sem_valid && !sem_ok) {
				ch->ce_dirty_full = true;
				keep_dirty = true;
			} else {
				bool pushed = mdev_push_pending_fence(m, i, ch->submit.incarnation,
								      uaddr, ch->userd_is_sys, ch->gp_entries,
								      ch->ce_dirty_put, sem_ok, sem_pa, sem_sys,
								      ch->ce_sem_val, ch->ce_dirty_full,
								      ch->ce_dirty_pages, ch->ce_dirty_cnt,
								      ch->ce_dirty_overlay_seq,
								      ch->ce_dirty_unapplied_pt);
				if (!pushed) {
					/* Fence queue full even after retiring completed slots: keep channel
					 * dirty armed so the live submission is never forgotten (Astra #9). */
					ch->ce_dirty_full = true;
					keep_dirty = true;
				} else {
					/* Overlay & unapplied-PT ownership transferred to pending fence slot. */
					ch->ce_dirty_overlay_seq = 0ULL;
					ch->ce_dirty_unapplied_pt = false;
				}
			}
		}
		if (ch->ce_dirty_bar) {
			atomic_inc(&m->bar_tlb_gen);
			mdev_bar1_mark_dirty(m);
		}

		if (!keep_dirty) {
			if (done) {
				if (mdev_consume_completed_dirty_owner_locked(m, ch, false))
					claims++;
			} else {
				ch->ce_dirty_overlay_seq = 0ULL;
				ch->ce_dirty_unapplied_pt = false;
				ch->ce_dirty_state = 0u;
				ch->ce_sem_valid = false;
				ch->ce_dirty_bar = false;
				ch->ce_dirty_full = false;
				ch->ce_dirty_cnt = 0u;
			}
		}
		if (!done || keep_dirty)
			any_pending = true;
	}
	if (out_reconcile_claims)
		*out_reconcile_claims = claims;
	return any_pending;
}

static bool mdev_retire_completed_fences_locked(struct vgpu_rs_mdev *m)
{
	u32 cap, fi, j;
	bool retired_any = false;

	lockdep_assert_held(&m->chan_lock);
	if (!m->fence_q || !vgpu_fence_queue_has_pending(m->fence_q))
		return false;
	cap = vgpu_fence_queue_capacity();
	for (fi = 0; fi < cap; fi++) {
		struct vgpu_pending_fence pf;
		u32 gp_get = 0, sv = 0, prog;
		bool gp_ok = false, sem_ok = false;

		if (vgpu_fence_queue_get(m->fence_q, fi, &pf) != 1)
			continue;
		/* Verify live channel incarnation before polling saved addresses (Astra #9). */
		if (pf.chan_idx >= ARRAY_SIZE(m->chans) ||
		    !m->chans[pf.chan_idx].active ||
		    m->chans[pf.chan_idx].submit.incarnation != pf.chan_incarnation) {
			mdev_detach_ce_pre_overlays_chan(m, pf.chan_idx, pf.chan_incarnation);
			if (fi < ARRAY_SIZE(m->fence_overlay_seq)) {
				m->fence_overlay_seq[fi] = 0ULL;
				m->fence_unapplied_pt[fi] = false;
			}
			mdev_mark_pt_full_resync(m);
			(void)vgpu_fence_queue_retire(m->fence_q, fi);
			retired_any = true;
			continue;
		}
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
		if (prog == VGPU_FENCE_COMPLETED) {
			/* Route live-overlay & unapplied-PT retirement through unified helper so
			 * mirror_epoch advances and post-preliminary-sync doorbells must reconcile. */
			if (fi < ARRAY_SIZE(m->fence_overlay_seq) &&
			    (m->fence_overlay_seq[fi] || m->fence_unapplied_pt[fi])) {
				mdev_retire_overlay_locked(m, m->fence_overlay_seq[fi], false);
				m->fence_overlay_seq[fi] = 0ULL;
				m->fence_unapplied_pt[fi] = false;
			}
			(void)vgpu_fence_queue_retire(m->fence_q, fi);
			retired_any = true;
		}
	}
	return retired_any;
}

static int mdev_sync_all_vas(struct vgpu_rs_mdev *m)
{
	u64 done_pa[64];
	bool done_sys[64];
	u32 done_cnt = 0;
	u32 drain_claims = 0u;
	u32 i, j;
	bool need_walk = false;
	bool any_changed = false;
	int ret = 0;

	mutex_lock(&m->chan_lock);
	if (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) {
		if (vgpu_fence_queue_take_overflow(m->fence_q, 1u))
			mdev_mark_pt_full_resync(m);
		(void)mdev_retire_completed_fences_locked(m);
		need_walk = true;
	}
	if (m->mmu_flush_pending)
		need_walk = true;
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
			    (ch->submit.lifecycle == VGPU_CHAN_LC_ACTIVE &&
			     m->ce_reconcile_pending == 0u &&
			     ch->submit.mirror_epoch < m->mirror_epoch) ||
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
	ce_still_pending = mdev_drain_inflight_ce_pt(m, &drain_claims);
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
			if (seen && !ch->shadow)
				continue;
			if (!seen && done_cnt < ARRAY_SIZE(done_pa)) {
				done_pa[done_cnt] = pa;
				done_sys[done_cnt] = is_sys;
				done_cnt++;
			}
		}
		{
			int rc = mdev_sync_chan_vas(m, ch);
			if (rc != 0)
				ret = rc;
		}
	}
	for (i = 0; i < ARRAY_SIZE(m->set_pd3); i++) {
		if (m->set_pd3[i].active) {
			u32 vc = 0, sc = 0;
			bool seen = false;
			int mrc;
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
			mrc = mdev_mirror_pd3_root(m, m->set_pd3[i].gpa, m->set_pd3[i].is_sys,
						   &m->set_pd3[i].mirror_dma, &vc, &sc);
			if (mrc != 0)
				ret = mrc;
		}
	}
	any_changed = m->pt_any_changed;
	if (any_changed)
		m->mmu_flush_pending = true;
	atomic64_inc(&m->prof_vas_slow);
	atomic64_add(ktime_get_ns() - vas_t0, &m->prof_vas_slow_ns);
	}
	/* Flush physical GA102 MMU TLB BEFORE releasing chan_lock so no concurrent
	 * vCPU/doorbell can take the fast-path skip and ring a GPU channel before
	 * the TLB invalidation for these mirrored PDE/PTE writes has completed.
	 * Preserve `mmu_flush_pending` across failed flushes so a byte-identical
	 * retry cannot skip invalidation (Astra Review Finding #6). */
	if (m->mmu_flush_pending) {
		u64 mf_t0 = ktime_get_ns();
		int rc = mdev_flush_phys_mmu(m->parent);
		atomic64_inc(&m->prof_mmu_ops);
		atomic64_add(ktime_get_ns() - mf_t0, &m->prof_mmu_ns);
		if (rc) {
			atomic_set(&m->pt_vram_dirty, 1);
			ret = rc;
		} else {
			m->mmu_flush_pending = false;
			m->mirror_epoch++;
		}
	}
	if (drain_claims > 0u) {
		if (ret == 0 &&
		    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_RECONCILE_FAIL))
			ret = -EIO;
		if (ret != 0) {
			if (m->rel_fsm)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
			m->mmu_flush_pending = true;
			vgpu_fault_note_reconcile_quarantined();
		}
		if (m->ce_reconcile_pending >= drain_claims)
			m->ce_reconcile_pending -= drain_claims;
		else
			m->ce_reconcile_pending = 0u;
		if (m->ce_reconcile_pending == 0u)
			wake_up_all(&m->reconcile_wq);
	}
	/* Publish Preparing channels to Active only after inst_base protection,
	 * mirror install, MMU flush, and any pending post-CE overlay-detach
	 * reconciliation have all succeeded (Verus submission contract & Astra R8 #8). */
	if (ret == 0 && !m->mmu_flush_pending && m->ce_reconcile_pending == 0u) {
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

/* Walk a channel's own GMMU v2 VAS (from NV_RAMIN_PAGE_DIR_BASE at inst+0x200).
 * Snapshots guest_pdb + pdb_epoch under pdb_lock, publishes pd3_cache ONLY under
 * pdb_lock when (pdb_epoch, va_tlb_gen) still match, and validates ONE common
 * va_tlb_gen across the entire root-to-leaf walk (Astra R7/R8 #3). */
static int mdev_chan_gmmu_walk(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			       u64 va, u64 *out_pa, bool *out_sys)
{
	u32 attempt;

	if (!ch || !ch->inst_base)
		return -ENOENT;

	for (attempt = 0; attempt < 4u; attempt++) {
		u32 pdb[2] = { 0, 0 };
		u64 inst_base, pdb_pa, pd3e = 0;
		bool inst_is_sys, guest_pdb_valid, pdb_sys;
		bool pd3_cached = false;
		u32 target, idx, gen, snap_pdb_epoch;
		unsigned long pflags;
		bool gen_changed = false;
		int wrc;

		/* Sample one common generation BEFORE reading PDB/PD3/lower levels (Astra R7/R8 #3). */
		gen = (u32)atomic_read(&m->va_tlb_gen);
		idx = (u32)((va >> 47) & 3ULL);
		spin_lock_irqsave(&m->pdb_lock, pflags);
		inst_base = ch->inst_base;
		inst_is_sys = ch->inst_is_sys;
		guest_pdb_valid = ch->guest_pdb_valid;
		snap_pdb_epoch = ch->pdb_epoch;
		if (guest_pdb_valid) {
			pdb[0] = get_unaligned_le32(ch->guest_pdb + 0);
			pdb[1] = get_unaligned_le32(ch->guest_pdb + 4);
		}
		if (ch->pd3_cache_gen == gen && ch->pd3_cache_pdb_epoch == snap_pdb_epoch &&
		    ch->pd3_cache[idx]) {
			pd3e = ch->pd3_cache[idx];
			pd3_cached = true;
		}
		spin_unlock_irqrestore(&m->pdb_lock, pflags);

		if (!inst_base)
			return -ENOENT;
		if (!guest_pdb_valid) {
			int rrc = mdev_guest_mem_rw(m, inst_base + 0x200u, inst_is_sys, pdb, 8, false);
			if (rrc)
				return (rrc < 0 && rrc != -ENOENT) ? rrc : -EIO;
		}
		target = pdb[0] & 3u;
		if (target == 1u) {
			if ((u32)atomic_read(&m->va_tlb_gen) != gen)
				continue;
			return -ENOENT;
		}
		pdb_sys = (target >= 2u);
		pdb_pa = ((u64)pdb[1] << 32) | (u64)(pdb[0] & ~0xfffu);
		if (!pdb_pa) {
			if ((u32)atomic_read(&m->va_tlb_gen) != gen)
				continue;
			return -ENOENT;
		}
		if (pdb_sys) {
			u64 orig_pa = 0;
			bool orig_sys = false;
			if (mdev_pt_reverse_dma(m, pdb_pa, 3, &orig_pa, &orig_sys)) {
				pdb_pa = orig_pa;
				pdb_sys = orig_sys;
			}
		}

		if (pdb_sys || !pd3_cached) {
			u64 g_pd3[4] = { 0, 0, 0, 0 };
			int rrc;
			if (!pdb_sys) {
				set_bit((unsigned long)((pdb_pa >> 12) & 0xffffULL), m->pt_page_bloom);
				smp_mb();
			}
			rrc = mdev_guest_mem_rw(m, pdb_pa, pdb_sys, g_pd3, sizeof(g_pd3), false);
			if (rrc)
				return (rrc < 0 && rrc != -ENOENT) ? rrc : -EIO;
			if (!pdb_sys) {
				bool root_same;
				spin_lock_irqsave(&m->pdb_lock, pflags);
				root_same = (ch->pdb_epoch == snap_pdb_epoch &&
					     (u32)atomic_read(&m->va_tlb_gen) == gen);
				if (root_same) {
					memcpy(ch->pd3_cache, g_pd3, sizeof(g_pd3));
					ch->pd3_cache_gen = gen;
					ch->pd3_cache_pdb_epoch = snap_pdb_epoch;
				}
				spin_unlock_irqrestore(&m->pdb_lock, pflags);
				if (!root_same)
					continue;
			}
			pd3e = g_pd3[idx];
		}

		if (!pd3e) {
			if ((u32)atomic_read(&m->va_tlb_gen) != gen)
				continue;
			pr_info_ratelimited("vgpu_rs[vm%u]:   chan_gmmu inst=0x%llx pdb_lo=0x%08x pdb_hi=0x%08x pd3e=0 va=0x%llx\n",
					    m->vm_id, inst_base, pdb[0], pdb[1], va);
			return -ENOENT;
		}

		wrc = mdev_gmmu_v2_walk_once(m, pd3e, va & ((1ULL << 47) - 1ULL),
					     false, gen, out_pa, out_sys, &gen_changed);
		if (gen_changed)
			continue;
		/* Verify authoritative PDB epoch did not change during the lower walk (Astra R8 #3). */
		{
			bool epoch_same;
			spin_lock_irqsave(&m->pdb_lock, pflags);
			epoch_same = (ch->pdb_epoch == snap_pdb_epoch);
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
			if (!epoch_same)
				continue;
		}
		return wrc;
	}
	return -EAGAIN;
}

/* Mark the exact 5-level guest GMMU page-table path (PD3->PD2->PD1->PD0->PT) for `va`
 * in `ch`'s VAS dirty via Verus-verified Rust vgpu_gmmu_walk_v1 (8-bit PD0 index). */
static void mdev_mark_va_path_dirty(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch, u64 va)
{
	u32 pdb[2] = { 0, 0 };
	u64 pdb_pa;
	bool pdb_sys;
	u32 target, i;
	struct vgpu_walk_result wres;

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
	memset(&wres, 0, sizeof(wres));
	if (vgpu_gmmu_walk_v1(VGPU_WALK_ROOT_CHAN_PDB, pdb_pa, pdb_sys ? 1u : 0u,
			      va, 1u, m, mdev_read_guest_cb, &wres) != VGPU_OK)
		return;
	for (i = 0; i < wres.vid_pt_cnt && i < VGPU_MAX_WALK_VID_PTS; i++)
		mdev_mark_pt_page_dirty(m, wres.vid_pt_pages[i]);
}

static int mdev_ce_rw_va(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			 u64 va, void *buf, size_t len, bool write)
{
	u8 *p = buf;
	size_t done = 0;

	while (done < len) {
		u64 cur = va + done;
		u64 pa = 0;
		bool is_sys = false;
		size_t chunk = min_t(size_t, len - done, 0x1000u - (size_t)(cur & 0xfffu));
		int rc;

		/* Permit fallback ONLY on confirmed absent mapping (-ENOENT); propagate
		 * -EAGAIN, -EIO, or any table-read failure immediately (Astra R4/R8 #3). */
		int wrc = ch ? mdev_chan_gmmu_walk(m, ch, cur, &pa, &is_sys) : -ENOENT;
		if (wrc != 0 && wrc != -ENOENT)
			return wrc;
		if (wrc == 0) {
			rc = mdev_guest_mem_rw(m, pa, is_sys, p + done, chunk, write);
		} else {
			int brc = mdev_bar_gmmu_walk(m, true, cur, &pa, &is_sys);
			if (brc != 0 && brc != -ENOENT)
				return brc;
			if (brc == 0) {
				rc = mdev_guest_mem_rw(m, pa, is_sys, p + done, chunk, write);
			} else {
				rc = mdev_guest_mem_rw(m, cur, true, p + done, chunk, write);
				if (rc)
					rc = mdev_guest_mem_rw(m, cur, false, p + done, chunk, write);
			}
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
	u32 *orig_pb; /* original pushbuffer words for atomic rollback on partial writeback (Astra R3 #10) */
};

static void mdev_free_staged_pres(struct list_head *pres)
{
	struct vgpu_ce_staged_pre *spre, *spre_tmp;

	list_for_each_entry_safe(spre, spre_tmp, pres, lnode) {
		list_del(&spre->lnode);
		kfree(spre->old_data);
		kfree(spre->data);
		kfree(spre);
	}
}

static void mdev_detach_ce_pre_overlays(struct vgpu_rs_mdev *m, u64 owner_seq)
{
	struct vgpu_ce_staged_pre *spre, *spre_tmp;

	if (!owner_seq)
		return;
	mutex_lock(&m->pt_lock);
	list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
		if (spre->owner_seq == owner_seq) {
			u64 g_lo = (spre->h_pa >= m->slice.base) ? (spre->h_pa - m->slice.base) : 0ULL;
			u64 pg = g_lo & ~0xfffULL;
			u64 last_pg = (g_lo + (spre->len ? spre->len - 1ULL : 0ULL)) & ~0xfffULL;
			list_del(&spre->lnode);
			kfree(spre->old_data);
			kfree(spre->data);
			kfree(spre);
			while (pg <= last_pg) {
				mdev_mark_pt_page_dirty(m, pg);
				if (pg > last_pg - 0x1000ULL)
					break;
				pg += 0x1000ULL;
			}
		}
	}
	mutex_unlock(&m->pt_lock);
}

static void mdev_detach_ce_pre_overlays_chan(struct vgpu_rs_mdev *m, u32 chan_idx,
					     u64 chan_incarnation)
{
	struct vgpu_ce_staged_pre *spre, *spre_tmp;

	mutex_lock(&m->pt_lock);
	list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
		if (spre->chan_idx == chan_idx && spre->chan_incarnation == chan_incarnation) {
			u64 g_lo = (spre->h_pa >= m->slice.base) ? (spre->h_pa - m->slice.base) : 0ULL;
			u64 pg = g_lo & ~0xfffULL;
			u64 last_pg = (g_lo + (spre->len ? spre->len - 1ULL : 0ULL)) & ~0xfffULL;
			list_del(&spre->lnode);
			kfree(spre->old_data);
			kfree(spre->data);
			kfree(spre);
			while (pg <= last_pg) {
				mdev_mark_pt_page_dirty(m, pg);
				if (pg > last_pg - 0x1000ULL)
					break;
				pg += 0x1000ULL;
			}
		}
	}
	mutex_unlock(&m->pt_lock);
}

static void mdev_chan_note_phys_sys_iova(struct vgpu_guest_chan *ch, u64 gpa)
{
	u64 pg_lo = gpa & ~0xfffULL;
	u64 pg_hi = pg_lo + 0x1000ULL;
	u32 k, j;

	if (!ch || pg_hi <= pg_lo || ch->phys_sys_overflow)
		return;
	/* Coalesce contiguous/overlapping pages and bridge adjacent intervals so
	 * large or out-of-order DMA buffers collapse cleanly (Astra R6/R7 #10). */
	for (k = 0; k < ch->phys_sys_cnt; k++) {
		if (pg_lo <= ch->phys_sys_ranges[k].hi && pg_hi >= ch->phys_sys_ranges[k].lo) {
			if (pg_lo < ch->phys_sys_ranges[k].lo)
				ch->phys_sys_ranges[k].lo = pg_lo;
			if (pg_hi > ch->phys_sys_ranges[k].hi)
				ch->phys_sys_ranges[k].hi = pg_hi;
			for (j = 0; j < ch->phys_sys_cnt; j++) {
				if (j == k)
					continue;
				if (ch->phys_sys_ranges[k].lo <= ch->phys_sys_ranges[j].hi &&
				    ch->phys_sys_ranges[k].hi >= ch->phys_sys_ranges[j].lo) {
					if (ch->phys_sys_ranges[j].lo < ch->phys_sys_ranges[k].lo)
						ch->phys_sys_ranges[k].lo = ch->phys_sys_ranges[j].lo;
					if (ch->phys_sys_ranges[j].hi > ch->phys_sys_ranges[k].hi)
						ch->phys_sys_ranges[k].hi = ch->phys_sys_ranges[j].hi;
					ch->phys_sys_ranges[j] = ch->phys_sys_ranges[ch->phys_sys_cnt - 1u];
					ch->phys_sys_cnt--;
					if (k == ch->phys_sys_cnt)
						k = j;
					break;
				}
			}
			return;
		}
	}
	if (ch->phys_sys_cnt < ARRAY_SIZE(ch->phys_sys_ranges)) {
		ch->phys_sys_ranges[ch->phys_sys_cnt].lo = pg_lo;
		ch->phys_sys_ranges[ch->phys_sys_cnt].hi = pg_hi;
		ch->phys_sys_cnt++;
	} else {
		ch->phys_sys_overflow = true;
	}
}

/* Record an in-flight RPC_FN_GSP_RM_ALLOC pinned range atomically under pin_lock
 * so vgpu_vfio_dma_unmap can never release its backing before channel publication
 * (Astra R7 #10). */
static void mdev_rpc_note_alloc_sys_range_locked(struct vgpu_rs_mdev *m, u64 gpa, u64 len)
{
	u64 lo = gpa & ~0xfffULL;
	u64 hi;
	u32 k;

	lockdep_assert_held(&m->pin_lock);
	if (!m || !m->rpc_alloc_inflight || !len || m->rpc_alloc_pin_ovf)
		return;
	if (gpa + len < gpa) {
		m->rpc_alloc_pin_ovf = true;
		return;
	}
	hi = PAGE_ALIGN(gpa + len);
	if (hi <= lo) {
		m->rpc_alloc_pin_ovf = true;
		return;
	}
	for (k = 0; k < m->rpc_alloc_pin_cnt; k++) {
		if (lo <= m->rpc_alloc_pin_hi[k] && hi >= m->rpc_alloc_pin_lo[k]) {
			if (lo < m->rpc_alloc_pin_lo[k])
				m->rpc_alloc_pin_lo[k] = lo;
			if (hi > m->rpc_alloc_pin_hi[k])
				m->rpc_alloc_pin_hi[k] = hi;
			return;
		}
	}
	if (m->rpc_alloc_pin_cnt < ARRAY_SIZE(m->rpc_alloc_pin_lo)) {
		m->rpc_alloc_pin_lo[m->rpc_alloc_pin_cnt] = lo;
		m->rpc_alloc_pin_hi[m->rpc_alloc_pin_cnt] = hi;
		m->rpc_alloc_pin_cnt++;
	} else {
		m->rpc_alloc_pin_ovf = true;
	}
}

/* Interval overlap helper that properly supports page base 0 (Astra R6 #10). */
static bool mdev_interval_overlaps(u64 lo, u64 hi, u64 u_lo, u64 u_hi)
{
	if (hi <= lo || u_hi <= u_lo)
		return false;
	return (lo < u_hi && hi > u_lo);
}

static bool mdev_rpc_alloc_overlaps_locked(const struct vgpu_rs_mdev *m, u64 u_lo, u64 u_hi)
{
	u32 k;

	if (!m || !m->rpc_alloc_inflight)
		return false;
	if (m->rpc_alloc_pin_ovf)
		return true;
	for (k = 0; k < m->rpc_alloc_pin_cnt; k++) {
		if (mdev_interval_overlaps(m->rpc_alloc_pin_lo[k],
					   m->rpc_alloc_pin_hi[k], u_lo, u_hi))
			return true;
	}
	return false;
}

static bool mdev_page_range_overlaps(u64 base, u64 len, u64 u_lo, u64 u_hi)
{
	u64 p_lo = base & ~0xfffULL;
	u64 p_hi;

	if (!len || base + len < base)
		return false;
	p_hi = PAGE_ALIGN(base + len);
	return mdev_interval_overlaps(p_lo, p_hi, u_lo, u_hi);
}

/* Return true iff `ch` has any tracked physical-SYS DMA pin or multi-page sysmem
 * channel descriptor overlapping `[u_lo .. u_hi)` (which already expands across
 * every coalesced 2 MiB run being released, Astra R6 #10). */
static bool mdev_chan_overlaps_unmap(const struct vgpu_guest_chan *ch, u64 u_lo, u64 u_hi)
{
	u32 k;

	if (!ch || !ch->active)
		return false;
	if (ch->phys_sys_overflow || ch->ctrl_sys_overflow)
		return true;
	for (k = 0; k < ch->phys_sys_cnt; k++) {
		if (mdev_interval_overlaps(ch->phys_sys_ranges[k].lo,
					   ch->phys_sys_ranges[k].hi, u_lo, u_hi))
			return true;
	}
	for (k = 0; k < ch->ctrl_sys_cnt; k++) {
		if (mdev_interval_overlaps(ch->ctrl_sys_ranges[k].lo,
					   ch->ctrl_sys_ranges[k].hi, u_lo, u_hi))
			return true;
	}
	if (ch->inst_is_sys && mdev_page_range_overlaps(ch->inst_base, 0x1000ULL, u_lo, u_hi))
		return true;
	if (ch->userd_is_sys) {
		if (mdev_page_range_overlaps(ch->userd_base, 0x1000ULL, u_lo, u_hi))
			return true;
		if (ch->userd_alt && mdev_page_range_overlaps(ch->userd_alt, 0x1000ULL, u_lo, u_hi))
			return true;
	}
	if (ch->errn_is_sys && mdev_page_range_overlaps(ch->errn_base, 0x1000ULL, u_lo, u_hi))
		return true;
	return false;
}

struct vgpu_ce_scan_cb_ctx {
	struct vgpu_rs_mdev *m;
	struct vgpu_guest_chan *ch;
	struct list_head *staged_pres;
};

static int32_t mdev_ce_pin_gpa_cb(void *vctx, uint64_t gpa, uint64_t *out_hdma)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u64 hdma = 0;

	if (mdev_pin_gpa(c->m, gpa, &hdma))
		return -EIO;
	mdev_chan_note_phys_sys_iova(c->ch, gpa);
	*out_hdma = hdma;
	return 0;
}

static uint32_t mdev_ce_wait_acq_cb(void *vctx, uint64_t sva, uint32_t want)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u32 cur_sv = 0;
	int aw;

	if (!sva)
		return 0u;
	if (!mdev_ce_rw_va(c->m, c->ch, sva, &cur_sv, 4, false) &&
	    (s32)(cur_sv - want) >= 0)
		return 1u;
	for (aw = 0; aw < 20; aw++) {
		usleep_range(40, 80);
		if (!mdev_ce_rw_va(c->m, c->ch, sva, &cur_sv, 4, false) &&
		    (s32)(cur_sv - want) >= 0)
			return 1u;
	}
	return 0u;
}

static int32_t mdev_ce_walk_va_cb(void *vctx, uint64_t va, uint64_t *out_pa, uint32_t *out_is_sys)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u64 pa = 0;
	bool is_sys = false;
	int wrc;

	/* Preserve exact walk status (-ENOENT absent vs -EAGAIN/-EIO error, Astra R5 #3). */
	wrc = mdev_chan_gmmu_walk(c->m, c->ch, va, &pa, &is_sys);
	if (wrc != 0)
		return wrc;
	*out_pa = pa;
	*out_is_sys = is_sys ? 1u : 0u;
	return 0;
}

static uint32_t mdev_ce_test_bloom_cb(void *vctx, uint64_t gpa)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	unsigned long bit = (unsigned long)((gpa >> 12) & 0xffffULL);
	u32 flags = 0u;

	if (test_bit(bit, c->m->pt_page_bloom))
		flags |= VGPU_CE_BLOOM_PT;
	if (test_bit(bit, c->m->bar_pt_bloom) || test_bit(bit, c->m->bar1_pt_bloom))
		flags |= VGPU_CE_BLOOM_BAR;
	return flags;
}

static uint32_t mdev_ce_vram_zero_cb(void *vctx, uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u8 *cur_v;
	bool zero;

	if (!len || len > 4096u)
		return 0u;
	cur_v = kmalloc(len, GFP_KERNEL);
	if (!cur_v)
		return 0u;
	vgpu_rs_phys_vram_rw(c->m->parent, h_pa, cur_v, len, false);
	zero = !memchr_inv(cur_v, 0, len);
	kfree(cur_v);
	return zero ? 1u : 0u;
}

/* Snapshot current VRAM and check strictly monotonic pre-copy safety (Astra R2 #8):
 * rejects ALL 0x8 sparse entries, ALL non-zero unmaps, AND ALL valid-over-different-valid
 * replacements. Returns the allocated old VRAM snapshot in *out_old_buf so commit writes
 * ONLY newly installed valid 8-byte words (skipping 0x0 halves & unchanged words). */
static bool mdev_ce_precopy_buf_valid(struct vgpu_rs_mdev *m, u64 h_pa,
				      const u8 *data, size_t len, u8 **out_old_buf)
{
	u8 *old_buf;
	bool ok;

	*out_old_buf = NULL;
	if ((h_pa & 7ULL) != 0ULL || len < 8u || (len & 7u) != 0u || len > 16384u)
		return false;
	old_buf = kmalloc(len, GFP_KERNEL);
	if (!old_buf)
		return false;
	if (vgpu_rs_phys_vram_rw(m->parent, h_pa, old_buf, len, false) != 0) {
		kfree(old_buf);
		return false;
	}
	ok = vgpu_ce_precopy_monotonic_valid_v1(old_buf, data, len) != 0u;
	if (!ok) {
		kfree(old_buf);
		return false;
	}
	*out_old_buf = old_buf;
	return true;
}

static uint32_t mdev_ce_stage_sys_cb(void *vctx, uint64_t g_src_pa, uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	struct vgpu_ce_staged_pre *spre = kmalloc(sizeof(*spre), GFP_KERNEL);

	if (!spre)
		return 0u;
	spre->data = kmalloc(len, GFP_KERNEL);
	spre->old_data = NULL;
	if (spre->data &&
	    !vfio_dma_rw(&c->m->vdev, g_src_pa, spre->data, len, false) &&
	    mdev_ce_precopy_buf_valid(c->m, h_pa, spre->data, len, &spre->old_data)) {
		spre->h_pa = h_pa;
		spre->len = len;
		list_add_tail(&spre->lnode, c->staged_pres);
		return 1u;
	}
	kfree(spre->old_data);
	kfree(spre->data);
	kfree(spre);
	return 0u;
}

static uint32_t mdev_ce_stage_va_cb(void *vctx, uint64_t src_va, uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	struct vgpu_ce_staged_pre *spre = kmalloc(sizeof(*spre), GFP_KERNEL);

	if (!spre)
		return 0u;
	spre->data = kmalloc(len, GFP_KERNEL);
	spre->old_data = NULL;
	if (spre->data &&
	    !mdev_ce_rw_va(c->m, c->ch, src_va, spre->data, len, false) &&
	    mdev_ce_precopy_buf_valid(c->m, h_pa, spre->data, len, &spre->old_data)) {
		spre->h_pa = h_pa;
		spre->len = len;
		list_add_tail(&spre->lnode, c->staged_pres);
		return 1u;
	}
	kfree(spre->old_data);
	kfree(spre->data);
	kfree(spre);
	return 0u;
}

static uint32_t mdev_ce_stage_fill_cb(void *vctx, uint8_t kind, uint32_t ca, uint32_t cb,
				      uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	struct vgpu_ce_staged_pre *spre = kmalloc(sizeof(*spre), GFP_KERNEL);
	size_t off;

	if (!spre)
		return 0u;
	spre->data = kmalloc(len, GFP_KERNEL);
	spre->old_data = NULL;
	if (!spre->data) {
		kfree(spre);
		return 0u;
	}
	if (kind == 1u) {
		for (off = 0; off + 4u <= len; off += 4u)
			put_unaligned_le32(ca, spre->data + off);
	} else {
		for (off = 0; off + 8u <= len; off += 8u) {
			put_unaligned_le32(ca, spre->data + off);
			put_unaligned_le32(cb, spre->data + off + 4u);
		}
	}
	if (!mdev_ce_precopy_buf_valid(c->m, h_pa, spre->data, len, &spre->old_data)) {
		kfree(spre->data);
		kfree(spre);
		return 0u;
	}
	spre->h_pa = h_pa;
	spre->len = len;
	list_add_tail(&spre->lnode, c->staged_pres);
	return 1u;
}

static void mdev_free_staged_pbs(struct list_head *pbs)
{
	struct vgpu_ce_staged_pb *spb, *spb_tmp;
	list_for_each_entry_safe(spb, spb_tmp, pbs, lnode) {
		list_del(&spb->lnode);
		kvfree(spb->orig_pb);
		kvfree(spb->pb);
		kfree(spb);
	}
}

/* Commit staged pushbuffer writebacks atomically; if any pushbuffer write
 * fails (including mid-page-loop partial writeback), roll back BOTH the failing
 * pushbuffer and every earlier pushbuffer from orig_pb. If any restore fails,
 * quarantine the channel and VM so a torn relocated prefix can never be scanned
 * or executed (Astra R3 #10 & R4 #10). */
static bool mdev_commit_staged_pbs(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				   struct list_head *pbs)
{
	struct vgpu_ce_staged_pb *spb, *rb;
	bool ok = true;

	list_for_each_entry(spb, pbs, lnode) {
		if (mdev_ce_rw_va(m, ch, spb->pb_va, spb->pb, (size_t)spb->dw * 4u, true)) {
			bool restore_ok = true;

			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: pb writeback va=0x%llx dw=%u\n",
					    m->vm_id, spb->pb_va, spb->dw);
			ok = false;
			/* Restore failing pushbuffer itself (may have written earlier pages)
			 * and every earlier pushbuffer in reverse order. */
			rb = spb;
			list_for_each_entry_from_reverse(rb, pbs, lnode) {
				if (!rb->orig_pb ||
				    mdev_ce_rw_va(m, ch, rb->pb_va, rb->orig_pb,
						  (size_t)rb->dw * 4u, true) != 0)
					restore_ok = false;
			}
			wmb();
			if (!restore_ok) {
				pr_err("vgpu_rs[vm%u]: CE pb writeback rollback FAILED on ho=0x%x — quarantining channel & VM\n",
				       m->vm_id, ch->ho);
				(void)vgpu_chan_submit_quarantine(&ch->submit);
				m->teardown_quarantined = true;
			}
			break;
		}
	}
	if (ok && !list_empty(pbs))
		wmb();
	mdev_free_staged_pbs(pbs);
	return ok;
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
 * real GPU doorbell via Verus-verified Rust (`vgpu_ce_scan_pb_v1`). Fail-closed
 * & atomic: stages all PB writebacks and pre-apply VRAM copies until the ENTIRE
 * GPFIFO batch passes. */
/* Shared sticky CE register loader used by BOTH legacy and shadowed CE
 * submission paths so `addr_domain_flags` and all sticky state are always
 * restored identically across doorbell boundaries (Astra PR #4 Round-4 #2). */
static void mdev_ce_load_init_regs(const struct vgpu_guest_chan *ch,
				   struct vgpu_ce_chan_regs *init_regs,
				   bool carry_skip)
{
	memset(init_regs, 0, sizeof(*init_regs));
	init_regs->carry_non_ce_skip = carry_skip ? ch->carry_non_ce_skip : 0u;
	init_regs->subch_mask = ch->ce_subch_mask;
	init_regs->addr_domain_flags = ch->ce_addr_domain_flags;
	init_regs->src_pm = ch->ce_src_pm;
	init_regs->dst_pm = ch->ce_dst_pm;
	init_regs->in_hi = ch->ce_in_hi;
	init_regs->in_lo = ch->ce_in_lo;
	init_regs->out_hi = ch->ce_out_hi;
	init_regs->out_lo = ch->ce_out_lo;
	init_regs->pitch_in = ch->ce_pitch_in;
	init_regs->pitch_out = ch->ce_pitch_out;
	init_regs->line_len = ch->ce_line_len;
	init_regs->line_cnt = ch->ce_line_cnt ? ch->ce_line_cnt : 1u;
	init_regs->remap_ca = ch->ce_remap_ca;
	init_regs->remap_cb = ch->ce_remap_cb;
	init_regs->remap_comp = ch->ce_remap_comp;
	init_regs->ce_sem_hi = ch->ce_sem_hi;
	init_regs->ce_sem_lo = ch->ce_sem_lo;
	init_regs->ce_sem_pay = ch->ce_sem_pay;
	init_regs->host_sem_hi = ch->host_sem_hi;
	init_regs->host_sem_lo = ch->host_sem_lo;
	init_regs->host_sem_pay = ch->host_sem_pay;
	init_regs->host_sem_pay_hi = ch->host_sem_pay_hi;
	init_regs->host_sem_hi2 = ch->host_sem_hi2;
	init_regs->host_sem_lo2 = ch->host_sem_lo2;
	init_regs->host_sem_pay2 = ch->host_sem_pay2;
	init_regs->dst_blk_size = ch->ce_dst_blk_size;
	init_regs->dst_width = ch->ce_dst_width;
	init_regs->dst_height = ch->ce_dst_height;
	init_regs->dst_depth = ch->ce_dst_depth;
	init_regs->dst_layer = ch->ce_dst_layer;
	init_regs->dst_origin = ch->ce_dst_origin;
	init_regs->src_blk_size = ch->ce_src_blk_size;
	init_regs->src_width = ch->ce_src_width;
	init_regs->src_height = ch->ce_src_height;
	init_regs->src_depth = ch->ce_src_depth;
	init_regs->src_layer = ch->ce_src_layer;
	init_regs->src_origin = ch->ce_src_origin;
}

static bool mdev_translate_ce_gpfifo(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				     bool *out_touched_pt, bool *out_did_phys,
				     bool *out_pre_copied, bool *out_unapplied_pt,
				     struct vgpu_ce_retry_sem *retry_sem,
				     struct list_head *out_staged_pbs,
				     struct list_head *out_staged_pres)
{
	u32 gp_put = 0, entries, cur, steps = 0, inst_cnt;
	struct vgpu_ce_chan_regs init_regs;
	struct vgpu_ce_batch_summary sum;
	struct vgpu_ce_scan_cb_ctx cb_ctx;
	struct vgpu_ce_scan_ops scan_ops;
	LIST_HEAD(staged_pbs);
	LIST_HEAD(staged_pres);
	struct vgpu_ce_staged_pb *spb;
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
	if (!m->ce_batch_state || !mdev_slice_lease_valid(m))
		return false;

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

	mdev_ce_load_init_regs(ch, &init_regs, true);

	inst_cnt = mdev_snapshot_inst_bases(m, m->ce_inst_snap, ARRAY_SIZE(m->ce_inst_snap));
	if (vgpu_ce_batch_init_v1(m->ce_batch_state, &init_regs,
				  ch->is_ce_chan ? 1u : 0u,
				  (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) ? 1u : 0u,
				  m->slice.base, m->slice.size,
				  m->ce_inst_snap, inst_cnt) != VGPU_OK)
		return false;

	cb_ctx.m = m;
	cb_ctx.ch = ch;
	cb_ctx.staged_pres = &staged_pres;
	scan_ops.ctx = &cb_ctx;
	scan_ops.pin_gpa = mdev_ce_pin_gpa_cb;
	scan_ops.wait_acquire_sem = mdev_ce_wait_acq_cb;
	scan_ops.walk_chan_va = mdev_ce_walk_va_cb;
	scan_ops.test_bloom = mdev_ce_test_bloom_cb;
	scan_ops.is_host_vram_zero = mdev_ce_vram_zero_cb;
	scan_ops.stage_precopy_sys = mdev_ce_stage_sys_cb;
	scan_ops.stage_precopy_va = mdev_ce_stage_va_cb;
	scan_ops.stage_precopy_fill = mdev_ce_stage_fill_cb;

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
		if (vgpu_ce_batch_carry_skip_v1(m->ce_batch_state) > 0u && (gpe[0] & 3u) != 0u) {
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
		if (dw > 0u && !vgpu_ce_batch_try_skip_dw_v1(m->ce_batch_state, dw)) {
			u32 stack_pb[64];
			u32 *pb;
			bool pb_heap = false;
			uint32_t dirty_u32 = 0u;
			int32_t s_rc;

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
			{
				/* Reuse per-mdev scratch under chan_lock so clean pushbuffers avoid
				 * per-PB original-copy heap allocations on the doorbell hot path. */
				if (m->ce_orig_scratch_dw < dw) {
					size_t new_dw = max_t(size_t, dw, 256u);
					u32 *nb = kvmalloc_array(new_dw, sizeof(u32), GFP_KERNEL);
					if (!nb) {
						if (pb_heap)
							kvfree(pb);
						ok_all = false;
						break;
					}
					kvfree(m->ce_orig_scratch);
					m->ce_orig_scratch = nb;
					m->ce_orig_scratch_dw = new_dw;
				}
				memcpy(m->ce_orig_scratch, pb, (size_t)dw * 4u);
				s_rc = vgpu_ce_scan_pb_v1(m->ce_batch_state, &scan_ops, pb, dw, &dirty_u32);
				if (s_rc != VGPU_OK) {
					if (pb_heap)
						kvfree(pb);
					ok_all = false;
					break;
				}
				if (dirty_u32) {
					u32 *orig_copy = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
					if (!orig_copy) {
						if (pb_heap)
							kvfree(pb);
						ok_all = false;
						break;
					}
					memcpy(orig_copy, m->ce_orig_scratch, (size_t)dw * 4u);
					spb = kmalloc(sizeof(*spb), GFP_KERNEL);
					if (!spb) {
						kvfree(orig_copy);
						if (pb_heap)
							kvfree(pb);
						ok_all = false;
						break;
					}
					spb->pb_va = pb_va;
					spb->dw = dw;
					spb->orig_pb = orig_copy;
					if (pb_heap) {
						spb->pb = pb;
						pb_heap = false;
					} else {
						spb->pb = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
						if (!spb->pb) {
							kvfree(orig_copy);
							kfree(spb);
							ok_all = false;
							break;
						}
						memcpy(spb->pb, pb, (size_t)dw * 4u);
					}
					list_add_tail(&spb->lnode, &staged_pbs);
				}
			}
			if (pb_heap)
				kvfree(pb);
		}
		cur = (cur + 1u) % entries;
		steps++;
	}

	memset(&sum, 0, sizeof(sum));
	(void)vgpu_ce_batch_finish_v1(m->ce_batch_state, &sum,
				      m->ce_batch_dirty_pages, ARRAY_SIZE(m->ce_batch_dirty_pages),
				      m->ce_batch_miss_vas, ARRAY_SIZE(m->ce_batch_miss_vas));
	if (!ok_all && sum.fail_reason != 0u) {
		pr_warn_ratelimited("vgpu_rs[vm%u]: CE Rust guard fail reason=%u w0=0x%llx w1=0x%llx\n",
				    m->vm_id, sum.fail_reason, sum.fail_word0, sum.fail_word1);
	}

	/* If an unsatisfied leading ACQUIRE blocked PT pre-copy OR guards a currently-unmapped
	 * DST_VIRT (cross-channel paging fence), abort cleanly without committing so the caller
	 * can wait for the semaphore with chan_lock unlocked (deadlock-free), mirror the newly
	 * landed PTE path, and re-translate once satisfied. */
	if (ok_all && retry_sem && sum.batch_unsat_acq &&
	    (sum.batch_unapplied_pt || sum.miss_va_cnt > 0u) && sum.unsat_sva) {
		u64 rpa = 0;
		bool rsys = false;
		if (!mdev_chan_gmmu_walk(m, ch, sum.unsat_sva, &rpa, &rsys)) {
			u32 mi;
			retry_sem->needed = true;
			retry_sem->is_va_miss = (sum.miss_va_cnt > 0u);
			retry_sem->pa = rpa;
			retry_sem->is_sys = rsys;
			retry_sem->val = sum.unsat_want;
			retry_sem->miss_va_cnt = min_t(u32, sum.miss_va_cnt, ARRAY_SIZE(retry_sem->miss_vas));
			for (mi = 0; mi < retry_sem->miss_va_cnt; mi++)
				retry_sem->miss_vas[mi] = m->ce_batch_miss_vas[mi];
			mdev_free_staged_pbs(&staged_pbs);
			mdev_free_staged_pres(&staged_pres);
			return true;
		}
	}

	/* Never write pre-copied PTEs into guest VRAM over PRAMIN (eliminates
	 * host-vs-BAR1/GPU write races, Astra R4 #8): hand staged_pres to the
	 * doorbell pre-sync path as host-exclusive RAM overlays applied during
	 * Verus VAS mirroring, AND keep batch_unapplied_pt=1 so post-CE sync
	 * reconciles with real hardware-CE-written guest VRAM. */
	if (!ok_all) {
		mdev_free_staged_pbs(&staged_pbs);
		mdev_free_staged_pres(&staged_pres);
		return false;
	}
	if (!list_empty(&staged_pres)) {
		if (out_staged_pres) {
			list_splice_tail_init(&staged_pres, out_staged_pres);
			sum.batch_pre_copied = 1u;
			sum.batch_unapplied_pt = 1u;
		} else {
			mdev_free_staged_pres(&staged_pres);
			sum.batch_pre_copied = 0u;
			sum.batch_unapplied_pt = 1u;
		}
	}
	if (out_staged_pbs) {
		list_splice_tail_init(&staged_pbs, out_staged_pbs);
	} else if (!mdev_commit_staged_pbs(m, ch, &staged_pbs)) {
		return false;
	}

	/* Commit persistent channel CE register state + dirty page tracking. */
	ch->ce_subch_mask = sum.regs.subch_mask;
	ch->ce_addr_domain_flags = sum.regs.addr_domain_flags;
	ch->ce_src_pm = sum.regs.src_pm;
	ch->ce_dst_pm = sum.regs.dst_pm;
	ch->ce_in_hi = sum.regs.in_hi;
	ch->ce_in_lo = sum.regs.in_lo;
	ch->ce_out_hi = sum.regs.out_hi;
	ch->ce_out_lo = sum.regs.out_lo;
	ch->ce_pitch_in = sum.regs.pitch_in;
	ch->ce_pitch_out = sum.regs.pitch_out;
	ch->ce_line_len = sum.regs.line_len;
	ch->ce_line_cnt = sum.regs.line_cnt;
	ch->ce_remap_ca = sum.regs.remap_ca;
	ch->ce_remap_cb = sum.regs.remap_cb;
	ch->ce_remap_comp = sum.regs.remap_comp;
	ch->ce_sem_hi = sum.regs.ce_sem_hi;
	ch->ce_sem_lo = sum.regs.ce_sem_lo;
	ch->ce_sem_pay = sum.regs.ce_sem_pay;
	ch->host_sem_hi = sum.regs.host_sem_hi;
	ch->host_sem_lo = sum.regs.host_sem_lo;
	ch->host_sem_pay = sum.regs.host_sem_pay;
	ch->host_sem_pay_hi = sum.regs.host_sem_pay_hi;
	ch->host_sem_hi2 = sum.regs.host_sem_hi2;
	ch->host_sem_lo2 = sum.regs.host_sem_lo2;
	ch->host_sem_pay2 = sum.regs.host_sem_pay2;
	ch->ce_dst_blk_size = sum.regs.dst_blk_size;
	ch->ce_dst_width = sum.regs.dst_width;
	ch->ce_dst_height = sum.regs.dst_height;
	ch->ce_dst_depth = sum.regs.dst_depth;
	ch->ce_dst_layer = sum.regs.dst_layer;
	ch->ce_dst_origin = sum.regs.dst_origin;
	ch->ce_src_blk_size = sum.regs.src_blk_size;
	ch->ce_src_width = sum.regs.src_width;
	ch->ce_src_height = sum.regs.src_height;
	ch->ce_src_depth = sum.regs.src_depth;
	ch->ce_src_layer = sum.regs.src_layer;
	ch->ce_src_origin = sum.regs.src_origin;
	ch->last_gp_put = cur;
	ch->carry_non_ce_skip = sum.regs.carry_non_ce_skip;

	if (sum.batch_dirty_full) {
		mdev_mark_pt_full_resync(m);
		ch->ce_dirty_full = true;
	} else {
		u32 di;
		for (di = 0; di < sum.dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, m->ce_batch_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, m->ce_batch_dirty_pages[di]);
		}
		for (di = 0; di < sum.miss_va_cnt; di++)
			mdev_mark_va_path_dirty(m, ch, m->ce_batch_miss_vas[di]);
	}
	if (sum.batch_dirty_bar) {
		ch->ce_dirty_bar = true;
		atomic_inc(&m->bar_tlb_gen);
	}
	if (sum.batch_touched_pt || sum.batch_did_phys) {
		ch->ce_sem_valid = sum.batch_sem_valid != 0u;
		ch->ce_sem_va = sum.batch_sem_va;
		ch->ce_sem_val = sum.batch_sem_val;
	}
	if (out_touched_pt)
		*out_touched_pt = sum.batch_touched_pt != 0u;
	if (out_did_phys)
		*out_did_phys = sum.batch_did_phys != 0u;
	if (out_pre_copied)
		*out_pre_copied = sum.batch_pre_copied != 0u;
	if (out_unapplied_pt)
		*out_unapplied_pt = sum.batch_unapplied_pt != 0u;
	return true;
}

/* -------------------------------------------------------------------------
 * PR #4: Host-Owned Immutable Physical-CE Shadow Submission Path
 *   - One-copy from guest PB -> host RO shadow_pb
 *   - One publication point (`mdev_shadow_commit_and_ring_locked`) shared by
 *     immediate and deferred pre-sync paths
 *   - Trusted retirement exclusively via host-owned completion_page
 * ------------------------------------------------------------------------- */

static u32 mdev_reap_shadow_chan_locked(struct vgpu_rs_mdev *m,
					struct vgpu_guest_chan *ch)
{
	struct vgpu_ce_shadow_retire ret;
	u64 uaddr;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->active || !ch->shadow)
		return 0u;
	memset(&ret, 0, sizeof(ret));
	if (vgpu_ce_shadow_reap(ch->shadow, m->generation, ch->submit.incarnation, &ret) != VGPU_OK)
		return 0u;
	if (ret.retired_count > 0u) {
		vgpu_fault_note_toctou_completed(m->vm_id, vgpu_ce_shadow_read_completed_seq(ch->shadow));
		uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
		if (uaddr)
			(void)mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys,
						&ret.new_guest_gp_get, 4, true);
	}
	return ret.retired_count;
}

static void mdev_reap_all_shadows(struct vgpu_rs_mdev *m)
{
	u32 ci;

	if (!m || atomic_read(&m->shadow_chan_cnt) == 0)
		return;
	if (!mutex_trylock(&m->chan_lock))
		return;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].active && m->chans[ci].shadow)
			(void)mdev_reap_shadow_chan_locked(m, &m->chans[ci]);
	}
	mutex_unlock(&m->chan_lock);
}

static void mdev_shadow_apply_regs_locked(struct vgpu_rs_mdev *m,
					  struct vgpu_guest_chan *ch,
					  const struct vgpu_ce_batch_summary *sum,
					  u32 guest_gp_put,
					  const u64 *owned_dirty_pages,
					  u32 owned_dirty_cnt,
					  bool owned_dirty_full)
{
	ch->ce_subch_mask = sum->regs.subch_mask;
	ch->ce_addr_domain_flags = sum->regs.addr_domain_flags;
	ch->ce_src_pm = sum->regs.src_pm;
	ch->ce_dst_pm = sum->regs.dst_pm;
	ch->ce_in_hi = sum->regs.in_hi;
	ch->ce_in_lo = sum->regs.in_lo;
	ch->ce_out_hi = sum->regs.out_hi;
	ch->ce_out_lo = sum->regs.out_lo;
	ch->ce_pitch_in = sum->regs.pitch_in;
	ch->ce_pitch_out = sum->regs.pitch_out;
	ch->ce_line_len = sum->regs.line_len;
	ch->ce_line_cnt = sum->regs.line_cnt;
	ch->ce_remap_ca = sum->regs.remap_ca;
	ch->ce_remap_cb = sum->regs.remap_cb;
	ch->ce_remap_comp = sum->regs.remap_comp;
	ch->ce_sem_hi = sum->regs.ce_sem_hi;
	ch->ce_sem_lo = sum->regs.ce_sem_lo;
	ch->ce_sem_pay = sum->regs.ce_sem_pay;
	ch->host_sem_hi = sum->regs.host_sem_hi;
	ch->host_sem_lo = sum->regs.host_sem_lo;
	ch->host_sem_pay = sum->regs.host_sem_pay;
	ch->host_sem_pay_hi = sum->regs.host_sem_pay_hi;
	ch->host_sem_hi2 = sum->regs.host_sem_hi2;
	ch->host_sem_lo2 = sum->regs.host_sem_lo2;
	ch->host_sem_pay2 = sum->regs.host_sem_pay2;
	ch->ce_dst_blk_size = sum->regs.dst_blk_size;
	ch->ce_dst_width = sum->regs.dst_width;
	ch->ce_dst_height = sum->regs.dst_height;
	ch->ce_dst_depth = sum->regs.dst_depth;
	ch->ce_dst_layer = sum->regs.dst_layer;
	ch->ce_dst_origin = sum->regs.dst_origin;
	ch->ce_src_blk_size = sum->regs.src_blk_size;
	ch->ce_src_width = sum->regs.src_width;
	ch->ce_src_height = sum->regs.src_height;
	ch->ce_src_depth = sum->regs.src_depth;
	ch->ce_src_layer = sum->regs.src_layer;
	ch->ce_src_origin = sum->regs.src_origin;
	ch->last_gp_put = guest_gp_put;
	ch->carry_non_ce_skip = 0u;

	if (owned_dirty_full || sum->batch_dirty_full) {
		mdev_mark_pt_full_resync(m);
		ch->ce_dirty_full = true;
	} else if (owned_dirty_pages) {
		u32 di;
		for (di = 0; di < owned_dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, owned_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, owned_dirty_pages[di]);
		}
	} else {
		u32 di;
		for (di = 0; di < sum->dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, m->ce_batch_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, m->ce_batch_dirty_pages[di]);
		}
		for (di = 0; di < sum->miss_va_cnt; di++)
			mdev_mark_va_path_dirty(m, ch, m->ce_batch_miss_vas[di]);
	}
	if (sum->batch_dirty_bar) {
		ch->ce_dirty_bar = true;
		atomic_inc(&m->bar_tlb_gen);
	}
}

/* Single irrevocable publication point for shadowed physical-CE channels
 * (shared by BOTH immediate and deferred pre-sync paths). Caller holds chan_lock. */
static bool mdev_shadow_commit_and_ring_locked(struct vgpu_rs_mdev *m,
					       struct vgpu_guest_chan *ch,
					       const struct vgpu_doorbell_ticket *tk,
					       const struct vgpu_ce_batch_summary *sum,
					       u32 guest_gp_put,
					       u32 host_tok,
					       u64 *io_overlay_seq,
					       bool use_staged_dirty)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_ce_shadow_chan *sc = ch ? ch->shadow : NULL;
	u32 hw_put = 0;

	lockdep_assert_held(&m->chan_lock);
	if (!sc || !sc->ring || !sc->hw_userd_cpu)
		return false;
	if (m->teardown_quarantined ||
	    (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE) ||
	    m->ce_reconcile_pending != 0u ||
	    ((sum->batch_touched_pt || sum->batch_did_phys) && ch->ce_dirty_state != 0u) ||
	    ch->submit.lifecycle != VGPU_CHAN_LC_ACTIVE ||
	    ch->submit.incarnation != tk->incarnation ||
	    tk->seq <= ch->submit.last_committed_seq ||
	    ch->submit.mirror_epoch < tk->required_mirror_epoch)
		return false;

	if (vgpu_chan_submit_commit_doorbell(&ch->submit, tk) != 1u)
		return false;
	if (vgpu_ce_shadow_publish_v1(sc->ring, m->generation, ch->submit.incarnation,
				      tk->seq, &hw_put) != VGPU_OK)
		return false;

	/* Irrevocable publication: commit channel state, order PB/GPE -> hw_userd -> doorbell. */
	if (use_staged_dirty)
		mdev_shadow_apply_regs_locked(m, ch, sum, guest_gp_put,
					      sc->staged_dirty_pages, sc->staged_dirty_cnt,
					      sc->staged_dirty_full);
	else
		mdev_shadow_apply_regs_locked(m, ch, sum, guest_gp_put, NULL, 0u, false);
	ch->ce_ever_rung = true;
	/* Next shadow batch MUST emit the 5-dword prefix restoring sticky guest
	 * host_sem_* registers before its first guest method (Astra PR4 R5 #1). */
	ch->shadow_sem_restore_pending = true;
	sc->staged_valid = false;
	if (sum->batch_touched_pt || sum->batch_did_phys) {
		ch->ce_dirty_put = guest_gp_put;
		ch->ce_dirty_seq = tk->seq;
		ch->ce_dirty_overlay_seq = io_overlay_seq ? *io_overlay_seq : 0ULL;
		if (io_overlay_seq)
			*io_overlay_seq = 0ULL;
		ch->ce_dirty_unapplied_pt = (sum->batch_unapplied_pt != 0u ||
					     (sum->batch_touched_pt != 0u && !sum->batch_pre_copied));
		ch->ce_dirty_state = 1u;
		if (sum->batch_touched_pt)
			atomic_set(&m->pt_vram_dirty, 1);
	}
	dma_wmb();
	WRITE_ONCE(((u32 *)sc->hw_userd_cpu)[0x8c / 4], hw_put);
	wmb();
	atomic_set(&m->doorbell_seen, 1);
	vgpu_rs_phys_write32(d, d->chip.reg_vf_doorbell, host_tok);
	return true;
}

/* Unified checked post-completion VAS reconciliation finisher (Astra PR #4 R3 #3).
 * Caller MUST already hold `pending_claims` increments on `m->ce_reconcile_pending`
 * obtained from `mdev_consume_completed_dirty_owner_locked` under `chan_lock`,
 * and MUST NOT hold `chan_lock` on entry. */
static void mdev_finish_ce_reconcile(struct vgpu_rs_mdev *m, u32 pending_claims)
{
	int rec_rc;

	if (pending_claims == 0u)
		return;
	rec_rc = mdev_sync_all_vas(m);

	if (rec_rc == 0 &&
	    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_RECONCILE_FAIL))
		rec_rc = -EIO;

	mutex_lock(&m->chan_lock);
	if (rec_rc != 0) {
		/* Close admission & quarantine BEFORE decrementing reconcile_pending
		 * and waking waiters so no waiter can submit against stale PTs! */
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
		m->teardown_quarantined = true;
		m->mmu_flush_pending = true;
		vgpu_fault_note_reconcile_quarantined();
		pr_err("vgpu_rs[vm%u]: post-CE VAS reconciliation failed rc=%d — closing admission & quarantining\n",
		       m->vm_id, rec_rc);
	}
	if (m->ce_reconcile_pending >= pending_claims)
		m->ce_reconcile_pending -= pending_claims;
	else
		m->ce_reconcile_pending = 0u;
	if (m->ce_reconcile_pending == 0u) {
		if (rec_rc == 0 && !m->mmu_flush_pending &&
		    !m->teardown_quarantined) {
			u32 ri;
			for (ri = 0; ri < ARRAY_SIZE(m->chans); ri++) {
				struct vgpu_guest_chan *rch = &m->chans[ri];
				if (rch->active &&
				    rch->submit.lifecycle == VGPU_CHAN_LC_ACTIVE)
					(void)vgpu_chan_submit_note_flushed(&rch->submit,
									    m->mirror_epoch);
			}
		}
		wake_up_all(&m->reconcile_wq);
	}
	mutex_unlock(&m->chan_lock);
}

/* Unified checked post-completion overlay retirement & VAS reconciliation helper
 * shared by BOTH shadowed waiter and doorbell re-entry paths (Astra PR #4 R1/R3 #3).
 * Uses `mdev_consume_completed_dirty_owner_locked` so `(incarnation, seq)` is
 * claimed AT MOST ONCE across drain, waiter, and re-entry. */
static void mdev_complete_ce_reconcile(struct vgpu_rs_mdev *m,
				       u32 wait_ci,
				       u64 wait_incarnation,
				       u64 wait_seq,
				       bool wait_unapplied_pt)
{
	bool need_reconcile = false;

	mutex_lock(&m->chan_lock);
	if (wait_ci < ARRAY_SIZE(m->chans) &&
	    m->chans[wait_ci].active &&
	    m->chans[wait_ci].ce_dirty_state != 0u &&
	    m->chans[wait_ci].submit.incarnation == wait_incarnation &&
	    m->chans[wait_ci].ce_dirty_seq == wait_seq) {
		need_reconcile = mdev_consume_completed_dirty_owner_locked(
			m, &m->chans[wait_ci], wait_unapplied_pt);
	}
	mutex_unlock(&m->chan_lock);

	if (need_reconcile)
		mdev_finish_ce_reconcile(m, 1u);
}

static bool mdev_is_shadow_token(struct vgpu_rs_mdev *m, u32 host_tok)
{
	u32 ci;
	bool is_sh = false;

	mutex_lock(&m->chan_lock);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].active && m->chans[ci].work_token == host_tok) {
			is_sh = (m->chans[ci].shadow != NULL);
			break;
		}
	}
	mutex_unlock(&m->chan_lock);
	return is_sh;
}

static void mdev_handle_shadow_ce_doorbell(struct vgpu_rs_mdev *m, u32 host_tok,
					   bool pinned_target, u32 target_ci,
					   u64 target_incarnation, u64 target_gen)
{
	struct vgpu_ce_batch_summary sum;
	struct vgpu_ce_retry_sem rsem;
	struct vgpu_doorbell_ticket tk;
	LIST_HEAD(staged_pres);
	u32 retry;
	u32 ring_pressure_waits = 0;
	u32 rescan_rounds = 0;

	for (retry = 0; retry < 4000u && !fatal_signal_pending(current); retry++) {
		struct vgpu_guest_chan *ch = NULL;
		struct vgpu_ce_shadow_chan *sc = NULL;
		u32 ci = 0, guest_gp_put = 0, entries = 0, cur = 0;
		u32 snap_cnt = 0, nonempty_cnt = 0, total_dw = 0, need_gpes = 0;
		u32 pb_cursor = 0, gpe_out_idx = 0, inst_cnt = 0, j;
		u64 this_seq = 0, overlay_seq = 0, pre_dma_gen = 0;
		u64 wait_incarnation = 0;
		u32 wait_ci = 0;
		bool need_pre_sync = false;
		bool wait_backpressure = false;
		bool committed = false;
		bool wait_trusted = false;
		bool wait_unapplied_pt = false;
		bool need_restore = false;
		bool ok_all = true;
		struct vgpu_ce_chan_regs init_regs;
		struct vgpu_ce_shadow_reservation res;
		struct vgpu_ce_scan_cb_ctx cb_ctx;
		struct vgpu_ce_scan_ops scan_ops;
		u32 restore_pb[VGPU_CE_SHADOW_RESTORE_PB_DW];
		u32 restore_dw = 0;
		u32 comp_pb[VGPU_CE_SHADOW_COMP_PB_DW];
		u32 comp_dw = 0;
		u32 overhead_dw = 0;
		u64 ce_t0;
		int32_t rrc;

		memset(&sum, 0, sizeof(sum));
		memset(&rsem, 0, sizeof(rsem));
		memset(&tk, 0, sizeof(tk));
		memset(&init_regs, 0, sizeof(init_regs));
		memset(&res, 0, sizeof(res));

		mutex_lock(&m->chan_lock);
		if (!mdev_hw_admitted_locked(m)) {
			mutex_unlock(&m->chan_lock);
			return;
		}
		if (pinned_target) {
			if (m->generation == target_gen &&
			    target_ci < ARRAY_SIZE(m->chans) &&
			    m->chans[target_ci].active &&
			    m->chans[target_ci].work_token == host_tok &&
			    m->chans[target_ci].submit.incarnation == target_incarnation) {
				ci = target_ci;
				ch = &m->chans[ci];
				sc = ch->shadow;
			}
		} else {
			for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
				if (m->chans[ci].active && m->chans[ci].work_token == host_tok) {
					ch = &m->chans[ci];
					sc = ch->shadow;
					break;
				}
			}
		}
		if (!ch || !sc || !sc->ring || !m->ce_batch_state || !mdev_slice_lease_valid(m)) {
			mutex_unlock(&m->chan_lock);
			return;
		}
		if (!ch->mirror_installed ||
		    ch->submit.lifecycle != VGPU_CHAN_LC_ACTIVE) {
			mutex_unlock(&m->chan_lock);
			pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED SHADOW DOORBELL tok=0x%x (unmirrored/lc=%u)\n",
					    m->vm_id, host_tok, ch->submit.lifecycle);
			return;
		}
		if (ch->pending_submit_seq != 0ULL) {
			/* Latch demand for the active incarnation so the current pre-sync
			 * owner rescans guest GP_PUT right after committing or aborting
			 * without requiring a third doorbell (Astra PR #4 Round-2 #9). */
			ch->rescan_requested = true;
			mutex_unlock(&m->chan_lock);
			return;
		}
		ch->rescan_requested = false;

		/* Reap any completed leases first so ring space and guest GP_GET are fresh. */
		(void)mdev_reap_shadow_chan_locked(m, ch);
		if (ch->ce_dirty_state != 0u &&
		    vgpu_ce_shadow_read_completed_seq(sc) >= ch->ce_dirty_seq) {
			/* Reconcile an earlier dirty owner that finished after its waiter timed out
			 * BEFORE evaluating or publishing any new submission (Astra PR #4 Round-2 #6). */
			u32 r_ci = ci;
			u64 r_inc = ch->submit.incarnation;
			u64 r_seq = ch->ce_dirty_seq;
			bool r_unapp = ch->ce_dirty_unapplied_pt;
			mutex_unlock(&m->chan_lock);
			mdev_complete_ce_reconcile(m, r_ci, r_inc, r_seq, r_unapp);
			continue;
		}

		/* Snapshot guest USERD.GP_PUT once. */
		{
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			if (mdev_guest_mem_rw(m, uaddr + 0x8cu, ch->userd_is_sys, &guest_gp_put, 4, false)) {
				mutex_unlock(&m->chan_lock);
				pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE fail: userd read uaddr=0x%llx\n",
						    m->vm_id, uaddr);
				return;
			}
			if (guest_gp_put != ch->last_gp_put && !ch->userd_active) {
				ch->userd_active = uaddr;
			} else if (guest_gp_put == ch->last_gp_put && ch->userd_alt && !ch->userd_active) {
				u32 alt_put = 0;
				if (!mdev_guest_mem_rw(m, ch->userd_alt + 0x8cu, ch->userd_is_sys,
						       &alt_put, 4, false) &&
				    alt_put != ch->last_gp_put) {
					guest_gp_put = alt_put;
					ch->userd_active = ch->userd_alt;
				}
			}
		}

		entries = sc->guest_gpe_cap;
		if (guest_gp_put >= entries) {
			mutex_unlock(&m->chan_lock);
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE fail: guest_gp_put=%u >= %u\n",
					    m->vm_id, guest_gp_put, entries);
			return;
		}
		if (guest_gp_put == ch->last_gp_put) {
			mutex_unlock(&m->chan_lock);
			return;
		}

		ce_t0 = ktime_get_ns();
		need_restore = ch->shadow_sem_restore_pending;
		overhead_dw = VGPU_CE_SHADOW_COMP_PB_DW +
			      (need_restore ? VGPU_CE_SHADOW_RESTORE_PB_DW : 0u);

		/* Snapshot all guest GPEs ONCE before reserving or copying pushbuffers. */
		cur = ch->last_gp_put;
		while (cur != guest_gp_put) {
			u32 gpe[2] = { 0, 0 };
			u64 pb_va;
			u32 dw;

			if (snap_cnt >= VGPU_CE_SHADOW_MAX_BATCH_GPES) {
				ok_all = false;
				break;
			}
			if (mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)cur * 8ULL, gpe, 8, false)) {
				ok_all = false;
				break;
			}
			if ((gpe[0] & 3u) != 0u || (gpe[1] & (1u << 8)) != 0u) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE reject conditional/reserved GPE=[0x%x,0x%x]\n",
						    m->vm_id, gpe[0], gpe[1]);
				ok_all = false;
				break;
			}
			pb_va = ((u64)(gpe[1] & 0xffu) << 32) | (u64)(gpe[0] & ~3u);
			dw = (gpe[1] >> 10) & 0x1fffffu;
			if (dw > 65536u) {
				ok_all = false;
				break;
			}
			if (dw == 0u) {
				/* Allow only pure OPCODE_NOP (0); reject ILLEGAL / CRC control GPEs. */
				if (gpe[0] != 0u || (gpe[1] & 0x7fffffffu) != 0u) {
					ok_all = false;
					break;
				}
			} else {
				if (total_dw > VGPU_CE_SHADOW_PB_CAP_DW - overhead_dw ||
				    dw > VGPU_CE_SHADOW_PB_CAP_DW - overhead_dw - total_dw) {
					ok_all = false;
					break;
				}
				sc->snap_gpes[snap_cnt].gpe0 = gpe[0];
				sc->snap_gpes[snap_cnt].gpe1 = gpe[1];
				sc->snap_gpes[snap_cnt].pb_va = pb_va;
				sc->snap_gpes[snap_cnt].dw = dw;
				sc->snap_gpes[snap_cnt].rel_off_dw = 0;
				total_dw += dw;
				nonempty_cnt++;
				snap_cnt++;
			}
			cur = (cur + 1u) % entries;
		}
		if (!ok_all) {
			mutex_unlock(&m->chan_lock);
			atomic64_inc(&m->prof_ce_ops);
			atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);
			return;
		}

		total_dw += overhead_dw;
		need_gpes = nonempty_cnt + 1u + (need_restore ? 1u : 0u);

		/* Reserve contiguous unpublished span in Verus-verified CeShadowRing. */
		if (ring_pressure_waits == 0u &&
		    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_RING_PRESSURE)) {
			rrc = VGPU_ERR_AGAIN;
			ring_pressure_waits = 1u;
		} else {
			rrc = vgpu_ce_shadow_reserve_v1(sc->ring, total_dw, need_gpes, guest_gp_put, &res);
		}
		if (rrc == VGPU_ERR_AGAIN) {
			if (retry >= 3999u) {
				/* Bounded backpressure timeout exceeded: fail closed with terminal
				 * channel/VM quarantine instead of silently dropping guest PUT. */
				(void)vgpu_chan_submit_quarantine(&ch->submit);
				if (m->rel_fsm)
					(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
				mutex_unlock(&m->chan_lock);
				pr_err("vgpu_rs[vm%u]: shadow CE ring full timeout on ho=0x%x — quarantining\n",
				       m->vm_id, ch->ho);
				return;
			}
			wait_backpressure = true;
			mutex_unlock(&m->chan_lock);
		} else if (rrc != VGPU_OK) {
			mutex_unlock(&m->chan_lock);
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE deterministic reject rrc=%d dw=%u gpes=%u\n",
					    m->vm_id, rrc, total_dw, need_gpes);
			return;
		}

		if (wait_backpressure) {
			usleep_range(200, 500);
			continue;
		}
		if (ring_pressure_waits != 0u) {
			vgpu_fault_note_ring_pressure_recovered();
			ring_pressure_waits = 0u;
		}

		/* Initialize Verus-backed CE batch scanner from channel sticky regs
		 * via the shared loader so addr_domain_flags always persists across
		 * shadow doorbell boundaries (Astra PR #4 Round-4 #2). */
		mdev_ce_load_init_regs(ch, &init_regs, false);

		inst_cnt = mdev_snapshot_inst_bases(m, m->ce_inst_snap, ARRAY_SIZE(m->ce_inst_snap));
		if (vgpu_ce_batch_init_v1(m->ce_batch_state, &init_regs, 3u,
					  (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) ? 1u : 0u,
					  m->slice.base, m->slice.size,
					  m->ce_inst_snap, inst_cnt) != VGPU_OK) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mutex_unlock(&m->chan_lock);
			return;
		}

		cb_ctx.m = m;
		cb_ctx.ch = ch;
		cb_ctx.staged_pres = &staged_pres;
		scan_ops.ctx = &cb_ctx;
		scan_ops.pin_gpa = mdev_ce_pin_gpa_cb;
		scan_ops.wait_acquire_sem = mdev_ce_wait_acq_cb;
		scan_ops.walk_chan_va = mdev_ce_walk_va_cb;
		scan_ops.test_bloom = mdev_ce_test_bloom_cb;
		scan_ops.is_host_vram_zero = mdev_ce_vram_zero_cb;
		scan_ops.stage_precopy_sys = mdev_ce_stage_sys_cb;
		scan_ops.stage_precopy_va = mdev_ce_stage_va_cb;
		scan_ops.stage_precopy_fill = mdev_ce_stage_fill_cb;

		/* ONE-COPY: emit optional 5-dword sticky host_sem restore prefix first
		 * (charged to this reservation), then read each guest PB ONCE, validate &
		 * relocate in place, and write into unpublished host shadow_pb span! */
		pb_cursor = res.pb_start_dw;
		if (need_restore) {
			if (vgpu_ce_shadow_build_restore_pb_v1(restore_pb, VGPU_CE_SHADOW_RESTORE_PB_DW,
							       ch->host_sem_lo, ch->host_sem_hi,
							       ch->host_sem_pay, ch->host_sem_pay_hi,
							       &restore_dw) != VGPU_OK ||
			    restore_dw != VGPU_CE_SHADOW_RESTORE_PB_DW ||
			    vgpu_ce_shadow_pb_copy_in(sc, pb_cursor, restore_pb, restore_dw) != 0) {
				ok_all = false;
			} else {
				pb_cursor += restore_dw;
			}
		}
		for (j = 0; j < snap_cnt && ok_all; j++) {
			struct vgpu_ce_shadow_snap_gpe *g = &sc->snap_gpes[j];
			uint32_t dirty_u32 = 0u;
			int32_t s_rc;

			if (m->ce_orig_scratch_dw < g->dw) {
				size_t new_dw = max_t(size_t, g->dw, 256u);
				u32 *nb = kvmalloc_array(new_dw, sizeof(u32), GFP_KERNEL);
				if (!nb) {
					ok_all = false;
					break;
				}
				kvfree(m->ce_orig_scratch);
				m->ce_orig_scratch = nb;
				m->ce_orig_scratch_dw = new_dw;
			}
			if (mdev_ce_rw_va(m, ch, g->pb_va, m->ce_orig_scratch,
					  (size_t)g->dw * sizeof(u32), false)) {
				ok_all = false;
				break;
			}
			s_rc = vgpu_ce_scan_pb_v1(m->ce_batch_state, &scan_ops,
						  m->ce_orig_scratch, g->dw, &dirty_u32);
			if (s_rc != VGPU_OK) {
				ok_all = false;
				break;
			}
			if (vgpu_ce_shadow_pb_copy_in(sc, pb_cursor, m->ce_orig_scratch, g->dw) != 0) {
				ok_all = false;
				break;
			}
			g->rel_off_dw = pb_cursor - res.pb_start_dw;
			pb_cursor += g->dw;
		}

		(void)vgpu_ce_batch_finish_v1(m->ce_batch_state, &sum,
					      m->ce_batch_dirty_pages, ARRAY_SIZE(m->ce_batch_dirty_pages),
					      m->ce_batch_miss_vas, ARRAY_SIZE(m->ce_batch_miss_vas));
		atomic64_inc(&m->prof_ce_ops);
		atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);

		/* Check unsatisfied leading ACQUIRE retry BEFORE sealing. */
		if (ok_all && retry == 0u && sum.batch_unsat_acq &&
		    (sum.batch_unapplied_pt || sum.miss_va_cnt > 0u) && sum.unsat_sva) {
			u64 rpa = 0;
			bool rsys = false;
			if (!mdev_chan_gmmu_walk(m, ch, sum.unsat_sva, &rpa, &rsys)) {
				u32 mi;
				rsem.needed = true;
				rsem.is_va_miss = (sum.miss_va_cnt > 0u);
				rsem.pa = rpa;
				rsem.is_sys = rsys;
				rsem.val = sum.unsat_want;
				rsem.miss_va_cnt = min_t(u32, sum.miss_va_cnt, ARRAY_SIZE(rsem.miss_vas));
				for (mi = 0; mi < rsem.miss_va_cnt; mi++)
					rsem.miss_vas[mi] = m->ce_batch_miss_vas[mi];
			}
		}

		if (!ok_all || rsem.needed) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			if (!ok_all && sum.fail_reason != 0u)
				pr_warn_ratelimited("vgpu_rs[vm%u]: SHADOW CE guard reject reason=%u w0=0x%llx w1=0x%llx\n",
						    m->vm_id, sum.fail_reason, sum.fail_word0, sum.fail_word1);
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
						if (m->chans[ci].active && m->chans[ci].work_token == host_tok) {
							for (mi = 0; mi < rsem.miss_va_cnt; mi++)
								mdev_mark_va_path_dirty(m, &m->chans[ci], rsem.miss_vas[mi]);
							break;
						}
					}
					mutex_unlock(&m->chan_lock);
					(void)mdev_sync_all_vas(m);
				}
				continue;
			}
			return;
		}

		/* Serialize dirty submissions: never overwrite an active dirty owner's
		 * ce_dirty_seq / ce_dirty_overlay_seq (Astra PR #4 Round-2 #6). */
		if ((sum.batch_touched_pt || sum.batch_did_phys) && ch->ce_dirty_state != 0u) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			if (retry >= 3999u) {
				(void)vgpu_chan_submit_quarantine(&ch->submit);
				if (m->rel_fsm)
					(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
				mutex_unlock(&m->chan_lock);
				pr_err("vgpu_rs[vm%u]: shadow CE dirty owner seq=%llu did not retire — quarantining\n",
				       m->vm_id, ch->ce_dirty_seq);
				return;
			}
			mutex_unlock(&m->chan_lock);
			usleep_range(200, 500);
			continue;
		}

		/* Allocate strictly monotonic sequence & build 9-dword host completion PB
		 * terminating strictly on SEM_EXECUTE (zero trailing commands, Astra PR4 R5 #1). */
		this_seq = ++m->submit_seq;
		if (vgpu_ce_shadow_build_comp_pb_v1(comp_pb, VGPU_CE_SHADOW_COMP_PB_DW,
						    this_seq, &comp_dw) != VGPU_OK ||
		    comp_dw != VGPU_CE_SHADOW_COMP_PB_DW ||
		    vgpu_ce_shadow_pb_copy_in(sc, pb_cursor, comp_pb, comp_dw) != 0) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			mutex_unlock(&m->chan_lock);
			return;
		}

		gpe_out_idx = res.gpe_start;
		if (need_restore) {
			u32 rg0 = 0, rg1 = 0;
			if (vgpu_ce_shadow_rebuild_gpe_v1(sc->ring, res.res_id,
							  0u, 0u, 0u,
							  restore_dw, &rg0, &rg1) != VGPU_OK ||
			    vgpu_ce_shadow_gpe_write(sc, gpe_out_idx, rg0, rg1) != 0) {
				ok_all = false;
			} else {
				gpe_out_idx = (gpe_out_idx + 1u) % VGPU_CE_SHADOW_GPE_CAP;
			}
		}
		for (j = 0; j < snap_cnt && ok_all; j++) {
			struct vgpu_ce_shadow_snap_gpe *g = &sc->snap_gpes[j];
			u32 hg0 = 0, hg1 = 0;

			if (vgpu_ce_shadow_rebuild_gpe_v1(sc->ring, res.res_id,
							  g->gpe0, g->gpe1,
							  g->rel_off_dw,
							  g->dw, &hg0, &hg1) != VGPU_OK ||
			    vgpu_ce_shadow_gpe_write(sc, gpe_out_idx, hg0, hg1) != 0) {
				ok_all = false;
				break;
			}
			gpe_out_idx = (gpe_out_idx + 1u) % VGPU_CE_SHADOW_GPE_CAP;
		}
		if (ok_all) {
			u32 cg0 = 0, cg1 = 0;
			u32 comp_rel_off_dw = pb_cursor - res.pb_start_dw;
			if (vgpu_ce_shadow_rebuild_gpe_v1(sc->ring, res.res_id,
							  0u, 0u, comp_rel_off_dw,
							  comp_dw, &cg0, &cg1) != VGPU_OK ||
			    vgpu_ce_shadow_gpe_write(sc, gpe_out_idx, cg0, cg1) != 0 ||
			    vgpu_ce_shadow_seal_v1(sc->ring) != VGPU_OK)
				ok_all = false;
		}
		if (!ok_all) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE rebuild/seal rejected snap_cnt=%u res_id=%llu\n",
					    m->vm_id, snap_cnt, res.res_id);
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			mutex_unlock(&m->chan_lock);
			return;
		}

		/* Test-only post-seal TOCTOU probe: poison the GUEST's original PB with
		 * NVC56F_ILLEGAL (method 0x0004) AFTER host shadow_pb is sealed and BEFORE
		 * ringing hardware. If hardware ever re-fetched guest memory, GA102 would
		 * immediately fault with ILLEGAL_METHOD; instead it runs only shadow_pb! */
		if (snap_cnt > 0u && sc->snap_gpes[0].dw >= 2u &&
		    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_POST_SEAL_TOCTOU)) {
			u32 poison[2] = { 0x20010001u, 0xdeadbeefu }; /* NVC56F_ILLEGAL */
			if (mdev_ce_rw_va(m, ch, sc->snap_gpes[0].pb_va, poison, sizeof(poison), true) == 0) {
				dma_wmb();
				vgpu_fault_note_toctou_mutated(m->vm_id, this_seq);
				wait_trusted = true;
			}
		}

		if (!list_empty(&staged_pres)) {
			sum.batch_pre_copied = 1u;
			sum.batch_unapplied_pt = 1u;
		}

		tk.incarnation = ch->submit.incarnation;
		tk.seq = this_seq;
		tk.required_mirror_epoch = m->mirror_epoch;
		tk.pre_sync_ok = 1u;
		tk.vm_quarantined = 0u;
		wait_ci = ci;
		wait_incarnation = ch->submit.incarnation;
		wait_trusted = wait_trusted || (sum.batch_touched_pt != 0u || sum.batch_did_phys != 0u);
		wait_unapplied_pt = (sum.batch_unapplied_pt != 0u ||
				     (sum.batch_touched_pt != 0u && !sum.batch_pre_copied));

		if (sum.batch_pre_copied ||
		    m->mmu_flush_pending ||
		    m->ce_reconcile_pending != 0u ||
		    ch->submit.mirror_epoch < m->mirror_epoch ||
		    vgpu_fault_peek(m->vm_id, m->generation, VGPU_FAULT_UNMAP_DURING_PREP)) {
			u32 di;
			need_pre_sync = true;
			pre_dma_gen = m->dma_unmap_gen;
			ch->pending_submit_seq = this_seq;
			ch->pending_submit_canceled = false;
			sc->staged_res = res;
			sc->staged_guest_put = guest_gp_put;
			sc->staged_seq = this_seq;
			sc->staged_valid = true;
			/* Copy bounded dirty-page summary into ticket-owned storage BEFORE
			 * unlocking chan_lock so another channel's scan can NEVER clobber
			 * our dirty set; fall back conservatively to full resync on overflow. */
			if (sum.batch_dirty_full || sum.miss_va_cnt > 0u ||
			    sum.dirty_cnt > ARRAY_SIZE(sc->staged_dirty_pages)) {
				sc->staged_dirty_full = true;
				sc->staged_dirty_cnt = 0u;
			} else {
				sc->staged_dirty_full = false;
				sc->staged_dirty_cnt = sum.dirty_cnt;
				for (di = 0; di < sum.dirty_cnt; di++)
					sc->staged_dirty_pages[di] = m->ce_batch_dirty_pages[di];
			}
			mutex_unlock(&m->chan_lock);
		} else {
			committed = mdev_shadow_commit_and_ring_locked(m, ch, &tk, &sum,
								       guest_gp_put, host_tok, NULL, false);
			if (!committed)
				(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mutex_unlock(&m->chan_lock);
		}

		if (need_pre_sync) {
			int pre_rc;
			bool hold_pending = false;
			bool injected_unmap = false;
			u32 pre_hw_put = 0, pre_leases = 0;

			if (!list_empty(&staged_pres)) {
				struct vgpu_ce_staged_pre *sp, *sp_tmp;
				overlay_seq = this_seq;
				mutex_lock(&m->pt_lock);
				list_for_each_entry_safe(sp, sp_tmp, &staged_pres, lnode) {
					u64 g_lo = (sp->h_pa >= m->slice.base) ? (sp->h_pa - m->slice.base) : 0ULL;
					u64 pg = g_lo & ~0xfffULL;
					u64 last_pg = (g_lo + (sp->len ? sp->len - 1ULL : 0ULL)) & ~0xfffULL;
					sp->owner_seq = overlay_seq;
					sp->chan_idx = wait_ci;
					sp->chan_incarnation = wait_incarnation;
					list_move_tail(&sp->lnode, &m->ce_pre_overlays);
					while (pg <= last_pg) {
						mdev_mark_pt_page_dirty(m, pg);
						if (pg > last_pg - 0x1000ULL)
							break;
						pg += 0x1000ULL;
					}
				}
				mutex_unlock(&m->pt_lock);
			}
			if (READ_ONCE(m->ce_reconcile_pending) != 0u)
				wait_event_timeout(m->reconcile_wq,
						   READ_ONCE(m->ce_reconcile_pending) == 0u,
						   msecs_to_jiffies(2000));
			pre_rc = mdev_sync_all_vas(m);

			mutex_lock(&m->chan_lock);
			if (vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_UNMAP_DURING_PREP)) {
				m->dma_unmap_gen++;
				injected_unmap = true;
				if (wait_ci < ARRAY_SIZE(m->chans) && m->chans[wait_ci].shadow) {
					struct vgpu_ce_shadow_chan *psc = m->chans[wait_ci].shadow;
					struct vgpu_ce_shadow_stats st_pre;
					if (psc->hw_userd_cpu)
						pre_hw_put = READ_ONCE(((const u32 *)psc->hw_userd_cpu)[0x8c / 4]);
					if (psc->ring && vgpu_ce_shadow_stats_v1(psc->ring, &st_pre) == VGPU_OK)
						pre_leases = st_pre.lease_count;
				}
			}
			if (wait_ci < ARRAY_SIZE(m->chans)) {
				struct vgpu_guest_chan *pch = &m->chans[wait_ci];
				bool owns = (pch->active && pch->shadow &&
					     pch->submit.incarnation == wait_incarnation &&
					     pch->pending_submit_seq == this_seq);
				bool canceled = pch->pending_submit_canceled ||
						(m->dma_unmap_gen != pre_dma_gen);

				tk.required_mirror_epoch = m->mirror_epoch;
				tk.pre_sync_ok = (pre_rc == 0) ? 1u : 0u;
				if (owns && !canceled && pre_rc == 0 && pch->work_token == host_tok)
					committed = mdev_shadow_commit_and_ring_locked(m, pch, &tk, &sum,
										       guest_gp_put, host_tok,
										       &overlay_seq, true);
				if (committed) {
					pch->pending_submit_seq = 0ULL;
					pch->pending_submit_canceled = false;
				} else if (owns) {
					(void)vgpu_ce_shadow_abort_unpublished_v1(pch->shadow->ring);
					pch->shadow->staged_valid = false;
					if (injected_unmap) {
						u32 post_hw_put = 0, post_leases = 0, post_pb_used = 0;
						struct vgpu_ce_shadow_stats st_post;
						if (pch->shadow->hw_userd_cpu)
							post_hw_put = READ_ONCE(((const u32 *)pch->shadow->hw_userd_cpu)[0x8c / 4]);
						if (pch->shadow->ring &&
						    vgpu_ce_shadow_stats_v1(pch->shadow->ring, &st_post) == VGPU_OK) {
							post_leases = st_post.lease_count;
							post_pb_used = st_post.pb_used_dw;
						}
						vgpu_fault_note_unmap_prep_abort(post_hw_put - pre_hw_put,
										 post_leases - pre_leases,
										 post_pb_used);
					}
					if (overlay_seq) {
						hold_pending = true;
					} else {
						pch->pending_submit_seq = 0ULL;
						pch->pending_submit_canceled = false;
					}
				}
			}
			mutex_unlock(&m->chan_lock);

			if (!committed && overlay_seq) {
				int ev_rc;
				mdev_detach_ce_pre_overlays(m, overlay_seq);
				overlay_seq = 0ULL;
				ev_rc = mdev_sync_all_vas(m);
				if (ev_rc != 0) {
					mutex_lock(&m->chan_lock);
					if (m->rel_fsm)
						(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
					m->teardown_quarantined = true;
					mutex_unlock(&m->chan_lock);
				}
				if (hold_pending) {
					mutex_lock(&m->chan_lock);
					if (wait_ci < ARRAY_SIZE(m->chans) &&
					    m->chans[wait_ci].pending_submit_seq == this_seq) {
						m->chans[wait_ci].pending_submit_seq = 0ULL;
						m->chans[wait_ci].pending_submit_canceled = false;
					}
					mutex_unlock(&m->chan_lock);
				}
			}
		}

		/* Trusted completion wait for PT / physical CE batches (reads ONLY host comp_cpu). */
		if (committed && wait_trusted) {
			bool done = false;
			u32 polls;

			for (polls = 0; polls < 4000u && !fatal_signal_pending(current); polls++) {
				u64 cseq = 0;
				mutex_lock(&m->chan_lock);
				if (wait_ci < ARRAY_SIZE(m->chans) &&
				    m->chans[wait_ci].active &&
				    m->chans[wait_ci].shadow &&
				    m->chans[wait_ci].submit.incarnation == wait_incarnation) {
					cseq = vgpu_ce_shadow_read_completed_seq(m->chans[wait_ci].shadow);
					if (cseq >= this_seq) {
						(void)mdev_reap_shadow_chan_locked(m, &m->chans[wait_ci]);
						done = true;
					}
				} else {
					done = true;
				}
				mutex_unlock(&m->chan_lock);
				if (done)
					break;
				if (polls < 40u)
					udelay(10);
				else
					usleep_range(50, 150);
			}

			if (done) {
				mdev_complete_ce_reconcile(m, wait_ci, wait_incarnation,
							   this_seq, wait_unapplied_pt);
			} else {
				/* Timeout after publication: NEVER abort or reclaim lease!
				 * Retain lease until trusted completion or confirmed isolation. */
				u32 ip0 = 0, ip1 = 0, hgg = 0, hgp = 0;
				u64 d3 = 0, d2 = 0, d1 = 0, d0 = 0, pt0 = 0;
				mutex_lock(&m->chan_lock);
				if (wait_ci < ARRAY_SIZE(m->chans) && m->chans[wait_ci].shadow) {
					struct vgpu_ce_shadow_chan *dsc = m->chans[wait_ci].shadow;
					if (dsc->hw_inst_cpu) {
						ip0 = get_unaligned_le32((const u8 *)dsc->hw_inst_cpu + 0x200u);
						ip1 = get_unaligned_le32((const u8 *)dsc->hw_inst_cpu + 0x204u);
					}
					if (dsc->hw_userd_cpu) {
						hgg = READ_ONCE(((const u32 *)dsc->hw_userd_cpu)[0x88 / 4]);
						hgp = READ_ONCE(((const u32 *)dsc->hw_userd_cpu)[0x8c / 4]);
					}
					if (dsc->priv_pd3_cpu) d3 = dsc->priv_pd3_cpu[0];
					if (dsc->priv_pd2_cpu) d2 = dsc->priv_pd2_cpu[3];
					if (dsc->priv_pd1_cpu) d1 = dsc->priv_pd1_cpu[511];
					if (dsc->priv_pd0_cpu) d0 = dsc->priv_pd0_cpu[1];
					if (dsc->priv_pt_cpu)  pt0 = dsc->priv_pt_cpu[0];
				}
				mutex_unlock(&m->chan_lock);
				pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE seq=%llu completion timeout — retaining lease (ipdb=%08x:%08x gp=%u/%u pd=%llx/%llx/%llx/%llx/%llx)\n",
						    m->vm_id, this_seq, ip1, ip0, hgg, hgp, d3, d2, d1, d0, pt0);
			}
		}

		/* Service any latched second doorbell that arrived while pending_submit_seq
		 * was held so no producer advance is ever lost (Astra PR #4 Round-2/3 #9).
		 * If the bounded inline rescan budget (64) is reached with demand still
		 * latched, serialize schedule_work() with rescan_work_stop under chan_lock
		 * so close/remove cancel_work_sync() can never race a late requeue
		 * (Astra PR #4 Round-4 #3). */
		{
			bool do_rescan = false;

			mutex_lock(&m->chan_lock);
			if (mdev_hw_admitted_locked(m) &&
			    !READ_ONCE(m->rescan_work_stop) &&
			    wait_ci < ARRAY_SIZE(m->chans) &&
			    m->chans[wait_ci].active &&
			    m->chans[wait_ci].submit.incarnation == wait_incarnation &&
			    m->chans[wait_ci].pending_submit_seq == 0ULL &&
			    m->chans[wait_ci].rescan_requested) {
				if (rescan_rounds < 64u) {
					m->chans[wait_ci].rescan_requested = false;
					do_rescan = true;
					rescan_rounds++;
				} else {
					schedule_work(&m->shadow_rescan_work);
				}
			}
			mutex_unlock(&m->chan_lock);
			if (do_rescan)
				continue;
		}
		return;
	}
}

static void mdev_shadow_rescan_work_fn(struct work_struct *work)
{
	struct vgpu_rs_mdev *m = container_of(work, struct vgpu_rs_mdev, shadow_rescan_work);
	u32 ci;

	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		u32 tok = 0u;
		u64 inc = 0ULL;
		u64 gen = 0ULL;

		mutex_lock(&m->chan_lock);
		if (READ_ONCE(m->rescan_work_stop) || !mdev_hw_admitted_locked(m)) {
			mutex_unlock(&m->chan_lock);
			return;
		}
		if (m->chans[ci].active &&
		    m->chans[ci].shadow &&
		    m->chans[ci].submit.lifecycle == VGPU_CHAN_LC_ACTIVE &&
		    m->chans[ci].pending_submit_seq == 0ULL &&
		    m->chans[ci].rescan_requested) {
			m->chans[ci].rescan_requested = false;
			tok = m->chans[ci].work_token;
			inc = m->chans[ci].submit.incarnation;
			gen = m->generation;
			/* Account background rescan in active_doorbells BEFORE dropping
			 * chan_lock so teardown and PF-stop drains always wait for it
			 * (Astra PR #4 Round-4 #3). */
			if (tok)
				m->active_doorbells++;
		}
		mutex_unlock(&m->chan_lock);

		if (tok) {
			bool sync_ok = true;

			if (mdev_bar1_needs_sync(m) && mdev_sync_bar1_hw(m) != 0)
				sync_ok = false;
			if (sync_ok && READ_ONCE(m->ce_reconcile_pending) != 0u)
				wait_event_timeout(m->reconcile_wq,
						   READ_ONCE(m->ce_reconcile_pending) == 0u,
						   msecs_to_jiffies(2000));
			if (sync_ok) {
				mdev_mark_bar1_mapped_pts_dirty(m);
				if (mdev_sync_all_vas(m) != 0)
					sync_ok = false;
			}
			if (sync_ok)
				mdev_handle_shadow_ce_doorbell(m, tok, true, ci, inc, gen);

			mutex_lock(&m->chan_lock);
			if (m->active_doorbells > 0u)
				m->active_doorbells--;
			if (m->active_doorbells == 0u)
				wake_up_all(&m->doorbell_wq);
			mutex_unlock(&m->chan_lock);
		}
	}
}

static bool guest_free_all_root_clients(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	u32 *snap;
	bool all_ok = true;
	bool freed_any_root = false;
	bool had_untracked = false;
	bool root_ambig = false;
	u32 i;

	snap = kcalloc(ARRAY_SIZE(m->root_clients), sizeof(u32), GFP_KERNEL);
	if (!snap)
		return false;

	/* Snapshot root_clients and unresolved-ownership flags under chan_lock -> pin_lock
	 * so an empty root list NEVER masquerades as confirmed cleanup when an ambiguous
	 * root/object allocation may still exist in firmware (PR #4 M2). */
	mutex_lock(&m->chan_lock);
	memcpy(snap, m->root_clients, sizeof(m->root_clients));
	mutex_lock(&m->pin_lock);
	root_ambig = m->root_alloc_ambiguous;
	had_untracked = m->rpc_alloc_untracked;
	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->chan_lock);

	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		u32 hc = snap[i];
		if (hc) {
			int rc = vgpu_rs_host_free_object(d, hc, hc, hc);
			pr_info("vgpu_rs[vm%u]: freed guest root client 0x%08x rc=%d\n",
				m->vm_id, hc, rc);
			if (rc != 0) {
				all_ok = false;
				mutex_lock(&m->chan_lock);
				m->teardown_quarantined = true;
				mutex_unlock(&m->chan_lock);
				if (rc == -ETIMEDOUT)
					break;
				continue;
			}
			freed_any_root = true;
			mutex_lock(&m->chan_lock);
			if (m->root_clients[i] == hc)
				m->root_clients[i] = 0;
			/* Confirmed host Root FREE of `hc` destroys every child channel under
			 * `hc` on firmware: promote ONLY unresolved shadows owned by `hc`! */
			{
				struct vgpu_ce_shadow_chan *usc, *usc_tmp;
				list_for_each_entry_safe(usc, usc_tmp, &m->shadow_unresolved_free, lnode) {
					if (usc->owner_vm_gen == m->generation &&
					    usc->owner_host_root == hc) {
						usc->fw_unresolved = false;
						list_move_tail(&usc->lnode, &m->shadow_confirmed_free);
					}
				}
				mdev_note_unresolved_shadow_stats_locked(m);
			}
			mutex_unlock(&m->chan_lock);
		}
	}
	kfree(snap);
	{
		bool still_unresolved = false;
		mutex_lock(&m->chan_lock);
		still_unresolved = !list_empty(&m->shadow_unresolved_free);
		mutex_unlock(&m->chan_lock);
		if (root_ambig || still_unresolved || (had_untracked && !freed_any_root))
			all_ok = false;
	}
	if (all_ok && vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_ROOT_FREE_FAIL)) {
		/* Real roots were already freed on firmware; withhold confirmation to
		 * exercise VM-local isolation -> PF-stop escalation cleanly. */
		all_ok = false;
	}
	if (all_ok) {
		mutex_lock(&m->chan_lock);
		m->root_client_count = 0;
		mutex_unlock(&m->chan_lock);
		/* Confirmed ordinary root teardown released every firmware object of this VM,
		 * so clear any stale ambiguous ALLOC recovery record for session restart (Astra R10). */
		mutex_lock(&m->pin_lock);
		m->rpc_alloc_untracked = false;
		mutex_unlock(&m->pin_lock);
	}

	mutex_lock(&m->map_lock);
	if (m->hmap)
		vgpu_handlemap_purge_owner(m->hmap, m->vm_id, m->generation);
	if (m->tmap)
		vgpu_tokenmap_purge_owner(m->tmap, m->vm_id, m->generation);
	mutex_unlock(&m->map_lock);

	/* Ordinary guest root cleanup NEVER forces release of firmware-visible
	 * PF golden capture DMA (`force_hw_stopped=false` retains any `fw_visible`
	 * slot until `vgpu_rs_mdev_release_golden` confirms PF stop, Astra R5 #11). */
	mutex_lock(&g_golden_lock);
	if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
		if (all_ok && !g_golden_quarantined) {
			mdev_golden_reset_unlocked(m->parent, false);
		} else {
			u32 gk;
			for (gk = 0; gk < 3u; gk++) {
				if (g_golden_bufs[gk].pf_cpu || g_golden_bufs[gk].pf_vram_pa)
					g_golden_bufs[gk].fw_visible = true;
			}
			g_golden_quarantined = true;
			pr_warn("vgpu_rs[vm%u]: root cleanup failed or golden quarantined — retaining PF buffers until confirmed FW stop\n",
				m->vm_id);
		}
	}
	mutex_unlock(&g_golden_lock);
	return all_ok;
}

/* Helper: release PF-owned golden capture buffers under g_golden_lock.
 * When `force_hw_stopped` is false, any buffer previously made visible to GSP
 * firmware (`fw_visible == true`) is NEVER freed (Astra R4 #11). */
static void mdev_golden_reset_unlocked(struct vgpu_rs_dev *d, bool force_hw_stopped)
{
	u32 gk;
	bool any_retained = false;

	for (gk = 0; gk < 3u; gk++) {
		kvfree(g_golden_bufs[gk].data);
		g_golden_bufs[gk].data = NULL;
		g_golden_bufs[gk].snap_len = 0;
		g_golden_bufs[gk].nz_dw = 0;

		if (!force_hw_stopped && g_golden_bufs[gk].fw_visible &&
		    (g_golden_bufs[gk].pf_cpu || g_golden_bufs[gk].pf_vram_pa)) {
			g_golden_quarantined = true;
			any_retained = true;
			continue;
		}
		if (g_golden_bufs[gk].pf_cpu && d && d->pdev)
			dma_free_coherent(&d->pdev->dev, g_golden_bufs[gk].pf_sz,
					  g_golden_bufs[gk].pf_cpu,
					  g_golden_bufs[gk].pf_dma);
		if (g_golden_bufs[gk].pf_vram_pa && g_golden_bufs[gk].pf_sz && d)
			(void)vgpu_rs_phys_vram_zero(d, g_golden_bufs[gk].pf_vram_pa,
						     g_golden_bufs[gk].pf_sz);
		memset(&g_golden_bufs[gk], 0, sizeof(g_golden_bufs[gk]));
	}
	if (!any_retained)
		g_golden_owner_vm_id = 0u;
}

/* Unified checked drain & teardown sequence shared by reset, implicit driver
 * reload, VFIO close, and final mdev remove (Astra Round-2 #4 & R6 #4):
 * Returns true iff admission closed, active hw ops drained, root clients freed,
 * and unpin completed cleanly without quarantine; returns false on drain timeout
 * or quarantine so callers (reset/reload) do NOT perform destructive cleanup. */
static bool mdev_quiesce_and_unpin(struct vgpu_rs_mdev *m, bool restart_session)
{
	bool freed_ok = true;
	bool clean_ok = false;
	u32 st;

	mutex_lock(&m->chan_lock);
	if (m->rel_fsm) {
		st = vgpu_release_state(m->rel_fsm);
		if (st == VGPU_REL_STATE_QUARANTINED || m->teardown_quarantined) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
			mutex_unlock(&m->chan_lock);
			return false;
		}
		if (st == VGPU_REL_STATE_SYS_UNPINNED) {
			if (restart_session &&
			    vgpu_release_can_restart_same_owner(m->rel_fsm) == 1u) {
				(void)vgpu_release_init(m->rel_fsm, m->vm_id, m->generation,
							m->slice.base, m->slice.size);
			}
			mutex_unlock(&m->chan_lock);
			return true;
		}
		if (st == VGPU_REL_STATE_ACTIVE) {
			if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CLOSE_ADMISSION, 1u) != VGPU_OK) {
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
			}
		} else if (st != VGPU_REL_STATE_ADMISSION_CLOSED) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
		}
	}
	mutex_unlock(&m->chan_lock);

	/* Drain any doorbell or MMU-invalidate/BAR1 op that entered before admission closed;
	 * on timeout, quarantine and RETURN false IMMEDIATELY with NO destructive root FREE,
	 * channel clearing, BAR1 revocation, or pin release (Astra R5 #4 & R6 #4). */
	if (wait_event_timeout(m->doorbell_wq, READ_ONCE(m->active_doorbells) == 0u,
			       msecs_to_jiffies(5000)) == 0) {
		bool still_active = false;
		mutex_lock(&m->chan_lock);
		if (m->active_doorbells != 0u) {
			still_active = true;
			pr_err("vgpu_rs[vm%u]: teardown timed out waiting for %u active hw ops — quarantining without destructive cleanup\n",
			       m->vm_id, m->active_doorbells);
			if (m->rel_fsm)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
		}
		mutex_unlock(&m->chan_lock);
		if (still_active)
			return false;
	}

	/* Drop chan_lock while GSP-RM frees host root clients (admission is already
	 * closed and all in-flight doorbells drained). */
	freed_ok = guest_free_all_root_clients(m);

	mutex_lock(&m->chan_lock);
	if (m->rel_fsm) {
		st = vgpu_release_state(m->rel_fsm);
		if (st == VGPU_REL_STATE_ADMISSION_CLOSED) {
			if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_PREEMPT,
					      freed_ok ? 1u : 0u) != VGPU_OK || !freed_ok) {
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
			}
		} else if (st < VGPU_REL_STATE_PREEMPT_CONFIRMED ||
			   st == VGPU_REL_STATE_QUARANTINED) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
		}
		if (vgpu_release_is_quarantined(m->rel_fsm) != 0u)
			m->teardown_quarantined = true;
	}
	mdev_unpin_all_locked(m);
	if (restart_session && !m->teardown_quarantined && m->rel_fsm &&
	    vgpu_release_can_restart_same_owner(m->rel_fsm) == 1u) {
		(void)vgpu_release_init(m->rel_fsm, m->vm_id, m->generation,
					m->slice.base, m->slice.size);
	}
	clean_ok = !m->teardown_quarantined &&
		   (!m->rel_fsm || vgpu_release_is_quarantined(m->rel_fsm) == 0u);
	mutex_unlock(&m->chan_lock);
	return clean_ok;
}

/* Reopen admission ONLY AFTER caller finishes BAR1/TSG/queue cleanup, and report
 * whether admission actually reopened cleanly (Astra R7/R9 #4). */
static bool mdev_restart_admission_after_reset(struct vgpu_rs_mdev *m)
{
	bool reopened;

	mutex_lock(&m->chan_lock);
	if (!m->teardown_quarantined && !READ_ONCE(m->parent->pf_fatal_reset) &&
	    m->rel_fsm && vgpu_release_can_restart_same_owner(m->rel_fsm) == 1u) {
		(void)vgpu_release_init(m->rel_fsm, m->vm_id, m->generation,
					m->slice.base, m->slice.size);
	}
	reopened = !m->teardown_quarantined && !READ_ONCE(m->parent->pf_fatal_reset) &&
		   (!m->rel_fsm || vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_ACTIVE);
	mutex_unlock(&m->chan_lock);
	return reopened;
}

static bool mdev_rpc_dispatch_allowed(struct vgpu_rs_mdev *m)
{
	bool ok;

	if (READ_ONCE(m->parent->pf_fatal_reset))
		return false;
	mutex_lock(&m->chan_lock);
	ok = !m->teardown_quarantined &&
	     (!m->rel_fsm || vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_ACTIVE);
	mutex_unlock(&m->chan_lock);
	return ok;
}

static bool guest_has_root_slot(struct vgpu_rs_mdev *m)
{
	bool has = false;
	u32 i;

	mutex_lock(&m->chan_lock);
	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		if (m->root_clients[i] == 0) {
			has = true;
			break;
		}
	}
	mutex_unlock(&m->chan_lock);
	return has;
}

static bool guest_track_root_client(struct vgpu_rs_mdev *m, u32 host_client)
{
	u32 i;
	s32 empty_slot = -1;
	bool ok = false;

	/* Serialize root publication under chan_lock and reject if quarantined or
	 * admission-closed so teardown/escalation never misses a concurrent root (Astra R9 #10). */
	mutex_lock(&m->chan_lock);
	if (m->teardown_quarantined || READ_ONCE(m->parent->pf_fatal_reset) ||
	    (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE)) {
		mutex_unlock(&m->chan_lock);
		return false;
	}
	for (i = 0; i < ARRAY_SIZE(m->root_clients); i++) {
		if (m->root_clients[i] == host_client) {
			ok = true;
			break;
		}
		if (m->root_clients[i] == 0 && empty_slot < 0)
			empty_slot = (s32)i;
	}
	if (!ok && empty_slot >= 0) {
		m->root_clients[empty_slot] = host_client;
		if ((u32)(empty_slot + 1) > m->root_client_count)
			m->root_client_count = (u32)(empty_slot + 1);
		ok = true;
	}
	mutex_unlock(&m->chan_lock);
	return ok;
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

/* Reject any guest handle targeting another VM's or host's 0xc1dXxxxx root prefix (Verus policy). */
static bool mdev_is_foreign_root_handle(struct vgpu_rs_mdev *m, u32 gh)
{
	struct vgpu_rs_dev *d = m->parent;
	bool is_int = mdev_is_internal_handle(d, gh);
	bool owned = false;

	if (!gh || is_int)
		return false;
	if (gh == d->host_client) {
		u32 hh = 0;
		mutex_lock(&m->map_lock);
		owned = (vgpu_handlemap_lookup(m->hmap, m->vm_id, m->generation, gh, &hh, NULL) == VGPU_OK);
		mutex_unlock(&m->map_lock);
	}
	return vgpu_policy_foreign_root_v1(gh, is_int ? 1u : 0u, d->host_client, owned ? 1u : 0u) != 0u;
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

static void mdev_rpc_post_reply_cb(void *vctx, uint32_t fn_num, uint32_t rpc_res,
				   uint32_t rpc_seq, const uint8_t *payload, size_t len)
{
	guest_post_status_record((struct vgpu_rs_mdev *)vctx, fn_num, rpc_res, rpc_seq, payload, len);
}

static int32_t mdev_rpc_host_raw_cb(void *vctx, uint32_t fn_num, const uint8_t *tx, size_t tx_len,
				    uint8_t *rsp, size_t rsp_cap, uint32_t *out_rpc_res,
				    size_t *out_rsp_len)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 res = 0;
	size_t rlen = 0;
	int rc;

	if (fn_num == RPC_FN_GSP_RM_CONTROL && tx_len >= 24u + 88u &&
	    get_unaligned_le32(tx + 8u) == 0x20800a56u) {
		pr_warn("vgpu_rs[vm%u]: OOB_XID xid=%u msg='%.80s'\n",
			m->vm_id, get_unaligned_le32(tx + 24u), (const char *)(tx + 28u));
	}
	/* Mark every allocated PF golden capture buffer of this VM as firmware-visible
	 * BEFORE submitting RPC_FN_GSP_RM_CONTROL to GSP-RM so a later cross-request
	 * abort(false) can NEVER free DMA that firmware already received (Astra R4 #11). */
	if (fn_num == RPC_FN_GSP_RM_CONTROL) {
		mutex_lock(&g_golden_lock);
		if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
			u32 gk;
			for (gk = 0; gk < 3u; gk++) {
				if (g_golden_bufs[gk].pf_cpu || g_golden_bufs[gk].pf_vram_pa)
					g_golden_bufs[gk].fw_visible = true;
			}
		}
		mutex_unlock(&g_golden_lock);
	}
	if (fn_num == RPC_FN_GSP_RM_ALLOC) {
		bool inject_cancel = (tx_len >= 32u + 132u &&
				      get_unaligned_le32(tx + 12u) == 0xc56fu &&
				      get_unaligned_le32(tx + 32u + 128u) == 0x0bu &&
				      vgpu_fault_consume(m->vm_id, m->generation,
							 VGPU_FAULT_PRE_SUBMIT_CANCEL));
		mutex_lock(&m->pin_lock);
		/* Cancel overlapping unsubmitted ALLOC BEFORE firmware ever sees its pins (Astra R8 #10). */
		if (inject_cancel || m->rpc_alloc_canceled ||
		    (m->unmap_inval_active &&
		     mdev_rpc_alloc_overlaps_locked(m, m->unmap_inval_lo, m->unmap_inval_hi))) {
			mutex_unlock(&m->pin_lock);
			return VGPU_ERR_PRE_SUBMIT_CANCELED;
		}
		if (tx_len >= 12u) {
			m->rpc_alloc_host_hc = get_unaligned_le32(tx + 0u);
			m->rpc_alloc_hp = get_unaligned_le32(tx + 4u);
			m->rpc_alloc_ho = get_unaligned_le32(tx + 8u);
		}
		m->rpc_alloc_submitted = true;
		m->rpc_alloc_committed = false;
		m->rpc_alloc_definitely_rejected = false;
		m->rpc_alloc_ambiguous_reply = false;
		mutex_unlock(&m->pin_lock);
	}
	rc = vgpu_rs_host_raw_rpc(m->parent, fn_num, tx, tx_len, &res, rsp, rsp_cap, &rlen);
	if (rc != VGPU_OK) {
		if (fn_num == RPC_FN_GSP_RM_ALLOC) {
			mutex_lock(&m->pin_lock);
			m->rpc_alloc_ambiguous_reply = true;
			mutex_unlock(&m->pin_lock);
		}
		pr_warn("vgpu_rs[vm%u]: RPC fn=%u host_rpc rc=%d\n", m->vm_id, fn_num, rc);
		return rc;
	}
	if (fn_num == RPC_FN_GSP_RM_ALLOC && tx_len >= 32u + 132u &&
	    get_unaligned_le32(tx + 12u) == 0xc56fu &&
	    get_unaligned_le32(tx + 32u + 128u) == 0x0bu &&
	    res == 0u && (rlen < 20u || get_unaligned_le32(rsp + 16u) == 0u) &&
	    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_AMBIG_CHAN_ALLOC)) {
		/* Test-only fault: firmware accepted the shadowed channel ALLOC,
		 * now simulate an ambiguous transport timeout before reply commit. */
		mutex_lock(&m->pin_lock);
		m->rpc_alloc_ambiguous_reply = true;
		mutex_unlock(&m->pin_lock);
		return -ETIMEDOUT;
	}
	if (fn_num == RPC_FN_GSP_RM_ALLOC) {
		if (res != 0u || (rlen >= 20u && get_unaligned_le32(rsp + 16u) != 0u)) {
			mutex_lock(&m->pin_lock);
			m->rpc_alloc_definitely_rejected = true;
			mutex_unlock(&m->pin_lock);
		} else if (rlen < 20u) {
			mutex_lock(&m->pin_lock);
			m->rpc_alloc_ambiguous_reply = true;
			mutex_unlock(&m->pin_lock);
		}
	}
	*out_rpc_res = res;
	*out_rsp_len = rlen;
	return 0;
}

static int32_t mdev_rpc_static_snap_cb(void *vctx, uint8_t *rsp, size_t rsp_cap, size_t *out_len)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_rs_dev *d = m->parent;

	if (!d->static_info_raw || d->static_info_raw_len < 1656u ||
	    d->static_info_raw_len > rsp_cap)
		return -ENOENT;
	memcpy(rsp, d->static_info_raw, d->static_info_raw_len);
	*out_len = d->static_info_raw_len;
	return 0;
}

static uint32_t mdev_rpc_remap_handle_cb(void *vctx, uint32_t gh)
{
	return mdev_remap_handle_in((struct vgpu_rs_mdev *)vctx, gh);
}

static uint32_t mdev_rpc_is_internal_cb(void *vctx, uint32_t gh)
{
	struct vgpu_rs_mdev *m = vctx;

	return mdev_is_internal_handle(m->parent, gh) ? 1u : 0u;
}

static int32_t mdev_rpc_pin_gpa_cb(void *vctx, uint64_t gpa, uint64_t *out_hdma)
{
	struct vgpu_rs_mdev *m = vctx;
	u64 hdma = 0;

	if (mdev_pin_gpa_alloc(m, gpa, &hdma))
		return -EIO;
	*out_hdma = hdma;
	return 0;
}

static int32_t mdev_rpc_pin_contig_cb(void *vctx, uint64_t gpa, uint64_t sz, uint64_t *out_hdma)
{
	struct vgpu_rs_mdev *m = vctx;
	u64 hdma = 0;

	if (mdev_pin_contig_or_dma(m, gpa, sz, "rpc", true, &hdma))
		return -EIO;
	*out_hdma = hdma;
	return 0;
}

static uint32_t mdev_rpc_snap_insts_cb(void *vctx, uint64_t *out_insts, uint32_t cap)
{
	return mdev_snapshot_inst_bases((struct vgpu_rs_mdev *)vctx, out_insts, cap);
}

static void mdev_rpc_update_bar_pde_cb(void *vctx, uint32_t bar_type, uint64_t entry,
				       uint64_t shift)
{
	struct vgpu_rs_mdev *m = vctx;
	unsigned long rflags;

	pr_info("vgpu_rs[vm%u]: RPC #%llu UPDATE_BAR_PDE type=%u entry=0x%llx shift=%llu\n",
		m->vm_id, m->rpc_count, bar_type, entry, shift);
	/* Publish BAR root, revocation state, and epoch atomically under bar_root_lock
	 * so concurrent BAR1 discovery can never overwrite an explicit update/revoke (Astra R9 #3). */
	spin_lock_irqsave(&m->bar_root_lock, rflags);
	if (bar_type == 1u) {
		m->bar2_pd3e = entry;
	} else if (bar_type == 0u || bar_type == 2u) {
		m->bar1_pd3e = entry;
		m->bar1_revoked = (entry == 0ULL);
	}
	m->bar_root_epoch++;
	atomic_inc(&m->bar_tlb_gen);
	atomic_inc(&m->va_tlb_gen);
	spin_unlock_irqrestore(&m->bar_root_lock, rflags);
	if (bar_type == 0u || bar_type == 2u)
		mdev_bar1_mark_dirty(m);
	if (entry == 0ULL && (bar_type == 0u || bar_type == 2u)) {
		(void)mdev_revoke_bar1_hw(m);
	} else {
		(void)mdev_sync_bar1_hw(m);
	}
}

static uint32_t mdev_rpc_unload_guest_cb(void *vctx)
{
	struct vgpu_rs_mdev *m = vctx;
	unsigned long rflags;
	bool rev_ok;

	pr_info("vgpu_rs[vm%u]: RPC #%llu fn=47 (UNLOADING_GUEST_DRIVER) -> checked quiesce & teardown\n",
		m->vm_id, m->rpc_count);
	/* Route RPC 47 through the full checked admission-close/drain/free/unpin
	 * barrier, propagate late BAR1 revoke failure, and derive final status from
	 * whether admission actually reopened cleanly under chan_lock (Astra R7/R8/R9 #4). */
	if (!mdev_quiesce_and_unpin(m, false))
		return 0u;
	spin_lock_irqsave(&m->bar_root_lock, rflags);
	m->bar1_revoked = true;
	m->bar1_pd3e = 0;
	m->bar2_pd3e = 0;
	m->bar_root_epoch++;
	atomic_inc(&m->bar_tlb_gen);
	spin_unlock_irqrestore(&m->bar_root_lock, rflags);
	rev_ok = mdev_revoke_bar1_hw(m);
	mutex_lock(&m->chan_lock);
	memset(m->tsgs, 0, sizeof(m->tsgs));
	if (m->fence_q)
		(void)vgpu_fence_queue_reset(m->fence_q);
	memset(m->fence_overlay_seq, 0, sizeof(m->fence_overlay_seq));
	memset(m->fence_unapplied_pt, 0, sizeof(m->fence_unapplied_pt));
	if (!rev_ok) {
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
		m->teardown_quarantined = true;
	}
	mutex_unlock(&m->chan_lock);
	if (!rev_ok)
		return 0u;
	return mdev_restart_admission_after_reset(m) ? 1u : 0u;
}

static uint32_t mdev_rpc_alloc_root_has_slot_cb(void *vctx)
{
	return guest_has_root_slot((struct vgpu_rs_mdev *)vctx) ? 1u : 0u;
}

static uint32_t mdev_rpc_alloc_root_commit_cb(void *vctx, uint32_t guest_hc, uint32_t host_hc,
					      uint32_t hcls)
{
	struct vgpu_rs_mdev *m = vctx;
	int hrc;

	mutex_lock(&m->map_lock);
	hrc = vgpu_handlemap_insert(m->hmap, m->vm_id, m->generation, guest_hc, host_hc, hcls);
	mutex_unlock(&m->map_lock);
	if (hrc != VGPU_OK || !guest_track_root_client(m, host_hc)) {
		int frc;

		pr_err("vgpu_rs[vm%u]: HandleMap/root tracking full for 0x%x — freeing\n",
		       m->vm_id, host_hc);
		frc = vgpu_rs_host_free_object(m->parent, host_hc, host_hc, host_hc);
		if (frc == 0) {
			mutex_lock(&m->pin_lock);
			m->rpc_alloc_definitely_rejected = true;
			mutex_unlock(&m->pin_lock);
		}
		if (hrc == VGPU_OK) {
			mutex_lock(&m->map_lock);
			vgpu_handlemap_remove(m->hmap, m->vm_id, m->generation, guest_hc, NULL);
			mutex_unlock(&m->map_lock);
		}
		return 0u;
	}
	mutex_lock(&m->pin_lock);
	m->rpc_alloc_committed = true;
	mutex_unlock(&m->pin_lock);
	return 1u;
}

static uint32_t mdev_rpc_alloc_chan_has_slot_cb(void *vctx)
{
	struct vgpu_rs_mdev *m = vctx;
	bool has = false;
	u32 k;

	mutex_lock(&m->chan_lock);
	for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
		if (!m->chans[k].active &&
		    m->chans[k].submit.lifecycle != VGPU_CHAN_LC_QUARANTINED) {
			has = true;
			break;
		}
	}
	mutex_unlock(&m->chan_lock);
	return has ? 1u : 0u;
}

static int32_t mdev_rpc_alloc_chan_prep_shadow_cb(void *vctx,
						  uint32_t guest_gp_entries,
						  uint64_t guest_inst_base,
						  uint32_t guest_inst_is_sys,
						  uint64_t guest_mthdbuf_sz,
						  struct vgpu_chan_shadow_prep *out_prep)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_rs_dev *d = m ? m->parent : NULL;
	struct vgpu_ce_shadow_chan *sc;
	void *init_inst = NULL;

	if (!m || !d || !d->pdev || !out_prep)
		return VGPU_ERR_INVAL;
	if (vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_SHADOW_EXHAUST))
		return VGPU_ERR_BUF_TOO_SMALL;

	if (guest_inst_base) {
		init_inst = kmalloc(PAGE_SIZE, GFP_KERNEL);
		if (init_inst) {
			if (mdev_guest_mem_rw(m, guest_inst_base, guest_inst_is_sys != 0u,
					      init_inst, PAGE_SIZE, false) != 0) {
				kfree(init_inst);
				init_inst = NULL;
			}
		}
	}

	sc = vgpu_ce_shadow_alloc(d->pdev, &m->shadow_chan_cnt,
				  guest_gp_entries, (size_t)guest_mthdbuf_sz,
				  true, init_inst);
	kfree(init_inst);
	if (!sc) {
		pr_warn_ratelimited("vgpu_rs[vm%u]: failed to allocate physical-CE shadow channel (vm_cnt=%d pf_cnt=%u)\n",
				    m->vm_id, atomic_read(&m->shadow_chan_cnt),
				    vgpu_ce_shadow_pf_active_count());
		return VGPU_ERR_BUF_TOO_SMALL;
	}

	mutex_lock(&m->pin_lock);
	sc->owner_vm_gen = m->generation;
	sc->owner_root = m->rpc_alloc_guest_hc;
	sc->owner_h_obj = m->rpc_alloc_ho;
	sc->owner_tx_id = m->rpc_alloc_tx_id;
	sc->fw_unresolved = false;
	mutex_unlock(&m->pin_lock);
	sc->owner_host_root = sc->owner_root ? mdev_remap_handle_in(m, sc->owner_root) : 0u;

	out_prep->shadow_hdl = (uint64_t)(uintptr_t)sc;
	out_prep->gp_offset = VGPU_CE_SHADOW_GPFIFO_VA;
	out_prep->gp_entries = VGPU_CE_SHADOW_GPE_CAP;
	out_prep->pad = 0;
	out_prep->userd_dma = (uint64_t)sc->hw_userd_dma;
	out_prep->userd_size = PAGE_SIZE;
	out_prep->mthdbuf_dma = (uint64_t)sc->hw_mthdbuf_dma;
	out_prep->mthdbuf_size = (uint64_t)sc->hw_mthdbuf_sz;
	out_prep->inst_dma = (uint64_t)sc->hw_inst_dma;
	out_prep->inst_size = sc->hw_inst_cpu ? PAGE_SIZE : 0ULL;
	out_prep->gpfifo_bytes = (uint64_t)VGPU_CE_SHADOW_GPFIFO_PAGES * PAGE_SIZE;
	return VGPU_OK;
}

static void mdev_rpc_alloc_chan_abort_shadow_cb(void *vctx, uint64_t shadow_hdl,
						uint32_t definitely_rejected)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_ce_shadow_chan *sc = (struct vgpu_ce_shadow_chan *)(uintptr_t)shadow_hdl;

	if (!m || !sc)
		return;
	if (definitely_rejected != 0u) {
		vgpu_ce_shadow_free_isolated(sc);
	} else {
		/* Ambiguous ALLOC outcome: mark firmware ownership unresolved and keep
		 * shadow DMA completely isolated from ordinary unrelated FREE RPCs until
		 * matching confirmed destruction or VM-local/PF-stop isolation (Astra R1).
		 * Keep child uncertainty separate from unknown-root uncertainty: only latch
		 * root_alloc_ambiguous if owner_host_root is NOT a tracked VM root client! */
		u32 k;
		bool root_tracked = false;

		mutex_lock(&m->chan_lock);
		mutex_lock(&m->pin_lock);
		sc->owner_vm_gen = m->generation;
		sc->owner_root = m->rpc_alloc_guest_hc;
		if (!sc->owner_host_root && m->rpc_alloc_host_hc)
			sc->owner_host_root = m->rpc_alloc_host_hc;
		sc->owner_h_obj = m->rpc_alloc_ho;
		sc->owner_tx_id = m->rpc_alloc_tx_id;
		sc->fw_unresolved = true;
		for (k = 0; k < ARRAY_SIZE(m->root_clients); k++) {
			if (sc->owner_host_root && m->root_clients[k] == sc->owner_host_root) {
				root_tracked = true;
				break;
			}
		}
		if (!root_tracked)
			m->root_alloc_ambiguous = true;
		mutex_unlock(&m->pin_lock);
		mdev_shadow_clear_hw_maps(sc);
		dma_wmb();
		list_add_tail(&sc->lnode, &m->shadow_unresolved_free);
		mdev_note_unresolved_shadow_stats_locked(m);
		mutex_unlock(&m->chan_lock);
		pr_warn("vgpu_rs[vm%u]: retained unresolved shadow storage across ambiguous channel ALLOC (root=0x%x/0x%x tracked=%d ho=0x%x tx=%llu)\n",
			m->vm_id, sc->owner_root, sc->owner_host_root, root_tracked ? 1 : 0,
			sc->owner_h_obj, sc->owner_tx_id);
	}
}

static uint32_t mdev_rpc_is_shadowed_chan_cb(void *vctx, uint32_t hc, uint32_t chan_ho)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 k;
	bool found = false;

	mutex_lock(&m->chan_lock);
	for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
		if (m->chans[k].active && m->chans[k].hc == hc &&
		    m->chans[k].ho == chan_ho && m->chans[k].is_shadowed) {
			found = true;
			break;
		}
	}
	mutex_unlock(&m->chan_lock);
	return found ? 1u : 0u;
}

static void mdev_rpc_alloc_chan_commit_cb(void *vctx, const struct vgpu_chan_alloc_commit *info)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_guest_chan *bound_ch = NULL;
	u32 k;

	mutex_lock(&m->chan_lock);
	for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
		if (!m->chans[k].active &&
		    m->chans[k].submit.lifecycle != VGPU_CHAN_LC_QUARANTINED) {
			struct vgpu_guest_chan *ch = &m->chans[k];
			struct vgpu_chan_submit_state prev_submit;
			unsigned long pflags;
			u32 uidx = (info->flags >> 8) & 7u;
			u32 upg = (info->flags >> 12) & 0x1ffu;
			u32 ch_h_dev = info->hp;
			u32 tk, ri;
			u64 alloc_lo[16], alloc_hi[16];
			u32 alloc_cnt = 0u;
			bool alloc_ovf = false;

			for (tk = 0; tk < ARRAY_SIZE(m->tsgs); tk++) {
				if (m->tsgs[tk].active &&
				    m->tsgs[tk].hc == info->hc &&
				    m->tsgs[tk].ho == info->hp) {
					ch_h_dev = m->tsgs[tk].hp;
					break;
				}
			}
			/* Snapshot pinned sysmem descriptor ranges under pin_lock (lock order
			 * chan_lock -> pin_lock) BEFORE publishing ch->active=true, and keep
			 * rpc_alloc_inflight=true until AFTER ch->active=true is visible so
			 * there is zero unguarded handoff gap (Astra R7 #10). */
			mutex_lock(&m->pin_lock);
			alloc_cnt = min_t(u32, m->rpc_alloc_pin_cnt,
					  ARRAY_SIZE(ch->ctrl_sys_ranges));
			for (ri = 0; ri < alloc_cnt; ri++) {
				alloc_lo[ri] = m->rpc_alloc_pin_lo[ri];
				alloc_hi[ri] = m->rpc_alloc_pin_hi[ri];
			}
			alloc_ovf = m->rpc_alloc_pin_ovf;
			mutex_unlock(&m->pin_lock);

			spin_lock_irqsave(&m->pdb_lock, pflags);
			prev_submit = ch->submit;
			memset(ch, 0, sizeof(*ch));
			ch->submit = prev_submit;
			(void)vgpu_chan_submit_begin_prepare(&ch->submit, ++m->chan_inc_gen);
			ch->is_phys_ce = (info->is_shadowed != 0u);
			ch->is_shadowed = (info->is_shadowed != 0u);
			ch->shadow = (struct vgpu_ce_shadow_chan *)(uintptr_t)info->shadow_hdl;
			if (ch->shadow) {
				ch->shadow->owner_vm_gen = m->generation;
				ch->shadow->owner_root = info->hc;
				ch->shadow->owner_host_root = info->host_hc;
				ch->shadow->owner_h_obj = info->ho;
				ch->shadow->fw_unresolved = false;
			}
			ch->hc = info->hc;
			ch->hp = info->hp;
			ch->h_dev = ch_h_dev;
			ch->ho = info->ho;
			ch->flags = info->flags;
			ch->h_vaspace = info->h_vaspace;
			ch->cid = info->cid;
			ch->gp_offset = info->gp_offset;
			ch->gp_entries = info->gp_entries;
			ch->inst_base = info->inst_base;
			ch->inst_is_sys = (info->inst_is_sys != 0u);
			ch->errn_base = info->errn_base;
			ch->errn_is_sys = (info->errn_is_sys != 0u);
			ch->userd_base = info->userd_base;
			ch->userd_alt = (info->userd_base & ~0xfffULL) +
					((u64)upg << 12) + ((u64)uidx * 0x200ULL);
			ch->userd_is_sys = (info->userd_is_sys != 0u);
			ch->ctrl_sys_cnt = alloc_cnt;
			for (ri = 0; ri < alloc_cnt; ri++) {
				ch->ctrl_sys_ranges[ri].lo = alloc_lo[ri];
				ch->ctrl_sys_ranges[ri].hi = alloc_hi[ri];
			}
			ch->ctrl_sys_overflow = alloc_ovf;
			ch->ce_addr_domain_flags = 0u;
			if (ch->is_phys_ce || (info->eng_type >= 0x09u && info->eng_type <= 0x12u)) {
				ch->is_ce_chan = true;
				ch->ce_subch_mask = BIT(4) | BIT(0);
			} else if (info->eng_type >= 0x13u && info->eng_type <= 0x1au) {
				ch->is_nvdec_chan = true;
			} else if (info->eng_type >= 0x1bu && info->eng_type <= 0x1du) {
				ch->is_nvenc_chan = true;
			}
			ch->active = true;
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
			/* Handoff complete: ch->active=true with ctrl_sys_ranges is now visible
			 * under chan_lock, so mark committed and clear rpc_alloc_inflight under pin_lock. */
			mutex_lock(&m->pin_lock);
			m->rpc_alloc_committed = true;
			m->rpc_alloc_inflight = false;
			mutex_unlock(&m->pin_lock);
			bound_ch = ch;
			break;
		}
	}
	mutex_unlock(&m->chan_lock);

	if (bound_ch) {
		int prot_rc = 0;

		if (!info->inst_is_sys && info->inst_base)
			prot_rc = mdev_protect_inst_base_ptes(m, info->inst_base);
		mutex_lock(&m->chan_lock);
		if (bound_ch->active) {
			if (prot_rc == 0)
				bound_ch->inst_protected = true;
			mdev_query_and_bind_token(m, bound_ch, info->host_hc);
		}
		mutex_unlock(&m->chan_lock);
		atomic_set(&m->pt_vram_dirty, 1);
	}
}

static void mdev_rpc_alloc_tsg_commit_cb(void *vctx, uint32_t hc, uint32_t hp, uint32_t ho)
{
	struct vgpu_rs_mdev *m = vctx;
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

static uint32_t mdev_rpc_alloc_engine_pre_cb(void *vctx, uint32_t hc, uint32_t hp,
					     uint32_t ho, uint32_t hcls)
{
	struct vgpu_rs_mdev *m = vctx;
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
		return VGPU_RPC_ENGINE_EMULATED_GOLDEN;
	}
	/* Sync VAS before forwarding engine ALLOC, but do NOT mutate channel
	 * engine capability flags or ce_subch_mask until firmware confirms
	 * ALLOC succeeded in mdev_rpc_alloc_engine_post_cb (Astra #12). */
	mdev_sync_all_vas(m);
	return VGPU_RPC_ENGINE_FORWARD;
}

static void mdev_rpc_alloc_engine_post_cb(void *vctx, uint32_t hc, uint32_t hp,
					  uint32_t host_hc, uint32_t hcls)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 ck;

	/* Commit channel engine binding ONLY after firmware confirmed ALLOC
	 * succeeded (Astra Review Finding #12). */
	mutex_lock(&m->chan_lock);
	for (ck = 0; ck < ARRAY_SIZE(m->chans); ck++) {
		if (!m->chans[ck].active || m->chans[ck].hc != hc || m->chans[ck].ho != hp)
			continue;
		if (vgpu_ce_is_class_v1(hcls)) {
			m->chans[ck].is_ce_chan = true;
			m->chans[ck].ce_subch_mask |= BIT(4);
			if (!m->chans[ck].has_gr_obj)
				m->chans[ck].ce_subch_mask |= BIT(0);
		} else if (hcls == 0xc797u || hcls == 0xc7c0u ||
			   hcls == 0xc597u || hcls == 0xc5c0u) {
			m->chans[ck].has_gr_obj = true;
			m->chans[ck].ce_subch_mask &= ~BIT(0);
		} else if (hcls == 0xc7b0u || hcls == 0xc6b0u || hcls == 0xc4b0u || hcls == 0xb8b0u) {
			m->chans[ck].is_nvdec_chan = true;
		} else if (hcls == 0xc7b7u || hcls == 0xc6b7u || hcls == 0xc4b7u) {
			m->chans[ck].is_nvenc_chan = true;
		}
		if (hcls == 0xc7b5u || hcls == 0xc6b5u || hcls == 0xc5b5u ||
		    hcls == 0xc797u || hcls == 0xc7c0u ||
		    hcls == 0xc7b0u || hcls == 0xc6b0u || hcls == 0xc4b0u || hcls == 0xb8b0u ||
		    hcls == 0xc7b7u || hcls == 0xc6b7u || hcls == 0xc4b7u) {
			mdev_query_and_bind_token_force(m, &m->chans[ck], host_hc, true);
		}
		break;
	}
	mutex_unlock(&m->chan_lock);

	if (hcls == 0xc797u && hp == 0xbaba0045u) {
		u32 gk, expected_cnt = 0u, ok_cnt = 0u;
		bool all_ok = true;

		mutex_lock(&g_golden_lock);
		if (!g_golden_ctx_done && !g_golden_quarantined &&
		    g_golden_owner_vm_id == m->vm_id) {
			/* Only capture bid 10 (GLOBAL_BUNDLE_CB) and bid 11 (GLOBAL_PAGEPOOL);
			 * bid 9 (PRIV_ACCESS_MAP) is zero on GA102 570.144 and never replayed. */
			for (gk = 1u; gk < 3u; gk++) {
				u64 sz = g_golden_bufs[gk].sz;
				u32 nz = 0, w;
				u32 *dw;
				bool read_ok = false;

				if (!sz || sz > (2ULL << 20) || !g_golden_bufs[gk].gpa) {
					all_ok = false;
					continue;
				}
				expected_cnt++;
				kvfree(g_golden_bufs[gk].data);
				g_golden_bufs[gk].data = NULL;
				g_golden_bufs[gk].snap_len = 0;
				g_golden_bufs[gk].nz_dw = 0;
				g_golden_bufs[gk].data = kvzalloc(sz, GFP_KERNEL);
				if (!g_golden_bufs[gk].data) {
					all_ok = false;
					continue;
				}
				dw = (u32 *)g_golden_bufs[gk].data;
				/* Snapshot EXCLUSIVELY from PF-owned capture buffers unmapped from
				 * VM 1 (zero guest provenance, Astra Round-2 #11), then mirror the
				 * firmware-written template back to VM 1's guest buffer. */
				if (g_golden_bufs[gk].is_sys && g_golden_bufs[gk].pf_cpu &&
				    g_golden_bufs[gk].pf_sz == (size_t)sz) {
					memcpy(g_golden_bufs[gk].data, g_golden_bufs[gk].pf_cpu, sz);
					read_ok = true;
				} else if (!g_golden_bufs[gk].is_sys && g_golden_bufs[gk].pf_vram_pa &&
					   g_golden_bufs[gk].pf_sz == (size_t)sz) {
					if (vgpu_rs_phys_vram_rw(m->parent,
								 g_golden_bufs[gk].pf_vram_pa,
								 g_golden_bufs[gk].data,
								 sz, false) == 0)
						read_ok = true;
				}
				if (read_ok) {
					for (w = 0; w < sz / 4u; w++)
						if (dw[w])
							nz++;
				}
				if (read_ok && nz > 0u) {
					if (mdev_guest_mem_rw(m, g_golden_bufs[gk].gpa,
							      g_golden_bufs[gk].is_sys,
							      g_golden_bufs[gk].data,
							      sz, true) != 0) {
						all_ok = false;
						kvfree(g_golden_bufs[gk].data);
						g_golden_bufs[gk].data = NULL;
						continue;
					}
					g_golden_bufs[gk].snap_len = (size_t)sz;
					g_golden_bufs[gk].nz_dw = nz;
					ok_cnt++;
					pr_info("vgpu_rs[vm%u]: snapshotted PF-owned golden bid=%u sz=0x%llx nz_dw=%u\n",
						m->vm_id, g_golden_bufs[gk].bid, sz, nz);
				} else {
					kvfree(g_golden_bufs[gk].data);
					g_golden_bufs[gk].data = NULL;
					g_golden_bufs[gk].snap_len = 0;
					g_golden_bufs[gk].nz_dw = 0;
					all_ok = false;
				}
			}
			/* Publish golden cache ONLY when BOTH bid 10 & 11 succeeded (Astra #11).
			 * On failure after PROMOTE_CTX ran on firmware, quarantine PF buffers
			 * until unload rather than freeing firmware-visible DMA (Astra R3 #11). */
			if (all_ok && expected_cnt == 2u && ok_cnt == 2u &&
			    g_golden_bufs[1].snap_len > 0 && g_golden_bufs[2].snap_len > 0) {
				g_golden_ctx_done = true;
			} else {
				pr_warn("vgpu_rs[vm%u]: incomplete PF golden snapshot (ok=%u/%u) — quarantining PF buffers until unload\n",
					m->vm_id, ok_cnt, expected_cnt);
				g_golden_quarantined = true;
			}
		}
		mutex_unlock(&g_golden_lock);
	}
}

static uint32_t mdev_rpc_sgl_acquire_cb(void *vctx, uint32_t cmd)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_singleton_slot *slot = (cmd == 0x20800afeu) ? &g_sgl_0afe : &g_sgl_0a9f;
	u32 waits;

	for (waits = 0; waits < 1000u; waits++) {
		mutex_lock(&g_singleton_lock);
		if (slot->state == VGPU_SGL_ACTIVE) {
			mutex_unlock(&g_singleton_lock);
			return VGPU_RPC_SGL_EMULATE_OK;
		}
		if (slot->state == VGPU_SGL_UNCLAIMED) {
			slot->state = VGPU_SGL_PENDING;
			slot->owner_vm_id = m->vm_id;
			slot->owner_gen = m->generation;
			mutex_unlock(&g_singleton_lock);
			return VGPU_RPC_SGL_CLAIMED;
		}
		if (slot->state == VGPU_SGL_QUARANTINED) {
			mutex_unlock(&g_singleton_lock);
			return VGPU_RPC_SGL_FAIL_BUSY;
		}
		mutex_unlock(&g_singleton_lock);
		usleep_range(2000, 5000);
	}
	return VGPU_RPC_SGL_FAIL_BUSY;
}

static void mdev_rpc_sgl_finish_cb(void *vctx, uint32_t cmd, uint32_t transport_ok,
				   uint32_t ctrl_status)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_singleton_slot *slot = (cmd == 0x20800afeu) ? &g_sgl_0afe : &g_sgl_0a9f;

	mutex_lock(&g_singleton_lock);
	if (slot->owner_vm_id == m->vm_id && slot->state == VGPU_SGL_PENDING) {
		if (!transport_ok) {
			slot->state = VGPU_SGL_QUARANTINED;
		} else if (ctrl_status == 0u) {
			slot->state = VGPU_SGL_ACTIVE;
		} else {
			slot->state = VGPU_SGL_UNCLAIMED;
			slot->owner_vm_id = 0;
		}
	}
	mutex_unlock(&g_singleton_lock);
}

static uint32_t mdev_rpc_vas_copy_cb(void *vctx, uint64_t va_lo,
				     struct vgpu_vas_reserve_level *levels, uint32_t cnt)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_pt_node *nodes[4] = { NULL };
	bool ok = true;
	u32 k, prev;

	if (cnt == 0u || cnt > 4u)
		return 0u;
	/* Pre-validate ALL level descriptors before acquiring or mutating any
	 * mirror page-table node: strictly ADJACENT GA102 GMMU v2 page_shifts
	 * (47->38->29->21), full-width 32-bit apertures (VID/SYS_COH/SYS_NONCOH),
	 * and non-zero properly aligned guest PAs (Astra PR #4 Round-3/4/5). */
	for (k = 0; k < cnt; k++) {
		u8 ps = levels[k].page_shift;
		u32 ap = levels[k].ap;
		u64 pa = levels[k].pa;
		u64 align_mask = (ps == 47u) ? 0x1fULL : 0xfffULL;

		if (ps != 47u && ps != 38u && ps != 29u && ps != 21u)
			return 0u;
		if (k > 0u) {
			u8 prev_ps = levels[k - 1u].page_shift;
			if (!((prev_ps == 47u && ps == 38u) ||
			      (prev_ps == 38u && ps == 29u) ||
			      (prev_ps == 29u && ps == 21u)))
				return 0u;
		}
		if (ap != 1u && ap != 4u && ap != 5u)
			return 0u;
		if (ap == 1u) {
			if (pa >= m->slice.size || (pa & align_mask) != 0ULL)
				return 0u;
		} else {
			if (pa == 0ULL || (pa & align_mask) != 0ULL)
				return 0u;
		}
	}
	mutex_lock(&m->pt_lock);
	for (k = 0; k < cnt; k++) {
		u8 ps = levels[k].page_shift;
		u8 lvl = (ps == 47u) ? 3u : (ps == 38u) ? 2u : (ps == 29u) ? 1u : 0u;
		u8 node_lvl = vgpu_vas_mirror_node_level_v1(va_lo, lvl);
		bool is_sys = (levels[k].ap == 4u || levels[k].ap == 5u);
		struct vgpu_pt_node *nd = mdev_pt_get_or_alloc(m, levels[k].pa, is_sys, node_lvl);

		if (!nd) {
			ok = false;
			break;
		}
		for (prev = 0; prev < k; prev++) {
			if (nodes[prev] == nd) {
				ok = false;
				break;
			}
		}
		if (!ok)
			break;
		nodes[k] = nd;
	}
	if (ok) {
		for (k = 0; k < cnt; k++) {
			struct vgpu_pt_node *nd = nodes[k];

			memset(nd->cpu, 0, 4096);
			nd->gcopy_valid = false;
			nd->dirty = true;
			nd->child_dirty = true;
			nd->hash_valid = false;
			nd->reserved_slot = -1;
			mdev_propagate_child_dirty(nd);
			levels[k].pa = (u64)nd->dma;
			levels[k].ap = 4u; /* GMMU_APERTURE_SYS_COH */
		}
		for (k = 0; k + 1u < cnt; k++) {
			u8 ps = levels[k].page_shift;
			u32 mask = (ps == 47u) ? 3u : 0x1ffu;
			u32 idx = (u32)((va_lo >> ps) & mask);
			((u64 *)nodes[k]->cpu)[idx] = mdev_encode_sys_pde4k(0ULL, nodes[k + 1u]->dma);
		}
		if (cnt > 0 && nodes[cnt - 1u]) {
			u8 ls = levels[cnt - 1u].page_shift;
			u32 lmask = (ls == 47u) ? 3u : 0x1ffu;
			nodes[cnt - 1u]->reserved_slot = (s32)((va_lo >> ls) & lmask);
		}
		wmb();
	}
	mutex_unlock(&m->pt_lock);
	return ok ? 1u : 0u;
}

static uint32_t mdev_rpc_golden_try_cb(void *vctx, uint32_t ch_ho,
				       const struct vgpu_promote_entry_meta *entries, uint32_t cnt)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 waits, k, copied = 0, expected = 0;
	bool golden_emul = false, claimed = false, replay_ok = true;
	bool seen_b10 = false, seen_b11 = false, replay_restore_failed = false;

	for (waits = 0; waits < 1000u; waits++) {
		mutex_lock(&g_golden_lock);
		if (g_golden_quarantined) {
			mutex_unlock(&g_golden_lock);
			return VGPU_RPC_GOLDEN_TIMEOUT;
		}
		if (g_golden_ctx_done) {
			void *orig_save[2] = { NULL, NULL };
			u64 orig_gpa[2] = { 0, 0 };
			bool orig_sys[2] = { false, false };
			size_t orig_len[2] = { 0, 0 };
			u32 saved_cnt = 0;

			golden_emul = true;
			/* Pass 1 (Astra R2 & R3 #11): validate BOTH distinct required IDs
			 * (bid 10 & 11, no duplicates) and read/snapshot EVERY 4 KiB page of
			 * every destination BEFORE the first store so failure restores 100%. */
			for (k = 0; k < cnt; k++) {
				u16 bid = entries[k].bid;
				if (bid == 10u || bid == 11u) {
					u32 idx = bid - 9u;
					bool is_sys = ((entries[k].pattr & 0x3u) != 0u);
					void *sb;

					if (bid == 10u) {
						if (seen_b10)
							replay_ok = false;
						seen_b10 = true;
					} else {
						if (seen_b11)
							replay_ok = false;
						seen_b11 = true;
					}
					expected++;
					if (!entries[k].gpa || !entries[k].esz ||
					    entries[k].gpa + entries[k].esz < entries[k].gpa ||
					    !g_golden_bufs[idx].data ||
					    g_golden_bufs[idx].nz_dw == 0u ||
					    g_golden_bufs[idx].snap_len != (size_t)entries[k].esz ||
					    saved_cnt >= 2u) {
						replay_ok = false;
						break;
					}
					if (!is_sys &&
					    (entries[k].gpa + entries[k].esz > m->slice.size ||
					     !mdev_slice_lease_valid(m))) {
						replay_ok = false;
						break;
					}
					sb = kvmalloc((size_t)entries[k].esz, GFP_KERNEL);
					if (!sb ||
					    mdev_guest_mem_rw(m, entries[k].gpa, is_sys,
							      sb, (size_t)entries[k].esz, false) != 0) {
						kvfree(sb);
						replay_ok = false;
						break;
					}
					orig_save[saved_cnt] = sb;
					orig_gpa[saved_cnt] = entries[k].gpa;
					orig_sys[saved_cnt] = is_sys;
					orig_len[saved_cnt] = (size_t)entries[k].esz;
					saved_cnt++;
				}
			}
			if (!seen_b10 || !seen_b11 || expected != 2u)
				replay_ok = false;
			/* Pass 2: perform stores ONLY when Pass 1 read/validated all pages;
			 * roll back BOTH the failing destination (may have partially written)
			 * and every prior written destination on failure, quarantining if any
			 * restore fails (Astra R3 #11 & R4 #11). */
			if (replay_ok) {
				u32 widx = 0;
				for (k = 0; k < cnt; k++) {
					u16 bid = entries[k].bid;
					if (bid == 10u || bid == 11u) {
						u32 idx = bid - 9u;
						if (mdev_guest_mem_rw(m, entries[k].gpa,
								      (entries[k].pattr & 0x3u) != 0u,
								      g_golden_bufs[idx].data,
								      g_golden_bufs[idx].snap_len, true) == 0) {
							copied++;
							widx++;
						} else {
							u32 rj;
							for (rj = min_t(u32, widx + 1u, saved_cnt); rj-- > 0u; ) {
								if (!orig_save[rj] ||
								    mdev_guest_mem_rw(m, orig_gpa[rj], orig_sys[rj],
										      orig_save[rj], orig_len[rj], true) != 0)
									replay_restore_failed = true;
							}
							replay_ok = false;
							break;
						}
					}
				}
			}
			kvfree(orig_save[0]);
			kvfree(orig_save[1]);
			mutex_unlock(&g_golden_lock);
			break;
		}
		if (g_golden_owner_vm_id == 0u || g_golden_owner_vm_id == m->vm_id) {
			bool any_fw_vis = false;
			u32 gk;

			if (g_golden_owner_vm_id == 0u) {
				mdev_golden_reset_unlocked(m->parent, false);
			} else {
				for (gk = 0; gk < 3u; gk++) {
					if (g_golden_bufs[gk].fw_visible &&
					    (g_golden_bufs[gk].pf_cpu || g_golden_bufs[gk].pf_vram_pa)) {
						any_fw_vis = true;
						break;
					}
				}
			}
			if (any_fw_vis) {
				/* Same VM already submitted firmware-visible capture buffers that
				 * have not completed yet: refuse overlapping capture (Astra R4 #11). */
				mutex_unlock(&g_golden_lock);
				return VGPU_RPC_GOLDEN_TIMEOUT;
			}
			g_golden_owner_vm_id = m->vm_id;
			claimed = true;
			mutex_unlock(&g_golden_lock);
			break;
		}
		mutex_unlock(&g_golden_lock);
		usleep_range(3000, 5000);
	}
	if (replay_restore_failed) {
		pr_err("vgpu_rs[vm%u]: golden PROMOTE_CTX replay rollback FAILED — quarantining VM\n",
		       m->vm_id);
		mutex_lock(&m->chan_lock);
		m->teardown_quarantined = true;
		mutex_unlock(&m->chan_lock);
	}
	if (!golden_emul && !claimed)
		return VGPU_RPC_GOLDEN_TIMEOUT;
	if (golden_emul) {
		/* Never report emulated golden success after missing or failed copy (Astra #11). */
		if (!replay_ok || !seen_b10 || !seen_b11 || copied != 2u) {
			pr_warn("vgpu_rs[vm%u]: golden PROMOTE_CTX replay failed (copied=%u/%u b10=%d b11=%d)\n",
				m->vm_id, copied, expected, seen_b10, seen_b11);
			return VGPU_RPC_GOLDEN_TIMEOUT;
		}
		mutex_lock(&m->chan_lock);
		for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
			if (m->chans[k].active && m->chans[k].ho == ch_ho)
				m->chans[k].is_golden_emul = true;
		}
		mutex_unlock(&m->chan_lock);
		pr_info("vgpu_rs[vm%u]: emulated golden PROMOTE_CTX ho=0x%x (copied %u PF-owned global bufs)\n",
			m->vm_id, ch_ho, copied);
		return VGPU_RPC_GOLDEN_EMULATED_OK;
	}
	return VGPU_RPC_GOLDEN_PROCEED;
}

/* Allocate a PF-owned capture buffer (unmapped from VM 1!) for golden bid 10/11
 * and return its physical address in *out_pf_pa so GSP-RM writes directly to
 * PF-owned memory with zero guest provenance (Astra R2 #11 & R3 #11).
 * Rejects duplicate allocations for the same bid rather than freeing live DMA. */
static int32_t mdev_rpc_golden_rec_cb(void *vctx, uint16_t bid, uint32_t is_sys,
				      uint64_t gpa, uint64_t hdma, uint64_t sz,
				      uint64_t *out_pf_pa)
{
	struct vgpu_rs_mdev *m = vctx;
	struct vgpu_rs_dev *d = m->parent;
	u32 idx;
	int32_t rc = 0;

	if (out_pf_pa)
		*out_pf_pa = 0ULL;
	if (bid != 10u && bid != 11u)
		return 0;
	idx = bid - 9u;
	mutex_lock(&g_golden_lock);
	if (g_golden_quarantined) {
		rc = -EIO;
		goto out_unlock;
	}
	if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
		if (!sz || sz > (2ULL << 20)) {
			rc = -EINVAL;
			goto out_unlock;
		}
		/* Never free a previously recorded PF capture buffer for the same bid
		 * (prevents DMA UAF if a duplicate descriptor ever reached capture, Astra R3 #11). */
		if (g_golden_bufs[idx].pf_cpu != NULL || g_golden_bufs[idx].pf_vram_pa != 0ULL) {
			rc = -EEXIST;
			goto out_unlock;
		}

		if (is_sys != 0u) {
			dma_addr_t pfdma = 0;
			void *pfcpu = dma_alloc_coherent(&d->pdev->dev, (size_t)sz,
							 &pfdma, GFP_KERNEL);
			if (!pfcpu) {
				rc = -ENOMEM;
				goto out_unlock;
			}
			memset(pfcpu, 0, (size_t)sz);
			g_golden_bufs[idx].pf_cpu = pfcpu;
			g_golden_bufs[idx].pf_dma = pfdma;
			g_golden_bufs[idx].pf_sz = (size_t)sz;
			if (out_pf_pa)
				*out_pf_pa = (u64)pfdma;
		} else {
			u64 pf_vram;
			if (!d->golden_vram_pa || d->golden_vram_size < (6ULL << 20)) {
				rc = -ENOMEM;
				goto out_unlock;
			}
			pf_vram = d->golden_vram_pa + ((u64)idx * (2ULL << 20));
			if (vgpu_rs_phys_vram_zero(d, pf_vram, sz) != 0) {
				rc = -EIO;
				goto out_unlock;
			}
			g_golden_bufs[idx].pf_vram_pa = pf_vram;
			g_golden_bufs[idx].pf_sz = (size_t)sz;
			if (out_pf_pa)
				*out_pf_pa = pf_vram;
		}
		g_golden_bufs[idx].bid = bid;
		g_golden_bufs[idx].is_sys = (is_sys != 0u);
		g_golden_bufs[idx].gpa = gpa;
		g_golden_bufs[idx].host_dma = hdma;
		g_golden_bufs[idx].sz = sz;
	}
out_unlock:
	mutex_unlock(&g_golden_lock);
	return rc;
}

static void mdev_rpc_golden_abort_cb(void *vctx, uint32_t firmware_visible)
{
	struct vgpu_rs_mdev *m = vctx;

	mutex_lock(&g_golden_lock);
	if (!g_golden_ctx_done && g_golden_owner_vm_id == m->vm_id) {
		if (firmware_visible != 0u) {
			u32 gk;
			/* Request was already sent to GSP-RM: mark all allocated capture slots
			 * firmware-visible and quarantine until confirmed FW stop (Astra R4 #11). */
			for (gk = 0; gk < 3u; gk++) {
				if (g_golden_bufs[gk].pf_cpu || g_golden_bufs[gk].pf_vram_pa)
					g_golden_bufs[gk].fw_visible = true;
			}
			g_golden_quarantined = true;
			pr_warn("vgpu_rs[vm%u]: PROMOTE_CTX failed/ambiguous after firmware submit — quarantining PF golden buffers until confirmed FW stop\n",
				m->vm_id);
		} else {
			/* Never free any slot previously marked firmware-visible by an earlier
			 * request (Astra R4 #11). */
			mdev_golden_reset_unlocked(m->parent, false);
		}
	}
	mutex_unlock(&g_golden_lock);
}

static void mdev_rpc_sync_vas_cb(void *vctx, uint32_t mark_bar1_pts_dirty)
{
	struct vgpu_rs_mdev *m = vctx;

	if (mark_bar1_pts_dirty)
		mdev_mark_bar1_mapped_pts_dirty(m);
	mdev_sync_all_vas(m);
}

static void mdev_rpc_query_unbound_cb(void *vctx)
{
	struct vgpu_rs_mdev *m = vctx;

	mutex_lock(&m->chan_lock);
	mdev_query_all_unbound_tokens(m);
	mutex_unlock(&m->chan_lock);
}

static uint32_t mdev_rpc_bind_work_tok_cb(void *vctx, uint32_t hc, uint32_t ho,
					  uint32_t host_tok, uint32_t *out_guest_tok)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 k, guest_tok = host_tok;
	bool found = false;

	mutex_lock(&m->chan_lock);
	for (k = 0; k < ARRAY_SIZE(m->chans); k++) {
		if (m->chans[k].active && m->chans[k].hc == hc && m->chans[k].ho == ho) {
			int irc;
			found = true;
			guest_tok = vgpu_rpc_guest_work_token_v1(m->chans[k].flags, host_tok);
			mutex_lock(&m->map_lock);
			if (m->chans[k].guest_token)
				(void)vgpu_tokenmap_remove(m->tmap, m->vm_id, m->generation,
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
	if (!found) {
		pr_warn("vgpu_rs[vm%u]: work_submit_token for untracked ho=0x%x ignored\n",
			m->vm_id, ho);
		return 0u;
	}
	*out_guest_tok = guest_tok;
	return 1u;
}

static uint32_t mdev_rpc_free_emul_golden_cb(void *vctx, uint32_t hr, uint32_t ho)
{
	struct vgpu_rs_mdev *m = vctx;

	if (m->emul_golden_ho && hr == m->emul_golden_hc && ho == m->emul_golden_ho) {
		m->emul_golden_hc = 0;
		m->emul_golden_ho = 0;
		return 1u;
	}
	return 0u;
}

static void mdev_rpc_free_commit_cb(void *vctx, uint32_t hr, uint32_t hp,
				    uint32_t ho, uint32_t host_hr)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 k;

	(void)hp;
	if (hr == ho) {
		mutex_lock(&m->map_lock);
		vgpu_handlemap_remove(m->hmap, m->vm_id, m->generation, hr, NULL);
		mutex_unlock(&m->map_lock);
		mutex_lock(&m->chan_lock);
		for (k = 0; k < ARRAY_SIZE(m->root_clients); k++) {
			if (m->root_clients[k] == host_hr)
				m->root_clients[k] = 0;
		}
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
				mdev_detach_ce_pre_overlays_chan(m, k, m->chans[k].submit.incarnation);
				mdev_detach_chan_shadow_locked(m, &m->chans[k], true);
				(void)vgpu_chan_submit_deactivate(&m->chans[k].submit);
				m->chans[k].pending_submit_seq = 0ULL;
				m->chans[k].pending_submit_canceled = false;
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
		/* Confirmed Root FREE of `hr`: promote ONLY unresolved shadows whose
		 * owner_root matches `hr` (leaving shadows of any other root intact!). */
		{
			bool had_unres = !list_empty(&m->shadow_unresolved_free);
			bool matched_unres = false;
			if (hr != 0u) {
				struct vgpu_ce_shadow_chan *usc, *usc_tmp;
				list_for_each_entry_safe(usc, usc_tmp, &m->shadow_unresolved_free, lnode) {
					if (usc->owner_vm_gen == m->generation &&
					    (usc->owner_root == hr || usc->owner_host_root == host_hr)) {
						usc->fw_unresolved = false;
						list_move_tail(&usc->lnode, &m->shadow_confirmed_free);
						matched_unres = true;
					}
				}
			}
			if (had_unres && !matched_unres)
				vgpu_fault_note_unrelated_free(true);
		}
		if (!list_empty(&m->shadow_confirmed_free)) {
			dma_wmb();
			if (!m->teardown_quarantined &&
			    !READ_ONCE(m->parent->pf_fatal_reset) &&
			    READ_ONCE(m->parent->pf_stop_state) == VGPU_PF_STOP_RUNNING &&
			    mdev_flush_phys_mmu(m->parent) == 0) {
				mdev_dispose_confirmed_shadows_locked(m, true, true);
			} else {
				m->teardown_quarantined = true;
			}
		}
		mdev_note_unresolved_shadow_stats_locked(m);
		mutex_unlock(&m->chan_lock);
	} else {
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
				mdev_detach_ce_pre_overlays_chan(m, k, ch->submit.incarnation);
				mdev_detach_chan_shadow_locked(m, ch, true);
				(void)vgpu_chan_submit_deactivate(&ch->submit);
				ch->pending_submit_seq = 0ULL;
				ch->pending_submit_canceled = false;
				spin_lock_irqsave(&m->pdb_lock, pflags);
				ch->active = false;
				ch->inst_base = 0;
				spin_unlock_irqrestore(&m->pdb_lock, pflags);
			}
		}
		/* Confirmed Object FREE of `(hr, ho)`: promote ONLY an unresolved shadow
		 * matching that EXACT `(hr, ho)`; NEVER touch unrelated unresolved shadows! */
		{
			bool had_unres = !list_empty(&m->shadow_unresolved_free);
			bool matched_unres = false;
			if (hr != 0u && ho != 0u) {
				struct vgpu_ce_shadow_chan *usc, *usc_tmp;
				list_for_each_entry_safe(usc, usc_tmp, &m->shadow_unresolved_free, lnode) {
					if (usc->owner_vm_gen == m->generation &&
					    usc->owner_root == hr && usc->owner_h_obj == ho) {
						usc->fw_unresolved = false;
						list_move_tail(&usc->lnode, &m->shadow_confirmed_free);
						matched_unres = true;
					}
				}
			}
			if (had_unres && !matched_unres)
				vgpu_fault_note_unrelated_free(false);
		}
		if (!list_empty(&m->shadow_confirmed_free)) {
			dma_wmb();
			if (!m->teardown_quarantined &&
			    !READ_ONCE(m->parent->pf_fatal_reset) &&
			    READ_ONCE(m->parent->pf_stop_state) == VGPU_PF_STOP_RUNNING &&
			    mdev_flush_phys_mmu(m->parent) == 0) {
				mdev_dispose_confirmed_shadows_locked(m, true, true);
			} else {
				m->teardown_quarantined = true;
			}
		}
		mdev_note_unresolved_shadow_stats_locked(m);
		mutex_unlock(&m->chan_lock);
	}
}

static int32_t mdev_rpc_set_pd_prep_cb(void *vctx, uint32_t hc, uint32_t hvas,
				       uint64_t gpa, uint32_t pdb_sys,
				       int32_t *out_slot, uint64_t *out_mirror_dma)
{
	struct vgpu_rs_mdev *m = vctx;
	u64 mirror_dma = 0;
	u32 vid_cnt = 0, sys_cnt = 0, i;
	s32 slot_idx = -1;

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
	if (slot_idx < 0) {
		mutex_unlock(&m->chan_lock);
		pr_warn("vgpu_rs[vm%u]: set_pd3 table full — rejecting SET_PAGE_DIR\n", m->vm_id);
		return -ENOSPC;
	}
	m->pt_any_changed = false;
	if (mdev_mirror_pd3_root(m, gpa, pdb_sys != 0u, &mirror_dma, &vid_cnt, &sys_cnt)) {
		mutex_unlock(&m->chan_lock);
		pr_warn("vgpu_rs[vm%u]: SET_PAGE_DIR mirror failed gpa=0x%llx sys=%u\n",
			m->vm_id, gpa, pdb_sys);
		return -EIO;
	}
	if (m->pt_any_changed && mdev_flush_phys_mmu(m->parent) != 0) {
		m->mmu_flush_pending = true;
		m->teardown_quarantined = true;
		mutex_unlock(&m->chan_lock);
		pr_err("vgpu_rs[vm%u]: SET_PAGE_DIR MMU flush failed — rejecting publication\n",
		       m->vm_id);
		return -EIO;
	}
	mutex_unlock(&m->chan_lock);
	*out_slot = slot_idx;
	*out_mirror_dma = mirror_dma;
	return 0;
}

static void mdev_rpc_set_pd_commit_cb(void *vctx, int32_t slot_idx, uint32_t hc, uint32_t hd,
				      uint32_t hvas, uint64_t gpa, uint32_t pdb_sys,
				      uint64_t mirror_dma)
{
	struct vgpu_rs_mdev *m = vctx;

	if (slot_idx < 0 || (u32)slot_idx >= ARRAY_SIZE(m->set_pd3))
		return;
	mutex_lock(&m->chan_lock);
	m->set_pd3[slot_idx].hc = hc;
	m->set_pd3[slot_idx].hd = hd;
	m->set_pd3[slot_idx].hvas = hvas;
	m->set_pd3[slot_idx].gpa = gpa;
	m->set_pd3[slot_idx].is_sys = (pdb_sys != 0u);
	m->set_pd3[slot_idx].mirror_dma = mirror_dma;
	m->set_pd3[slot_idx].active = true;
	atomic_set(&m->pt_vram_dirty, 1);
	mutex_unlock(&m->chan_lock);
}

static void mdev_rpc_unset_pd_commit_cb(void *vctx, uint32_t hc, uint32_t hvas)
{
	struct vgpu_rs_mdev *m = vctx;
	u32 i;

	mutex_lock(&m->chan_lock);
	for (i = 0; i < ARRAY_SIZE(m->set_pd3); i++) {
		if (m->set_pd3[i].active && m->set_pd3[i].hc == hc &&
		    (!hvas || m->set_pd3[i].hvas == hvas))
			m->set_pd3[i].active = false;
	}
	mutex_unlock(&m->chan_lock);
}

static void guest_handle_one_rpc(struct vgpu_rs_mdev *m, u32 fn, u32 rpc_seq,
				 u8 *payload, size_t payload_len)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_rpc_vm_cfg cfg = {
		.vm_id = m->vm_id,
		.handle_prefix = m->handle_prefix,
		.slice_base = m->slice.base,
		.slice_size = m->slice.size,
		.guest_bar1_bytes = VGPU_MDEV_BAR1_SIZE,
		.rusd_dma = (u64)d->rusd_dma,
		.has_rusd = d->rusd_va ? 1u : 0u,
	};
	struct vgpu_rpc_med_ops ops = {
		.ctx = m,
		.post_reply = mdev_rpc_post_reply_cb,
		.host_raw_rpc = mdev_rpc_host_raw_cb,
		.copy_static_info_snapshot = mdev_rpc_static_snap_cb,
		.remap_handle_in = mdev_rpc_remap_handle_cb,
		.is_internal_handle = mdev_rpc_is_internal_cb,
		.pin_gpa = mdev_rpc_pin_gpa_cb,
		.pin_contig_or_dma = mdev_rpc_pin_contig_cb,
		.snapshot_insts = mdev_rpc_snap_insts_cb,
		.on_update_bar_pde = mdev_rpc_update_bar_pde_cb,
		.on_unload_guest = mdev_rpc_unload_guest_cb,
		.alloc_root_has_slot = mdev_rpc_alloc_root_has_slot_cb,
		.alloc_root_commit = mdev_rpc_alloc_root_commit_cb,
		.alloc_chan_has_slot = mdev_rpc_alloc_chan_has_slot_cb,
		.alloc_chan_commit = mdev_rpc_alloc_chan_commit_cb,
		.alloc_tsg_commit = mdev_rpc_alloc_tsg_commit_cb,
		.alloc_engine_pre = mdev_rpc_alloc_engine_pre_cb,
		.alloc_engine_post = mdev_rpc_alloc_engine_post_cb,
		.ctrl_singleton_acquire = mdev_rpc_sgl_acquire_cb,
		.ctrl_singleton_finish = mdev_rpc_sgl_finish_cb,
		.ctrl_vas_copy_reserved_pdes = mdev_rpc_vas_copy_cb,
		.ctrl_golden_promote_try = mdev_rpc_golden_try_cb,
		.ctrl_golden_promote_record = mdev_rpc_golden_rec_cb,
		.ctrl_golden_promote_abort = mdev_rpc_golden_abort_cb,
		.ctrl_sync_vas = mdev_rpc_sync_vas_cb,
		.ctrl_query_unbound_tokens = mdev_rpc_query_unbound_cb,
		.ctrl_bind_work_token = mdev_rpc_bind_work_tok_cb,
		.free_check_emul_golden = mdev_rpc_free_emul_golden_cb,
		.free_commit = mdev_rpc_free_commit_cb,
		.set_pd_prepare_and_mirror = mdev_rpc_set_pd_prep_cb,
		.set_pd_commit = mdev_rpc_set_pd_commit_cb,
		.unset_pd_commit = mdev_rpc_unset_pd_commit_cb,
		.alloc_chan_prep_shadow = mdev_rpc_alloc_chan_prep_shadow_cb,
		.alloc_chan_abort_shadow = mdev_rpc_alloc_chan_abort_shadow_cb,
		.is_shadowed_chan = mdev_rpc_is_shadowed_chan_cb,
	};

	atomic_set(&m->pt_vram_dirty, 1);
	m->rpc_count++;
	if (!m->rpc_tx_host_buf || !m->rpc_rsp_buf || payload_len > VGPU_RX_BUF_SIZE ||
	    !mdev_slice_lease_valid(m) || !mdev_rpc_dispatch_allowed(m)) {
		guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
		return;
	}
	if (fn == RPC_FN_GSP_RM_ALLOC) {
		bool reject_ambig = false;

		mutex_lock(&m->pin_lock);
		/* Reject further ALLOCs while one ambiguous transaction exists so its
		 * object identity (host_hc, hp, ho), tx_id, and pin ranges stay immutable
		 * until resolved (Astra R9 #10). */
		if (m->rpc_alloc_untracked) {
			reject_ambig = true;
		} else {
			m->rpc_alloc_pin_cnt = 0u;
			m->rpc_alloc_pin_ovf = false;
			m->rpc_alloc_tx_id++;
			m->rpc_alloc_guest_hc = (payload_len >= 4u) ? get_unaligned_le32(payload + 0u) : 0u;
			m->rpc_alloc_hp = (payload_len >= 8u) ? get_unaligned_le32(payload + 4u) : 0u;
			m->rpc_alloc_ho = (payload_len >= 12u) ? get_unaligned_le32(payload + 8u) : 0u;
			m->rpc_alloc_canceled = false;
			m->rpc_alloc_submitted = false;
			m->rpc_alloc_committed = false;
			m->rpc_alloc_definitely_rejected = false;
			m->rpc_alloc_ambiguous_reply = false;
			m->rpc_alloc_inflight = true;
		}
		mutex_unlock(&m->pin_lock);
		if (reject_ambig) {
			guest_post_status_record(m, fn, 0x1fu, rpc_seq, payload, payload_len);
			return;
		}
	}
	(void)vgpu_mdev_handle_rpc_v1(&cfg, &ops, m->rpc_inst_snap, fn, rpc_seq,
				      payload, payload_len,
				      m->rpc_tx_host_buf, VGPU_RX_BUF_SIZE,
				      m->rpc_rsp_buf, VGPU_RX_BUF_SIZE - 0x100u);
	if (fn == RPC_FN_GSP_RM_ALLOC) {
		u32 alloc_hcls = (payload_len >= 16u) ? get_unaligned_le32(payload + 12u) : 0xffffffffu;
		bool is_tracked_alloc = (vgpu_rpc_is_tracked_alloc_class_v1(alloc_hcls) != 0u);
		bool parent_root_tracked = false;

		if (alloc_hcls != 0u) {
			u32 rk;
			mutex_lock(&m->chan_lock);
			mutex_lock(&m->pin_lock);
			for (rk = 0; rk < ARRAY_SIZE(m->root_clients); rk++) {
				if (m->rpc_alloc_host_hc &&
				    m->root_clients[rk] == m->rpc_alloc_host_hc) {
					parent_root_tracked = true;
					break;
				}
			}
			mutex_unlock(&m->pin_lock);
			mutex_unlock(&m->chan_lock);
		}

		mutex_lock(&m->pin_lock);
		/* Keep root-allocation uncertainty separate from child-object uncertainty
		 * under an already-tracked root (Astra PR #4 Round-2 #1). Only an ambiguous
		 * ALLOC_ROOT or an ambiguous child ALLOC whose root is untracked latches
		 * root_alloc_ambiguous; pre-submit cancellations leave rpc_alloc_submitted=false
		 * and never trigger ambiguity or PF escalation. */
		if (m->rpc_alloc_submitted && !m->rpc_alloc_committed &&
		    !m->rpc_alloc_definitely_rejected &&
		    (m->rpc_alloc_ambiguous_reply || is_tracked_alloc)) {
			if (alloc_hcls == 0u || !parent_root_tracked)
				m->root_alloc_ambiguous = true;
			if (m->rpc_alloc_pin_cnt > 0u || m->rpc_alloc_pin_ovf || !parent_root_tracked)
				m->rpc_alloc_untracked = true;
		}
		m->rpc_alloc_inflight = false;
		m->rpc_alloc_submitted = false;
		m->rpc_alloc_ambiguous_reply = false;
		mutex_unlock(&m->pin_lock);
		wake_up_all(&m->alloc_wq);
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

		/* Stop consuming queued commands immediately if an earlier command
		 * quarantined or closed the VM (Astra R8 #4). */
		if (!READ_ONCE(m->queue_linked) || !mdev_rpc_dispatch_allowed(m))
			return;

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
			/* Propagate drain failure: if quiesce/drain timed out or quarantined,
			 * do NOT revoke BAR1 or clear TSG/queue state while an admitted op
			 * may still be active. Keep admission CLOSED until all BAR1/TSG/queue
			 * cleanup finishes, then reopen (Astra R6/R7 #4). */
			if (!mdev_quiesce_and_unpin(m, false)) {
				complete_all(&m->reset_done);
				continue;
			}
			m->emul_golden_hc = 0;
			m->emul_golden_ho = 0;
			m->split_rem = 0;
			m->xp_cya1_init = false;
			atomic_set(&m->doorbell_seen, 0);
			{
				unsigned long rflags;
				bool rev_ok;

				spin_lock_irqsave(&m->bar_root_lock, rflags);
				m->bar1_revoked = true;
				m->bar1_pd3e = 0;
				m->bar2_pd3e = 0;
				m->bar_root_epoch++;
				atomic_inc(&m->bar_tlb_gen);
				spin_unlock_irqrestore(&m->bar_root_lock, rflags);
				rev_ok = mdev_revoke_bar1_hw(m);
				mutex_lock(&m->chan_lock);
				memset(m->tsgs, 0, sizeof(m->tsgs));
				if (!rev_ok) {
					if (m->rel_fsm)
						(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
					m->teardown_quarantined = true;
				}
				mutex_unlock(&m->chan_lock);
				WRITE_ONCE(m->queue_linked, false);
				kfree(m->q_ptes);
				m->q_ptes = NULL;
				m->q_pte_count = 0;
				if (rev_ok)
					(void)mdev_restart_admission_after_reset(m);
				complete_all(&m->reset_done);
			}
		}

		if (m->pending_rmargs_gpa && atomic_read(&m->open_count) > 0) {
			u64 gpa = xchg(&m->pending_rmargs_gpa, 0);
			if (gpa) {
				if (READ_ONCE(m->queue_linked)) {
					/* Guest reloaded driver without an explicit Booter Unload;
					 * run full checked quiesce/drain/unpin, keep admission closed
					 * across queue teardown, and abort reload on failure (Astra R7 #4). */
					if (!mdev_quiesce_and_unpin(m, false))
						continue;
					WRITE_ONCE(m->queue_linked, false);
					kfree(m->q_ptes);
					m->q_ptes = NULL;
					m->q_pte_count = 0;
					mdev_restart_admission_after_reset(m);
				}
				if (mdev_rpc_dispatch_allowed(m))
					guest_parse_and_link_queues(m, gpa);
			}
		}

		if (READ_ONCE(m->queue_linked) && mdev_rpc_dispatch_allowed(m)) {
			guest_poll_cmd_queue(m);
			mdev_poll_phys_nonstall_irqs(m->parent);
			mdev_reap_all_shadows(m);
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
	struct vgpu_rs_dev *d = m->parent;
	u8 *cfg = m->pci_cfg;
	u16 ven = d && d->chip_detected ? d->chip.guest_pci_vendor : 0x10deu;
	u16 dev = d && d->chip_detected ? d->chip.guest_pci_device : 0x2204u;
	u16 sven = d && d->chip_detected ? d->chip.guest_pci_subsys_vendor : 0x1458u;
	u16 sdev = d && d->chip_detected ? d->chip.guest_pci_subsys_device : 0x4044u;
	u8 rev = d && d->chip_detected ? d->chip.guest_pci_rev : 0xa1u;

	memset(cfg, 0, sizeof(m->pci_cfg));

	/* Guest PCI Vendor / Device ID from validated profile guest identity */
	cfg[0x00] = (u8)(ven & 0xffu);
	cfg[0x01] = (u8)(ven >> 8);
	cfg[0x02] = (u8)(dev & 0xffu);
	cfg[0x03] = (u8)(dev >> 8);

	/* Command: IO + Mem + BusMaster; Status: Capabilities list */
	cfg[0x04] = 0x07;
	cfg[0x06] = 0x10;

	/* Revision, Class 03:00:00 (VGA compatible controller) */
	cfg[0x08] = rev;
	cfg[0x0b] = 0x03;
	cfg[0x0c] = 0x10; /* Cache line size */

	/* BAR0: 16 MiB 32-bit; BAR1: 256 MiB 64-bit pref; BAR3: 32 MiB 64-bit pref */
	cfg[0x10] = 0x00;
	cfg[0x14] = 0x0c;
	cfg[0x20] = 0x0c;

	/* Subsystem Vendor / Device from validated profile guest identity */
	cfg[0x2c] = (u8)(sven & 0xffu);
	cfg[0x2d] = (u8)(sven >> 8);
	cfg[0x2e] = (u8)(sdev & 0xffu);
	cfg[0x2f] = (u8)(sdev >> 8);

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
	if (!vgpu_range_ok(pa, (u64)len, m->slice.size) ||
	    !mdev_fbheap_in_slice(d, &m->slice, m->slice.base + pa, len))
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
						ch->pdb_epoch++;
						ch->pd3_cache_gen = 0;
						atomic_inc(&m->va_tlb_gen);
					}
					ch->guest_pdb_valid = true;
					atomic_set(&m->pt_vram_dirty, 1);
				}
			}
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
			{
				int wr_err = 0;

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
						if (!blocked) {
							int vrc = vgpu_rs_phys_vram_rw(d, m->slice.base + cur,
										       (u8 *)buf + off, 1, true);
							if (vrc != 0) {
								wr_err = vrc;
								break;
							}
						}
						off++;
					}
				} else {
					wr_err = vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, true);
				}
				/* Always conservatively mark dirty across the attempted write range
				 * EVEN on partial write error so any written prefix cannot escape
				 * mirror invalidation (Astra R4 #6). */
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
							/* Legacy guest write to bar1PdeBase clears cached BAR1 root and
							 * re-enables lazy discovery atomically under bar_root_lock (Astra R10 #3). */
							unsigned long rflags;
							spin_lock_irqsave(&m->bar_root_lock, rflags);
							m->bar1_pd3e = 0;
							m->bar1_revoked = false;
							m->bar_root_epoch++;
							atomic_inc(&m->bar_tlb_gen);
							spin_unlock_irqrestore(&m->bar_root_lock, rflags);
							mdev_bar1_mark_dirty(m);
						} else if (test_bit(bit, m->bar1_pt_bloom)) {
							mdev_bar1_mark_dirty(m);
						}
						if (pg > last_pg - 0x1000ULL)
							break;
						pg += 0x1000ULL;
					}
				}
				if (wr_err)
					return wr_err;
			}
			return 0;
		} else {
			int vrc = vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, false);
			if (vrc != 0)
				return vrc;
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
	return vgpu_rs_phys_vram_rw(d, m->slice.base + pa, buf, len, write);
}

struct vgpu_gmmu_walk_cb_ctx {
	struct vgpu_rs_mdev *m;
	unsigned long *bloom;
	int read_err; /* non-zero if any PT read failed with I/O error (Astra R4 #3) */
};

/* Register each VID PT page in the write-tracking bloom bitmap BEFORE reading
 * its bytes (with smp_mb) so a concurrent writer cannot miss the bit and leave
 * bar_tlb_gen/va_tlb_gen unchanged (Astra Review Finding #3). */
static int32_t mdev_gmmu_walk_read_cb(void *ctx, uint64_t pa, uint32_t is_sys,
				      uint8_t *dst, size_t len)
{
	struct vgpu_gmmu_walk_cb_ctx *wc = (struct vgpu_gmmu_walk_cb_ctx *)ctx;
	int rc;

	if (is_sys == 0u) {
		set_bit((unsigned long)((pa >> 12) & 0xffffULL), wc->bloom);
		smp_mb();
	}
	rc = mdev_guest_mem_rw(wc->m, pa, is_sys != 0u, dst, len, false);
	if (rc != 0 && wc->read_err == 0)
		wc->read_err = (rc < 0 && rc != -ENOENT) ? rc : -EIO;
	return rc;
}

static int mdev_gmmu_v2_walk_once(struct vgpu_rs_mdev *m, u64 pd3e, u64 va,
				  bool is_bar, u32 gen, u64 *out_pa, bool *out_sys,
				  bool *out_gen_changed)
{
	u64 va_pg = va & ~0xfffULL;
	atomic_t *gen_ptr = is_bar ? &m->bar_tlb_gen : &m->va_tlb_gen;
	unsigned long *bloom = is_bar ? m->bar_pt_bloom : m->pt_page_bloom;
	u32 tlb_idx = (u32)(((va_pg >> 12) ^ (va_pg >> 20) ^ (pd3e >> 12)) & 255ULL);
	unsigned long tflags;
	struct vgpu_walk_result wres;
	struct vgpu_gmmu_walk_cb_ctx wctx = { .m = m, .bloom = bloom, .read_err = 0 };

	*out_gen_changed = false;
	/* Validate caller's common generation BEFORE returning any mapping-dependent
	 * hit or miss, including invalid/stale PD3E (Astra R8 #3). */
	spin_lock_irqsave(&m->va_tlb_lock, tflags);
	if ((u32)atomic_read(gen_ptr) != gen) {
		spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
		*out_gen_changed = true;
		return -EAGAIN;
	}
	if (!pd3e || (pd3e & 1ULL) || (va >> 47)) {
		spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
		return -ENOENT;
	}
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

	/* Slow walk delegated to Verus-verified Rust GA102 5-level GMMU walker.
	 * Preserve table-read I/O errors so callers NEVER fall back to BAR2/direct
	 * addressing on an I/O failure (Astra R4 #3). */
	memset(&wres, 0, sizeof(wres));
	wctx.read_err = 0;
	if (vgpu_gmmu_walk_v1(VGPU_WALK_ROOT_SINGLE_PD3E, pd3e, 0u, va, 0u,
			      &wctx, mdev_gmmu_walk_read_cb, &wres) != VGPU_OK)
		return wctx.read_err ? wctx.read_err : -EIO;
	if (wctx.read_err != 0)
		return wctx.read_err;
	if (!wres.found) {
		/* Unconditionally recheck caller's common generation BEFORE accepting -ENOENT
		 * (`WalkResult::empty()` leaves `all_pt_vid == false`, Astra R6/R7 #3). */
		bool gen_same;
		spin_lock_irqsave(&m->va_tlb_lock, tflags);
		gen_same = ((u32)atomic_read(gen_ptr) == gen);
		spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
		if (!gen_same) {
			*out_gen_changed = true;
			return -EAGAIN;
		}
		return -ENOENT;
	}

	/* Unconditionally validate caller's common generation on EVERY successful walk
	 * (including mixed VID/SYS walks); keep `all_pt_vid` solely for TLB cache insertion
	 * (Astra R8 #3). */
	spin_lock_irqsave(&m->va_tlb_lock, tflags);
	if ((u32)atomic_read(gen_ptr) != gen) {
		spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
		*out_gen_changed = true;
		return -EAGAIN;
	}
	if (wres.all_pt_vid) {
		m->va_tlb[tlb_idx].pd3e = pd3e;
		m->va_tlb[tlb_idx].va_pg = va_pg;
		m->va_tlb[tlb_idx].pa_pg = wres.pa_pg;
		m->va_tlb[tlb_idx].is_sys = (wres.is_sys != 0u);
		m->va_tlb[tlb_idx].is_bar = is_bar;
		m->va_tlb[tlb_idx].gen = gen;
	}
	spin_unlock_irqrestore(&m->va_tlb_lock, tflags);
	*out_sys = (wres.is_sys != 0u);
	*out_pa = wres.pa_pg + (va & 0xfffULL);
	return 0;
}

/* BAR1/BAR2 GMMU walk: atomically snapshots (bar_tlb_gen, BAR root PD3E,
 * bar_root_epoch) under bar_root_lock on every retry attempt (Astra R8/R9 #3). */
static int mdev_bar_gmmu_walk(struct vgpu_rs_mdev *m, bool is_bar2, u64 va,
			      u64 *out_pa, bool *out_sys)
{
	u32 attempt;

	for (attempt = 0; attempt < 4u; attempt++) {
		unsigned long rflags;
		u32 gen, snap_epoch;
		u64 pd3e;
		bool gen_changed = false;
		bool epoch_same;
		int rc;

		spin_lock_irqsave(&m->bar_root_lock, rflags);
		gen = (u32)atomic_read(&m->bar_tlb_gen);
		snap_epoch = m->bar_root_epoch;
		pd3e = is_bar2 ? m->bar2_pd3e : m->bar1_pd3e;
		spin_unlock_irqrestore(&m->bar_root_lock, rflags);

		rc = mdev_gmmu_v2_walk_once(m, pd3e, va, true, gen,
					    out_pa, out_sys, &gen_changed);
		if (gen_changed)
			continue;
		spin_lock_irqsave(&m->bar_root_lock, rflags);
		epoch_same = (m->bar_root_epoch == snap_epoch);
		spin_unlock_irqrestore(&m->bar_root_lock, rflags);
		if (!epoch_same)
			continue;
		return rc;
	}
	return -EAGAIN;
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
			bool admitted;
			mutex_lock(&m->chan_lock);
			admitted = mdev_hw_admitted_locked(m);
			if (admitted)
				m->active_doorbells++;
			mutex_unlock(&m->chan_lock);
			if (admitted) {
				mdev_bar1_mark_dirty(m);
				(void)mdev_sync_bar1_hw(m);
				mutex_lock(&m->chan_lock);
				if (m->active_doorbells > 0u)
					m->active_doorbells--;
				if (m->active_doorbells == 0u)
					wake_up_all(&m->doorbell_wq);
				mutex_unlock(&m->chan_lock);
			}
		}
	}
	if (count == 4 && (off == 0x00100cb0u || off == 0x00100cb8u)) {
		bool admitted;
		mutex_lock(&m->chan_lock);
		admitted = mdev_hw_admitted_locked(m);
		if (admitted)
			m->active_doorbells++;
		mutex_unlock(&m->chan_lock);
		if (admitted) {
			(void)mdev_sync_bar1_hw(m);
			mutex_lock(&m->chan_lock);
			if (m->active_doorbells > 0u)
				m->active_doorbells--;
			if (m->active_doorbells == 0u)
				wake_up_all(&m->doorbell_wq);
			mutex_unlock(&m->chan_lock);
		}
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
			/* Join the same admission/drain barrier as doorbells so teardown
			 * cannot race BAR1/VAS hardware sync (Astra R5 #4, R11 #10). */
			mutex_lock(&m->chan_lock);
			if (!mdev_hw_admitted_locked(m)) {
				mutex_unlock(&m->chan_lock);
				break;
			}
			m->active_doorbells++;
			mutex_unlock(&m->chan_lock);
			(void)mdev_sync_bar1_hw(m);
			mdev_mark_bar1_mapped_pts_dirty(m);
			(void)mdev_sync_all_vas(m);
			mutex_lock(&m->chan_lock);
			if (m->active_doorbells > 0u)
				m->active_doorbells--;
			if (m->active_doorbells == 0u)
				wake_up_all(&m->doorbell_wq);
			mutex_unlock(&m->chan_lock);
			break;
		case VGPU_TRAP_DOORBELL: {
			u32 host_tok = 0;
			int tlk_rc;
			u64 db_t0 = ktime_get_ns();

			/* Gate admission AND account this doorbell in active_doorbells BEFORE
			 * preliminary BAR1/VAS sync so teardown cannot race hardware programming
			 * after dropping chan_lock for root FREE (Astra R4 #4, R11 #10). */
			mutex_lock(&m->chan_lock);
			if (!mdev_hw_admitted_locked(m)) {
				mutex_unlock(&m->chan_lock);
				pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (admission closed / quarantined)\n",
						    m->vm_id, act.arg_u32);
				break;
			}
			m->active_doorbells++;
			mutex_unlock(&m->chan_lock);

			if (mdev_bar1_needs_sync(m) && mdev_sync_bar1_hw(m) != 0) {
				pr_err_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (BAR1 sync/flush failed)\n",
						   m->vm_id, act.arg_u32);
				goto doorbell_out;
			}
			/* Wait for any in-flight post-CE overlay-detach reconciliation before
			 * preliminary VAS sync so siblings sharing a VAS never see stale overlays (Astra R8 #8). */
			if (READ_ONCE(m->ce_reconcile_pending) != 0u)
				wait_event_timeout(m->reconcile_wq,
						   READ_ONCE(m->ce_reconcile_pending) == 0u,
						   msecs_to_jiffies(2000));
			mdev_mark_bar1_mapped_pts_dirty(m);
			if (mdev_sync_all_vas(m) != 0) {
				pr_err_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (MMU invalidate timeout)\n",
						   m->vm_id, act.arg_u32);
				goto doorbell_out;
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
						/* Strict Verus-proved per-engine hardware runlist allowlist (Astra C4). */
						rl_ok = (vgpu_policy_engine_runlist_v1(
								req_runlist,
								ch->work_token ? 1u : 0u,
								(ch->is_ce_chan || ch->is_phys_ce) ? 1u : 0u,
								ch->has_gr_obj ? 1u : 0u,
								ch->is_nvdec_chan ? 1u : 0u,
								ch->is_nvenc_chan ? 1u : 0u) != 0u);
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
			if (tlk_rc == VGPU_OK && mdev_is_shadow_token(m, host_tok)) {
				mdev_handle_shadow_ce_doorbell(m, host_tok, false, 0u, 0ULL, 0ULL);
			} else if (tlk_rc == VGPU_OK) {
				/* Fail-closed: safe starts false and becomes true ONLY when a live,
				 * owned, mirrored channel matches host_tok AND GPFIFO guard passes (Astra #3, #5, T3 #2). */
				u32 ci;
				bool wait_ce = false;
				bool wait_ce_touched_pt = false;
				bool wait_ce_unapplied_pt = false;
				u32 wait_ci = 0;
				u64 wait_incarnation = 0;
				u64 wait_seq = 0;
				u64 wait_uaddr = 0;
				bool wait_userd_sys = false;
				u32 wait_entries = 1024u;
				u32 wait_put = 0;
				bool wait_sem_required = false;
				bool wait_sem_valid = false;
				u64 wait_sem_pa = 0;
				bool wait_sem_sys = false;
				u32 wait_sem_val = 0;
				bool need_pre_sync = false;
				bool ring_db = false;
				u32 pre_sync_ci = 0;
				u64 pre_dma_gen = 0;
				struct vgpu_doorbell_ticket pre_ticket;
				bool have_ce_rollback = false;
				u32 ce_orig_gp_put = 0;
				struct vgpu_ce_chan_regs ce_orig_regs;
				LIST_HEAD(staged_pbs);
				LIST_HEAD(staged_pres);
				u64 overlay_seq = 0ULL;
				int db_try;

				memset(&pre_ticket, 0, sizeof(pre_ticket));
				memset(&ce_orig_regs, 0, sizeof(ce_orig_regs));
				for (db_try = 0; db_try < 3; db_try++) {
					struct vgpu_ce_retry_sem rsem;
					u32 leg_rec_claims = 0u;

					memset(&rsem, 0, sizeof(rsem));
					mutex_lock(&m->chan_lock);
					/* Check release-state & admission BEFORE scanning CE or applying
					 * any VRAM pre-copy side effect (Astra Round-3 #4). */
					if (m->teardown_quarantined ||
					    (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE)) {
						mutex_unlock(&m->chan_lock);
						pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (admission closed / quarantined)\n",
								    m->vm_id, host_tok);
						break;
					}
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						struct vgpu_guest_chan *ch = &m->chans[ci];
						if (ch->active && ch->work_token == host_tok) {
							bool safe = false;
							bool ce_touched_pt = false;
							bool ce_did_phys = false;
							bool ce_pre_copied = false;
							bool ce_unapplied_pt = false;
							if (!ch->mirror_installed ||
							    ch->submit.lifecycle != VGPU_CHAN_LC_ACTIVE ||
							    ch->pending_submit_seq != 0ULL) {
								pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (unmirrored/lc=%u/pending=%llu)\n",
										    m->vm_id, host_tok, ch->submit.lifecycle,
										    ch->pending_submit_seq);
							} else if (ch->gp_offset) {
								u64 ce_t0 = ktime_get_ns();
								bool ce_ok;
								if (ch->ce_dirty_state) {
									(void)mdev_drain_inflight_ce_pt(m, &leg_rec_claims);
									(void)mdev_retire_completed_fences_locked(m);
									if (leg_rec_claims > 0u)
										break;
								}
								/* Refuse to overwrite retained ce_dirty_put when prior unretired
								 * work could not drain or fence queue has no free slot (Astra R2 #9). */
								if (ch->ce_dirty_state != 0u ||
								    (m->fence_q && !vgpu_fence_queue_has_free_slot(m->fence_q))) {
									(void)mdev_retire_completed_fences_locked(m);
									if (ch->ce_dirty_state != 0u ||
									    (m->fence_q && !vgpu_fence_queue_has_free_slot(m->fence_q))) {
										pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (prior CE fence unretired / queue full)\n",
												    m->vm_id, host_tok);
										break;
									}
								}
								/* Snapshot cursor & persistent CE regs so a rejected ticket
								 * never leaves prematurely advanced state (Astra #10). */
								ce_orig_gp_put = ch->last_gp_put;
								ce_orig_regs.carry_non_ce_skip = ch->carry_non_ce_skip;
								ce_orig_regs.subch_mask = ch->ce_subch_mask;
								ce_orig_regs.addr_domain_flags = ch->ce_addr_domain_flags;
								ce_orig_regs.src_pm = ch->ce_src_pm;
								ce_orig_regs.dst_pm = ch->ce_dst_pm;
								ce_orig_regs.in_hi = ch->ce_in_hi;
								ce_orig_regs.in_lo = ch->ce_in_lo;
								ce_orig_regs.out_hi = ch->ce_out_hi;
								ce_orig_regs.out_lo = ch->ce_out_lo;
								ce_orig_regs.pitch_in = ch->ce_pitch_in;
								ce_orig_regs.pitch_out = ch->ce_pitch_out;
								ce_orig_regs.line_len = ch->ce_line_len;
								ce_orig_regs.line_cnt = ch->ce_line_cnt;
								ce_orig_regs.remap_ca = ch->ce_remap_ca;
								ce_orig_regs.remap_cb = ch->ce_remap_cb;
								ce_orig_regs.remap_comp = ch->ce_remap_comp;
								ce_orig_regs.ce_sem_hi = ch->ce_sem_hi;
								ce_orig_regs.ce_sem_lo = ch->ce_sem_lo;
								ce_orig_regs.ce_sem_pay = ch->ce_sem_pay;
								ce_orig_regs.host_sem_hi = ch->host_sem_hi;
								ce_orig_regs.host_sem_lo = ch->host_sem_lo;
								ce_orig_regs.host_sem_pay = ch->host_sem_pay;
								ce_orig_regs.host_sem_hi2 = ch->host_sem_hi2;
								ce_orig_regs.host_sem_lo2 = ch->host_sem_lo2;
								ce_orig_regs.host_sem_pay2 = ch->host_sem_pay2;
								ce_ok = mdev_translate_ce_gpfifo(m, ch, &ce_touched_pt,
												 &ce_did_phys, &ce_pre_copied,
												 &ce_unapplied_pt,
												 db_try == 0 ? &rsem : NULL,
												 &staged_pbs,
												 &staged_pres);
								atomic64_inc(&m->prof_ce_ops);
								atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);
								if (rsem.needed) {
									mdev_free_staged_pbs(&staged_pbs);
									mdev_free_staged_pres(&staged_pres);
									break;
								}
								if (!ce_ok) {
									mdev_free_staged_pbs(&staged_pbs);
									mdev_free_staged_pres(&staged_pres);
									pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (CE guard rejected)\n",
											    m->vm_id, host_tok);
								} else {
									have_ce_rollback = true;
									safe = true;
								}
							} else {
								safe = true;
							}
							if (safe) {
								/* Final synchronized release-state & admission gate under chan_lock (Astra R2 & R3 #4). */
								bool vm_blocked = m->teardown_quarantined ||
										  (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE);
								bool committed = false;
								u64 this_seq = ++m->submit_seq;

								if (ce_pre_copied ||
								    m->mmu_flush_pending ||
								    m->ce_reconcile_pending != 0u ||
								    ch->submit.mirror_epoch < m->mirror_epoch) {
									/* Reserve unique pending transaction owner + pin unmap generation
									 * before dropping chan_lock (Astra R2/R3 #10 & R9 #8). */
									pre_ticket.incarnation = ch->submit.incarnation;
									pre_ticket.seq = this_seq;
									pre_ticket.required_mirror_epoch = m->mirror_epoch;
									pre_ticket.pre_sync_ok = 0u;
									pre_ticket.vm_quarantined = vm_blocked ? 1u : 0u;
									pre_dma_gen = m->dma_unmap_gen;
									ch->pending_submit_seq = this_seq;
									ch->pending_submit_canceled = false;
									pre_sync_ci = ci;
									need_pre_sync = true;
									ring_db = true;
									committed = true;
								} else {
									struct vgpu_doorbell_ticket tk;
									bool pb_ok = false;

									tk.incarnation = ch->submit.incarnation;
									tk.seq = this_seq;
									tk.required_mirror_epoch = m->mirror_epoch;
									tk.pre_sync_ok = 1u;
									tk.vm_quarantined = vm_blocked ? 1u : 0u;
									/* Commit pushbuffer writebacks (with atomic orig_pb rollback)
									 * BEFORE advancing Rust commit_doorbell (Astra R3 #10 & R8 #8). */
									if (!vm_blocked &&
									    m->ce_reconcile_pending == 0u &&
									    ch->submit.lifecycle == VGPU_CHAN_LC_ACTIVE &&
									    ch->submit.incarnation == tk.incarnation &&
									    tk.seq > ch->submit.last_committed_seq &&
									    ch->submit.mirror_epoch >= tk.required_mirror_epoch)
										pb_ok = mdev_commit_staged_pbs(m, ch, &staged_pbs);
									else
										mdev_free_staged_pbs(&staged_pbs);
									if (pb_ok &&
									    vgpu_chan_submit_commit_doorbell(&ch->submit, &tk) == 1u) {
										if (ch->is_ce_chan || ch->is_phys_ce || ce_did_phys)
											ch->ce_ever_rung = true;
										atomic_set(&m->doorbell_seen, 1);
										vgpu_rs_phys_write32(d, d->chip.reg_vf_doorbell, host_tok);
										committed = true;
									} else {
										if (have_ce_rollback) {
											ch->last_gp_put = ce_orig_gp_put;
											ch->carry_non_ce_skip = ce_orig_regs.carry_non_ce_skip;
											ch->ce_subch_mask = ce_orig_regs.subch_mask;
											ch->ce_addr_domain_flags = ce_orig_regs.addr_domain_flags;
											ch->ce_src_pm = ce_orig_regs.src_pm;
											ch->ce_dst_pm = ce_orig_regs.dst_pm;
											ch->ce_in_hi = ce_orig_regs.in_hi;
											ch->ce_in_lo = ce_orig_regs.in_lo;
											ch->ce_out_hi = ce_orig_regs.out_hi;
											ch->ce_out_lo = ce_orig_regs.out_lo;
											ch->ce_pitch_in = ce_orig_regs.pitch_in;
											ch->ce_pitch_out = ce_orig_regs.pitch_out;
											ch->ce_line_len = ce_orig_regs.line_len;
											ch->ce_line_cnt = ce_orig_regs.line_cnt;
											ch->ce_remap_ca = ce_orig_regs.remap_ca;
											ch->ce_remap_cb = ce_orig_regs.remap_cb;
											ch->ce_remap_comp = ce_orig_regs.remap_comp;
											ch->ce_sem_hi = ce_orig_regs.ce_sem_hi;
											ch->ce_sem_lo = ce_orig_regs.ce_sem_lo;
											ch->ce_sem_pay = ce_orig_regs.ce_sem_pay;
											ch->host_sem_hi = ce_orig_regs.host_sem_hi;
											ch->host_sem_lo = ce_orig_regs.host_sem_lo;
											ch->host_sem_pay = ce_orig_regs.host_sem_pay;
											ch->host_sem_hi2 = ce_orig_regs.host_sem_hi2;
											ch->host_sem_lo2 = ce_orig_regs.host_sem_lo2;
											ch->host_sem_pay2 = ce_orig_regs.host_sem_pay2;
										}
										pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED DOORBELL tok=0x%x (Verus submit_commit rejected)\n",
												    m->vm_id, host_tok);
									}
								}
								if (committed && (ce_touched_pt || ce_did_phys)) {
									bool unapp = ce_unapplied_pt || (ce_touched_pt && !ce_pre_copied);
									ch->ce_dirty_put = ch->last_gp_put;
									ch->ce_dirty_seq = this_seq;
									/* Leave ce_dirty_state=0 until doorbell is actually rung (Astra T3 #8). */
									if (!need_pre_sync) {
										ch->ce_dirty_overlay_seq = 0ULL;
										ch->ce_dirty_unapplied_pt = unapp;
										ch->ce_dirty_state = 1u;
									}
									if (ce_touched_pt)
										atomic_set(&m->pt_vram_dirty, 1);
									wait_ce = true;
									wait_ce_touched_pt = ce_touched_pt;
									wait_ce_unapplied_pt = unapp;
									wait_ci = ci;
									wait_incarnation = ch->submit.incarnation;
									wait_seq = this_seq;
									wait_uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
									wait_userd_sys = ch->userd_is_sys;
									wait_entries = ch->gp_entries ? ch->gp_entries : 1024u;
									wait_put = ch->last_gp_put;
									wait_sem_required = (ch->ce_sem_valid && ch->ce_sem_va != 0ULL);
									if (wait_sem_required &&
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

					if (leg_rec_claims > 0u) {
						mdev_finish_ce_reconcile(m, leg_rec_claims);
						continue;
					}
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
					int pre_rc;
					bool pre_committed = false;
					bool hold_pending_for_evict = false;

					if (!list_empty(&staged_pres)) {
						struct vgpu_ce_staged_pre *sp, *sp_tmp;
						overlay_seq = pre_ticket.seq;
						mutex_lock(&m->pt_lock);
						list_for_each_entry_safe(sp, sp_tmp, &staged_pres, lnode) {
							u64 g_lo = (sp->h_pa >= m->slice.base) ? (sp->h_pa - m->slice.base) : 0ULL;
							u64 pg = g_lo & ~0xfffULL;
							u64 last_pg = (g_lo + (sp->len ? sp->len - 1ULL : 0ULL)) & ~0xfffULL;
							sp->owner_seq = overlay_seq;
							sp->chan_idx = pre_sync_ci;
							sp->chan_incarnation = pre_ticket.incarnation;
							list_move_tail(&sp->lnode, &m->ce_pre_overlays);
							while (pg <= last_pg) {
								mdev_mark_pt_page_dirty(m, pg);
								if (pg > last_pg - 0x1000ULL)
									break;
								pg += 0x1000ULL;
							}
						}
						mutex_unlock(&m->pt_lock);
					}
					if (READ_ONCE(m->ce_reconcile_pending) != 0u)
						wait_event_timeout(m->reconcile_wq,
								   READ_ONCE(m->ce_reconcile_pending) == 0u,
								   msecs_to_jiffies(2000));
					pre_rc = mdev_sync_all_vas(m);

					mutex_lock(&m->chan_lock);
					if (ring_db && pre_sync_ci < ARRAY_SIZE(m->chans)) {
						struct vgpu_guest_chan *pch = &m->chans[pre_sync_ci];
						bool vm_blocked = m->teardown_quarantined ||
								  (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE);
						bool owns_pending = (pch->active &&
								     pch->submit.incarnation == pre_ticket.incarnation &&
								     pch->pending_submit_seq == pre_ticket.seq);
						bool canceled = pch->pending_submit_canceled ||
								(m->dma_unmap_gen != pre_dma_gen);
						bool pb_ok = false;

						pre_ticket.required_mirror_epoch = m->mirror_epoch;
						pre_ticket.pre_sync_ok = (pre_rc == 0) ? 1u : 0u;
						pre_ticket.vm_quarantined = vm_blocked ? 1u : 0u;
						if (owns_pending && !canceled && !vm_blocked && pre_rc == 0 &&
						    m->ce_reconcile_pending == 0u &&
						    pch->work_token == host_tok &&
						    pch->submit.lifecycle == VGPU_CHAN_LC_ACTIVE &&
						    pch->submit.incarnation == pre_ticket.incarnation &&
						    pre_ticket.seq > pch->submit.last_committed_seq &&
						    pch->submit.mirror_epoch >= pre_ticket.required_mirror_epoch)
							pb_ok = mdev_commit_staged_pbs(m, pch, &staged_pbs);
						else
							mdev_free_staged_pbs(&staged_pbs);
						if (pb_ok &&
						    vgpu_chan_submit_commit_doorbell(&pch->submit, &pre_ticket) == 1u) {
							pch->pending_submit_seq = 0ULL;
							pch->pending_submit_canceled = false;
							if (pch->is_ce_chan || pch->is_phys_ce || wait_ce)
								pch->ce_ever_rung = true;
							if (wait_ce && wait_ci == pre_sync_ci &&
							    pch->ce_dirty_put == wait_put &&
							    pch->ce_dirty_seq == wait_seq) {
								/* Publish overlay ownership, dirty state, and submission identity
								 * atomically under chan_lock BEFORE ringing, transferring sole
								 * ownership out of local `overlay_seq` so drain and waiter can
								 * never race on detachment (Astra R7 #8). */
								pch->ce_dirty_overlay_seq = overlay_seq;
								pch->ce_dirty_unapplied_pt = wait_ce_unapplied_pt;
								pch->ce_dirty_state = 1u;
								overlay_seq = 0ULL;
							}
							atomic_set(&m->doorbell_seen, 1);
							vgpu_rs_phys_write32(d, d->chip.reg_vf_doorbell, host_tok);
							pre_committed = true;
						} else {
							/* Sole-owner rollback: dma_unmap sets pending_submit_canceled
							 * WITHOUT releasing pending_submit_seq so no newer doorbell
							 * can start past unwritten work or get overwritten (Astra R4 #10). */
							if (owns_pending) {
								if (have_ce_rollback) {
									pch->last_gp_put = ce_orig_gp_put;
									pch->carry_non_ce_skip = ce_orig_regs.carry_non_ce_skip;
									pch->ce_subch_mask = ce_orig_regs.subch_mask;
									pch->ce_addr_domain_flags = ce_orig_regs.addr_domain_flags;
									pch->ce_src_pm = ce_orig_regs.src_pm;
									pch->ce_dst_pm = ce_orig_regs.dst_pm;
									pch->ce_in_hi = ce_orig_regs.in_hi;
									pch->ce_in_lo = ce_orig_regs.in_lo;
									pch->ce_out_hi = ce_orig_regs.out_hi;
									pch->ce_out_lo = ce_orig_regs.out_lo;
									pch->ce_pitch_in = ce_orig_regs.pitch_in;
									pch->ce_pitch_out = ce_orig_regs.pitch_out;
									pch->ce_line_len = ce_orig_regs.line_len;
									pch->ce_line_cnt = ce_orig_regs.line_cnt;
									pch->ce_remap_ca = ce_orig_regs.remap_ca;
									pch->ce_remap_cb = ce_orig_regs.remap_cb;
									pch->ce_remap_comp = ce_orig_regs.remap_comp;
									pch->ce_sem_hi = ce_orig_regs.ce_sem_hi;
									pch->ce_sem_lo = ce_orig_regs.ce_sem_lo;
									pch->ce_sem_pay = ce_orig_regs.ce_sem_pay;
									pch->host_sem_hi = ce_orig_regs.host_sem_hi;
									pch->host_sem_lo = ce_orig_regs.host_sem_lo;
									pch->host_sem_pay = ce_orig_regs.host_sem_pay;
									pch->host_sem_hi2 = ce_orig_regs.host_sem_hi2;
									pch->host_sem_lo2 = ce_orig_regs.host_sem_lo2;
									pch->host_sem_pay2 = ce_orig_regs.host_sem_pay2;
								}
								/* If speculative pre-sync overlays were published, keep
								 * pending_submit_seq held across eviction & reconciliation
								 * so admission stays blocked on this channel until the
								 * overlay is evicted or the VM is quarantined (Astra R6 #8). */
								if (overlay_seq) {
									hold_pending_for_evict = true;
								} else {
									pch->pending_submit_seq = 0ULL;
									pch->pending_submit_canceled = false;
								}
							}
							pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED deferred DOORBELL tok=0x%x (pre_rc=%d inc=%llu/%llu lc=%u rec=%u ep=%llu/%llu own=%d can=%d pb=%d)\n",
									    m->vm_id, host_tok, pre_rc,
									    pre_ticket.incarnation, pch->submit.incarnation,
									    pch->submit.lifecycle, m->ce_reconcile_pending,
									    pch->submit.mirror_epoch, pre_ticket.required_mirror_epoch,
									    owns_pending ? 1 : 0, canceled ? 1 : 0, pb_ok ? 1 : 0);
							wait_ce = false;
						}
					} else {
						mdev_free_staged_pbs(&staged_pbs);
						wait_ce = false;
					}
					mutex_unlock(&m->chan_lock);
					if (!pre_committed && overlay_seq) {
						int ev_rc;
						mdev_detach_ce_pre_overlays(m, overlay_seq);
						overlay_seq = 0ULL;
						/* Re-sync from real guest VRAM to evict speculative overlay entries;
						 * quarantine if eviction or MMU flush fails (Astra R5/R6 #8). */
						ev_rc = mdev_sync_all_vas(m);
						mutex_lock(&m->chan_lock);
						if (ev_rc != 0) {
							if (m->rel_fsm)
								(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
							m->teardown_quarantined = true;
							pr_err("vgpu_rs[vm%u]: failed to evict aborted CE PT overlay rc=%d — quarantining\n",
							       m->vm_id, ev_rc);
						}
						if (hold_pending_for_evict && pre_sync_ci < ARRAY_SIZE(m->chans)) {
							struct vgpu_guest_chan *pch = &m->chans[pre_sync_ci];
							if (pch->active &&
							    pch->submit.incarnation == pre_ticket.incarnation &&
							    pch->pending_submit_seq == pre_ticket.seq) {
								pch->pending_submit_seq = 0ULL;
								pch->pending_submit_canceled = false;
							}
						}
						mutex_unlock(&m->chan_lock);
					}
				} else {
					mdev_free_staged_pbs(&staged_pbs);
					mdev_free_staged_pres(&staged_pres);
				}

				if (wait_ce) {
					bool gp_done = (wait_uaddr == 0ULL);
					/* Never treat an unresolved required semaphore as already done (Astra R2 #9). */
					bool sem_done = !wait_sem_required;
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
						if (!sem_done && wait_sem_valid) {
							u32 sv = 0;
							if (!mdev_guest_mem_rw(m, wait_sem_pa, wait_sem_sys, &sv, 4, false)) {
								if ((s32)(sv - wait_sem_val) >= 0)
									sem_done = true;
							}
						}
						if (gp_done && sem_done)
							break;
						if (gp_done && !wait_ce_unapplied_pt && !wait_sem_required && tries >= 400u)
							break;
						if (tries < 250u)
							udelay(2);
						else
							usleep_range(50, 100);
					}
					{
						u32 j;
						bool fully_done = (gp_done && sem_done);
						bool need_reconcile = false;
						/* Wait for async CE DMA writes to flush to VRAM when no WFI semaphore
						 * verified completion (prevents premature PRAMIN readback of stale zero PTEs). */
						if (fully_done && (!wait_sem_valid || tries <= 2u))
							usleep_range(800, 1200);
						mutex_lock(&m->chan_lock);
						/* Single-owner handoff shared with mdev_drain_inflight_ce_pt:
						 * only act if ce_dirty_state is still armed for this exact
						 * (incarnation, seq, put) (Astra R2 #9 & R7/R8 #8). */
						if (m->chans[wait_ci].active &&
						    m->chans[wait_ci].ce_dirty_state != 0u &&
						    m->chans[wait_ci].submit.incarnation == wait_incarnation &&
						    m->chans[wait_ci].ce_dirty_seq == wait_seq &&
						    m->chans[wait_ci].work_token == host_tok &&
						    m->chans[wait_ci].ce_dirty_put == wait_put) {
							struct vgpu_guest_chan *ch = &m->chans[wait_ci];
							bool keep_dirty = false;
							bool unapp = ch->ce_dirty_unapplied_pt || wait_ce_unapplied_pt;
							u64 owned_ov = ch->ce_dirty_overlay_seq;
							if (!fully_done) {
								if (ch->ce_dirty_full) {
									mdev_mark_pt_full_resync(m);
								} else {
									for (j = 0; j < ch->ce_dirty_cnt; j++)
										mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
								}
								if (wait_sem_required && !wait_sem_valid) {
									/* Unresolved semaphore VA: retain channel dirty armed rather
									 * than weakening to a GP_GET-only queue entry (Astra R2 #9). */
									ch->ce_dirty_full = true;
									ch->ce_dirty_unapplied_pt = unapp;
									keep_dirty = true;
								} else if (!mdev_push_pending_fence(m, wait_ci,
												    wait_incarnation,
												    wait_uaddr, wait_userd_sys,
												    wait_entries, wait_put,
												    wait_sem_valid, wait_sem_pa,
												    wait_sem_sys, wait_sem_val,
												    ch->ce_dirty_full,
												    ch->ce_dirty_pages, ch->ce_dirty_cnt,
												    owned_ov, unapp)) {
									ch->ce_dirty_full = true;
									ch->ce_dirty_unapplied_pt = unapp;
									keep_dirty = true;
								}
								if (ch->ce_dirty_bar) {
									atomic_inc(&m->bar_tlb_gen);
									mdev_bar1_mark_dirty(m);
								}
							}
							if (!keep_dirty) {
								/* Route completion overlay & unapplied-PT retirement through the
								 * single unified helper shared with drain and shadow paths
								 * (Astra PR #4 Round-3 #3 & Round-4 M1). */
								if (fully_done) {
									need_reconcile = mdev_consume_completed_dirty_owner_locked(
											m, ch, wait_ce_unapplied_pt);
								} else {
									ch->ce_dirty_overlay_seq = 0ULL;
									ch->ce_dirty_unapplied_pt = false;
									ch->ce_dirty_state = 0u;
									ch->ce_sem_valid = false;
									ch->ce_dirty_bar = false;
									ch->ce_dirty_full = false;
									ch->ce_dirty_cnt = 0u;
								}
							}
						}
						mutex_unlock(&m->chan_lock);
						if (need_reconcile)
							mdev_finish_ce_reconcile(m, 1u);
					}
				}
				if (overlay_seq) {
					mdev_detach_ce_pre_overlays(m, overlay_seq);
					overlay_seq = 0ULL;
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
			{
				u64 db_dt_ns = ktime_get_ns() - db_t0;
				atomic64_inc(&m->prof_db_ops);
				atomic64_add(db_dt_ns, &m->prof_db_ns);
				vgpu_db_lat_record(&m->prof_db_lat, db_dt_ns);
			}
doorbell_out:
			mutex_lock(&m->chan_lock);
			if (m->active_doorbells > 0u)
				m->active_doorbells--;
			if (m->active_doorbells == 0u)
				wake_up_all(&m->doorbell_wq);
			mutex_unlock(&m->chan_lock);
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
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);

	INIT_WORK(&m->shadow_rescan_work, mdev_shadow_rescan_work_fn);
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
	kvfree(m->bar1_scratch);
	m->bar1_scratch = NULL;
	kvfree(m->vas_scratch);
	m->vas_scratch = NULL;
	kvfree(m->ce_batch_state);
	m->ce_batch_state = NULL;
	kvfree(m->ce_orig_scratch);
	m->ce_orig_scratch = NULL;
	m->ce_orig_scratch_dw = 0;
	kvfree(m->rpc_req_buf);
	kvfree(m->rpc_tx_host_buf);
	kvfree(m->rpc_rsp_buf);
	kvfree(m->rpc_frame_buf);
	kfree(m->q_ptes);
}

static int vgpu_vfio_open(struct vfio_device *vdev)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	struct vgpu_rs_dev *d = m->parent;

	mutex_lock(&m->chan_lock);
	WRITE_ONCE(m->rescan_work_stop, false);
	if (m->teardown_quarantined ||
	    !d || READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING ||
	    (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm) != 0u)) {
		mutex_unlock(&m->chan_lock);
		return -EIO;
	}
	if (m->rel_fsm) {
		u32 st = vgpu_release_state(m->rel_fsm);
		if (st == VGPU_REL_STATE_SYS_UNPINNED &&
		    vgpu_release_can_restart_same_owner(m->rel_fsm) == 1u) {
			(void)vgpu_release_init(m->rel_fsm, m->vm_id, m->generation,
						m->slice.base, m->slice.size);
		} else if (st != VGPU_REL_STATE_ACTIVE) {
			mutex_unlock(&m->chan_lock);
			return -EBUSY;
		}
	}
	mutex_unlock(&m->chan_lock);

	if (atomic_inc_return(&m->open_count) == 1) {
		unsigned long flags;

		mutex_lock(&m->chan_lock);
		if (m->fence_q)
			(void)vgpu_fence_queue_reset(m->fence_q);
		memset(m->fence_overlay_seq, 0, sizeof(m->fence_overlay_seq));
		memset(m->fence_unapplied_pt, 0, sizeof(m->fence_unapplied_pt));
		m->mmu_flush_pending = false;
		mutex_unlock(&m->chan_lock);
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
		spin_lock_irqsave(&m->bar_root_lock, flags);
		m->bar1_revoked = false;
		m->bar1_pd3e = 0;
		m->bar2_pd3e = 0;
		m->bar_root_epoch++;
		atomic_inc(&m->bar_tlb_gen);
		spin_unlock_irqrestore(&m->bar_root_lock, flags);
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

enum vgpu_vm_iso_result {
	VGPU_VM_ISO_ISOLATED = 0,
	VGPU_VM_ISO_NEED_PF_STOP = 1,
	VGPU_VM_ISO_PF_STOP_ACTIVE = 2,
};

/* Revoke a single VM's BAR1 PD0 slot and all mirrored VAS page tables, then
 * issue a physical MMU flush and recheck the PF-stop latch.
 * Caller MUST hold chan_lock -> pt_lock -> pin_lock (PR #4 M2). */
static bool mdev_revoke_vm_hw_mappings_locked(struct vgpu_rs_mdev *m,
					      bool revoke_active_shadows)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pt_node *pt;
	struct vgpu_bar1_slot bslot;
	bool bar1_wr_ok = true;
	bool flush_ok;
	unsigned long bflags;

	lockdep_assert_held(&m->chan_lock);
	lockdep_assert_held(&m->pt_lock);
	lockdep_assert_held(&m->pin_lock);

	if (mdev_bar1_slot_info(d, m->bar1_slot, &bslot)) {
		memset(m->bar1_pd0_cache, 0, (size_t)bslot.pd0_bytes);
		memset(m->bar1_pt_hash, 0, (size_t)bslot.pd0_bytes);
		if (vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache,
					 (size_t)bslot.pd0_bytes, true) != 0)
			bar1_wr_ok = false;
	}
	if (!bar1_wr_ok)
		m->teardown_quarantined = true;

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
	mdev_revoke_shadows_locked(m, revoke_active_shadows);
	wmb();

	flush_ok = (!READ_ONCE(d->pf_fatal_reset) &&
		    READ_ONCE(d->pf_stop_state) == VGPU_PF_STOP_RUNNING &&
		    mdev_flush_phys_mmu(d) == 0);
	if (flush_ok && vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_MMU_FLUSH_FAIL))
		flush_ok = false;
	spin_lock_irqsave(&m->bar1_sync_lock, bflags);
	(void)vgpu_bar1_sync_mark_revoked(&m->bar1_sync, flush_ok ? 1u : 0u);
	spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
	if (!flush_ok) {
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
		m->teardown_quarantined = true;
	}
	mdev_mark_pt_full_resync(m);

	return bar1_wr_ok && flush_ok &&
	       !READ_ONCE(d->pf_fatal_reset) &&
	       READ_ONCE(d->pf_stop_state) == VGPU_PF_STOP_RUNNING;
}

static bool mdev_hdma_overlaps_unmap_locked(struct vgpu_rs_mdev *m,
					    u64 hdma, u64 len,
					    u64 rel_lo, u64 rel_hi)
{
	struct vgpu_pin_entry *pe;
	struct vgpu_run_entry *re;
	u64 h_hi;

	lockdep_assert_held(&m->pin_lock);
	if (!len || hdma > U64_MAX - len)
		return true;
	h_hi = hdma + len;
	list_for_each_entry(pe, &m->pin_list, lnode) {
		if (pe->iova >= rel_lo && pe->iova < rel_hi) {
			u64 p_lo = (u64)pe->dma;
			u64 p_hi = p_lo + PAGE_SIZE;
			if (hdma < p_hi && p_lo < h_hi)
				return true;
		}
	}
	list_for_each_entry(re, &m->run_list, lnode) {
		u64 r_end = re->iova + ((u64)re->npages << 12);
		if (re->iova < rel_hi && r_end > rel_lo) {
			u64 d_lo = (u64)re->dma;
			u64 d_hi = d_lo + ((u64)re->npages << 12);
			if (hdma < d_hi && d_lo < h_hi)
				return true;
		}
	}
	return false;
}

/* Selective partial-unmap revocation (Astra PR #4 Round-2 #5):
 * Clears ONLY host mirror PTEs whose host DMA falls inside the unmapped
 * [rel_lo .. rel_hi) pin/run envelope (plus any guest_sys PT page living inside
 * [rel_lo .. rel_hi)), while preserving ALL VRAM translations, ALL unrelated
 * SYSMEM translations, and ALL surviving channels' private shadow fetch subtrees
 * so unrelated in-flight virtual transfers complete uninterrupted! */
static bool mdev_revoke_unmapped_ptes_locked(struct vgpu_rs_mdev *m,
					     u64 rel_lo, u64 rel_hi)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pt_node *pt;
	struct vgpu_ce_shadow_chan *sc;
	u64 cleared_ptes = 0ULL;
	u32 surviving_sh = 0u, ci;
	bool cleared_upper_dir = false;
	bool flush_ok;

	lockdep_assert_held(&m->chan_lock);
	lockdep_assert_held(&m->pt_lock);
	lockdep_assert_held(&m->pin_lock);

	list_for_each_entry(pt, &m->pt_list, lnode) {
		u8 glvl = pt->level & 0x7fu;
		u64 *ents = (u64 *)pt->cpu;

		if (!ents)
			continue;
		if (pt->guest_sys && (pt->guest_pa & ~0xfffULL) >= rel_lo &&
		    (pt->guest_pa & ~0xfffULL) < rel_hi) {
			memset(ents, 0, 4096);
			pt->gcopy_valid = false;
			pt->dirty = true;
			pt->child_dirty = true;
			pt->hash_valid = false;
			mdev_propagate_child_dirty(pt);
			if (glvl >= 1u && glvl <= 3u)
				cleared_upper_dir = true;
			cleared_ptes++;
			continue;
		}
		if (glvl == 4u || glvl == 5u) {
			u32 cnt = (glvl == 4u) ? 512u : 32u;
			u64 leaf_sz = (glvl == 4u) ? 0x1000ULL : 0x10000ULL;
			u32 idx;
			bool touched = false;

			for (idx = 0; idx < cnt; idx++) {
				u64 e = ents[idx];
				if ((e & 1ULL) != 0ULL && ((e >> 1) & 3ULL) >= 2ULL) {
					u64 hdma = ((e >> 8) & 0x0fffffffffffULL) << 12;
					if (mdev_hdma_overlaps_unmap_locked(m, hdma, leaf_sz,
									    rel_lo, rel_hi)) {
						ents[idx] = 0ULL;
						touched = true;
						cleared_ptes++;
					}
				}
			}
			if (touched) {
				pt->dirty = true;
				pt->hash_valid = false;
				mdev_propagate_child_dirty(pt);
			}
		} else if (glvl == 0u) {
			u32 idx;
			bool touched = false;

			for (idx = 0; idx < 512u; idx += 2u) {
				u64 e = ents[idx];
				if ((e & 1ULL) != 0ULL && ((e >> 1) & 3ULL) >= 2ULL) {
					u64 hdma = ((e >> 8) & 0x0fffffffffffULL) << 12;
					if (mdev_hdma_overlaps_unmap_locked(m, hdma, 2ULL << 20,
									    rel_lo, rel_hi)) {
						ents[idx] = 0ULL;
						touched = true;
						cleared_ptes++;
					}
				}
			}
			if (touched) {
				pt->dirty = true;
				pt->hash_valid = false;
				mdev_propagate_child_dirty(pt);
			}
		}
	}
	/* Refresh active shadowed channels' private PD1/PD2/PD3 copies from the
	 * freshly-cleared shared directories under chan_lock -> pt_lock BEFORE
	 * the hardware MMU flush & backing release so removing a SYS-backed upper
	 * directory can never leave stale private directory entries reachable,
	 * while preserving adjacent unrelated translations and the immutable host
	 * shadow subtree (Astra PR #4 Round-3 #2). */
	if (cleared_upper_dir || cleared_ptes > 0ULL) {
		m->pt_mirror_gen++;
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			struct vgpu_guest_chan *ch = &m->chans[ci];
			struct vgpu_ce_shadow_chan *asc;
			const u64 *h_pd3 = NULL;
			const u64 *h_pd2 = NULL;
			const u64 *h_pd1 = NULL;
			u64 h_pd2_e = 0ULL, h_pd1_e = 0ULL;

			if (!ch->active || !ch->shadow || !ch->shadow->priv_vas_installed)
				continue;
			asc = ch->shadow;
			if (asc->last_h_pd3_dma)
				h_pd3 = mdev_pt_find_cpu_by_dma_locked(m, asc->last_h_pd3_dma, 3);
			if (h_pd3) {
				h_pd2_e = h_pd3[0];
				if ((h_pd2_e & 1ULL) == 0ULL && ((h_pd2_e >> 1) & 3ULL) >= 2ULL) {
					u64 pd2_dma = ((h_pd2_e >> 8) & 0x0fffffffffffULL) << 12;
					h_pd2 = mdev_pt_find_cpu_by_dma_locked(m, pd2_dma, 2);
				}
				if (h_pd2) {
					h_pd1_e = h_pd2[3];
					if ((h_pd1_e & 1ULL) == 0ULL && ((h_pd1_e >> 1) & 3ULL) >= 2ULL) {
						u64 pd1_dma = ((h_pd1_e >> 8) & 0x0fffffffffffULL) << 12;
						h_pd1 = mdev_pt_find_cpu_by_dma_locked(m, pd1_dma, 1);
					}
				}
				vgpu_ce_shadow_sync_priv_vas(asc,
							     h_pd3, asc->last_h_pd3_dma,
							     h_pd2, h_pd2_e,
							     h_pd1, h_pd1_e,
							     m->pt_mirror_gen,
							     true);
			} else {
				vgpu_ce_shadow_clear_guest_vas(asc);
			}
		}
	}
	list_for_each_entry(sc, &m->shadow_confirmed_free, lnode)
		mdev_shadow_clear_hw_maps(sc);
	list_for_each_entry(sc, &m->shadow_unresolved_free, lnode)
		mdev_shadow_clear_hw_maps(sc);
	atomic_inc(&m->va_tlb_gen);
	dma_wmb();
	wmb();

	flush_ok = (!READ_ONCE(d->pf_fatal_reset) &&
		    READ_ONCE(d->pf_stop_state) == VGPU_PF_STOP_RUNNING &&
		    mdev_flush_phys_mmu(d) == 0);
	if (flush_ok && vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_MMU_FLUSH_FAIL))
		flush_ok = false;
	if (!flush_ok) {
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
		m->teardown_quarantined = true;
	} else {
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			if (m->chans[ci].active && m->chans[ci].shadow)
				surviving_sh++;
		}
		vgpu_fault_note_partial_unmap_survived(surviving_sh, cleared_ptes);
	}
	return flush_ok &&
	       !READ_ONCE(d->pf_fatal_reset) &&
	       READ_ONCE(d->pf_stop_state) == VGPU_PF_STOP_RUNNING;
}

/* Shared VM-local isolation sequence (PR #4 M2):
 * Attempts to isolate ONLY this VM (close admission, drain doorbells/ALLOCs,
 * synchronously FREE all VM root clients in GSP-RM, revoke BAR1/VAS mirrors,
 * flush physical MMU) so a locally quarantined VM does not halt healthy
 * sibling VMs. Escalates cleanly to PF-wide stop on any unconfirmed step or
 * concurrent PF stop. Caller MUST hold NO per-mdev locks. */
static enum vgpu_vm_iso_result mdev_isolate_vm_local(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	bool roots_freed;
	bool revoked_ok;
	u32 ci;

	if (!d)
		return VGPU_VM_ISO_NEED_PF_STOP;

	mutex_lock(&m->chan_lock);
	if (READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING) {
		mutex_unlock(&m->chan_lock);
		return VGPU_VM_ISO_PF_STOP_ACTIVE;
	}
	if (m->rel_fsm)
		(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
	m->teardown_quarantined = true;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].pending_submit_seq != 0ULL)
			m->chans[ci].pending_submit_canceled = true;
	}
	mutex_unlock(&m->chan_lock);

	if (wait_event_timeout(m->doorbell_wq,
			       READ_ONCE(m->active_doorbells) == 0u,
			       msecs_to_jiffies(5000)) == 0 &&
	    READ_ONCE(m->active_doorbells) != 0u)
		return VGPU_VM_ISO_NEED_PF_STOP;

	if (wait_event_timeout(m->alloc_wq,
			       !READ_ONCE(m->rpc_alloc_inflight),
			       msecs_to_jiffies(5000)) == 0 &&
	    READ_ONCE(m->rpc_alloc_inflight))
		return VGPU_VM_ISO_NEED_PF_STOP;

	if (READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)
		return VGPU_VM_ISO_PF_STOP_ACTIVE;

	roots_freed = guest_free_all_root_clients(m);
	if (!roots_freed)
		return VGPU_VM_ISO_NEED_PF_STOP;

	mutex_lock(&m->chan_lock);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		struct vgpu_guest_chan *ch = &m->chans[ci];
		unsigned long pflags;

		if (!ch->active)
			continue;
		mdev_detach_ce_pre_overlays_chan(m, ci, ch->submit.incarnation);
		(void)vgpu_chan_submit_deactivate(&ch->submit);
		spin_lock_irqsave(&m->pdb_lock, pflags);
		ch->active = false;
		ch->inst_base = 0;
		spin_unlock_irqrestore(&m->pdb_lock, pflags);
	}
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);
	revoked_ok = mdev_revoke_vm_hw_mappings_locked(m, true);
	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->pt_lock);
	mutex_unlock(&m->chan_lock);

	if (READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)
		return VGPU_VM_ISO_PF_STOP_ACTIVE;
	if (!revoked_ok)
		return VGPU_VM_ISO_NEED_PF_STOP;
	if (vgpu_fault_peek(m->vm_id, m->generation, VGPU_FAULT_PF_STOP_SUPPRESS))
		return VGPU_VM_ISO_NEED_PF_STOP;

	pr_info("vgpu_rs[vm%u]: isolated quarantined VM locally (siblings unaffected) before DMA release\n",
		m->vm_id);
	return VGPU_VM_ISO_ISOLATED;
}

/* Finalize any DMA mappings or pins left behind after a quarantined
 * mdev_quiesce_and_unpin() INSIDE vgpu_vfio_close() while VFIO is still
 * attached (allowing vfio_unpin_pages()) and holds a live THIS_MODULE ref.
 * Attempts VM-local isolation first so healthy siblings survive local VM
 * quarantine, escalating to PF-wide stop only when local isolation is
 * unconfirmed or PF stop is already active (Astra R12 #10 & PR #4 M2). */
static void mdev_finalize_quarantined_close(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pt_node *pt, *pt_tmp;
	struct vgpu_pin_entry *pe, *pe_tmp;
	struct vgpu_meta_pin_entry *me, *me_tmp;
	struct vgpu_run_entry *re, *re_tmp;
	struct vgpu_contig_entry *ce, *ce_tmp;
	struct vgpu_ce_staged_pre *spre, *spre_tmp;
	enum vgpu_vm_iso_result iso_res;
	bool has_residual;
	bool allow_dma_release;
	bool owner_ok = true;
	u64 discharged_pins = 0ULL;

	if (!d)
		return;

	mutex_lock(&m->chan_lock);
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);
	has_residual = !list_empty(&m->pt_list) ||
		       !list_empty(&m->pin_list) ||
		       !list_empty(&m->run_list) ||
		       !list_empty(&m->meta_pin_list) ||
		       !list_empty(&m->contig_list) ||
		       mdev_has_any_shadow_locked(m);
	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->pt_lock);
	mutex_unlock(&m->chan_lock);
	if (!has_residual)
		return;

	iso_res = mdev_isolate_vm_local(m);
	if (iso_res == VGPU_VM_ISO_ISOLATED) {
		allow_dma_release = true;
		vgpu_fault_note_iso_outcome(m->vm_id, true, false, false);
	} else {
		bool suppressed = false;
		allow_dma_release = mdev_wait_or_run_pf_stop(d);
		if (allow_dma_release &&
		    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_PF_STOP_SUPPRESS)) {
			/* Real PF emergency stop ALREADY executed on hardware; suppress its
			 * confirmation to test persistent quarantine retention + VFIO pin discharge. */
			allow_dma_release = false;
			suppressed = true;
		}
		vgpu_fault_note_iso_outcome(m->vm_id, false, true, suppressed);
		if (!allow_dma_release) {
			owner_ok = mdev_quarantine_ensure_owner(d);
			WARN_ON_ONCE(!owner_ok);
		}
	}

	mutex_lock(&m->chan_lock);
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);

	/* Final PF-stop recheck: if another sibling initiated PF stop between
	 * VM-local isolation and lock acquisition, synchronize with PF stop! */
	if (allow_dma_release && iso_res == VGPU_VM_ISO_ISOLATED &&
	    (READ_ONCE(d->pf_fatal_reset) ||
	     READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)) {
		mutex_unlock(&m->pin_lock);
		mutex_unlock(&m->pt_lock);
		mutex_unlock(&m->chan_lock);
		allow_dma_release = mdev_wait_or_run_pf_stop(d);
		if (!allow_dma_release) {
			owner_ok = mdev_quarantine_ensure_owner(d);
			WARN_ON_ONCE(!owner_ok);
		}
		mutex_lock(&m->chan_lock);
		mutex_lock(&m->pt_lock);
		mutex_lock(&m->pin_lock);
	}

	list_for_each_entry_safe(pt, pt_tmp, &m->pt_list, lnode) {
		hlist_del(&pt->hnode);
		list_del(&pt->lnode);
		pt->meta_pin = NULL;
		if (allow_dma_release) {
			if (pt->cpu)
				dma_free_coherent(&d->pdev->dev, 4096, pt->cpu, pt->dma);
			kfree(pt->gcopy);
			kfree(pt);
		} else if (owner_ok) {
			mdev_quarantine_pt_entry(pt);
		}
	}
	list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
		list_del(&spre->lnode);
		kfree(spre->old_data);
		kfree(spre->data);
		kfree(spre);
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
	atomic_inc(&m->va_tlb_gen);
	atomic_inc(&m->bar_tlb_gen);
	atomic_set(&m->pt_vram_dirty, 1);

	list_for_each_entry_safe(pe, pe_tmp, &m->pin_list, lnode) {
		hlist_del(&pe->hnode);
		list_del(&pe->lnode);
		if (allow_dma_release) {
			dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
			mdev_release_drv_dma_pin(pe->page);
			vfio_unpin_pages(&m->vdev, pe->iova, 1);
			kfree(pe);
		} else {
			vfio_unpin_pages(&m->vdev, pe->iova, 1);
			discharged_pins++;
			if (owner_ok)
				mdev_quarantine_pin_entry(pe);
		}
		if (m->pin_count > 0)
			m->pin_count--;
	}
	m->pin_count = 0;

	list_for_each_entry_safe(re, re_tmp, &m->run_list, lnode) {
		u32 off = 0;
		hlist_del(&re->hnode);
		list_del(&re->lnode);
		if (allow_dma_release) {
			dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
			sg_free_table(&re->sgt);
			if (re->pages && re->npages > 0u)
				unpin_user_pages(re->pages, re->npages);
			while (off < re->npages) {
				u32 step = min_t(u32, re->npages - off, 512u);
				vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
				discharged_pins += step;
				off += step;
			}
			kfree(re->pages);
			kfree(re);
		} else {
			while (off < re->npages) {
				u32 step = min_t(u32, re->npages - off, 512u);
				vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
				discharged_pins += step;
				off += step;
			}
			if (owner_ok)
				mdev_quarantine_run_entry(re);
		}
		if (m->run_count > 0)
			m->run_count--;
	}
	m->run_count = 0;

	list_for_each_entry_safe(ce, ce_tmp, &m->contig_list, lnode) {
		list_del(&ce->lnode);
		if (allow_dma_release) {
			if (ce->cpu)
				dma_free_coherent(&d->pdev->dev, ce->size, ce->cpu, ce->dma);
			kfree(ce);
		} else if (owner_ok) {
			mdev_quarantine_contig_entry(ce);
		}
	}
	m->contig_buf_count = 0;
	/* Metadata pins are pure CPU read-only VFIO pins (zero GPU DMA mapping),
	 * so always discharge them cleanly on close (Astra PR #4 Round-5 #3). */
	list_for_each_entry_safe(me, me_tmp, &m->meta_pin_list, lnode) {
		hlist_del(&me->hnode);
		list_del(&me->lnode);
		vfio_unpin_pages(&m->vdev, me->iova, 1);
		discharged_pins++;
		kfree(me);
	}
	m->meta_pin_count = 0;
	mdev_dispose_all_shadows_locked(m, allow_dma_release, owner_ok);
	if (!allow_dma_release)
		vgpu_fault_note_quarantine_stats(vgpu_ce_shadow_quarantined_bytes(), discharged_pins);

	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->pt_lock);
	mutex_unlock(&m->chan_lock);
}

static void vgpu_vfio_close(struct vfio_device *vdev)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);

	if (atomic_dec_and_test(&m->open_count)) {
		mutex_lock(&m->chan_lock);
		WRITE_ONCE(m->rescan_work_stop, true);
		mutex_unlock(&m->chan_lock);
		cancel_work_sync(&m->shadow_rescan_work);
		if (m->gsp_thread) {
			kthread_stop(m->gsp_thread);
			m->gsp_thread = NULL;
		}
		if (vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_FORCE_QUARANTINE_CLOSE) ||
		    vgpu_fault_peek(m->vm_id, m->generation, VGPU_FAULT_ROOT_FREE_FAIL) ||
		    vgpu_fault_peek(m->vm_id, m->generation, VGPU_FAULT_MMU_FLUSH_FAIL) ||
		    vgpu_fault_peek(m->vm_id, m->generation, VGPU_FAULT_PF_STOP_SUPPRESS)) {
			mutex_lock(&m->chan_lock);
			if (m->rel_fsm)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
			mutex_unlock(&m->chan_lock);
		}
		mdev_quiesce_and_unpin(m, false);
		mdev_finalize_quarantined_close(m);
		mdev_clear_irqs(m);
		WRITE_ONCE(m->queue_linked, false);
		atomic_set(&m->doorbell_seen, 0);
		m->pending_rmargs_gpa = 0;
		kfree(m->q_ptes);
		m->q_ptes = NULL;
		m->q_pte_count = 0;
		{
			u64 db_p50_us = 0, db_p99_us = 0, db_max_us = 0;
			vgpu_db_lat_percentiles_us(&m->prof_db_lat, &db_p50_us, &db_p99_us, &db_max_us);
			pr_info("vgpu_rs[vm%u]: PROF bar1=%lld(%lldms) bar3=%lld(%lldms) pramin=%lld(%lldms) db=%lld(%lldms p50=%lluus p99=%lluus max=%lluus) vas_fast=%lld vas_slow=%lld(%lldms full=%lld) ce=%lld(%lldms) shadow=(bytes=%llu peak_pb_dw=%u peak_gpe=%u stalls=%llu max_ret=%zu) mmu=%lld(%lldms) lg_sys=%lld/%lld\n",
				m->vm_id,
				atomic64_read(&m->prof_bar1_ops), atomic64_read(&m->prof_bar1_ns) / 1000000LL,
				atomic64_read(&m->prof_bar3_ops), atomic64_read(&m->prof_bar3_ns) / 1000000LL,
				atomic64_read(&m->prof_pramin_ops), atomic64_read(&m->prof_pramin_ns) / 1000000LL,
				atomic64_read(&m->prof_db_ops), atomic64_read(&m->prof_db_ns) / 1000000LL,
				db_p50_us, db_p99_us, db_max_us,
				atomic64_read(&m->prof_vas_fast),
				atomic64_read(&m->prof_vas_slow), atomic64_read(&m->prof_vas_slow_ns) / 1000000LL,
				atomic64_read(&m->prof_full_resync),
				atomic64_read(&m->prof_ce_ops), atomic64_read(&m->prof_ce_ns) / 1000000LL,
				m->prof_shadow_copied_bytes, m->prof_shadow_peak_pb_dw,
				m->prof_shadow_peak_gpe, m->prof_shadow_stalls,
				m->prof_shadow_max_retained_bytes,
				atomic64_read(&m->prof_mmu_ops), atomic64_read(&m->prof_mmu_ns) / 1000000LL,
				atomic64_read(&m->prof_large_sys_ok), atomic64_read(&m->prof_large_sys_fallback));
		}
		pr_info("vgpu_rs[vm%u]: VFIO close cleanly completed\n", m->vm_id);
	}
}

/* Discover guest BAR1 PD3E (PD2 -> PD1 -> PD0 with 256 MiB BAR1 signature:
 * PD0[0].big = valid PT_BIG, PD0[127].small = valid PT_SMALL) when GSP-client
 * OpenRM sets up BAR1 without sending RPC_FN_UPDATE_BAR_PDE(type=0).
 * Slow reads run unlocked; candidate is installed under bar_root_lock ONLY IF
 * bar_root_epoch is unchanged and BAR1 is neither populated nor revoked (Astra R9 #3). */
static u64 mdev_ensure_bar1_pd3e(struct vgpu_rs_mdev *m)
{
	unsigned long rflags;
	u64 pd3e, b2, cand = 0;
	u32 snap_epoch;
	bool revoked;
	u64 b2_pd2 = 0, b2_pd1 = 0, b2_pd0 = 0, b2_pt = 0;
	u64 e = 0, dual[2] = { 0, 0 }, pa = 0;
	u32 j;

	spin_lock_irqsave(&m->bar_root_lock, rflags);
	pd3e = m->bar1_pd3e;
	b2 = m->bar2_pd3e;
	revoked = m->bar1_revoked;
	snap_epoch = m->bar_root_epoch;
	spin_unlock_irqrestore(&m->bar_root_lock, rflags);

	if (pd3e || revoked)
		return pd3e;
	/* 1. Direct read from guest bar1PdeBase (slice.size - 2 MiB) reported in GET_GSP_STATIC_INFO! */
	if (m->slice.size > 0x200000ULL) {
		u64 b1_base = m->slice.size - 0x200000ULL;
		u64 tmp_cand = 0;
		if (!mdev_guest_mem_rw(m, b1_base, false, &tmp_cand, 8, false) &&
		    vgpu_gmmu_decode_pde_v1(tmp_cand, 0u, &pa) >= 2u) {
			cand = tmp_cand;
		}
	}
	if (!cand && b2 && vgpu_gmmu_decode_pde_v1(b2, 0u, &b2_pd2) == 2u &&
	    !mdev_guest_mem_rw(m, b2_pd2, false, &e, 8, false) &&
	    vgpu_gmmu_decode_pde_v1(e, 0u, &b2_pd1) == 2u &&
	    !mdev_guest_mem_rw(m, b2_pd1, false, &e, 8, false) &&
	    vgpu_gmmu_decode_pde_v1(e, 0u, &b2_pd0) == 2u &&
	    !mdev_guest_mem_rw(m, b2_pd0, false, dual, 16, false) &&
	    vgpu_gmmu_decode_pde_v1(dual[1], 0u, &b2_pt) == 2u) {
		for (j = 0; j < 256u; j++) {
			u64 pte = 0, cand_pd2, e1 = 0, pd1 = 0, e0 = 0, pd0 = 0, tmp = 0;
			u64 pd0_0[2] = { 0, 0 }, pd0_last[2] = { 0, 0 };
			u64 last_idx = 127ULL;
			if (mdev_guest_mem_rw(m, b2_pt + (u64)j * 8ULL, false, &pte, 8, false))
				continue;
			if (!(pte & 1ULL) || ((pte >> 1) & 3ULL) != 0ULL)
				continue;
			cand_pd2 = ((pte >> 8) & 0x01ffffffULL) << 12;
			if (cand_pd2 == b2_pd2)
				continue;
			if (mdev_guest_mem_rw(m, cand_pd2, false, &e1, 8, false) ||
			    vgpu_gmmu_decode_pde_v1(e1, 0u, &pd1) != 2u || pd1 == b2_pd1)
				continue;
			if (mdev_guest_mem_rw(m, pd1, false, &e0, 8, false) ||
			    vgpu_gmmu_decode_pde_v1(e0, 0u, &pd0) != 2u || !pd0 || pd0 == b2_pd0)
				continue;
			if (mdev_guest_mem_rw(m, pd0, false, pd0_0, 16, false))
				continue;
			if (mdev_guest_mem_rw(m, pd0 + last_idx * 16ULL, false, pd0_last, 16, false))
				continue;
			if (vgpu_gmmu_decode_pde_v1(pd0_0[0], 1u, &tmp) == 2u &&
			    vgpu_gmmu_decode_pde_v1(pd0_last[1], 0u, &tmp) == 2u) {
				cand = ((cand_pd2 >> 4) & 0x0000000fffffff00ULL) | 0x2ULL;
				break;
			}
		}
	}
	if (!cand)
		return 0;

	spin_lock_irqsave(&m->bar_root_lock, rflags);
	if (m->bar_root_epoch == snap_epoch && !m->bar1_revoked && m->bar1_pd3e == 0ULL) {
		m->bar1_pd3e = cand;
		m->bar_root_epoch++;
		atomic_inc(&m->bar_tlb_gen);
		pd3e = cand;
		spin_unlock_irqrestore(&m->bar_root_lock, rflags);
		pr_info("vgpu_rs[vm%u]: latched BAR1 pd3e=0x%llx (epoch=%u)\n",
			m->vm_id, cand, snap_epoch + 1u);
		return pd3e;
	}
	pd3e = m->bar1_pd3e;
	spin_unlock_irqrestore(&m->bar_root_lock, rflags);
	return pd3e;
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

static bool mdev_revoke_bar1_hw_locked(struct vgpu_rs_mdev *m,
				       const struct vgpu_bar1_slot *bslot)
{
	struct vgpu_rs_dev *d = m->parent;
	unsigned long bflags;
	bool wr_ok, flush_ok;

	memset(m->bar1_pd0_cache, 0, (size_t)bslot->pd0_bytes);
	memset(m->bar1_pt_hash, 0, (size_t)bslot->pd0_bytes);
	wr_ok = (vgpu_rs_phys_vram_rw(d, bslot->pd0_pa, m->bar1_pd0_cache,
				      (size_t)bslot->pd0_bytes, true) == 0);
	bitmap_zero(m->bar1_4k_bloom, 65536);
	m->bar1_2m_cnt = 0;
	m->bar1_has_mapped_vram = false;
	flush_ok = (wr_ok && mdev_flush_phys_mmu(d) == 0);
	spin_lock_irqsave(&m->bar1_sync_lock, bflags);
	(void)vgpu_bar1_sync_mark_revoked(&m->bar1_sync, flush_ok ? 1u : 0u);
	spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
	if (!flush_ok)
		m->teardown_quarantined = true;
	return flush_ok;
}

static bool mdev_revoke_bar1_hw(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_bar1_slot bslot;
	bool ok;

	if (!mdev_bar1_slot_info(d, m->bar1_slot, &bslot))
		return true;
	mutex_lock(&m->pt_lock);
	ok = mdev_revoke_bar1_hw_locked(m, &bslot);
	mutex_unlock(&m->pt_lock);
	return ok;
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
			if ((node->level & 0x7fu) <= 2u)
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

struct mdev_bar1_cb_ctx {
	struct vgpu_rs_mdev *m;
	unsigned long *new_4k_bloom;
	u32 new_2m_cnt;
};

static int32_t mdev_bar1_read_guest_cb(void *ctx, uint64_t pa, uint32_t is_sys,
				       uint8_t *dst, size_t len)
{
	struct mdev_bar1_cb_ctx *c = (struct mdev_bar1_cb_ctx *)ctx;
	return mdev_guest_mem_rw(c->m, pa, is_sys != 0u, dst, len, false);
}

static int32_t mdev_bar1_write_vram_cb(void *ctx, uint64_t vram_pa,
				       const uint8_t *src, size_t len)
{
	struct mdev_bar1_cb_ctx *c = (struct mdev_bar1_cb_ctx *)ctx;
	return vgpu_rs_phys_vram_rw(c->m->parent, vram_pa, (void *)src, len, true);
}

static void mdev_bar1_note_pt_bloom_cb(void *ctx, uint64_t pa)
{
	struct mdev_bar1_cb_ctx *c = (struct mdev_bar1_cb_ctx *)ctx;
	set_bit((unsigned long)((pa >> 12) & 0xffffULL), c->m->pt_page_bloom);
	set_bit((unsigned long)((pa >> 12) & 0xffffULL), c->m->bar1_pt_bloom);
}

static void mdev_bar1_note_4k_cb(void *ctx, uint64_t gpa)
{
	struct mdev_bar1_cb_ctx *c = (struct mdev_bar1_cb_ctx *)ctx;
	set_bit((unsigned long)((gpa >> 12) & 0xffffULL), c->new_4k_bloom);
}

static void mdev_bar1_note_2m_cb(void *ctx, uint64_t gpa)
{
	struct mdev_bar1_cb_ctx *c = (struct mdev_bar1_cb_ctx *)ctx;
	if (c->new_2m_cnt < ARRAY_SIZE(c->m->bar1_new_2m_pa))
		c->m->bar1_new_2m_pa[c->new_2m_cnt++] = gpa;
}

static int mdev_sync_bar1_hw(struct vgpu_rs_mdev *m)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_bar1_slot bslot;
	struct vgpu_bar1_mirror_stats mstats;
	struct mdev_bar1_cb_ctx cb_ctx;
	struct vgpu_bar1_mirror_ops mops;
	u64 pd3e, pd2_pa = 0, e1 = 0, pd1_pa = 0, e0 = 0, pd0_pa = 0;
	u32 tag2, tag1, tag0, inst_cnt;
	bool pd0_sys;
	u64 *g_pd0 = NULL;
	unsigned long *new_4k_bloom = NULL;
	uint64_t target_gen = 0;
	unsigned long bflags;
	bool was_synced;

	if (!mdev_bar1_slot_info(d, m->bar1_slot, &bslot) || !m->bar1_scratch ||
	    READ_ONCE(m->bar1_revoked) || atomic_read(&m->open_count) <= 0)
		return 0;

	/* Snapshot dirty_gen BEFORE walking guest BAR1 PTs so concurrent writes advance
	 * dirty_gen past target_gen, while failed alloc/PD0-read/flush never clear dirty! */
	spin_lock_irqsave(&m->bar1_sync_lock, bflags);
	(void)vgpu_bar1_sync_begin(&m->bar1_sync, &target_gen);
	was_synced = (m->bar1_sync.synced != 0u);
	spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);

	pd3e = mdev_ensure_bar1_pd3e(m);
	tag2 = pd3e ? vgpu_gmmu_decode_pde_v1(pd3e, 0u, &pd2_pa) : 0u;
	if (tag2 < 2u) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	if (tag2 == 2u)
		set_bit((unsigned long)((pd2_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (mdev_guest_mem_rw(m, pd2_pa, tag2 == 3u, &e1, 8, false)) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	tag1 = vgpu_gmmu_decode_pde_v1(e1, 0u, &pd1_pa);
	if (tag1 < 2u) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	if (tag1 == 2u)
		set_bit((unsigned long)((pd1_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (mdev_guest_mem_rw(m, pd1_pa, tag1 == 3u, &e0, 8, false)) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	tag0 = vgpu_gmmu_decode_pde_v1(e0, 0u, &pd0_pa);
	if (tag0 < 2u) {
		if (was_synced)
			mdev_revoke_bar1_hw(m);
		return 0;
	}
	pd0_sys = (tag0 == 3u);

	g_pd0 = kmalloc((size_t)bslot.pd0_bytes, GFP_KERNEL);
	new_4k_bloom = bitmap_zalloc(65536, GFP_KERNEL);
	if (!g_pd0 || !new_4k_bloom) {
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_finish(&m->bar1_sync, target_gen, 0u, 0u, 1u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		kfree(g_pd0);
		bitmap_free(new_4k_bloom);
		return -ENOMEM;
	}

	mutex_lock(&m->pt_lock);
	if (READ_ONCE(m->bar1_revoked) || atomic_read(&m->open_count) <= 0) {
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_finish(&m->bar1_sync, target_gen, 1u, 0u, 1u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		mutex_unlock(&m->pt_lock);
		kfree(g_pd0);
		bitmap_free(new_4k_bloom);
		return 0;
	}
	if (!mdev_slice_lease_valid(m)) {
		mdev_revoke_bar1_hw_locked(m, &bslot);
		mutex_unlock(&m->pt_lock);
		kfree(g_pd0);
		bitmap_free(new_4k_bloom);
		return -ESTALE;
	}
	if (mdev_guest_mem_rw(m, pd0_pa, pd0_sys, g_pd0, (size_t)bslot.pd0_bytes, false)) {
		/* Revoke any installed hardware BAR1 root before returning error,
		 * keeping retryable sync dirty if revoke+flush succeeds (Astra R2 #6). */
		mdev_revoke_bar1_hw_locked(m, &bslot);
		mutex_unlock(&m->pt_lock);
		kfree(g_pd0);
		bitmap_free(new_4k_bloom);
		return -EIO;
	}

	if (tag2 == 2u)
		set_bit((unsigned long)((pd2_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (tag1 == 2u)
		set_bit((unsigned long)((pd1_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	if (!pd0_sys) {
		set_bit((unsigned long)((pd0_pa >> 12) & 0xffffULL), m->pt_page_bloom);
		set_bit((unsigned long)((pd0_pa >> 12) & 0xffffULL), m->bar1_pt_bloom);
	}

	cb_ctx.m = m;
	cb_ctx.new_4k_bloom = new_4k_bloom;
	cb_ctx.new_2m_cnt = 0u;
	mops.ctx = &cb_ctx;
	mops.read_guest = mdev_bar1_read_guest_cb;
	mops.write_vram = mdev_bar1_write_vram_cb;
	mops.note_pt_bloom = mdev_bar1_note_pt_bloom_cb;
	mops.note_mapped_4k = mdev_bar1_note_4k_cb;
	mops.note_mapped_2m = mdev_bar1_note_2m_cb;
	memset(&mstats, 0, sizeof(mstats));
	inst_cnt = mdev_snapshot_inst_bases(m, m->inst_snap, ARRAY_SIZE(m->inst_snap));
	{
		int32_t m_rc = vgpu_bar1_mirror_pd0_v1(&mops, m->slice.base, m->slice.size,
						       g_pd0, bslot.pd0_slots,
						       bslot.pt_small_pa, bslot.pt_big_pa,
						       bslot.pt_big_stride,
						       m->inst_snap, inst_cnt,
						       m->bar1_pd0_cache, m->bar1_pt_hash,
						       m->bar1_scratch, &mstats);
		if (m_rc != VGPU_OK) {
			/* Revoke any previously installed hardware root rather than
			 * leaving stale mappings behind or falsely quarantining (Astra R2 #6). */
			mdev_revoke_bar1_hw_locked(m, &bslot);
			mutex_unlock(&m->pt_lock);
			kfree(g_pd0);
			bitmap_free(new_4k_bloom);
			return -EIO;
		}
	}

	if (mstats.changed) {
		mdev_mark_bar1_mapped_pts_dirty_locked(m);
		bitmap_copy(m->bar1_4k_bloom, new_4k_bloom, 65536);
		memcpy(m->bar1_2m_pa, m->bar1_new_2m_pa, cb_ctx.new_2m_cnt * sizeof(u64));
		m->bar1_2m_cnt = cb_ctx.new_2m_cnt;
		m->bar1_has_mapped_vram = (mstats.has_mapped_vram != 0u);
	}

	{
		bool flush_ok = true;
		bool now_synced = mdev_bar1_is_synced(m);

		if (mstats.changed || !now_synced) {
			if (vgpu_rs_phys_vram_rw(d, bslot.pd0_pa, m->bar1_pd0_cache,
						 (size_t)bslot.pd0_bytes, true) != 0 ||
			    mdev_flush_phys_mmu(d) != 0) {
				flush_ok = false;
				m->teardown_quarantined = true;
			}
			if (flush_ok && (!now_synced || mstats.vid_cnt > 0 || mstats.sys_cnt > 0)) {
				static u32 b1_dbg = 0;
				if (!now_synced || b1_dbg++ < 15u)
					pr_info("vgpu_rs[vm%u]: synced hw BAR1 slot=%u [0x%llx..+%lluM) VRAM-PT (vid=%u sys_skip=%u pd0[0]=%llx/%llx pd0[1]=%llx/%llx)\n",
						m->vm_id, m->bar1_slot, m->bar1_hw_off,
						bslot.mmap_size >> 20, mstats.vid_cnt, mstats.sys_cnt,
						m->bar1_pd0_cache[0], m->bar1_pd0_cache[1],
						m->bar1_pd0_cache[2], m->bar1_pd0_cache[3]);
			}
		}
		spin_lock_irqsave(&m->bar1_sync_lock, bflags);
		(void)vgpu_bar1_sync_finish(&m->bar1_sync, target_gen, 1u, 1u,
					    flush_ok ? 1u : 0u);
		spin_unlock_irqrestore(&m->bar1_sync_lock, bflags);
		mutex_unlock(&m->pt_lock);
		kfree(g_pd0);
		bitmap_free(new_4k_bloom);
		/* Propagate BAR1 VRAM write / MMU flush failure (never return 0, Astra R2 #6). */
		return flush_ok ? 0 : -EIO;
	}
}

/* Translate a BAR1 or BAR3 (BAR2) guest MMIO read/write through its GMMU v2
 * page table, selecting flat mode vs page-table walk from one atomic bar_root_lock
 * state snapshot (Astra #21 & R8/R9 #3). */
static void mdev_bar_aperture_rw(struct vgpu_rs_mdev *m, bool is_bar1, u64 off,
				 void *buf, size_t count, bool write,
				 atomic64_t *ops_cnt, atomic64_t *ns_cnt)
{
	size_t done = 0;
	u64 t0 = ktime_get_ns();

	if (is_bar1)
		(void)mdev_ensure_bar1_pd3e(m);

	while (done < count) {
		u64 cur = off + done;
		size_t chunk = min_t(size_t, count - done, 0x1000u - (size_t)(cur & 0xfffu));
		u32 attempt;

		for (attempt = 0; attempt < 4u; attempt++) {
			unsigned long rflags;
			u64 root_pd3e;
			u32 gen, snap_epoch;
			bool revoked, gen_changed = false, epoch_same;
			u64 pa = 0;
			bool is_sys = false;
			int wrc;

			spin_lock_irqsave(&m->bar_root_lock, rflags);
			gen = (u32)atomic_read(&m->bar_tlb_gen);
			snap_epoch = m->bar_root_epoch;
			root_pd3e = is_bar1 ? m->bar1_pd3e : m->bar2_pd3e;
			revoked = m->bar1_revoked;
			spin_unlock_irqrestore(&m->bar_root_lock, rflags);

			if (!root_pd3e) {
				if (is_bar1 && !revoked)
					mdev_guest_mem_rw(m, cur, false, (u8 *)buf + done, chunk, write);
				break;
			}
			wrc = mdev_gmmu_v2_walk_once(m, root_pd3e, cur, true, gen,
						     &pa, &is_sys, &gen_changed);
			if (gen_changed)
				continue;
			spin_lock_irqsave(&m->bar_root_lock, rflags);
			epoch_same = (m->bar_root_epoch == snap_epoch);
			spin_unlock_irqrestore(&m->bar_root_lock, rflags);
			if (!epoch_same)
				continue;
			if (wrc == 0)
				mdev_guest_mem_rw(m, pa, is_sys, (u8 *)buf + done, chunk, write);
			break;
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
		if (off + count > max_sz || count > sizeof(tmp))
			return -EINVAL;
		memset(tmp, 0, count);
		mdev_bar_aperture_rw(m, is_bar1, off, tmp, count, false,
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
		if (off + count > max_sz || count > sizeof(tmp))
			return -EINVAL;
		if (copy_from_user(tmp, buf, count))
			return -EFAULT;
		mdev_bar_aperture_rw(m, is_bar1, off, tmp, count, true,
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
		/* Complete reset synchronously with timeout exceeding the 5 s quiesce
		 * drain window, and always prioritize quarantined -EIO over -ETIMEDOUT
		 * (Astra #13, R3 #4, R6 #4). */
		{
			bool timed_out = false;
			bool reset_ok;

			if (m->gsp_thread) {
				if (!wait_for_completion_timeout(&m->reset_done, msecs_to_jiffies(7000)))
					timed_out = true;
			}
			mutex_lock(&m->chan_lock);
			reset_ok = !m->teardown_quarantined &&
				   (!m->rel_fsm || vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_ACTIVE);
			mutex_unlock(&m->chan_lock);
			if (!reset_ok)
				return -EIO;
			return timed_out ? -ETIMEDOUT : 0;
		}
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

/* Coordinated single-leader PF-wide stop & hardware PCIe reset protocol (Astra R10 #10 & #11):
 * - Under d->pf_stop_lock, exactly ONE caller transitions RUNNING -> IN_PROGRESS
 *   and performs sibling quarantine, referenced-sibling drain (with d->mdev_lock
 *   released BEFORE waiting, including the caller's own active_doorbells), and
 *   vgpu_rs_pf_emergency_stop_and_reset(d, all_drained).
 * - Every concurrent sibling caller waits outside per-mdev locks on d->pf_stop_done
 *   and observes the exact same VGPU_PF_STOP_CONFIRMED vs VGPU_PF_STOP_FAILED result.
 * - Must be called with NO per-mdev locks held. */
static bool mdev_wait_or_run_pf_stop(struct vgpu_rs_dev *d)
{
	unsigned long flags;
	bool is_leader = false;

	if (!d)
		return false;

	spin_lock_irqsave(&d->pf_stop_lock, flags);
	if (d->pf_stop_state == VGPU_PF_STOP_CONFIRMED) {
		spin_unlock_irqrestore(&d->pf_stop_lock, flags);
		return true;
	}
	if (d->pf_stop_state == VGPU_PF_STOP_FAILED) {
		spin_unlock_irqrestore(&d->pf_stop_lock, flags);
		return false;
	}
	if (d->pf_stop_state == VGPU_PF_STOP_RUNNING) {
		d->pf_stop_state = VGPU_PF_STOP_IN_PROGRESS;
		WRITE_ONCE(d->pf_fatal_reset, true);
		is_leader = true;
	}
	spin_unlock_irqrestore(&d->pf_stop_lock, flags);

	if (!is_leader) {
		wait_for_completion(&d->pf_stop_done);
		return READ_ONCE(d->pf_stop_state) == VGPU_PF_STOP_CONFIRMED;
	}

	{
		struct vgpu_rs_mdev *snap[VGPU_MDEV_MAX_VMS];
		struct vgpu_rs_mdev *sib;
		u32 cnt = 0, i;
		bool all_drained = true;

		/* Snapshot driver-owned drain-reader refs under d->mdev_lock, quarantine
		 * every mdev, and release d->mdev_lock BEFORE waiting on doorbell_wq so
		 * removal waits for drain_readers == 0 outside d->mdev_lock (Astra R11 #10). */
		mutex_lock(&d->mdev_lock);
		list_for_each_entry(sib, &d->mdev_list, list) {
			mutex_lock(&sib->chan_lock);
			if (sib->rel_fsm)
				(void)vgpu_release_step(sib->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			sib->teardown_quarantined = true;
			mutex_unlock(&sib->chan_lock);
			if (cnt < ARRAY_SIZE(snap)) {
				atomic_inc(&sib->drain_readers);
				snap[cnt++] = sib;
			} else {
				all_drained = false;
			}
		}
		mutex_unlock(&d->mdev_lock);

		for (i = 0; i < cnt; i++) {
			if (wait_event_timeout(snap[i]->doorbell_wq,
					       READ_ONCE(snap[i]->active_doorbells) == 0u,
					       msecs_to_jiffies(5000)) == 0) {
				if (READ_ONCE(snap[i]->active_doorbells) != 0u)
					all_drained = false;
			}
			/* Decrement is the reader's LAST access to snap[i]; wake the
			 * PF-owned d->drain_readers_wq so remove cannot free snap[i]
			 * underneath wake_up_all() (Astra R12 #10). */
			if (atomic_dec_and_test(&snap[i]->drain_readers))
				wake_up_all(&d->drain_readers_wq);
		}
		return vgpu_rs_pf_emergency_stop_and_reset(d, all_drained);
	}
}

static void vgpu_vfio_dma_unmap(struct vfio_device *vdev, u64 iova, u64 length)
{
	struct vgpu_rs_mdev *m = container_of(vdev, struct vgpu_rs_mdev, vdev);
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_pin_entry *pe, *pe_tmp;
	struct vgpu_meta_pin_entry *me, *me_tmp;
	struct vgpu_run_entry *re, *re_tmp;
	u64 end, rel_lo, rel_hi;
	u64 alloc_wait_tx = 0ULL;
	bool has_overlap = false;
	bool need_vm_escalate = false;
	bool need_pf_halt = false;

	if (!length || iova + length < iova)
		return;
	end = iova + length;
	rel_lo = iova;
	rel_hi = end;

	/* Hold chan_lock -> pt_lock -> pin_lock across overlap check, physical-CE
	 * drain, revocation, physical MMU flush, and DMA unmap/unpin so neither
	 * mdev_sync_all_vas nor an in-flight physical CE DMA can access unpinned
	 * pages (Astra T3 #9, #10).
	 *
	 * VFIO type1 + Linux DMA API dual contract (Astra R8/R9 #10):
	 *   1. Mark [rel_lo .. rel_hi) invalidating under pin_lock BEFORE admitting
	 *      new pins and cancel any overlapping unsubmitted ALLOC.
	 *   2. Wait ONLY for an OVERLAPPING submitted ALLOC tx_id (> 30 s transport
	 *      window) after dropping driver locks (zero VFIO deadlock).
	 *   3. Stop overlapping channels via PREEMPT+FREE; if per-channel stop or
	 *      untracked ALLOC cleanup fails, escalate to quarantined VM root teardown.
	 *   4. If VM root teardown OR BAR1 write OR GPU MMU flush fails, escalate to
	 *      coordinated PF-wide sibling quarantine + PCIe Bus Master Disable +
	 *      PCI_EXP_DEVSTA_TRPND drain + PCIe function reset so physical DMA is
	 *      positively stopped BEFORE dma_unmap_* and vfio_unpin_pages! */
	mutex_lock(&m->chan_lock);
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);
	list_for_each_entry(pe, &m->pin_list, lnode) {
		if (pe->iova >= iova && pe->iova < end) {
			u64 p_end = pe->iova + PAGE_SIZE;
			has_overlap = true;
			if (pe->iova < rel_lo)
				rel_lo = pe->iova;
			if (p_end > rel_hi)
				rel_hi = p_end;
		}
	}
	list_for_each_entry(re, &m->run_list, lnode) {
		u64 r_end = re->iova + ((u64)re->npages << 12);
		if (re->iova < end && r_end > iova) {
			has_overlap = true;
			if (re->iova < rel_lo)
				rel_lo = re->iova;
			if (r_end > rel_hi)
				rel_hi = r_end;
		}
	}
	/* Also check dedicated read-only SYS PT metadata pins and any guest_sys PT
	 * nodes so removing a SYS-backed upper directory or PT page NEVER takes the
	 * early return (Astra PR #4 Round-3 #2 & Round-5 #2/#3). */
	list_for_each_entry(me, &m->meta_pin_list, lnode) {
		if (me->iova >= iova && me->iova < end) {
			u64 m_end = me->iova + PAGE_SIZE;
			has_overlap = true;
			if (me->iova < rel_lo)
				rel_lo = me->iova;
			if (m_end > rel_hi)
				rel_hi = m_end;
		}
	}
	{
		struct vgpu_pt_node *pt;
		list_for_each_entry(pt, &m->pt_list, lnode) {
			u64 pt_pg = pt->guest_pa & ~0xfffULL;
			if (pt->guest_sys && pt_pg >= iova && pt_pg < end) {
				u64 pt_end = pt_pg + PAGE_SIZE;
				has_overlap = true;
				if (pt_pg < rel_lo)
					rel_lo = pt_pg;
				if (pt_end > rel_hi)
					rel_hi = pt_end;
			}
		}
	}
	if (!has_overlap) {
		mutex_unlock(&m->pin_lock);
		mutex_unlock(&m->pt_lock);
		mutex_unlock(&m->chan_lock);
		return;
	}
	m->unmap_inval_lo = rel_lo;
	m->unmap_inval_hi = rel_hi;
	m->unmap_inval_active = true;
	/* Cancel overlapping unsubmitted ALLOC; wait ONLY for an OVERLAPPING submitted
	 * ALLOC transaction ID (disjoint ALLOCs do not block unmap, Astra R9 #10). */
	if (m->rpc_alloc_inflight && mdev_rpc_alloc_overlaps_locked(m, rel_lo, rel_hi)) {
		if (!m->rpc_alloc_submitted)
			m->rpc_alloc_canceled = true;
		else
			alloc_wait_tx = m->rpc_alloc_tx_id;
	}
	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->pt_lock);

	if (alloc_wait_tx != 0ULL) {
		mutex_unlock(&m->chan_lock);
		if (wait_event_timeout(m->alloc_wq,
				       !READ_ONCE(m->rpc_alloc_submitted) ||
				       READ_ONCE(m->rpc_alloc_tx_id) != alloc_wait_tx,
				       msecs_to_jiffies(32000)) == 0)
			need_vm_escalate = true;
		mutex_lock(&m->chan_lock);
	}

	/* Resolve any ambiguously completed ALLOC (transport err / malformed short reply)
	 * whose pins overlap [rel_lo .. rel_hi) via explicit host FREE or VM escalation. */
	{
		bool untracked_ov = false;
		u32 u_hc = 0, u_hp = 0, u_ho = 0;

		mutex_lock(&m->pin_lock);
		if (m->rpc_alloc_untracked) {
			if (m->rpc_alloc_pin_ovf) {
				untracked_ov = true;
			} else {
				u32 uk;
				for (uk = 0; uk < m->rpc_alloc_pin_cnt; uk++) {
					if (mdev_interval_overlaps(m->rpc_alloc_pin_lo[uk],
								   m->rpc_alloc_pin_hi[uk],
								   rel_lo, rel_hi)) {
						untracked_ov = true;
						break;
					}
				}
			}
			u_hc = m->rpc_alloc_host_hc;
			u_hp = m->rpc_alloc_hp;
			u_ho = m->rpc_alloc_ho;
		}
		mutex_unlock(&m->pin_lock);
		if (untracked_ov) {
			if (u_hc && u_ho &&
			    vgpu_rs_host_free_object(d, u_hc, u_hp, u_ho) == 0) {
				mutex_lock(&m->pin_lock);
				m->rpc_alloc_untracked = false;
				mutex_unlock(&m->pin_lock);
			} else {
				need_vm_escalate = true;
			}
		}
	}
	{
		u32 ci;
		bool pending_overlap_ce = false;

		/* Bump dma_unmap_gen and mark in-flight deferred CE tickets canceled
		 * WITHOUT clearing pending_submit_seq so the canceled submitter retains
		 * exclusive channel ownership until its rollback finishes under chan_lock
		 * (Astra R3 #10 & R4 #10). */
		WRITE_ONCE(m->dma_unmap_gen, m->dma_unmap_gen + 1ULL);
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			if (m->chans[ci].pending_submit_seq != 0ULL)
				m->chans[ci].pending_submit_canceled = true;
		}

		{
			u32 unmap_rec_claims = 0u;
			(void)mdev_drain_inflight_ce_pt(m, &unmap_rec_claims);
			if (m->fence_q)
				(void)mdev_retire_completed_fences_locked(m);
			if (unmap_rec_claims > 0u) {
				mutex_unlock(&m->chan_lock);
				mdev_finish_ce_reconcile(m, unmap_rec_claims);
				mutex_lock(&m->chan_lock);
			}
		}

		/* Scope unretired-CE escalation strictly to channels whose tracked
		 * physical-SYS DMA pins or sysmem control buffers overlap [rel_lo..rel_hi). */
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			if (m->chans[ci].active && m->chans[ci].ce_dirty_state != 0u &&
			    mdev_chan_overlaps_unmap(&m->chans[ci], rel_lo, rel_hi)) {
				pending_overlap_ce = true;
				break;
			}
		}
		if (!pending_overlap_ce && m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) {
			u32 fi, cap = vgpu_fence_queue_capacity();
			for (fi = 0; fi < cap; fi++) {
				struct vgpu_pending_fence pf;
				if (vgpu_fence_queue_get(m->fence_q, fi, &pf) == 1 &&
				    pf.chan_idx < ARRAY_SIZE(m->chans) &&
				    mdev_chan_overlaps_unmap(&m->chans[pf.chan_idx], rel_lo, rel_hi)) {
					pending_overlap_ce = true;
					break;
				}
			}
		}
		if (pending_overlap_ce) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: dma_unmap [0x%llx..0x%llx) has unretired overlapping CE fences — escalating to VM root teardown\n",
					    m->vm_id, rel_lo, rel_hi);
			need_vm_escalate = true;
		}
		/* Never accept guest-memory GP_GET as proof physical DMA finished:
		 * require host-owned GSP-RM synchronous TSG preemption + permanent free
		 * for EVERY active channel (CE or non-CE) referencing [rel_lo..rel_hi),
		 * else escalate to VM-wide root teardown + quarantine (Astra R2/R4/R6/R8 #10). */
		for (ci = 0; ci < ARRAY_SIZE(m->chans) && !need_vm_escalate && !m->teardown_quarantined; ci++) {
			struct vgpu_guest_chan *ch = &m->chans[ci];
			u32 host_hc = 0, host_cls = 0, ti;
			bool is_tsg = false;
			bool preempt_ok = false;

			if (!ch->active)
				continue;
			if (!mdev_chan_overlaps_unmap(ch, rel_lo, rel_hi))
				continue;
			mutex_lock(&m->map_lock);
			if (m->hmap &&
			    vgpu_handlemap_lookup(m->hmap, m->vm_id, m->generation,
						  ch->hc, &host_hc, &host_cls) != VGPU_OK)
				host_hc = 0u;
			mutex_unlock(&m->map_lock);
			for (ti = 0; ti < ARRAY_SIZE(m->tsgs); ti++) {
				if (m->tsgs[ti].active && m->tsgs[ti].hc == ch->hc &&
				    m->tsgs[ti].ho == ch->hp) {
					is_tsg = true;
					break;
				}
			}
			if (host_hc && is_tsg) {
				u8 req[32];
				u8 rsp[64];
				u32 rpc_res = 0;
				size_t rsp_len = 0;
				int prc;

				memset(req, 0, sizeof(req));
				put_unaligned_le32(host_hc, req + 0);
				put_unaligned_le32(ch->hp, req + 4);
				put_unaligned_le32(0xa06c0105u, req + 8); /* NVA06C_CTRL_CMD_PREEMPT */
				put_unaligned_le32(0u, req + 12);
				put_unaligned_le32(8u, req + 16);       /* sizeof(NVA06C_CTRL_PREEMPT_PARAMS) = 8 */
				put_unaligned_le32(0u, req + 20);
				req[24] = 1u;                           /* bWait = NV_TRUE */
				req[25] = 1u;                           /* bManualTimeout = NV_TRUE */
				put_unaligned_le32(500000u, req + 28);  /* timeoutUs = 500 ms */
				prc = vgpu_rs_host_raw_rpc(d, RPC_FN_GSP_RM_CONTROL,
							   req, sizeof(req),
							   &rpc_res, rsp, sizeof(rsp), &rsp_len);
				if (prc == VGPU_OK && rpc_res == 0u && rsp_len >= 16u &&
				    get_unaligned_le32(rsp + 12) == 0u) {
					int frc = vgpu_rs_host_free_object(d, host_hc, ch->hp, ch->ho);
					if (frc == 0) {
						unsigned long pflags;
						u64 errn_base = ch->errn_base;
						bool errn_sys = ch->errn_is_sys;
						u32 lost_ho = ch->ho;
						bool rc_notified = false;

						mdev_detach_ce_pre_overlays_chan(m, ci, ch->submit.incarnation);
						mdev_detach_chan_shadow_locked(m, ch, true);
						mutex_lock(&m->map_lock);
						if (ch->guest_token)
							vgpu_tokenmap_remove(m->tmap, m->vm_id, m->generation,
									     ch->guest_token);
						if (ch->work_token)
							vgpu_tokenmap_remove_by_host(m->tmap, ch->work_token);
						mutex_unlock(&m->map_lock);
						(void)vgpu_chan_submit_deactivate(&ch->submit);
						ch->pending_submit_seq = 0ULL;
						ch->pending_submit_canceled = false;
						spin_lock_irqsave(&m->pdb_lock, pflags);
						ch->active = false;
						ch->inst_base = 0;
						spin_unlock_irqrestore(&m->pdb_lock, pflags);
						if (errn_base &&
						    (!errn_sys || !mdev_page_range_overlaps(errn_base, 0x1000ULL, rel_lo, rel_hi))) {
							u8 rc_hdr[14];
							__le16 rc_status = cpu_to_le16(0xffffu);
							int w1, w2;

							memset(rc_hdr, 0, sizeof(rc_hdr));
							put_unaligned_le32(31u, rc_hdr + 8);
							w1 = mdev_guest_mem_rw(m, errn_base, errn_sys,
									       rc_hdr, sizeof(rc_hdr), true);
							wmb();
							w2 = (w1 == 0) ? mdev_guest_mem_rw(m, errn_base + 14ULL, errn_sys,
											   &rc_status, sizeof(rc_status), true) : w1;
							rc_notified = (w1 == 0 && w2 == 0);
							if (!rc_notified)
								pr_warn_ratelimited("vgpu_rs[vm%u]: RC error notifier write failed for ho=0x%x (w1=%d w2=%d)\n",
										    m->vm_id, lost_ho, w1, w2);
						}
						if (m->bar0_model) {
							unsigned long bflags;
							int inj;
							spin_lock_irqsave(&m->bar0_lock, bflags);
							inj = vgpu_guest_bar0_raise_nonstall(m->bar0_model, 0u, 0x1u);
							spin_unlock_irqrestore(&m->bar0_lock, bflags);
							if (inj == 1)
								mdev_inject_irq(m, 0);
						}
						pr_warn("vgpu_rs[vm%u]: dma_unmap [0x%llx..0x%llx) overlapped chan ho=0x%x — preempted and freed (rc_notified=%d)\n",
							m->vm_id, rel_lo, rel_hi, lost_ho, rc_notified ? 1 : 0);
						preempt_ok = true;
					} else {
						pr_warn_ratelimited("vgpu_rs[vm%u]: dma_unmap chan ho=0x%x host free FAILED rc=%d — escalating\n",
								    m->vm_id, ch->ho, frc);
					}
				}
			}
			if (!preempt_ok) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: dma_unmap active chan ho=0x%x unpreempted (tsg=%d) — escalating\n",
						    m->vm_id, ch->ho, is_tsg);
				need_vm_escalate = true;
			}
		}

		/* Hardware-backed VM-level escalation: permanently quarantine the VM
		 * and synchronously FREE all VM root clients in GSP-RM (destroying
		 * every channel/TSG/VAS/ambiguous ALLOC object in hardware) BEFORE
		 * revoking IOMMU DMA mappings and returning VFIO pins (Astra R8 #10). */
		if (need_vm_escalate || m->teardown_quarantined) {
			bool roots_freed;

			if (m->rel_fsm)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
			mutex_unlock(&m->chan_lock);
			roots_freed = guest_free_all_root_clients(m);
			mutex_lock(&m->chan_lock);
			if (roots_freed) {
				mutex_lock(&m->pin_lock);
				m->rpc_alloc_untracked = false;
				mutex_unlock(&m->pin_lock);
			} else {
				/* VM root teardown failed: require coordinated PF PCIe stop/reset
				 * before releasing DMA backing (Astra R9 #10). */
				need_pf_halt = true;
			}
			for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
				struct vgpu_guest_chan *ch = &m->chans[ci];
				unsigned long pflags;
				if (!ch->active)
					continue;
				mdev_detach_ce_pre_overlays_chan(m, ci, ch->submit.incarnation);
				(void)vgpu_chan_submit_deactivate(&ch->submit);
				spin_lock_irqsave(&m->pdb_lock, pflags);
				ch->active = false;
				ch->inst_base = 0;
				spin_unlock_irqrestore(&m->pdb_lock, pflags);
			}
			pr_warn("vgpu_rs[vm%u]: dma_unmap escalated to quarantined VM root teardown (roots_freed=%d) before IOMMU revocation & unpin\n",
				m->vm_id, roots_freed ? 1 : 0);
		}
	}
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);

	/* On ordinary partial VFIO unmap, selectively revoke ONLY translations backed
	 * by the unmapped [rel_lo .. rel_hi) release envelope so surviving channels'
	 * in-flight VRAM and unrelated SYSMEM transfers complete uninterrupted
	 * (Astra PR #4 Round-2 #5). On whole-VM escalation/quarantine, wipe everything. */
	if (need_vm_escalate || m->teardown_quarantined) {
		if (!mdev_revoke_vm_hw_mappings_locked(m, true))
			need_pf_halt = true;
	} else {
		if (!mdev_revoke_unmapped_ptes_locked(m, rel_lo, rel_hi))
			need_pf_halt = true;
	}

	/* Catastrophic hardware escalation + concurrent sibling synchronization:
	 * If this unmap requires PF halt OR any sibling has already entered PF stop
	 * (d->pf_fatal_reset), drop per-mdev locks and wait for the single shared PF
	 * stop leader's confirmed vs failed result (Astra R10 #10 & #11). */
	{
		bool pf_involved = need_pf_halt || READ_ONCE(d->pf_fatal_reset);
		bool allow_dma_unmap = true;
		bool owner_ok = true;

		if (pf_involved) {
			bool pf_stop_confirmed;

			mutex_unlock(&m->pin_lock);
			mutex_unlock(&m->pt_lock);
			mutex_unlock(&m->chan_lock);
			pf_stop_confirmed = mdev_wait_or_run_pf_stop(d);
			if (!pf_stop_confirmed) {
				owner_ok = mdev_quarantine_ensure_owner(d);
				WARN_ON_ONCE(!owner_ok);
			}
			mutex_lock(&m->chan_lock);
			mutex_lock(&m->pt_lock);
			mutex_lock(&m->pin_lock);
			allow_dma_unmap = pf_stop_confirmed;
		}

		/* Release VFIO external pins for [iova..end) cleanly in BOTH branches:
		 * - When hardware stop / isolation is CONFIRMED (`allow_dma_unmap == true`):
		 *   revoke IOMMU mappings via dma_unmap_*, release our driver-owned
		 *   FOLL_PIN (`folio_add_pins` acquired at admission), then discharge VFIO.
		 * - When PF PCIe stop/reset FAILED (`allow_dma_unmap == false`):
		 *   SKIP dma_unmap_* and KEEP our driver-owned FOLL_PIN intact (zero fallible
		 *   pin acquisition in the catastrophic callback!), transfer pe/re to the
		 *   module-lifetime quarantine owner (already pinned via
		 *   mdev_quarantine_ensure_owner while VFIO holds THIS_MODULE), and call
		 *   vfio_unpin_pages() to discharge VFIO type1 external-pin accounting
		 *   cleanly while Linux continues treating every folio as DMA-pinned
		 *   (Astra R11/R12 #10). */
		list_for_each_entry_safe(pe, pe_tmp, &m->pin_list, lnode) {
			if (pe->iova >= iova && pe->iova < end) {
				hlist_del(&pe->hnode);
				list_del(&pe->lnode);
				if (allow_dma_unmap) {
					dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
					mdev_release_drv_dma_pin(pe->page);
					vfio_unpin_pages(&m->vdev, pe->iova, 1);
					kfree(pe);
				} else {
					vfio_unpin_pages(&m->vdev, pe->iova, 1);
					if (owner_ok)
						mdev_quarantine_pin_entry(pe);
				}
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
				if (allow_dma_unmap) {
					dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
					sg_free_table(&re->sgt);
					if (re->pages && re->npages > 0u)
						unpin_user_pages(re->pages, re->npages);
					while (off < re->npages) {
						u32 step = min_t(u32, re->npages - off, 512u);
						vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
						off += step;
					}
					kfree(re->pages);
					kfree(re);
				} else {
					while (off < re->npages) {
						u32 step = min_t(u32, re->npages - off, 512u);
						vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
						off += step;
					}
					if (owner_ok)
						mdev_quarantine_run_entry(re);
				}
				if (m->run_count > 0)
					m->run_count--;
			}
		}
		/* Detach & discharge read-only 4 KiB SYS PT metadata pins overlapping
		 * [iova..end) cleanly under chan_lock -> pt_lock -> pin_lock (zero GPU
		 * DMA mapping exists on metadata pins, Astra PR #4 Round-5 #2/#3). */
		{
			struct vgpu_pt_node *pt;
			list_for_each_entry(pt, &m->pt_list, lnode) {
				if (pt->meta_pin &&
				    pt->meta_pin->iova >= iova &&
				    pt->meta_pin->iova < end)
					pt->meta_pin = NULL;
			}
		}
		list_for_each_entry_safe(me, me_tmp, &m->meta_pin_list, lnode) {
			if (me->iova >= iova && me->iova < end) {
				hlist_del(&me->hnode);
				list_del(&me->lnode);
				vfio_unpin_pages(&m->vdev, me->iova, 1);
				kfree(me);
				if (m->meta_pin_count > 0u)
					m->meta_pin_count--;
			}
		}
	}
	m->unmap_inval_active = false;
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

	if (!d || !d->gsp_booted || !d->fbheap ||
	    READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)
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
	spin_lock_init(&m->bar_root_lock);
	mutex_init(&m->chan_lock);
	mutex_init(&m->pin_lock);
	mutex_init(&m->pt_lock);
	mutex_init(&m->map_lock);
	init_completion(&m->reset_done);
	INIT_LIST_HEAD(&m->pin_list);
	INIT_LIST_HEAD(&m->run_list);
	INIT_LIST_HEAD(&m->contig_list);
	INIT_LIST_HEAD(&m->shadow_confirmed_free);
	INIT_LIST_HEAD(&m->shadow_unresolved_free);
	atomic_set(&m->shadow_chan_cnt, 0);
	INIT_LIST_HEAD(&m->pt_list);
	INIT_LIST_HEAD(&m->meta_pin_list);
	INIT_LIST_HEAD(&m->ce_pre_overlays);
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
		for (hi = 0; hi < ARRAY_SIZE(m->meta_pin_ht); hi++)
			INIT_HLIST_HEAD(&m->meta_pin_ht[hi]);
		for (hi = 0; hi < ARRAY_SIZE(m->pt_ht); hi++)
			INIT_HLIST_HEAD(&m->pt_ht[hi]);
	}
	init_waitqueue_head(&m->gsp_wq);
	init_waitqueue_head(&m->doorbell_wq);
	init_waitqueue_head(&m->alloc_wq);
	init_waitqueue_head(&m->reconcile_wq);
	atomic_set(&m->drain_readers, 0);
	atomic_set(&m->open_count, 0);
	atomic_set(&m->gsp_kick, 0);
	atomic_set(&m->reset_pending, 0);

	m->bar0_model = kvzalloc(vgpu_guest_bar0_storage_size(), GFP_KERNEL);
	m->hmap = kvzalloc(vgpu_handlemap_storage_size(), GFP_KERNEL);
	m->tmap = kvzalloc(vgpu_tokenmap_storage_size(), GFP_KERNEL);
	m->rel_fsm = kvzalloc(vgpu_release_storage_size(), GFP_KERNEL);
	m->fence_q = kvzalloc(vgpu_fence_queue_storage_size(), GFP_KERNEL);
	m->bar1_scratch = kvzalloc(vgpu_bar1_scratch_size(), GFP_KERNEL);
	m->vas_scratch = kvzalloc(vgpu_vas_scratch_size(), GFP_KERNEL);
	m->ce_batch_state = kvzalloc(vgpu_ce_batch_size_v1(), GFP_KERNEL);
	m->rpc_req_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_tx_host_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_rsp_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->rpc_frame_buf = kvzalloc(VGPU_RX_BUF_SIZE, GFP_KERNEL);
	m->bar1_slot = VGPU_MDEV_BAR1_MAX_SLOTS_CAP;
	if (!m->bar0_model || !m->hmap || !m->tmap || !m->rel_fsm || !m->fence_q ||
	    !m->bar1_scratch || !m->vas_scratch || !m->ce_batch_state ||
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
	if (READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING) {
		mutex_unlock(&d->mdev_lock);
		rc = -EIO;
		goto err_put;
	}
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

	/* Publish the fully initialized sibling into d->mdev_list BEFORE VFIO
	 * registration, rejecting publication once pf_fatal_reset is latched, so
	 * no VFIO-accessible sibling can ever miss the PF stop snapshot (Astra R11 #10). */
	mutex_lock(&d->mdev_lock);
	if (READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING) {
		mutex_unlock(&d->mdev_lock);
		rc = -EIO;
		goto err_slice;
	}
	list_add_tail(&m->list, &d->mdev_list);
	m->in_mdev_list = true;
	mutex_unlock(&d->mdev_lock);

	rc = vfio_register_emulated_iommu_dev(&m->vdev);
	if (rc) {
		pr_err("vgpu_rs[vm%u]: vfio_register_emulated_iommu_dev FAILED rc=%d\n",
		       m->vm_id, rc);
		mutex_lock(&d->mdev_lock);
		if (m->in_mdev_list) {
			list_del(&m->list);
			m->in_mdev_list = false;
		}
		mutex_unlock(&d->mdev_lock);
		wait_event(d->drain_readers_wq, atomic_read(&m->drain_readers) == 0);
		goto err_slice;
	}
	m->vfio_registered = true;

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
	if (m->in_mdev_list) {
		list_del(&m->list);
		m->in_mdev_list = false;
	}
	mutex_unlock(&d->mdev_lock);
	/* Wait OUTSIDE d->mdev_lock on PF-owned d->drain_readers_wq for any
	 * PF-stop drain leader holding a snapshot reference on m before tearing
	 * down or freeing m (Astra R11/R12 #10). */
	wait_event(d->drain_readers_wq, atomic_read(&m->drain_readers) == 0);

	mutex_lock(&m->chan_lock);
	WRITE_ONCE(m->rescan_work_stop, true);
	mutex_unlock(&m->chan_lock);
	cancel_work_sync(&m->shadow_rescan_work);

	/* Resume cleanly from SysUnpinned (if already closed) or drive Active -> SysUnpinned
	 * if never opened, using the unified checked teardown helper (Astra Round-2 #4). */
	mdev_quiesce_and_unpin(m, false);
	mdev_clear_irqs(m);

	if (m->slice_valid && d->fbheap) {
		u32 first_blk = (u32)(m->slice.base >> 21);
		u32 blk_cnt = (u32)(m->slice.size >> 21);
		struct vgpu_scrub_ticket t;
		uint64_t fence = 0;
		bool scrub_started = false;
		bool quar;
		int zrc = -EIO;

		mutex_lock(&m->chan_lock);
		quar = m->teardown_quarantined ||
		       (m->rel_fsm && vgpu_release_is_quarantined(m->rel_fsm) != 0u);
		mutex_unlock(&m->chan_lock);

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
			if (zrc == 0 &&
			    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_SCRUB_READBACK_FAIL))
				zrc = -EIO;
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
		mutex_lock(&m->chan_lock);
		if (m->rel_fsm) {
			if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_SCRUB,
					      (scrub_started && zrc == 0) ? 1u : 0u) != VGPU_OK)
				m->teardown_quarantined = true;
			if (vgpu_release_is_quarantined(m->rel_fsm) != 0u)
				m->teardown_quarantined = true;
		}
		mutex_unlock(&m->chan_lock);
		m->slice_valid = false;
	}

	/* Only release vm_id and bar1_slot AFTER ReleaseMachine reaches Reusable (Astra Finding #5). */
	mutex_lock(&m->chan_lock);
	{
		bool reusable = !m->teardown_quarantined &&
				(!m->rel_fsm || vgpu_release_is_reusable(m->rel_fsm) == 1u);
		mutex_unlock(&m->chan_lock);
		vgpu_fault_note_vm_reusable(m->vm_id, reusable);
		if (reusable) {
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
	}

	/* Quarantine handoff and VFIO external-pin discharge MUST already have
	 * completed inside vgpu_vfio_close() / vgpu_vfio_dma_unmap() while VFIO
	 * was still open and held THIS_MODULE (Astra R12 #10). */
	mutex_lock(&m->pt_lock);
	WARN_ON_ONCE(!list_empty(&m->pt_list));
	mutex_unlock(&m->pt_lock);
	mutex_lock(&m->pin_lock);
	WARN_ON_ONCE(!list_empty(&m->pin_list) ||
		     !list_empty(&m->run_list) ||
		     !list_empty(&m->meta_pin_list) ||
		     !list_empty(&m->contig_list));
	mutex_unlock(&m->pin_lock);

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
		.owner = THIS_MODULE,
	},
};

#ifdef VGPU_FAULT_TEST
static int mdev_test_reclaim_suppressed_quarantine(void *ctx)
{
	struct vgpu_rs_dev *d = ctx;
	LIST_HEAD(pins);
	LIST_HEAD(runs);
	LIST_HEAD(pts);
	LIST_HEAD(contigs);
	struct vgpu_pin_entry *pe, *pe_tmp;
	struct vgpu_run_entry *re, *re_tmp;
	struct vgpu_pt_node *pt, *pt_tmp;
	struct vgpu_contig_entry *ce, *ce_tmp;
	struct pci_dev *qpdev = NULL;
	bool put_mod = false;
	unsigned long flags;

	if (!d || READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_CONFIRMED)
		return -EBUSY;

	spin_lock_irqsave(&g_dma_quarantine_lock, flags);
	list_splice_init(&g_dma_quarantined_pins, &pins);
	list_splice_init(&g_dma_quarantined_runs, &runs);
	list_splice_init(&g_dma_quarantined_pts, &pts);
	list_splice_init(&g_dma_quarantined_contigs, &contigs);
	qpdev = g_dma_quarantine_pdev;
	g_dma_quarantine_pdev = NULL;
	put_mod = g_dma_quarantine_mod_pinned;
	g_dma_quarantine_mod_pinned = false;
	spin_unlock_irqrestore(&g_dma_quarantine_lock, flags);

	vgpu_ce_shadow_test_reclaim_quarantined();

	list_for_each_entry_safe(pt, pt_tmp, &pts, lnode) {
		list_del(&pt->lnode);
		if (pt->cpu)
			dma_free_coherent(&d->pdev->dev, 4096, pt->cpu, pt->dma);
		kfree(pt->gcopy);
		kfree(pt);
	}
	list_for_each_entry_safe(pe, pe_tmp, &pins, lnode) {
		list_del(&pe->lnode);
		dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
		mdev_release_drv_dma_pin(pe->page);
		kfree(pe);
	}
	list_for_each_entry_safe(re, re_tmp, &runs, lnode) {
		list_del(&re->lnode);
		dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
		sg_free_table(&re->sgt);
		if (re->pages && re->npages > 0u)
			unpin_user_pages(re->pages, re->npages);
		kfree(re->pages);
		kfree(re);
	}
	list_for_each_entry_safe(ce, ce_tmp, &contigs, lnode) {
		list_del(&ce->lnode);
		if (ce->cpu)
			dma_free_coherent(&d->pdev->dev, ce->size, ce->cpu, ce->dma);
		kfree(ce);
	}
	if (qpdev)
		pci_dev_put(qpdev);
	if (put_mod)
		module_put(THIS_MODULE);
	pr_info("vgpu_rs_fault_test: reclaimed confirmed-stopped suppressed quarantine for clean test unload\n");
	return 0;
}
#endif

int vgpu_rs_mdev_init(struct vgpu_rs_dev *d)
{
	int rc;

	/* Fail closed unless a single PF with a validated profile is active (PR #5). */
	if (!d || !d->chip_detected || d->chip.profile_id != VGPU_PROFILE_GA102_RTX3090)
		return -EOPNOTSUPP;
	if (g_mdev_parent_dev != NULL)
		return -EBUSY;

	g_mdev_parent_dev = d;
	mutex_lock(&g_singleton_lock);
	memset(&g_sgl_0afe, 0, sizeof(g_sgl_0afe));
	memset(&g_sgl_0a9f, 0, sizeof(g_sgl_0a9f));
	mutex_unlock(&g_singleton_lock);
	mutex_lock(&g_golden_lock);
	g_golden_ctx_done = false;
	g_golden_quarantined = false;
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
#ifdef VGPU_FAULT_TEST
	vgpu_fault_test_set_reclaim_cb(mdev_test_reclaim_suppressed_quarantine, d);
#endif
	pr_info("vgpu_rs: M6 VFIO-mdev parent registered on %s (types: 1g x20, 2g x10, 4g x5, 8g x2; max %u VMs)\n",
		pci_name(d->pdev), VGPU_MDEV_MAX_VMS);
	return 0;
}

void vgpu_rs_mdev_exit(struct vgpu_rs_dev *d)
{
	if (!d)
		return;
	vgpu_fault_test_set_reclaim_cb(NULL, NULL);
	/* Unregister mdev parent & driver FIRST so all mdev users drain.
	 * Golden DMA disposal is deferred to vgpu_rs_mdev_release_golden() AFTER
	 * run_teardown_if_needed() confirms WPR2_HI==0 & GSP halt (Astra R4 #11). */
	if (d->mdev_parent_registered) {
		mdev_unregister_parent(&d->mdev_parent);
		d->mdev_parent_registered = false;
	}
	if (d->mdev_driver_registered) {
		mdev_unregister_driver(&vgpu_rs_mdev_driver);
		d->mdev_driver_registered = false;
	}
	vgpu_hw_bar1_fini(d);
	g_mdev_parent_dev = NULL;
}

void vgpu_rs_mdev_release_golden(struct vgpu_rs_dev *d, bool hw_stopped_clean)
{
	if (!d)
		return;
	mutex_lock(&g_golden_lock);
	if (hw_stopped_clean) {
		mdev_golden_reset_unlocked(d, true);
		g_golden_ctx_done = false;
		g_golden_quarantined = false;
	} else {
		mdev_golden_reset_unlocked(d, false);
		if (g_golden_quarantined)
			pr_err("vgpu_rs: GSP teardown failed/incomplete — retaining firmware-visible PF golden DMA to prevent UAF\n");
	}
	mutex_unlock(&g_golden_lock);
}
