/* SPDX-License-Identifier: Dual MIT/GPL */
/*
 * Host-owned immutable physical-CE shadow command storage (PR #4).
 *
 * Every physical-CE-capable channel (GA102 COPY0, eng=0xb) receives:
 *  - Host-owned 1 MiB pushbuffer ring (256 x 4 KiB coherent pages) mapped RO
 *    at canonical 40-bit VA VGPU_CE_SHADOW_PB_VA (0x00FFE0010000).
 *  - Host-owned 16 KiB GPFIFO ring (2048 entries, 4 x 4 KiB coherent pages)
 *    mapped RO at VGPU_CE_SHADOW_GPFIFO_VA (0x00FFE0000000).
 *  - Host-owned 4 KiB completion page mapped RW at VGPU_CE_SHADOW_COMP_VA
 *    (0x00FFE01FF000) ONLY inside this channel's private PD3/PD2/PD1 overlay.
 *  - Host-owned hw_userd (4 KiB), hw_mthdbuf (if requested), and optional
 *    hw_inst/ramfc (4 KiB) completely disjoint from guest VRAM/SYSMEM/BAR1.
 *
 * Lifetime safety:
 *  - Shadow storage is freed ONLY after confirmed channel/VM hardware isolation
 *    or confirmed PF emergency stop, and ONLY after Verus-verified
 *    `vgpu_ce_shadow_reset_isolated_v1(ring, 1)` succeeds.
 *  - On failed PF stop, all shadow DMA allocations are transferred intact to
 *    the persistent module-lifetime quarantine owner.
 */
#ifndef VGPU_RS_CE_SHADOW_H
#define VGPU_RS_CE_SHADOW_H

#include <linux/types.h>
#include <linux/list.h>
#include <linux/pci.h>
#include <linux/atomic.h>

#include "vgpu_rs.h"

#define VGPU_CE_SHADOW_PB_PAGES       256u
#define VGPU_CE_SHADOW_PB_CAP_DW      (VGPU_CE_SHADOW_PB_PAGES * 1024u)
#define VGPU_CE_SHADOW_GPFIFO_PAGES   4u
#define VGPU_CE_SHADOW_GPE_CAP        2048u
#define VGPU_CE_SHADOW_MAX_PER_VM     64u
#define VGPU_CE_SHADOW_MAX_PER_PF     192u
#define VGPU_CE_SHADOW_MAX_BATCH_GPES 1024u
#define VGPU_CE_SHADOW_SLOT_COUNT     256u
#define VGPU_CE_SHADOW_SLOT_STRIDE    0x00200000ULL

struct vgpu_ce_shadow_snap_gpe {
	u32 gpe0;
	u32 gpe1;
	u64 pb_va;
	u32 dw;
	u32 rel_off_dw;
};

struct vgpu_ce_shadow_chan {
	struct list_head lnode;
	struct pci_dev *pdev;
	atomic_t *vm_quota_cnt;

	/* Verus-verified CeShadowRing opaque state (aligned kmalloc). */
	void *ring;

	/* Host-owned channel control backing (ADDR_SYSMEM, unmapped from guest). */
	void *hw_userd_cpu;
	dma_addr_t hw_userd_dma;

	void *hw_inst_cpu;
	dma_addr_t hw_inst_dma;

	void *hw_mthdbuf_cpu;
	dma_addr_t hw_mthdbuf_dma;
	size_t hw_mthdbuf_sz;

	/* Host-owned RO GPFIFO (16 KiB) + RO PB ring (1 MiB) + RW completion page (4 KiB). */
	void *gpfifo_cpu[VGPU_CE_SHADOW_GPFIFO_PAGES];
	dma_addr_t gpfifo_dma[VGPU_CE_SHADOW_GPFIFO_PAGES];

	void *pb_cpu[VGPU_CE_SHADOW_PB_PAGES];
	dma_addr_t pb_dma[VGPU_CE_SHADOW_PB_PAGES];

	void *comp_cpu;
	dma_addr_t comp_dma;

	/* Private 5-level (GA102) or 6-level (GB202 V3) top overlay splicing
	 * [PD4[0]->]PD3[0]->PD2[3]->PD1[511].
	 * When shared_pd0_cpu is set, this channel owns disjoint 2 MiB slot `slot`
	 * inside the per-VM shadow_pd0 so sibling channels in the same TSG share
	 * one per-VAS PDB (`installed_root_dma`) without aliasing shadow rings. */
	bool is_v3;
	u32 slot;
	u64 *shared_pd0_cpu;
	dma_addr_t shared_pd0_dma;
	u64 installed_root_dma;
	u64 *priv_pd4_cpu;
	dma_addr_t priv_pd4_dma;
	u64 *priv_pd3_cpu;
	dma_addr_t priv_pd3_dma;
	u64 *priv_pd2_cpu;
	dma_addr_t priv_pd2_dma;
	u64 *priv_pd1_cpu;
	dma_addr_t priv_pd1_dma;
	u64 *priv_pd0_cpu;
	dma_addr_t priv_pd0_dma;
	u64 *priv_pt_cpu;
	dma_addr_t priv_pt_dma;

	/* Cached guest mirror pointers & mirror generation to avoid stale top-level copies. */
	u64 last_h_pd4_dma;
	u64 last_h_pd3_e;
	u64 last_h_pd3_dma;
	u64 last_h_pd2_e;
	u64 last_h_pd1_e;
	u64 last_pt_mirror_gen;
	bool priv_vas_installed;

	/* Guest GPFIFO capacity (for independent guest/host cursor tracking). */
	u32 guest_gpe_cap;

	/* Reusable per-channel GPE snapshot array (used under chan_lock). */
	struct vgpu_ce_shadow_snap_gpe *snap_gpes;
	u32 snap_gpe_raw[64 * 2];

	/* Staged unpublished transaction metadata (populated while ring is Sealed). */
	struct vgpu_ce_shadow_reservation staged_res;
	u32 staged_guest_put;
	u64 staged_seq;
	bool staged_valid;

	/* Deferred-submit owned dirty-page snapshot (never aliases m->ce_batch_dirty_pages
	 * across chan_lock drop, Astra PR #4 Round-1). */
	u64 staged_dirty_pages[32];
	u32 staged_dirty_cnt;
	bool staged_dirty_full;

	/* Firmware ownership metadata for unresolved vs confirmed-destroyed tracking. */
	u64 owner_vm_gen;
	u32 owner_root;
	u32 owner_host_root;
	u32 owner_h_obj;
	u64 owner_tx_id;
	bool fw_unresolved;

	/* Cumulative bytes allocated for telemetry/quarantine accounting. */
	size_t total_dma_bytes;
};

/* Global PF-wide shadow channel quota & telemetry helpers. */
u32 vgpu_ce_shadow_pf_active_count(void);
size_t vgpu_ce_shadow_quarantined_bytes(void);

struct vgpu_ce_shadow_chan *vgpu_ce_shadow_alloc(struct pci_dev *pdev,
						 atomic_t *vm_quota_cnt,
						 u32 guest_gp_entries,
						 size_t guest_mthdbuf_sz,
						 bool alloc_hw_inst,
						 const void *init_inst_4k);
struct vgpu_ce_shadow_chan *vgpu_ce_shadow_alloc_ex(struct pci_dev *pdev,
						    atomic_t *vm_quota_cnt,
						    u32 guest_gp_entries,
						    size_t guest_mthdbuf_sz,
						    bool alloc_hw_inst,
						    const void *init_inst_4k,
						    bool is_v3);
struct vgpu_ce_shadow_chan *vgpu_ce_shadow_alloc_slot(struct pci_dev *pdev,
						      atomic_t *vm_quota_cnt,
						      u32 guest_gp_entries,
						      size_t guest_mthdbuf_sz,
						      bool alloc_hw_inst,
						      const void *init_inst_4k,
						      bool is_v3,
						      u32 slot,
						      u64 *shared_pd0_cpu,
						      dma_addr_t shared_pd0_dma);

/* Sync/clear a shared per-VAS shadow overlay (owned by root vgpu_pt_node)
 * whose PD1[511] points to the VM's shared shadow_pd0_dma. */
void vgpu_ce_shadow_sync_shared_vas(bool is_v3,
				    u64 *priv_pd4_cpu, dma_addr_t priv_pd3_dma,
				    u64 *priv_pd3_cpu, dma_addr_t priv_pd2_dma,
				    u64 *priv_pd2_cpu, dma_addr_t priv_pd1_dma,
				    u64 *priv_pd1_cpu, dma_addr_t shadow_pd0_dma,
				    const u64 *h_pd4_cpu,
				    const u64 *h_pd3_cpu,
				    const u64 *h_pd2_cpu,
				    const u64 *h_pd1_cpu,
				    bool init_host_hole);
void vgpu_ce_shadow_clear_shared_guest_vas(bool is_v3,
					   u64 *priv_pd4_cpu,
					   u64 *priv_pd3_cpu,
					   u64 *priv_pd2_cpu,
					   u64 *priv_pd1_cpu);

/* Free ONLY after confirmed hardware isolation (calls vgpu_ce_shadow_reset_isolated_v1(1)). */
void vgpu_ce_shadow_free_isolated(struct vgpu_ce_shadow_chan *sc);

/* Transfer to persistent module-lifetime quarantine owner on failed PF stop. */
void vgpu_ce_shadow_quarantine_handoff(struct vgpu_ce_shadow_chan *sc);
#ifdef VGPU_FAULT_TEST
void vgpu_ce_shadow_test_reclaim_quarantined(void);
#endif

/* Read/write helpers for non-contiguous 4 KiB coherent PB and GPFIFO pages. */
int vgpu_ce_shadow_pb_copy_in(struct vgpu_ce_shadow_chan *sc,
			      u32 start_dw, const u32 *src, u32 dw);
int vgpu_ce_shadow_gpe_write(struct vgpu_ce_shadow_chan *sc,
			     u32 idx, u32 gpe0, u32 gpe1);

/* Splice guest mirror PD3/PD2/PD1 with private shadow hole PD1[511]. */
void vgpu_ce_shadow_sync_priv_vas(struct vgpu_ce_shadow_chan *sc,
				  const u64 *h_pd3_cpu, u64 h_pd3_dma,
				  const u64 *h_pd2_cpu, u64 h_pd2_e,
				  const u64 *h_pd1_cpu, u64 h_pd1_e,
				  u64 pt_mirror_gen,
				  bool force_refresh);

/* Splice GB202 6-level V3 guest mirror PD4/PD3/PD2/PD1 with private shadow hole PD1[511]. */
void vgpu_ce_shadow_sync_priv_vas_v3(struct vgpu_ce_shadow_chan *sc,
				     const u64 *h_pd4_cpu, u64 h_pd4_dma,
				     const u64 *h_pd3_cpu, u64 h_pd3_e,
				     const u64 *h_pd2_cpu, u64 h_pd2_e,
				     const u64 *h_pd1_cpu, u64 h_pd1_e,
				     u64 pt_mirror_gen,
				     bool force_refresh);

/* Clear ONLY guest-owned slots in priv_pd3/priv_pd2/priv_pd1 while preserving
 * the immutable host-only shadow subtree (PD3[0]->PD2[3]->PD1[511]->priv_pd0->priv_pt)
 * for surviving channels across ordinary partial VFIO unmaps. */
void vgpu_ce_shadow_clear_guest_vas(struct vgpu_ce_shadow_chan *sc);

/* Observe trusted host completion page and retire completed leases in Verus ring. */
u64 vgpu_ce_shadow_read_completed_seq(const struct vgpu_ce_shadow_chan *sc);
int vgpu_ce_shadow_reap(struct vgpu_ce_shadow_chan *sc,
			u64 vm_gen, u64 chan_inc,
			struct vgpu_ce_shadow_retire *out_ret);

/* Lightweight doorbell latency histogram (16 log2 buckets in us) for PR #4 telemetry. */
#define VGPU_DB_LAT_BUCKETS 16u
struct vgpu_db_lat_hist {
	atomic64_t count;
	atomic64_t sum_ns;
	atomic64_t max_ns;
	atomic64_t buckets[VGPU_DB_LAT_BUCKETS];
};

void vgpu_db_lat_record(struct vgpu_db_lat_hist *h, u64 dt_ns);
void vgpu_db_lat_percentiles_us(const struct vgpu_db_lat_hist *h,
				u64 *out_p50_us, u64 *out_p99_us, u64 *out_max_us);

#endif /* VGPU_RS_CE_SHADOW_H */
