// SPDX-License-Identifier: Dual MIT/GPL
/*
 * Host-owned immutable physical-CE shadow command storage (PR #4).
 */
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <linux/dma-mapping.h>
#include <linux/spinlock.h>
#include <linux/string.h>

#include "vgpu_rs_ce_shadow.h"

/* GA102 V2 4 KiB SYS_COH PDE & PTE encodings (verified in core/src/gmmu_ga102.rs). */
static inline u64 shadow_sys_pde4k(dma_addr_t dma)
{
	return 0x0cULL | ((((u64)dma) >> 4) & 0x000fffffffffff00ULL);
}

static inline u64 shadow_sys_pte4k(dma_addr_t dma, bool read_only)
{
	u64 flags = read_only ? 0x4dULL : 0x0dULL; /* VALID|SYS_COH|VOL|(RO) */
	return flags | ((((u64)dma) >> 4) & 0x000fffffffffff00ULL);
}

/* GB202 V3 4 KiB SYS_COH PDE & PTE encodings (verified in core/src/gmmu_v3.rs). */
static inline u64 shadow_sys_pde4k_v3(dma_addr_t dma)
{
	/* AP=2 (SYS_COH=0x4) | PCF=3 (UNCACHED_ATS_NOT_ALLOWED=0x18) | addr[51:12] */
	return 0x1cULL | (((u64)dma) & 0x000ffffffffff000ULL);
}

static inline u64 shadow_sys_pte4k_v3(dma_addr_t dma, bool read_only)
{
	/* VALID(1) | AP=2(SYS_COH=0x4) | UNCACHED(0x8) | RO(0x20 if read_only) | addr[51:12] */
	u64 flags = read_only ? 0x2dULL : 0x0dULL;
	return flags | (((u64)dma) & 0x000ffffffffff000ULL);
}

static atomic_t g_pf_shadow_chans = ATOMIC_INIT(0);
static DEFINE_SPINLOCK(g_shadow_quarantine_lock);
static LIST_HEAD(g_shadow_quarantined_list);
static size_t g_shadow_quarantined_bytes;

u32 vgpu_ce_shadow_pf_active_count(void)
{
	int v = atomic_read(&g_pf_shadow_chans);
	return v > 0 ? (u32)v : 0u;
}

size_t vgpu_ce_shadow_quarantined_bytes(void)
{
	unsigned long flags;
	size_t b;

	spin_lock_irqsave(&g_shadow_quarantine_lock, flags);
	b = g_shadow_quarantined_bytes;
	spin_unlock_irqrestore(&g_shadow_quarantine_lock, flags);
	return b;
}

static void shadow_free_dma_resources(struct vgpu_ce_shadow_chan *sc)
{
	struct device *dev;
	u32 i;

	if (!sc)
		return;
	dev = sc->pdev ? &sc->pdev->dev : NULL;

	if (dev) {
		if (sc->priv_pt_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->priv_pt_cpu, sc->priv_pt_dma);
		if (sc->priv_pd0_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->priv_pd0_cpu, sc->priv_pd0_dma);
		if (sc->priv_pd1_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->priv_pd1_cpu, sc->priv_pd1_dma);
		if (sc->priv_pd2_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->priv_pd2_cpu, sc->priv_pd2_dma);
		if (sc->priv_pd3_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->priv_pd3_cpu, sc->priv_pd3_dma);
		if (sc->priv_pd4_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->priv_pd4_cpu, sc->priv_pd4_dma);
		if (sc->comp_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->comp_cpu, sc->comp_dma);
		for (i = 0; i < VGPU_CE_SHADOW_PB_PAGES; i++) {
			if (sc->pb_cpu[i])
				dma_free_coherent(dev, PAGE_SIZE, sc->pb_cpu[i], sc->pb_dma[i]);
		}
		for (i = 0; i < VGPU_CE_SHADOW_GPFIFO_PAGES; i++) {
			if (sc->gpfifo_cpu[i])
				dma_free_coherent(dev, PAGE_SIZE, sc->gpfifo_cpu[i], sc->gpfifo_dma[i]);
		}
		if (sc->hw_mthdbuf_cpu && sc->hw_mthdbuf_sz)
			dma_free_coherent(dev, sc->hw_mthdbuf_sz, sc->hw_mthdbuf_cpu, sc->hw_mthdbuf_dma);
		if (sc->hw_inst_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->hw_inst_cpu, sc->hw_inst_dma);
		if (sc->hw_userd_cpu)
			dma_free_coherent(dev, PAGE_SIZE, sc->hw_userd_cpu, sc->hw_userd_dma);
	}
	kvfree(sc->snap_gpes);
	kfree(sc->ring);
	if (sc->vm_quota_cnt)
		atomic_dec(sc->vm_quota_cnt);
	atomic_dec(&g_pf_shadow_chans);
	kfree(sc);
}

struct vgpu_ce_shadow_chan *vgpu_ce_shadow_alloc(struct pci_dev *pdev,
						 atomic_t *vm_quota_cnt,
						 u32 guest_gp_entries,
						 size_t guest_mthdbuf_sz,
						 bool alloc_hw_inst,
						 const void *init_inst_4k)
{
	return vgpu_ce_shadow_alloc_ex(pdev, vm_quota_cnt, guest_gp_entries,
				       guest_mthdbuf_sz, alloc_hw_inst,
				       init_inst_4k, false);
}

struct vgpu_ce_shadow_chan *vgpu_ce_shadow_alloc_ex(struct pci_dev *pdev,
						    atomic_t *vm_quota_cnt,
						    u32 guest_gp_entries,
						    size_t guest_mthdbuf_sz,
						    bool alloc_hw_inst,
						    const void *init_inst_4k,
						    bool is_v3)
{
	return vgpu_ce_shadow_alloc_slot(pdev, vm_quota_cnt, guest_gp_entries,
					 guest_mthdbuf_sz, alloc_hw_inst,
					 init_inst_4k, is_v3, 0u, NULL, 0);
}

struct vgpu_ce_shadow_chan *vgpu_ce_shadow_alloc_slot(struct pci_dev *pdev,
						      atomic_t *vm_quota_cnt,
						      u32 guest_gp_entries,
						      size_t guest_mthdbuf_sz,
						      bool alloc_hw_inst,
						      const void *init_inst_4k,
						      bool is_v3,
						      u32 slot,
						      u64 *shared_pd0_cpu,
						      dma_addr_t shared_pd0_dma)
{
	struct vgpu_ce_shadow_chan *sc;
	struct device *dev;
	size_t ring_sz;
	u32 i, gpe_guest;

	if (!pdev || !vm_quota_cnt || slot >= VGPU_CE_SHADOW_SLOT_COUNT)
		return NULL;
	if (atomic_inc_return(&g_pf_shadow_chans) > (int)VGPU_CE_SHADOW_MAX_PER_PF) {
		atomic_dec(&g_pf_shadow_chans);
		return NULL;
	}
	if (atomic_inc_return(vm_quota_cnt) > (int)VGPU_CE_SHADOW_MAX_PER_VM) {
		atomic_dec(vm_quota_cnt);
		atomic_dec(&g_pf_shadow_chans);
		return NULL;
	}

	sc = kzalloc(sizeof(*sc), GFP_KERNEL);
	if (!sc) {
		atomic_dec(vm_quota_cnt);
		atomic_dec(&g_pf_shadow_chans);
		return NULL;
	}
	INIT_LIST_HEAD(&sc->lnode);
	sc->pdev = pdev;
	sc->vm_quota_cnt = vm_quota_cnt;
	sc->is_v3 = is_v3;
	sc->slot = slot;
	sc->shared_pd0_cpu = shared_pd0_cpu;
	sc->shared_pd0_dma = shared_pd0_dma;
	dev = &pdev->dev;

	gpe_guest = guest_gp_entries ? guest_gp_entries : 1024u;
	if (gpe_guest < 4u)
		gpe_guest = 4u;
	sc->guest_gpe_cap = gpe_guest;

	ring_sz = vgpu_ce_shadow_size_v1();
	if (!ring_sz)
		goto err_free;
	sc->ring = kzalloc(ring_sz, GFP_KERNEL);
	if (!sc->ring)
		goto err_free;
	if (vgpu_ce_shadow_init_v1(sc->ring, VGPU_CE_SHADOW_PB_CAP_DW,
				   VGPU_CE_SHADOW_GPE_CAP, gpe_guest) != VGPU_OK)
		goto err_free;

	sc->snap_gpes = kvmalloc_array(VGPU_CE_SHADOW_MAX_BATCH_GPES,
				       sizeof(*sc->snap_gpes), GFP_KERNEL);
	if (!sc->snap_gpes)
		goto err_free;

	sc->hw_userd_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->hw_userd_dma, GFP_KERNEL);
	if (!sc->hw_userd_cpu)
		goto err_free;
	memset(sc->hw_userd_cpu, 0, PAGE_SIZE);
	sc->total_dma_bytes += PAGE_SIZE;

	if (alloc_hw_inst) {
		u32 sci;

		(void)init_inst_4k;
		sc->hw_inst_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->hw_inst_dma, GFP_KERNEL);
		if (!sc->hw_inst_cpu)
			goto err_free;
		/* Build hardware RAMIN strictly from zero (never copy untrusted guest
		 * instance-block bytes that could smuggle subcontext PDBs or SC_PDB_VALID).
		 * Mark all 64 subcontext PDB targets INVALID (0x1 at 0x2a0 + i*16). */
		memset(sc->hw_inst_cpu, 0, PAGE_SIZE);
		for (sci = 0; sci < 64u; sci++) {
			u32 inv = 0x00000001u;
			memcpy((u8 *)sc->hw_inst_cpu + 0x2a0u + sci * 16u, &inv, 4u);
		}
		sc->total_dma_bytes += PAGE_SIZE;
	}

	if (guest_mthdbuf_sz > (256u * 1024u))
		goto err_free;
	if (guest_mthdbuf_sz > 0) {
		sc->hw_mthdbuf_sz = PAGE_ALIGN(guest_mthdbuf_sz);
		sc->hw_mthdbuf_cpu = dma_alloc_coherent(dev, sc->hw_mthdbuf_sz,
							&sc->hw_mthdbuf_dma, GFP_KERNEL);
		if (!sc->hw_mthdbuf_cpu)
			goto err_free;
		memset(sc->hw_mthdbuf_cpu, 0, sc->hw_mthdbuf_sz);
		sc->total_dma_bytes += sc->hw_mthdbuf_sz;
	}

	for (i = 0; i < VGPU_CE_SHADOW_GPFIFO_PAGES; i++) {
		sc->gpfifo_cpu[i] = dma_alloc_coherent(dev, PAGE_SIZE, &sc->gpfifo_dma[i], GFP_KERNEL);
		if (!sc->gpfifo_cpu[i])
			goto err_free;
		memset(sc->gpfifo_cpu[i], 0, PAGE_SIZE);
		sc->total_dma_bytes += PAGE_SIZE;
	}

	for (i = 0; i < VGPU_CE_SHADOW_PB_PAGES; i++) {
		sc->pb_cpu[i] = dma_alloc_coherent(dev, PAGE_SIZE, &sc->pb_dma[i], GFP_KERNEL);
		if (!sc->pb_cpu[i])
			goto err_free;
		memset(sc->pb_cpu[i], 0, PAGE_SIZE);
		sc->total_dma_bytes += PAGE_SIZE;
	}

	sc->comp_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->comp_dma, GFP_KERNEL);
	if (!sc->comp_cpu)
		goto err_free;
	memset(sc->comp_cpu, 0, PAGE_SIZE);
	sc->total_dma_bytes += PAGE_SIZE;

	if (is_v3) {
		sc->priv_pd4_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->priv_pd4_dma, GFP_KERNEL);
		if (!sc->priv_pd4_cpu)
			goto err_free;
		memset(sc->priv_pd4_cpu, 0, PAGE_SIZE);
		sc->total_dma_bytes += PAGE_SIZE;
	}
	sc->priv_pd3_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->priv_pd3_dma, GFP_KERNEL);
	sc->priv_pd2_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->priv_pd2_dma, GFP_KERNEL);
	sc->priv_pd1_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->priv_pd1_dma, GFP_KERNEL);
	sc->priv_pd0_cpu = dma_alloc_coherent(dev, PAGE_SIZE, &sc->priv_pd0_dma, GFP_KERNEL);
	sc->priv_pt_cpu  = dma_alloc_coherent(dev, PAGE_SIZE, &sc->priv_pt_dma,  GFP_KERNEL);
	if (!sc->priv_pd3_cpu || !sc->priv_pd2_cpu || !sc->priv_pd1_cpu ||
	    !sc->priv_pd0_cpu || !sc->priv_pt_cpu)
		goto err_free;
	memset(sc->priv_pd3_cpu, 0, PAGE_SIZE);
	memset(sc->priv_pd2_cpu, 0, PAGE_SIZE);
	memset(sc->priv_pd1_cpu, 0, PAGE_SIZE);
	memset(sc->priv_pd0_cpu, 0, PAGE_SIZE);
	memset(sc->priv_pt_cpu,  0, PAGE_SIZE);
	sc->total_dma_bytes += 5u * PAGE_SIZE;

	/* Populate immutable host-only PT_SMALL for slot [0x00FF_E000_0000 + slot*2M .. +2M):
	 *  pt[0..4)     = shadow_gpfifo (16 KiB, RO)
	 *  pt[16..272)  = shadow_pb     (1 MiB, RO)
	 *  pt[511]      = completion_page (4 KiB, RW only inside this private VAS)
	 * All other slots remain 0 (unmapped guard pages). */
	if (is_v3) {
		dma_addr_t pd0_target = sc->shared_pd0_cpu ? sc->shared_pd0_dma : sc->priv_pd0_dma;
		for (i = 0; i < VGPU_CE_SHADOW_GPFIFO_PAGES; i++)
			sc->priv_pt_cpu[i] = shadow_sys_pte4k_v3(sc->gpfifo_dma[i], true);
		for (i = 0; i < VGPU_CE_SHADOW_PB_PAGES; i++)
			sc->priv_pt_cpu[16u + i] = shadow_sys_pte4k_v3(sc->pb_dma[i], true);
		sc->priv_pt_cpu[511u] = shadow_sys_pte4k_v3(sc->comp_dma, false);

		if (sc->shared_pd0_cpu) {
			WRITE_ONCE(sc->shared_pd0_cpu[slot * 2u], 0ULL);
			WRITE_ONCE(sc->shared_pd0_cpu[slot * 2u + 1u], shadow_sys_pde4k_v3(sc->priv_pt_dma));
		} else {
			sc->priv_pd0_cpu[slot * 2u + 1u] = shadow_sys_pde4k_v3(sc->priv_pt_dma);
		}
		sc->priv_pd1_cpu[511u] = shadow_sys_pde4k_v3(pd0_target);
		sc->priv_pd2_cpu[3u]   = shadow_sys_pde4k_v3(sc->priv_pd1_dma);
		sc->priv_pd3_cpu[0u]   = shadow_sys_pde4k_v3(sc->priv_pd2_dma);
		sc->priv_pd4_cpu[0u]   = shadow_sys_pde4k_v3(sc->priv_pd3_dma);
	} else {
		dma_addr_t pd0_target = sc->shared_pd0_cpu ? sc->shared_pd0_dma : sc->priv_pd0_dma;
		for (i = 0; i < VGPU_CE_SHADOW_GPFIFO_PAGES; i++)
			sc->priv_pt_cpu[i] = shadow_sys_pte4k(sc->gpfifo_dma[i], true);
		for (i = 0; i < VGPU_CE_SHADOW_PB_PAGES; i++)
			sc->priv_pt_cpu[16u + i] = shadow_sys_pte4k(sc->pb_dma[i], true);
		sc->priv_pt_cpu[511u] = shadow_sys_pte4k(sc->comp_dma, false);

		/* Wire PD0[slot].small -> priv_pt, PD1[511] -> pd0, PD2[3] -> priv_pd1, PD3[0] -> priv_pd2. */
		if (sc->shared_pd0_cpu) {
			WRITE_ONCE(sc->shared_pd0_cpu[slot * 2u], 0ULL);
			WRITE_ONCE(sc->shared_pd0_cpu[slot * 2u + 1u], shadow_sys_pde4k(sc->priv_pt_dma));
		} else {
			sc->priv_pd0_cpu[slot * 2u + 1u] = shadow_sys_pde4k(sc->priv_pt_dma);
		}
		sc->priv_pd1_cpu[511u] = shadow_sys_pde4k(pd0_target);
		sc->priv_pd2_cpu[3u]   = shadow_sys_pde4k(sc->priv_pd1_dma);
		sc->priv_pd3_cpu[0u]   = shadow_sys_pde4k(sc->priv_pd2_dma);
	}

	if (sc->hw_inst_cpu) {
		dma_addr_t root_dma = is_v3 ? sc->priv_pd4_dma : sc->priv_pd3_dma;
		u32 init_pdb[2];
		init_pdb[0] = (u32)(root_dma & ~0xfffULL) | 0x406u; /* VER2/3|VOL|SYS_COH */
		init_pdb[1] = (u32)(root_dma >> 32);
		memcpy((u8 *)sc->hw_inst_cpu + 0x200u, init_pdb, 8u);
	}
	dma_wmb();
	return sc;

err_free:
	shadow_free_dma_resources(sc);
	return NULL;
}

void vgpu_ce_shadow_free_isolated(struct vgpu_ce_shadow_chan *sc)
{
	if (!sc)
		return;
	if (sc->ring)
		(void)vgpu_ce_shadow_reset_isolated_v1(sc->ring, 1u);
	shadow_free_dma_resources(sc);
}

void vgpu_ce_shadow_quarantine_handoff(struct vgpu_ce_shadow_chan *sc)
{
	unsigned long flags;

	if (!sc)
		return;
	/* Detach VM quota pointer so later VM teardown cannot UAF it, while
	 * keeping every DMA mapping pinned in the module-lifetime quarantine list. */
	if (sc->vm_quota_cnt) {
		atomic_dec(sc->vm_quota_cnt);
		sc->vm_quota_cnt = NULL;
	}
	spin_lock_irqsave(&g_shadow_quarantine_lock, flags);
	list_add_tail(&sc->lnode, &g_shadow_quarantined_list);
	g_shadow_quarantined_bytes += sc->total_dma_bytes;
	spin_unlock_irqrestore(&g_shadow_quarantine_lock, flags);
}

#ifdef VGPU_FAULT_TEST
void vgpu_ce_shadow_test_reclaim_quarantined(void)
{
	LIST_HEAD(tmp);
	struct vgpu_ce_shadow_chan *sc, *sc_tmp;
	unsigned long flags;

	spin_lock_irqsave(&g_shadow_quarantine_lock, flags);
	list_splice_init(&g_shadow_quarantined_list, &tmp);
	g_shadow_quarantined_bytes = 0;
	spin_unlock_irqrestore(&g_shadow_quarantine_lock, flags);

	list_for_each_entry_safe(sc, sc_tmp, &tmp, lnode) {
		list_del_init(&sc->lnode);
		vgpu_ce_shadow_free_isolated(sc);
	}
}
#endif

int vgpu_ce_shadow_pb_copy_in(struct vgpu_ce_shadow_chan *sc,
			      u32 start_dw, const u32 *src, u32 dw)
{
	u32 rem = dw;
	u32 cur = start_dw;
	u32 src_off = 0;

	if (!sc || !src || dw == 0 || start_dw > VGPU_CE_SHADOW_PB_CAP_DW ||
	    dw > VGPU_CE_SHADOW_PB_CAP_DW - start_dw)
		return -EINVAL;

	while (rem > 0) {
		u32 pg = cur >> 10;
		u32 off = cur & 1023u;
		u32 chunk = min(rem, 1024u - off);
		u32 *dst = (u32 *)sc->pb_cpu[pg] + off;

		memcpy(dst, src + src_off, (size_t)chunk * sizeof(u32));
		cur += chunk;
		src_off += chunk;
		rem -= chunk;
	}
	return 0;
}

int vgpu_ce_shadow_gpe_write(struct vgpu_ce_shadow_chan *sc,
			     u32 idx, u32 gpe0, u32 gpe1)
{
	u32 pg, off;
	u32 *slot;

	if (!sc || idx >= VGPU_CE_SHADOW_GPE_CAP)
		return -EINVAL;
	pg = idx >> 9; /* 512 x 8B = 4 KiB per page */
	off = (idx & 511u) * 2u;
	slot = (u32 *)sc->gpfifo_cpu[pg] + off;
	WRITE_ONCE(slot[0], gpe0);
	WRITE_ONCE(slot[1], gpe1);
	return 0;
}

void vgpu_ce_shadow_sync_priv_vas(struct vgpu_ce_shadow_chan *sc,
				  const u64 *h_pd3_cpu, u64 h_pd3_dma,
				  const u64 *h_pd2_cpu, u64 h_pd2_e,
				  const u64 *h_pd1_cpu, u64 h_pd1_e,
				  u64 pt_mirror_gen,
				  bool force_refresh)
{
	u32 i;

	if (!sc || !h_pd3_cpu)
		return;
	if (!force_refresh && sc->priv_vas_installed &&
	    sc->last_pt_mirror_gen == pt_mirror_gen &&
	    sc->last_h_pd3_dma == h_pd3_dma &&
	    sc->last_h_pd2_e == h_pd2_e &&
	    sc->last_h_pd1_e == h_pd1_e)
		return;

	/* Update ONLY guest-owned slots — NEVER overwrite the host-reserved shadow
	 * hole PDEs (PD3[0], PD2[3], PD1[511]) with zero while hardware may walk
	 * the live VAS! Those three slots are written once at init and remain
	 * permanently valid until revocation. */
	for (i = 0u; i < 511u; i++) {
		u64 v = h_pd1_cpu ? READ_ONCE(h_pd1_cpu[i]) : 0ULL;
		if (sc->priv_pd1_cpu[i] != v)
			WRITE_ONCE(sc->priv_pd1_cpu[i], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd1_cpu[511u], shadow_sys_pde4k(sc->priv_pd0_dma));

	for (i = 0u; i < 512u; i++) {
		u64 v;
		if (i == 3u)
			continue;
		v = h_pd2_cpu ? READ_ONCE(h_pd2_cpu[i]) : 0ULL;
		if (sc->priv_pd2_cpu[i] != v)
			WRITE_ONCE(sc->priv_pd2_cpu[i], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd2_cpu[3u], shadow_sys_pde4k(sc->priv_pd1_dma));

	for (i = 1u; i < 4u; i++) {
		u64 v = READ_ONCE(h_pd3_cpu[i]);
		if (sc->priv_pd3_cpu[i] != v)
			WRITE_ONCE(sc->priv_pd3_cpu[i], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd3_cpu[0u], shadow_sys_pde4k(sc->priv_pd2_dma));
	dma_wmb();

	sc->last_h_pd3_dma = h_pd3_dma;
	sc->last_h_pd2_e = h_pd2_e;
	sc->last_h_pd1_e = h_pd1_e;
	sc->last_pt_mirror_gen = pt_mirror_gen;
	sc->priv_vas_installed = true;
}

void vgpu_ce_shadow_sync_priv_vas_v3(struct vgpu_ce_shadow_chan *sc,
				     const u64 *h_pd4_cpu, u64 h_pd4_dma,
				     const u64 *h_pd3_cpu, u64 h_pd3_e,
				     const u64 *h_pd2_cpu, u64 h_pd2_e,
				     const u64 *h_pd1_cpu, u64 h_pd1_e,
				     u64 pt_mirror_gen,
				     bool force_refresh)
{
	u32 i;

	if (!sc || !sc->is_v3 || !sc->priv_pd4_cpu || !h_pd4_cpu)
		return;
	if (!force_refresh && sc->priv_vas_installed &&
	    sc->last_pt_mirror_gen == pt_mirror_gen &&
	    sc->last_h_pd4_dma == h_pd4_dma &&
	    sc->last_h_pd3_e == h_pd3_e &&
	    sc->last_h_pd2_e == h_pd2_e &&
	    sc->last_h_pd1_e == h_pd1_e)
		return;

	for (i = 0u; i < 511u; i++) {
		u64 v = h_pd1_cpu ? READ_ONCE(h_pd1_cpu[i]) : 0ULL;
		if (sc->priv_pd1_cpu[i] != v)
			WRITE_ONCE(sc->priv_pd1_cpu[i], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd1_cpu[511u], shadow_sys_pde4k_v3(sc->priv_pd0_dma));

	for (i = 0u; i < 512u; i++) {
		u64 v;
		if (i == 3u)
			continue;
		v = h_pd2_cpu ? READ_ONCE(h_pd2_cpu[i]) : 0ULL;
		if (sc->priv_pd2_cpu[i] != v)
			WRITE_ONCE(sc->priv_pd2_cpu[i], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd2_cpu[3u], shadow_sys_pde4k_v3(sc->priv_pd1_dma));

	for (i = 1u; i < 512u; i++) {
		u64 v = h_pd3_cpu ? READ_ONCE(h_pd3_cpu[i]) : 0ULL;
		if (sc->priv_pd3_cpu[i] != v)
			WRITE_ONCE(sc->priv_pd3_cpu[i], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd3_cpu[0u], shadow_sys_pde4k_v3(sc->priv_pd2_dma));

	{
		u64 v = READ_ONCE(h_pd4_cpu[1u]);
		if (sc->priv_pd4_cpu[1u] != v)
			WRITE_ONCE(sc->priv_pd4_cpu[1u], v);
	}
	if (!sc->priv_vas_installed)
		WRITE_ONCE(sc->priv_pd4_cpu[0u], shadow_sys_pde4k_v3(sc->priv_pd3_dma));
	dma_wmb();

	sc->last_h_pd4_dma = h_pd4_dma;
	sc->last_h_pd3_e = h_pd3_e;
	sc->last_h_pd2_e = h_pd2_e;
	sc->last_h_pd1_e = h_pd1_e;
	sc->last_pt_mirror_gen = pt_mirror_gen;
	sc->priv_vas_installed = true;
}

void vgpu_ce_shadow_clear_guest_vas(struct vgpu_ce_shadow_chan *sc)
{
	u32 i;

	if (!sc)
		return;
	/* Clear ONLY guest-owned entries; NEVER disturb the immutable host shadow
	 * subtree (priv_pd3[0], priv_pd2[3], priv_pd1[511], priv_pd0, priv_pt)
	 * so surviving shadowed channels keep fetching/completing across partial unmaps. */
	if (sc->priv_pd1_cpu) {
		for (i = 0u; i < 511u; i++)
			WRITE_ONCE(sc->priv_pd1_cpu[i], 0ULL);
	}
	if (sc->priv_pd2_cpu) {
		for (i = 0u; i < 512u; i++) {
			if (i == 3u)
				continue;
			WRITE_ONCE(sc->priv_pd2_cpu[i], 0ULL);
		}
	}
	if (sc->priv_pd3_cpu) {
		u32 lim = sc->is_v3 ? 512u : 4u;
		for (i = 1u; i < lim; i++)
			WRITE_ONCE(sc->priv_pd3_cpu[i], 0ULL);
	}
	if (sc->priv_pd4_cpu)
		WRITE_ONCE(sc->priv_pd4_cpu[1u], 0ULL);
	dma_wmb();
	sc->last_h_pd4_dma = 0ULL;
	sc->last_h_pd3_e = 0ULL;
	sc->last_h_pd3_dma = 0ULL;
	sc->last_h_pd2_e = 0ULL;
	sc->last_h_pd1_e = 0ULL;
	sc->last_pt_mirror_gen = 0ULL;
}

void vgpu_ce_shadow_sync_shared_vas(bool is_v3,
				    u64 *priv_pd4_cpu, dma_addr_t priv_pd3_dma,
				    u64 *priv_pd3_cpu, dma_addr_t priv_pd2_dma,
				    u64 *priv_pd2_cpu, dma_addr_t priv_pd1_dma,
				    u64 *priv_pd1_cpu, dma_addr_t shadow_pd0_dma,
				    const u64 *h_pd4_cpu,
				    const u64 *h_pd3_cpu,
				    const u64 *h_pd2_cpu,
				    const u64 *h_pd1_cpu,
				    bool init_host_hole)
{
	u32 i;

	if (!priv_pd3_cpu || !priv_pd2_cpu || !priv_pd1_cpu)
		return;
	if (is_v3 && (!priv_pd4_cpu || !h_pd4_cpu))
		return;
	if (!is_v3 && !h_pd3_cpu)
		return;

	for (i = 0u; i < 511u; i++) {
		u64 v = h_pd1_cpu ? READ_ONCE(h_pd1_cpu[i]) : 0ULL;
		if (priv_pd1_cpu[i] != v)
			WRITE_ONCE(priv_pd1_cpu[i], v);
	}
	if (init_host_hole)
		WRITE_ONCE(priv_pd1_cpu[511u],
			   is_v3 ? shadow_sys_pde4k_v3(shadow_pd0_dma)
				 : shadow_sys_pde4k(shadow_pd0_dma));

	for (i = 0u; i < 512u; i++) {
		u64 v;
		if (i == 3u)
			continue;
		v = h_pd2_cpu ? READ_ONCE(h_pd2_cpu[i]) : 0ULL;
		if (priv_pd2_cpu[i] != v)
			WRITE_ONCE(priv_pd2_cpu[i], v);
	}
	if (init_host_hole)
		WRITE_ONCE(priv_pd2_cpu[3u],
			   is_v3 ? shadow_sys_pde4k_v3(priv_pd1_dma)
				 : shadow_sys_pde4k(priv_pd1_dma));

	{
		u32 lim = is_v3 ? 512u : 4u;
		for (i = 1u; i < lim; i++) {
			u64 v = h_pd3_cpu ? READ_ONCE(h_pd3_cpu[i]) : 0ULL;
			if (priv_pd3_cpu[i] != v)
				WRITE_ONCE(priv_pd3_cpu[i], v);
		}
	}
	if (init_host_hole)
		WRITE_ONCE(priv_pd3_cpu[0u],
			   is_v3 ? shadow_sys_pde4k_v3(priv_pd2_dma)
				 : shadow_sys_pde4k(priv_pd2_dma));

	if (is_v3) {
		u64 v = READ_ONCE(h_pd4_cpu[1u]);
		if (priv_pd4_cpu[1u] != v)
			WRITE_ONCE(priv_pd4_cpu[1u], v);
		if (init_host_hole)
			WRITE_ONCE(priv_pd4_cpu[0u], shadow_sys_pde4k_v3(priv_pd3_dma));
	}
	dma_wmb();
}

void vgpu_ce_shadow_clear_shared_guest_vas(bool is_v3,
					   u64 *priv_pd4_cpu,
					   u64 *priv_pd3_cpu,
					   u64 *priv_pd2_cpu,
					   u64 *priv_pd1_cpu)
{
	u32 i;

	if (priv_pd1_cpu) {
		for (i = 0u; i < 511u; i++)
			WRITE_ONCE(priv_pd1_cpu[i], 0ULL);
	}
	if (priv_pd2_cpu) {
		for (i = 0u; i < 512u; i++) {
			if (i == 3u)
				continue;
			WRITE_ONCE(priv_pd2_cpu[i], 0ULL);
		}
	}
	if (priv_pd3_cpu) {
		u32 lim = is_v3 ? 512u : 4u;
		for (i = 1u; i < lim; i++)
			WRITE_ONCE(priv_pd3_cpu[i], 0ULL);
	}
	if (is_v3 && priv_pd4_cpu)
		WRITE_ONCE(priv_pd4_cpu[1u], 0ULL);
	dma_wmb();
}

u64 vgpu_ce_shadow_read_completed_seq(const struct vgpu_ce_shadow_chan *sc)
{
	u64 seq;

	if (!sc || !sc->comp_cpu)
		return 0ULL;
	seq = READ_ONCE(*(const u64 *)sc->comp_cpu);
	dma_rmb();
	return seq;
}

int vgpu_ce_shadow_reap(struct vgpu_ce_shadow_chan *sc,
			u64 vm_gen, u64 chan_inc,
			struct vgpu_ce_shadow_retire *out_ret)
{
	u64 done_seq;

	if (!sc || !sc->ring || !out_ret)
		return -EINVAL;
	done_seq = vgpu_ce_shadow_read_completed_seq(sc);
	return vgpu_ce_shadow_retire_v1(sc->ring, vm_gen, chan_inc, done_seq, out_ret);
}

void vgpu_db_lat_record(struct vgpu_db_lat_hist *h, u64 dt_ns)
{
	u64 us = dt_ns / 1000ULL;
	u32 b = 0;
	u64 prev_max;

	if (!h)
		return;
	atomic64_inc(&h->count);
	atomic64_add((s64)dt_ns, &h->sum_ns);
	prev_max = (u64)atomic64_read(&h->max_ns);
	while (dt_ns > prev_max) {
		if (atomic64_cmpxchg(&h->max_ns, (s64)prev_max, (s64)dt_ns) == (s64)prev_max)
			break;
		prev_max = (u64)atomic64_read(&h->max_ns);
	}
	/* Log2 buckets: 0:[0..1us), 1:[1..2), 2:[2..4), ..., 15:[16384us+) */
	if (us > 0)
		b = min_t(u32, fls64(us), VGPU_DB_LAT_BUCKETS - 1u);
	atomic64_inc(&h->buckets[b]);
}

void vgpu_db_lat_percentiles_us(const struct vgpu_db_lat_hist *h,
				u64 *out_p50_us, u64 *out_p99_us, u64 *out_max_us)
{
	u64 total, acc = 0, p50 = 0, p99 = 0;
	u64 t50, t99;
	u32 b;

	if (!h)
		return;
	total = (u64)atomic64_read(&h->count);
	if (out_max_us)
		*out_max_us = (u64)atomic64_read(&h->max_ns) / 1000ULL;
	if (!total) {
		if (out_p50_us)
			*out_p50_us = 0;
		if (out_p99_us)
			*out_p99_us = 0;
		return;
	}
	t50 = (total + 1ULL) / 2ULL;
	t99 = (total * 99ULL + 99ULL) / 100ULL;
	for (b = 0; b < VGPU_DB_LAT_BUCKETS; b++) {
		u64 cnt = (u64)atomic64_read(&h->buckets[b]);
		u64 hi_us = (b == 0u) ? 1ULL : (1ULL << b);
		acc += cnt;
		if (!p50 && acc >= t50)
			p50 = hi_us;
		if (!p99 && acc >= t99)
			p99 = hi_us;
	}
	if (out_p50_us)
		*out_p50_us = p50;
	if (out_p99_us)
		*out_p99_us = p99;
}
