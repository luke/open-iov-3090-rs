// SPDX-License-Identifier: MIT
/*
 * mdev_vfio.c - VFIO device ops, GPA pinning, DMA quarantine, local isolation, PF-stop, and mdev sysfs/probe/remove.
 */

#include <linux/sort.h>
#include "vgpu_rs_mdev_internal.h"

static bool mdev_wait_or_run_pf_stop(struct vgpu_rs_dev *d);

bool vgpu_gb202_bar1_ept = true;
module_param_named(gb202_bar1_ept, vgpu_gb202_bar1_ept, bool, 0444);
MODULE_PARM_DESC(gb202_bar1_ept, "Expose sparse [8M..248M) native ReBAR EPT BAR1 on GB202 (set 0 for fully trapped BAR1 fallback; default 1)");

static struct vgpu_rs_dev *g_mdev_parent_dev;
/* -------------------------------------------------------------------------
 * mdev type definitions (1/2/4/8 GiB real VRAM slices, bounded by FbHeap)
 * ------------------------------------------------------------------------- */

#define VGPU_MDEV_MAX_VMS VGPU_FBHEAP_MAX_SLICES

static struct vgpu_mdev_type_desc g_mdev_types[4] = {
	{
		.mtype = {
			.sysfs_name = "1g",
			.pretty_name = "RTX 3090 1GiB VRAM Slice (Verus-verified)",
		},
		.vram_bytes = 1ULL << 30,
		.max_instances = VGPU_FBHEAP_MAX_SLICES,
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

static bool mdev_msix_vec_masked_locked(const struct vgpu_rs_mdev *m, u32 vec)
{
	u32 cap = mdev_msix_cap_off(m);
	u16 msg_ctl = get_unaligned_le16(m->pci_cfg + cap + 2u);

	if (msg_ctl & BIT(14)) /* Function Mask */
		return true;
	if (vec < VGPU_MDEV_MAX_IRQS && (m->msix_table[vec * 4u + 3u] & 1u))
		return true;
	return false;
}

void mdev_msix_flush_pending(struct vgpu_rs_mdev *m)
{
	unsigned long flags;
	u32 max_irqs = mdev_max_irqs(m);
	u32 v;

	spin_lock_irqsave(&m->irq_lock, flags);
	if (m->msix_enabled && m->msix_pba) {
		for (v = 0; v < max_irqs; v++) {
			struct eventfd_ctx *efd;
			if (!(m->msix_pba & BIT_ULL(v)))
				continue;
			if (mdev_msix_vec_masked_locked(m, v))
				continue;
			efd = m->msix_efds[v] ? m->msix_efds[v] : m->msix_efds[0];
			if (!efd)
				continue;
			m->msix_pba &= ~BIT_ULL(v);
			eventfd_signal(efd);
		}
	}
	spin_unlock_irqrestore(&m->irq_lock, flags);
}

void mdev_inject_irq(struct vgpu_rs_mdev *m, u32 vector)
{
	unsigned long flags;
	struct eventfd_ctx *efd = NULL;
	u32 max_irqs = mdev_max_irqs(m);

	spin_lock_irqsave(&m->irq_lock, flags);
	if (m->msix_enabled) {
		u32 target = (vector < max_irqs && m->msix_efds[vector]) ? vector : 0u;
		if (mdev_msix_vec_masked_locked(m, target)) {
			if (target < max_irqs)
				m->msix_pba |= BIT_ULL(target);
			spin_unlock_irqrestore(&m->irq_lock, flags);
			return;
		}
		if (target < max_irqs && m->msix_efds[target])
			efd = m->msix_efds[target];
	} else if (m->msi_enabled && m->msi_efd) {
		efd = m->msi_efd;
	} else if (m->intx_efd) {
		efd = m->intx_efd;
	}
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

bool mdev_hw_admitted_locked(struct vgpu_rs_mdev *m)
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

/* Acquire a real driver-owned FOLL_PIN via Linux >= 6.13 folio_add_pins() BEFORE
 * installing any DMA mapping, rejecting reserved/zone-device/zero/unpinned
 * pages upfront so catastrophic PF-stop failure can discharge VFIO's external
 * pin without losing Linux DMA-pin semantics (Astra R11/R12 #10).
 * Kernels < 6.13 lack an exported FOLL_PIN acquisition API for an arbitrary
 * struct page; fail closed instead of downgrading to an ordinary refcount. */
static int mdev_acquire_drv_dma_pin(struct page *page)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
	struct folio *folio;

	if (!page || PageReserved(page) || is_zone_device_page(page))
		return -EOPNOTSUPP;
	folio = page_folio(page);
	if (is_zero_folio(folio) || !folio_maybe_dma_pinned(folio))
		return -EOPNOTSUPP;
	return folio_add_pins(folio, 1);
#else
	(void)page;
	return -EOPNOTSUPP;
#endif
}

static void mdev_release_drv_dma_pin(struct page *page)
{
	if (!page)
		return;
	unpin_user_page(page);
}

static void mdev_release_drv_dma_pins(struct page **pages, unsigned long npages)
{
	if (!pages || !npages)
		return;
	unpin_user_pages(pages, npages);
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

static void mdev_alloc_mem_clear_all_locked(struct vgpu_rs_mdev *m);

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
		memset(m->tsgs, 0, sizeof(m->tsgs));
		memset(m->set_pd3, 0, sizeof(m->set_pd3));
		mdev_alloc_mem_clear_all_locked(m);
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
	smp_store_release(&m->bar1_has_pt_overlap, false);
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
		hlist_del(&pt->dma_hnode);
		list_del(&pt->lnode);
		mdev_pt_free_shadow_root(d, pt);
		if (pt->cpu)
			dma_free_coherent(&d->pdev->dev, 4096, pt->cpu, pt->dma);
		kfree(pt->gcopy);
		kfree(pt);
	}
	m->vas_fast_epoch++;
	/* Dispose all active/confirmed/unresolved shadow channels BEFORE freeing
	 * the shared shadow_pd0 page so no shadow detach ever touches freed memory. */
	mdev_dispose_all_shadows_locked(m, true, true);
	if (m->shadow_pd0_cpu) {
		dma_free_coherent(&d->pdev->dev, PAGE_SIZE, m->shadow_pd0_cpu, m->shadow_pd0_dma);
		m->shadow_pd0_cpu = NULL;
		m->shadow_pd0_dma = 0;
		kfree(m->shadow_pd0_qnode);
		m->shadow_pd0_qnode = NULL;
		bitmap_zero(m->shadow_slot_bm, VGPU_CE_SHADOW_SLOT_COUNT);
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
	smp_store_release(&m->bar1_has_pt_overlap, false);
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
		rb_erase(&pe->rb, &m->pin_rb);
		hlist_del(&pe->hnode);
		list_del(&pe->lnode);
		dma_unmap_page(&d->pdev->dev, pe->dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
		mdev_release_drv_dma_pin(pe->page);
		vfio_unpin_pages(&m->vdev, pe->iova, 1);
		kfree(pe);
	}
	m->pin_rb = RB_ROOT;
	m->pin_count = 0;
	list_for_each_entry_safe(re, re_tmp, &m->run_list, lnode) {
		u32 off = 0;
		rb_erase(&re->rb, &m->run_rb);
		if (re->is_var_run)
			list_del(&re->vnode);
		else
			hlist_del(&re->hnode);
		list_del(&re->lnode);
		dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
		sg_free_table(&re->sgt);
		if (re->pages && re->npages > 0u)
			mdev_release_drv_dma_pins(re->pages, re->npages);
		while (off < re->npages) {
			u32 step = min_t(u32, re->npages - off, 512u);
			vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
			off += step;
		}
		kvfree(re->pages);
		kfree(re);
	}
	m->run_rb = RB_ROOT;
	m->run_count = 0;
	m->var_run_count = 0;
	list_for_each_entry_safe(ce, ce_tmp, &m->contig_list, lnode) {
		list_del(&ce->lnode);
		if (ce->cpu)
			dma_free_coherent(&d->pdev->dev, ce->size, ce->cpu, ce->dma);
		kfree(ce);
	}
	m->contig_buf_count = 0;
	list_for_each_entry_safe(me, me_tmp, &m->meta_pin_list, lnode) {
		rb_erase(&me->rb, &m->meta_pin_rb);
		hlist_del(&me->hnode);
		list_del(&me->lnode);
		vfio_unpin_pages(&m->vdev, me->iova, 1);
		kfree(me);
	}
	m->meta_pin_rb = RB_ROOT;
	m->meta_pin_count = 0;
	mutex_unlock(&m->pin_lock);
	if (m->rel_fsm && vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_VAS_FREED) {
		if (vgpu_release_step(m->rel_fsm, VGPU_REL_OP_MARK_SYS_UNPINNED, 1) != VGPU_OK) {
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
		}
	}
}

static u32 mdev_alloc_mem_ho_hash(u32 hc, u32 ho)
{
	return ((hc ^ (ho * 0x9e3779b1u)) >> 4) & 4095u;
}

static u32 mdev_alloc_mem_hp_hash(u32 hc, u32 hp)
{
	return ((hc ^ (hp * 0x9e3779b1u)) >> 4) & 255u;
}

static inline u64 vgpu_am_node_hi(struct vgpu_alloc_mem_entry *ae)
{
	return ae->hi;
}

RB_DECLARE_CALLBACKS_MAX(static, vgpu_am_rb_cb, struct vgpu_alloc_mem_entry, rb,
			 u64, subtree_max_hi, vgpu_am_node_hi);

void mdev_alloc_mem_insert_locked(struct vgpu_rs_mdev *m, struct vgpu_alloc_mem_entry *ae)
{
	struct rb_node **link = &m->alloc_mem_rb.rb_node;
	struct rb_node *parent = NULL;

	lockdep_assert_held(&m->chan_lock);
	ae->subtree_max_hi = ae->hi;
	while (*link) {
		struct vgpu_alloc_mem_entry *cur =
			rb_entry(*link, struct vgpu_alloc_mem_entry, rb);
		parent = *link;
		if (ae->hi > cur->subtree_max_hi)
			cur->subtree_max_hi = ae->hi;
		if (ae->lo < cur->lo)
			link = &(*link)->rb_left;
		else
			link = &(*link)->rb_right;
	}
	rb_link_node(&ae->rb, parent, link);
	rb_insert_augmented(&ae->rb, &m->alloc_mem_rb, &vgpu_am_rb_cb);
	hlist_add_head(&ae->ho_hnode, &m->alloc_mem_ht[mdev_alloc_mem_ho_hash(ae->hc, ae->ho)]);
	hlist_add_head(&ae->hp_hnode, &m->alloc_mem_hp_ht[mdev_alloc_mem_hp_hash(ae->hc, ae->hp)]);
	list_add_tail(&ae->lnode, &m->alloc_mem_list);
	m->alloc_mem_count++;
}

void mdev_alloc_mem_remove_locked(struct vgpu_rs_mdev *m, struct vgpu_alloc_mem_entry *ae)
{
	lockdep_assert_held(&m->chan_lock);
	rb_erase_augmented(&ae->rb, &m->alloc_mem_rb, &vgpu_am_rb_cb);
	hlist_del(&ae->ho_hnode);
	hlist_del(&ae->hp_hnode);
	list_del(&ae->lnode);
	if (m->alloc_mem_count > 0u)
		m->alloc_mem_count--;
}

struct vgpu_alloc_mem_entry *mdev_alloc_mem_find_locked(struct vgpu_rs_mdev *m, u32 hc, u32 ho)
{
	u32 bkt = mdev_alloc_mem_ho_hash(hc, ho);
	struct vgpu_alloc_mem_entry *ae;

	lockdep_assert_held(&m->chan_lock);
	hlist_for_each_entry(ae, &m->alloc_mem_ht[bkt], ho_hnode) {
		if (ae->hc == hc && ae->ho == ho)
			return ae;
	}
	return NULL;
}

static void mdev_alloc_mem_clear_all_locked(struct vgpu_rs_mdev *m)
{
	struct vgpu_alloc_mem_entry *ae, *ae_tmp;
	u32 hi;

	lockdep_assert_held(&m->chan_lock);
	list_for_each_entry_safe(ae, ae_tmp, &m->alloc_mem_list, lnode) {
		list_del(&ae->lnode);
		kfree(ae);
	}
	for (hi = 0; hi < ARRAY_SIZE(m->alloc_mem_ht); hi++)
		INIT_HLIST_HEAD(&m->alloc_mem_ht[hi]);
	for (hi = 0; hi < ARRAY_SIZE(m->alloc_mem_hp_ht); hi++)
		INIT_HLIST_HEAD(&m->alloc_mem_hp_ht[hi]);
	m->alloc_mem_rb = RB_ROOT;
	m->alloc_mem_count = 0u;
}

/* O(log N + K) augmented interval-tree search collecting ALLOC_MEMORY entries
 * whose exact pinned GPA ranges overlap [rel_lo .. rel_hi). */
static u32 mdev_alloc_mem_collect_overlaps_locked(struct vgpu_rs_mdev *m,
						  u64 rel_lo, u64 rel_hi,
						  struct vgpu_alloc_mem_entry **out,
						  u32 cap)
{
	struct rb_node *stk[64];
	u32 top = 0, cnt = 0;

	lockdep_assert_held(&m->chan_lock);
	if (!m->alloc_mem_rb.rb_node)
		return 0;
	stk[top++] = m->alloc_mem_rb.rb_node;
	while (top > 0 && cnt < cap) {
		struct rb_node *n = stk[--top];
		struct vgpu_alloc_mem_entry *ae =
			rb_entry(n, struct vgpu_alloc_mem_entry, rb);

		if (ae->subtree_max_hi <= rel_lo)
			continue;
		if (n->rb_right && ae->lo < rel_hi && top < ARRAY_SIZE(stk)) {
			struct vgpu_alloc_mem_entry *rc =
				rb_entry(n->rb_right, struct vgpu_alloc_mem_entry, rb);
			if (rc->subtree_max_hi > rel_lo)
				stk[top++] = n->rb_right;
		}
		if (n->rb_left && top < ARRAY_SIZE(stk)) {
			struct vgpu_alloc_mem_entry *lc =
				rb_entry(n->rb_left, struct vgpu_alloc_mem_entry, rb);
			if (lc->subtree_max_hi > rel_lo)
				stk[top++] = n->rb_left;
		}
		if (mdev_interval_overlaps(ae->lo, ae->hi, rel_lo, rel_hi)) {
			bool ov = false;
			if (ae->pin_ovf || ae->pin_cnt == 0u) {
				ov = true;
			} else {
				u32 pk;
				for (pk = 0; pk < ae->pin_cnt && pk < ARRAY_SIZE(ae->pin_lo); pk++) {
					if (mdev_interval_overlaps(ae->pin_lo[pk], ae->pin_hi[pk],
								   rel_lo, rel_hi)) {
						ov = true;
						break;
					}
				}
			}
			if (ov)
				out[cnt++] = ae;
		}
	}
	return cnt;
}

/* O(log N) disjoint interval RB-tree helpers under pin_lock */
struct vgpu_run_entry *mdev_run_rb_find_locked(struct vgpu_rs_mdev *m, u64 iova)
{
	struct rb_node *n = m->run_rb.rb_node;

	lockdep_assert_held(&m->pin_lock);
	while (n) {
		struct vgpu_run_entry *re = rb_entry(n, struct vgpu_run_entry, rb);
		u64 r_end = re->iova + ((u64)re->npages << 12);

		if (iova < re->iova)
			n = n->rb_left;
		else if (iova >= r_end)
			n = n->rb_right;
		else
			return re;
	}
	return NULL;
}

static struct vgpu_run_entry *mdev_run_rb_first_overlap_locked(struct vgpu_rs_mdev *m,
							       u64 lo, u64 hi)
{
	struct rb_node *n = m->run_rb.rb_node;
	struct vgpu_run_entry *best = NULL;

	lockdep_assert_held(&m->pin_lock);
	while (n) {
		struct vgpu_run_entry *re = rb_entry(n, struct vgpu_run_entry, rb);
		u64 r_end = re->iova + ((u64)re->npages << 12);

		if (r_end > lo) {
			if (re->iova < hi)
				best = re;
			n = n->rb_left;
		} else {
			n = n->rb_right;
		}
	}
	return best;
}

static bool mdev_run_rb_overlaps_locked(struct vgpu_rs_mdev *m, u64 lo, u64 hi)
{
	return mdev_run_rb_first_overlap_locked(m, lo, hi) != NULL;
}

static void mdev_run_rb_insert_locked(struct vgpu_rs_mdev *m, struct vgpu_run_entry *re)
{
	struct rb_node **link = &m->run_rb.rb_node;
	struct rb_node *parent = NULL;

	lockdep_assert_held(&m->pin_lock);
	while (*link) {
		struct vgpu_run_entry *cur = rb_entry(*link, struct vgpu_run_entry, rb);
		parent = *link;
		if (re->iova < cur->iova)
			link = &(*link)->rb_left;
		else
			link = &(*link)->rb_right;
	}
	rb_link_node(&re->rb, parent, link);
	rb_insert_color(&re->rb, &m->run_rb);
}

static struct vgpu_pin_entry *mdev_pin_rb_first_overlap_locked(struct vgpu_rs_mdev *m,
							       u64 lo, u64 hi)
{
	struct rb_node *n = m->pin_rb.rb_node;
	struct vgpu_pin_entry *best = NULL;

	lockdep_assert_held(&m->pin_lock);
	while (n) {
		struct vgpu_pin_entry *pe = rb_entry(n, struct vgpu_pin_entry, rb);

		if (pe->iova + PAGE_SIZE > lo) {
			if (pe->iova < hi)
				best = pe;
			n = n->rb_left;
		} else {
			n = n->rb_right;
		}
	}
	return best;
}

static bool mdev_pin_rb_overlaps_locked(struct vgpu_rs_mdev *m, u64 lo, u64 hi)
{
	return mdev_pin_rb_first_overlap_locked(m, lo, hi) != NULL;
}

static void mdev_pin_rb_insert_locked(struct vgpu_rs_mdev *m, struct vgpu_pin_entry *pe)
{
	struct rb_node **link = &m->pin_rb.rb_node;
	struct rb_node *parent = NULL;

	lockdep_assert_held(&m->pin_lock);
	while (*link) {
		struct vgpu_pin_entry *cur = rb_entry(*link, struct vgpu_pin_entry, rb);
		parent = *link;
		if (pe->iova < cur->iova)
			link = &(*link)->rb_left;
		else
			link = &(*link)->rb_right;
	}
	rb_link_node(&pe->rb, parent, link);
	rb_insert_color(&pe->rb, &m->pin_rb);
}

static struct vgpu_meta_pin_entry *mdev_meta_pin_rb_first_overlap_locked(struct vgpu_rs_mdev *m,
									 u64 lo, u64 hi)
{
	struct rb_node *n = m->meta_pin_rb.rb_node;
	struct vgpu_meta_pin_entry *best = NULL;

	lockdep_assert_held(&m->pin_lock);
	while (n) {
		struct vgpu_meta_pin_entry *me = rb_entry(n, struct vgpu_meta_pin_entry, rb);

		if (me->iova + PAGE_SIZE > lo) {
			if (me->iova < hi)
				best = me;
			n = n->rb_left;
		} else {
			n = n->rb_right;
		}
	}
	return best;
}

void mdev_meta_pin_rb_insert_locked(struct vgpu_rs_mdev *m, struct vgpu_meta_pin_entry *me)
{
	struct rb_node **link = &m->meta_pin_rb.rb_node;
	struct rb_node *parent = NULL;

	lockdep_assert_held(&m->pin_lock);
	while (*link) {
		struct vgpu_meta_pin_entry *cur = rb_entry(*link, struct vgpu_meta_pin_entry, rb);
		parent = *link;
		if (me->iova < cur->iova)
			link = &(*link)->rb_left;
		else
			link = &(*link)->rb_right;
	}
	rb_link_node(&me->rb, parent, link);
	rb_insert_color(&me->rb, &m->meta_pin_rb);
}

void mdev_meta_pin_rb_erase_locked(struct vgpu_rs_mdev *m, struct vgpu_meta_pin_entry *me)
{
	lockdep_assert_held(&m->pin_lock);
	rb_erase(&me->rb, &m->meta_pin_rb);
}

int mdev_pin_gpa_ex(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma,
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
	/* Fast path 1b: O(log N) hit in IOMMU-coalesced span RB-tree (0FB / virtio-iommu) */
	if (m->var_run_count > 0u) {
		re = mdev_run_rb_find_locked(m, iova);
		if (re) {
			u64 r_end = re->iova + ((u64)re->npages << 12);
			if (record_alloc && m->rpc_alloc_inflight)
				mdev_rpc_note_alloc_sys_range_locked(m, iova, PAGE_SIZE);
			*out_dma = (u64)re->dma + (gpa - re->iova);
			if (out_in_2m_run)
				*out_in_2m_run = (re->iova <= base2m &&
						  r_end >= base2m + (2ULL << 20));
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
	 * Skip on 0FB guests (which use virtio-iommu dynamic 4 KiB IOVA packing so
	 * speculative 2 MiB pinning would entangle ephemeral DMA unmaps with
	 * unrelated channel buffers), when overlapping an existing run_rb span, or
	 * when overlapping an active VFIO unmap invalidation window (Astra R8 #10). */
	if (!mdev_is_zero_fb(m) &&
	    !mdev_run_rb_overlaps_locked(m, base2m, base2m + (2ULL << 20)) &&
	    !(m->unmap_inval_active &&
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
									mdev_run_rb_insert_locked(m, re);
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
					mdev_release_drv_dma_pins(pages, drv_pinned);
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
	mdev_pin_rb_insert_locked(m, pe);
	m->pin_count++;
	if (record_alloc && m->rpc_alloc_inflight)
		mdev_rpc_note_alloc_sys_range_locked(m, iova, PAGE_SIZE);
	*out_dma = (u64)dma + pg_off;
	if (out_in_2m_run)
		*out_in_2m_run = false;
	mutex_unlock(&m->pin_lock);
	return 0;
}

int mdev_pin_gpa(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma)
{
	return mdev_pin_gpa_ex(m, gpa, out_dma, NULL, false);
}

int mdev_pin_gpa_alloc(struct vgpu_rs_mdev *m, u64 gpa, u64 *out_dma)
{
	return mdev_pin_gpa_ex(m, gpa, out_dma, NULL, true);
}

int mdev_alloc_host_inst(struct vgpu_rs_mdev *m, u64 gpa, u64 size, u64 *out_dma)
{
	struct vgpu_rs_dev *d = m ? m->parent : NULL;
	struct vgpu_contig_entry *ce;
	size_t alloc_sz;
	void *cpu;
	dma_addr_t dma = 0;

	(void)gpa;
	if (!m || !d || !d->pdev || !out_dma || !gpa || !size || size > (1ULL << 20))
		return -EINVAL;
	mutex_lock(&m->pin_lock);
	if (m->contig_buf_count >= VGPU_MDEV_MAX_CONTIG_BUFS ||
	    m->rpc_alloc_host_inst_cnt >= ARRAY_SIZE(m->rpc_alloc_host_inst_dma)) {
		mutex_unlock(&m->pin_lock);
		return -ENOSPC;
	}
	mutex_unlock(&m->pin_lock);

	alloc_sz = PAGE_ALIGN((size_t)size);
	cpu = dma_alloc_coherent(&d->pdev->dev, alloc_sz, &dma, GFP_KERNEL);
	if (!cpu)
		return -ENOMEM;
	/* Build hardware RAMIN/RAMFC strictly from zero (never copy untrusted guest
	 * bytes that could smuggle subcontext PDBs or SC_PDB_VALID). Mark all 64
	 * subcontext PDB entries INVALID (0x1 at 0x2a0 + i*16) when size covers RAMIN. */
	memset(cpu, 0, alloc_sz);
	if (alloc_sz >= 0x6a0u) {
		u32 sci;
		for (sci = 0; sci < 64u; sci++) {
			u32 inv = 0x00000001u;
			memcpy((u8 *)cpu + 0x2a0u + sci * 16u, &inv, 4u);
		}
	}
	dma_wmb();
	ce = kzalloc(sizeof(*ce), GFP_KERNEL);
	if (!ce) {
		dma_free_coherent(&d->pdev->dev, alloc_sz, cpu, dma);
		return -ENOMEM;
	}
	ce->cpu = cpu;
	ce->dma = dma;
	ce->size = alloc_sz;
	mutex_lock(&m->pin_lock);
	if (m->contig_buf_count >= VGPU_MDEV_MAX_CONTIG_BUFS ||
	    m->rpc_alloc_host_inst_cnt >= ARRAY_SIZE(m->rpc_alloc_host_inst_dma)) {
		mutex_unlock(&m->pin_lock);
		kfree(ce);
		dma_free_coherent(&d->pdev->dev, alloc_sz, cpu, dma);
		return -ENOSPC;
	}
	list_add_tail(&ce->lnode, &m->contig_list);
	m->contig_buf_count++;
	m->rpc_alloc_host_inst_dma[m->rpc_alloc_host_inst_cnt++] = (u64)dma;
	mutex_unlock(&m->pin_lock);
	*out_dma = (u64)dma;
	return 0;
}

void mdev_free_contig_by_dma(struct vgpu_rs_mdev *m, u64 dma)
{
	struct vgpu_rs_dev *d = m ? m->parent : NULL;
	struct vgpu_contig_entry *ce, *tmp, *found = NULL;

	if (!m || !d || !d->pdev || !dma)
		return;
	mutex_lock(&m->pin_lock);
	list_for_each_entry_safe(ce, tmp, &m->contig_list, lnode) {
		if ((u64)ce->dma == dma) {
			list_del(&ce->lnode);
			if (m->contig_buf_count > 0u)
				m->contig_buf_count--;
			found = ce;
			break;
		}
	}
	mutex_unlock(&m->pin_lock);
	if (found) {
		dma_free_coherent(&d->pdev->dev, found->size, found->cpu, found->dma);
		kfree(found);
	}
}

void *mdev_find_contig_cpu_by_dma(struct vgpu_rs_mdev *m, u64 dma, size_t *out_sz)
{
	struct vgpu_contig_entry *ce;
	void *cpu = NULL;

	if (!m || !dma)
		return NULL;
	mutex_lock(&m->pin_lock);
	list_for_each_entry(ce, &m->contig_list, lnode) {
		if ((u64)ce->dma == dma) {
			cpu = ce->cpu;
			if (out_sz)
				*out_sz = ce->size;
			break;
		}
	}
	mutex_unlock(&m->pin_lock);
	return cpu;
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
	if (m->contig_buf_count >= VGPU_MDEV_MAX_CONTIG_BUFS) {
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

/* Coalesce an arbitrary multi-page guest span [first_pg .. first_pg + npages*4K)
 * directly through the host IOMMU (SMMUv3 / AMD-Vi / VT-d) into ONE contiguous
 * host DMA address pointing at the exact guest RAM pages (zero bounce copy!).
 * Returns 0 on contiguous IOMMU mapping, -EBUSY/-ENODEV on unmap/closed state,
 * or -EAGAIN when the host IOMMU does not coalesce scatter-gather segments. */
int mdev_pin_span_iommu(struct vgpu_rs_mdev *m, u64 first_pg, u32 npages,
			bool record_alloc, u64 *out_dma)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_run_entry *re;
	struct page **pages = NULL;
	u64 span_bytes = (u64)npages << 12;
	u64 span_end = first_pg + span_bytes;
	u32 pinned = 0u, drv_pinned = 0u, off;
	dma_addr_t dma;
	int rc;

	if (npages <= 1u || npages > 16384u || span_end <= first_pg)
		return -EAGAIN;
	if (atomic_read(&m->open_count) <= 0 ||
	    READ_ONCE(d->pf_fatal_reset) ||
	    READ_ONCE(d->pf_stop_state) != VGPU_PF_STOP_RUNNING)
		return -ENODEV;

	mutex_lock(&m->pin_lock);
	if (m->unmap_inval_active &&
	    mdev_interval_overlaps(first_pg, span_end, m->unmap_inval_lo, m->unmap_inval_hi)) {
		mutex_unlock(&m->pin_lock);
		return -EBUSY;
	}
	re = mdev_run_rb_find_locked(m, first_pg);
	if (re) {
		u64 r_end = re->iova + ((u64)re->npages << 12);
		if (span_end <= r_end) {
			if (record_alloc && m->rpc_alloc_inflight)
				mdev_rpc_note_alloc_sys_range_locked(m, first_pg, span_bytes);
			if (out_dma)
				*out_dma = (u64)re->dma + (first_pg - re->iova);
			mutex_unlock(&m->pin_lock);
			return 0;
		}
		mutex_unlock(&m->pin_lock);
		return -EAGAIN;
	}
	if (mdev_run_rb_overlaps_locked(m, first_pg, span_end) ||
	    mdev_pin_rb_overlaps_locked(m, first_pg, span_end)) {
		mutex_unlock(&m->pin_lock);
		return -EAGAIN;
	}
	if (m->var_run_count >= 65536u) {
		mutex_unlock(&m->pin_lock);
		return -EAGAIN;
	}
	pages = kvmalloc_array(npages, sizeof(struct page *), GFP_KERNEL);
	if (!pages) {
		mutex_unlock(&m->pin_lock);
		return -EAGAIN;
	}
	while (pinned < npages) {
		u32 step = min_t(u32, npages - pinned, 512u);
		rc = vfio_pin_pages(&m->vdev, first_pg + ((u64)pinned << 12),
				    step, IOMMU_READ | IOMMU_WRITE, pages + pinned);
		if (rc <= 0)
			break;
		pinned += (u32)rc;
	}
	if (pinned != npages)
		goto err_unpin;
	while (drv_pinned < npages) {
		if (mdev_acquire_drv_dma_pin(pages[drv_pinned]) != 0)
			break;
		drv_pinned++;
	}
	if (drv_pinned != npages)
		goto err_unpin;
	re = kzalloc(sizeof(*re), GFP_KERNEL);
	if (!re)
		goto err_unpin;
	rc = sg_alloc_table_from_pages(&re->sgt, pages, npages, 0,
				       (unsigned long)span_bytes, GFP_KERNEL);
	if (rc) {
		kfree(re);
		goto err_unpin;
	}
	rc = dma_map_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
	if (rc) {
		sg_free_table(&re->sgt);
		kfree(re);
		goto err_unpin;
	}
	dma = sg_dma_address(re->sgt.sgl);
	if (re->sgt.nents != 1 || sg_dma_len(re->sgt.sgl) != span_bytes ||
	    ((u64)dma & 0xfffULL) != 0ULL || ((u64)dma >> 56) != 0ULL) {
		dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
		sg_free_table(&re->sgt);
		kfree(re);
		goto err_unpin;
	}
	INIT_HLIST_NODE(&re->hnode);
	re->is_var_run = true;
	re->iova = first_pg;
	re->npages = npages;
	re->pages = pages;
	re->dma = dma;
	list_add_tail(&re->lnode, &m->run_list);
	list_add_tail(&re->vnode, &m->var_run_list);
	mdev_run_rb_insert_locked(m, re);
	m->run_count++;
	m->var_run_count++;
	if (npages >= 16u)
		atomic64_inc(&m->prof_large_sys_ok);
	if (record_alloc && m->rpc_alloc_inflight)
		mdev_rpc_note_alloc_sys_range_locked(m, first_pg, span_bytes);
	if (out_dma)
		*out_dma = (u64)dma;
	mutex_unlock(&m->pin_lock);
	return 0;

err_unpin:
	if (drv_pinned > 0u)
		mdev_release_drv_dma_pins(pages, drv_pinned);
	off = 0u;
	while (off < pinned) {
		u32 step = min_t(u32, pinned - off, 512u);
		vfio_unpin_pages(&m->vdev, first_pg + ((u64)off << 12), step);
		off += step;
	}
	kvfree(pages);
	mutex_unlock(&m->pin_lock);
	return -EAGAIN;
}

int mdev_pin_contig_or_dma(struct vgpu_rs_mdev *m, u64 gpa, u64 size,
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

	/* Prefer direct IOMMU scatter-gather coalescing for multi-page spans so both
	 * physical descriptors (PROMOTE_CTX / ALLOC_MEMORY) and VAS PTEs hit the exact
	 * same guest RAM pages with zero disconnected bounce buffer! */
	if (npages > 1ULL && npages <= 16384ULL) {
		rc = mdev_pin_span_iommu(m, first_pg, (u32)npages, record_alloc, &hpa0);
		if (rc == 0) {
			*out_dma = hpa0 + pg_off;
			return 0;
		}
		if (rc == -EBUSY || rc == -ENODEV)
			return rc;
	}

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
		if (size > (64ULL << 20) || !tag ||
		    strcmp(tag, "userd") == 0 || strcmp(tag, "errn") == 0 ||
		    READ_ONCE(m->rpc_alloc_is_mem))
			return -ENOMEM;
		if (atomic_read(&m->open_count) <= 0)
			return -EIO;
		ce = mdev_alloc_contig_dma_entry(m, (size_t)size);
		if (!ce) {
			/* Never fall back to non-contiguous hpa0 on allocation failure (Astra #10). */
			pr_warn("vgpu_rs[vm%u]: %s non-contig SYSMEM sz=0x%llx coherent alloc FAILED\n",
				m->vm_id, tag, size);
			return -ENOMEM;
		}
		/* Copy existing guest bytes into coherent bounce buffer */
		if (vfio_dma_rw(&m->vdev, gpa, ce->cpu, (size_t)size, false) != 0) {
			u64 ce_dma = (u64)ce->dma;
			mdev_free_contig_by_dma(m, ce_dma);
			return -EIO;
		}
		*out_dma = (u64)ce->dma;
		return 0;
	}
	*out_dma = hpa0 + pg_off;
	return 0;
}

/* Unified checked drain & teardown sequence shared by reset, implicit driver
 * reload, VFIO close, and final mdev remove (Astra Round-2 #4 & R6 #4):
 * Returns true iff admission closed, active hw ops drained, root clients freed,
 * and unpin completed cleanly without quarantine; returns false on drain timeout
 * or quarantine so callers (reset/reload) do NOT perform destructive cleanup. */
bool mdev_quiesce_and_unpin(struct vgpu_rs_mdev *m, bool restart_session)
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
				(void)mdev_release_init_vm(m);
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
		(void)mdev_release_init_vm(m);
	}
	clean_ok = !m->teardown_quarantined &&
		   (!m->rel_fsm || vgpu_release_is_quarantined(m->rel_fsm) == 0u);
	mutex_unlock(&m->chan_lock);
	return clean_ok;
}

/* Reopen admission ONLY AFTER caller finishes BAR1/TSG/queue cleanup, and report
 * whether admission actually reopened cleanly (Astra R7/R9 #4). */
bool mdev_restart_admission_after_reset(struct vgpu_rs_mdev *m)
{
	bool reopened;

	mutex_lock(&m->chan_lock);
	if (!m->teardown_quarantined && !READ_ONCE(m->parent->pf_fatal_reset) &&
	    m->rel_fsm && vgpu_release_can_restart_same_owner(m->rel_fsm) == 1u) {
		(void)mdev_release_init_vm(m);
	}
	reopened = !m->teardown_quarantined && !READ_ONCE(m->parent->pf_fatal_reset) &&
		   (!m->rel_fsm || vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_ACTIVE);
	mutex_unlock(&m->chan_lock);
	return reopened;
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
			(void)mdev_release_init_vm(m);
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
		m->pending_gb202_cot = false;
		WRITE_ONCE(m->pending_rmargs_gpa, 0ULL);
		WRITE_ONCE(m->reset_done_gen, m->reset_req_gen);
		WRITE_ONCE(m->reset_ok_gen, m->reset_req_gen);
		m->reset_quarantined = false;
		spin_unlock_irqrestore(&m->bar0_lock, flags);
		WRITE_ONCE(m->queue_linked, false);
		m->emul_golden_hc = 0;
		m->emul_golden_ho = 0;
		m->split_rem = 0;
		m->xp_cya1_init = false;
		atomic_set(&m->doorbell_seen, 0);
		spin_lock_irqsave(&m->bar_root_lock, flags);
		m->bar1_revoked = false;
		m->bar1_pd3e = 0;
		m->bar1_pd3e_from_base = false;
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
	smp_store_release(&m->bar1_has_pt_overlap, false);
	list_for_each_entry(pt, &m->pt_list, lnode) {
		if (pt->cpu)
			memset(pt->cpu, 0, 4096);
		pt->dirty = true;
		pt->child_dirty = true;
		pt->hash_valid = false;
	}
	WRITE_ONCE(m->pt_mirror_gen, m->pt_mirror_gen + 1ULL);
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

struct vgpu_unmap_dma_span {
	u64 lo;
	u64 hi;
};

static int vgpu_unmap_dma_span_cmp(const void *a, const void *b)
{
	const struct vgpu_unmap_dma_span *sa = a;
	const struct vgpu_unmap_dma_span *sb = b;

	if (sa->lo < sb->lo)
		return -1;
	if (sa->lo > sb->lo)
		return 1;
	if (sa->hi < sb->hi)
		return -1;
	if (sa->hi > sb->hi)
		return 1;
	return 0;
}

static bool mdev_hdma_hits_unmap_spans(u64 hdma, u64 len,
				       u64 bbox_lo, u64 bbox_hi,
				       const struct vgpu_unmap_dma_span *spans,
				       size_t cnt, bool sorted, bool ovf_fallback)
{
	u64 h_hi;
	size_t l, r, i;

	if (!len || hdma > U64_MAX - len)
		return true;
	if (cnt == 0 && !ovf_fallback)
		return false;
	h_hi = hdma + len;
	if (h_hi <= bbox_lo || hdma >= bbox_hi)
		return false;
	if (ovf_fallback)
		return true;
	if (!sorted) {
		for (i = 0; i < cnt; i++) {
			if (hdma < spans[i].hi && spans[i].lo < h_hi)
				return true;
		}
		return false;
	}
	l = 0;
	r = cnt;
	while (l < r) {
		size_t mid = l + ((r - l) >> 1);
		if (spans[mid].hi <= hdma)
			l = mid + 1;
		else
			r = mid;
	}
	return l < cnt && spans[l].lo < h_hi;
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
	struct vgpu_pin_entry *pe;
	struct vgpu_run_entry *re;
	struct vgpu_ce_shadow_chan *sc;
	struct vgpu_unmap_dma_span fixed[32];
	struct vgpu_unmap_dma_span *dyn = NULL;
	const struct vgpu_unmap_dma_span *spans = fixed;
	u64 bbox_lo = U64_MAX, bbox_hi = 0ULL;
	size_t total = 0, span_cnt = 0;
	bool spans_sorted = false, ovf_fallback = false;
	u64 cleared_ptes = 0ULL;
	u32 surviving_sh = 0u, ci, pt_iter = 0u;
	bool cleared_upper_dir = false;
	bool flush_ok;

	lockdep_assert_held(&m->chan_lock);
	lockdep_assert_held(&m->pt_lock);
	lockdep_assert_held(&m->pin_lock);

	/* Pre-collect the host DMA spans covered by [rel_lo .. rel_hi) in O(log N + K)
	 * via pin_rb / run_rb so partial VFIO unmaps never linearly scan tens of
	 * thousands of unrelated pins or 0FB var_runs. */
	for (pe = mdev_pin_rb_first_overlap_locked(m, rel_lo, rel_hi); pe != NULL; ) {
		struct rb_node *next = rb_next(&pe->rb);
		u64 lo, hi;

		if (pe->iova >= rel_hi)
			break;
		lo = (u64)pe->dma;
		hi = lo + PAGE_SIZE;
		if (lo < bbox_lo)
			bbox_lo = lo;
		if (hi > bbox_hi)
			bbox_hi = hi;
		if (total < ARRAY_SIZE(fixed)) {
			fixed[total].lo = lo;
			fixed[total].hi = hi;
		}
		total++;
		pe = next ? rb_entry(next, struct vgpu_pin_entry, rb) : NULL;
	}
	for (re = mdev_run_rb_first_overlap_locked(m, rel_lo, rel_hi); re != NULL; ) {
		struct rb_node *next = rb_next(&re->rb);
		u64 lo, hi;

		if (re->iova >= rel_hi)
			break;
		lo = (u64)re->dma;
		hi = lo + ((u64)re->npages << 12);
		if (lo < bbox_lo)
			bbox_lo = lo;
		if (hi > bbox_hi)
			bbox_hi = hi;
		if (total < ARRAY_SIZE(fixed)) {
			fixed[total].lo = lo;
			fixed[total].hi = hi;
		}
		total++;
		re = next ? rb_entry(next, struct vgpu_run_entry, rb) : NULL;
	}
	if (total <= ARRAY_SIZE(fixed)) {
		span_cnt = total;
	} else {
		dyn = kvmalloc_array(total, sizeof(*dyn), GFP_KERNEL);
		if (dyn) {
			size_t idx = 0, merged = 0, i;
			for (pe = mdev_pin_rb_first_overlap_locked(m, rel_lo, rel_hi); pe != NULL && idx < total; ) {
				struct rb_node *next = rb_next(&pe->rb);
				if (pe->iova >= rel_hi)
					break;
				dyn[idx].lo = (u64)pe->dma;
				dyn[idx].hi = (u64)pe->dma + PAGE_SIZE;
				idx++;
				pe = next ? rb_entry(next, struct vgpu_pin_entry, rb) : NULL;
			}
			for (re = mdev_run_rb_first_overlap_locked(m, rel_lo, rel_hi); re != NULL && idx < total; ) {
				struct rb_node *next = rb_next(&re->rb);
				if (re->iova >= rel_hi)
					break;
				dyn[idx].lo = (u64)re->dma;
				dyn[idx].hi = (u64)re->dma + ((u64)re->npages << 12);
				idx++;
				re = next ? rb_entry(next, struct vgpu_run_entry, rb) : NULL;
			}
			sort(dyn, idx, sizeof(*dyn), vgpu_unmap_dma_span_cmp, NULL);
			for (i = 0; i < idx; i++) {
				if (merged > 0 && dyn[i].lo <= dyn[merged - 1].hi) {
					if (dyn[i].hi > dyn[merged - 1].hi)
						dyn[merged - 1].hi = dyn[i].hi;
				} else {
					dyn[merged++] = dyn[i];
				}
			}
			spans = dyn;
			span_cnt = merged;
			spans_sorted = true;
		} else {
			/* OOM fallback: conservatively clear all PTEs within [bbox_lo..bbox_hi). */
			ovf_fallback = true;
		}
	}

	{
	bool has_meta_overlap = (mdev_meta_pin_rb_first_overlap_locked(m, rel_lo, rel_hi) != NULL);

	if (has_meta_overlap || span_cnt > 0 || ovf_fallback)
	list_for_each_entry(pt, &m->pt_list, lnode) {
		u8 glvl = pt->level & 0x7fu;
		u64 *ents = (u64 *)pt->cpu;

		if ((++pt_iter & 0xffu) == 0u)
			cond_resched();
		if (!ents)
			continue;
		if (has_meta_overlap && pt->guest_sys && (pt->guest_pa & ~0xfffULL) >= rel_lo &&
		    (pt->guest_pa & ~0xfffULL) < rel_hi) {
			memset(ents, 0, 4096);
			pt->hdma_min = U64_MAX;
			pt->hdma_max = 0ULL;
			pt->gcopy_valid = false;
			pt->dirty = true;
			pt->child_dirty = true;
			pt->hash_valid = false;
			mdev_propagate_child_dirty(pt);
			if ((glvl >= 1u && glvl <= 3u) || glvl == 6u)
				cleared_upper_dir = true;
			cleared_ptes++;
			continue;
		}
		if (span_cnt == 0 && !ovf_fallback)
			continue;
		if (pt->hdma_max <= bbox_lo || pt->hdma_min >= bbox_hi)
			continue;
		if (glvl == 4u || glvl == 5u) {
			u32 cnt = (glvl == 4u) ? 512u : 32u;
			u64 leaf_sz = (glvl == 4u) ? 0x1000ULL : 0x10000ULL;
			u32 idx;
			bool touched = false;
			bool is_v3 = mdev_is_v3(m);

			for (idx = 0; idx < cnt; idx++) {
				u64 e = ents[idx];
				if ((e & 1ULL) != 0ULL && ((e >> 1) & 3ULL) >= 2ULL) {
					u64 hdma = is_v3
						? (e & 0x000ffffffffff000ULL)
						: (((e >> 8) & 0x0fffffffffffULL) << 12);
					if (mdev_hdma_hits_unmap_spans(hdma, leaf_sz,
								       bbox_lo, bbox_hi,
								       spans, span_cnt,
								       spans_sorted, ovf_fallback)) {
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
			bool is_v3 = mdev_is_v3(m);

			for (idx = 0; idx < 512u; idx += 2u) {
				u64 e = ents[idx];
				if ((e & 1ULL) != 0ULL && ((e >> 1) & 3ULL) >= 2ULL) {
					u64 hdma = is_v3
						? (e & 0x000ffffffffff000ULL)
						: (((e >> 8) & 0x0fffffffffffULL) << 12);
					if (mdev_hdma_hits_unmap_spans(hdma, 2ULL << 20,
								       bbox_lo, bbox_hi,
								       spans, span_cnt,
								       spans_sorted, ovf_fallback)) {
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
	}
	kvfree(dyn);
	/* Refresh active shadowed channels' private PD1/PD2/PD3(/PD4) copies from the
	 * freshly-cleared shared directories under chan_lock -> pt_lock BEFORE
	 * the hardware MMU flush & backing release so removing a SYS-backed upper
	 * directory can never leave stale private directory entries reachable,
	 * while preserving adjacent unrelated translations and the immutable host
	 * shadow subtree (Astra PR #4 Round-3 #2). */
	if (cleared_upper_dir || cleared_ptes > 0ULL) {
		m->vas_fast_epoch++;
		WRITE_ONCE(m->pt_mirror_gen, m->pt_mirror_gen + 1ULL);
		list_for_each_entry(pt, &m->pt_list, lnode) {
			if (!pt->priv_vas_installed)
				continue;
			if (mdev_pt_sync_shared_shadow_root_locked(m, pt, pt->priv_is_v3, true) != 0)
				vgpu_ce_shadow_clear_shared_guest_vas(pt->priv_is_v3,
								      pt->priv_pd4_cpu,
								      pt->priv_pd3_cpu,
								      pt->priv_pd2_cpu,
								      pt->priv_pd1_cpu);
		}
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			struct vgpu_guest_chan *ch = &m->chans[ci];
			if (!ch->active || !ch->shadow || !ch->shadow->priv_vas_installed)
				continue;
			if (!m->shadow_pd0_cpu)
				vgpu_ce_shadow_clear_guest_vas(ch->shadow);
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
	{
		unsigned long pflags;
		spin_lock_irqsave(&m->pdb_lock, pflags);
		m->chan_hi_water = 0;
		bitmap_zero(m->inst_pdb_bloom, 4096);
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
		       !list_empty(&m->alloc_mem_list) ||
		       m->shadow_pd0_cpu != NULL ||
		       m->shadow_pd0_qnode != NULL ||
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
		hlist_del(&pt->dma_hnode);
		list_del(&pt->lnode);
		pt->meta_pin = NULL;
		if (allow_dma_release) {
			mdev_pt_free_shadow_root(d, pt);
			if (pt->cpu)
				dma_free_coherent(&d->pdev->dev, 4096, pt->cpu, pt->dma);
			kfree(pt->gcopy);
			kfree(pt);
		} else if (owner_ok) {
			if (pt->vas_nodes) {
				kvfree(pt->vas_nodes);
				pt->vas_nodes = NULL;
				pt->vas_node_cnt = 0;
				pt->vas_node_cap = 0;
				pt->vas_clean = false;
			}
			mdev_quarantine_pt_entry(pt);
		}
	}
	m->vas_fast_epoch++;
	/* Detach and dispose/quarantine all channel shadow references BEFORE freeing
	 * or quarantining m->shadow_pd0_cpu so detach never writes freed memory. */
	mdev_dispose_all_shadows_locked(m, allow_dma_release, owner_ok);
	if (m->shadow_pd0_cpu) {
		if (allow_dma_release) {
			dma_free_coherent(&d->pdev->dev, PAGE_SIZE, m->shadow_pd0_cpu, m->shadow_pd0_dma);
			m->shadow_pd0_cpu = NULL;
			m->shadow_pd0_dma = 0;
			kfree(m->shadow_pd0_qnode);
			m->shadow_pd0_qnode = NULL;
			bitmap_zero(m->shadow_slot_bm, VGPU_CE_SHADOW_SLOT_COUNT);
		} else {
			/* Quarantine: hand off to reclaimable global quarantine list so any
			 * unquiesced GPU fetch never hits freed host memory and confirmed PF
			 * stop can reclaim the coherent allocation without leaking it. */
			struct vgpu_contig_entry *qce = m->shadow_pd0_qnode;
			m->shadow_pd0_qnode = NULL;
			if (owner_ok && qce) {
				qce->cpu = m->shadow_pd0_cpu;
				qce->dma = m->shadow_pd0_dma;
				qce->size = PAGE_SIZE;
				mdev_quarantine_contig_entry(qce);
			} else {
				kfree(qce);
			}
			m->shadow_pd0_cpu = NULL;
			m->shadow_pd0_dma = 0;
		}
	} else if (m->shadow_pd0_qnode) {
		kfree(m->shadow_pd0_qnode);
		m->shadow_pd0_qnode = NULL;
	}
	list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
		list_del(&spre->lnode);
		kfree(spre->old_data);
		kfree(spre->data);
		kfree(spre);
	}
	m->pt_node_count = 0;
	m->has_sys_pt = false;
	smp_store_release(&m->bar1_has_pt_overlap, false);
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
		rb_erase(&pe->rb, &m->pin_rb);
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
	m->pin_rb = RB_ROOT;
	m->pin_count = 0;

	list_for_each_entry_safe(re, re_tmp, &m->run_list, lnode) {
		u32 off = 0;
		rb_erase(&re->rb, &m->run_rb);
		if (re->is_var_run)
			list_del(&re->vnode);
		else
			hlist_del(&re->hnode);
		list_del(&re->lnode);
		if (allow_dma_release) {
			dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
			sg_free_table(&re->sgt);
			if (re->pages && re->npages > 0u)
				mdev_release_drv_dma_pins(re->pages, re->npages);
			while (off < re->npages) {
				u32 step = min_t(u32, re->npages - off, 512u);
				vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
				discharged_pins += step;
				off += step;
			}
			kvfree(re->pages);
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
	m->run_rb = RB_ROOT;
	m->run_count = 0;
	m->var_run_count = 0;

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
		rb_erase(&me->rb, &m->meta_pin_rb);
		hlist_del(&me->hnode);
		list_del(&me->lnode);
		vfio_unpin_pages(&m->vdev, me->iova, 1);
		discharged_pins++;
		kfree(me);
		if (m->meta_pin_count > 0u)
			m->meta_pin_count--;
	}
	m->meta_pin_rb = RB_ROOT;
	m->meta_pin_count = 0;
	mdev_alloc_mem_clear_all_locked(m);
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
		u64 bar0_sz = mdev_bar0_size(m);
		if (off + count > bar0_sz || count > sizeof(tmp))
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
		if (mdev_is_zero_fb(m) || off + count > max_sz || count > sizeof(tmp))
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
		u64 bar0_sz = mdev_bar0_size(m);
		if (off + count > bar0_sz || count > sizeof(tmp))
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
		if (mdev_is_zero_fb(m) || off + count > max_sz || count > sizeof(tmp))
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
		info->size = mdev_bar0_size(m);
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		return 0;
	case VFIO_PCI_BAR1_REGION_INDEX:
		if (mdev_is_zero_fb(m)) {
			info->size = 0;
			info->flags = 0;
			return 0;
		}
		info->size = VGPU_MDEV_BAR1_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		if (d && d->bar1_hw_ready && m->bar1_slot < d->bar1_max_slots &&
		    mdev_bar1_mmap_end(m, d) > mdev_bar1_mmap_start(m))
			info->flags |= VFIO_REGION_INFO_FLAG_MMAP | VFIO_REGION_INFO_FLAG_CAPS;
		return 0;
	case VFIO_PCI_BAR3_REGION_INDEX:
		if (mdev_is_zero_fb(m)) {
			info->size = 0;
			info->flags = 0;
			return 0;
		}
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
	    d && d->bar1_hw_ready && m->bar1_slot < d->bar1_max_slots &&
	    mdev_bar1_mmap_end(m, d) > mdev_bar1_mmap_start(m)) {
		u64 mmap_start = mdev_bar1_mmap_start(m);
		u64 mmap_end = mdev_bar1_mmap_end(m, d);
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
				.offset = mmap_start,
				.size = mmap_end - mmap_start,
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
	{
		u32 max_irqs = (hdr.index == VFIO_PCI_MSIX_IRQ_INDEX) ? mdev_max_irqs(m) : 1u;
		if (hdr.index != VFIO_PCI_INTX_IRQ_INDEX &&
		    hdr.index != VFIO_PCI_MSI_IRQ_INDEX &&
		    hdr.index != VFIO_PCI_MSIX_IRQ_INDEX)
			return -EINVAL;
		if (hdr.count == 0 || hdr.start >= max_irqs ||
		    hdr.count > max_irqs - hdr.start)
			return -EINVAL;
	}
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
	if (hdr.index == VFIO_PCI_MSIX_IRQ_INDEX)
		mdev_msix_flush_pending(m);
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
		u64 reset_gen;

		spin_lock_irqsave(&m->bar0_lock, flags);
		vgpu_guest_bar0_reset(m->bar0_model);
		m->pending_gb202_cot = false;
		WRITE_ONCE(m->pending_rmargs_gpa, 0ULL);
		reset_gen = m->reset_req_gen + 1ULL;
		WRITE_ONCE(m->reset_req_gen, reset_gen);
		spin_unlock_irqrestore(&m->bar0_lock, flags);
		wake_up_interruptible(&m->gsp_wq);
		/* Complete reset synchronously waiting strictly for THIS request's
		 * generation (never satisfied by an earlier in-flight reset), with
		 * timeout exceeding the 5 s quiesce drain window, and always prioritize
		 * quarantined -EIO over -ETIMEDOUT (Astra #13, R3 #4, R6 #4). */
		{
			bool timed_out = false;
			u64 done_gen, ok_gen;
			bool quarantined;

			if (m->gsp_thread) {
				if (!wait_event_timeout(m->reset_wq,
							READ_ONCE(m->reset_done_gen) >= reset_gen,
							msecs_to_jiffies(7000)))
					timed_out = true;
			}
			spin_lock_irqsave(&m->bar0_lock, flags);
			done_gen = m->reset_done_gen;
			ok_gen = m->reset_ok_gen;
			quarantined = m->reset_quarantined;
			spin_unlock_irqrestore(&m->bar0_lock, flags);
			if (done_gen >= reset_gen)
				return (ok_gen >= reset_gen) ? 0 : -EIO;
			if (quarantined)
				return -EIO;
			mutex_lock(&m->chan_lock);
			quarantined = m->teardown_quarantined ||
				      (m->rel_fsm &&
				       vgpu_release_state(m->rel_fsm) == VGPU_REL_STATE_QUARANTINED);
			mutex_unlock(&m->chan_lock);
			if (quarantined)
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
			info.count = mdev_max_irqs(m);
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
	struct vgpu_pin_entry *pe;
	struct vgpu_meta_pin_entry *me;
	struct vgpu_run_entry *re;
	u64 end, rel_lo, rel_hi;
	u64 alloc_wait_tx = 0ULL;
	bool has_overlap = false;
	bool need_vm_escalate = false;
	bool need_pf_halt = false;
	u32 unmap_host_cnt = 0u;
	bool free_unmap_dmas = false;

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
	mutex_lock(&m->unmap_lock);
	mutex_lock(&m->chan_lock);
	mutex_lock(&m->pt_lock);
	mutex_lock(&m->pin_lock);
	for (pe = mdev_pin_rb_first_overlap_locked(m, iova, end); pe != NULL; ) {
		struct rb_node *next = rb_next(&pe->rb);
		u64 p_end;

		if (pe->iova >= end)
			break;
		p_end = pe->iova + PAGE_SIZE;
		has_overlap = true;
		if (pe->iova < rel_lo)
			rel_lo = pe->iova;
		if (p_end > rel_hi)
			rel_hi = p_end;
		pe = next ? rb_entry(next, struct vgpu_pin_entry, rb) : NULL;
	}
	for (re = mdev_run_rb_first_overlap_locked(m, iova, end); re != NULL; ) {
		struct rb_node *next = rb_next(&re->rb);
		u64 r_end;

		if (re->iova >= end)
			break;
		r_end = re->iova + ((u64)re->npages << 12);
		has_overlap = true;
		if (re->iova < rel_lo)
			rel_lo = re->iova;
		if (r_end > rel_hi)
			rel_hi = r_end;
		re = next ? rb_entry(next, struct vgpu_run_entry, rb) : NULL;
	}
	/* Also check dedicated read-only SYS PT metadata pins and any guest_sys PT
	 * nodes so removing a SYS-backed upper directory or PT page NEVER takes the
	 * early return (Astra PR #4 Round-3 #2 & Round-5 #2/#3). */
	for (me = mdev_meta_pin_rb_first_overlap_locked(m, iova, end); me != NULL; ) {
		struct rb_node *next = rb_next(&me->rb);
		u64 m_end;

		if (me->iova >= end)
			break;
		m_end = me->iova + PAGE_SIZE;
		has_overlap = true;
		if (me->iova < rel_lo)
			rel_lo = me->iova;
		if (m_end > rel_hi)
			rel_hi = m_end;
		me = next ? rb_entry(next, struct vgpu_meta_pin_entry, rb) : NULL;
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
		mutex_unlock(&m->unmap_lock);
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
	{
		bool free_wait = m->rpc_free_inflight;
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
		if (free_wait) {
			mutex_unlock(&m->chan_lock);
			if (wait_event_timeout(m->alloc_wq,
					       !READ_ONCE(m->rpc_free_inflight),
					       msecs_to_jiffies(32000)) == 0)
				need_vm_escalate = true;
			mutex_lock(&m->chan_lock);
		}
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
			mdev_drain_idle_shadow_phys_sys(m);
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
			if (host_hc) {
				bool can_free_chan = false;

				if (is_tsg) {
					size_t ctrl_hdr = mdev_is_zero_fb(m) ? 40u : 24u;
					size_t req_len = ctrl_hdr + 8u;
					u8 req[48];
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
					req[ctrl_hdr + 0] = 1u;                 /* bWait = NV_TRUE */
					req[ctrl_hdr + 1] = 1u;                 /* bManualTimeout = NV_TRUE */
					put_unaligned_le32(500000u, req + ctrl_hdr + 4); /* timeoutUs = 500 ms */
					prc = vgpu_rs_host_raw_rpc(d, RPC_FN_GSP_RM_CONTROL,
								   req, req_len,
								   &rpc_res, rsp, sizeof(rsp), &rsp_len);
					if (prc == VGPU_OK && rpc_res == 0u && rsp_len >= 16u &&
					    get_unaligned_le32(rsp + 12) == 0u)
						can_free_chan = true;
				} else if (ch->hp == ch->h_dev) {
					/* Standalone channel directly under hDevice (no shared TSG):
					 * GSP-RM RPC_FN_FREE synchronously preempts its private implicit
					 * TSG and removes it from hardware before returning NV_OK. */
					can_free_chan = true;
				}
				if (can_free_chan) {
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
						if (ch->token_bound) {
							vgpu_tokenmap_remove(m->tmap, m->vm_id, m->generation,
									     ch->guest_token);
							vgpu_tokenmap_remove_by_host(m->tmap, ch->work_token);
							ch->token_bound = false;
						}
						mutex_unlock(&m->map_lock);
						(void)vgpu_chan_submit_deactivate(&ch->submit);
						ch->pending_submit_seq = 0ULL;
						ch->pending_submit_canceled = false;
						spin_lock_irqsave(&m->pdb_lock, pflags);
						{
							u64 freed_inst = (!ch->inst_is_sys) ? ch->inst_base : 0ULL;
							if (ch->hw_inst_dma && unmap_host_cnt < ARRAY_SIZE(m->rpc_free_host_dmas))
								m->rpc_free_host_dmas[unmap_host_cnt++] = (u64)ch->hw_inst_dma;
							if (ch->hw_ramfc_dma && unmap_host_cnt < ARRAY_SIZE(m->rpc_free_host_dmas))
								m->rpc_free_host_dmas[unmap_host_cnt++] = (u64)ch->hw_ramfc_dma;
							ch->hw_inst_cpu = NULL;
							ch->hw_inst_dma = 0;
							ch->hw_inst_sz = 0;
							ch->hw_ramfc_dma = 0;
							ch->active = false;
							ch->inst_base = 0;
							spin_unlock_irqrestore(&m->pdb_lock, pflags);
							if (freed_inst)
								mdev_invalidate_inst_base_ptes(m, freed_inst);
						}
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

		/* Deactivate any tracked SYS set_pd3 root and clear any channel's cached
		 * SYS guest_pdb whose guest page is being unmapped (its host mirror root
		 * page is zeroed and flushed below) so subsequent VAS syncs on surviving
		 * channels do not fail with -ENOENT during process teardown. */
		for (ci = 0; ci < ARRAY_SIZE(m->set_pd3); ci++) {
			if (m->set_pd3[ci].active && m->set_pd3[ci].is_sys &&
			    mdev_page_range_overlaps(m->set_pd3[ci].gpa, 0x1000ULL, rel_lo, rel_hi))
				m->set_pd3[ci].active = false;
		}
		for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
			struct vgpu_guest_chan *ch = &m->chans[ci];
			unsigned long pflags;

			if (!ch->active)
				continue;
			spin_lock_irqsave(&m->pdb_lock, pflags);
			if (ch->guest_pdb_valid) {
				u32 plo = get_unaligned_le32(ch->guest_pdb + 0);
				u32 phi = get_unaligned_le32(ch->guest_pdb + 4);
				u64 ppa = ((u64)phi << 32) | (u64)(plo & ~0xfffu);
				if (((plo & 3u) >= 2u) &&
				    mdev_page_range_overlaps(ppa, 0x1000ULL, rel_lo, rel_hi)) {
					ch->guest_pdb_valid = false;
					ch->mirror_installed = false;
					ch->pdb_unset = true;
					memset(ch->guest_pdb, 0, sizeof(ch->guest_pdb));
				}
			}
			spin_unlock_irqrestore(&m->pdb_lock, pflags);
		}

		/* Retire tracked RPC_FN_ALLOC_MEMORY (0x81 SYSMEM) objects whose pinned
		 * GPA span overlaps [rel_lo .. rel_hi) in O(log N + K) via alloc_mem_rb
		 * before revoking IOMMU mappings. */
		while (!need_vm_escalate && !m->teardown_quarantined) {
			struct vgpu_alloc_mem_entry *hits[64];
			u32 hcnt, hk;

			hcnt = mdev_alloc_mem_collect_overlaps_locked(m, rel_lo, rel_hi,
								      hits, ARRAY_SIZE(hits));
			if (hcnt == 0u)
				break;
			for (hk = 0; hk < hcnt; hk++) {
				struct vgpu_alloc_mem_entry *ae = hits[hk];

				if (ae->host_hc && ae->ho &&
				    vgpu_rs_host_free_object(d, ae->host_hc, ae->hp, ae->ho) == 0) {
					mdev_alloc_mem_remove_locked(m, ae);
					kfree(ae);
				} else {
					pr_warn_ratelimited("vgpu_rs[vm%u]: dma_unmap ALLOC_MEMORY ho=0x%x host free FAILED — escalating\n",
							    m->vm_id, ae->ho);
					need_vm_escalate = true;
					break;
				}
			}
			if (hcnt < ARRAY_SIZE(hits))
				break;
		}

		/* Hardware-backed VM-level escalation: permanently quarantine the VM
		 * and synchronously FREE all VM root clients in GSP-RM (destroying
		 * every channel/TSG/VAS/ambiguous ALLOC object in hardware) BEFORE
		 * revoking IOMMU DMA mappings and returning VFIO pins (Astra R8 #10). */
		if (need_vm_escalate || m->teardown_quarantined) {
			bool roots_freed;

			/* chan_lock will be dropped; leave coherent host_inst buffers on
			 * contig_list for teardown/quarantine rather than freeing inline. */
			unmap_host_cnt = 0u;
			if (m->rel_fsm)
				(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
			m->teardown_quarantined = true;
			mutex_unlock(&m->chan_lock);
			roots_freed = guest_free_all_root_clients(m);
			mutex_lock(&m->chan_lock);
			if (roots_freed) {
				mdev_alloc_mem_clear_all_locked(m);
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
			unmap_host_cnt = 0u;
		}
		free_unmap_dmas = allow_dma_unmap && !pf_involved;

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
		for (pe = mdev_pin_rb_first_overlap_locked(m, iova, end); pe != NULL; ) {
			struct rb_node *next = rb_next(&pe->rb);
			if (pe->iova >= end)
				break;
			rb_erase(&pe->rb, &m->pin_rb);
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
			pe = next ? rb_entry(next, struct vgpu_pin_entry, rb) : NULL;
		}
		for (re = mdev_run_rb_first_overlap_locked(m, iova, end); re != NULL; ) {
			struct rb_node *next = rb_next(&re->rb);
			u32 off = 0;
			if (re->iova >= end)
				break;
			rb_erase(&re->rb, &m->run_rb);
			if (re->is_var_run) {
				list_del(&re->vnode);
				if (m->var_run_count > 0u)
					m->var_run_count--;
			} else {
				hlist_del(&re->hnode);
			}
			list_del(&re->lnode);
			if (allow_dma_unmap) {
				dma_unmap_sgtable(&d->pdev->dev, &re->sgt, DMA_BIDIRECTIONAL, 0);
				sg_free_table(&re->sgt);
				if (re->pages && re->npages > 0u)
					mdev_release_drv_dma_pins(re->pages, re->npages);
				while (off < re->npages) {
					u32 step = min_t(u32, re->npages - off, 512u);
					vfio_unpin_pages(&m->vdev, re->iova + ((u64)off << 12), step);
					off += step;
				}
				kvfree(re->pages);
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
			re = next ? rb_entry(next, struct vgpu_run_entry, rb) : NULL;
		}
		/* Detach & discharge read-only 4 KiB SYS PT metadata pins overlapping
		 * [iova..end) cleanly under chan_lock -> pt_lock -> pin_lock (zero GPU
		 * DMA mapping exists on metadata pins, Astra PR #4 Round-5 #2/#3).
		 * Skip the pt_list scan entirely when meta_pin_rb has no overlap. */
		me = mdev_meta_pin_rb_first_overlap_locked(m, iova, end);
		if (me) {
			struct vgpu_pt_node *pt;
			bool detached_meta = false;
			list_for_each_entry(pt, &m->pt_list, lnode) {
				if (pt->meta_pin &&
				    pt->meta_pin->iova >= iova &&
				    pt->meta_pin->iova < end) {
					pt->meta_pin = NULL;
					pt->hash_valid = false;
					pt->vas_clean = false;
					detached_meta = true;
				}
			}
			if (detached_meta)
				m->vas_fast_epoch++;
			for (; me != NULL; ) {
				struct rb_node *next = rb_next(&me->rb);
				if (me->iova >= end)
					break;
				rb_erase(&me->rb, &m->meta_pin_rb);
				hlist_del(&me->hnode);
				list_del(&me->lnode);
				vfio_unpin_pages(&m->vdev, me->iova, 1);
				kfree(me);
				if (m->meta_pin_count > 0u)
					m->meta_pin_count--;
				me = next ? rb_entry(next, struct vgpu_meta_pin_entry, rb) : NULL;
			}
		}
	}
	m->unmap_inval_active = false;
	mutex_unlock(&m->pin_lock);
	mutex_unlock(&m->pt_lock);
	if (free_unmap_dmas && unmap_host_cnt > 0u) {
		u32 dk;
		for (dk = 0; dk < unmap_host_cnt; dk++)
			mdev_free_contig_by_dma(m, m->rpc_free_host_dmas[dk]);
	}
	mutex_unlock(&m->chan_lock);
	mutex_unlock(&m->unmap_lock);
	wake_up_all(&m->alloc_wq);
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

	u64 mmap_start = mdev_bar1_mmap_start(m);
	u64 mmap_end = mdev_bar1_mmap_end(m, d);

	if (region != VFIO_PCI_BAR1_REGION_INDEX || !d || !d->bar1_hw_ready ||
	    m->bar1_slot >= d->bar1_max_slots || mmap_end <= mmap_start)
		return -EINVAL;
	if (off < mmap_start || off >= mmap_end || len == 0 ||
	    len > mmap_end - off)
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
	u32 active_type = 0, used_vm_ids, type_rem, slot_rem_vm, heap_avail = 0u;

	if (!d || (!dev_is_zero_fb(d) && !td->vram_bytes))
		return 0;
	mutex_lock(&d->mdev_lock);
	list_for_each_entry(m, &d->mdev_list, list) {
		if (m->type_desc == td)
			active_type++;
	}
	used_vm_ids = (u32)bitmap_weight(&d->vm_id_bitmap, VGPU_MDEV_MAX_VMS);
	mutex_unlock(&d->mdev_lock);

	if (dev_is_zero_fb(d)) {
		heap_avail = VGPU_MDEV_MAX_VMS;
	} else {
		mutex_lock(&d->heap_lock);
		if (d->fbheap)
			heap_avail = vgpu_fbheap_avail_slices_v1(d->fbheap, td->vram_bytes);
		mutex_unlock(&d->heap_lock);
	}

	type_rem = active_type >= td->max_instances ? 0u : td->max_instances - active_type;
	slot_rem_vm = used_vm_ids >= VGPU_MDEV_MAX_VMS ? 0u : VGPU_MDEV_MAX_VMS - used_vm_ids;
	return min3(type_rem, slot_rem_vm, heap_avail);
}

static const char *vgpu_chip_die_name(u32 chip_id)
{
	switch (chip_id) {
	case 0x162u: return "TU102";
	case 0x164u: return "TU104";
	case 0x166u: return "TU106";
	case 0x167u: return "TU117";
	case 0x168u: return "TU116";
	case 0x172u: return "GA102";
	case 0x173u: return "GA103";
	case 0x174u: return "GA104";
	case 0x176u: return "GA106";
	case 0x177u: return "GA107";
	case 0x192u: return "AD102";
	case 0x193u: return "AD103";
	case 0x194u: return "AD104";
	case 0x196u: return "AD106";
	case 0x197u: return "AD107";
	case 0x1b2u: return "GB202";
	case 0x1b3u: return "GB203";
	case 0x1b5u: return "GB205";
	case 0x1bbu: return "GB20B";
	default: return "NVIDIA";
	}
}

static ssize_t vgpu_mdev_show_description(struct mdev_type *mtype, char *buf)
{
	struct vgpu_mdev_type_desc *td = find_type_desc(mtype);
	struct vgpu_rs_dev *d = g_mdev_parent_dev;
	const char *chip = (d && d->chip_detected) ? vgpu_chip_die_name(d->chip.chip_id) : "GA102";

	return sysfs_emit(buf, "framebuffer=%lluM, max_instance=%u, chip=%s\n",
			  td->vram_bytes >> 20, td->max_instances, chip);
}

static int vgpu_mdev_probe(struct mdev_device *mdev)
{
	struct vgpu_rs_dev *d = g_mdev_parent_dev;
	struct vgpu_mdev_type_desc *td = find_type_desc(mdev->type);
	struct vgpu_rs_mdev *m;
	int rc;

	if (!d || !d->gsp_booted || (!dev_is_zero_fb(d) && !d->fbheap) ||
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
	mutex_init(&m->unmap_lock);
	mutex_init(&m->chan_lock);
	mutex_init(&m->pin_lock);
	mutex_init(&m->pt_lock);
	mutex_init(&m->map_lock);
	init_waitqueue_head(&m->reset_wq);
	m->reset_req_gen = 0ULL;
	m->reset_done_gen = 0ULL;
	m->reset_ok_gen = 0ULL;
	m->reset_quarantined = false;
	INIT_LIST_HEAD(&m->pin_list);
	m->pin_rb = RB_ROOT;
	INIT_LIST_HEAD(&m->run_list);
	INIT_LIST_HEAD(&m->var_run_list);
	m->run_rb = RB_ROOT;
	INIT_LIST_HEAD(&m->contig_list);
	INIT_LIST_HEAD(&m->shadow_confirmed_free);
	INIT_LIST_HEAD(&m->shadow_unresolved_free);
	atomic_set(&m->shadow_chan_cnt, 0);
	INIT_LIST_HEAD(&m->pt_list);
	INIT_LIST_HEAD(&m->meta_pin_list);
	m->meta_pin_rb = RB_ROOT;
	INIT_LIST_HEAD(&m->ce_pre_overlays);
	INIT_LIST_HEAD(&m->alloc_mem_list);
	m->alloc_mem_rb = RB_ROOT;
	m->alloc_mem_count = 0u;
	bitmap_zero(m->pt_page_bloom, 65536);
	bitmap_zero(m->bar_pt_bloom, 65536);
	bitmap_zero(m->bar1_pt_bloom, 65536);
	bitmap_zero(m->inst_pdb_bloom, 4096);
	m->chan_hi_water = 0;
	m->bar1_has_pt_overlap = false;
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
		for (hi = 0; hi < ARRAY_SIZE(m->pt_dma_ht); hi++)
			INIT_HLIST_HEAD(&m->pt_dma_ht[hi]);
		for (hi = 0; hi < ARRAY_SIZE(m->alloc_mem_ht); hi++)
			INIT_HLIST_HEAD(&m->alloc_mem_ht[hi]);
		for (hi = 0; hi < ARRAY_SIZE(m->alloc_mem_hp_ht); hi++)
			INIT_HLIST_HEAD(&m->alloc_mem_hp_ht[hi]);
	}
	init_waitqueue_head(&m->gsp_wq);
	init_waitqueue_head(&m->doorbell_wq);
	init_waitqueue_head(&m->alloc_wq);
	init_waitqueue_head(&m->reconcile_wq);
	atomic_set(&m->drain_readers, 0);
	atomic_set(&m->open_count, 0);
	atomic_set(&m->gsp_kick, 0);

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

	if (dev_is_zero_fb(d)) {
		memset(&m->slice, 0, sizeof(m->slice));
		m->slice_valid = false;
	} else {
		/* Allocate disjoint real VRAM slice via Verus-verified FbHeap! */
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
	}
	(void)mdev_release_init_vm(m);

	rc = vgpu_guest_bar0_init_chip_v1(m->bar0_model, m->slice.size, &d->chip);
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

	if (dev_is_zero_fb(d)) {
		/* 0FB unified-sysmem GPU: all guest RAM pins were already unpinned by
		 * mdev_quiesce_and_unpin() (SysUnpinned); no discrete VRAM slice to scrub. */
		mutex_lock(&m->chan_lock);
		if (m->rel_fsm) {
			bool quar = m->teardown_quarantined ||
				    (vgpu_release_is_quarantined(m->rel_fsm) != 0u);
			if (!quar &&
			    vgpu_release_step(m->rel_fsm, VGPU_REL_OP_CONFIRM_SCRUB, 1u) != VGPU_OK)
				m->teardown_quarantined = true;
			if (vgpu_release_is_quarantined(m->rel_fsm) != 0u)
				m->teardown_quarantined = true;
		}
		mutex_unlock(&m->chan_lock);
	} else if (m->slice_valid && d->fbheap) {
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
		mdev_pt_free_shadow_root(d, pt);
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
			mdev_release_drv_dma_pins(re->pages, re->npages);
		kvfree(re->pages);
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

	/* Fail closed unless a single PF with a validated profile is active. */
	if (!d || !d->chip_detected ||
	    (d->chip.profile_id != VGPU_PROFILE_TU102_RTX2080TI &&
	     d->chip.profile_id != VGPU_PROFILE_GA102_RTX3090 &&
	     d->chip.profile_id != VGPU_PROFILE_AD102_RTX4090 &&
	     d->chip.profile_id != VGPU_PROFILE_GB202_RTX5090 &&
	     d->chip.profile_id != VGPU_PROFILE_GB10_DGX_SPARK))
		return -EOPNOTSUPP;
	if (g_mdev_parent_dev != NULL)
		return -EBUSY;

	g_mdev_parent_dev = d;
	if (d->chip.profile_id == VGPU_PROFILE_GB10_DGX_SPARK) {
		g_mdev_types[0].mtype.pretty_name = "DGX Spark GB10 Unified vGPU 0FB (Verus-verified)";
		g_mdev_types[0].vram_bytes = 0ULL;
		g_mdev_types[0].max_instances = VGPU_MDEV_MAX_VMS;
		g_mdev_types[1].mtype.pretty_name = "DGX Spark GB10 Unified vGPU 0FB (Verus-verified)";
		g_mdev_types[1].vram_bytes = 0ULL;
		g_mdev_types[1].max_instances = VGPU_MDEV_MAX_VMS;
		g_mdev_types[2].mtype.pretty_name = "DGX Spark GB10 Unified vGPU 0FB (Verus-verified)";
		g_mdev_types[2].vram_bytes = 0ULL;
		g_mdev_types[2].max_instances = VGPU_MDEV_MAX_VMS;
		g_mdev_types[3].mtype.pretty_name = "DGX Spark GB10 Unified vGPU 0FB (Verus-verified)";
		g_mdev_types[3].vram_bytes = 0ULL;
		g_mdev_types[3].max_instances = VGPU_MDEV_MAX_VMS;
	} else {
		static const u64 slice_sizes[4] = {
			1ULL << 30, 2ULL << 30, 4ULL << 30, 8ULL << 30
		};
		static const char *const names_rtx5090[4] = {
			"RTX 5090 1GiB VRAM Slice (Verus-verified)",
			"RTX 5090 2GiB VRAM Slice (Verus-verified)",
			"RTX 5090 4GiB VRAM Slice (Verus-verified)",
			"RTX 5090 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_gb20x[4] = {
			"NVIDIA GB20x 1GiB VRAM Slice (Verus-verified)",
			"NVIDIA GB20x 2GiB VRAM Slice (Verus-verified)",
			"NVIDIA GB20x 4GiB VRAM Slice (Verus-verified)",
			"NVIDIA GB20x 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_rtx3090[4] = {
			"RTX 3090 1GiB VRAM Slice (Verus-verified)",
			"RTX 3090 2GiB VRAM Slice (Verus-verified)",
			"RTX 3090 4GiB VRAM Slice (Verus-verified)",
			"RTX 3090 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_ga10x[4] = {
			"NVIDIA GA10x 1GiB VRAM Slice (Verus-verified)",
			"NVIDIA GA10x 2GiB VRAM Slice (Verus-verified)",
			"NVIDIA GA10x 4GiB VRAM Slice (Verus-verified)",
			"NVIDIA GA10x 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_rtx4090[4] = {
			"RTX 4090 1GiB VRAM Slice (Verus-verified)",
			"RTX 4090 2GiB VRAM Slice (Verus-verified)",
			"RTX 4090 4GiB VRAM Slice (Verus-verified)",
			"RTX 4090 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_ad10x[4] = {
			"NVIDIA AD10x 1GiB VRAM Slice (Verus-verified)",
			"NVIDIA AD10x 2GiB VRAM Slice (Verus-verified)",
			"NVIDIA AD10x 4GiB VRAM Slice (Verus-verified)",
			"NVIDIA AD10x 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_rtx2080ti[4] = {
			"RTX 2080 Ti 1GiB VRAM Slice (Verus-verified)",
			"RTX 2080 Ti 2GiB VRAM Slice (Verus-verified)",
			"RTX 2080 Ti 4GiB VRAM Slice (Verus-verified)",
			"RTX 2080 Ti 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_tu10x[4] = {
			"NVIDIA TU10x 1GiB VRAM Slice (Verus-verified)",
			"NVIDIA TU10x 2GiB VRAM Slice (Verus-verified)",
			"NVIDIA TU10x 4GiB VRAM Slice (Verus-verified)",
			"NVIDIA TU10x 8GiB VRAM Slice (Verus-verified)",
		};
		static const char *const names_tu11x[4] = {
			"NVIDIA TU11x 1GiB VRAM Slice (Verus-verified)",
			"NVIDIA TU11x 2GiB VRAM Slice (Verus-verified)",
			"NVIDIA TU11x 4GiB VRAM Slice (Verus-verified)",
			"NVIDIA TU11x 8GiB VRAM Slice (Verus-verified)",
		};
		const char *const *names;
		u64 usable = d->usable_size;
		int i;

		if (d->chip.profile_id == VGPU_PROFILE_GB202_RTX5090)
			names = (d->chip.guest_pci_device == 0x2b85u) ? names_rtx5090 : names_gb20x;
		else if (d->chip.profile_id == VGPU_PROFILE_AD102_RTX4090)
			names = (d->chip.guest_pci_device == 0x2684u) ? names_rtx4090 : names_ad10x;
		else if (d->chip.profile_id == VGPU_PROFILE_TU102_RTX2080TI)
			names = (d->chip.guest_pci_device == 0x1e04u) ? names_rtx2080ti
				: (d->chip.chip_id == 0x167u || d->chip.chip_id == 0x168u)
					? names_tu11x : names_tu10x;
		else
			names = (d->chip.guest_pci_device == 0x2204u) ? names_rtx3090 : names_ga10x;

		for (i = 0; i < 4; i++) {
			u64 cnt = usable / slice_sizes[i];

			g_mdev_types[i].mtype.pretty_name = names[i];
			g_mdev_types[i].vram_bytes = slice_sizes[i];
			g_mdev_types[i].max_instances =
				(u32)min_t(u64, VGPU_FBHEAP_MAX_SLICES, cnt);
		}
	}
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
	if (!dev_is_zero_fb(d))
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
	pr_info("vgpu_rs: M6 VFIO-mdev parent registered on %s (chip=%s types: 1g x%u, 2g x%u, 4g x%u, 8g x%u; max %u VMs)\n",
		pci_name(d->pdev), vgpu_chip_die_name(d->chip.chip_id),
		g_mdev_types[0].max_instances, g_mdev_types[1].max_instances,
		g_mdev_types[2].max_instances, g_mdev_types[3].max_instances,
		VGPU_MDEV_MAX_VMS);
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
