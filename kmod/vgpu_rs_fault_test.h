/* SPDX-License-Identifier: Dual MIT/GPL */
/*
 * Test-only one-shot fault-injection hooks (PR #4 M4.4).
 *
 * Compiled ONLY into the separate `vgpu_rs_fault_test.ko` artifact when Kbuild
 * is invoked with `VGPU_FAULT_TEST=1`. In production `vgpu_rs.ko` builds, every
 * helper below expands to a trivial no-op inline so ZERO fault symbols, module
 * parameters, debugfs entries, or strings exist in the production ELF.
 */
#ifndef VGPU_RS_FAULT_TEST_H
#define VGPU_RS_FAULT_TEST_H

#include <linux/types.h>

enum vgpu_fault_op {
	VGPU_FAULT_NONE = 0,
	VGPU_FAULT_SHADOW_EXHAUST = 1,
	VGPU_FAULT_UNMAP_DURING_PREP = 2,
	VGPU_FAULT_POST_SEAL_TOCTOU = 3,
	VGPU_FAULT_SCRUB_READBACK_FAIL = 4,
	VGPU_FAULT_ROOT_FREE_FAIL = 5,
	VGPU_FAULT_MMU_FLUSH_FAIL = 6,
	VGPU_FAULT_PF_STOP_SUPPRESS = 7,
	VGPU_FAULT_FORCE_QUARANTINE_CLOSE = 8,
	VGPU_FAULT_RING_PRESSURE = 9,
	VGPU_FAULT_RECONCILE_FAIL = 10,
	VGPU_FAULT_AMBIG_CHAN_ALLOC = 11,
	VGPU_FAULT_PRE_SUBMIT_CANCEL = 12,
};

#ifdef VGPU_FAULT_TEST

int vgpu_fault_test_init(void);
void vgpu_fault_test_exit(void);

bool vgpu_fault_peek(u32 vm_id, u64 generation, enum vgpu_fault_op op);
bool vgpu_fault_consume(u32 vm_id, u64 generation, enum vgpu_fault_op op);

void vgpu_fault_note_toctou_mutated(u32 vm_id, u64 seq);
void vgpu_fault_note_toctou_completed(u32 vm_id, u64 seq);
void vgpu_fault_note_iso_outcome(u32 vm_id, bool local_isolated,
				 bool pf_stop_escalated, bool pf_stop_suppressed);
void vgpu_fault_note_quarantine_stats(size_t quar_shadow_bytes, u64 discharged_vfio_pins);
void vgpu_fault_note_vm_reusable(u32 vm_id, bool reusable);
void vgpu_fault_note_unmap_prep_abort(u32 hw_put_delta, u32 leases_delta, u32 pb_used_after);
void vgpu_fault_note_ring_pressure_recovered(void);
void vgpu_fault_note_reconcile_quarantined(void);
void vgpu_fault_note_unresolved_shadow(u32 count, size_t bytes);
void vgpu_fault_note_partial_unmap_survived(u32 surviving_sh, u64 cleared_ptes);
void vgpu_fault_note_unrelated_free(bool is_root);
void vgpu_fault_test_set_reclaim_cb(int (*cb)(void *ctx), void *ctx);

#else /* Production build: ZERO fault-injection code or symbols */

static inline int vgpu_fault_test_init(void) { return 0; }
static inline void vgpu_fault_test_exit(void) {}

static inline bool vgpu_fault_peek(u32 vm_id, u64 generation, enum vgpu_fault_op op)
{
	(void)vm_id;
	(void)generation;
	(void)op;
	return false;
}

static inline bool vgpu_fault_consume(u32 vm_id, u64 generation, enum vgpu_fault_op op)
{
	(void)vm_id;
	(void)generation;
	(void)op;
	return false;
}

static inline void vgpu_fault_note_toctou_mutated(u32 vm_id, u64 seq)
{
	(void)vm_id;
	(void)seq;
}

static inline void vgpu_fault_note_toctou_completed(u32 vm_id, u64 seq)
{
	(void)vm_id;
	(void)seq;
}

static inline void vgpu_fault_note_iso_outcome(u32 vm_id, bool local_isolated,
					       bool pf_stop_escalated,
					       bool pf_stop_suppressed)
{
	(void)vm_id;
	(void)local_isolated;
	(void)pf_stop_escalated;
	(void)pf_stop_suppressed;
}

static inline void vgpu_fault_note_quarantine_stats(size_t quar_shadow_bytes,
						    u64 discharged_vfio_pins)
{
	(void)quar_shadow_bytes;
	(void)discharged_vfio_pins;
}

static inline void vgpu_fault_note_vm_reusable(u32 vm_id, bool reusable)
{
	(void)vm_id;
	(void)reusable;
}

static inline void vgpu_fault_note_unmap_prep_abort(u32 hw_put_delta, u32 leases_delta,
						    u32 pb_used_after)
{
	(void)hw_put_delta;
	(void)leases_delta;
	(void)pb_used_after;
}

static inline void vgpu_fault_note_ring_pressure_recovered(void) {}
static inline void vgpu_fault_note_reconcile_quarantined(void) {}

static inline void vgpu_fault_note_unresolved_shadow(u32 count, size_t bytes)
{
	(void)count;
	(void)bytes;
}

static inline void vgpu_fault_note_partial_unmap_survived(u32 surviving_sh, u64 cleared_ptes)
{
	(void)surviving_sh;
	(void)cleared_ptes;
}

static inline void vgpu_fault_note_unrelated_free(bool is_root)
{
	(void)is_root;
}

static inline void vgpu_fault_test_set_reclaim_cb(int (*cb)(void *ctx), void *ctx)
{
	(void)cb;
	(void)ctx;
}

#endif /* VGPU_FAULT_TEST */
#endif /* VGPU_RS_FAULT_TEST_H */
