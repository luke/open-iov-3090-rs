// SPDX-License-Identifier: Dual MIT/GPL
/*
 * Root-only one-shot fault-injection controller for `vgpu_rs_fault_test.ko`
 * (PR #4 M4.4).
 *
 * Exposes `/sys/kernel/debug/vgpu_rs_fault_test/{arm,status}` with mode 0600/0400.
 * Every fault withholds confirmation or mutates guest-owned inputs — it NEVER
 * manufactures fake success or bypasses a real hardware stop.
 */
#include <linux/debugfs.h>
#include <linux/mutex.h>
#include <linux/seq_file.h>
#include <linux/string.h>
#include <linux/uaccess.h>

#include "vgpu_rs_fault_test.h"

static DEFINE_MUTEX(g_fault_lock);
static struct dentry *g_fault_dir;

static struct {
	bool armed;
	u32 armed_vm;
	u64 armed_gen; /* 0 = match any generation of armed_vm */
	enum vgpu_fault_op armed_op;

	u64 fired_count;
	u32 last_vm;
	u64 last_gen;
	enum vgpu_fault_op last_op;

	u64 toctou_mutated;
	u64 toctou_completed;
	u64 toctou_watch_seq;
	u32 toctou_watch_vm;

	u64 local_iso_ok;
	u64 pf_stop_escalated;
	u64 pf_stop_suppressed;
	size_t quar_shadow_bytes;
	u64 discharged_vfio_pins;

	u32 last_reusable_vm;
	s32 last_vm_reusable; /* -1 = none, 0 = withheld, 1 = reusable */

	u64 unmap_prep_aborts;
	u32 unmap_prep_hw_put_delta;
	u32 unmap_prep_leases_delta;
	u32 unmap_prep_pb_used_after;
	u64 ring_pressure_recovered;
	u64 reconcile_quarantined;
	u32 unresolved_shadow_cnt;
	size_t unresolved_shadow_bytes;
	u64 partial_unmap_survived;
	u64 partial_unmap_cleared_ptes;
	u64 unrelated_obj_frees;
	u64 unrelated_root_frees;

	int (*reclaim_cb)(void *ctx);
	void *reclaim_ctx;
} g_ft = {
	.last_vm_reusable = -1,
};

static const char *fault_op_name(enum vgpu_fault_op op)
{
	switch (op) {
	case VGPU_FAULT_NONE:                 return "none";
	case VGPU_FAULT_SHADOW_EXHAUST:       return "shadow_exhaust";
	case VGPU_FAULT_UNMAP_DURING_PREP:    return "unmap_during_prep";
	case VGPU_FAULT_POST_SEAL_TOCTOU:     return "post_seal_toctou";
	case VGPU_FAULT_SCRUB_READBACK_FAIL:  return "scrub_readback_fail";
	case VGPU_FAULT_ROOT_FREE_FAIL:       return "root_free_fail";
	case VGPU_FAULT_MMU_FLUSH_FAIL:       return "mmu_flush_fail";
	case VGPU_FAULT_PF_STOP_SUPPRESS:     return "pf_stop_suppress";
	case VGPU_FAULT_FORCE_QUARANTINE_CLOSE: return "force_quarantine_close";
	case VGPU_FAULT_RING_PRESSURE:        return "ring_pressure";
	case VGPU_FAULT_RECONCILE_FAIL:       return "reconcile_fail";
	case VGPU_FAULT_AMBIG_CHAN_ALLOC:     return "ambig_chan_alloc";
	case VGPU_FAULT_PRE_SUBMIT_CANCEL:    return "pre_submit_cancel_alloc";
	default:                              return "unknown";
	}
}

static enum vgpu_fault_op parse_fault_op(const char *s)
{
	if (!strcmp(s, "none"))                   return VGPU_FAULT_NONE;
	if (!strcmp(s, "shadow_exhaust"))         return VGPU_FAULT_SHADOW_EXHAUST;
	if (!strcmp(s, "unmap_during_prep"))      return VGPU_FAULT_UNMAP_DURING_PREP;
	if (!strcmp(s, "post_seal_toctou"))       return VGPU_FAULT_POST_SEAL_TOCTOU;
	if (!strcmp(s, "scrub_readback_fail"))    return VGPU_FAULT_SCRUB_READBACK_FAIL;
	if (!strcmp(s, "root_free_fail"))         return VGPU_FAULT_ROOT_FREE_FAIL;
	if (!strcmp(s, "mmu_flush_fail"))         return VGPU_FAULT_MMU_FLUSH_FAIL;
	if (!strcmp(s, "pf_stop_suppress"))       return VGPU_FAULT_PF_STOP_SUPPRESS;
	if (!strcmp(s, "force_quarantine_close")) return VGPU_FAULT_FORCE_QUARANTINE_CLOSE;
	if (!strcmp(s, "ring_pressure"))          return VGPU_FAULT_RING_PRESSURE;
	if (!strcmp(s, "reconcile_fail"))         return VGPU_FAULT_RECONCILE_FAIL;
	if (!strcmp(s, "ambig_chan_alloc"))       return VGPU_FAULT_AMBIG_CHAN_ALLOC;
	if (!strcmp(s, "pre_submit_cancel_alloc")) return VGPU_FAULT_PRE_SUBMIT_CANCEL;
	return VGPU_FAULT_NONE;
}

static bool fault_matches_locked(u32 vm_id, u64 generation, enum vgpu_fault_op op)
{
	if (!g_ft.armed || g_ft.armed_op != op)
		return false;
	if (g_ft.armed_vm != 0u && g_ft.armed_vm != vm_id)
		return false;
	if (g_ft.armed_gen != 0ULL && g_ft.armed_gen != generation)
		return false;
	return true;
}

bool vgpu_fault_peek(u32 vm_id, u64 generation, enum vgpu_fault_op op)
{
	bool m;

	mutex_lock(&g_fault_lock);
	m = fault_matches_locked(vm_id, generation, op);
	mutex_unlock(&g_fault_lock);
	return m;
}

bool vgpu_fault_consume(u32 vm_id, u64 generation, enum vgpu_fault_op op)
{
	bool fired = false;

	mutex_lock(&g_fault_lock);
	if (fault_matches_locked(vm_id, generation, op)) {
		g_ft.armed = false;
		g_ft.armed_op = VGPU_FAULT_NONE;
		g_ft.fired_count++;
		g_ft.last_vm = vm_id;
		g_ft.last_gen = generation;
		g_ft.last_op = op;
		fired = true;
		pr_warn("vgpu_rs_fault_test: FIRED one-shot fault '%s' on vm%u gen=%llu\n",
			fault_op_name(op), vm_id, generation);
	}
	mutex_unlock(&g_fault_lock);
	return fired;
}

void vgpu_fault_note_toctou_mutated(u32 vm_id, u64 seq)
{
	mutex_lock(&g_fault_lock);
	g_ft.toctou_mutated++;
	g_ft.toctou_watch_vm = vm_id;
	g_ft.toctou_watch_seq = seq;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_toctou_completed(u32 vm_id, u64 seq)
{
	mutex_lock(&g_fault_lock);
	if (g_ft.toctou_watch_seq &&
	    g_ft.toctou_watch_vm == vm_id &&
	    seq >= g_ft.toctou_watch_seq) {
		g_ft.toctou_completed++;
		g_ft.toctou_watch_seq = 0ULL;
	}
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_iso_outcome(u32 vm_id, bool local_isolated,
				 bool pf_stop_escalated, bool pf_stop_suppressed)
{
	(void)vm_id;
	mutex_lock(&g_fault_lock);
	if (local_isolated)
		g_ft.local_iso_ok++;
	if (pf_stop_escalated)
		g_ft.pf_stop_escalated++;
	if (pf_stop_suppressed)
		g_ft.pf_stop_suppressed++;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_quarantine_stats(size_t quar_shadow_bytes, u64 discharged_vfio_pins)
{
	mutex_lock(&g_fault_lock);
	g_ft.quar_shadow_bytes = quar_shadow_bytes;
	g_ft.discharged_vfio_pins += discharged_vfio_pins;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_vm_reusable(u32 vm_id, bool reusable)
{
	mutex_lock(&g_fault_lock);
	g_ft.last_reusable_vm = vm_id;
	g_ft.last_vm_reusable = reusable ? 1 : 0;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_unmap_prep_abort(u32 hw_put_delta, u32 leases_delta, u32 pb_used_after)
{
	mutex_lock(&g_fault_lock);
	g_ft.unmap_prep_aborts++;
	g_ft.unmap_prep_hw_put_delta = hw_put_delta;
	g_ft.unmap_prep_leases_delta = leases_delta;
	g_ft.unmap_prep_pb_used_after = pb_used_after;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_ring_pressure_recovered(void)
{
	mutex_lock(&g_fault_lock);
	g_ft.ring_pressure_recovered++;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_reconcile_quarantined(void)
{
	mutex_lock(&g_fault_lock);
	g_ft.reconcile_quarantined++;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_unresolved_shadow(u32 count, size_t bytes)
{
	mutex_lock(&g_fault_lock);
	g_ft.unresolved_shadow_cnt = count;
	g_ft.unresolved_shadow_bytes = bytes;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_partial_unmap_survived(u32 surviving_sh, u64 cleared_ptes)
{
	mutex_lock(&g_fault_lock);
	if (surviving_sh > 0u)
		g_ft.partial_unmap_survived++;
	g_ft.partial_unmap_cleared_ptes += cleared_ptes;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_note_unrelated_free(bool is_root)
{
	mutex_lock(&g_fault_lock);
	if (is_root)
		g_ft.unrelated_root_frees++;
	else
		g_ft.unrelated_obj_frees++;
	mutex_unlock(&g_fault_lock);
}

void vgpu_fault_test_set_reclaim_cb(int (*cb)(void *ctx), void *ctx)
{
	mutex_lock(&g_fault_lock);
	g_ft.reclaim_cb = cb;
	g_ft.reclaim_ctx = ctx;
	mutex_unlock(&g_fault_lock);
}

static ssize_t fault_arm_write(struct file *file, const char __user *ubuf,
			       size_t count, loff_t *ppos)
{
	char kbuf[128];
	char op_str[48];
	unsigned int vm_id = 0;
	unsigned long long gen = 0;
	enum vgpu_fault_op op;
	size_t n;

	if (!capable(CAP_SYS_ADMIN))
		return -EPERM;
	if (!count || count >= sizeof(kbuf))
		return -EINVAL;
	if (copy_from_user(kbuf, ubuf, count))
		return -EFAULT;
	kbuf[count] = '\0';
	n = strcspn(kbuf, "\r\n");
	kbuf[n] = '\0';

	if (!strcmp(kbuf, "reset")) {
		mutex_lock(&g_fault_lock);
		g_ft.armed = false;
		g_ft.armed_op = VGPU_FAULT_NONE;
		g_ft.armed_vm = 0;
		g_ft.armed_gen = 0;
		g_ft.fired_count = 0;
		g_ft.last_vm = 0;
		g_ft.last_gen = 0;
		g_ft.last_op = VGPU_FAULT_NONE;
		g_ft.toctou_mutated = 0;
		g_ft.toctou_completed = 0;
		g_ft.toctou_watch_seq = 0;
		g_ft.toctou_watch_vm = 0;
		g_ft.local_iso_ok = 0;
		g_ft.pf_stop_escalated = 0;
		g_ft.pf_stop_suppressed = 0;
		g_ft.quar_shadow_bytes = 0;
		g_ft.discharged_vfio_pins = 0;
		g_ft.last_reusable_vm = 0;
		g_ft.last_vm_reusable = -1;
		g_ft.unmap_prep_aborts = 0;
		g_ft.unmap_prep_hw_put_delta = 0;
		g_ft.unmap_prep_leases_delta = 0;
		g_ft.unmap_prep_pb_used_after = 0;
		g_ft.ring_pressure_recovered = 0;
		g_ft.reconcile_quarantined = 0;
		g_ft.unresolved_shadow_cnt = 0;
		g_ft.unresolved_shadow_bytes = 0;
		g_ft.partial_unmap_survived = 0;
		g_ft.partial_unmap_cleared_ptes = 0;
		g_ft.unrelated_obj_frees = 0;
		g_ft.unrelated_root_frees = 0;
		mutex_unlock(&g_fault_lock);
		return count;
	}

	if (!strcmp(kbuf, "release_suppressed_quarantine")) {
		int (*cb)(void *) = NULL;
		void *ctx = NULL;
		bool allowed = false;
		mutex_lock(&g_fault_lock);
		if (g_ft.pf_stop_suppressed > 0 && g_ft.reclaim_cb) {
			cb = g_ft.reclaim_cb;
			ctx = g_ft.reclaim_ctx;
			allowed = true;
		}
		mutex_unlock(&g_fault_lock);
		if (!allowed)
			return -EINVAL;
		{
			int rrc = cb(ctx);
			return rrc ? rrc : (ssize_t)count;
		}
	}

	if (sscanf(kbuf, "%u %llu %47s", &vm_id, &gen, op_str) != 3)
		return -EINVAL;

	op = parse_fault_op(op_str);
	if (strcmp(op_str, "none") != 0 && op == VGPU_FAULT_NONE)
		return -EINVAL;

	mutex_lock(&g_fault_lock);
	if (op == VGPU_FAULT_NONE) {
		g_ft.armed = false;
		g_ft.armed_op = VGPU_FAULT_NONE;
		g_ft.armed_vm = 0;
		g_ft.armed_gen = 0;
	} else {
		g_ft.armed = true;
		g_ft.armed_vm = vm_id;
		g_ft.armed_gen = (u64)gen;
		g_ft.armed_op = op;
		pr_info("vgpu_rs_fault_test: ARMED one-shot '%s' for vm%u gen=%llu\n",
			fault_op_name(op), vm_id, (u64)gen);
	}
	mutex_unlock(&g_fault_lock);
	return count;
}

static int fault_status_show(struct seq_file *m, void *v)
{
	mutex_lock(&g_fault_lock);
	seq_printf(m, "armed=%u armed_op=%s armed_vm=%u armed_gen=%llu\n",
		   g_ft.armed ? 1u : 0u, fault_op_name(g_ft.armed_op),
		   g_ft.armed_vm, g_ft.armed_gen);
	seq_printf(m, "fired_count=%llu last_op=%s last_vm=%u last_gen=%llu\n",
		   g_ft.fired_count, fault_op_name(g_ft.last_op),
		   g_ft.last_vm, g_ft.last_gen);
	seq_printf(m, "toctou_mutated=%llu toctou_completed=%llu\n",
		   g_ft.toctou_mutated, g_ft.toctou_completed);
	seq_printf(m, "local_iso_ok=%llu pf_stop_escalated=%llu pf_stop_suppressed=%llu\n",
		   g_ft.local_iso_ok, g_ft.pf_stop_escalated, g_ft.pf_stop_suppressed);
	seq_printf(m, "quar_shadow_bytes=%zu discharged_vfio_pins=%llu\n",
		   g_ft.quar_shadow_bytes, g_ft.discharged_vfio_pins);
	seq_printf(m, "last_reusable_vm=%u last_vm_reusable=%d\n",
		   g_ft.last_reusable_vm, g_ft.last_vm_reusable);
	seq_printf(m, "unmap_prep_aborts=%llu unmap_prep_hw_put_delta=%u unmap_prep_leases_delta=%u unmap_prep_pb_used_after=%u\n",
		   g_ft.unmap_prep_aborts, g_ft.unmap_prep_hw_put_delta,
		   g_ft.unmap_prep_leases_delta, g_ft.unmap_prep_pb_used_after);
	seq_printf(m, "ring_pressure_recovered=%llu reconcile_quarantined=%llu unresolved_shadow_cnt=%u unresolved_shadow_bytes=%zu\n",
		   g_ft.ring_pressure_recovered, g_ft.reconcile_quarantined,
		   g_ft.unresolved_shadow_cnt, g_ft.unresolved_shadow_bytes);
	seq_printf(m, "partial_unmap_survived=%llu partial_unmap_cleared_ptes=%llu unrelated_obj_frees=%llu unrelated_root_frees=%llu\n",
		   g_ft.partial_unmap_survived, g_ft.partial_unmap_cleared_ptes,
		   g_ft.unrelated_obj_frees, g_ft.unrelated_root_frees);
	mutex_unlock(&g_fault_lock);
	return 0;
}

static int fault_status_open(struct inode *inode, struct file *file)
{
	return single_open(file, fault_status_show, NULL);
}

static const struct file_operations fault_arm_fops = {
	.owner = THIS_MODULE,
	.write = fault_arm_write,
	.llseek = noop_llseek,
};

static const struct file_operations fault_status_fops = {
	.owner = THIS_MODULE,
	.open = fault_status_open,
	.read = seq_read,
	.llseek = seq_lseek,
	.release = single_release,
};

int vgpu_fault_test_init(void)
{
	g_fault_dir = debugfs_create_dir("vgpu_rs_fault_test", NULL);
	if (IS_ERR_OR_NULL(g_fault_dir)) {
		g_fault_dir = NULL;
		return 0;
	}
	debugfs_create_file("arm", 0200, g_fault_dir, NULL, &fault_arm_fops);
	debugfs_create_file("status", 0400, g_fault_dir, NULL, &fault_status_fops);
	pr_info("vgpu_rs_fault_test: TEST-ONLY fault injection enabled at /sys/kernel/debug/vgpu_rs_fault_test/\n");
	return 0;
}

void vgpu_fault_test_exit(void)
{
	debugfs_remove_recursive(g_fault_dir);
	g_fault_dir = NULL;
}
