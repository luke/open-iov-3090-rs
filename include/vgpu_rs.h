/* SPDX-License-Identifier: MIT */
/*
 * vgpu_rs.h - C ABI for vgpu-core (Verus-verified isolation guards) and
 *             vgpu-hw (GA102 570.144 host bring-up FSM).
 *
 * Compatible with both Linux kernel modules (__KERNEL__) and userspace C.
 */
#ifndef VGPU_RS_H
#define VGPU_RS_H

#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Return codes (Linux negative errno compatible)
 * ------------------------------------------------------------------------- */
#define VGPU_OK                 0
#define VGPU_ERR_INVAL          (-22)  /* -EINVAL */
#define VGPU_ERR_DIRTY_BOARD    (-16)  /* -EBUSY */
#define VGPU_ERR_UNSUPPORTED    (-95)  /* -EOPNOTSUPP */
#define VGPU_ERR_PRI            (-5)   /* -EIO */
#define VGPU_ERR_TIMEOUT        (-110) /* -ETIMEDOUT */
#define VGPU_ERR_GSP_STATUS     (-71)  /* -EPROTO */
#define VGPU_ERR_BUF_TOO_SMALL  (-28)  /* -ENOSPC */
#define VGPU_ERR_BAD_PROTOCOL   (-74)  /* -EBADMSG */
#define VGPU_ERR_STALE_OWNER    (-116) /* -ESTALE */
#define VGPU_ERR_DENIED         (-13)  /* -EACCES */
#define VGPU_ERR_QUARANTINE     (-131) /* -ENOTRECOVERABLE */

/* -------------------------------------------------------------------------
 * Policy & enum constants
 * ------------------------------------------------------------------------- */
#define VGPU_VOL_GUEST          0u
#define VGPU_VOL_FORCE1         1u
#define VGPU_VOL_FORCE0         2u

#define VGPU_CE_MODE_INC        0u
#define VGPU_CE_MODE_NON_INC    1u
#define VGPU_CE_MODE_ONE_INC    2u

#define VGPU_CE_VERDICT_OK          0u
#define VGPU_CE_VERDICT_PHYS_LAUNCH 1u
#define VGPU_CE_VERDICT_BAD_HEADER  2u
#define VGPU_CE_VERDICT_COND_OPEN   3u
#define VGPU_CE_VERDICT_TAIL_OPEN   4u

#define VGPU_POLICY_PASSTHROUGH_RECORD 0u
#define VGPU_POLICY_SHADOW_VERIFY      1u
#define VGPU_POLICY_ENFORCED           2u

#define VGPU_ALLOW_KIND_RPC_FN      0u
#define VGPU_ALLOW_KIND_ALLOC_CLASS 1u
#define VGPU_ALLOW_KIND_RM_CONTROL  2u

#define VGPU_ACTION_FORWARD     0u
#define VGPU_ACTION_EMULATE     1u
#define VGPU_ACTION_DENY        2u

#define VGPU_BOOT_STATE_UNCHECKED          0u
#define VGPU_BOOT_STATE_BOARD_CLEAN        1u
#define VGPU_BOOT_STATE_FWSEC_FRTS_DONE    2u
#define VGPU_BOOT_STATE_PREBOOT_RPCS_QUEUED 3u
#define VGPU_BOOT_STATE_BOOTER_LOADED      4u
#define VGPU_BOOT_STATE_RM_INIT_DONE       5u
#define VGPU_BOOT_STATE_TORN_DOWN          6u
#define VGPU_BOOT_STATE_FAULTED            7u
#define VGPU_BOOT_STATE_INVALID            0xffffffffu

#define VGPU_HOST_BOOT_STORAGE_WORDS 32

/* -------------------------------------------------------------------------
 * C ABI structs
 * ------------------------------------------------------------------------- */

struct vgpu_ce_guard {
    uint32_t left;
    uint32_t addr;
    uint8_t  subch;
    uint8_t  mode;
    uint8_t  maybe_ce;
    uint8_t  seg_end;
};

struct vgpu_ce_hit {
    uint32_t verdict;
    uint8_t  subch;
    uint8_t  reserved[3];
    uint32_t addr;
    uint32_t data;
};

struct vgpu_phys_ce_plan {
    uint64_t host_src;
    uint64_t host_dst;
};

struct vgpu_allowlist_decision {
    uint8_t action;
    uint8_t strict_action;
    uint8_t log;
    uint8_t would_deny;
};

struct vgpu_wpr_layout {
    uint64_t fb_bytes;
    uint64_t non_wpr_heap_offset;
    uint64_t non_wpr_heap_size;
    uint64_t wpr_start;
    uint64_t wpr_end;
    uint64_t wpr_heap_offset;
    uint64_t wpr_heap_size;
    uint64_t fwimage_offset;
    uint64_t fwimage_size;
    uint64_t bootloader_offset;
    uint64_t bootloader_size;
    uint64_t frts_offset;
    uint64_t frts_size;
    uint64_t vga_workspace_offset;
    uint64_t vga_workspace_size;
};

struct vgpu_host_boot {
    uint64_t magic;
    uint64_t storage[VGPU_HOST_BOOT_STORAGE_WORDS];
};

struct vgpu_mmio_ops {
    void     *ctx;
    uint32_t (*read32)(void *ctx, uint32_t off);
    void     (*write32)(void *ctx, uint32_t off, uint32_t val);
};

struct vgpu_clock_ops {
    void     *ctx;
    uint64_t (*wall_time_ns)(void *ctx);
    uint64_t (*mono_us)(void *ctx);
    void     (*delay_us)(void *ctx, uint64_t us);
};

struct vgpu_queue_ops {
    void    *ctx;
    int32_t (*submit)(void *ctx, const uint8_t *data, size_t len);
    ssize_t (*poll_status)(void *ctx, uint8_t *out, size_t cap);
};

/* -------------------------------------------------------------------------
 * Pure Verus-verified isolation core exports
 * ------------------------------------------------------------------------- */

bool vgpu_range_ok(uint64_t off, uint64_t len, uint64_t cap);
bool vgpu_slice_ok(uint64_t base, uint64_t size);
bool vgpu_window_in_host_va_hole(uint64_t va_2m);
bool vgpu_vid_leaf_in_slice(uint64_t slice_base, uint64_t slice_size, uint64_t hpte);

int32_t vgpu_vid_leaf_build(
    uint64_t  slice_base,
    uint64_t  slice_size,
    uint64_t  gpte,
    uint32_t  vol_policy,
    uint64_t *out_hpte
);

uint8_t vgpu_sanitize_kind(
    uint8_t  raw_kind,
    uint8_t *out_changed,
    uint8_t *out_unknown
);

int32_t vgpu_ce_guard_init(struct vgpu_ce_guard *guard);

int32_t vgpu_ce_guard_step(
    struct vgpu_ce_guard *guard,
    uint32_t              dword,
    struct vgpu_ce_hit   *out_hit
);

int32_t vgpu_phys_ce_plan(
    uint64_t                  slice_base,
    uint64_t                  slice_size,
    uint64_t                  guest_src,
    uint64_t                  guest_dst,
    uint64_t                  len,
    struct vgpu_phys_ce_plan *out_plan
);

int32_t vgpu_allowlist_decide(
    uint32_t                        mode,
    uint32_t                        kind,
    uint32_t                        id,
    struct vgpu_allowlist_decision *out_decision
);

/* -------------------------------------------------------------------------
 * GA102 (570.144) HostBootFsm callback-driven exports
 * ------------------------------------------------------------------------- */

int32_t  vgpu_boot_init(struct vgpu_host_boot *ctx);
uint32_t vgpu_boot_state(const struct vgpu_host_boot *ctx);

int32_t vgpu_boot_check_clean(
    struct vgpu_host_boot       *ctx,
    const struct vgpu_mmio_ops  *mmio,
    uint32_t                    *out_boot0
);

int32_t vgpu_boot_wpr_layout(
    struct vgpu_host_boot  *ctx,
    uint64_t                fb_bytes,
    uint64_t                bootloader_size,
    uint64_t                fwimage_size,
    struct vgpu_wpr_layout *out_layout
);

int32_t vgpu_boot_fwsec_frts(
    struct vgpu_host_boot       *ctx,
    const struct vgpu_mmio_ops  *mmio,
    const struct vgpu_clock_ops *clock,
    uint32_t                     ucode_id,
    uint8_t                     *out_sig_idx
);

int32_t vgpu_boot_preboot_rpcs(
    struct vgpu_host_boot       *ctx,
    const struct vgpu_mmio_ops  *mmio,
    const struct vgpu_clock_ops *clock,
    const struct vgpu_queue_ops *queue,
    const uint8_t               *sys_info,
    size_t                       sys_info_len,
    const uint8_t               *registry,
    size_t                       registry_len
);

int32_t vgpu_boot_booter_load(
    struct vgpu_host_boot       *ctx,
    const struct vgpu_mmio_ops  *mmio,
    const struct vgpu_clock_ops *clock,
    uint32_t                     app_version,
    uint64_t                     libos_args_dma,
    uint32_t                     sec2_ucode_id,
    uint8_t                     *out_sig_idx
);

int32_t vgpu_boot_wait_init_done(
    struct vgpu_host_boot       *ctx,
    const struct vgpu_mmio_ops  *mmio,
    const struct vgpu_clock_ops *clock,
    const struct vgpu_queue_ops *queue,
    uint32_t                     app_version,
    uint64_t                     libos_args_dma,
    uint8_t                     *rx_buf,
    size_t                       rx_buf_len
);

int32_t vgpu_boot_teardown(
    struct vgpu_host_boot       *ctx,
    const struct vgpu_mmio_ops  *mmio,
    const struct vgpu_clock_ops *clock,
    const struct vgpu_queue_ops *queue
);

#ifdef __cplusplus
}
#endif

#endif /* VGPU_RS_H */
