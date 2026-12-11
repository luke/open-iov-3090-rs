/* SPDX-License-Identifier: MIT */
/*
 * mdev_compat.h - Optional in-module Linux mdev bus shim when the host kernel
 * is built with CONFIG_VFIO=m + CONFIG_IOMMUFD=m but without CONFIG_VFIO_MDEV
 * (e.g., Ubuntu 7.0.0-1019-nvidia on aarch64 DGX Spark).
 *
 * When CONFIG_VFIO_MDEV is enabled (standard Proxmox x86_64 hosts), all
 * functions compile to inline no-ops and the kernel's native mdev.ko is used.
 */
#ifndef VGPU_RS_MDEV_COMPAT_H
#define VGPU_RS_MDEV_COMPAT_H

#include <linux/kconfig.h>

#if !IS_ENABLED(CONFIG_VFIO_MDEV)
int vgpu_rs_mdev_compat_init(void);
void vgpu_rs_mdev_compat_exit(void);
#else
static inline int vgpu_rs_mdev_compat_init(void) { return 0; }
static inline void vgpu_rs_mdev_compat_exit(void) {}
#endif

#endif /* VGPU_RS_MDEV_COMPAT_H */
