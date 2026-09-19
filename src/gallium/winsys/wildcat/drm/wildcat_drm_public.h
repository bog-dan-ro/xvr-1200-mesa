/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_DRM_PUBLIC_H
#define WILDCAT_DRM_PUBLIC_H

#ifdef __cplusplus
extern "C" {
#endif

struct pipe_screen;
struct pipe_screen_config;

struct pipe_screen *
wildcat_drm_screen_create(int fd, const struct pipe_screen_config *config);

/* Allocates through the ABI 1.56 render-safe GEM ioctls instead of KMS dumb
 * buffers, so it works on a render node.  See wildcat_gem_sw_winsys.c. */
struct sw_winsys;
struct sw_winsys *wildcat_gem_create_winsys(int fd);

#ifdef __cplusplus
}
#endif

#endif
