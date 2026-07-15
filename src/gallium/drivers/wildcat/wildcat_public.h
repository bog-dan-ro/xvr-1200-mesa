/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_PUBLIC_H
#define WILDCAT_PUBLIC_H

#ifdef __cplusplus
extern "C" {
#endif

struct pipe_screen;
struct pipe_screen_config;
struct sw_winsys;
struct drm_wildcat_get_info;

struct pipe_screen *
wildcat_screen_create(struct sw_winsys *winsys,
                      const struct pipe_screen_config *config,
                      int drm_fd,
                      const struct drm_wildcat_get_info *drm_info);

#ifdef __cplusplus
}
#endif

#endif
