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

#ifdef __cplusplus
}
#endif

#endif
