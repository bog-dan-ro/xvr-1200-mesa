/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stddef.h>

#include <xf86drm.h>

#include "drm-uapi/wildcat_drm.h"
#include "frontend/sw_winsys.h"
#include "sw/kms-dri/kms_dri_sw_winsys.h"

#include "wildcat/wildcat_public.h"
#include "wildcat_drm_public.h"

struct pipe_screen *
wildcat_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   struct drm_wildcat_get_info info = {0};
   struct sw_winsys *winsys = kms_dri_create_winsys(fd);
   struct pipe_screen *screen;
   bool have_info;

   if (!winsys)
      return NULL;

   info.size = sizeof(info);
   have_info = drmIoctl(fd, DRM_IOCTL_WILDCAT_GET_INFO, &info) == 0 &&
               info.abi_major == DRM_WILDCAT_ABI_MAJOR;

   screen = wildcat_screen_create(winsys, config, fd,
                                  have_info ? &info : NULL);
   if (!screen)
      winsys->destroy(winsys);

   return screen;
}
