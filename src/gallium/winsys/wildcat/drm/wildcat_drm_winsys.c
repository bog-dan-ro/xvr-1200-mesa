/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stddef.h>

#include "frontend/sw_winsys.h"
#include "sw/kms-dri/kms_dri_sw_winsys.h"

#include "wildcat/wildcat_public.h"
#include "wildcat_drm_public.h"

struct pipe_screen *
wildcat_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   struct sw_winsys *winsys = kms_dri_create_winsys(fd);
   struct pipe_screen *screen;

   if (!winsys)
      return NULL;

   screen = wildcat_screen_create(winsys, config);
   if (!screen)
      winsys->destroy(winsys);

   return screen;
}
