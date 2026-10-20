/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include <xf86drm.h>

#include <wildcat_drm.h>
#include "frontend/sw_winsys.h"
#include "sw/kms-dri/kms_dri_sw_winsys.h"

#include "wildcat/wildcat_public.h"
#include "wildcat_drm_public.h"

/*
 * Which allocator the screen gets depends on the node, and it has to.
 *
 * kms-dri allocates every display target with DRM_IOCTL_MODE_CREATE_DUMB, a KMS
 * ioctl a render node refuses by construction.  That is the first thing an EGL
 * Wayland client hits here -- "KMS: DRM_IOCTL_MODE_CREATE_DUMB failed:
 * Permission denied" -- and no amount of authentication fixes it, because Mesa
 * removed wl_drm and a Wayland client has no way to be authenticated anyway.
 *
 * So a render fd gets the GEM winsys, which allocates through the ABI 1.56
 * render-safe ioctls.  A primary fd keeps kms-dri exactly as before: the X/DRI3
 * path works, and this must not be the change that breaks it.
 */
static bool
wildcat_fd_is_render_node(int fd)
{
   return drmGetNodeTypeFromFd(fd) == DRM_NODE_RENDER;
}

struct pipe_screen *
wildcat_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   struct drm_wildcat_get_info info = {0};
   bool render_node = wildcat_fd_is_render_node(fd);
   struct sw_winsys *winsys = render_node ? wildcat_gem_create_winsys(fd)
                                          : kms_dri_create_winsys(fd);
   struct pipe_screen *screen;
   bool have_info;

   if (!winsys)
      return NULL;

   info.size = sizeof(info);
   have_info = drmIoctl(fd, DRM_IOCTL_WILDCAT_GET_INFO, &info) == 0;
   if (!have_info) {
      /* A pre-1.81 kernel takes only its own size, which ends before
       * features2; ask again at that size (features2 stays 0). */
      memset(&info, 0, sizeof(info));
      info.size = offsetof(struct drm_wildcat_get_info, features2);
      have_info = drmIoctl(fd, DRM_IOCTL_WILDCAT_GET_INFO, &info) == 0;
   }
   have_info = have_info && info.abi_major == DRM_WILDCAT_ABI_MAJOR;

   screen = wildcat_screen_create(winsys, config, fd,
                                  have_info ? &info : NULL);
   if (!screen)
      winsys->destroy(winsys);

   return screen;
}
