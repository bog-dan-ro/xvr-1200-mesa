/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_SCREEN_H
#define WILDCAT_SCREEN_H

#include "drm-uapi/wildcat_drm.h"
#include "pipe/p_screen.h"

struct sw_winsys;

/*
 * Bootstrap dispatch saved from softpipe.  Each subsystem has an explicit
 * interception point so it can move to Wildcat command emission independently.
 */
struct wildcat_screen {
   struct sw_winsys *winsys;
   int drm_fd;
   bool have_drm_info;
   struct drm_wildcat_get_info drm_info;

   void (*fallback_destroy)(struct pipe_screen *screen);
   struct pipe_context *(*fallback_context_create)(struct pipe_screen *screen,
                                                   void *priv,
                                                   unsigned flags);

   struct pipe_resource *(*fallback_resource_create)(
      struct pipe_screen *screen, const struct pipe_resource *templ);
   struct pipe_resource *(*fallback_resource_create_front)(
      struct pipe_screen *screen, const struct pipe_resource *templ,
      const void *map_front_private);
   struct pipe_resource *(*fallback_resource_from_handle)(
      struct pipe_screen *screen, const struct pipe_resource *templ,
      struct winsys_handle *handle, unsigned usage);
   bool (*fallback_resource_get_handle)(
      struct pipe_screen *screen, struct pipe_context *context,
      struct pipe_resource *resource, struct winsys_handle *handle,
      unsigned usage);
   void (*fallback_resource_destroy)(struct pipe_screen *screen,
                                     struct pipe_resource *resource);

   void (*fallback_fence_reference)(struct pipe_screen *screen,
                                    struct pipe_fence_handle **ptr,
                                    struct pipe_fence_handle *fence);
   bool (*fallback_fence_finish)(struct pipe_screen *screen,
                                 struct pipe_context *context,
                                 struct pipe_fence_handle *fence,
                                 uint64_t timeout);
};

static inline struct wildcat_screen *
wildcat_screen_from_pipe(struct pipe_screen *screen)
{
   return static_cast<struct wildcat_screen *>(screen->winsys_priv);
}

#endif
