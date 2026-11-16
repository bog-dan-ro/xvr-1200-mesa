/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_SCREEN_H
#define WILDCAT_SCREEN_H

#include <wildcat_drm.h>
#include "pipe/p_screen.h"

#include "wildcat_cs.h"

struct sw_winsys;

/*
 * Bootstrap dispatch saved from softpipe.  Each subsystem has an explicit
 * interception point so it can move to Wildcat command emission independently.
 */
struct wildcat_screen {
   struct sw_winsys *winsys;
   int drm_fd;
   bool render_node;
   bool have_drm_info;
   struct drm_wildcat_get_info drm_info;
   struct wildcat_hidden_lease hidden_lease;
   /* ABI 1.66 window-buffer snapshots of this screen's file. */
   struct wildcat_snapshots snapshots;
   /* snapshots.mutex: contexts sharing one drm_file cannot distinguish each
    * other's writes in the kernel. Partial preservation requires sole context
    * ownership and an unchanged context generation. */
   unsigned presentation_contexts;
   uint64_t presentation_generation;

   /*
    * Live scanout mode.  The kernel's 3D target is the currently displayed
    * surface and it validates a client viewport's window-extent word against
    * it, so the native draw path needs these to emit an acceptable stream at
    * all.  Zero when no CRTC is active.
    */
   unsigned scanout_width;
   unsigned scanout_height;

   void (*fallback_destroy)(struct pipe_screen *screen);
   struct pipe_context *(*fallback_context_create)(struct pipe_screen *screen,
                                                   void *priv,
                                                   unsigned flags);
   bool (*fallback_is_format_supported)(struct pipe_screen *screen,
                                        enum pipe_format format,
                                        enum pipe_texture_target target,
                                        unsigned sample_count,
                                        unsigned storage_sample_count,
                                        unsigned bindings);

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

/* Reachable from both the C++ interception layer and the C draw backend. */
static inline struct wildcat_screen *
wildcat_screen_from_pipe(struct pipe_screen *screen)
{
   return (struct wildcat_screen *)screen->winsys_priv;
}

/*
 * The scanout size, asking the kernel again while it is still unknown: a client
 * may create its screen before doing its own modeset, which is exactly what the
 * bring-up probe does.
 *
 * A mode *change* after the first successful query is picked up by
 * wildcat_screen_invalidate_scanout(), which the driver calls around a newly
 * sized display framebuffer's first renders.  Before that existed a stale
 * value made the kernel reject every stream -- its 3D target follows the live
 * CRTC, so a viewport packet built from the old size disagrees with
 * target->window_extent.  Quake II hits the bind case; ioquake3 needs the
 * post-flush recheck because X completes its fullscreen mode switch later.
 */
static inline bool
wildcat_screen_scanout(struct wildcat_screen *wildcat,
                       unsigned *width, unsigned *height)
{
   /* The fd's node type is immutable and was cached at screen creation.
    * Render nodes never expose KMS; do not rediscover that through libdrm
    * every time an unscannable window buffer is flushed. */
   if (wildcat->render_node) {
      *width = *height = 0;
      return false;
   }
   if (!wildcat->scanout_width || !wildcat->scanout_height) {
      wildcat_cs_query_scanout(wildcat->drm_fd, &wildcat->scanout_width,
                               &wildcat->scanout_height);
   }
   *width = wildcat->scanout_width;
   *height = wildcat->scanout_height;
   return *width && *height;
}

/*
 * Drop the cached size so the next wildcat_screen_scanout() asks the kernel
 * again.  Cheap by construction: the re-query only happens if something then
 * actually needs the size, and the caller is a framebuffer bind, not a draw.
 */
static inline void
wildcat_screen_invalidate_scanout(struct wildcat_screen *wildcat)
{
   wildcat->scanout_width = 0;
   wildcat->scanout_height = 0;
}

#endif
