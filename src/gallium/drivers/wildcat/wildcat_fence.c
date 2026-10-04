/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <string.h>

#include <xf86drm.h>

#include "util/log.h"
#include "util/u_atomic.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include "wildcat_fence.h"
#include "wildcat_screen.h"

/*
 * Two kinds of fence share one pipe_fence_handle.
 *
 * Softpipe's is the constant 1: it renders on the CPU, so by the time its
 * flush returns everything before it has happened.  It also covers native
 * work whose render-finished point was already reached when the fence was
 * made: glFinish, a swap, or a flush with nothing pending.
 *
 * Ours is made by a flush that only SUBMITTED native work (docs
 * section 8.15.1).  It remembers the last sequence the context had submitted.
 * The kernel's render-finished point is device-wide, and only FINISH (or a
 * display-target SWAP) advances it.  So the fence is signalled once that
 * point is at or past the sequence, and a wait that finds it is not issues
 * the FINISH itself.
 */
struct wildcat_fence {
   struct pipe_reference reference;
   int drm_fd;
   /* Zero once the fence is known to be signalled. */
   uint64_t sequence;
};

#define WILDCAT_FENCE_SOFTPIPE ((struct pipe_fence_handle *)(intptr_t)1)

static inline struct wildcat_fence *
wildcat_fence(struct pipe_fence_handle *fence)
{
   return fence && fence != WILDCAT_FENCE_SOFTPIPE ?
      (struct wildcat_fence *)fence : NULL;
}

struct pipe_fence_handle *
wildcat_fence_create(struct pipe_screen *screen, uint64_t sequence)
{
   struct wildcat_fence *fence;

   if (!sequence)
      return WILDCAT_FENCE_SOFTPIPE;
   fence = CALLOC_STRUCT(wildcat_fence);
   if (!fence)
      return NULL;
   pipe_reference_init(&fence->reference, 1);
   fence->drm_fd = wildcat_screen_from_pipe(screen)->drm_fd;
   fence->sequence = sequence;
   return (struct pipe_fence_handle *)fence;
}

static void
wildcat_fence_reference(struct pipe_screen *screen,
                        struct pipe_fence_handle **ptr,
                        struct pipe_fence_handle *fence)
{
   struct wildcat_fence *old = wildcat_fence(*ptr);
   struct wildcat_fence *new = wildcat_fence(fence);

   (void)screen;
   if (pipe_reference(old ? &old->reference : NULL,
                      new ? &new->reference : NULL))
      FREE(old);
   *ptr = fence;
}

static bool
wildcat_fence_signalled(struct wildcat_fence *fence, uint64_t sequence)
{
   struct drm_wildcat_wait wait = {0};

   wait.size = sizeof(wait);
   wait.flags = DRM_WILDCAT_WAIT_RENDER;
   wait.sequence = sequence;
   wait.timeout_ns = 0;
   return drmIoctl(fence->drm_fd, DRM_IOCTL_WILDCAT_WAIT, &wait) == 0;
}

static bool
wildcat_fence_finish(struct pipe_screen *screen,
                     struct pipe_context *context,
                     struct pipe_fence_handle *handle,
                     uint64_t timeout)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);
   struct wildcat_fence *fence = wildcat_fence(handle);
   struct drm_wildcat_submit submit = {0};
   uint64_t sequence;

   if (!fence)
      return wildcat->fallback_fence_finish(screen, context, handle, timeout);

   sequence = p_atomic_read(&fence->sequence);
   if (!sequence)
      return true;
   /* Another FINISH (a readback, a glFinish, another fence) may already
    * have covered it; ask before draining the pipeline again. */
   if (wildcat_fence_signalled(fence, sequence)) {
      p_atomic_set(&fence->sequence, 0);
      return true;
   }
   if (!timeout)
      return false;

   /*
    * FINISH drains the ring and the fragment pipeline in the ioctl itself
    * and publishes the render-finished point for everything submitted so
    * far, which includes this fence's work.  It can overrun a short
    * timeout.  Nothing smaller orders a host read behind the fragments
    * (docs section 8.15).
    */
   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_FINISH;
   if (drmIoctl(fence->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit)) {
      /* A wedged or stopping engine will never reach the point.  Report
       * the fence signalled, as the synchronous flush this replaces did,
       * rather than leave the client waiting for ever. */
      mesa_logw("wildcat: fence SUBMIT/FINISH failed: %s\n", strerror(errno));
      return true;
   }
   p_atomic_set(&fence->sequence, 0);
   return true;
}

void
wildcat_fence_screen_init(struct pipe_screen *screen)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   wildcat->fallback_fence_reference = screen->fence_reference;
   wildcat->fallback_fence_finish = screen->fence_finish;

   screen->fence_reference = wildcat_fence_reference;
   screen->fence_finish = wildcat_fence_finish;
}

void
wildcat_fence_context_init(struct pipe_context *context)
{
   /* The flush hook makes the fences; see wildcat_flush(). */
   (void)context;
}
