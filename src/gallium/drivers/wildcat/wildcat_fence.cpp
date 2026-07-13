/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_fence.h"
#include "wildcat_screen.h"

static void
wildcat_fence_reference(struct pipe_screen *screen,
                        struct pipe_fence_handle **ptr,
                        struct pipe_fence_handle *fence)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   wildcat->fallback_fence_reference(screen, ptr, fence);
}

static bool
wildcat_fence_finish(struct pipe_screen *screen,
                     struct pipe_context *context,
                     struct pipe_fence_handle *fence,
                     uint64_t timeout)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   return wildcat->fallback_fence_finish(screen, context, fence, timeout);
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
   /* Softpipe fences remain synchronous until the DMA completion UAPI lands. */
   (void)context;
}
