/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_context.h"
#include "wildcat_fence.h"
#include "wildcat_screen.h"

struct pipe_context *
wildcat_context_create(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);
   struct pipe_context *context =
      wildcat->fallback_context_create(screen, priv, flags);

   if (!context)
      return nullptr;

   wildcat_state_init(context);
   wildcat_draw_init(context);
   wildcat_transfer_init(context);
   wildcat_fence_context_init(context);

   return context;
}
