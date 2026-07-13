/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_context.h"

void
wildcat_draw_init(struct pipe_context *context)
{
   /* The first hardware hook will replace draw_vbo with CG packet emission. */
   (void)context;
}
