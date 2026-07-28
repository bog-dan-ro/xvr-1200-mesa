/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_context.h"
#include "wildcat_vbuf.h"

void
wildcat_draw_init(struct pipe_context *context)
{
   /*
    * draw_vbo itself stays softpipe's: it already feeds the draw module, and
    * the draw module is where post-transform vertices become available.  What
    * changes is where the draw module sends them — see wildcat_vbuf.cpp.
    */
   wildcat_vbuf_install(context);
}
