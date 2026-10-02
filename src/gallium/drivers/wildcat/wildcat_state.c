/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_context.h"

void
wildcat_state_init(struct pipe_context *context)
{
   /* Softpipe owns state until fixed-function Wildcat atoms are enabled. */
   (void)context;
}
