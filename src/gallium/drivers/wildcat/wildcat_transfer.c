/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_context.h"

void
wildcat_transfer_init(struct pipe_context *context)
{
   /* KMS dumb-buffer mappings provide the bootstrap transfer path. */
   (void)context;
}
