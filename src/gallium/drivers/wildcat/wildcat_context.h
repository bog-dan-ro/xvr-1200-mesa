/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_CONTEXT_H
#define WILDCAT_CONTEXT_H

#include "pipe/p_context.h"

struct pipe_context *
wildcat_context_create(struct pipe_screen *screen, void *priv, unsigned flags);

void wildcat_state_init(struct pipe_context *context);
void wildcat_draw_init(struct pipe_context *context);
void wildcat_transfer_init(struct pipe_context *context);

#endif
