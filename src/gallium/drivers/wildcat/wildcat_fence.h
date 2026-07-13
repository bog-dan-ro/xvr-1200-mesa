/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_FENCE_H
#define WILDCAT_FENCE_H

struct pipe_context;
struct pipe_screen;

void wildcat_fence_screen_init(struct pipe_screen *screen);
void wildcat_fence_context_init(struct pipe_context *context);

#endif
