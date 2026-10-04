/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_FENCE_H
#define WILDCAT_FENCE_H

#include <stdint.h>

struct pipe_context;
struct pipe_fence_handle;
struct pipe_screen;

void wildcat_fence_screen_init(struct pipe_screen *screen);
void wildcat_fence_context_init(struct pipe_context *context);

/*
 * A fence for native work submitted up to `sequence` but not yet known to
 * be render-finished.  Zero gives the always-signalled softpipe fence.
 * NULL only when out of memory.
 */
struct pipe_fence_handle *wildcat_fence_create(struct pipe_screen *screen,
                                               uint64_t sequence);

#endif
