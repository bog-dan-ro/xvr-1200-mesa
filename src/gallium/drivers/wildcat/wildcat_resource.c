/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "wildcat_resource.h"
#include "wildcat_screen.h"

static struct pipe_resource *
wildcat_resource_create(struct pipe_screen *screen,
                        const struct pipe_resource *templ)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   return wildcat->fallback_resource_create(screen, templ);
}

static struct pipe_resource *
wildcat_resource_create_front(struct pipe_screen *screen,
                              const struct pipe_resource *templ,
                              const void *map_front_private)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   return wildcat->fallback_resource_create_front(screen, templ,
                                                   map_front_private);
}

static struct pipe_resource *
wildcat_resource_from_handle(struct pipe_screen *screen,
                             const struct pipe_resource *templ,
                             struct winsys_handle *handle,
                             unsigned usage)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   return wildcat->fallback_resource_from_handle(screen, templ, handle, usage);
}

static bool
wildcat_resource_get_handle(struct pipe_screen *screen,
                            struct pipe_context *context,
                            struct pipe_resource *resource,
                            struct winsys_handle *handle,
                            unsigned usage)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   return wildcat->fallback_resource_get_handle(screen, context, resource,
                                                 handle, usage);
}

static void
wildcat_resource_destroy(struct pipe_screen *screen,
                         struct pipe_resource *resource)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   /* A window-system buffer's snapshot goes with it (ABI 1.66). */
   wildcat_snapshots_release(&wildcat->snapshots, wildcat->drm_fd, resource);
   wildcat->fallback_resource_destroy(screen, resource);
}

void
wildcat_resource_screen_init(struct pipe_screen *screen)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   wildcat->fallback_resource_create = screen->resource_create;
   wildcat->fallback_resource_create_front = screen->resource_create_front;
   wildcat->fallback_resource_from_handle = screen->resource_from_handle;
   wildcat->fallback_resource_get_handle = screen->resource_get_handle;
   wildcat->fallback_resource_destroy = screen->resource_destroy;

   screen->resource_create = wildcat_resource_create;
   screen->resource_create_front = wildcat_resource_create_front;
   screen->resource_from_handle = wildcat_resource_from_handle;
   screen->resource_get_handle = wildcat_resource_get_handle;
   screen->resource_destroy = wildcat_resource_destroy;
}
