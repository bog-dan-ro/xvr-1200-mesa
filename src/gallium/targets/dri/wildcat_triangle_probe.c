/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "cso_cache/cso_context.h"
#include "pipe-loader/pipe_loader.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/u_draw_quad.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/u_tile.h"

#define TARGET_WIDTH 64
#define TARGET_HEIGHT 64
#define COLOR_TOLERANCE 0.03f

static struct pipe_resource *
create_target(struct pipe_screen *screen)
{
   struct pipe_resource templ = {0};

   templ.target = PIPE_TEXTURE_2D;
   templ.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   templ.width0 = TARGET_WIDTH;
   templ.height0 = TARGET_HEIGHT;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.usage = PIPE_USAGE_DEFAULT;
   templ.bind = PIPE_BIND_RENDER_TARGET;

   return screen->resource_create(screen, &templ);
}

static void
set_framebuffer(struct cso_context *cso, struct pipe_resource *target)
{
   struct pipe_framebuffer_state fb = {0};

   fb.width = target->width0;
   fb.height = target->height0;
   fb.nr_cbufs = 1;
   fb.cbufs[0].format = target->format;
   fb.cbufs[0].texture = target;
   cso_set_framebuffer(cso, &fb);
}

static void
set_fixed_state(struct cso_context *cso)
{
   struct pipe_blend_state blend = {0};
   struct pipe_depth_stencil_alpha_state dsa = {{{0}}};
   struct pipe_rasterizer_state rasterizer = {0};
   struct pipe_viewport_state viewport = {0};

   blend.rt[0].colormask = PIPE_MASK_RGBA;
   cso_set_blend(cso, &blend);
   cso_set_depth_stencil_alpha(cso, &dsa);

   rasterizer.half_pixel_center = 1;
   rasterizer.bottom_edge_rule = 1;
   rasterizer.depth_clip_near = 1;
   rasterizer.depth_clip_far = 1;
   cso_set_rasterizer(cso, &rasterizer);

   viewport.scale[0] = 0.5f * TARGET_WIDTH;
   viewport.scale[1] = 0.5f * TARGET_HEIGHT;
   viewport.scale[2] = 1.0f;
   viewport.translate[0] = 0.5f * TARGET_WIDTH;
   viewport.translate[1] = 0.5f * TARGET_HEIGHT;
   viewport.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   viewport.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   viewport.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   viewport.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   cso_set_viewport(cso, &viewport);
}

static bool
probe_pixel(struct pipe_context *context, struct pipe_resource *target,
            unsigned x, unsigned y, const float expected[4], float actual[4])
{
   struct pipe_transfer *transfer = NULL;
   void *map;

   map = pipe_texture_map(context, target, 0, 0, PIPE_MAP_READ,
                          x, y, 1, 1, &transfer);
   if (!map)
      return false;

   pipe_get_tile_rgba(transfer, map, 0, 0, 1, 1, target->format, actual);
   pipe_texture_unmap(context, transfer);

   for (unsigned i = 0; i < 4; i++) {
      if (fabsf(actual[i] - expected[i]) >= COLOR_TOLERANCE)
         return false;
   }
   return true;
}

static bool
draw_triangle(struct pipe_screen *screen, struct pipe_context *context)
{
   static const enum tgsi_semantic semantics[] = {
      TGSI_SEMANTIC_POSITION,
      TGSI_SEMANTIC_GENERIC,
   };
   static const unsigned semantic_indices[] = {0, 0};
   static const float vertices[] = {
      -0.8f, -0.8f, 0.0f, 1.0f,   1.0f, 0.0f, 0.0f, 1.0f,
       0.8f, -0.8f, 0.0f, 1.0f,   1.0f, 0.0f, 0.0f, 1.0f,
       0.0f,  0.8f, 0.0f, 1.0f,   1.0f, 0.0f, 0.0f, 1.0f,
   };
   static const union pipe_color_union clear_color = {
      .f = {0.05f, 0.10f, 0.20f, 1.0f},
   };
   static const float red[] = {1.0f, 0.0f, 0.0f, 1.0f};
   static const float clear[] = {0.05f, 0.10f, 0.20f, 1.0f};
   struct cso_velems_state velems = {0};
   struct pipe_resource *target = NULL;
   struct cso_context *cso = NULL;
   float center[4] = {0};
   float corner[4] = {0};
   void *fs = NULL;
   void *vs = NULL;
   bool pass = false;

   target = create_target(screen);
   cso = cso_create_context(context, 0);
   if (!target || !cso)
      goto out;

   set_framebuffer(cso, target);
   set_fixed_state(cso);
   context->clear(context, PIPE_CLEAR_COLOR0, 0xf, 0xff, NULL,
                  &clear_color, 0, 0);

   fs = util_make_fragment_passthrough_shader(context, TGSI_SEMANTIC_GENERIC,
                                               TGSI_INTERPOLATE_LINEAR, true);
   vs = util_make_vertex_passthrough_shader(context, 2, semantics,
                                             semantic_indices, false);
   if (!fs || !vs)
      goto out;

   cso_set_fragment_shader_handle(cso, fs);
   cso_set_vertex_shader_handle(cso, vs);

   velems.count = 2;
   for (unsigned i = 0; i < velems.count; i++) {
      velems.velems[i].src_format = PIPE_FORMAT_R32G32B32A32_FLOAT;
      velems.velems[i].src_offset = i * 4 * sizeof(float);
      velems.velems[i].src_stride = 8 * sizeof(float);
   }

   util_draw_user_vertices(cso, &velems, (void *)vertices,
                           MESA_PRIM_TRIANGLES, 3);
   context->flush(context, NULL, 0);

   pass = probe_pixel(context, target, TARGET_WIDTH / 2, TARGET_HEIGHT / 2,
                      red, center) &&
          probe_pixel(context, target, 2, 2, clear, corner);

   printf("triangle=%s center=%.3f,%.3f,%.3f,%.3f "
          "corner=%.3f,%.3f,%.3f,%.3f\n",
          pass ? "pass" : "fail",
          center[0], center[1], center[2], center[3],
          corner[0], corner[1], corner[2], corner[3]);

out:
   if (cso)
      cso_destroy_context(cso);
   if (vs)
      context->delete_vs_state(context, vs);
   if (fs)
      context->delete_fs_state(context, fs);
   pipe_resource_reference(&target, NULL);
   return pass;
}

int
main(int argc, char **argv)
{
   const char *node = argc > 1 ? argv[1] : "/dev/dri/card0";
   struct pipe_loader_device *dev = NULL;
   struct pipe_context *context = NULL;
   struct pipe_screen *screen = NULL;
   bool pass = false;
   int fd;

   fd = open(node, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "open %s: %s\n", node, strerror(errno));
      return 1;
   }

   if (!pipe_loader_drm_probe_fd(&dev, fd, false)) {
      fprintf(stderr, "pipe-loader failed to probe %s\n", node);
      goto out;
   }

   screen = pipe_loader_create_screen(dev, false);
   if (!screen) {
      fprintf(stderr, "pipe-loader failed to create the Wildcat screen\n");
      goto out;
   }

   context = screen->context_create(screen, NULL, 0);
   if (!context) {
      fprintf(stderr, "Wildcat screen failed to create a pipe context\n");
      goto out;
   }

   printf("screen=%s\n", screen->get_name(screen));
   pass = draw_triangle(screen, context);

out:
   if (context)
      context->destroy(context);
   if (screen)
      screen->destroy(screen);
   if (dev)
      pipe_loader_release(&dev, 1);
   close(fd);
   return pass ? 0 : 1;
}
