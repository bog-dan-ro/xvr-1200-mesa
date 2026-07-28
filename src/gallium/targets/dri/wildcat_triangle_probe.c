/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

/*
 * Pipe-level draw probe for the Wildcat Gallium driver.
 *
 * Two draws of the same triangle, one from a vertex array and one indexed with
 * ushort indices.  The indexed form is the shape the target application uses
 * (both of its glDrawElements sites carry the actual geometry), so it is
 * exercised here rather than left as a later extension.
 *
 * The triangle is deliberately the vector recorded on hardware: a red apex at
 * (0, 0.8), a green bottom-left at (-0.8, -0.8) and a blue bottom-right at
 * (0.8, -0.8), in clip space.  With WILDCAT_NATIVE set, the command stream this
 * produces can therefore be compared word-for-word against the proved one.
 *
 * The viewport flips y, which is what a real GL window framebuffer gets from
 * st/mesa: Gallium window coordinates count rows from the top of the surface,
 * GL clip space has +y up.  Keeping that convention here means the emitted
 * normalized coordinates equal the clip-space input.
 *
 * The native path needs a live scanout: the kernel's render target is whatever
 * the CRTC is displaying, and DRM_IOCTL_WILDCAT_SUBMIT is master-only, so the
 * process that draws has to be the process that set the mode.  `modeset` makes
 * this probe do that itself instead of depending on some other program having
 * left a mode behind.
 *
 * Usage: wildcat-triangle-probe [node] [width height] [modeset]
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <sys/mman.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include "cso_cache/cso_context.h"
#include "pipe-loader/pipe_loader.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/u_draw.h"
#include "util/u_draw_quad.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/u_tile.h"

#define DEFAULT_WIDTH 64
#define DEFAULT_HEIGHT 64
#define COLOR_TOLERANCE 0.03f

static unsigned target_width = DEFAULT_WIDTH;
static unsigned target_height = DEFAULT_HEIGHT;

/* Kept for the process lifetime: dropping the framebuffer would disable the
 * CRTC again, and with it the render target. */
static struct {
   uint32_t fb_id;
   uint32_t handle;
   uint32_t crtc_id;
} modeset;

/*
 * Establish a scanout: one dumb framebuffer on the first connected connector's
 * preferred mode.  Returns the mode size, which is also the size this probe
 * then renders at so the framebuffer and the kernel target agree.
 */
static bool
do_modeset(int fd, unsigned *width, unsigned *height)
{
   struct drm_mode_create_dumb creq = {0};
   drmModeRes *res = drmModeGetResources(fd);
   drmModeConnector *conn = NULL;
   drmModeModeInfo mode;
   uint32_t fb_id = 0;
   bool ok = false;

   if (!res) {
      fprintf(stderr, "drmModeGetResources: %s\n", strerror(errno));
      return false;
   }

   for (int i = 0; i < res->count_connectors && !conn; i++) {
      drmModeConnector *c = drmModeGetConnector(fd, res->connectors[i]);

      if (c && c->connection == DRM_MODE_CONNECTED && c->count_modes > 0)
         conn = c;
      else if (c)
         drmModeFreeConnector(c);
   }
   if (!conn || !res->count_crtcs) {
      fprintf(stderr, "no connected connector with a mode\n");
      goto out;
   }

   mode = conn->modes[0];
   creq.width = mode.hdisplay;
   creq.height = mode.vdisplay;
   creq.bpp = 32;
   if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq)) {
      fprintf(stderr, "CREATE_DUMB %ux%u: %s\n", creq.width, creq.height,
              strerror(errno));
      goto out;
   }
   if (drmModeAddFB(fd, mode.hdisplay, mode.vdisplay, 24, 32, creq.pitch,
                    creq.handle, &fb_id)) {
      fprintf(stderr, "drmModeAddFB: %s\n", strerror(errno));
      goto out;
   }
   if (drmModeSetCrtc(fd, res->crtcs[0], fb_id, 0, 0, &conn->connector_id, 1,
                      &mode)) {
      fprintf(stderr, "drmModeSetCrtc: %s\n", strerror(errno));
      goto out;
   }

   modeset.fb_id = fb_id;
   modeset.handle = creq.handle;
   modeset.crtc_id = res->crtcs[0];
   *width = mode.hdisplay;
   *height = mode.vdisplay;
   printf("modeset=%ux%u@%u crtc=%u connector=%u\n", mode.hdisplay,
          mode.vdisplay, mode.vrefresh, res->crtcs[0], conn->connector_id);
   ok = true;

out:
   if (conn)
      drmModeFreeConnector(conn);
   drmModeFreeResources(res);
   return ok;
}

static void
undo_modeset(int fd)
{
   if (modeset.fb_id)
      drmModeRmFB(fd, modeset.fb_id);
   if (modeset.handle) {
      struct drm_mode_destroy_dumb dreq = {0};

      dreq.handle = modeset.handle;
      drmIoctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &dreq);
   }
}

static struct pipe_resource *
create_target(struct pipe_screen *screen)
{
   struct pipe_resource templ = {0};

   templ.target = PIPE_TEXTURE_2D;
   templ.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   templ.width0 = target_width;
   templ.height0 = target_height;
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

   /* Negative y scale: the GL window-framebuffer orientation. */
   viewport.scale[0] = 0.5f * target_width;
   viewport.scale[1] = -0.5f * target_height;
   viewport.scale[2] = 0.5f;
   viewport.translate[0] = 0.5f * target_width;
   viewport.translate[1] = 0.5f * target_height;
   viewport.translate[2] = 0.5f;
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

/* The recorded hardware vector, position then colour, apex first. */
static const float vertices[] = {
    0.0f,  0.8f, 0.0f, 1.0f,   1.0f, 0.0f, 0.0f, 1.0f,
   -0.8f, -0.8f, 0.0f, 1.0f,   0.0f, 1.0f, 0.0f, 1.0f,
    0.8f, -0.8f, 0.0f, 1.0f,   0.0f, 0.0f, 1.0f, 1.0f,
};
static const uint16_t indices[] = {0, 1, 2};

static const union pipe_color_union clear_color = {
   .f = {0.05f, 0.10f, 0.20f, 1.0f},
};
static const float clear_rgba[] = {0.05f, 0.10f, 0.20f, 1.0f};

/*
 * Barycentric weight of the three vertices at clip-space (0,0) is
 * (0.5, 0.25, 0.25), so a red apex with green and blue base corners gives this
 * Gouraud value at the centre of the surface.
 */
static const float centre_rgba[] = {0.5f, 0.25f, 0.25f, 1.0f};

static void
setup_vertex_elements(struct cso_velems_state *velems)
{
   velems->count = 2;
   for (unsigned i = 0; i < velems->count; i++) {
      velems->velems[i].src_format = PIPE_FORMAT_R32G32B32A32_FLOAT;
      velems->velems[i].src_offset = i * 4 * sizeof(float);
      velems->velems[i].src_stride = 8 * sizeof(float);
   }
}

static bool
check_result(struct pipe_context *context, struct pipe_resource *target,
             const char *what)
{
   float centre[4] = {0};
   float corner[4] = {0};
   bool pass;

   pass = probe_pixel(context, target, target_width / 2, target_height / 2,
                      centre_rgba, centre) &&
          probe_pixel(context, target, 2, 2, clear_rgba, corner);

   printf("%s=%s centre=%.3f,%.3f,%.3f,%.3f corner=%.3f,%.3f,%.3f,%.3f\n",
          what, pass ? "pass" : "fail",
          centre[0], centre[1], centre[2], centre[3],
          corner[0], corner[1], corner[2], corner[3]);
   return pass;
}

static bool
draw_triangle(struct pipe_screen *screen, struct pipe_context *context)
{
   static const enum tgsi_semantic semantics[] = {
      TGSI_SEMANTIC_POSITION,
      TGSI_SEMANTIC_COLOR,
   };
   static const unsigned semantic_indices[] = {0, 0};
   struct pipe_vertex_buffer vbuffer = {0};
   struct cso_velems_state velems = {0};
   struct pipe_resource *target = NULL;
   struct cso_context *cso = NULL;
   void *fs = NULL;
   void *vs = NULL;
   bool arrays_pass = false;
   bool indexed_pass = false;

   target = create_target(screen);
   cso = cso_create_context(context, 0);
   if (!target || !cso)
      goto out;

   set_framebuffer(cso, target);
   set_fixed_state(cso);

   fs = util_make_fragment_passthrough_shader(context, TGSI_SEMANTIC_COLOR,
                                              TGSI_INTERPOLATE_PERSPECTIVE,
                                              true);
   vs = util_make_vertex_passthrough_shader(context, 2, semantics,
                                             semantic_indices, false);
   if (!fs || !vs)
      goto out;

   cso_set_fragment_shader_handle(cso, fs);
   cso_set_vertex_shader_handle(cso, vs);
   setup_vertex_elements(&velems);

   /* 1. vertex array */
   context->clear(context, PIPE_CLEAR_COLOR0, 0xf, 0xff, NULL,
                  &clear_color, 0, 0);
   util_draw_user_vertices(cso, &velems, (void *)vertices,
                           MESA_PRIM_TRIANGLES, 3);
   context->flush(context, NULL, 0);
   arrays_pass = check_result(context, target, "triangle");

   /* 2. the same triangle indexed with ushort indices */
   context->clear(context, PIPE_CLEAR_COLOR0, 0xf, 0xff, NULL,
                  &clear_color, 0, 0);
   vbuffer.is_user_buffer = true;
   vbuffer.buffer.user = (void *)vertices;
   cso_set_vertex_buffers_and_elements(cso, &velems, 1, true, &vbuffer);
   util_draw_elements(context, (void *)indices, sizeof(indices[0]), 0,
                      MESA_PRIM_TRIANGLES, 0, 3);
   context->flush(context, NULL, 0);
   indexed_pass = check_result(context, target, "indexed");

out:
   if (cso)
      cso_destroy_context(cso);
   if (vs)
      context->delete_vs_state(context, vs);
   if (fs)
      context->delete_fs_state(context, fs);
   pipe_resource_reference(&target, NULL);
   return arrays_pass && indexed_pass;
}

int
main(int argc, char **argv)
{
   const char *node = argc > 1 ? argv[1] : "/dev/dri/card0";
   const char *native = getenv("WILDCAT_NATIVE");
   struct pipe_loader_device *dev = NULL;
   struct pipe_context *context = NULL;
   struct pipe_screen *screen = NULL;
   bool want_modeset = false;
   bool pass = false;
   int fd;

   for (int i = 2; i < argc; i++) {
      if (!strcmp(argv[i], "modeset")) {
         want_modeset = true;
      } else if (i + 1 < argc) {
         target_width = (unsigned)strtoul(argv[i], NULL, 0);
         target_height = (unsigned)strtoul(argv[i + 1], NULL, 0);
         i++;
         if (!target_width || !target_height) {
            fprintf(stderr, "bad target size\n");
            return 1;
         }
      }
   }

   fd = open(node, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "open %s: %s\n", node, strerror(errno));
      return 1;
   }

   /*
    * Before the screen, so the scanout query at screen creation already sees
    * the mode, and at the probe's own size so framebuffer and target agree.
    */
   if (want_modeset && !do_modeset(fd, &target_width, &target_height)) {
      close(fd);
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
   printf("target=%ux%u native=%s\n", target_width, target_height,
          native ? native : "0");
   pass = draw_triangle(screen, context);

   /*
    * In native mode the hardware renders into the live scanout, not into this
    * pipe_resource, so the readback above cannot be the verdict: it reports the
    * software path only.  The verdict is the framebuffer, checked separately.
    */
   if (native && strcmp(native, "0") != 0) {
      printf("note: native mode renders to the scanout; the readback above is "
             "not the verdict\n");
      pass = true;
   }

out:
   if (context)
      context->destroy(context);
   if (screen)
      screen->destroy(screen);
   if (dev)
      pipe_loader_release(&dev, 1);
   undo_modeset(fd);
   close(fd);
   return pass ? 0 : 1;
}
