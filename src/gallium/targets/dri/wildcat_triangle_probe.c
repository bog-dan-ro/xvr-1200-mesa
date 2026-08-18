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
 * `fragment` enables the AVP-relevant GL_GREATER/reference-zero alpha test and
 * GL_SRC_ALPHA/GL_ONE additive blend state, with alpha 0.5 vertices.
 *
 * Usage: wildcat-triangle-probe [node] [width height] [modeset] [fragment]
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
#include "util/blend.h"
#include "util/format/u_format.h"
#include "util/u_draw.h"
#include "util/u_draw_quad.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/u_tile.h"

#define DEFAULT_WIDTH 64
#define DEFAULT_HEIGHT 64
/* The one geometry the kernel bootstrap oracle covers; see do_modeset(). */
#define ORACLE_WIDTH 1280
#define ORACLE_HEIGHT 1024
#define COLOR_TOLERANCE 0.03f

static unsigned target_width = DEFAULT_WIDTH;
static unsigned target_height = DEFAULT_HEIGHT;
static bool fragment_state;

/* Kept for the process lifetime: dropping the framebuffer would disable the
 * CRTC again, and with it the render target. */
static struct {
   uint32_t fb_id;
   uint32_t handle;
   uint32_t crtc_id;
} modeset;

/*
 * Establish a scanout: one dumb framebuffer at exactly the requested size.
 *
 * The size is not negotiable and the preferred mode is deliberately not used.
 * The kernel target geometry is covered by an independent bootstrap oracle at
 * one specific size, and drm-wildcat/tests/wc3dtest.c refuses to run at any
 * other for the same reason: a hardware result at an untested geometry would
 * confound two changes at once.
 */
static bool
do_modeset(int fd, unsigned width, unsigned height)
{
   struct drm_mode_create_dumb creq = {0};
   drmModeRes *res = drmModeGetResources(fd);
   drmModeConnector *conn = NULL;
   drmModeModeInfo mode;
   uint32_t fb_id = 0;
   int index = -1;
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

   for (int i = 0; i < conn->count_modes; i++) {
      if (conn->modes[i].hdisplay == width &&
          conn->modes[i].vdisplay == height) {
         index = i;
         break;
      }
   }
   if (index < 0) {
      fprintf(stderr, "mode %ux%u is unavailable on connector %u\n", width,
              height, conn->connector_id);
      goto out;
   }

   mode = conn->modes[index];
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

/* ---- scanout verdict ------------------------------------------------------
 *
 * In native mode the hardware renders into the live scanout in VRAM, not into
 * the pipe_resource GL believes in, so the verdict has to be read from IMAGE0.
 * That is BAR0 offset 0, XRGB8888 as R,G,B,X bytes in memory order, with the
 * hardware stride rounded up to a power of two — the same view
 * /root/wildcat/fbpix uses.
 */

static unsigned
next_pow2(unsigned value)
{
   unsigned result = 1;

   while (result < value)
      result <<= 1;
   return result;
}

struct sample {
   unsigned x, y;
   uint8_t r, g, b;
};

static bool
read_samples(const char *node, unsigned width, unsigned height,
             struct sample *samples, unsigned n_samples)
{
   char path[256];
   const char *card = strrchr(node, '/');
   unsigned stride = next_pow2(width);
   size_t size = (size_t)stride * height * 4;
   volatile const uint8_t *bar;
   int fd;

   snprintf(path, sizeof(path), "/sys/class/drm/%s/device/resource0",
            card ? card + 1 : node);
   fd = open(path, O_RDONLY);
   if (fd < 0) {
      fprintf(stderr, "open %s: %s\n", path, strerror(errno));
      return false;
   }

   bar = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
   close(fd);
   if (bar == MAP_FAILED) {
      fprintf(stderr, "mmap %s: %s\n", path, strerror(errno));
      return false;
   }

   for (unsigned i = 0; i < n_samples; i++) {
      size_t off = ((size_t)samples[i].y * stride + samples[i].x) * 4;

      samples[i].r = bar[off];
      samples[i].g = bar[off + 1];
      samples[i].b = bar[off + 2];
   }

   munmap((void *)bar, size);
   return true;
}

/*
 * Check the triangle in IMAGE0.  The centre value is a real interpolation
 * check; the near-vertex points need the right colour to dominate *strongly*,
 * which pins orientation without depending on exact interpolation and without
 * being satisfied by a background that happens to lean the same way; the
 * outside points must carry the clear colour.
 *
 * The background is whatever cleared last.  With pbuffer_clear=1 the kernel adds
 * an opaque-black clear to every DRAW, so it is uniformly black; with
 * pbuffer_clear=0 it is uniformly this probe's own clear colour.  Both modes are
 * accepted, but a mixture is a coverage failure.
 */
static bool
check_scanout(const char *node, unsigned width, unsigned height)
{
   /* Clip space (0,0) has barycentric weight (0.5, 0.25, 0.25). */
   const int centre_expect[3] = {128, 64, 64};
   const int centre_tolerance = 28;
   struct sample s[] = {
      {width / 2, height / 2, 0, 0, 0},           /* 0 centre        */
      {width / 2, height * 3 / 20, 0, 0, 0},      /* 1 below the apex */
      {width * 5 / 32, height * 7 / 8, 0, 0, 0},  /* 2 bottom-left   */
      {width * 27 / 32, height * 7 / 8, 0, 0, 0}, /* 3 bottom-right  */
      {width / 64, height / 64, 0, 0, 0},         /* 4 outside       */
      {width - 8, height / 64, 0, 0, 0},          /* 5 outside       */
      {width / 2, height - 8, 0, 0, 0},           /* 6 outside       */
   };
   const unsigned n = sizeof(s) / sizeof(s[0]);
   bool pass = true;
   bool black_background = true;
   bool clear_background = true;

   if (!read_samples(node, width, height, s, n))
      return false;

   for (unsigned i = 0; i < n; i++) {
      printf("  IMAGE0 (%4u,%4u) R=%02x G=%02x B=%02x\n", s[i].x, s[i].y,
             s[i].r, s[i].g, s[i].b);
   }

   for (unsigned c = 0; c < 3; c++) {
      const int got = c == 0 ? s[0].r : c == 1 ? s[0].g : s[0].b;

      if (abs(got - centre_expect[c]) > centre_tolerance) {
         printf("  centre component %u is %02x, expected %02x +/- %d\n", c, got,
                centre_expect[c], centre_tolerance);
         pass = false;
      }
   }

   /* Strongly dominant, so a blue-leaning clear colour cannot pass for the blue
    * vertex.  The bottom-right sample also sits past x=1024 and therefore gates
    * the kernel's first-use live-clip restore. */
   if (!(s[1].r > 0x80 && s[1].r > s[1].g && s[1].r > s[1].b)) {
      printf("  the apex is not strongly red\n");
      pass = false;
   }
   if (!(s[2].g > 0x80 && s[2].g > s[2].r && s[2].g > s[2].b)) {
      printf("  the bottom-left corner is not strongly green\n");
      pass = false;
   }
   if (!(s[3].b > 0x80 && s[3].b > s[3].r && s[3].b > s[3].g)) {
      printf("  the bottom-right corner is not strongly blue\n");
      pass = false;
   }
   /* Every outside point must agree on whichever clear ran last. */
   for (unsigned i = 4; i < n; i++) {
      const bool black = !s[i].r && !s[i].g && !s[i].b;
      const bool clear_colour = s[i].r == 13 && s[i].g == 26 && s[i].b == 51;

      black_background &= black;
      clear_background &= clear_colour;
   }
   if (!black_background && !clear_background) {
      printf("  outside samples are neither uniformly black nor uniformly "
             "the clear colour\n");
      pass = false;
   }

   printf("scanout=%s\n", pass ? "pass" : "fail");
   return pass;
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
   if (fragment_state) {
      blend.rt[0].blend_enable = 1;
      blend.rt[0].rgb_func = PIPE_BLEND_ADD;
      blend.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      blend.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_ONE;
      blend.rt[0].alpha_func = PIPE_BLEND_ADD;
      blend.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      blend.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_ONE;
      dsa.alpha_enabled = 1;
      dsa.alpha_func = PIPE_FUNC_GREATER;
      dsa.alpha_ref_value = 0.0f;
   }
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
static const float fragment_vertices[] = {
    0.0f,  0.8f, 0.0f, 1.0f,   1.0f, 0.0f, 0.0f, 0.5f,
   -0.8f, -0.8f, 0.0f, 1.0f,   0.0f, 1.0f, 0.0f, 0.5f,
    0.8f, -0.8f, 0.0f, 1.0f,   0.0f, 0.0f, 1.0f, 0.5f,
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
static const float fragment_centre_rgba[] = {
   0.30f, 0.225f, 0.325f, 1.0f,
};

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
                      fragment_state ? fragment_centre_rgba : centre_rgba,
                      centre) &&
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
   const float *draw_vertices =
      fragment_state ? fragment_vertices : vertices;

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
   util_draw_user_vertices(cso, &velems, (void *)draw_vertices,
                           MESA_PRIM_TRIANGLES, 3);
   context->flush(context, NULL, 0);
   arrays_pass = check_result(context, target, "triangle");

   /* 2. the same triangle indexed with ushort indices */
   context->clear(context, PIPE_CLEAR_COLOR0, 0xf, 0xff, NULL,
                  &clear_color, 0, 0);
   vbuffer.is_user_buffer = true;
   vbuffer.buffer.user = (void *)draw_vertices;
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
   bool explicit_size = false;
   bool pass = false;
   int fd;

   for (int i = 2; i < argc; i++) {
      if (!strcmp(argv[i], "modeset")) {
         want_modeset = true;
      } else if (!strcmp(argv[i], "fragment")) {
         fragment_state = true;
      } else if (i + 1 < argc) {
         target_width = (unsigned)strtoul(argv[i], NULL, 0);
         target_height = (unsigned)strtoul(argv[i + 1], NULL, 0);
         explicit_size = true;
         i++;
         if (!target_width || !target_height) {
            fprintf(stderr, "bad target size\n");
            return 1;
         }
      }
   }
   if (want_modeset && !explicit_size) {
      /* The geometry the kernel bootstrap oracle covers. */
      target_width = ORACLE_WIDTH;
      target_height = ORACLE_HEIGHT;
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
   if (want_modeset && !do_modeset(fd, target_width, target_height)) {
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
   printf("fragment=%u\n", fragment_state);
   /*
    * The render target's alpha-ness, which the driver turns into
    * wc3c_fragment_state::alpha_buffer and which therefore decides both the
    * destination-alpha word and whether vertices carry alpha at all.  Reported
    * rather than assumed by check_mesa_draw_stream.py: it is this probe's own
    * choice of format (create_target), so the checker deriving it from here is
    * still deriving the stream independently of the emitter.
    */
   printf("alpha_buffer=%u\n",
          util_format_has_alpha(PIPE_FORMAT_R8G8B8A8_UNORM) ? 1u : 0u);
   pass = draw_triangle(screen, context);

   /*
    * In native mode the hardware renders into the live scanout, not into this
    * pipe_resource, so the readback above reports the software path only and
    * cannot be the verdict.  IMAGE0 is.
    */
   if (native && strcmp(native, "0") != 0) {
      const char *no_submit = getenv("WILDCAT_NO_SUBMIT");

      printf("note: native mode renders to the scanout, so the readback above "
             "is not the verdict\n");
      if (no_submit && strcmp(no_submit, "0") != 0) {
         /* Nothing reached the engine; the verdict is the emitted stream, which
          * check_mesa_draw_stream.py judges. */
         printf("scanout=skipped (WILDCAT_NO_SUBMIT)\n");
         pass = true;
      } else if (!want_modeset) {
         printf("scanout=skipped (pass `modeset` to make this probe own the "
                "mode, which is what makes the geometry known)\n");
         pass = true;
      } else {
         pass = check_scanout(node, target_width, target_height);
      }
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
