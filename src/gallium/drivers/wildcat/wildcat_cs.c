/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include <xf86drm.h>
#include <xf86drmMode.h>

#include "util/log.h"
#include "util/u_debug.h"
#include "util/u_endian.h"
#include "util/u_math.h"
#include "util/os_time.h"

#include "wildcat_cs.h"

/* Scalar fallback for big-endian architectures without SPARC's fused store. */
static inline uint32_t wildcat_le32(uint32_t v)
{
#if UTIL_ARCH_BIG_ENDIAN
   return (v >> 24) | ((v >> 8) & 0x0000ff00u) |
          ((v << 8) & 0x00ff0000u) | (v << 24);
#else
   return v;
#endif
}

/*
 * Store one host-order command word in the BO's little-endian byte order.
 *
 * On sparc64, a value-based util_cpu_to_le32() becomes an out-of-line
 * __bswapsi2 call.  Even the inline scalar fallback above still spends four
 * integer operations before the store.  ASI_PRIMARY_LITTLE makes the store
 * itself reverse the bytes, which wcasibench proved bit-exact and 1.73x faster
 * for this command stream's 256 KiB working-set regime.
 */
static inline void wildcat_store_le32(uint32_t *dst, uint32_t v)
{
#if UTIL_ARCH_BIG_ENDIAN && defined(__sparc__) && defined(__arch64__)
   __asm__ volatile("stwa %0, [%1] 0x88" : : "r"(v), "r"(dst) : "memory");
#else
   *dst = wildcat_le32(v);
#endif
}

bool
wildcat_cs_query_scanout(int drm_fd, unsigned *width, unsigned *height)
{
   drmModeRes *res;
   bool found = false;

   if (drm_fd < 0)
      return false;

   res = drmModeGetResources(drm_fd);
   if (!res)
      return false;

   for (int i = 0; i < res->count_crtcs && !found; i++) {
      drmModeCrtc *crtc = drmModeGetCrtc(drm_fd, res->crtcs[i]);

      if (!crtc)
         continue;
      if (crtc->mode_valid && crtc->mode.hdisplay && crtc->mode.vdisplay) {
         *width = crtc->mode.hdisplay;
         *height = crtc->mode.vdisplay;
         found = true;
      }
      drmModeFreeCrtc(crtc);
   }

   drmModeFreeResources(res);
   return found;
}

/*
 * Debug knobs.  WILDCAT_DUMP_STREAM prints every submission in host word order
 * (the form the emitter oracle and the kernel-side hardware tests print, so the
 * two are directly comparable).  WILDCAT_NO_SUBMIT stops short of the ioctl,
 * which makes the whole draw path exercisable without touching the engine.
 */
static bool
wildcat_cs_dump_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_DUMP_STREAM", false);
   return cached != 0;
}

static bool
wildcat_cs_submit_disabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_NO_SUBMIT", false);
   return cached != 0;
}

void
wildcat_cs_init(struct wildcat_cs *cs, int drm_fd,
                const struct drm_wildcat_get_info *info)
{
   uint64_t features = info->features;

   memset(cs, 0, sizeof(*cs));
   cs->drm_fd = drm_fd;
   /* Zero from a pre-1.13 kernel, whose bounce was 1 MiB. */
   cs->max_texture_bytes = info->max_texture_bytes ?
      info->max_texture_bytes : (1u << 20) - 0x300u;
   cs->depth_supported = features & DRM_WILDCAT_FEATURE_DEPTH;
   cs->blend_supported = features & DRM_WILDCAT_FEATURE_BLEND;
   cs->dest_alpha_supported = features & DRM_WILDCAT_FEATURE_DEST_ALPHA;
   cs->texture_supported =
      (features & DRM_WILDCAT_FEATURE_TEXTURE) &&
      (features & DRM_WILDCAT_FEATURE_TEXTURE_SAMPLE);
   cs->texture_targets_supported =
      features & DRM_WILDCAT_FEATURE_TEXTURE_TARGETS;
   cs->points_lines_supported =
      features & DRM_WILDCAT_FEATURE_POINTS_LINES;
   cs->primitive_raster.primitive = WC3C_PRIMITIVE_TRIANGLES;
   cs->primitive_raster.point_size = 1.0f;
   cs->primitive_raster.line_width = 1.0f;
   cs->primitive_raster.line_stipple_factor = 1u;
   cs->primitive_raster.line_stipple_pattern = 0xffffu;
   cs->polygon_offset_supported = features & DRM_WILDCAT_FEATURE_POLYGON_OFFSET;
   cs->hwtl_supported = features & DRM_WILDCAT_FEATURE_HW_TNL;
   cs->readback_supported = features & DRM_WILDCAT_FEATURE_READBACK;
   cs->depth_readback_supported = cs->readback_supported &&
      info->abi_major == 1 && info->abi_minor >= 22;
   cs->scissor_supported = features & DRM_WILDCAT_FEATURE_SCISSOR;
   cs->double_buffer_supported =
      info->abi_major == 1 && info->abi_minor >= 14;
   /* ABI 1.15 turned TEX_ALLOC into a real pool.  A pre-1.15 kernel keeps one
    * texture at address 0 and answers a second ALLOC with -EBUSY, so the
    * resident set above has to collapse to a single slot there. */
   cs->tex_pool_bytes = info->tex_pool_bytes;
   cs->multi_texture_supported =
      info->abi_major == 1 && info->abi_minor >= 15 && info->tex_pool_bytes;
   cs->stream.words = cs->words;
   cs->stream.capacity = WILDCAT_CS_MAX_WORDS;
   cs->stream.entries = cs->entries;
   cs->stream.entry_capacity = WC3C_MAX_ENTRIES;
}

static bool
wildcat_cs_pot(uint32_t v)
{
   return v && v <= 2048u && !(v & (v - 1u));
}

bool
wildcat_cs_tex_uploadable(const struct wildcat_cs *cs, uint32_t target,
                          uint32_t width, uint32_t height, uint32_t depth)
{
   /*
    * The sampler's configuration register carries only log2 of each extent
    * (findings p3_texcoord_routing_registers_94_113 section 11), so a
    * non-power-of-two texture is not describable to the hardware on this
    * path at all -- refuse rather than sample garbage.
    */
   if ((target != WC3C_TEX_TARGET_2D && target != WC3C_TEX_TARGET_3D) ||
       !wildcat_cs_pot(width) || !wildcat_cs_pot(height) ||
       !wildcat_cs_pot(depth) ||
       (target == WC3C_TEX_TARGET_2D && depth != 1) ||
       (target == WC3C_TEX_TARGET_3D && !cs->texture_targets_supported))
      return false;
   /*
    * The kernel's TEX_UPLOAD bounce holds a 0x100-byte header, the texels and
    * a 0x200-byte tail (wc_tex_transfer), so anything past what it advertises
    * is -E2BIG there.  Refuse up front: the caller warns and draws untextured
    * instead of discovering it one failed ioctl later.  The global
    * texture-size cap must NOT be clamped for this -- FBO colour attachments
    * are never uploaded to the sampler and legitimately exceed it.
    */
   return (uint64_t)width * height * depth * 4u <= cs->max_texture_bytes;
}

int
wildcat_cs_tex_alloc(struct wildcat_cs *cs, uint32_t target, uint32_t width,
                     uint32_t height, uint32_t depth, uint32_t *out_address)
{
   struct drm_wildcat_texture req;

   if (!cs->texture_supported ||
       !wildcat_cs_tex_uploadable(cs, target, width, height, depth)) {
      errno = EINVAL;
      return -1;
   }

   memset(&req, 0, sizeof(req));
   req.size = cs->texture_targets_supported ? sizeof(req) :
      offsetof(struct drm_wildcat_texture, target);
   req.op = DRM_WILDCAT_TEX_ALLOC;
   req.format = DRM_WILDCAT_TEX_FORMAT_RGBA8;
   req.width = width;
   req.height = height;
   req.target = target == WC3C_TEX_TARGET_3D ?
      DRM_WILDCAT_TEX_TARGET_3D : DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = depth;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req))
      return -1;
   *out_address = req.address;
   return 0;
}

int
wildcat_cs_tex_upload(struct wildcat_cs *cs, uint32_t target, uint32_t address,
                      uint32_t width, uint32_t height, uint32_t depth,
                      const void *rgba8)
{
   struct drm_wildcat_texture req;

   if (!rgba8) {
      errno = EINVAL;
      return -1;
   }
   memset(&req, 0, sizeof(req));
   req.size = cs->texture_targets_supported ? sizeof(req) :
      offsetof(struct drm_wildcat_texture, target);
   req.op = DRM_WILDCAT_TEX_UPLOAD;
   req.format = DRM_WILDCAT_TEX_FORMAT_RGBA8;
   req.width = width;
   req.height = height;
   req.address = address;
   req.data = (uintptr_t)rgba8;
   req.data_size = (uint64_t)width * height * depth * 4u;
   req.target = target == WC3C_TEX_TARGET_3D ?
      DRM_WILDCAT_TEX_TARGET_3D : DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = depth;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req) ? -1 : 0;
}

/*
 * The kernel validates TEX_FREE like every other texture op -- power-of-two
 * extents included -- so the request must echo the allocation's real geometry.
 * A zeroed request is -EINVAL and the blocks stay allocated for the life of the
 * file, which on a full pool means every later TEX_ALLOC is -ENOSPC.
 */
void
wildcat_cs_tex_free(struct wildcat_cs *cs, uint32_t target, uint32_t address,
                    uint32_t width, uint32_t height, uint32_t depth)
{
   struct drm_wildcat_texture req;

   memset(&req, 0, sizeof(req));
   req.size = cs->texture_targets_supported ? sizeof(req) :
      offsetof(struct drm_wildcat_texture, target);
   req.op = DRM_WILDCAT_TEX_FREE;
   req.format = DRM_WILDCAT_TEX_FORMAT_RGBA8;
   req.width = width;
   req.height = height;
   req.address = address;
   req.target = target == WC3C_TEX_TARGET_3D ?
      DRM_WILDCAT_TEX_TARGET_3D : DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = depth;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req))
      mesa_logw("wildcat: TEX_FREE %#x %ux%ux%u failed: %s\n", address,
                width, height, depth, strerror(errno));
}

void
wildcat_cs_bind_texture(struct wildcat_cs *cs, uint32_t target,
                        const uint32_t addresses[6], uint32_t width,
                        uint32_t height, uint32_t depth,
                        uint32_t min_filter, uint32_t mag_filter,
                        uint32_t wrap_s, uint32_t wrap_t, uint32_t wrap_r,
                        uint32_t border_color, uint32_t env_mode,
                        uint32_t base_format)
{
   cs->texture.address = addresses[0];
   memcpy(cs->texture.cube_address, &addresses[1],
          sizeof(cs->texture.cube_address));
   cs->texture.width = width;
   cs->texture.height = height;
   cs->texture.depth = depth;
   cs->texture.target = target;
   cs->texture.enabled = 1;
   cs->texture.min_filter = min_filter;
   cs->texture.mag_filter = mag_filter;
   cs->texture.wrap_s = wrap_s;
   cs->texture.wrap_t = wrap_t;
   cs->texture.wrap_r = wrap_r;
   cs->texture.border_color = border_color;
   cs->texture.env_mode = env_mode;
   cs->texture.base_format = base_format;
   /*
    * Gallium has no fixed-function texture environment: the GL state tracker
    * compiles glTexEnv into the fragment shader, so there is nothing to read
    * back here.  The caller recognizes the bounded MODULATE/REPLACE shader
    * forms and supplies the exact vendor environment/base-format pair.
    */
}

void
wildcat_cs_disable_texture(struct wildcat_cs *cs)
{
   cs->texture.enabled = 0;
   cs->texture.width = 0;
   cs->texture.height = 0;
   cs->texture.depth = 0;
   cs->texture.address = 0;
   memset(cs->texture.cube_address, 0, sizeof(cs->texture.cube_address));
}

bool
wildcat_cs_textured(const struct wildcat_cs *cs)
{
   return cs->texture.enabled != 0;
}

static uint32_t
wildcat_cs_texcoords(const struct wildcat_cs *cs)
{
   return cs->texture.enabled ?
      wc3c_tex_coord_components(cs->texture.target) : 0;
}

static uint32_t
wildcat_cs_texture_vertex_bits(const struct wildcat_cs *cs)
{
   return cs->texture.enabled ?
      wc3c_tex_vertex_bits(cs->texture.target) : 0;
}

int
wildcat_cs_readback(struct wildcat_cs *cs, uint32_t flags,
                    uint32_t x, uint32_t y,
                    uint32_t width, uint32_t height, void *dst,
                    uint32_t stride)
{
   struct drm_wildcat_readback req;

   if (!cs->readback_supported || !dst || !width || !height)
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = sizeof(req);
   req.flags = flags;
   req.x = x;
   req.y = y;
   req.width = width;
   req.height = height;
   req.stride = stride;
   req.data = (uintptr_t)dst;
   req.data_size = (uint64_t)stride * height;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_READBACK, &req) ? -1 : 0;
}

void
wildcat_cs_set_polygon_offset(struct wildcat_cs *cs, bool fill_enabled,
                              float factor, float units)
{
   cs->poly_offset.fill_enabled = fill_enabled;
   cs->poly_offset.factor = factor;
   cs->poly_offset.units = units;
}

/*
 * Texture allocations are deliberately NOT released here: the resident set is
 * owned by wildcat_vbuf.c, which frees it in its own teardown, and the kernel
 * releases everything a closing file still holds in any case (wildcat_postclose
 * -> wc_tex_release_file), which is what covers a client that exits without
 * tearing its GL context down -- ioquake3 does exactly that.
 */
void
wildcat_cs_fini(struct wildcat_cs *cs)
{
   if (cs->bo_map) {
      munmap(cs->bo_map, cs->bo_map_size);
      cs->bo_map = NULL;
   }
   if (cs->bo_handle) {
      struct drm_mode_destroy_dumb dreq = {0};

      dreq.handle = cs->bo_handle;
      drmIoctl(cs->drm_fd, DRM_IOCTL_MODE_DESTROY_DUMB, &dreq);
      cs->bo_handle = 0;
   }
}

/* One 32-bit-per-pixel single-row dumb BO is exactly a word array. */
static bool
wildcat_cs_ensure_bo(struct wildcat_cs *cs)
{
   struct drm_mode_create_dumb creq = {0};
   struct drm_mode_map_dumb mreq = {0};
   void *map;

   if (cs->bo_handle)
      return true;

   creq.width = WILDCAT_CS_MAX_WORDS;
   creq.height = 1;
   creq.bpp = 32;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq)) {
      mesa_logw("wildcat: command BO CREATE_DUMB failed: %s\n",
                   strerror(errno));
      return false;
   }

   mreq.handle = creq.handle;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_MODE_MAP_DUMB, &mreq))
      goto destroy;

   map = mmap(NULL, creq.size, PROT_READ | PROT_WRITE, MAP_SHARED,
              cs->drm_fd, mreq.offset);
   if (map == MAP_FAILED)
      goto destroy;

   cs->bo_handle = creq.handle;
   cs->bo_map = map;
   cs->bo_map_size = creq.size;
   cs->bo_words = (uint32_t)(creq.size / 4);
   return true;

destroy:
   mesa_logw("wildcat: command BO map failed: %s\n", strerror(errno));
   {
      struct drm_mode_destroy_dumb dreq = {0};

      dreq.handle = creq.handle;
      drmIoctl(cs->drm_fd, DRM_IOCTL_MODE_DESTROY_DUMB, &dreq);
   }
   return false;
}

void
wildcat_cs_set_transform(struct wildcat_cs *cs, const float *m)
{
   if (m) {
      memcpy(cs->transform, m, sizeof(cs->transform));
      cs->transform_valid = true;
   } else {
      cs->transform_valid = false;
   }
}

void
wildcat_cs_set_cull(struct wildcat_cs *cs, bool enabled, bool cull_front,
                    bool front_ccw)
{
   cs->cull.enabled = enabled;
   cs->cull.cull_front = cull_front;
   cs->cull.front_ccw = front_ccw;
}

void
wildcat_cs_set_primitive_raster(
   struct wildcat_cs *cs, const struct wc3c_primitive_raster_state *raster)
{
   if (raster)
      cs->primitive_raster = *raster;
   else {
      cs->primitive_raster.primitive = WC3C_PRIMITIVE_TRIANGLES;
      cs->primitive_raster.flatshade = 0;
   }
}

int
wildcat_cs_begin(struct wildcat_cs *cs, uint32_t width, uint32_t height,
                 const struct wc3c_fragment_state *fragment)
{
   bool alpha_effective;

   if (!fragment)
      return -1;
   if (cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES &&
       !cs->points_lines_supported)
      return -1;
   if (wc3c_emit_state_block_hw_primitive(
          &cs->stream, width, height,
          cs->transform_valid ? cs->transform : NULL, &cs->cull,
          &cs->primitive_raster))
      return -1;
   alpha_effective = fragment->alpha_test && fragment->alpha_func != 7;
   cs->rgba_vertices = false;

   /*
    * Texturing first: wc3c_emit_texture_state must precede
    * wc3c_emit_fragment_state, because the kernel arms a "next entry must be
    * VMODES" requirement when a fragment transition implies a new vertex mode,
    * so the fragment block has to be the last thing that moves the mode.
    */
   if (cs->texture.enabled || cs->texture.prev_enabled) {
      struct wc3c_fragment_state textured = *fragment;

      textured.texture = wildcat_cs_texture_vertex_bits(cs);
      wc3c_emit_texture_state_raster(&cs->stream, &cs->texture, &textured,
                                     &cs->primitive_raster);
      cs->texture.prev_enabled = cs->texture.enabled;
      cs->texture.prev_wrap = cs->texture.enabled ?
         wc3c_tex_repeat_mask(cs->texture.target, cs->texture.wrap_s,
                              cs->texture.wrap_t, cs->texture.wrap_r) : 0;
      if (cs->stream.failed)
         return -1;
   }

   /* After the texture block (whose enable arm rewrites the clip-output
    * pair) and before the fragment block (which must stay last to move the
    * vertex mode).  The Cougar offset register persists across submissions,
    * hence prev_armed and the zeroed disarm form. */
   if (cs->polygon_offset_supported &&
       (wc3c_polygon_offset_armed(&cs->poly_offset) ||
        cs->poly_offset.prev_armed)) {
      wc3c_emit_polygon_offset_state_raster(
         &cs->stream, &cs->poly_offset, cs->texture.enabled,
         &cs->primitive_raster);
      cs->poly_offset.prev_armed =
         wc3c_polygon_offset_armed(&cs->poly_offset);
      if (cs->stream.failed)
         return -1;
   }

   if (cs->blend_supported) {
      struct wc3c_fragment_state textured = *fragment;

      textured.texture = wildcat_cs_texture_vertex_bits(cs);
      fragment = &textured;
      wc3c_emit_fragment_state(&cs->stream, fragment);
      cs->rgba_vertices = wc3c_fragment_needs_alpha(fragment);
      return cs->stream.failed ? -1 : 0;
   }

   if (fragment->blend || alpha_effective)
      return -1;
   if (!cs->depth_supported)
      return fragment->depth_test ? -1 : 0;
   wc3c_emit_depth_state(&cs->stream, fragment->depth_func,
                         fragment->depth_write, fragment->depth_test);
   return cs->stream.failed ? -1 : 0;
}

/*
 * Word cost of one triangle packet: the begin framing pair, the packed
 * vertices, and the terminating 0x61c00000.  Kept next to the emitter it
 * mirrors so the two cannot drift apart silently.
 */
static uint32_t
wildcat_cs_prim_words(const struct wildcat_cs *cs, uint32_t n_vertices)
{
   uint32_t stride, iva;

   if (!wc3c_vertex_layout(wildcat_cs_texcoords(cs), cs->rgba_vertices,
                           &stride, &iva))
      return WILDCAT_CS_MAX_WORDS;

   return 3 + n_vertices * stride;
}

bool
wildcat_cs_room_for(const struct wildcat_cs *cs, uint32_t n_vertices)
{
   uint32_t need =
      wildcat_cs_prim_words(cs, n_vertices) + 7 /* flush trailer */;

   if (cs->stream.failed)
      return false;
   if (cs->stream.entry_count + WC3C_TRAILER_ENTRIES >= WC3C_MAX_ENTRIES)
      return false;
   return cs->stream.count + need <= cs->stream.capacity;
}

uint32_t *
wildcat_cs_primitive_payload(struct wildcat_cs *cs, uint32_t n_vertices)
{
   if (!wildcat_cs_room_for(cs, n_vertices))
      return NULL;

   /* Two framing words precede the packed vertices.  Do not advance count:
    * an attribute decoder may still decline the draw while filling this area. */
   return &cs->words[cs->stream.count + 2];
}

uint32_t *
wildcat_cs_triangle_payload(struct wildcat_cs *cs, uint32_t n_vertices)
{
   return wildcat_cs_primitive_payload(cs, n_vertices);
}

int
wildcat_cs_triangles(struct wildcat_cs *cs, const float *vertices,
                     uint32_t n_vertices)
{
   if (!wildcat_cs_room_for(cs, n_vertices))
      return -1;

   /* The cull and target class pick the execution function as well as the
    * three cull packets.  Ordinary/2D masks select 0x10, 0x1a or 0x1b;
    * native STR masks 0x84/0x8c select 0x20/0x22. */
   wc3c_emit_triangles_layout(&cs->stream, vertices, n_vertices,
                              wildcat_cs_texcoords(cs), cs->rgba_vertices,
                              wc3c_target_exec_function(&cs->cull,
                                                        cs->texture.enabled,
                                                        cs->texture.target));
   return cs->stream.failed ? -1 : 0;
}

static int
wildcat_cs_primitives(struct wildcat_cs *cs, const float *vertices,
                      uint32_t n_vertices)
{
   switch (cs->primitive_raster.primitive) {
   case WC3C_PRIMITIVE_TRIANGLES:
      return wildcat_cs_triangles(cs, vertices, n_vertices);
   case WC3C_PRIMITIVE_POINTS:
      wc3c_emit_points_layout(&cs->stream, vertices, n_vertices,
                              wildcat_cs_texcoords(cs), cs->rgba_vertices,
                              &cs->primitive_raster);
      break;
   case WC3C_PRIMITIVE_LINES:
      wc3c_emit_lines_layout(&cs->stream, vertices, n_vertices,
                             wildcat_cs_texcoords(cs), cs->rgba_vertices);
      break;
   default:
      return -1;
   }
   return cs->stream.failed ? -1 : 0;
}

int
wildcat_cs_commit_primitive_payload(struct wildcat_cs *cs,
                                    uint32_t n_vertices)
{
   uint32_t *payload = wildcat_cs_primitive_payload(cs, n_vertices);

   if (!payload)
      return -1;
   return wildcat_cs_primitives(cs, (const float *)(const void *)payload,
                                n_vertices);
}

int
wildcat_cs_commit_triangle_payload(struct wildcat_cs *cs,
                                   uint32_t n_vertices)
{
   return wildcat_cs_commit_primitive_payload(cs, n_vertices);
}

static void
wildcat_cs_dump(const struct wildcat_cs *cs)
{
   printf("wildcat: DRAW stream %u words, %u entries (host order)\n",
          cs->stream.count, cs->stream.entry_count);
   for (uint32_t i = 0; i < cs->stream.count; i++) {
      printf(" %08x", cs->words[i]);
      if ((i % 8) == 7)
         printf("\n");
   }
   if (cs->stream.count % 8)
      printf("\n");
   for (uint32_t i = 0; i < cs->stream.entry_count; i++) {
      printf("  entry %2u type %u offset %u words %u\n", i,
             cs->entries[i].type, cs->entries[i].offset_words,
             cs->entries[i].words);
   }
   fflush(stdout);
}

/* Wait for a sequence at the source-consumed point, or at the stronger
 * render-finished point when `render` is set. */
static int
wildcat_cs_wait(struct wildcat_cs *cs, uint64_t sequence, bool render)
{
   struct drm_wildcat_wait wait = {0};

   if (!sequence)
      return 0;

   wait.size = sizeof(wait);
   wait.flags = render ? DRM_WILDCAT_WAIT_RENDER : 0u;
   wait.sequence = sequence;
   wait.timeout_ns = 1000000000ull;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_WAIT, &wait);
}

int
wildcat_cs_submit(struct wildcat_cs *cs)
{
   struct drm_wildcat_submit submit = {0};
   struct drm_wildcat_cmd_entry entries[WC3C_MAX_ENTRIES];
   uint32_t *dst;
   int ret;

   wc3c_emit_flush_trailer(&cs->stream);
   if (cs->stream.failed || !cs->stream.count || !cs->stream.entry_count)
      return -1;

   if (wildcat_cs_dump_enabled())
      wildcat_cs_dump(cs);
   if (wildcat_cs_submit_disabled())
      return 0;

   if (!wildcat_cs_ensure_bo(cs) || cs->stream.count > cs->bo_words)
      return -1;

   /* The command BO holds little-endian words on every host. */
   dst = (uint32_t *)(cs->bo_map);
   for (uint32_t i = 0; i < cs->stream.count; i++)
      wildcat_store_le32(&dst[i], cs->words[i]);

   for (uint32_t i = 0; i < cs->stream.entry_count; i++) {
      entries[i].type = cs->entries[i].type;
      entries[i].offset_words = cs->entries[i].offset_words;
      entries[i].words = cs->entries[i].words;
      entries[i].flags = cs->entries[i].flags;
   }

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_DRAW;
   submit.command_handle = cs->bo_handle;
   submit.command_words = cs->stream.count;
   submit.num_entries = cs->stream.entry_count;
   submit.entries = (uint64_t)(uintptr_t)entries;

   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   if (ret) {
      mesa_logw("wildcat: SUBMIT/DRAW failed: %s\n", strerror(errno));
      /*
       * EINVAL means the kernel validator refused a typed entry, and it does
       * not say which.  Print the entry table once so the offending packet can
       * be named without reloading the module with a debug print in it.
       */
      if (errno == EINVAL) {
         static bool announced = false;

         if (!announced) {
            announced = true;
            mesa_logw("wildcat: rejected stream has %u words in %u entries:\n",
                      cs->stream.count, cs->stream.entry_count);
            for (uint32_t i = 0; i < cs->stream.entry_count; i++) {
               mesa_logw("wildcat:   entry %2u type %2u flags %#x "
                         "offset %4u words %3u hdr %08x\n",
                         i, entries[i].type, entries[i].flags,
                         entries[i].offset_words, entries[i].words,
                         entries[i].offset_words < cs->stream.count ?
                         cs->words[entries[i].offset_words] : 0);
               for (uint32_t w = 0; w < entries[i].words &&
                    entries[i].offset_words + w < cs->stream.count; w += 6) {
                  char line[128];
                  int len = 0;

                  for (uint32_t k = w; k < w + 6 && k < entries[i].words &&
                       entries[i].offset_words + k < cs->stream.count; k++)
                     len += snprintf(line + len, sizeof(line) - len, " %08x",
                                     cs->words[entries[i].offset_words + k]);
                  mesa_logw("wildcat:     [%3u]%s\n", w, line);
               }
            }
         }
      }
      return ret;
   }
   cs->last_draw_seq = submit.out_sequence;
   cs->render_pending = true;

   /* Source-consumed only: the coherent slot is reusable, which is what the
    * next submission needs.  Fragment completion is wildcat_cs_finish(). */
   ret = wildcat_cs_wait(cs, submit.out_sequence, false);
   if (ret)
      mesa_logw("wildcat: WAIT after DRAW failed: %s\n", strerror(errno));
   return ret;
}

int
wildcat_cs_finish(struct wildcat_cs *cs)
{
   struct drm_wildcat_submit submit = {0};
   int ret;

   if (wildcat_cs_submit_disabled() || !cs->render_pending)
      return 0;

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_FINISH;
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   if (ret) {
      mesa_logw("wildcat: SUBMIT/FINISH failed: %s\n", strerror(errno));
      return ret;
   }
   cs->last_render_seq = submit.out_sequence;
   cs->render_pending = false;

   ret = wildcat_cs_wait(cs, submit.out_sequence, true);
   if (ret)
      mesa_logw("wildcat: WAIT|RENDER failed: %s\n", strerror(errno));
   return ret;
}

/*
 * Ask the kernel for double buffering, for this client only.
 *
 * Single-buffered, a fullscreen GL client renders into the live scanout and
 * you watch each frame assemble itself -- unusable, not merely torn.  The
 * kernel owns the choice because the 2D path and the FBO probes need it OFF
 * (they address IMAGE0 directly), so it is a per-client request with
 * release-on-close rather than a global mode.
 *
 * Best effort: -EOPNOTSUPP simply means this kernel or this target cannot do
 * it, and single-buffered rendering is still correct, just uglier.
 */
int
wildcat_cs_set_double_buffer(struct wildcat_cs *cs, bool enable)
{
   struct drm_wildcat_submit submit = {0};
   int ret;

   if (!cs->double_buffer_supported || cs->double_buffered == enable)
      return 0;
   if (wildcat_cs_submit_disabled())
      return 0;

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_DOUBLE_BUFFER;
   submit.flags = enable ? DRM_WILDCAT_DOUBLE_BUFFER_ENABLE : 0;
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   if (ret) {
      /* Say it once: a kernel that cannot do this is not an error, and a
       * per-frame warning would bury everything else. */
      if (!cs->warned_double_buffer) {
         cs->warned_double_buffer = true;
         mesa_logw("wildcat: double buffering unavailable (%s); rendering "
                   "single-buffered\n", strerror(errno));
      }
      cs->double_buffer_supported = false;
      return ret;
   }
   cs->double_buffered = enable;
   return 0;
}

int
wildcat_cs_swap(struct wildcat_cs *cs)
{
   struct drm_wildcat_submit submit = {0};
   int ret;

   if (wildcat_cs_submit_disabled())
      return 0;

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_SWAP;
   /* Split, because the kernel's own accounting for these two ioctls came to
    * 0.3 s against the 6.4 s measured here -- so which of the two the client
    * actually sits in is the question, and it cannot be answered from inside
    * either handler. */
   cs->swap_ioctl_t0 = os_time_get_nano();
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   cs->swap_submit_ns += os_time_get_nano() - cs->swap_ioctl_t0;
   if (ret) {
      mesa_logw("wildcat: SUBMIT/SWAP failed: %s\n", strerror(errno));
      return ret;
   }
   cs->last_render_seq = submit.out_sequence;
   cs->render_pending = false;

   cs->swap_ioctl_t0 = os_time_get_nano();
   ret = wildcat_cs_wait(cs, submit.out_sequence, true);
   cs->swap_wait_ns += os_time_get_nano() - cs->swap_ioctl_t0;
   cs->swap_count++;
   if (ret)
      mesa_logw("wildcat: WAIT|RENDER after SWAP failed: %s\n",
                strerror(errno));
   return ret;
}

int
wildcat_cs_clear(struct wildcat_cs *cs, uint32_t buffers,
                 uint32_t argb, uint32_t depth, uint32_t color_mask,
                 bool alpha_buffer)
{
   int ret;

   if (wildcat_cs_submit_disabled())
      return 0;

   if (cs->depth_supported) {
      struct drm_wildcat_clear clear = {0};

      clear.size = sizeof(clear);
      clear.buffers = buffers;
      clear.color = argb;
      clear.depth = depth;
      if (cs->dest_alpha_supported && (buffers & DRM_WILDCAT_CLEAR_COLOR)) {
         clear.flags = DRM_WILDCAT_CLEAR_COLOR_MASK_VALID |
                       (alpha_buffer ? DRM_WILDCAT_CLEAR_ALPHA_BUFFER : 0u);
         clear.color_mask = color_mask;
      } else if ((buffers & DRM_WILDCAT_CLEAR_COLOR) && alpha_buffer) {
         return -1;
      }
      ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_CLEAR, &clear);
      if (ret) {
         mesa_logw("wildcat: typed CLEAR failed: %s\n", strerror(errno));
         return ret;
      }
      cs->last_draw_seq = clear.out_sequence;
   } else {
      struct drm_wildcat_submit submit = {0};

      if (buffers != DRM_WILDCAT_CLEAR_COLOR)
         return -1;
      submit.size = sizeof(submit);
      submit.op = DRM_WILDCAT_SUBMIT_CLEAR;
      submit.clear_color = argb;
      ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
      if (ret) {
         mesa_logw("wildcat: SUBMIT/CLEAR failed: %s\n", strerror(errno));
         return ret;
      }
      cs->last_draw_seq = submit.out_sequence;
   }
   cs->render_pending = true;

   ret = wildcat_cs_wait(cs, cs->last_draw_seq, false);
   if (ret)
      mesa_logw("wildcat: WAIT after CLEAR failed: %s\n", strerror(errno));
   return ret;
}
