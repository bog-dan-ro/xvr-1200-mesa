/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <xf86drm.h>
#include <xf86drmMode.h>

#include "util/log.h"
#include "util/u_debug.h"
#include "util/u_endian.h"
#include "util/u_math.h"
#include "util/u_atomic.h"
#include "util/os_time.h"

#include "wildcat_cs.h"

static int32_t wildcat_accum_cookie_next;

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
   /* "=m"(*dst): the store writes this word only.  A "memory" clobber would
    * make every emitter reload its state after each word it stores. */
   __asm__ volatile("stwa %1, [%2] 0x88" : "=m"(*dst) : "r"(v), "r"(dst));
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
   /*
    * A render node has no KMS at all: drmModeGetResources() is refused with
    * EACCES by construction, and asking is the other half of gap M1.  It was
    * harmless -- the caller treats a failure as "no scanout yet" -- but a
    * client that never has a scanout asked 16 times in a 20 s run, and a
    * refusal repeated is indistinguishable in a log from a refusal that
    * matters.  Do not ask.
    */
   if (drmGetNodeTypeFromFd(drm_fd) == DRM_NODE_RENDER)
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

/* WILDCAT_CLEAR_WAIT=1 restores the synchronous wait after every CLEAR (A/B). */
static bool
wildcat_cs_clear_wait(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_CLEAR_WAIT", false);
   return cached;
}

static bool
wildcat_cs_submit_disabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_NO_SUBMIT", false);
   return cached != 0;
}

/* The DRAW ioctl copies the source before returning (ABI 1.28).  Keep the
 * former arena copy as a same-binary performance/control arm. */
static bool
wildcat_cs_inplace(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_CS_INPLACE", true);
   return cached != 0;
}

/*
 * WILDCAT_CULL_BASE_LEGACY=1 restores the per-face cull pair this driver
 * sent before following the vendor: the base keyed on the texture alone,
 * and no live pair for a single 3D or cube unit.  The A/B for
 * docs/09-geometry-engine.md section 9.6.4.
 */
static bool
wildcat_cs_cull_base_legacy(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_CULL_BASE_LEGACY", false);
   return cached != 0;
}

/*
 * Cross-draw batching.
 *
 * 154 submissions per Quake III frame collapse to 7.4, and one glwcscene frame
 * of 4000 triangles split into 154 draws goes from 9.21 to 5.40 ms -- 71%.
 *
 * It was briefly DISABLED here on a measurement that said the opposite: 22.8 ->
 * 19.8 fps, with the driver's SWAP time rising from 10.7 s to 26.7 s by more
 * than the DRAW saving.  That measurement was real but the conclusion drawn
 * from it ("batching starves the geometry engine of early work") was wrong.
 * The cost was wc_ring_drain()'s msleep(1), which at CONFIG_HZ=100 is a 10 ms
 * minimum: submitting per draw kept the DMA ring empty, so the drain inside
 * every SWAP found it idle on the first poll and never slept.  Batching leaves
 * work queued, the drain slept, and every frame paid a full tick.  With the
 * drain fixed to poll on an hrtimer the trade reverses and batching is a clean
 * win at every draw count above one.
 *
 * The lesson is worth more than the feature: a client-side change that "makes
 * the GPU idle" is worth checking against the kernel's wait granularity before
 * it is believed.
 *
 * WILDCAT_BATCH=0 restores one submission per GL draw.
 */
/*
 * ABI 1.72 packed vertices: WILDCAT_PACKED_VERTEX=0 keeps the float layouts,
 * 1 packs only the colour, 2 (the default) also the xy position.
 */
static uint32_t
wildcat_cs_packed_vertex_cap(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = CLAMP((int)debug_get_num_option("WILDCAT_PACKED_VERTEX", 2), 0, 2);
   return (uint32_t)cached;
}

/* WILDCAT_STATE_DELTA=0 emits the full state block on every draw (A/B). */
static bool
wildcat_cs_state_delta_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_STATE_DELTA", true);
   return cached != 0;
}

static void
wildcat_cs_core_key_build(const struct wildcat_cs *cs,
                          struct wildcat_cs_core_key *k,
                          uint32_t width, uint32_t height,
                          uint32_t execute_function)
{
   memset(k, 0, sizeof(*k));
   k->width = width;
   k->height = height;
   k->execute_function = execute_function;
   k->stream_tex_bits = cs->stream_tex_bits;
   k->transform_valid = cs->transform_valid;
   k->modelview_valid = cs->modelview_valid;
   k->texgen_enabled = cs->texgen.enabled;
   memcpy(k->transform, cs->transform, sizeof(k->transform));
   memcpy(k->modelview, cs->modelview, sizeof(k->modelview));
   memcpy(&k->cull, &cs->cull, sizeof(k->cull));
   memcpy(&k->primitive_raster, &cs->primitive_raster,
          sizeof(k->primitive_raster));
}

/* The blocks whose transitions the delta does not model: with any of them
 * live (or just switched off), every draw takes the full emission. */
static bool
wildcat_cs_rare_state_live(const struct wildcat_cs *cs)
{
   return cs->msaa_active || cs->ngon ||
          (cs->polygon_offset_supported &&
           (wc3c_polygon_offset_armed(&cs->poly_offset) ||
            cs->poly_offset.prev_armed)) ||
          (cs->poly_stipple_supported &&
           (wc3c_polygon_stipple_live(&cs->poly_stipple) != 0 ||
            cs->poly_stipple.prev_enabled || cs->poly_stipple.smooth ||
            cs->poly_stipple.prev_smooth)) ||
          cs->lighting.enabled || cs->lighting.prev_enabled ||
          cs->clip.enabled || cs->texgen.enabled;
}

static bool
wildcat_cs_batch_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_BATCH", true);
   return cached != 0;
}

/*
 * Size of the circular command arena, in KiB.  It must hold at least one
 * maximal stream; 128 KiB is exactly that, which reproduces the old
 * one-submission-at-a-time rendezvous and is the honest A/B arm.
 */
static uint32_t
wildcat_cs_arena_words(void)
{
   static int64_t cached = -1;

   if (cached < 0) {
      int64_t kb = debug_get_num_option("WILDCAT_CS_ARENA_KB", 1024);
      int64_t words = kb * 256;

      if (words < (int64_t)WILDCAT_CS_MAX_WORDS)
         words = WILDCAT_CS_MAX_WORDS;
      else if (words > (int64_t)WILDCAT_CS_ARENA_MAX_WORDS)
         words = WILDCAT_CS_ARENA_MAX_WORDS;
      cached = words;
   }
   return (uint32_t)cached;
}

void
wildcat_cs_init(struct wildcat_cs *cs, int drm_fd,
                const struct drm_wildcat_get_info *info,
                struct wildcat_hidden_lease *hidden_lease)
{
   uint64_t features = info->features;

   memset(cs, 0, sizeof(*cs));
   cs->drm_fd = drm_fd;
   cs->render_node = drmGetNodeTypeFromFd(cs->drm_fd) == DRM_NODE_RENDER;
   cs->hidden_lease = hidden_lease;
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
   cs->packed_vertex_level = (features & DRM_WILDCAT_FEATURE_PACKED_VERTEX) ?
      wildcat_cs_packed_vertex_cap() : 0;
   cs->position4_supported = info->abi_major == 1 && info->abi_minor >= 115 &&
      debug_get_bool_option("WILDCAT_XYZW", true);
   cs->primitive_raster.primitive = WC3C_PRIMITIVE_TRIANGLES;
   cs->primitive_raster.point_size = 1.0f;
   cs->primitive_raster.line_width = 1.0f;
   cs->primitive_raster.line_stipple_factor = 1u;
   cs->primitive_raster.line_stipple_pattern = 0xffffu;
   cs->polygon_offset_supported = features & DRM_WILDCAT_FEATURE_POLYGON_OFFSET;
   cs->poly_stipple_supported = features & DRM_WILDCAT_FEATURE_POLY_STIPPLE;
   cs->polygon_smooth_supported = cs->poly_stipple_supported &&
      info->abi_minor >= 103;
   /*
    * PERSISTENT COUGAR REGISTERS MUST BE CLAIMED, NOT ASSUMED.
    *
    * Cougar register 7's stipple field, CG_DLCTRL's ROP and the two texture
    * combiner records have no per-process lifetime: they stay latched in the
    * device until something rewrites them, and outlive the PROCESS that set
    * them.  The "prev" trackers exist so a frame that stops using one still
    * writes it once -- but a fresh context starting with prev = false believes
    * the register is already at its default and emits nothing, so it silently
    * INHERITS whatever the last client left.
    *
    * Measured: `probe/glwcstipple` exits with a stipple armed,
    * and every GL client started after it in the same X session then had its
    * draws stippled.  `probe/glwclogicop` reads one centre pixel, the leftover
    * pattern rejected it, and all 16 of its cases failed while GL_NOOP
    * "passed" -- because NOOP's expected answer IS the destination colour.  It
    * was sticky across processes and survived until something rewrote the
    * register.  The gate caught it; nothing else could have.
    *
    * Measured again: `probe/glwctexenv` left a GL_BLEND combiner
    * live, and the next fresh untextured GLX pbuffer returned 1ae64dcc instead
    * of its d050a0ff triangle until the module was reloaded.  The enabled ->
    * disabled texture frame is the proved explicit teardown for both 0x6d
    * records.
    *
    * So start all three trackers ARMED.  The first frame of every context then
    * writes each persistent register group to its known default whether or not
    * this client wants the feature.  That one-time cost makes the state
    * something we own rather than something we hope about.
    */
   cs->texture.prev_enabled = 1;
   /* `prev_enabled` also participates in the register-27 transition gate.
    * A fresh context does not know the persistent wrap nibble either, so do
    * not let calloc's zero make an initial clamp-to-border draw look unchanged.
    * The first emitted texture block replaces this sentinel with the real
    * value; an initially untextured block replaces it with zero. */
   cs->texture.prev_wrap = ~0u;
   cs->texture.prev_texgen_codes = ~0u;
   cs->texture.prev_texture_matrix_live = 1;
   cs->poly_stipple.prev_enabled = 1;
   cs->poly_stipple.prev_smooth = 1;
   cs->poly_offset.prev_armed = 1;
   cs->lighting.prev_enabled = 1;
   cs->logicop_prev = true;
   cs->hwtl_supported = features & DRM_WILDCAT_FEATURE_HW_TNL;
   cs->readback_supported = features & DRM_WILDCAT_FEATURE_READBACK;
   cs->front_readback_supported = cs->readback_supported &&
      info->abi_major == 1 && info->abi_minor >= 100;
   cs->copy_zoom_supported =
      (features & DRM_WILDCAT_FEATURE_COPY_ZOOM) != 0;
   cs->copy_supported = (features & DRM_WILDCAT_FEATURE_COPYPIXELS) != 0;
   cs->async_swap_supported =
      (features & DRM_WILDCAT_FEATURE_ASYNC_SWAP) != 0;
   cs->frame_submit_supported =
      info->abi_major == 1 && info->abi_minor >= 63;
   cs->depth_readback_supported = cs->readback_supported &&
      info->abi_major == 1 && info->abi_minor >= 22;
   cs->scissor_supported = features & DRM_WILDCAT_FEATURE_SCISSOR;
   cs->fog_supported = features & DRM_WILDCAT_FEATURE_FOG;
   cs->textured_fog_supported = cs->fog_supported &&
      (features & DRM_WILDCAT_FEATURE_TEXTURED_FOG);
   cs->fog_texture_targets_supported = cs->textured_fog_supported &&
      (features & DRM_WILDCAT_FEATURE_FOG_TEXTURE_TARGETS);
   cs->user_clip_supported = features & DRM_WILDCAT_FEATURE_USER_CLIP;
   cs->polygon_mode_supported = cs->blend_supported && cs->points_lines_supported &&
      (features & DRM_WILDCAT_FEATURE_POLYGON_MODE);
   cs->texgen_supported =
      (features & DRM_WILDCAT_FEATURE_TEXGEN) != 0;
   cs->linear_texgen_supported = cs->texgen_supported &&
      (features & DRM_WILDCAT_FEATURE_LINEAR_TEXGEN) != 0;
   /* features2 reads 0 from a pre-1.81 kernel (the winsys asked at the
    * 1.80 size). */
   cs->texgen_fog_supported = cs->texgen_supported &&
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXGEN_FOG) != 0;
   cs->texgen_msaa_supported = cs->texgen_supported &&
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXGEN_MSAA) != 0;
   cs->texgen_clip_supported = cs->texgen_supported &&
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXGEN_CLIP) != 0;
   cs->lit_ngon_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_LIT_NGON) != 0;
   cs->texgen_ngon_supported = cs->texgen_supported &&
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXGEN_NGON) != 0;
   cs->target_ngon_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_TARGET_NGON) != 0;
   cs->msaa_ngon_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_MSAA_NGON) != 0;
   cs->clip_ngon_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_CLIP_NGON) != 0;
   cs->ngon_faces_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_NGON_FACES) != 0;
   cs->two_unit_ngon_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_TWO_UNIT_NGON) != 0;
   cs->two_unit_texgen_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_TWO_UNIT_TEXGEN) != 0;
   cs->texel_formats_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXEL_FORMATS) != 0;
   /* GL_CONSTANT is the stage's environment colour, ABI 1.35. */
   cs->texenv_combine_supported =
      (features & DRM_WILDCAT_FEATURE_TEXENV_COLOR) &&
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXENV_COMBINE) != 0;
   cs->two_unit_mipmap_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_TWO_UNIT_MIPMAP) != 0;
   cs->mipmap_3d_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_MIPMAP_3D) != 0;
   cs->lod_bias_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_LOD_BIAS) != 0;
   cs->texcopy_target_supported =
      (info->features2 & DRM_WILDCAT_FEATURE2_TEXCOPY_TARGET) != 0;
   cs->tex_readback_large_supported =
      info->abi_major == 1 && info->abi_minor >= 98;
   cs->mipmap_generate_supported =
      cs->texture_supported && info->abi_major == 1 && info->abi_minor >= 99;
   cs->strip_fan_supported =
      info->abi_major == 1 && info->abi_minor >= 108 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_TRI_STRIP_FAN) != 0;
   cs->line_strip_loop_supported =
      cs->points_lines_supported &&
      info->abi_major == 1 && info->abi_minor >= 109 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_LINE_STRIP_LOOP) != 0;
   cs->polygon_edge_supported =
      info->abi_major == 1 && info->abi_minor >= 110 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_POLYGON_EDGE) != 0;
   cs->keep_buffering_supported =
      info->abi_major == 1 && info->abi_minor >= 111 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_KEEP_BUFFERING) != 0;
   cs->front_image_supported =
      cs->keep_buffering_supported && cs->readback_supported &&
      info->abi_major == 1 && info->abi_minor >= 112 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_FRONT_IMAGE) != 0;
   cs->ngon_supported =
      (features & DRM_WILDCAT_FEATURE_NGON) != 0;
   cs->separate_specular_supported =
      (features & DRM_WILDCAT_FEATURE_SEPARATE_SPECULAR) != 0;
   cs->two_unit_fog_supported =
      (features & DRM_WILDCAT_FEATURE_TWO_UNIT_FOG) != 0;
   cs->tex_level_bank_supported =
      (features & DRM_WILDCAT_FEATURE_TEX_LEVEL_BANK) != 0;
   /* ABI 1.50: registers 110..113 have no enable bit of their own (register
    * 51's 0xa0 makes them inert, but the persistent-register rule stands:
    * arm the tracker so the first textured block of every context restores
    * the no-texgen codes whatever a previous process left there).  Only on a
    * texgen kernel -- an older one refuses the 22-word restore form. */
   if (cs->texgen_supported)
      cs->texture.prev_texgen_codes = ~0u;
   cs->lighting_supported = cs->blend_supported &&
      (features & DRM_WILDCAT_FEATURE_LIGHTING);
   cs->lighting_complex_supported = cs->lighting_supported &&
      (features & DRM_WILDCAT_FEATURE_LIGHTING_COMPLEX);
   cs->lit_fog_supported = cs->lighting_supported && cs->fog_supported &&
      (features & DRM_WILDCAT_FEATURE_LIT_FOG);
   cs->flat_shade_supported = features & DRM_WILDCAT_FEATURE_FLAT_SHADE;
   cs->lights32_supported = features & DRM_WILDCAT_FEATURE_LIGHTS_32;
   cs->lit_texgen_supported = features & DRM_WILDCAT_FEATURE_LIT_TEXGEN;
   cs->smooth_point_face_supported =
      features & DRM_WILDCAT_FEATURE_SMOOTH_POINT_FACE;
   cs->projective_supported =
      features & DRM_WILDCAT_FEATURE_PROJECTIVE_TEXCOORD;
   cs->logicop_supported = features & DRM_WILDCAT_FEATURE_LOGICOP;
   cs->stencil_supported = features & DRM_WILDCAT_FEATURE_STENCIL;
   cs->texenv_color_supported = features & DRM_WILDCAT_FEATURE_TEXENV_COLOR;
   /* WILDCAT_TEXENV_ADD=0 is the pre-ABI-1.68 reference arm: GL_ADD
    * programs divert again, which is also how a still-diverted program can be
    * put back into a real game to measure the ownership push-back. */
   cs->texenv_add_supported = (features & DRM_WILDCAT_FEATURE_TEXENV_ADD) &&
      debug_get_bool_option("WILDCAT_TEXENV_ADD", true);
   /* WILDCAT_TEXENV_DECAL=0 is the pre-ABI-1.71 reference arm: GL_DECAL
    * diverts again. */
   cs->texenv_decal_supported =
      (features & DRM_WILDCAT_FEATURE_TEXENV_DECAL) &&
      debug_get_bool_option("WILDCAT_TEXENV_DECAL", true);
   cs->zs_write_supported = features & DRM_WILDCAT_FEATURE_ZS_WRITE;
   cs->stencil_write_supported = cs->zs_write_supported &&
      info->abi_major == 1 && info->abi_minor >= 101;
   /*
    * The stencil readback is the same ioctl as the depth one with one flag, so
    * it needs the READBACK feature too -- and it needs the display target,
    * which is what depth_readback_supported already encodes.
    */
   cs->stencil_readback_supported = cs->stencil_supported &&
      cs->readback_supported &&
      info->abi_major == 1 && info->abi_minor >= 34;
   cs->double_buffer_supported =
      info->abi_major == 1 && info->abi_minor >= 14;
   cs->x11_client = !!(features & DRM_WILDCAT_FEATURE_X11_CLIENT);
   cs->msaa_supported =
      !cs->render_node && info->abi_major == 1 && info->abi_minor >= 39 &&
      (features & DRM_WILDCAT_FEATURE_MSAA4);
   cs->msaa8_supported = cs->msaa_supported && info->abi_minor >= 104 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_MSAA8);
   cs->msaa16_supported = cs->msaa_supported && info->abi_minor >= 105 &&
      (info->features2 & DRM_WILDCAT_FEATURE2_MSAA16);
   cs->accum_supported =
      info->abi_major == 1 && info->abi_minor >= 40 &&
      (features & DRM_WILDCAT_FEATURE_ACCUM);
   if (cs->accum_supported) {
      do {
         cs->accum_cookie =
            (uint32_t)p_atomic_inc_return(&wildcat_accum_cookie_next);
      } while (!cs->accum_cookie);
   }
   cs->msctrl = WC3C_MSAA_MODE_DISABLED;
   cs->stream_execute_function = WC3C_EXEC_FUNCTION;
   cs->offscreen_target_supported =
      features & DRM_WILDCAT_FEATURE_OFFSCREEN_TARGET;
   cs->render_target_supported =
      (features & DRM_WILDCAT_FEATURE_RENDER_TARGET) &&
      (features & DRM_WILDCAT_FEATURE_RENDER_SUBMIT);
   cs->independent_render_targets = cs->render_node &&
      info->abi_major == 1 && info->abi_minor >= 118;
   cs->x11_private_supported = cs->x11_client && cs->render_target_supported &&
      info->abi_major == 1 && info->abi_minor >= 117 &&
      debug_get_bool_option("WILDCAT_X11_COMPOSITOR_TARGET", true);
   {
      const long mode = debug_get_num_option("WILDCAT_X11_INDEPENDENT_TARGETS", 1);

      cs->x11_independent_supported = cs->x11_private_supported &&
         info->abi_minor >= 119 && mode != 0;
      cs->x11_independent_always = mode == 2;
   }
   /* WILDCAT_TEXCOPY=0 is a diagnostic: a consumer then always maps the
    * producer's staged buffer instead of asking the engine for a copy. */
   cs->texcopy_supported = !!(features & DRM_WILDCAT_FEATURE_TEXCOPY) &&
      debug_get_bool_option("WILDCAT_TEXCOPY", true);
   cs->stable_texcopy_supported = cs->texcopy_supported &&
      info->abi_major == 1 && info->abi_minor >= 64;
   /* WILDCAT_SNAPSHOT=0 is the A/B switch back to TEXCOPY and staging. */
   cs->tex_rows_supported =
      !!(features & DRM_WILDCAT_FEATURE_TEX_ROWS) &&
      info->abi_major == 1 && info->abi_minor >= 67 &&
      debug_get_bool_option("WILDCAT_TEX_ROWS", true);
   /* WILDCAT_TEX_RECT=0 is the A/B switch back to full-width row bands. */
   cs->tex_rect_supported = cs->tex_rows_supported &&
      !!(features & DRM_WILDCAT_FEATURE_TEX_RECT) &&
      info->abi_major == 1 && info->abi_minor >= 70 &&
      debug_get_bool_option("WILDCAT_TEX_RECT", true);
   cs->snapshot_supported =
      !!(features & DRM_WILDCAT_FEATURE_SNAPSHOT) &&
      info->abi_major == 1 && info->abi_minor >= 66 &&
      debug_get_bool_option("WILDCAT_SNAPSHOT", true);
   cs->snapshot_damage_supported = cs->snapshot_supported &&
      info->abi_minor >= 114;
   /* On a render node the cookie interface is the ONLY way to get a target, so
    * offscreen support means that, not the ABI 1.36 ioctl. */
   if (cs->render_node)
      cs->offscreen_target_supported = cs->render_target_supported;
   cs->hidden_draw_supported =
      cs->double_buffer_supported &&
      (features & DRM_WILDCAT_FEATURE_HIDDEN_DRAW) != 0;
   /* ABI 1.15 turned TEX_ALLOC into a real pool.  A pre-1.15 kernel keeps one
    * texture at address 0 and answers a second ALLOC with -EBUSY, so the
    * resident set above has to collapse to a single slot there. */
   cs->tex_pool_bytes = info->tex_pool_bytes;
   cs->multi_texture_supported =
      info->abi_major == 1 && info->abi_minor >= 15 && info->tex_pool_bytes;
   /*
    * The two feature bits are necessary but not sufficient: on 1.24 and 1.25 the
    * validator refuses any two-unit stream that also carries depth or fragment
    * state, which every GL draw does.  1.26 is the first kernel where the
    * advertised feature is actually usable, so the minor is part of the test.
    */
   cs->two_unit_supported = cs->texture_supported &&
      (features & DRM_WILDCAT_FEATURE_MULTITEXTURE) &&
      (features & DRM_WILDCAT_FEATURE_MULTITEX_COORDS) &&
      info->abi_major == 1 && info->abi_minor >= 26;
   /*
    * ABI 1.27 widened the per-attribute position word to the culling execution
    * routine 0x22.  A 1.26 kernel pins 0x20 and REFUSES the whole submission, so
    * without this a two-unit draw that culls has to stay off the hardware path.
    */
   cs->two_unit_cull_supported = cs->two_unit_supported &&
      info->abi_major == 1 && info->abi_minor >= 27;
   /*
    * ABI 1.30 is the first kernel whose fragment validator parses the frame by
    * its register words, so it is the first that can accept the 0x63000800
    * blend-colour pair at all.  Anything older rejects the whole submission --
    * base+blend+colour is 16 words, which it reads as the destination-alpha
    * form -- so a constant blend factor has to stay off the hardware path
    * there rather than take the draw down with it.
    */
   cs->blend_constant_supported = cs->blend_supported &&
      info->abi_major == 1 && info->abi_minor >= 30;
   cs->bo_words = wildcat_cs_arena_words();
   cs->stream.words = cs->words;
   cs->stream.capacity = WILDCAT_CS_MAX_WORDS;
   cs->stream.entries = cs->entries;
   /*
    * ABI 1.23 raised the typed-entry ceiling from 64 to 1024.  Sixty-four is
    * exactly one state block plus its primitives, so on an older kernel there
    * is no room to concatenate a second draw and batching stays off.
    */
   if (info->abi_major == 1 && info->abi_minor >= 23) {
      cs->stream.entry_capacity = WC3C_MAX_ENTRIES;
      cs->batching = wildcat_cs_batch_enabled();
   } else {
      cs->stream.entry_capacity = WC3C_MAX_ENTRIES_ABI_1_22;
      cs->batching = false;
   }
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

uint32_t
wildcat_cs_tex_format_bytes(uint32_t format)
{
   switch (format) {
   case DRM_WILDCAT_TEX_FORMAT_RGBA8:
      return 4;
   case DRM_WILDCAT_TEX_FORMAT_RGB8:
      return 3;
   case DRM_WILDCAT_TEX_FORMAT_RGB5_A1:
   case DRM_WILDCAT_TEX_FORMAT_RGBA4:
   case DRM_WILDCAT_TEX_FORMAT_LA8:
      return 2;
   case DRM_WILDCAT_TEX_FORMAT_A8:
   case DRM_WILDCAT_TEX_FORMAT_L8:
   case DRM_WILDCAT_TEX_FORMAT_I8:
      return 1;
   default:
      return 0;
   }
}

/*
 * The blocks a map takes, the kernel's wc3d_tex_format_blocks: 16x32 (8x8x8)
 * texel tiles for a four-byte texture-memory texel -- RGBA8 and RGB8 -- and
 * 32x32 (16x8x8) for the two-byte classes, __CGCreateTextureMap@0012d1f4.
 * Only the client's own accounting uses it: ALLOC returns the real count.
 */
static uint64_t
wildcat_cs_tex_blocks(uint32_t format, uint32_t target, uint32_t width,
                      uint32_t height, uint32_t depth)
{
   const bool four = format == DRM_WILDCAT_TEX_FORMAT_RGBA8 ||
                     format == DRM_WILDCAT_TEX_FORMAT_RGB8;

   if (target == WC3C_TEX_TARGET_3D)
      return (uint64_t)DIV_ROUND_UP(width, four ? 8u : 16u) *
             DIV_ROUND_UP(height, 8u) * DIV_ROUND_UP(depth, 8u);
   return (uint64_t)DIV_ROUND_UP(width, four ? 16u : 32u) *
          DIV_ROUND_UP(height, 32u);
}

/* Anything but RGBA8 is ABI 1.92. */
static bool
wildcat_cs_tex_format_ok(const struct wildcat_cs *cs, uint32_t format)
{
   return format == DRM_WILDCAT_TEX_FORMAT_RGBA8 ||
          (cs->texel_formats_supported &&
           wildcat_cs_tex_format_bytes(format));
}

int
wildcat_cs_tex_alloc(struct wildcat_cs *cs, uint32_t target, uint32_t width,
                     uint32_t height, uint32_t depth, uint32_t level,
                     uint32_t format, uint32_t *out_address)
{
   struct drm_wildcat_texture req;

   /* An allocation can hand back storage a pending draw is still sampling. */
   if (wildcat_cs_flush(cs))
      return -1;
   if (!cs->texture_supported || !wildcat_cs_tex_format_ok(cs, format) ||
       !wildcat_cs_tex_uploadable(cs, target, width, height, depth)) {
      errno = EINVAL;
      return -1;
   }

   memset(&req, 0, sizeof(req));
   req.size = wildcat_cs_tex_req_size(cs);
   req.op = DRM_WILDCAT_TEX_ALLOC;
   req.format = format;
   req.width = width;
   req.height = height;
   req.target = target == WC3C_TEX_TARGET_3D ?
      DRM_WILDCAT_TEX_TARGET_3D : DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = depth;
   /* ABI 1.54: the level picks the bank, so a chain alternates banks and a
    * trilinear fetch reads its two levels in parallel. */
   req.level = cs->tex_level_bank_supported ? level : 0;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req))
      return -1;
   *out_address = req.address;
   cs->tex_blocks_live += req.blocks;
   cs->tex_blocks_peak = MAX2(cs->tex_blocks_peak, cs->tex_blocks_live);
   return 0;
}

int
wildcat_cs_texcopy(struct wildcat_cs *cs, uint32_t src_gem_handle,
                   uint32_t dst_address, uint32_t tex_w, uint32_t tex_h,
                   uint32_t width, uint32_t height)
{
   struct drm_wildcat_texcopy req = {0};

   if (!cs->texcopy_supported) {
      errno = ENOTSUP;
      return -1;
   }

   req.size = sizeof(req);
   req.src_gem_handle = src_gem_handle;
   req.dst_address = dst_address;
   req.tex_width = tex_w;
   req.tex_height = tex_h;
   req.width = width;
   req.height = height;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXCOPY, &req) ? -1 : 0;
}

int
wildcat_cs_texcopy_target(struct wildcat_cs *cs, uint32_t dst_address,
                          uint32_t tex_w, uint32_t tex_h, uint32_t src_x,
                          uint32_t src_y, uint32_t dst_x, uint32_t dst_y,
                          uint32_t width, uint32_t height)
{
   struct drm_wildcat_texcopy req = {0};

   if (!cs->texcopy_target_supported) {
      errno = ENOTSUP;
      return -1;
   }
   /* The copy reads what every queued draw wrote. */
   if (wildcat_cs_flush(cs))
      return -1;
   req.size = sizeof(req);
   req.flags = DRM_WILDCAT_TEXCOPY_FROM_TARGET;
   req.dst_address = dst_address;
   req.tex_width = tex_w;
   req.tex_height = tex_h;
   req.src_x = src_x;
   req.src_y = src_y;
   req.dst_x = dst_x;
   req.dst_y = dst_y;
   req.width = width;
   req.height = height;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXCOPY, &req) ? -1 : 0;
}

int
wildcat_cs_tex_readback(struct wildcat_cs *cs, uint32_t address,
                        uint32_t width, uint32_t height, uint32_t format,
                        void *texels)
{
   struct drm_wildcat_texture req;

   if (!texels || !wildcat_cs_tex_format_ok(cs, format)) {
      errno = EINVAL;
      return -1;
   }
   if (!cs->tex_readback_large_supported &&
       (uint64_t)width * height * wildcat_cs_tex_format_bytes(format) >
          (2u << 20) - 0x300u) {
      errno = E2BIG;
      return -1;
   }
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = wildcat_cs_tex_req_size(cs);
   req.op = DRM_WILDCAT_TEX_READBACK;
   req.format = format;
   req.width = width;
   req.height = height;
   req.depth = 1;
   req.address = address;
   req.data = (uintptr_t)texels;
   req.data_size = (uint64_t)width * height *
                   wildcat_cs_tex_format_bytes(format);
   req.target = DRM_WILDCAT_TEX_TARGET_2D;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req) ? -1 : 0;
}

int
wildcat_cs_generate_mipmap(struct wildcat_cs *cs, uint32_t width,
                           uint32_t height, uint32_t levels,
                           const uint32_t *address)
{
   struct drm_wildcat_mipmap req = {0};

   if (!cs->mipmap_generate_supported || !address ||
       levels < 2 || levels > DRM_WILDCAT_MIPMAP_MAX_LEVELS) {
      errno = ENOTSUP;
      return -1;
   }
   if (wildcat_cs_flush(cs))
      return -1;
   req.size = sizeof(req);
   req.width = width;
   req.height = height;
   req.levels = levels;
   memcpy(req.address, address, levels * sizeof(*address));
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_MIPMAP, &req) ? -1 : 0;
}

static int
wildcat_snapshot_ioctl(int drm_fd, uint32_t op, uint32_t gem_handle,
                       uint32_t tex_address, struct drm_wildcat_snapshot *out)
{
   struct drm_wildcat_snapshot req = {0};

   req.size = sizeof(req);
   req.op = op;
   req.gem_handle = gem_handle;
   req.tex_address = tex_address;
   if (drmIoctl(drm_fd, DRM_IOCTL_WILDCAT_SNAPSHOT, &req))
      return -1;
   if (out)
      *out = req;
   return 0;
}

static unsigned
wildcat_snapshot_pot(unsigned v)
{
   unsigned p = 1;

   while (p < v)
      p <<= 1;
   return p;
}

bool
wildcat_cs_snapshot_get(struct wildcat_cs *cs, const void *res,
                        uint32_t gem_handle, uint32_t width, uint32_t height,
                        bool create, struct wildcat_snapshot_slot *out)
{
   struct wildcat_snapshots *s = cs->snapshots;
   struct wildcat_snapshot_slot *slot = NULL, *free_slot = NULL;
   const uint32_t pot_w = wildcat_snapshot_pot(width);
   const uint32_t pot_h = wildcat_snapshot_pot(height);
   /* The kernel defers Cougar IRQ status reads through copy completion, so
    * 2048-wide producer snapshots can use the engine.  Keep the environment
    * override for a 1024-width regression control. */
   const uint32_t max_w =
      debug_get_bool_option("WILDCAT_SNAPSHOT_WIDE", true) ? 2048 : 1024;
   uint32_t address;
   bool ok = false;

   if (!cs->snapshot_supported || !s || !res || !gem_handle)
      return false;
   simple_mtx_lock(&s->mutex);
   for (unsigned i = 0; i < WILDCAT_SNAPSHOT_SLOTS; i++) {
      if (s->slot[i].res == res)
         slot = &s->slot[i];
      else if (!s->slot[i].res && !free_slot)
         free_slot = &s->slot[i];
   }
   /* A resource keeps its size and its handle for life, so a slot that
    * disagrees is a stale association: rebuild it rather than trust it. */
   if (slot && (slot->gem_handle != gem_handle || slot->width < width ||
                slot->height < height)) {
      struct drm_wildcat_texture req = {0};

      req.size = wildcat_cs_tex_req_size(cs);
      req.op = DRM_WILDCAT_TEX_FREE;
      req.format = DRM_WILDCAT_TEX_FORMAT_RGBA8;
      req.target = DRM_WILDCAT_TEX_TARGET_2D;
      req.width = slot->width;
      req.height = slot->height;
      req.depth = 1;
      req.address = slot->address;
      (void)drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req);
      memset(slot, 0, sizeof(*slot));
      p_atomic_dec(&s->used);
      free_slot = slot;
      slot = NULL;
   }
   /*
    * No snapshot wider than max_w: the kernel refuses to copy into a texture
    * wider than its engine_copy_max_width (E2BIG; docs/11-textures.md section
    * 11.14.6).  Without a snapshot the buffer is staged every frame.
    */
   if (slot) {
      *out = *slot;
      ok = true;
   } else if (create && free_slot && pot_w <= max_w &&
              !wildcat_cs_tex_alloc(cs, WC3C_TEX_TARGET_2D, pot_w, pot_h, 1,
                                    0, DRM_WILDCAT_TEX_FORMAT_RGBA8,
                                    &address)) {
      s->tex_req_size = wildcat_cs_tex_req_size(cs);
      if (!wildcat_snapshot_ioctl(cs->drm_fd, DRM_WILDCAT_SNAPSHOT_ATTACH,
                                  gem_handle, address, NULL)) {
         free_slot->res = res;
         free_slot->gem_handle = gem_handle;
         free_slot->address = address;
         free_slot->width = pot_w;
         free_slot->height = pot_h;
         p_atomic_inc(&s->used);
         *out = *free_slot;
         ok = true;
      } else {
         mesa_logw("wildcat: SNAPSHOT/ATTACH gem %u failed: %s\n",
                   gem_handle, strerror(errno));
         wildcat_cs_tex_free(cs, WC3C_TEX_TARGET_2D, address, pot_w, pot_h, 1,
                             DRM_WILDCAT_TEX_FORMAT_RGBA8);
      }
   }
   simple_mtx_unlock(&s->mutex);
   return ok;
}

int
wildcat_cs_snapshot_copy(struct wildcat_cs *cs, uint32_t gem_handle,
                         uint32_t width, uint32_t height, uint32_t *grants,
                         uint32_t *serial, const uint32_t damage[4])
{
   struct drm_wildcat_snapshot out = {
      .size = sizeof(out),
      .op = DRM_WILDCAT_SNAPSHOT_COPY,
      .gem_handle = gem_handle,
      .width = cs->x11_client ? width : 0,
      .height = cs->x11_client ? height : 0,
   };

   if (cs->snapshot_damage_supported) {
      out.op = DRM_WILDCAT_SNAPSHOT_COPY_DAMAGE;
      out.width = width;
      out.height = height;
      out.tex_address = debug_get_bool_option("WILDCAT_PARTIAL_PRESENT", true) ?
         *serial : 0;
      memcpy(out.reserved, damage, sizeof(out.reserved));
   }
   /* The copy reads the target, so every draw of this frame must be in the
    * ring first; the kernel queues the copy behind them on the ring (or, with
    * texcopy_ring=0, drains and finishes them before copying). */
   if (wildcat_cs_flush(cs) ||
       drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SNAPSHOT, &out))
      return -1;
   *grants = out.grants;
   *serial = cs->snapshot_damage_supported ? out.tex_address : 0;
   return 0;
}

int
wildcat_cs_snapshot_invalidate(struct wildcat_cs *cs, uint32_t gem_handle)
{
   return wildcat_snapshot_ioctl(cs->drm_fd, DRM_WILDCAT_SNAPSHOT_INVALIDATE,
                                 gem_handle, 0, NULL);
}

int
wildcat_cs_snapshot_bind(struct wildcat_cs *cs, uint32_t gem_handle,
                         uint32_t *address, uint32_t *width, uint32_t *height)
{
   struct drm_wildcat_snapshot out;

   if (!cs->snapshot_supported) {
      errno = ENOTSUP;
      return -1;
   }
   if (wildcat_snapshot_ioctl(cs->drm_fd, DRM_WILDCAT_SNAPSHOT_BIND,
                              gem_handle, 0, &out))
      return -1;
   *address = out.tex_address;
   *width = out.width;
   *height = out.height;
   return 0;
}

void
wildcat_snapshots_init(struct wildcat_snapshots *s)
{
   memset(s, 0, sizeof(*s));
   simple_mtx_init(&s->mutex, mtx_plain);
}

/* The file closes with the screen; the kernel frees or orphans what is left. */
void
wildcat_snapshots_fini(struct wildcat_snapshots *s)
{
   simple_mtx_destroy(&s->mutex);
}

void
wildcat_snapshots_release(struct wildcat_snapshots *s, int drm_fd,
                          const void *res)
{
   /*
    * Every resource destroy comes through here, so the common case must not
    * take the lock.  The hint is safe to read racily: a slot is only ever made
    * for a resource by a context that is presenting it, which cannot be the
    * resource being destroyed now.
    */
   if (!p_atomic_read(&s->used))
      return;
   simple_mtx_lock(&s->mutex);
   for (unsigned i = 0; i < WILDCAT_SNAPSHOT_SLOTS; i++) {
      struct wildcat_snapshot_slot *slot = &s->slot[i];
      struct drm_wildcat_texture req = {0};

      if (slot->res != res)
         continue;
      /* No cs flush is owed: this file never samples its own snapshot, and a
       * compositor still holding the buffer keeps the texture alive. */
      req.size = s->tex_req_size;
      req.op = DRM_WILDCAT_TEX_FREE;
      req.format = DRM_WILDCAT_TEX_FORMAT_RGBA8;
      req.target = DRM_WILDCAT_TEX_TARGET_2D;
      req.width = slot->width;
      req.height = slot->height;
      req.depth = 1;
      req.address = slot->address;
      if (drmIoctl(drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req))
         mesa_logw("wildcat: snapshot TEX_FREE %#x failed: %s\n",
                   slot->address, strerror(errno));
      memset(slot, 0, sizeof(*slot));
      p_atomic_dec(&s->used);
   }
   simple_mtx_unlock(&s->mutex);
}

uint32_t
wildcat_cs_tex_req_size(const struct wildcat_cs *cs)
{
   /* The kernel accepts exactly the sizes it knows, so the size follows its
    * capability, not this build's header. */
   if (cs->tex_rect_supported)
      return sizeof(struct drm_wildcat_texture);
   /* ABI 1.67..1.69: everything up to and including `rows`. */
   if (cs->tex_rows_supported)
      return offsetof(struct drm_wildcat_texture, rows) +
             sizeof(((struct drm_wildcat_texture *)0)->rows);
   /* ABI 1.21..1.66: everything up to and including `depth`. */
   if (cs->texture_targets_supported)
      return offsetof(struct drm_wildcat_texture, depth) +
             sizeof(((struct drm_wildcat_texture *)0)->depth);
   return offsetof(struct drm_wildcat_texture, target);
}

int
wildcat_cs_tex_upload_rows(struct wildcat_cs *cs, uint32_t address,
                           uint32_t width, uint32_t height, uint32_t y,
                           uint32_t rows, uint32_t format, const void *texels)
{
   const uint32_t bytes = wildcat_cs_tex_format_bytes(format);
   struct drm_wildcat_texture req;

   if (!cs->tex_rows_supported || !texels || !rows || y >= height ||
       rows > height - y || !wildcat_cs_tex_format_ok(cs, format)) {
      errno = EINVAL;
      return -1;
   }
   /* The same ordering obligation as a whole upload. */
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = wildcat_cs_tex_req_size(cs);
   req.op = DRM_WILDCAT_TEX_UPLOAD;
   req.format = format;
   req.width = width;
   req.height = height;
   req.address = address;
   req.data = (uintptr_t)texels;
   req.data_size = (uint64_t)width * rows * bytes;
   req.target = DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = 1;
   req.y = y;
   req.rows = rows;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req) ? -1 : 0;
}

int
wildcat_cs_tex_upload_rect(struct wildcat_cs *cs, uint32_t address,
                           uint32_t width, uint32_t height, uint32_t x,
                           uint32_t y, uint32_t cols, uint32_t rows,
                           uint32_t stride, uint32_t format,
                           const void *texels)
{
   const uint32_t bytes = wildcat_cs_tex_format_bytes(format);
   struct drm_wildcat_texture req;

   /* The kernel wants a four-byte texel's stride word-aligned, as it always
    * has; a narrower format's rows may start anywhere. */
   if (!cs->tex_rect_supported || !texels || !rows || !cols ||
       y >= height || rows > height - y || x >= width || cols > width - x ||
       !wildcat_cs_tex_format_ok(cs, format) ||
       (stride && ((bytes == 4u && (stride & 3u)) ||
                   stride < cols * bytes))) {
      errno = EINVAL;
      return -1;
   }
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = wildcat_cs_tex_req_size(cs);
   req.op = DRM_WILDCAT_TEX_UPLOAD;
   req.format = format;
   req.width = width;
   req.height = height;
   req.address = address;
   req.data = (uintptr_t)texels;
   req.data_size = stride ? (uint64_t)stride * (rows - 1u) + cols * bytes :
                            (uint64_t)cols * rows * bytes;
   req.target = DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = 1;
   req.x = x;
   req.y = y;
   req.cols = cols;
   req.rows = rows;
   req.stride = stride;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req) ? -1 : 0;
}

int
wildcat_cs_tex_upload(struct wildcat_cs *cs, uint32_t target, uint32_t address,
                      uint32_t width, uint32_t height, uint32_t depth,
                      uint32_t format, const void *texels)
{
   struct drm_wildcat_texture req;

   if (!texels || !wildcat_cs_tex_format_ok(cs, format)) {
      errno = EINVAL;
      return -1;
   }
   /* GL orders the upload after every draw issued before it, and a batched
    * draw that samples this allocation has not reached the engine yet. */
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = wildcat_cs_tex_req_size(cs);
   req.op = DRM_WILDCAT_TEX_UPLOAD;
   req.format = format;
   req.width = width;
   req.height = height;
   req.address = address;
   req.data = (uintptr_t)texels;
   req.data_size = (uint64_t)width * height * depth *
                   wildcat_cs_tex_format_bytes(format);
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
                    uint32_t width, uint32_t height, uint32_t depth,
                    uint32_t format)
{
   struct drm_wildcat_texture req;

   /* Same ordering obligation as an upload: a pending draw may still be
    * sampling the allocation this releases. */
   (void)wildcat_cs_flush(cs);
   memset(&req, 0, sizeof(req));
   req.size = wildcat_cs_tex_req_size(cs);
   req.op = DRM_WILDCAT_TEX_FREE;
   req.format = format;
   req.width = width;
   req.height = height;
   req.address = address;
   req.target = target == WC3C_TEX_TARGET_3D ?
      DRM_WILDCAT_TEX_TARGET_3D : DRM_WILDCAT_TEX_TARGET_2D;
   req.depth = depth;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TEXTURE, &req)) {
      mesa_logw("wildcat: TEX_FREE %#x %ux%ux%u failed: %s\n", address,
                width, height, depth, strerror(errno));
      return;
   }
   cs->tex_blocks_live -= MIN2(cs->tex_blocks_live,
                               wildcat_cs_tex_blocks(format, target, width,
                                                     height, depth));
}

void
wildcat_cs_bind_texture(struct wildcat_cs *cs, uint32_t unit, uint32_t target,
                        const uint32_t addresses[6], uint32_t width,
                        uint32_t height, uint32_t depth,
                        uint32_t min_filter, uint32_t mag_filter,
                        uint32_t wrap_s, uint32_t wrap_t, uint32_t wrap_r,
                        uint32_t border_color, uint32_t env_mode,
                        uint32_t base_format, uint32_t env_color)
{
   struct wc3c_texture_state *tex = unit ? &cs->texture1 : &cs->texture;

   tex->address = addresses[0];
   memcpy(tex->cube_address, &addresses[1], sizeof(tex->cube_address));
   tex->width = width;
   tex->height = height;
   tex->depth = depth;
   tex->target = target;
   tex->enabled = 1;
   tex->min_filter = min_filter;
   tex->mag_filter = mag_filter;
   tex->wrap_s = wrap_s;
   tex->wrap_t = wrap_t;
   tex->wrap_r = wrap_r;
   tex->border_color = border_color;
   tex->env_mode = env_mode;
   tex->base_format = base_format;
   /* ABI 1.35.  Against an older kernel the word must stay zero -- and so must
    * the mode, which the caller is responsible for: only GL_BLEND reads this
    * register and only GL_BLEND's combine triples are new. */
   tex->env_color = cs->texenv_color_supported ? env_color : 0u;
   /* Single level unless wildcat_cs_bind_texture_levels says otherwise; see
    * its comment for why the reset lives here. */
   tex->levels = 0;
   tex->min_lod = 0.0f;
   tex->max_lod = 0.0f;
   memset(tex->level_address, 0, sizeof(tex->level_address));
   /* No bias unless wildcat_cs_bind_texture_lod_bias says otherwise. */
   tex->lod_bias = 0.0f;
   /* RGBA8 unless wildcat_cs_bind_texture_format says otherwise. */
   tex->memory_format = WC3C_TEX_MEMORY_RGBA8;
   /*
    * Gallium has no fixed-function texture environment: the GL state tracker
    * compiles glTexEnv into the fragment shader, so there is nothing to read
    * back here.  The caller recognizes the bounded MODULATE/REPLACE shader
    * forms and supplies the exact vendor environment/base-format pair.
    */
}

/*
 * Give a unit's texture a mip chain.
 *
 * Separate from wildcat_cs_bind_texture rather than five more parameters on it:
 * a mip chain is optional state that only the 2D path supplies, and every
 * caller that does not supply one must keep emitting exactly the single-level
 * words it emitted before.  Call this AFTER the bind -- the bind resets the
 * chain, so a texture rebound without one is single-level again, which is what
 * keeps a stale chain from surviving a switch to another texture.
 *
 * `levels` counts levels from the view's own first_level, which the caller has
 * already made level 0.  `min_lod`/`max_lod` are therefore relative to that same
 * level 0 and are NOT offset by a base level here -- the vendor adds
 * `nBaseLevel` (__CGValidateTexture) because its configuration word carries the
 * true level-0 extents, while ours carries the view's first level's.
 */
void
wildcat_cs_set_texenv_combine(struct wildcat_cs *cs, uint32_t unit,
                              const struct wc3c_tex_combine *combine)
{
   struct wc3c_texture_state *tex = unit ? &cs->texture1 : &cs->texture;

   tex->combine = *combine;
}

/*
 * ABI 1.92.  The textureMemoryFormat term of the configuration word follows the
 * map's storage class, DRI __CGTextureInternalFormatTable@0022cac0: RGBA8 and
 * RGB8 store 0, the luminance/alpha classes 0x30000000, intensity 0x40000000,
 * the 4-bit class 0x20000000 and the 5-bit class 0x10000000.  The kernel
 * checks it against the allocation.
 */
void
wildcat_cs_bind_texture_format(struct wildcat_cs *cs, uint32_t unit,
                               uint32_t format)
{
   struct wc3c_texture_state *tex = unit ? &cs->texture1 : &cs->texture;

   switch (format) {
   case DRM_WILDCAT_TEX_FORMAT_RGB5_A1:
      tex->memory_format = WC3C_TEX_MEMORY_RGB5_A1;
      break;
   case DRM_WILDCAT_TEX_FORMAT_RGBA4:
      tex->memory_format = WC3C_TEX_MEMORY_RGBA4;
      break;
   case DRM_WILDCAT_TEX_FORMAT_LA8:
   case DRM_WILDCAT_TEX_FORMAT_A8:
   case DRM_WILDCAT_TEX_FORMAT_L8:
      tex->memory_format = WC3C_TEX_MEMORY_LA8;
      break;
   case DRM_WILDCAT_TEX_FORMAT_I8:
      tex->memory_format = WC3C_TEX_MEMORY_I8;
      break;
   default:
      tex->memory_format = WC3C_TEX_MEMORY_RGBA8;
      break;
   }
}

void
wildcat_cs_bind_texture_levels(struct wildcat_cs *cs, uint32_t unit,
                               uint32_t levels,
                               const uint32_t *level_address,
                               float min_lod, float max_lod)
{
   struct wc3c_texture_state *tex = unit ? &cs->texture1 : &cs->texture;
   uint32_t i;

   if (levels > WC3C_TEX_MAX_LEVELS)
      levels = WC3C_TEX_MAX_LEVELS;
   tex->levels = levels;
   tex->min_lod = min_lod;
   tex->max_lod = max_lod;
   for (i = 1; i < WC3C_TEX_MAX_LEVELS; i++)
      tex->level_address[i] = i < levels ? level_address[i] : 0u;
}

/*
 * ABI 1.96: GL_TEXTURE_LOD_BIAS_EXT for the unit just bound; against an older
 * kernel the field must stay zero, and the caller diverts what a bias would
 * change.
 */
void
wildcat_cs_bind_texture_lod_bias(struct wildcat_cs *cs, uint32_t unit,
                                 float bias)
{
   struct wc3c_texture_state *tex = unit ? &cs->texture1 : &cs->texture;

   tex->lod_bias = cs->lod_bias_supported ? bias : 0.0f;
}

void
wildcat_cs_disable_texture_unit(struct wildcat_cs *cs, uint32_t unit)
{
   struct wc3c_texture_state *tex = unit ? &cs->texture1 : &cs->texture;

   tex->enabled = 0;
   tex->width = 0;
   tex->height = 0;
   tex->depth = 0;
   tex->address = 0;
   memset(tex->cube_address, 0, sizeof(tex->cube_address));
   /* Unit 1 alone is not a state the emitter builds, so unit 0 going away
    * takes it with it rather than leaving an impossible pair behind. */
   if (!unit)
      wildcat_cs_disable_texture_unit(cs, 1);
}

void
wildcat_cs_disable_texture(struct wildcat_cs *cs)
{
   wildcat_cs_disable_texture_unit(cs, 0);
}

bool
wildcat_cs_textured(const struct wildcat_cs *cs)
{
   return cs->texture.enabled != 0;
}

uint32_t
wildcat_cs_units(const struct wildcat_cs *cs)
{
   if (!cs->texture.enabled)
      return 0;
   return cs->texture1.enabled ? 2u : 1u;
}

/*
 * The live per-face cull pair for a routine-0x22 draw, LAST among the state
 * entries (the texture block writes the same register with the pass-through
 * value).  The base follows the vendor's vertex-output rule: 0xc5 only for a
 * textured face that is neither lit nor fogged.
 */
static void
wildcat_cs_emit_live_cull_pair(struct wildcat_cs *cs)
{
   const bool lit = cs->lighting.enabled && cs->lighting_supported;

   wc3c_emit_cull_functions_out(&cs->stream, &cs->cull, cs->texture.enabled,
                                !wildcat_cs_cull_base_legacy() &&
                                (lit || cs->fog_active));
}

/* Does this lit draw need the vendor's complex routine
 * class (two or more lights, or a positional / attenuated one)? */
static bool
wildcat_cs_lit_complex(const struct wildcat_cs *cs)
{
   unsigned l;

   if (!cs->lighting.enabled)
      return false;
   if (cs->lighting.count > 1)
      return true;
   if (cs->lighting.local_viewer)
      return true;
   if (cs->lighting.two_sided)
      return true;	/* ABI 1.48: the two-sided class is 0x22 */
   for (l = 0; l < cs->lighting.count; l++)
      if (cs->lighting.lights[l].positional ||
          cs->lighting.lights[l].attenuated ||
          cs->lighting.lights[l].spot)
         return true;
   return false;
}

/*
 * ABI 1.48: does this lit draw take the complex routine 0x20 -- the STR+normal
 * layout whose three texcoord words are dummies (real (s,t) plus a dummy r
 * for one 2D unit)?  Culling was refused at begin (0x22 was never run), so by
 * emit time a complex-form draw is uncull-ed by construction.
 */
static bool
wildcat_cs_complex_form(const struct wildcat_cs *cs)
{
   return cs->lighting_complex_supported && wildcat_cs_lit_complex(cs) &&
          (!cs->texture.enabled ||
           cs->texture.target == WC3C_TEX_TARGET_2D);
}

uint32_t
wildcat_cs_texcoords(const struct wildcat_cs *cs)
{
   /* Two units carry one (s,t) pair each; that is what the packed ABI 1.24
    * layout and the per-attribute ABI 1.25 stream both mean by four. */
   if (wildcat_cs_units(cs) == 2u)
      return 4u;
   /* ABI 1.48: the complex lit layout carries three STR words -- all
    * dummies untextured, real (s,t) plus a dummy r for one 2D unit. */
   if (cs->normals && wildcat_cs_complex_form(cs))
      return 3u;
   /* ABI 1.50: a texgen draw rides the same STR3 layout whatever the
    * target -- generated coordinates are dummies, pass-through ones real. */
   if (cs->normals && cs->texgen.enabled)
      return 3u;
   /* ABI 1.79: one 2D unit's projective (s, t, r, q). */
   if (cs->projective && !cs->normals && cs->texture.enabled &&
       !cs->texture1.enabled && cs->texture.target == WC3C_TEX_TARGET_2D)
      return 4u;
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
   if (wildcat_cs_flush(cs))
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

int
wildcat_cs_zs_write(struct wildcat_cs *cs, uint32_t x, uint32_t y,
                    uint32_t width, uint32_t height, const void *src,
                    uint32_t stride)
{
   struct drm_wildcat_zs_write req;

   if (!cs->zs_write_supported || !src || !width || !height)
      return -1;
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = sizeof(req);
   req.flags = DRM_WILDCAT_ZS_WRITE_DEPTH;
   req.x = x;
   req.y = y;
   req.width = width;
   req.height = height;
   req.stride = stride;
   req.data = (uintptr_t)src;
   req.data_size = (uint64_t)stride * height;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_ZS_WRITE, &req) ? -1 : 0;
}

int
wildcat_cs_stencil_write(struct wildcat_cs *cs, uint32_t x, uint32_t y,
                         uint32_t width, uint32_t height, const void *src,
                         uint32_t stride)
{
   struct drm_wildcat_zs_write req;

   if (!cs->stencil_write_supported || !src || !width || !height)
      return -1;
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = sizeof(req);
   req.flags = DRM_WILDCAT_ZS_WRITE_STENCIL;
   req.x = x;
   req.y = y;
   req.width = width;
   req.height = height;
   req.stride = stride;
   req.data = (uintptr_t)src;
   req.data_size = (uint64_t)stride * height;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_ZS_WRITE, &req) ? -1 : 0;
}

int
wildcat_cs_copy_rect(struct wildcat_cs *cs,
                     uint32_t src_x, uint32_t src_y,
                     uint32_t dst_x, uint32_t dst_y,
                     uint32_t width, uint32_t height,
                     uint32_t zoom_x, uint32_t zoom_y)
{
   struct drm_wildcat_copy req;

   if (!cs->copy_supported || !width || !height)
      return -1;
   if ((zoom_x != WC_COPY_ZOOM_ONE || zoom_y != WC_COPY_ZOOM_ONE) &&
       !cs->copy_zoom_supported)
      return -1;
   if (wildcat_cs_flush(cs))
      return -1;
   memset(&req, 0, sizeof(req));
   req.size = sizeof(req);
   req.src_x = src_x;
   req.src_y = src_y;
   req.dst_x = dst_x;
   req.dst_y = dst_y;
   req.width = width;
   req.height = height;
   req.zoom_x = zoom_x;
   req.zoom_y = zoom_y;
   return drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_COPY, &req) ? -1 : 0;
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
 * The polygon stipple, ABI 1.33.
 *
 * TWO conversions, and each is measured rather than assumed.
 *
 * BITS.  `mask` is 32 rows MSB-first -- bit 31 is the leftmost pixel -- which is
 * what both GL's unpacked bitmap and Gallium's pipe_poly_stipple are; the wire
 * word wants bit 0 there, so each row is reversed.  This half was already
 * settled by the two vendor binaries, and tests/probe/glwcstipple confirmed it
 * on hardware: GL column c comes back at window column c for c = 0, 1, 5, 17, 31.
 *
 * ROWS.  The hardware applies wire word `u` at the device rows whose scanline
 * index d satisfies `(d mod 32) == (31 - u) mod 32` -- d being the rasterizer's
 * own top-origin row within the surface.  Nothing in either vendor driver says
 * this: both copy their rows out in order and leave the register's phase field
 * zero, so it could only be measured, and it took TWO surfaces to pin because
 * one of them was a multiple of 32 tall.
 *
 *   full-screen 1024x768, st FLIPS the viewport, so d = H-1-y:
 *      tests/probe/glwcstipple, GL row r came back at window row r
 *   an 80x80 FBO, st does NOT flip, so d = y:
 *      tests/piglit/wc-polygon-stipple, GL row r came back at row (r+16) mod 32
 *
 * A height that is a multiple of 32 cannot tell "index counts from the bottom of
 * the surface" apart from the rule above; 80 can, and did.  The +16 is 80 mod 32
 * and the ABI-1.33 driver got it wrong until that FBO measured it.
 *
 * Solving both cases against what st_update_polygon_stipple hands us -- which is
 * `dest[i] = src[(winHeight - 1 - i) & 31]` for a flipped drawable and a plain
 * copy for an unflipped one -- gives the SAME answer, with no height term and no
 * flip term:
 *
 *      wire[u] = reverse_bits(stipple[(31 - u) & 31])
 *
 * The flipped case's height cancels against st's own, because they are the same
 * surface; the unflipped case never had one.
 */
void
wildcat_cs_set_polygon_stipple(struct wildcat_cs *cs, bool enabled,
                               const uint32_t mask[32])
{
   unsigned w;

   cs->poly_stipple.enabled = enabled && mask != NULL;
   if (!cs->poly_stipple.enabled)
      return;
   for (w = 0; w < 32; w++)
      cs->poly_stipple.mask[w] =
         wc3c_polygon_stipple_wire_word(mask[(31u - w) & 31u]);
}

void
wildcat_cs_set_polygon_smooth(struct wildcat_cs *cs, bool enabled)
{
   cs->poly_stipple.smooth = enabled && cs->polygon_smooth_supported;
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
   wildcat_cs_accum_release(cs);
   if (cs->msaa_active)
      (void)wildcat_cs_set_msaa(cs, 0);
   if (cs->offscreen_target)
      (void)wildcat_cs_set_target(cs, false, 0, 0);
   /* A native window context owns double buffering independently of the X
    * drawable.  Waiting for the shared DRM file's postclose hook would retain
    * that ownership after glXDestroyContext(), preventing the next client from
    * acquiring it and leaving 2D work aimed at whichever image was hidden.
    * MSAA has already been retired above, so the ordinary ordered disable is
    * now legal and restores IMAGE0 before dropping the owner. */
   if (cs->double_buffered)
      (void)wildcat_cs_set_double_buffer(cs, false);
   if (cs->hidden_draw)
      (void)wildcat_cs_set_hidden_draw(cs, false);
   if (cs->bo_map) {
      munmap(cs->bo_map, cs->bo_map_size);
      cs->bo_map = NULL;
   }
   if (cs->bo_handle) {
      if (cs->bo_is_gem) {
         struct drm_gem_close close_req = {0};

         close_req.handle = cs->bo_handle;
         drmIoctl(cs->drm_fd, DRM_IOCTL_GEM_CLOSE, &close_req);
      } else {
         struct drm_mode_destroy_dumb dreq = {0};

         dreq.handle = cs->bo_handle;
         drmIoctl(cs->drm_fd, DRM_IOCTL_MODE_DESTROY_DUMB, &dreq);
      }
      cs->bo_handle = 0;
      cs->bo_is_gem = false;
   }
}

/*
 * The command BO as a plain GEM object.  A render node cannot call CREATE_DUMB
 * -- that is a KMS ioctl and DRM refuses it with EACCES -- so without this a
 * render client had no command buffer at all: every wildcat_cs_submit() bailed
 * before the ioctl and not one DRAW reached the kernel, while the CLEAR ioctl,
 * which needs no command BO, kept working.  The result looked like a driver
 * that accepted draws and drew nothing.
 */
static bool
wildcat_cs_ensure_bo_gem(struct wildcat_cs *cs)
{
   struct drm_wildcat_gem_create create = {0};
   struct drm_wildcat_gem_mmap_offset mmap_offset = {0};
   struct drm_gem_close close_req = {0};
   void *map;

   create.size = (uint64_t)cs->bo_words * 4;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_GEM_CREATE, &create)) {
      mesa_logw("wildcat: command BO GEM_CREATE failed: %s\n",
                strerror(errno));
      return false;
   }

   mmap_offset.handle = create.handle;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_GEM_MMAP_OFFSET, &mmap_offset))
      goto close;

   map = mmap(NULL, create.size, PROT_READ | PROT_WRITE, MAP_SHARED,
              cs->drm_fd, mmap_offset.offset);
   if (map == MAP_FAILED)
      goto close;

   cs->bo_handle = create.handle;
   cs->bo_is_gem = true;
   cs->bo_map = map;
   cs->bo_map_size = create.size;
   cs->bo_words = (uint32_t)(create.size / 4);
   return true;

close:
   mesa_logw("wildcat: command BO GEM map failed: %s\n", strerror(errno));
   close_req.handle = create.handle;
   drmIoctl(cs->drm_fd, DRM_IOCTL_GEM_CLOSE, &close_req);
   return false;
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

   if (cs->render_node)
      return wildcat_cs_ensure_bo_gem(cs);

   creq.width = cs->bo_words;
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
wildcat_cs_set_clip(struct wildcat_cs *cs, uint32_t enable_mask,
                    const float planes[6][4])
{
   if (!planes || !(enable_mask & 0x3fu)) {
      cs->clip.enabled = 0;
      cs->clip.enable_mask = 0;
      return;
   }
   cs->clip.enabled = 1;
   cs->clip.enable_mask = enable_mask & 0x3fu;
   memcpy(cs->clip.planes, planes, sizeof(cs->clip.planes));
}

void
wildcat_cs_set_modelview(struct wildcat_cs *cs, const float *m)
{
   if (m) {
      memcpy(cs->modelview, m, sizeof(cs->modelview));
      cs->modelview_valid = true;
   } else {
      cs->modelview_valid = false;
   }
}

void
wildcat_cs_set_texgen_unit(struct wildcat_cs *cs, unsigned unit)
{
   cs->texgen.unit = unit;
}

void
wildcat_cs_set_texgen(struct wildcat_cs *cs, uint32_t codes,
                      const float *normal_matrix, const float *modelview)
{
   cs->texgen.matrix_live = false;
   cs->texgen.unit = 0;
   if (!codes || !normal_matrix || !modelview || !cs->texgen_supported) {
      cs->texgen.enabled = false;
      cs->texgen.codes = 0;
      return;
   }
   cs->texgen.enabled = true;
   cs->texgen.codes = codes;
   memcpy(cs->texgen.normal_matrix, normal_matrix,
          sizeof(cs->texgen.normal_matrix));
   memcpy(cs->texgen.modelview, modelview, sizeof(cs->texgen.modelview));
}

/* Whether a packed code set generates some coordinate GL_OBJECT_LINEAR. */
static bool
wildcat_cs_texgen_linear(uint32_t codes)
{
   for (unsigned i = 0; i < 4; i++)
      if (((codes >> (8u * i)) & 0xffu) == WC3C_TEXGEN_OBJECT)
         return true;
   return false;
}

void
wildcat_cs_set_texgen_linear(struct wildcat_cs *cs, uint32_t codes,
                             const float planes[4][4], const float *matrix)
{
   static const float id3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
   static const float id4[16] = {
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1
   };

   if ((!codes && !matrix) || !cs->linear_texgen_supported) {
      wildcat_cs_set_texgen(cs, 0, NULL, NULL);
      return;
   }
   cs->texgen.enabled = true;
   cs->texgen.unit = 0;
   cs->texgen.codes = codes;
   cs->texgen.matrix_live = matrix != NULL;
   memcpy(cs->texgen.normal_matrix, id3, sizeof(cs->texgen.normal_matrix));
   memcpy(cs->texgen.modelview, id4, sizeof(cs->texgen.modelview));
   if (planes)
      memcpy(cs->texgen.planes, planes, sizeof(cs->texgen.planes));
   else
      memset(cs->texgen.planes, 0, sizeof(cs->texgen.planes));
   memcpy(cs->texgen.matrix, matrix ? matrix : id4,
          sizeof(cs->texgen.matrix));
}

/*
 * ABI 1.79: the next primitives carry one 2D unit's projective (s, t, r, q),
 * which the rasterizer divides per fragment, instead of a per-vertex s/q.
 * Only meaningful for an unlit, unfogged triangle list on one 2D unit; the
 * layer above chooses it only there.
 */
void
wildcat_cs_set_projective(struct wildcat_cs *cs, bool projective)
{
   cs->projective = projective && cs->projective_supported;
}

void
wildcat_cs_set_ngon(struct wildcat_cs *cs, uint32_t prim)
{
   cs->ngon = cs->ngon_supported ? prim : 0;
}

void
wildcat_cs_set_prim_class(struct wildcat_cs *cs, uint32_t prim)
{
   cs->prim_class = cs->ngon_supported ? prim : 0;
}

void
wildcat_cs_set_cull(struct wildcat_cs *cs, bool enabled, bool cull_front,
                    bool front_ccw)
{
   cs->cull.enabled = enabled;
   cs->cull.cull_front = cull_front;
   cs->cull.front_ccw = front_ccw;
   /* The draw-module path sets cull and nothing else; it has already
    * decomposed unfilled polygons, so the hardware must fill. */
   cs->cull.polygon_front = WC3C_POLYGON_FILL;
   cs->cull.polygon_back = WC3C_POLYGON_FILL;
}

void
wildcat_cs_set_polygon_mode(struct wildcat_cs *cs, uint32_t front,
                            uint32_t back)
{
   cs->cull.polygon_front = front;
   cs->cull.polygon_back = back;
}

void
wildcat_cs_set_lighting(struct wildcat_cs *cs,
                        const struct wc3c_lighting_state *light)
{
   int prev = cs->lighting.prev_enabled;

   if (light)
      wildcat_lighting_copy(&cs->lighting, light);
   else
      wildcat_lighting_clear(&cs->lighting);
   /* prev_enabled is the emitter's persistent-register tracker, not state. */
   cs->lighting.prev_enabled = prev;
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
      /* Read by the texture emitter without the polygon mode beside it,
       * so a stale one would follow the next filled draw. */
      cs->primitive_raster.smooth_point_face = 0;
   }
}

/*
 * Widest primitive packet the layouts below can produce for one triangle:
 * two framing words, three ten-word STR+RGBA+XYZ vertices and the terminator.
 * Used only as the "is there room for at least one more draw" floor.
 */
#define WILDCAT_CS_MIN_PRIM_WORDS (3u + 3u * WC3C_MAX_FLOATS_PER_VERTEX)

/*
 * Can another complete state block plus at least one primitive and the trailer
 * still be appended?  Both budgets are checked at their worst case, so a draw
 * that is admitted here cannot overflow half way through and leave a partial
 * block behind -- which matters, because unwinding one is not possible: the
 * texture and polygon-offset emitters carry transition state.
 */
static bool
wildcat_cs_room_for_state_block(const struct wildcat_cs *cs)
{
   return cs->stream.entry_count + WC3C_MAX_STATE_BLOCK_ENTRIES +
             WC3C_TRAILER_ENTRIES + 1u <= cs->stream.entry_capacity &&
          cs->stream.count + WC3C_MAX_STATE_BLOCK_WORDS +
             WILDCAT_CS_MIN_PRIM_WORDS + WC3C_TRAILER_WORDS <=
             cs->stream.capacity;
}

bool
wildcat_cs_batch_pending(const struct wildcat_cs *cs)
{
   return cs->stream_open;
}

static uint32_t
wildcat_cs_msaa_execute_function(const struct wildcat_cs *cs,
                                 const struct wc3c_fragment_state *fragment)
{
   if (!cs->msaa_active || !(cs->msctrl & WC3C_MSAA_ENABLE))
      return WC3C_EXEC_FUNCTION;
   /* ABI 1.82: texgen's complex bit beside multisampling's is 0x21 too
    * (__TC3VertexFunctionTable[0xc0..0xff]). */
   if (wildcat_cs_units(cs) == 2u ||
       (cs->texgen.enabled && cs->texgen_supported) ||
       (cs->texture.enabled &&
        (cs->texture.target == WC3C_TEX_TARGET_3D ||
         cs->texture.target == WC3C_TEX_TARGET_CUBE)))
      return WC3C_EXEC_FUNCTION_STR_POINT;
   return cs->texture.enabled || fragment->fog ?
      WC3C_EXEC_FUNCTION_CULL_TEX : WC3C_EXEC_FUNCTION_CULL;
}

int
wildcat_cs_flush(struct wildcat_cs *cs)
{
   if (!cs->stream_open)
      return 0;
   cs->batch_boundary++;
   return wildcat_cs_submit(cs);
}

int
wildcat_cs_begin(struct wildcat_cs *cs, uint32_t width, uint32_t height,
                 const struct wc3c_fragment_state *fragment)
{
   bool alpha_effective;
   uint32_t execute_function;
   struct wildcat_cs_core_key core_key;
   bool delta = false, emit_core = true;
   /* The caller's fragment state: a section below may repoint `fragment` at
    * a local copy, and the memo must compare and copy the caller's. */
   const struct wc3c_fragment_state *const frag_in = fragment;

   /* ABI 1.72: every draw starts from the float layouts; the hardware T&L
    * path re-arms a packed one after this returns. */
   cs->packed = 0;
   /* Every return before the batching below is a refusal of the state,
    * with nothing emitted (wildcat_cs.h). */
   cs->begin_refused = true;
   if (!fragment)
      return -1;
   if (cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES &&
       !cs->points_lines_supported)
      return -1;
   /*
    * Two units are triangle-list only.  The point and line execution tables
    * were derived for one and three coordinates, so the kernel refuses a
    * four-coordinate layout on either -- and it refuses the whole SUBMISSION,
    * taking every batched draw with it.  Refusing here costs this one draw
    * instead; the layer above keeps a two-sampler non-triangle draw off the
    * two-unit path in the first place (wildcat_vbuf_sync_texture).
    */
   if (cs->texture1.enabled &&
       cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES)
      return -1;
   execute_function = wildcat_cs_msaa_execute_function(cs, fragment);
   /* ABI 1.78: vertex-state mask bit 0x40 for a smooth POINT face. */
   cs->cull.smooth_point_class = cs->primitive_raster.smooth_point_face;
   /*
    * ABI 1.42: a clipped draw runs routine 0x24 for every primitive class.
    * Triangles only, and never beside multisampling -- both refused here so a
    * kernel rejection can never take a whole batch with it.
    */
   if (cs->clip.enabled) {
      if (!cs->user_clip_supported ||
          cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES ||
          (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)))
         return -1;
      execute_function = WC3C_EXEC_FUNCTION_CLIP;
   }
   /* ABI 1.44: a lit draw's table image is its own routine; batches are cut
    * on the transition below exactly as for the clip and MSAA routines.
    * ABI 1.48: a two-sided draw needs the facing test only the cull-class
    * routines carry, culling on or off.  ABI 1.74: the lit rows key on the
    * vendor's "texture OR fog" mask bit, so a fogged untextured lit draw
    * runs 0x13 / 0x1d like a textured one. */
   if (cs->lighting.enabled && cs->lighting_supported) {
      struct wc3c_cull_state ec = cs->cull;

      ec.enabled |= cs->lighting.two_sided;
      execute_function = wc3c_lit_exec_function(&ec, cs->texture.enabled ||
                                                     fragment->fog);
   }
   /* ABI 1.48: the complex lit form's own routine and table image. */
   if (cs->lighting.enabled && cs->lighting_supported &&
       wildcat_cs_complex_form(cs))
      execute_function = (cs->cull.enabled || cs->lighting.two_sided) ?
         WC_TC_EXEC_STR_CULL : WC_TC_EXEC_STR;
   /*
    * ABI 1.50: a texgen draw takes the complex routine class -- one unit
    * with any texgen sets vertex-state mask bit 0x80, so 0x20, or 0x22
    * under culling (which culls only through the register-122 discard pair
    * the state block emits).  Held to what glwctexgen measures: triangles,
    * one 2D or cube unit, unlit, unfogged, no multisampling, clipping or
    * non-FILL polygon mode.  Refused here so a kernel -EINVAL can never
    * take a whole batch with it; the layer above keeps such draws on the
    * draw module in the first place.
    */
   if (cs->texgen.enabled) {
      if (!cs->texgen_supported ||
          cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES ||
          /* ABI 1.82: multisampling beside unlit texgen */
          (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE) &&
           (!cs->texgen_msaa_supported || cs->lighting.enabled)) ||
          /* ABI 1.83: user clip planes beside unlit texgen */
          (cs->clip.enabled &&
           (!cs->texgen_clip_supported || cs->lighting.enabled)) ||
          /* ABI 1.81: fog beside unlit texgen */
          (fragment->fog &&
           (!cs->texgen_fog_supported || cs->lighting.enabled)) ||
          /* ABI 1.77: lighting beside texgen, directional lights only
           * (the layer above reads them in eye space); an older kernel
           * refuses the pair. */
          (cs->lighting.enabled && cs->lighting_supported &&
           (!cs->lighting.texgen || !cs->lit_texgen_supported)) ||
          /* ABI 1.91: beside a second 2D unit -- unlit, unfogged, no
           * clipping or multisampling, no live matrix */
          (cs->texture1.enabled &&
           (!cs->two_unit_texgen_supported || cs->lighting.enabled ||
            fragment->fog || cs->clip.enabled || cs->texgen.matrix_live ||
            (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) ||
            cs->texture.target != WC3C_TEX_TARGET_2D ||
            cs->texture1.target != WC3C_TEX_TARGET_2D)) ||
          (!cs->texture1.enabled && cs->texgen.unit != 0) ||
          !cs->texture.enabled ||
          (cs->texture.target != WC3C_TEX_TARGET_2D &&
           cs->texture.target != WC3C_TEX_TARGET_CUBE) ||
          cs->cull.polygon_front != WC3C_POLYGON_FILL ||
          cs->cull.polygon_back != WC3C_POLYGON_FILL ||
          /* ABI 1.80: object-linear codes and a live matrix, one 2D
           * unit, unlit. */
          ((cs->texgen.matrix_live ||
            wildcat_cs_texgen_linear(cs->texgen.codes)) &&
           (!cs->linear_texgen_supported || cs->lighting.enabled ||
            cs->texture.target != WC3C_TEX_TARGET_2D)))
         return -1;
      /* ABI 1.82: multisampling keeps its own routine, 0x21 here
       * (wildcat_cs_msaa_execute_function); ABI 1.83: a clipped draw keeps
       * 0x24. */
      if (!(cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) &&
          !cs->clip.enabled)
         execute_function = cs->cull.enabled ? WC_TC_EXEC_STR_CULL :
                                               WC_TC_EXEC_STR;
   }
   /*
    * ABI 1.51: the native n-gon classes, held to the wc3dngon-measured
    * contract -- a LINE or POINT face (ABI 1.89: the other face may
    * differ, glwcpoly quadtwosided/polytwosided), untextured, unlit,
    * unfogged, no texgen, clipping or multisampling.  The non-FILL polygon
    * runs routine 0x25 as the whole-submission table image; quads and quad
    * strips ride the ordinary routine (__TC3FillVertexExecAddressTable
    * assigns them the triangles' word in every state).
    */
   if (cs->ngon) {
      if (!cs->ngon_supported ||
          cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES ||
          (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) ||
          cs->clip.enabled || fragment->fog ||
          (cs->lighting.enabled && cs->lighting_supported) ||
          cs->texgen.enabled ||
          cs->texture.enabled || cs->texture1.enabled ||
          /* ABI 1.89: the two faces may differ */
          (wc3c_polygon_two_sided(&cs->cull) &&
           !cs->ngon_faces_supported) ||
          (cs->cull.polygon_front == WC3C_POLYGON_FILL &&
           cs->cull.polygon_back == WC3C_POLYGON_FILL))
         return -1;
      if (cs->ngon == WC3C_CMD_PRIM_POLYGON)
         execute_function = 0x25u;
   }
   /*
    * ABI 1.43: a non-FILL polygon mode is held to what glwcpoly measured --
    * triangle lists, no multisampling, no user clipping, no point smoothing
    * under a POINT face (the vendor moves the raster output to 0xb5 there),
    * and differing faces only with at most one ordinary 2D unit, because the
    * two-sided routine class is 0x22 beside a 3D/cube target or two units and
    * that stream was not measured.  Refused here so a kernel -EINVAL can
    * never take a whole batch with it; the layer above keeps such draws on
    * the draw module in the first place.
    */
   /*
    * ABI 1.44: lighting is held to the states glwclight measured -- a
    * triangle list, at most one ordinary 2D unit, no multisampling, no user
    * clipping.  ABI 1.74: fog beside it (the lit light-function byte is the
    * same under fog; glwcfog's lit arms measure the stream); an older kernel
    * still refuses the pair.
    */
   cs->normals = false;
   if (cs->lighting.enabled) {
      if (!cs->lighting_supported ||
          /* ABI 1.76: more than 8 lights needs the 32-light table. */
          (cs->lighting.count > WC3C_MAX_LIGHTS_ABI_1_75 &&
           !cs->lights32_supported) ||
          cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES ||
          (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) ||
          cs->clip.enabled ||
          (fragment->fog && !cs->lit_fog_supported) ||
          cs->texture1.enabled ||
          (cs->texture.enabled &&
           cs->texture.target != WC3C_TEX_TARGET_2D) ||
          /* ABI 1.52: separate specular only inside its measured envelope
           * -- one 2D unit, FILL faces, single-sided; the four words the
           * emitters then send are refused by the kernel as any subset. */
          (cs->lighting.separate_specular &&
           (!cs->separate_specular_supported || !cs->texture.enabled ||
            cs->lighting.two_sided ||
            cs->cull.polygon_front != WC3C_POLYGON_FILL ||
            cs->cull.polygon_back != WC3C_POLYGON_FILL)))
         return -1;
      /* ABI 1.48: a complex form (two or more lights, positional or
       * attenuated) needs routine 0x20 / 0x22, which an old kernel does
       * not have; such draws go to the draw module (the layer above
       * keeps them there already). */
      if (wildcat_cs_lit_complex(cs) && !cs->lighting_complex_supported)
         return -1;
      cs->normals = true;
   }
   /* ABI 1.50: a texgen draw's vertices carry the normal too, and the
    * texture emitter reads the codes from the texture state. */
   if (cs->texgen.enabled)
      cs->normals = true;
   /* ABI 1.91: the codes and planes belong to the generating unit; the
    * other unit's block says 0xa8. */
   cs->texture.texgen_codes = cs->texgen.enabled && cs->texgen.unit == 0 ?
                              cs->texgen.codes : 0;
   cs->texture1.texgen_codes = cs->texgen.enabled && cs->texgen.unit == 1 ?
                               cs->texgen.codes : 0;
   /* ABI 1.80: the planes and the live matrix ride the same block. */
   cs->texture.texture_matrix_live =
      cs->texgen.enabled && cs->texgen.matrix_live;
   if (cs->texgen.enabled) {
      struct wc3c_texture_state *gen =
         cs->texgen.unit ? &cs->texture1 : &cs->texture;

      memcpy(gen->texgen_planes, cs->texgen.planes,
             sizeof(gen->texgen_planes));
      memcpy(cs->texture.texture_matrix, cs->texgen.matrix,
             sizeof(cs->texture.texture_matrix));
   }
   /* ABI 1.48: the facing computation for two-sided lighting rides the cull
    * control (0x200) whether or not culling is on. */
   cs->cull.two_sided_light = cs->normals && cs->lighting.two_sided;
   if (cs->cull.polygon_front != WC3C_POLYGON_FILL ||
       cs->cull.polygon_back != WC3C_POLYGON_FILL) {
      if (!cs->polygon_mode_supported ||
          cs->primitive_raster.primitive != WC3C_PRIMITIVE_TRIANGLES ||
          (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) ||
          cs->clip.enabled ||
          /* ABI 1.78 takes point smoothing under the POINT face */
          (cs->primitive_raster.point_smooth &&
           wc3c_polygon_has(&cs->cull, WC3C_POLYGON_POINT) &&
           (!cs->primitive_raster.smooth_point_face ||
            !cs->smooth_point_face_supported ||
            cs->ngon == WC3C_CMD_PRIM_POLYGON)) ||
          (wc3c_polygon_two_sided(&cs->cull) &&
           (cs->texture1.enabled ||
            (cs->texture.enabled &&
             cs->texture.target != WC3C_TEX_TARGET_2D))))
         return -1;
   }

   /* The state is one the kernel takes; what fails from here on is the
    * submission itself. */
   cs->begin_refused = false;

   /*
    * Batching.  When primitives are already committed and another state block
    * still fits, append to them; the submission then carries several GL draws
    * and costs one ioctl pair instead of one per draw.  When it does not fit,
    * this is where the batch is cut.
    */
   if (cs->stream_open) {
      /* The kernel installs one execute-table image for the whole DRAW.  Its
       * validator therefore (correctly) refuses a submission that mixes two
       * MS vertex-function indices.  Cut before the transition. */
      if (cs->stream_execute_function != execute_function) {
         cs->batch_boundary++;
         if (wildcat_cs_submit(cs))
            return -1;
      }
   }
   if (cs->stream_open) {
      if (!wildcat_cs_room_for_state_block(cs)) {
         if (cs->stream.entry_count + WC3C_MAX_STATE_BLOCK_ENTRIES +
                WC3C_TRAILER_ENTRIES + 1u > cs->stream.entry_capacity)
            cs->batch_full_entries++;
         else
            cs->batch_full_words++;
         if (wildcat_cs_submit(cs))
            return -1;
      }
   }

   if (!cs->stream_open) {
      /* A fresh submission: this also discards any state block an abandoned
       * draw left behind, exactly as the reset inside
       * wc3c_emit_state_block_hw_primitive used to. */
      cs->stream.count = 0;
      cs->stream.entry_count = 0;
      cs->stream.failed = 0;
      cs->stream_tex_bits = 0;
      cs->stream_execute_function = execute_function;
      /* A fresh submission validates from nothing: the first draw of every
       * batch carries the whole state block. */
      cs->memo_valid = false;
      cs->memo_full_streak = 0;
      if (cs->independent_render_targets ||
          (cs->x11_client && !cs->double_buffered)) {
         /* Other clients may have used these registers between batches.
          * A new batch must claim the persistent defaults just as a fresh
          * context does; its previous emission is no longer hardware state. */
         cs->texture.prev_enabled = 1;
         cs->texture.prev_wrap = ~0u;
         cs->texture.prev_texgen_codes = ~0u;
         cs->texture.prev_texture_matrix_live = 1;
         cs->poly_stipple.prev_enabled = 1;
         cs->poly_stipple.prev_smooth = 1;
         cs->poly_offset.prev_armed = 1;
         cs->lighting.prev_enabled = 1;
         cs->logicop_prev = true;
      }
   }
   /*
    * The state delta (struct wildcat_cs_core_key): Quake III re-sent ~170
    * words and ~30 typed entries per draw while most consecutive draws
    * changed only their texture bind or blend -- the core block never.  When
    * the core inputs match this batch's last emission the core block is
    * skipped; when the texture and fragment state match as well, nothing at
    * all goes out ahead of the primitive.  An all-or-nothing memo of every
    * input was measured a LOSS (its copy-and-compare cost more than it
    * saved): this compares the small core key and
    * the two state structs the remaining sections read, and leaves the rare
    * blocks to the full path.
    */
#define WILDCAT_CS_MEMO_STREAK 8u
   if (wildcat_cs_state_delta_enabled() && !wildcat_cs_rare_state_live(cs) &&
       cs->memo_full_streak < WILDCAT_CS_MEMO_STREAK) {
      delta = true;
      wildcat_cs_core_key_build(cs, &core_key, width, height,
                                execute_function);
      if (cs->memo_valid &&
          !memcmp(&core_key, &cs->memo_core, sizeof(core_key))) {
         emit_core = false;
         if (!memcmp(&cs->texture, &cs->memo_texture, sizeof(cs->texture)) &&
             !memcmp(&cs->texture1, &cs->memo_texture1,
                     sizeof(cs->texture1)) &&
             !memcmp(frag_in, &cs->memo_fragment, sizeof(*frag_in)) &&
             cs->logicop_prev == cs->memo_logicop_prev &&
             cs->fog_active == cs->memo_fog_active) {
            cs->begin_skipped++;
            cs->memo_full_streak = 0;
            cs->batch_draws++;
            return 0;
         }
      }
   }

   /* ABI 1.50: a texgen frame carries the real modelview in the fog slot --
    * same packet, same position after the MVP; the engine's eye vector comes
    * from it.  Fog and texgen are mutually refused, so at most one applies. */
   if (emit_core &&
       wc3c_append_state_block_hw_primitive_live_mv(
          &cs->stream, width, height,
          cs->transform_valid ? cs->transform : NULL,
          cs->modelview_valid ? cs->modelview :
          (cs->texgen.enabled && cs->texgen_supported) ?
          cs->texgen.modelview : NULL, &cs->cull,
          &cs->primitive_raster, cs->stream_tex_bits))
      return -1;
   alpha_effective = fragment->alpha_test && fragment->alpha_func != 7;
   cs->rgba_vertices = false;

   /*
    * RHEL3's common-C3 order is rasterization/MSCTRL, texturing, then
    * fragment state.  Keep that order here as well: the fragment vertex mode
    * can then be coupled to an already validated alpha-to-coverage bit.  The
    * Tomcat raster/clip/function overrides still belong last because texture,
    * fragment and polygon-offset state write the same selectors.
    */
   if (cs->msaa_active) {
      wc3c_emit_multisample_control(&cs->stream, wildcat_cs_units(cs),
                                    cs->msctrl);
      if (cs->stream.failed)
         return -1;
   }

   /*
    * Texturing first: wc3c_emit_texture_state must precede
    * wc3c_emit_fragment_state, because the kernel arms a "next entry must be
    * VMODES" requirement when a fragment transition implies a new vertex mode,
    * so the fragment block has to be the last thing that moves the mode.
    */
   if (cs->texture.enabled || cs->texture.prev_enabled) {
      struct wc3c_fragment_state textured = *fragment;

      textured.texture = wildcat_cs_texture_vertex_bits(cs);
      textured.texture_units = wildcat_cs_units(cs);
      textured.polygon_front = cs->cull.polygon_front;
      textured.polygon_back = cs->cull.polygon_back;
      textured.separate_specular = cs->lighting.enabled &&
                                   cs->lighting_supported &&
                                   cs->lighting.separate_specular;
      wc3c_emit_texture_state_units(&cs->stream, &cs->texture,
                                    cs->texture1.enabled ? &cs->texture1 : NULL,
                                    &textured, &cs->primitive_raster);
      /* This block is what moves the validator's binding, so it is also what
       * the NEXT appended state block has to declare -- including bit 0x20,
       * which the kernel checks against its own unit count on every VMODES
       * packet, not just the first. */
      cs->stream_tex_bits = textured.texture == 1u ? 0x00060000u :
                            textured.texture;
      if (textured.texture_units == 2u)
         cs->stream_tex_bits |= 0x20u;
      cs->texture.prev_enabled = cs->texture.enabled;
      /*
       * Exactly the word wc3c_emit_texture_state_units builds for register 166,
       * unit 1's shifted nibble and its 0x80000000 flag included.  Storing only
       * unit 0's part would make the emitter's "register 27 actually changed"
       * gate fire on every two-unit draw, which is not what the vendor does.
       */
      cs->texture.prev_wrap = cs->texture.enabled ?
         wc3c_tex_repeat_mask(cs->texture.target, cs->texture.wrap_s,
                              cs->texture.wrap_t, cs->texture.wrap_r) : 0;
      if (cs->texture.enabled && cs->texture1.enabled)
         cs->texture.prev_wrap |= 0x80000000u |
            (wc3c_tex_repeat_mask(WC3C_TEX_TARGET_2D, cs->texture1.wrap_s,
                                  cs->texture1.wrap_t,
                                  cs->texture1.wrap_r) << 4);
      /* ABI 1.50: what the texgen off-transition restore keys on.  Cleared
       * only when the emitter ran with the texture enabled (the restore form
       * is texture-gated in the kernel, so an off-texture block must keep the
       * flag armed for the next textured one). */
      if (cs->texture.enabled) {
         cs->texture.prev_texgen_codes = cs->texture.texgen_codes;
         cs->texture.prev_texture_matrix_live =
            cs->texture.texture_matrix_live;
      }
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
      /* Emitted AFTER the texture block and before the primitives, so it is one
       * of the blocks whose routing word has to be the live one. */
      wc3c_emit_polygon_offset_state_units(
         &cs->stream, &cs->poly_offset, cs->texture.enabled,
         &cs->primitive_raster, wildcat_cs_units(cs));
      cs->poly_offset.prev_armed =
         wc3c_polygon_offset_armed(&cs->poly_offset);
      if (cs->stream.failed)
         return -1;
   }

   /*
    * ABI 1.33: the polygon stipple, AFTER the offset block because both write
    * Cougar register 7 and this one composes the offset's armed bit into the
    * word it writes.  Like the offset, register 7 persists across submissions,
    * hence prev_enabled and the disable form.
    */
   if (cs->poly_stipple_supported) {
      bool live = wc3c_polygon_stipple_live(&cs->poly_stipple) != 0;

      if (live || cs->poly_stipple.prev_enabled ||
          cs->poly_stipple.smooth || cs->poly_stipple.prev_smooth) {
         wc3c_emit_polygon_stipple_state_units(
            &cs->stream, &cs->poly_stipple,
            cs->polygon_offset_supported ? &cs->poly_offset : NULL,
            wildcat_cs_units(cs));
         cs->poly_stipple.prev_enabled = live;
         cs->poly_stipple.prev_smooth = cs->poly_stipple.smooth;
         if (cs->stream.failed)
            return -1;
      }
   }

   if (cs->blend_supported) {
      struct wc3c_fragment_state textured = *fragment;

      textured.texture = wildcat_cs_texture_vertex_bits(cs);
      /* The fragment block is the LAST thing to move the vertex mode, so it is
       * the block that decides whether the two-unit routine survives; it has to
       * recompose the same word the texture block did. */
      textured.texture_units = wildcat_cs_units(cs);
      /* ABI 1.43: the same five words the state and texture blocks sent. */
      textured.polygon_front = cs->cull.polygon_front;
      textured.polygon_back = cs->cull.polygon_back;
      /* ABI 1.52: and the same separate-specular bits (shared registers). */
      textured.separate_specular = cs->lighting.enabled &&
                                   cs->lighting_supported &&
                                   cs->lighting.separate_specular;
      /* ABI 1.81: the fog block re-emits the packed-vertex selector, which
       * texgen and a live texture matrix move to the complex row. */
      textured.complex_texcoord = cs->texgen.enabled && cs->texgen_supported;
      /*
       * ABI 1.34.  CG_DLCTRL has no enable bit, so the ROP stays latched across
       * submissions and the frame that turns logic op off has to say so once --
       * the same persistent-register problem as Cougar register 7 above, and the
       * same shape of answer.  Tracked here rather than in the caller because
       * this is the only place that knows the block was actually emitted.
       */
      if (!cs->logicop_supported) {
         textured.logicop = 0;
         textured.logicop_rop = 0;
      }
      textured.prev_logicop = cs->logicop_prev;
      if (!cs->stencil_supported) {
         textured.stencil = 0;
         textured.stencil_func = 0;
         textured.stencil_ref = 0;
         textured.stencil_value_mask = 0;
         textured.stencil_write_mask = 0;
         textured.stencil_fail = 0;
         textured.stencil_zfail = 0;
         textured.stencil_zpass = 0;
      }
      fragment = &textured;
      wc3c_emit_fragment_state(&cs->stream, fragment);
      cs->logicop_prev = fragment->logicop != 0;
      /*
       * The primitive that follows picks its execution routine and its packed
       * vertex selector from the same "texture OR fog" mask bit this block just
       * committed, so record it before the emitter runs.
       */
      cs->fog_active = fragment->fog != 0;
      cs->rgba_vertices = wc3c_fragment_needs_alpha(fragment);
      /*
       * ABI 1.27, TWO UNITS ONLY, and it has to be LAST: the per-face cull
       * functions.  Execution routine 0x22 does not cull by itself -- it
       * consults this register -- and both the texture block and this one write
       * it, so the live pair has to come after them.  With one unit the cull
       * routines carry the test in microcode and the register is inert, which is
       * why every single-unit stream is untouched.  Measured both ways:
       * wc3dmultitex `cull`.
       */
      if (wildcat_cs_units(cs) == 2u && cs->cull.enabled &&
          cs->two_unit_cull_supported)
         wildcat_cs_emit_live_cull_pair(cs);
      if (cs->stream.failed)
         return -1;
      goto multisample_functions;
   }

   if (fragment->blend || alpha_effective)
      return -1;
   if (!cs->depth_supported) {
      if (fragment->depth_test)
         return -1;
      goto multisample_functions;
   }
   wc3c_emit_depth_state(&cs->stream, fragment->depth_func,
                         fragment->depth_write, fragment->depth_test);
   if (cs->stream.failed)
      return -1;

multisample_functions:
   /*
    * ABI 1.44: the lighting block, after everything that writes registers
    * 27, 45, 50 and 58 (the texture and fragment blocks) and before the clip
    * block.  Register 27's wrap nibble is the one the texture block composed.
    */
   if (cs->lighting_supported &&
       (cs->lighting.enabled || cs->lighting.prev_enabled)) {
      uint32_t wrap = cs->texture.enabled ?
         (cs->texture.prev_wrap & 0xf0u) : 0u;

      wc3c_emit_lighting_state_fogged(&cs->stream, &cs->lighting, wrap,
                                      cs->texture.enabled, cs->fog_active,
                                      1);
      if (cs->stream.failed)
         return -1;
      /*
       * ABI 1.48: routine 0x22, like the two-unit 0x22, does not cull by
       * itself -- it consults registers 38/39 (0xc6 = discard this face,
       * measured by glwclight's culled arm both ways).  Emit the live
       * pair LAST, after everything that writes it.
       */
      if (cs->cull.enabled && wildcat_cs_complex_form(cs))
         wildcat_cs_emit_live_cull_pair(cs);
   }
   /*
    * ABI 1.50: the texgen normal matrix, real values in the vendors' word
    * order (the real modelview already rode the MVP pair above through
    * wildcat_cs_set_modelview).  Culled texgen runs routine 0x22, which
    * culls only through the register-122 discard pair -- same rule and same
    * last position as the lit 0x22 above.
    */
   if (cs->texgen.enabled && cs->texgen_supported) {
      wc3c_emit_normal_matrix(&cs->stream, cs->texgen.normal_matrix);
      if (cs->stream.failed)
         return -1;
      if (cs->cull.enabled)
         wildcat_cs_emit_live_cull_pair(cs);
   }
   /*
    * One 3D or cube unit that culls: the vendor emits the live pair for
    * every draw (__TC3ValidateSystem), and this follows it.  Measured
    * (glwcfog tex3dcull): this class culls with or without the pair, and
    * the base (0xc4 or 0xc5) changes no pixel -- the hardware does not
    * disagree with the vendor, so the vendor's stream is the one sent.
    */
   else if (cs->cull.enabled && !wildcat_cs_cull_base_legacy() &&
            wildcat_cs_units(cs) != 2u && cs->texture.enabled &&
            cs->texture.target != WC3C_TEX_TARGET_2D &&
            !(cs->lighting.enabled && cs->lighting_supported)) {
      wildcat_cs_emit_live_cull_pair(cs);
   }
   /*
    * ABI 1.42: the clip block goes out with every frame on a kernel that
    * accepts it -- the enabled form loads the planes, mode 0xe4, the count and
    * the per-class ids routine 0x24 displaces; the disabled form is the mode
    * register alone (0xda), which is what keeps a previous process's planes
    * from clipping this one.  The displaced ids are the routines this very
    * state selects below, computed here from the same terms.
    */
   if (cs->user_clip_supported) {
      /* ABI 1.83: texgen's complex bit -- points and lines 0x20, triangles
       * 0x20 / 0x22. */
      const bool texgen_on = cs->texgen.enabled && cs->texgen_supported;
      uint32_t pl = (wildcat_cs_units(cs) == 2u || texgen_on ||
                     (cs->texture.enabled &&
                      cs->texture.target != WC3C_TEX_TARGET_2D)) ?
         WC3C_EXEC_FUNCTION_STR : WC3C_EXEC_FUNCTION;
      uint32_t tris = texgen_on ?
                      (cs->cull.enabled ? WC_TC_EXEC_STR_CULL :
                                          WC_TC_EXEC_STR) :
                      wildcat_cs_units(cs) == 2u ?
         (cs->cull.enabled && cs->two_unit_cull_supported ?
          WC3C_EXEC_FUNCTION_CULL_STR : WC3C_EXEC_FUNCTION_STR) :
         wc3c_target_exec_function(&cs->cull,
                                   cs->texture.enabled || fragment->fog,
                                   cs->texture.target);

      wc3c_emit_clip_state(&cs->stream, &cs->clip,
                           wc3c_clip_packed_ids(pl, pl, tris));
      if (cs->stream.failed)
         return -1;
   }
   if (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) {
      bool offset_routines =
         wc3c_polygon_offset_armed(&cs->poly_offset) &&
         cs->poly_offset.factor != 1.0f;

      wc3c_emit_multisample_functions(&cs->stream,
                                      &cs->primitive_raster,
                                      offset_routines,
                                      execute_function);
      if (cs->stream.failed)
         return -1;
   }
   if (delta) {
      /* Taken AFTER the sections ran: they move the prev_* fields the next
       * comparison must see.  The core key is what the core block consumed
       * (the tex bits as they were before this draw's texture section). */
      if (emit_core) {
         cs->memo_core = core_key;
         cs->begin_full++;
         cs->memo_full_streak++;
      } else {
         cs->begin_partial++;
         cs->memo_full_streak = 0;
      }
      memcpy(&cs->memo_texture, &cs->texture, sizeof(cs->texture));
      memcpy(&cs->memo_texture1, &cs->texture1, sizeof(cs->texture1));
      memcpy(&cs->memo_fragment, frag_in, sizeof(*frag_in));
      cs->memo_logicop_prev = cs->logicop_prev;
      cs->memo_fog_active = cs->fog_active;
      cs->memo_valid = true;
   } else {
      cs->memo_valid = false;
      cs->begin_full++;
   }
   cs->batch_draws++;
   return 0;
}

/*
 * Word cost of one triangle packet: the begin framing pair, the packed
 * vertices, and the terminating 0x61c00000.  Kept next to the emitter it
 * mirrors so the two cannot drift apart silently.
 */
static bool
wildcat_cs_packed_layout(const struct wildcat_cs *cs, uint32_t *stride,
                         uint32_t *iva)
{
   if (cs->packed & WILDCAT_CS_PACKED_XYZW)
      return cs->position4_supported && !cs->fog_active &&
         !(cs->packed & WILDCAT_CS_PACKED_XY) &&
         wc3c_vertex_layout_packed4(wildcat_cs_texcoords(cs), stride, iva);
   return wc3c_vertex_layout_packed(wildcat_cs_texcoords(cs),
                                  cs->packed & WILDCAT_CS_PACKED_XY,
                                  stride, iva);
}

static uint32_t
wildcat_cs_prim_words(const struct wildcat_cs *cs, uint32_t n_vertices)
{
   uint32_t stride, iva;

   /* The per-attribute stream interleaves four command words per vertex, so its
    * cost is not the packed one; ask the emitter's own helper rather than
    * restating it here. */
   if (wildcat_cs_units(cs) == 2u)
      return wc3c_attr_words(n_vertices, cs->rgba_vertices, cs->normals);

   if (cs->packed) {
      if (!wildcat_cs_packed_layout(cs, &stride, &iva))
         return WILDCAT_CS_MAX_WORDS;
      return 3 + n_vertices * stride;
   }

   if (!(cs->normals ?
         wc3c_vertex_layout_normal(wildcat_cs_texcoords(cs), cs->rgba_vertices,
                                   &stride, &iva) :
         wc3c_vertex_layout(wildcat_cs_texcoords(cs), cs->rgba_vertices,
                            &stride, &iva)))
      return WILDCAT_CS_MAX_WORDS;

   return 3 + n_vertices * stride;
}

/*
 * ABI 1.72: the envelope the kernel accepts a packed triangle list in, and the
 * one the vendor emits it in -- its GL_UNSIGNED_BYTE array paths feed the
 * ordinary triangle routines: unlit, no texgen, user clip, n-gon or
 * multisampling, at most one unit with a 2D target, both faces filled.
 */
bool
wildcat_cs_packed_ok(const struct wildcat_cs *cs)
{
   uint32_t texcoords = wildcat_cs_texcoords(cs);

   return cs->packed_vertex_level &&
          cs->primitive_raster.primitive == WC3C_PRIMITIVE_TRIANGLES &&
          wildcat_cs_units(cs) <= 1u && !cs->normals &&
          !cs->lighting.enabled && !cs->texgen.enabled && !cs->ngon &&
          !cs->prim_class &&
          !cs->clip.enabled &&
          !(cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)) &&
          cs->cull.polygon_front == WC3C_POLYGON_FILL &&
          cs->cull.polygon_back == WC3C_POLYGON_FILL &&
          (texcoords == 0 || texcoords == 2) &&
          (!cs->texture.enabled || cs->texture.target == WC3C_TEX_TARGET_2D);
}

bool
wildcat_cs_room_for(const struct wildcat_cs *cs, uint32_t n_vertices)
{
   uint32_t need =
      wildcat_cs_prim_words(cs, n_vertices) + 7 /* flush trailer */;

   if (cs->stream.failed)
      return false;
   if (cs->stream.entry_count + WC3C_TRAILER_ENTRIES >=
       cs->stream.entry_capacity)
      return false;
   return cs->stream.count + need <= cs->stream.capacity;
}

uint32_t *
wildcat_cs_primitive_payload(struct wildcat_cs *cs, uint32_t n_vertices)
{
   if (!wildcat_cs_room_for(cs, n_vertices))
      return NULL;

   /*
    * The per-attribute stream cannot be packed in place -- a command word sits
    * before every attribute -- so it stages instead and the emitter copies.  See
    * struct wildcat_cs's attr_scratch.  The layout the caller writes is the same
    * either way, which is what lets one packer feed both.
    */
   if (wildcat_cs_units(cs) == 2u) {
      uint32_t floats, iva;

      if (!wc3c_vertex_layout(4u, cs->rgba_vertices, &floats, &iva) ||
          (size_t)n_vertices * (floats + (cs->normals ? 3u : 0u)) >
             ARRAY_SIZE(cs->attr_scratch))
         return NULL;
      return (uint32_t *)(void *)cs->attr_scratch;
   }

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

   /*
    * Two units take the per-attribute stream, which is the ONLY one that carries
    * two coordinate sets: the packed four-component code is a single projective
    * (s,t,r,q) and unit 1 gets nothing from it, measured on hardware
    * (docs/11-textures.md section 11.11).
    * Its execution routine is 0x20 without culling and 0x22 with it, from
    * __TC3VertexFunctionTable[0x84] and [0x8c]; 0x22 also needs the 0xc6 per-face
    * cull function wildcat_cs_begin emits, and neither half culls alone.
    */
   if (wildcat_cs_units(cs) == 2u) {
      uint32_t floats, iva;

      if (!wc3c_vertex_layout(4u, cs->rgba_vertices, &floats, &iva))
         return -1;
      /* ABI 1.91: a texgen draw carries the normal after the colour. */
      if (cs->normals) {
         if (!cs->texgen.enabled || !cs->two_unit_texgen_supported)
            return -1;
         floats += 3u;
      }
      /* ABI 1.90: a filled quad list or strip, under its own header;
       * held to filled faces without clipping or multisampling. */
      if (cs->prim_class &&
          (!cs->two_unit_ngon_supported || cs->clip.enabled ||
           wildcat_cs_strip_fan_class(cs->prim_class) ||
           (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE))))
         return -1;
      /*
       * THE STAGED PAYLOAD IS BYTE-SWAPPED; UNDO THAT BEFORE THE EMITTER READS
       * IT AS FLOATS.
       *
       * wildcat_pack_float writes stream-order (little-endian) words, because
       * the packed emitters only ever memcpy the payload and never load a float
       * from it -- worth a measured 7.8% of a frame.  This emitter is the one
       * that breaks that assumption: it interleaves a command word before every
       * attribute, so it reads each float and re-encodes it, and submit then
       * swaps every word of the entry (the entry is deliberately absent from
       * wildcat_cs_entry_carries_payload).  Handing it pre-swapped bytes put the
       * little-endian encoding where a host-order word belongs and the hardware
       * saw garbage positions: the draw was accepted and drew nothing.
       *
       * wildcat_le32 is its own inverse, so this converts back to host order and
       * is a no-op on a little-endian host.
       *
       * Reversing in place with wildcat_store_le32 rather than the value-based
       * wildcat_le32 is the same operation in one instruction instead of five:
       * the plain load reads the little-endian bytes as a reversed word and the
       * ASI store reverses them back.  It is worth the two lines -- profiling
       * `glnativemultitex bench -c 1` put wildcat_le32's shift-and-mask pair
       * (wildcat_cs.c:27 and :28) at 67% of wildcat_cs_triangles, which is 13%
       * of a two-unit frame spent undoing a byte order this function's own
       * caller had just applied.
       */
      if (vertices == (const float *)(const void *)cs->attr_scratch) {
         uint32_t *w = (uint32_t *)(void *)cs->attr_scratch;

         for (uint32_t i = 0, n = n_vertices * floats; i < n; i++)
            wildcat_store_le32(&w[i], w[i]);
      }
      wc3c_emit_attr_class_n(&cs->stream, vertices, n_vertices,
                           cs->rgba_vertices,
                           cs->clip.enabled ?
                           WC3C_EXEC_FUNCTION_CLIP :
                           cs->msaa_active &&
                           (cs->msctrl & WC3C_MSAA_ENABLE) ?
                           cs->stream_execute_function :
                           (cs->cull.enabled &&
                            cs->two_unit_cull_supported ?
                            WC3C_EXEC_FUNCTION_CULL_STR :
                            WC3C_EXEC_FUNCTION_STR),
                           cs->prim_class == WC3C_CMD_PRIM_QUADS ?
                           WC3C_CMD_PRIM_QUADS_ATTR :
                           cs->prim_class == WC3C_CMD_PRIM_QUAD_STRIP ?
                           WC3C_CMD_PRIM_QUAD_STRIP_ATTR :
                           WC3C_CMD_PRIM_TRIANGLES_ATTR,
                           cs->normals);
      return cs->stream.failed ? -1 : 0;
   }

   /*
    * ABI 1.44: a lit draw's vertices carry the normal and run the lit rows
    * of the table -- 0x12 / 0x13, 0x18 / 0x1d under culling; the textured
    * row also serves a fogged untextured draw (ABI 1.74, the "texture OR
    * fog" mask bit).  Clipping and multisampling were refused at begin, so
    * no other selector applies.
    */
   if (cs->lighting.enabled) {
      struct wc3c_cull_state ec = cs->cull;
      uint32_t exec, floats, iva;

      ec.enabled |= cs->lighting.two_sided;
      /* texgen beside lighting sets mask bit 0x80 too: the complex
       * routine, one light or many */
      exec = wildcat_cs_complex_form(cs) || cs->texgen.enabled ?
             ((cs->cull.enabled || cs->lighting.two_sided) ? 0x22u : 0x20u) :
             wc3c_lit_exec_function(&ec, cs->texture.enabled ||
                                         cs->fog_active);
      /* ABI 1.84: a lit filled quad list or strip -- the same routine and
       * normal-carrying layout under the class's own begin header. */
      if (cs->prim_class) {
         if (!cs->lit_ngon_supported ||
             wildcat_cs_strip_fan_class(cs->prim_class) ||
             !wc3c_vertex_layout_normal(wildcat_cs_texcoords(cs),
                                        cs->rgba_vertices, &floats, &iva))
            return -1;
         if (cs->prim_class == WC3C_CMD_PRIM_QUADS)
            wc3c_emit_quads_iva(&cs->stream, vertices, n_vertices, floats,
                                iva, exec);
         else
            wc3c_emit_quad_strip_iva(&cs->stream, vertices, n_vertices,
                                     floats, iva, exec);
         return cs->stream.failed ? -1 : 0;
      }
      wc3c_emit_triangles_layout_normal(&cs->stream, vertices, n_vertices,
                                        wildcat_cs_texcoords(cs),
                                        cs->rgba_vertices, exec);
      return cs->stream.failed ? -1 : 0;
   }

   /*
    * ABI 1.51: a native n-gon -- one primitive of the class, the vendor's
    * begin header, the whole payload in draw order.  Quads and quad strips
    * take the ordinary routine the cull/polygon-mode state selects; the
    * non-FILL polygon takes 0x25 (begin already made it the table image).
    */
   if (cs->ngon) {
      uint32_t floats, iva, exec;

      if (!wc3c_vertex_layout(wildcat_cs_texcoords(cs), cs->rgba_vertices,
                              &floats, &iva))
         return -1;
      exec = cs->ngon == WC3C_CMD_PRIM_POLYGON ? 0x25u :
             wc3c_target_exec_function(&cs->cull,
                                       cs->texture.enabled || cs->fog_active,
                                       cs->texture.target);
      switch (cs->ngon) {
      case WC3C_CMD_PRIM_QUADS:
         wc3c_emit_quads_iva(&cs->stream, vertices, n_vertices, floats,
                             iva, exec);
         break;
      case WC3C_CMD_PRIM_QUAD_STRIP:
         wc3c_emit_quad_strip_iva(&cs->stream, vertices, n_vertices, floats,
                                  iva, exec);
         break;
      default:
         wc3c_emit_polygon_iva(&cs->stream, vertices, n_vertices, floats,
                               iva, exec);
         break;
      }
      return cs->stream.failed ? -1 : 0;
   }

   /*
    * A filled native quad list or quad strip: the plain layout under the
    * class's own begin header (__TCBeginHeaders@00233a1c) and the very
    * routine a triangle list of this state runs.  The layer above sets the
    * class only where the triangles would take the plain path below: no
    * clip or multisample routine, unlit, no texgen, at most one 2D unit.
    * A texgen quad (ABI 1.85) is the texgen branch's, below.
    */
   if (cs->prim_class && !cs->texgen.enabled) {
      const bool msaa_on = cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE);
      uint32_t floats, iva, exec;

      /* ABI 1.87: under multisampling the msaa routine begin chose;
       * ABI 1.88: clipped, routine 0x24. */
      if ((cs->clip.enabled && !cs->clip_ngon_supported) ||
          cs->texgen.enabled ||
          (msaa_on && !cs->msaa_ngon_supported) ||
          /* ABI 1.108: the strip/fan envelope has no clip or msaa
           * routine and no 3D/cube target */
          (wildcat_cs_strip_fan_class(cs->prim_class) &&
           (!cs->strip_fan_supported || cs->clip.enabled || msaa_on ||
            (cs->texture.enabled &&
             cs->texture.target != WC3C_TEX_TARGET_2D))) ||
          !wc3c_vertex_layout(wildcat_cs_texcoords(cs), cs->rgba_vertices,
                              &floats, &iva))
         return -1;
      exec = cs->clip.enabled ? WC3C_EXEC_FUNCTION_CLIP :
             msaa_on ? cs->stream_execute_function :
             wc3c_target_exec_function(&cs->cull,
                                       cs->texture.enabled || cs->fog_active,
                                       cs->texture.target);
      switch (cs->prim_class) {
      case WC3C_CMD_PRIM_QUADS:
         wc3c_emit_quads_iva(&cs->stream, vertices, n_vertices, floats, iva,
                             exec);
         break;
      case WC3C_CMD_PRIM_TRIANGLE_STRIP:
         wc3c_emit_triangle_strip_iva(&cs->stream, vertices, n_vertices,
                                      floats, iva, exec);
         break;
      case WC3C_CMD_PRIM_TRIANGLE_FAN:
         wc3c_emit_triangle_fan_iva(&cs->stream, vertices, n_vertices,
                                    floats, iva, exec);
         break;
      default:
         wc3c_emit_quad_strip_iva(&cs->stream, vertices, n_vertices, floats,
                                  iva, exec);
         break;
      }
      return cs->stream.failed ? -1 : 0;
   }

   /*
    * ABI 1.50: a texgen draw's vertices carry the normal in the STR3 layout
    * and run the complex routine -- 0x20, or 0x22 under culling (begin
    * emitted the register-122 discard pair; 0x22 culls only through it).
    */
   if (cs->texgen.enabled) {
      /* ABI 1.82: under multisampling, the msaa routine begin chose (0x21);
       * ABI 1.83: clipped, routine 0x24. */
      const uint32_t exec = cs->clip.enabled ? WC3C_EXEC_FUNCTION_CLIP :
                            cs->msaa_active &&
                            (cs->msctrl & WC3C_MSAA_ENABLE) ?
                            cs->stream_execute_function :
                            cs->cull.enabled ? 0x22u : 0x20u;
      uint32_t floats, iva;

      /* ABI 1.85: a texgen filled quad list or strip -- the same routine
       * and layout under the class's own begin header. */
      if (cs->prim_class) {
         if (!cs->texgen_ngon_supported ||
             wildcat_cs_strip_fan_class(cs->prim_class) ||
             (cs->clip.enabled && !cs->clip_ngon_supported) ||
             (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE) &&
              !cs->msaa_ngon_supported) ||
             !wc3c_vertex_layout_normal(wildcat_cs_texcoords(cs),
                                        cs->rgba_vertices, &floats, &iva))
            return -1;
         if (cs->prim_class == WC3C_CMD_PRIM_QUADS)
            wc3c_emit_quads_iva(&cs->stream, vertices, n_vertices, floats,
                                iva, exec);
         else
            wc3c_emit_quad_strip_iva(&cs->stream, vertices, n_vertices,
                                     floats, iva, exec);
         return cs->stream.failed ? -1 : 0;
      }
      wc3c_emit_triangles_layout_normal(&cs->stream, vertices, n_vertices,
                                        wildcat_cs_texcoords(cs),
                                        cs->rgba_vertices, exec);
      return cs->stream.failed ? -1 : 0;
   }

   /*
    * ABI 1.72: a packed triangle list.  wildcat_cs_packed_ok() kept it inside
    * the kernel's envelope -- no clip or multisample routine, so the cull
    * class alone picks 0x10, 0x1a or 0x1b.
    */
   if (cs->packed) {
      uint32_t words, iva;

      if (!wildcat_cs_packed_ok(cs) ||
          !wildcat_cs_packed_layout(cs, &words, &iva))
         return -1;
      wc3c_emit_triangles_iva(&cs->stream, vertices, n_vertices, words, iva,
                              wc3c_target_exec_function(&cs->cull,
                                                        cs->texture.enabled ||
                                                        cs->fog_active,
                                                        cs->texture.target));
      return cs->stream.failed ? -1 : 0;
   }

   /* The cull and target class pick the execution function as well as the
    * three cull packets.  Ordinary/2D masks select 0x10, 0x1a or 0x1b;
    * native STR masks 0x84/0x8c select 0x20/0x22. */
   wc3c_emit_triangles_layout(&cs->stream, vertices, n_vertices,
                              wildcat_cs_texcoords(cs), cs->rgba_vertices,
                              cs->clip.enabled ? WC3C_EXEC_FUNCTION_CLIP :
                              cs->msaa_active &&
                              (cs->msctrl & WC3C_MSAA_ENABLE) ?
                              cs->stream_execute_function :
                              wc3c_target_exec_function(&cs->cull,
                                                        cs->texture.enabled ||
                                                        cs->fog_active,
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
      if (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE))
         wc3c_emit_points_layout_exec(&cs->stream, vertices, n_vertices,
                                      wildcat_cs_texcoords(cs),
                                      cs->rgba_vertices,
                                      cs->stream_execute_function);
      else
         wc3c_emit_points_layout(&cs->stream, vertices, n_vertices,
                                 wildcat_cs_texcoords(cs), cs->rgba_vertices,
                                 &cs->primitive_raster);
      break;
   case WC3C_PRIMITIVE_LINES:
      /* ABI 1.109: a line strip or loop under its own begin header, with
       * the lines' routine; single-sampled only (the kernel's envelope). */
      if (wildcat_cs_line_strip_class(cs->prim_class)) {
         if (!cs->line_strip_loop_supported ||
             (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE)))
            return -1;
         wc3c_emit_line_strip_layout_exec(
            &cs->stream, vertices, n_vertices, wildcat_cs_texcoords(cs),
            cs->rgba_vertices, cs->prim_class == WC3C_CMD_PRIM_LINE_LOOP,
            wildcat_cs_texcoords(cs) == 3 ? WC3C_EXEC_FUNCTION_STR :
                                            WC3C_EXEC_FUNCTION);
      } else if (cs->msaa_active && (cs->msctrl & WC3C_MSAA_ENABLE))
         wc3c_emit_lines_layout_exec(&cs->stream, vertices, n_vertices,
                                     wildcat_cs_texcoords(cs),
                                     cs->rgba_vertices,
                                     cs->stream_execute_function);
      else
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
   int ret;

   if (!payload) {
      cs->packed = 0;
      return -1;
   }
   ret = wildcat_cs_primitives(cs, (const float *)(const void *)payload,
                               n_vertices);
   /* ABI 1.72: a packed layout covers the one primitive it was packed for. */
   cs->packed = 0;
   /*
    * The stream is "open" from the first COMMITTED primitive, not from the
    * state block: a draw that emits a block and then declines still leaves the
    * stream resettable, which is what the pre-batching reset used to give.
    */
   if (!ret && cs->batching)
      cs->stream_open = true;
   return ret;
}

bool
wildcat_cs_room_for_polygon_edge(const struct wildcat_cs *cs,
                                 uint32_t n_vertices)
{
   uint32_t need = wc3c_polygon_edge_words(n_vertices, cs->rgba_vertices) +
                   7 /* flush trailer */;

   if (cs->stream.failed)
      return false;
   if (cs->stream.entry_count + WC3C_TRAILER_ENTRIES >=
       cs->stream.entry_capacity)
      return false;
   return cs->stream.count + need <= cs->stream.capacity;
}

/*
 * ABI 1.110.  The state is the native n-gon's: wildcat_cs_begin admitted the
 * polygon class (a non-FILL face, untextured, unlit, unfogged, no texgen,
 * clipping or multisampling) and made routine 0x25 the table image, which is
 * also everything the kernel holds this class to.  The entry is per-attribute,
 * so it stays out of wildcat_cs_entry_carries_payload: the emitter writes
 * host-order words and submit swaps all of them.
 */
int
wildcat_cs_polygon_edge(struct wildcat_cs *cs, const float *vertices,
                        const uint8_t *flags, uint32_t n_vertices)
{
   if (!cs->polygon_edge_supported || cs->ngon != WC3C_CMD_PRIM_POLYGON ||
       !wildcat_cs_room_for_polygon_edge(cs, n_vertices))
      return -1;
   wc3c_emit_polygon_edge(&cs->stream, vertices, flags, n_vertices,
                          cs->rgba_vertices);
   if (cs->stream.failed)
      return -1;
   if (cs->batching)
      cs->stream_open = true;
   return 0;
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
   /*
    * "Host order" is true of the COMMAND words and misleading about the rest:
    * wildcat_pack_float already wrote the primitive payload as little-endian
    * words (see wildcat_cs_entry_carries_payload and the submit path), so on a
    * big-endian host a payload word prints byte-reversed.  Saying which host
    * produced the dump is what lets check_mesa_draw_stream.py decode those
    * floats on either one -- and what makes "the packer left the payload
    * little-endian" a thing a dump can be checked for at all.
    */
   printf("wildcat: DRAW stream %u words, %u entries (host order, host %s; "
          "primitive payload words are little-endian)\n",
          cs->stream.count, cs->stream.entry_count,
          UTIL_ARCH_BIG_ENDIAN ? "big-endian" : "little-endian");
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

/*
 * Entry types whose range is <header><begin><payload...><terminator>, i.e. the
 * ones whose middle the packer has already written in little-endian order.
 */
static bool
wildcat_cs_entry_carries_payload(uint32_t type)
{
   return type == WC3C_CMD_PRIM_TRIANGLES ||
          type == WC3C_CMD_PRIM_POINTS ||
          type == WC3C_CMD_PRIM_LINES ||
          /*
           * ABI 1.51.  The n-gon classes have the same shape, and leaving
           * them out cost one hardware round: the submission was accepted
           * (the kernel validates headers, which were swapped correctly)
           * and drew NOTHING, because the payload floats -- already
           * little-endian from wildcat_pack_float -- were swapped a second
           * time into garbage positions.  Exactly the failure the
           * per-attribute emitter's comment above describes.
           */
          type == WC3C_CMD_PRIM_QUADS ||
          type == WC3C_CMD_PRIM_QUAD_STRIP ||
          type == WC3C_CMD_PRIM_POLYGON ||
          /* ABI 1.108: the same shape again */
          type == WC3C_CMD_PRIM_TRIANGLE_STRIP ||
          type == WC3C_CMD_PRIM_TRIANGLE_FAN ||
          /* ABI 1.109: and for line strips and loops */
          type == WC3C_CMD_PRIM_LINE_STRIP ||
          type == WC3C_CMD_PRIM_LINE_LOOP;
}

/*
 * The entries must tile the stream exactly -- the kernel validator enforces it
 * (`validation.cursor != words` is -EINVAL) and the emitter builds it that way.
 * Checking here is what lets the copy below trust an entry's bounds, and what
 * keeps a malformed stream from leaving unwritten bytes in the command buffer.
 */
static bool
wildcat_cs_entries_tile(const struct wildcat_cs *cs)
{
   uint32_t cursor = 0;

   for (uint32_t e = 0; e < cs->stream.entry_count; e++) {
      if (cs->entries[e].offset_words != cursor)
         return false;
      cursor += cs->entries[e].words;
   }
   return cursor == cs->stream.count;
}

/* Payload words already have their wire byte order.  Only framing and state
 * words need conversion; dst may be the original stream once it is consumed.
 * Applying this in place twice restores the host-order framing on an error. */
static inline void
wildcat_cs_encode_words(uint32_t *dst, const uint32_t *src, uint32_t n)
{
   /* Advance pointers instead of rebuilding two 32-bit indexed addresses per
    * word. Four independent loads also shorten the store dependency chain on
    * SPARC; dst is either src itself or the disjoint command arena. */
   while (n >= 4) {
      const uint32_t a = src[0], b = src[1], c = src[2], d = src[3];

      wildcat_store_le32(dst, a);
      wildcat_store_le32(dst + 1, b);
      wildcat_store_le32(dst + 2, c);
      wildcat_store_le32(dst + 3, d);
      src += 4;
      dst += 4;
      n -= 4;
   }
   while (n--)
      wildcat_store_le32(dst++, *src++);
}

static void
wildcat_cs_encode(struct wildcat_cs *cs, uint32_t *dst)
{
   if (wildcat_cs_entries_tile(cs)) {
      for (uint32_t e = 0; e < cs->stream.entry_count; e++) {
         const struct wc3c_entry *ent = &cs->entries[e];
         uint32_t off = ent->offset_words, n = ent->words;
         const uint32_t *src = cs->words + off;
         uint32_t *out = dst + off;

         if (wildcat_cs_entry_carries_payload(ent->type) && n > 3) {
            wildcat_store_le32(out, src[0]);
            wildcat_store_le32(out + 1, src[1]);
            if (dst != cs->words)
               memcpy(out + 2, src + 2, (size_t)(n - 3) * sizeof(uint32_t));
            wildcat_store_le32(out + n - 1, src[n - 1]);
         } else {
            wildcat_cs_encode_words(out, src, n);
         }
      }
   } else {
      /* Preserve the old malformed-stream behavior: the kernel diagnoses
       * the invalid entry table against a fully initialized command copy. */
      wildcat_cs_encode_words(dst, cs->words, cs->stream.count);
   }
}

/*
 * A render-finished boundary has passed, so every queued DRAW's source has
 * certainly been consumed: drop the whole fence FIFO instead of asking the
 * kernel about each span again on the next lap.
 */
static void
wildcat_cs_retire_bos(struct wildcat_cs *cs)
{
   cs->fence_count = 0;
}

/*
 * Reserve `n` words of the circular arena and return their word offset, having
 * waited for whatever the DMA still owes on the bytes being reused.
 *
 * The fence FIFO is in monotonic order, so a span whose end lies at or before
 * `limit` -- the oldest position this reservation will overwrite -- is entirely
 * inside the region being reused and has to have retired.  Sequences are
 * monotonic too, so waiting for the LAST such span covers every earlier one and
 * this costs at most a single WAIT ioctl, which normally returns immediately.
 */
static bool
wildcat_cs_reserve(struct wildcat_cs *cs, uint32_t n, uint32_t *out_offset)
{
   uint64_t pos = cs->cmd_written;
   uint32_t off = (uint32_t)(pos % cs->bo_words);
   uint64_t limit, wait_seq = 0;

   if (n > cs->bo_words)
      return false;
   /* A span may not straddle the end of the arena: skip the tail. */
   if (off + n > cs->bo_words) {
      pos += cs->bo_words - off;
      off = 0;
   }
   limit = pos + n > cs->bo_words ? pos + n - cs->bo_words : 0;

   while (cs->fence_count) {
      unsigned tail = (cs->fence_head + WILDCAT_CS_FENCES - cs->fence_count) %
                      WILDCAT_CS_FENCES;

      if (cs->fence[tail].end > limit)
         break;
      wait_seq = cs->fence[tail].seq;
      cs->fence_count--;
   }
   /* The FIFO is finite as well as the arena; if it is full, the oldest span
    * has to retire whether or not its bytes are being reused. */
   if (!wait_seq && cs->fence_count == WILDCAT_CS_FENCES) {
      unsigned tail = cs->fence_head;

      wait_seq = cs->fence[tail].seq;
      cs->fence_count--;
   }
   if (wait_seq) {
      cs->bo_stalls++;
      if (wildcat_cs_wait(cs, wait_seq, false)) {
         mesa_logw("wildcat: WAIT to reuse command arena failed: %s\n",
                   strerror(errno));
         return false;
      }
   }

   cs->cmd_written = pos + n;
   *out_offset = off;
   return true;
}

static void
wildcat_cs_fence_push(struct wildcat_cs *cs, uint64_t seq)
{
   cs->fence[cs->fence_head].end = cs->cmd_written;
   cs->fence[cs->fence_head].seq = seq;
   cs->fence_head = (cs->fence_head + 1u) % WILDCAT_CS_FENCES;
   if (cs->fence_count < WILDCAT_CS_FENCES)
      cs->fence_count++;
}

int
wildcat_cs_submit(struct wildcat_cs *cs)
{
   struct drm_wildcat_submit submit = {0};
   struct drm_wildcat_cmd_entry *entries = cs->submit_entries;
   int64_t submit_t0 = os_time_get_nano();
   uint32_t offset = 0;
   uint32_t *dst;
   bool inplace;
   int ret;

   /* Whatever happens below, this stream has been consumed: the next
    * wildcat_cs_begin starts a fresh submission rather than appending to a
    * batch that has already been sent (or has just failed). */
   if (cs->stream_open) {
      cs->stream_open = false;
      if (cs->batch_draws > cs->batch_draws_max)
         cs->batch_draws_max = cs->batch_draws;
   }
   cs->batch_draws = 0;

   wc3c_emit_flush_trailer(&cs->stream);
   if (cs->stream.failed) {
      mesa_logw("wildcat: local DRAW stream construction failed "
                "(%u/%u words, %u/%u entries)\n",
                cs->stream.count, cs->stream.capacity, cs->stream.entry_count,
                cs->stream.entry_capacity);
      return -1;
   }
   if (!cs->stream.entry_count) {
      /*
       * Nothing was built since the last submit, which is not a failure.  The
       * swap path finishes twice -- once for the frame's draws, and again
       * while staging the colour target for sampling -- and the second call
       * finds the stream already consumed.  Returning -1 for it failed
       * wildcat_cs_finish(), which the staging read took for a readback
       * failure and answered by keeping the whole frame in softpipe.
       *
       * stream_open was cleared above, so the next wildcat_cs_begin() resets
       * the buffer and discards the trailer just emitted into it.
       */
      return 0;
   }
   if (!cs->stream.count)
      return -1;

   if (wildcat_cs_dump_enabled())
      wildcat_cs_dump(cs);
   if (wildcat_cs_submit_disabled())
      return 0;

   /* Preserve the accepted reservation/wait cadence.  The in-place path
    * removes only the copy, independently of arena back-pressure. */
   if (!wildcat_cs_ensure_bo(cs) || cs->stream.count > cs->bo_words)
      return -1;
   if (!wildcat_cs_reserve(cs, cs->stream.count, &offset))
      return -1;

   inplace = wildcat_cs_inplace();
   if (inplace) {
      /* No engine reference survives this ioctl: the kernel validates its
       * own copy and copies that into its DMA ring.  The next begin resets
       * this consumed stream, so its large packed payload need not move. */
      dst = cs->words;
   } else {
      dst = (uint32_t *)cs->bo_map + offset;
   }
   wildcat_cs_encode(cs, dst);

   for (uint32_t i = 0; i < cs->stream.entry_count; i++) {
      entries[i].type = cs->entries[i].type;
      entries[i].offset_words = cs->entries[i].offset_words;
      entries[i].words = cs->entries[i].words;
      entries[i].flags = cs->entries[i].flags;
   }

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_DRAW;
   submit.command_words = cs->stream.count;
   submit.num_entries = cs->stream.entry_count;
   submit.entries = (uint64_t)(uintptr_t)entries;
   /*
    * `dst` is where we just packed the stream.  The kernel copies the words from
    * there, so its read hits the very D-cache lines these stores went to; when
    * it read its own mapping of the same pages instead, that was a different
    * cache colour on sparc64 and intermittently stale.
    */
   submit.commands = (uint64_t)(uintptr_t)dst;

   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   if (ret) {
      if (inplace)
         wildcat_cs_encode(cs, cs->words);
      mesa_logw("wildcat: SUBMIT/DRAW failed: %s\n", strerror(errno));
      /*
       * EBUSY means this file may not write the destination it is pointed at,
       * and the usual reason is that the binding beneath us is gone: the
       * kernel drops every explicit target on a modeset, deliberately, because
       * a re-plan moves the reservation a bound target's base came from.
       *
       * Nothing tells the client that happened, and the cached binding below
       * made it unrecoverable: wildcat_cs_set_target() returns success without
       * an ioctl when the size already matches, so the next frame re-used a
       * binding the kernel no longer had and every draw was refused again.
       * Observed as a game that went exclusive-fullscreen under B.QS -- which
       * changes the mode to give it a real 640x480 screen -- and then drew
       * nothing at all while the compositor copied a target no one had written.
       *
       * So forget the binding and let the next framebuffer bind re-establish
       * it.  Costs one frame at a modeset, which is a frame nobody sees.
       */
      if (errno == EBUSY && cs->offscreen_target) {
         cs->offscreen_target = false;
         cs->target_copied = 0;
         cs->render_target_rebind = true;
      }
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
   cs->submit_count++;
   wildcat_cs_fence_push(cs, submit.out_sequence);

   /*
    * Render completion still belongs to FINISH, SWAP and CPU access.  The
    * arena-reuse fences retain the accepted back-pressure in both modes;
    * the in-place source is consumed by the kernel before the ioctl returns.
    */
   cs->submit_ns += os_time_get_nano() - submit_t0;
   return 0;
}

int
wildcat_cs_finish(struct wildcat_cs *cs)
{
   struct drm_wildcat_submit submit = {0};
   int ret;

   if (wildcat_cs_flush(cs))
      return -1;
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
   else
      wildcat_cs_retire_bos(cs);
   return ret;
}

static uint32_t
wildcat_cs_msaa_base(unsigned samples)
{
   if (samples == 16)
      return WC3C_MSAA_MODE_16X_DISABLED;
   if (samples == 8)
      return WC3C_MSAA_MODE_8X_DISABLED;
   return WC3C_MSAA_MODE_DISABLED;
}

int
wildcat_cs_set_msaa_control(struct wildcat_cs *cs, uint32_t msctrl)
{
   const uint32_t variable = WC3C_MSAA_ENABLE |
      WC3C_MSAA_COVERAGE_ENABLE | WC3C_MSAA_COVERAGE_INVERT |
      WC3C_MSAA_ALPHA_TO_COVERAGE | WC3C_MSAA_ALPHA_TO_ONE |
      WC3C_MSAA_COVERAGE_MASK;

   uint32_t base = wildcat_cs_msaa_base(cs->msaa_samples);

   if ((msctrl & ~variable) != base) {
      errno = EINVAL;
      return -1;
   }
   cs->msctrl = msctrl;
   return 0;
}

int
wildcat_cs_set_msaa(struct wildcat_cs *cs, unsigned samples)
{
   struct drm_wildcat_msaa request = {0};
   bool enable = samples != 0;
   int ret;

   if (cs->msaa_active == enable &&
       (!enable || cs->msaa_samples == samples))
      return 0;
   if (!cs->msaa_supported ||
       (enable && samples != 4 && samples != 8 && samples != 16) ||
       (samples == 8 && !cs->msaa8_supported) ||
       (samples == 16 && !cs->msaa16_supported) ||
       (enable && cs->msaa_active)) {
      errno = EOPNOTSUPP;
      return -1;
   }
   /* The bounded hardware lifetime resolves into the hidden display image.
    * It is neither a general multisample resource nor an offscreen target. */
   if (enable && (!cs->double_buffered || cs->offscreen_target)) {
      errno = EINVAL;
      return -1;
   }
   /* Store/link/resolver ownership changes only at a render-finished boundary. */
   if (wildcat_cs_finish(cs))
      return -1;

   if (wildcat_cs_submit_disabled()) {
      cs->msaa_active = enable;
      cs->msaa_samples = samples;
      cs->msctrl = wildcat_cs_msaa_base(samples);
      cs->stream_execute_function = WC3C_EXEC_FUNCTION;
      return 0;
   }

   request.size = sizeof(request);
   request.samples = samples;
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_MSAA, &request);
   if (ret) {
      if (enable && !cs->warned_msaa) {
         cs->warned_msaa = true;
         mesa_logw("wildcat: native %ux MSAA unavailable (%s)\n",
                   samples,
                   strerror(errno));
      } else if (!enable) {
         mesa_logw("wildcat: native MSAA release failed: %s\n",
                   strerror(errno));
      }
      return ret;
   }

   cs->msaa_active = enable;
   cs->msaa_samples = samples;
   cs->msctrl = wildcat_cs_msaa_base(samples);
   cs->stream_execute_function = WC3C_EXEC_FUNCTION;
   return 0;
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
/*
 * ABI 1.120: remember the kernel's modeset counter.  A change means the CRTC
 * mode was replaced since this client last asked, so any scanout size it
 * cached describes a mode that is gone.  The first answer is only the
 * baseline, and a kernel without the counter always answers 0.
 */
static void
wildcat_cs_note_mode_serial(struct wildcat_cs *cs, uint32_t serial)
{
   if (serial && cs->mode_serial && serial != cs->mode_serial)
      cs->mode_changed = true;
   if (serial)
      cs->mode_serial = serial;
}

void
wildcat_cs_x11_check_mode(struct wildcat_cs *cs)
{
   struct drm_wildcat_x11 req = {
      .size = sizeof(req), .op = DRM_WILDCAT_X11_QUERY,
   };

   if (!cs->x11_client)
      return;
   if (!drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_X11, &req))
      wildcat_cs_note_mode_serial(cs, req.mode_serial);
}

void
wildcat_cs_x11_update(struct wildcat_cs *cs)
{
   struct drm_wildcat_x11 req = {
      .size = sizeof(req), .op = DRM_WILDCAT_X11_QUERY,
   };

   if (!cs->x11_client)
      return;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_X11, &req))
      req.flags = 0;
   else
      wildcat_cs_note_mode_serial(cs, req.mode_serial);
   cs->x11_granted = req.flags & DRM_WILDCAT_X11_GRANTED;
   cs->x11_suspended = req.flags & DRM_WILDCAT_X11_SUSPENDED;
   if (cs->double_buffered && !(req.flags & DRM_WILDCAT_X11_EXCLUSIVE)) {
      /* The server has already retired the old routing. Never keep using
       * a userspace ownership cache after its master revoked permission. */
      cs->double_buffered = false;
      cs->msaa_active = false;
      cs->msaa_samples = 0;
      simple_mtx_lock(&cs->hidden_lease->mutex);
      cs->hidden_lease->exclusive = false;
      simple_mtx_unlock(&cs->hidden_lease->mutex);
   }
}

int
wildcat_cs_set_double_buffer(struct wildcat_cs *cs, bool enable)
{
   struct drm_wildcat_submit submit = {0};
   int ret;

   if (enable && cs->x11_client && !cs->x11_granted) {
      errno = EACCES;
      return -1;
   }
   if (cs->hidden_draw) {
      if (wildcat_cs_set_hidden_draw(cs, false))
         return -1;
   }
   if (!cs->double_buffer_supported)
      return 0;
   if (cs->double_buffered == enable)
      return 0;
   if (!enable && cs->msaa_active && wildcat_cs_set_msaa(cs, 0))
      return -1;
   if (wildcat_cs_submit_disabled())
      return 0;
   /* It moves the draw image, so nothing may still be queued for the old one. */
   if (wildcat_cs_flush(cs))
      return -1;

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_DOUBLE_BUFFER;
   submit.flags = enable ? DRM_WILDCAT_DOUBLE_BUFFER_ENABLE : 0;
   /* A different context sharing this drm_file may still need IMAGE1 for
    * windowed draws.  It cannot coexist with this context becoming the
    * exclusive fullscreen owner on the same file. */
   simple_mtx_lock(&cs->hidden_lease->mutex);
   if (enable && cs->hidden_lease->refs) {
      simple_mtx_unlock(&cs->hidden_lease->mutex);
      errno = EBUSY;
      return -1;
   }
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   if (!ret)
      cs->hidden_lease->exclusive = enable;
   simple_mtx_unlock(&cs->hidden_lease->mutex);
   if (ret) {
      /* Say it once: a kernel that cannot do this is not an error, and a
       * per-frame warning would bury everything else. */
      if (!cs->warned_double_buffer) {
         cs->warned_double_buffer = true;
         mesa_logw("wildcat: double buffering unavailable (%s); rendering "
                   "single-buffered\n", strerror(errno));
      }
      if (errno == EOPNOTSUPP || errno == ENOTTY)
         cs->double_buffer_supported = false;
      return ret;
   }
   cs->double_buffered = enable;
   cs->hidden_draw = false;
   return 0;
}

int
wildcat_cs_set_hidden_draw(struct wildcat_cs *cs, bool enable)
{
   struct drm_wildcat_submit submit = {0};
   struct wildcat_hidden_lease *lease = cs->hidden_lease;
   int ret;

   if (enable && cs->x11_suspended) {
      errno = EACCES;
      return -1;
   }
   if (cs->hidden_draw == enable)
      return 0;
   if (enable && !cs->hidden_draw_supported) {
      errno = EOPNOTSUPP;
      return -1;
   }
   if (!enable) {
      if (wildcat_cs_flush(cs))
         return -1;
      simple_mtx_lock(&lease->mutex);
      if (lease->refs > 1) {
         lease->refs--;
         cs->hidden_draw = false;
         simple_mtx_unlock(&lease->mutex);
         return 0;
      }
      submit.size = sizeof(submit);
      submit.op = DRM_WILDCAT_SUBMIT_DOUBLE_BUFFER;
      ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
      if (!ret) {
         lease->refs = 0;
         lease->contended = false;
         cs->hidden_draw = false;
      }
      simple_mtx_unlock(&lease->mutex);
      return ret;
   }
   /* The exclusive form owns the display; a fullscreen client keeps it. */
   if (cs->double_buffered || cs->msaa_active) {
      errno = EBUSY;
      return -1;
   }
   if (wildcat_cs_submit_disabled()) {
      errno = EOPNOTSUPP;
      return -1;
   }
   /* It moves the draw image, so nothing may still be queued for the old one. */
   if (wildcat_cs_flush(cs))
      return -1;

   submit.size = sizeof(submit);
   submit.op = DRM_WILDCAT_SUBMIT_DOUBLE_BUFFER;
   submit.flags = DRM_WILDCAT_DOUBLE_BUFFER_ENABLE |
                  DRM_WILDCAT_DOUBLE_BUFFER_HIDDEN;
   simple_mtx_lock(&lease->mutex);
   if (lease->exclusive) {
      simple_mtx_unlock(&lease->mutex);
      errno = EBUSY;
      return -1;
   }
   if (lease->refs) {
      lease->refs++;
      cs->hidden_draw = true;
      simple_mtx_unlock(&lease->mutex);
      return 0;
   }
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_SUBMIT, &submit);
   if (ret) {
      simple_mtx_unlock(&lease->mutex);
      /* -ENOSPC: the kernel's hidden table is full (a ninth windowed GL
       * client); -EBUSY: an MSAA/accum owner elsewhere.  The caller must
       * divert its rendering to softpipe.  These failures are transient:
       * another file can release the resource at any later frame boundary. */
      /*
       * A window that is not on screen yet cannot take the display from a
       * compositor that holds it: the X server hands it over when the window
       * is mapped, which a client such as Quake III does only after its GL
       * initialisation has already asked (xfwm4 GLX compositing: refused at
       * 7514.82 s, grant revoked 90 ms after the client's next step).  That
       * first frame is drawn in software, invisibly and correctly, and the
       * request is retried every frame.  Only a refusal that survives into a
       * second frame is contention worth reporting.
       */
      if (cs->hidden_refused_frame != cs->frame_count + 1) {
         cs->hidden_refused_frame = cs->frame_count + 1;
         cs->hidden_refused_frames++;
      }
      if (cs->hidden_refused_frames >= 2 && !cs->warned_double_buffer) {
         cs->warned_double_buffer = true;
         mesa_logw("wildcat: hidden-image windowed drawing unavailable (%s); "
                   "rendering this drawable in software until acquisition "
                   "succeeds\n",
                   strerror(errno));
      }
      return ret;
   }
   cs->hidden_refused_frames = 0;
   lease->refs = 1;
   lease->contended = !!(submit.flags & DRM_WILDCAT_DOUBLE_BUFFER_CONTENDED);
   simple_mtx_unlock(&lease->mutex);
   cs->hidden_draw = true;
   cs->double_buffered = false;
   return 0;
}

/*
 * ABI 1.112: which display image this file's draws go to while it is the
 * exclusive double-buffered owner -- the displayed one for GL_FRONT, the
 * drawn one otherwise.  The kernel only records it; the next operation
 * selects it.  Anything batched so far was built for the old image, so it is
 * submitted first.
 */
int
wildcat_cs_set_draw_front(struct wildcat_cs *cs, bool front)
{
   struct drm_wildcat_target target = {0};
   int ret;

   if (!cs->front_image_supported || cs->render_node ||
       cs->draw_front == front)
      return 0;
   if (wildcat_cs_submit_disabled()) {
      cs->draw_front = front;
      return 0;
   }
   if (wildcat_cs_flush(cs))
      return -1;
   target.size = sizeof(target);
   target.op = DRM_WILDCAT_TARGET_DISPLAY_IMAGE;
   target.flags = front ? DRM_WILDCAT_TARGET_FRONT : 0;
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TARGET, &target);
   if (ret) {
      mesa_logw("wildcat: TARGET/DISPLAY_IMAGE %s failed: %s\n",
                front ? "FRONT" : "BACK", strerror(errno));
      return ret;
   }
   cs->draw_front = front;
   return 0;
}

static int wildcat_cs_render_target_select(struct wildcat_cs *cs,
                                          bool offscreen, uint32_t width,
                                          uint32_t height);
static void wildcat_cs_render_target_release(struct wildcat_cs *cs);

int
wildcat_cs_set_target(struct wildcat_cs *cs, bool offscreen,
                      uint32_t width, uint32_t height)
{
   struct drm_wildcat_target target = {0};
   const bool use_object = cs->render_node || cs->render_target_cookie ||
      (offscreen && cs->x11_suspended && cs->x11_private_supported) ||
      (offscreen && wildcat_cs_x11_independent(cs));
   int ret;

   if (!cs->offscreen_target_supported) {
      errno = EOPNOTSUPP;
      return -1;
   }
   if (offscreen && cs->msaa_active && wildcat_cs_set_msaa(cs, 0))
      return -1;
   if (offscreen) {
      if (!width || !height) {
         errno = EINVAL;
         return -1;
      }
      if (cs->offscreen_target && cs->target_width == width &&
          cs->target_height == height &&
          (!use_object || cs->render_target_cookie))
         return 0;
   } else {
      if (width || height) {
         errno = EINVAL;
         return -1;
      }
      if (!cs->offscreen_target)
         return 0;
   }

   if (wildcat_cs_submit_disabled()) {
      cs->offscreen_target = offscreen;
      cs->target_width = offscreen ? width : 0;
      cs->target_height = offscreen ? height : 0;
      cs->render_pending = false;
      return 0;
   }
   /* Before ABI 1.111 the kernel reset the display buffering at every bind,
    * so the file gave it up first.  Since then the bind is a per-file
    * selection and the exclusive owner or hidden holder keeps its images. */
   if (offscreen && !cs->keep_buffering_supported &&
       wildcat_cs_set_double_buffer(cs, false))
      return -1;
   /* The resource switch is an ordering boundary even though the kernel also
    * drains defensively: userspace owns the queued batch and its render fence. */
   if (wildcat_cs_finish(cs))
      return -1;

   if (use_object) {
      ret = wildcat_cs_render_target_select(cs, offscreen, width, height);
      if (ret)
         return ret;
   } else {
      target.size = sizeof(target);
      target.op = offscreen ? DRM_WILDCAT_TARGET_OFFSCREEN :
                              DRM_WILDCAT_TARGET_DISPLAY;
      target.width = offscreen ? width : 0;
      target.height = offscreen ? height : 0;
      ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_TARGET, &target);
      if (ret) {
         mesa_logw("wildcat: TARGET/%s %ux%u failed: %s\n",
                   offscreen ? "OFFSCREEN" : "DISPLAY", width, height,
                   strerror(errno));
         return ret;
      }
   }

   cs->offscreen_target = offscreen;
   cs->target_width = offscreen ? width : 0;
   cs->target_height = offscreen ? height : 0;
   cs->render_pending = false;
   return 0;
}

/*
 * The render-node door to the same explicit colour target.
 *
 * DRM_IOCTL_WILDCAT_RENDER_TARGET is CREATE / BIND / UNBIND / DESTROY over
 * opaque cookies, and the kernel refuses any of them for a cookie this file
 * does not own.  Binding is what makes the ownership gate admit this file's
 * DRAWs, so a bound target is not an optimisation here -- it is the whole
 * permission.
 *
 * One object at a time: a size change destroys and recreates rather than
 * keeping a cache, because at most one target may be bound device-wide and a
 * stale object would hold that slot against every other client.
 */
static int
wildcat_cs_render_target_op(struct wildcat_cs *cs, uint32_t op,
                            uint32_t cookie, uint32_t width, uint32_t height,
                            uint32_t *out_cookie)
{
   struct drm_wildcat_render_target rt = {0};
   int ret;

   rt.size = sizeof(rt);
   rt.op = op;
   if (op == DRM_WILDCAT_RENDER_TARGET_BIND &&
       (cs->independent_render_targets || cs->x11_independent_supported))
      rt.flags = DRM_WILDCAT_RENDER_TARGET_SHARED;
   rt.cookie = cookie;
   rt.width = width;
   rt.height = height;
   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_RENDER_TARGET, &rt);
   if (!ret && out_cookie)
      *out_cookie = rt.cookie;
   return ret;
}

/*
 * ABI 1.60.  Name the bound target with a shared object, so a consumer holding
 * that object's PRIME fd can have the engine copy out of it instead of mapping
 * our pixels.  Harmless when nobody imports it.
 */
int
wildcat_cs_render_target_attach_gem(struct wildcat_cs *cs, uint32_t gem_handle)
{
   struct drm_wildcat_render_target rt = {0};

   if (!cs->texcopy_supported || !cs->render_target_cookie || !gem_handle)
      return -1;

   rt.size = sizeof(rt);
   rt.op = DRM_WILDCAT_RENDER_TARGET_ATTACH_GEM;
   rt.cookie = cs->render_target_cookie;
   rt.gem_handle = gem_handle;
   if (drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_RENDER_TARGET, &rt))
      return -1;
   /* ABI 1.64 reports whether a scanout lease keeps every completed hardware
    * frame independently persistent.  Older kernels returned a cumulative
    * TEXCOPY count, which cannot make the reused private target stable. */
   cs->target_copied = cs->stable_texcopy_supported ? rt.copies : 0;
   return 0;
}

static void
wildcat_cs_render_target_release(struct wildcat_cs *cs)
{
   /* Release invalidates the cached binding even when the replacement CREATE
    * fails.  Otherwise a later framebuffer with the old dimensions returns
    * success from set_target() without owning any kernel target. */
   cs->offscreen_target = false;
   cs->target_width = 0;
   cs->target_height = 0;
   cs->render_target_rebind = false;
   cs->target_copied = 0;
   if (!cs->render_target_cookie)
      return;
   /* Unbind before destroy: the kernel refuses to destroy a bound object, and
    * that refusal is deliberate -- it is what stops a client dropping the
    * target out from under work still queued against it. */
   (void)wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_UNBIND,
                                     cs->render_target_cookie, 0, 0, NULL);
   (void)wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_DESTROY,
                                     cs->render_target_cookie, 0, 0, NULL);
   cs->render_target_cookie = 0;
}

static int
wildcat_cs_render_target_select(struct wildcat_cs *cs, bool offscreen,
                                uint32_t width, uint32_t height)
{
   uint32_t cookie = 0, old_cookie = cs->render_target_cookie;

   if (!offscreen) {
      /* There is no display target for a render node to go back to; dropping
       * the object is the whole of "deselect". */
      wildcat_cs_render_target_release(cs);
      return 0;
   }
   if (cs->render_target_cookie && !cs->render_target_rebind &&
       cs->target_width == width && cs->target_height == height)
      return 0;

   /*
    * The binding went away under us but the object did not: the kernel drops
    * every binding on a modeset and keeps the file's objects.  Bind the one we
    * already have rather than tearing it down and building an identical one.
    *
    * Without this the recovery below was inert -- forgetting the cached target
    * let set_target() run again, and this short-circuit then returned success
    * without issuing a BIND, so the client never regained a destination and
    * quietly stopped submitting at all.
    */
   if (cs->render_target_cookie && cs->render_target_rebind &&
       cs->target_width == width && cs->target_height == height) {
      if (!wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_BIND,
                                       cs->render_target_cookie, 0, 0, NULL)) {
         cs->render_target_rebind = false;
         return 0;
      }
      /* It would not take; fall through and build a fresh one. */
      mesa_logw("wildcat: RENDER_TARGET/BIND %ux%u after invalidation failed: "
                "%s\n", width, height, strerror(errno));
   }
   /*
    * BIND replaces this file's previous binding.  Keep it until the new one
    * succeeds: UNBIND would select the display target between private windows,
    * draining the compositor's work and waiting for its pending presentation.
    * Direct replacement also leaves the old target available if CREATE/BIND
    * fails.  The caller already finished rendering to it before this switch.
    */
   if (wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_CREATE, 0,
                                   width, height, &cookie)) {
      mesa_logw("wildcat: RENDER_TARGET/CREATE %ux%u failed: %s\n",
                width, height, strerror(errno));
      return -1;
   }
   if (wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_BIND, cookie,
                                   0, 0, NULL)) {
      mesa_logw("wildcat: RENDER_TARGET/BIND %ux%u failed: %s\n",
                width, height, strerror(errno));
      (void)wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_DESTROY,
                                        cookie, 0, 0, NULL);
      return -1;
   }
   cs->render_target_cookie = cookie;
   cs->render_target_rebind = false;
   if (old_cookie)
      (void)wildcat_cs_render_target_op(cs, DRM_WILDCAT_RENDER_TARGET_DESTROY,
                                        old_cookie, 0, 0, NULL);
   return 0;
}

int
wildcat_cs_swap(struct wildcat_cs *cs)
{
   struct drm_wildcat_submit submit = {0};
   int ret;

   if (wildcat_cs_submit_disabled())
      return 0;
   /* The frame is only complete once its batch has reached the engine. */
   if (wildcat_cs_flush(cs))
      return -1;

   submit.size = sizeof(submit);
   /*
    * A render node never presents: ABI 1.58 refuses SUBMIT_SWAP to it, because
    * SWAP can select the displayed IMAGE.  The end of a frame there is the
    * render-finished boundary and nothing more -- the compositor does the
    * presenting, from the buffer the winsys handed it.
    */
   submit.op = cs->render_node && cs->frame_submit_supported ?
      DRM_WILDCAT_SUBMIT_FRAME :
      (cs->render_node ? DRM_WILDCAT_SUBMIT_FINISH :
                         DRM_WILDCAT_SUBMIT_SWAP);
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

   /*
    * ABI 1.47: the swap's sequence publishes when the display-select FILL is
    * issued inside vertical blanking -- waiting it here would block until the
    * present, handing back the very frame-tail time the asynchronous kernel
    * path exists to return.  Pacing comes from the kernel (a second swap
    * waits the previous hold out); the command arena retires its own spans
    * per submission (wildcat_cs_reserve), so nothing here needs the wait.
    */
   if (cs->async_swap_supported) {
      cs->swap_count++;
      return 0;
   }

   cs->swap_ioctl_t0 = os_time_get_nano();
   ret = wildcat_cs_wait(cs, submit.out_sequence, true);
   cs->swap_wait_ns += os_time_get_nano() - cs->swap_ioctl_t0;
   cs->swap_count++;
   if (ret)
      mesa_logw("wildcat: WAIT|RENDER after SWAP failed: %s\n",
                strerror(errno));
   else
      wildcat_cs_retire_bos(cs);
   return ret;
}

int
wildcat_cs_clear(struct wildcat_cs *cs, uint32_t buffers,
                 uint32_t argb, uint32_t depth, uint32_t color_mask,
                 bool alpha_buffer, uint32_t stencil, uint32_t stencil_mask)
{
   int ret;

   if ((buffers & DRM_WILDCAT_CLEAR_STENCIL) && !cs->stencil_supported)
      return -1;

   if (wildcat_cs_submit_disabled())
      return 0;
   /* A clear that overtook the draws issued before it would erase them. */
   if (wildcat_cs_flush(cs))
      return -1;

   if (cs->depth_supported) {
      struct drm_wildcat_clear clear = {0};

      clear.size = sizeof(clear);
      clear.buffers = buffers;
      clear.color = argb;
      clear.depth = depth;
      /*
       * ABI 1.34.  CG_STEN takes the value in bits 7:0 and the write-enable
       * mask in 15:8, and a zero mask writes nothing -- so a masked-out stencil
       * clear must not be requested at all.
       */
      if (buffers & DRM_WILDCAT_CLEAR_STENCIL) {
         clear.stencil = stencil & 0xff;
         clear.stencil_mask = stencil_mask & 0xff;
         if (!clear.stencil_mask)
            return -1;
      }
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

   /*
    * The wait after the clear dates from the clear being a PIO operation that
    * had already finished when the ioctl returned, so it cost nothing.  Since
    * the typed CLEAR became a ring job (drm-wildcat 040d0b4) its sequence
    * publishes when the DMA has consumed it -- and the first clear of a frame
    * sits behind the previous swap's held display-select FILL, which the
    * kernel releases at the vertical-blank edge.  Waiting it here therefore
    * parked the client until the edge on EVERY frame (matrix: 10.9 ms of a
    * 26.5 ms frame in a WAIT ioctl, measured) and re-quantized the
    * frame clock.  Nothing consumes the clear's sequence: draws are ordered
    * behind it by the ring, readbacks and glFinish wait their own sequence,
    * and the arena reuse is fenced per span in wildcat_cs_reserve.  Kept only
    * for a kernel without the asynchronous swap (its semantics predate this
    * analysis) and for an A/B, WILDCAT_CLEAR_WAIT=1.
    */
   if (!cs->async_swap_supported || wildcat_cs_clear_wait()) {
      ret = wildcat_cs_wait(cs, cs->last_draw_seq, false);
      if (ret)
         mesa_logw("wildcat: WAIT after CLEAR failed: %s\n", strerror(errno));
      return ret;
   }
   return 0;
}

int
wildcat_cs_accum(struct wildcat_cs *cs, uint32_t op, float value,
                 const int32_t clear_rgba[4], uint32_t color_mask,
                 bool alpha_buffer, uint32_t x, uint32_t y,
                 uint32_t width, uint32_t height)
{
   struct drm_wildcat_accum request = {0};
   float translated = 0.0f;
   int ret;

   if (!cs->accum_supported || op > DRM_WILDCAT_ACCUM_ADD ||
       !width || !height) {
      errno = EOPNOTSUPP;
      return -1;
   }
   switch (op) {
   case DRM_WILDCAT_ACCUM_CLEAR:
      if (!clear_rgba) {
         errno = EINVAL;
         return -1;
      }
      break;
   case DRM_WILDCAT_ACCUM_LOAD:
   case DRM_WILDCAT_ACCUM_ACCUM:
      translated = value * 0.50194544f;
      break;
   case DRM_WILDCAT_ACCUM_RETURN:
      translated = value * 1.9922483f;
      break;
   case DRM_WILDCAT_ACCUM_MULT:
      translated = value;
      break;
   case DRM_WILDCAT_ACCUM_ADD:
      translated = value * 127.99609f;
      break;
   default:
      errno = EINVAL;
      return -1;
   }

   /* glAccum is ordered with all preceding drawing.  The ioctl itself drains
    * the kernel ring and returns only after the fragment-finished readback. */
   if (wildcat_cs_flush(cs))
      return -1;
   if (wildcat_cs_submit_disabled())
      return 0;

   request.size = sizeof(request);
   request.op = op;
   request.flags = alpha_buffer ? DRM_WILDCAT_ACCUM_ALPHA_BUFFER : 0;
   request.x = x;
   request.y = y;
   request.width = width;
   request.height = height;
   request.context_cookie = cs->accum_cookie;
   memcpy(&request.factor_bits, &translated, sizeof(translated));
   if (op == DRM_WILDCAT_ACCUM_CLEAR) {
      request.clear_red = clear_rgba[0];
      request.clear_green = clear_rgba[1];
      request.clear_blue = clear_rgba[2];
      request.clear_alpha = clear_rgba[3];
   } else if (op == DRM_WILDCAT_ACCUM_RETURN) {
      request.color_mask = color_mask;
   }

   ret = drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_ACCUM, &request);
   if (ret) {
      if (!cs->warned_accum) {
         cs->warned_accum = true;
         mesa_logw("wildcat: typed ACCUM failed: %s; keeping the exact "
                   "software shadow\n", strerror(errno));
      }
      return ret;
   }
   cs->last_draw_seq = request.out_sequence;
   cs->last_render_seq = request.out_sequence;
   cs->render_pending = false;
   wildcat_cs_retire_bos(cs);
   return 0;
}

void
wildcat_cs_accum_release(struct wildcat_cs *cs)
{
   struct drm_wildcat_accum request = {0};

   if (!cs->accum_supported || !cs->accum_cookie ||
       wildcat_cs_submit_disabled())
      return;
   request.size = sizeof(request);
   request.flags = DRM_WILDCAT_ACCUM_RELEASE;
   request.context_cookie = cs->accum_cookie;
   (void)drmIoctl(cs->drm_fd, DRM_IOCTL_WILDCAT_ACCUM, &request);
}
