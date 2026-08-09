/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

/*
 * Draw-module vbuf_render backend.
 *
 * Gallium hands a driver pre-transform vertex buffers plus a vertex shader; the
 * Wildcat command stream needs finished, post-transform positions.  The draw
 * module's vbuf_render interface is exactly that hand-off point: it runs the
 * vertex shader, clips, culls, decomposes every primitive into triangle, line
 * or point lists, and then calls draw_elements() with a hardware-format vertex
 * buffer and a ushort index list.  So immediate mode, vertex arrays and
 * glDrawElements all arrive here in one shape, and index support comes for free
 * (we expand indices when packing the primitive packet, which is what the
 * hardware's packed-vertex mode wants anyway).
 *
 * need_pipeline() returns true unconditionally, which forces every primitive
 * through the pipeline rather than the pass-through path.  That is what
 * guarantees only TRIANGLES/LINES/POINTS reach us: fans, strips and quads are
 * decomposed by the draw module at no driver cost.
 *
 * Coordinate spaces.  The draw module delivers window coordinates for the bound
 * framebuffer (rows counted from 0, z in [0,1], w replaced by 1/w).  The proved
 * hardware viewport in wildcat_3d_client.h maps normalized device coordinates
 * onto the whole target, so we normalize back:
 *
 *    x_ndc = 2 * x_win / fb_width - 1
 *    z_ndc = 2 * z_win - 1
 *    y_ndc = 1 - 2 * y_win / fb_height   when the client's viewport flips y
 *    y_ndc = 2 * y_win / fb_height - 1   when it does not
 *
 * Normalizing rather than inverting the client viewport is what makes a
 * glViewport sub-rectangle land where GL asked: the two size factors compose
 * instead of cancelling, and the hardware viewport packet never has to leave its
 * proved full-surface form.
 *
 * The y sign has to follow the framebuffer orientation.  st/mesa gives a window
 * framebuffer a negative viewport y scale, because GL's origin is bottom-left
 * while that buffer's row 0 is the top of the display; an FBO gets a positive
 * one, because a texture's row 0 *is* GL's bottom.  Undoing whichever the client
 * used recovers clip-space y, and hardware +y NDC reaches the top of the screen
 * (proved by the recorded triangle, whose +0.8 apex appeared near the top of
 * IMAGE0).  So clip +y is up on screen either way, which is what GL means.
 */

#include <stdio.h>
#include <stdlib.h>

#include "draw/draw_context.h"
#include "draw/draw_pipe.h"
#include "draw/draw_private.h"
#include "draw/draw_vbuf.h"
#include "draw/draw_vertex.h"
#include "pipe/p_shader_tokens.h"
#include "softpipe/sp_context.h"
#include "softpipe/sp_query.h"
#include "softpipe/sp_state.h"
/* softpipe_resource(): its `timestamp` field is the write counter the resident
 * texture cache keys on.  Softpipe bumps it in transfer_unmap for every
 * PIPE_MAP_WRITE and uses it for the same purpose -- expiring its tile caches. */
#include "softpipe/sp_texture.h"
#include "util/blend.h"
#include "util/log.h"
#include "util/u_debug.h"
#include "util/u_inlines.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_prim.h"

#include "wildcat_cs.h"
#include "wildcat_screen.h"
#include "wildcat_vbuf.h"

/* Per draw_elements() batch.  Chosen so one batch always fits a single
 * submission: 3060 indices is six full begin packets and about 18.4k words,
 * well inside WILDCAT_CS_MAX_WORDS and the kernel's 64-entry budget. */
#define WILDCAT_MAX_BATCH_INDICES (6 * WC3C_MAX_PRIM_TRI_VERTICES)

/*
 * Resident textures (ABI 1.15).
 *
 * The single kernel texture slot meant essentially every draw re-uploaded:
 * ioquake3 managed 70.7 uploads for 92 draws per frame, 267 MiB over 71 frames,
 * and the CPU half of that -- mapping the image, padding it to a power of two
 * and swizzling BGRA -- cost as much again as the ioctl
 * (findings/phase7_dri/ioq3_perf_breakdown_2026-08-07.md).  Keeping the working
 * set resident removes both halves, because a hit does no work at all beyond
 * pointing the sampler at an address it already holds.
 *
 * The slot count has to cover the whole working set, not the per-frame count.
 * At 256 slots an OpenArena map measured 87% hits and 113 evictions, and those
 * evictions cannot have come from the pool -- the entire run uploaded 15 MB
 * against a 64 MB pool -- so they were all slot-table pressure, i.e. the map
 * uses more than 256 distinct textures.  1024 covers it; the pool is then the
 * binding constraint again, which is the right one to be bound by, and
 * ENOSPC-driven eviction handles it.
 *
 * Kept equal to the kernel's WC_TEX_MAX_ALLOCS so neither side is the silent
 * limit.
 */
#define WILDCAT_TEX_CACHE_SLOTS 1024

struct wildcat_tex_entry {
   /*
    * A real reference, for the same reason the single-slot cache held one: the
    * pointer is the identity, so without a reference a freed-and-recycled
    * pipe_resource would false-hit and keep the previous image.  Holding one
    * pins the softpipe copy, but a slot only exists while it holds texture
    * memory, so what is pinned is bounded by the pool rather than by anything
    * the app can grow.
    */
   struct pipe_resource *res;
   /*
    * softpipe_resource::timestamp when these texels were uploaded.  Softpipe
    * bumps it in transfer_unmap for any PIPE_MAP_WRITE (sp_texture.c:414) and
    * uses it for exactly this purpose itself -- expiring its tile caches
    * (sp_state_derived.c:320).  u_default_texture_subdata goes through
    * transfer_map/unmap, so glTexImage2D and glTexSubImage2D both bump it.
    *
    * Without this a resident texture whose CONTENTS were respecified would keep
    * the stale image forever.  That was a known limitation of the single-slot
    * cache; with residency it would be a visible bug, because the very thing a
    * cinematic does is re-specify one texture every frame.
    */
   unsigned generation;
   uint32_t address;
   uint32_t width, height;	/* padded POT extents == the allocation */
   /* Texcoord scale onto the padded image, recovered on a hit so the scale
    * follows the texture rather than the last upload. */
   float s_scale, t_scale;
   uint64_t last_use;		/* LRU clock stamp */
};

struct wildcat_vbuf_render {
   struct vbuf_render base;

   struct softpipe_context *softpipe;
   bool have_texcoord;
   bool warned_unsupported_tex;
   bool warned_readback;
   /* Texcoord scale onto the uploaded power-of-two image; 1.0 when the
    * texture is already POT and normalized. */
   float tex_s_scale;
   float tex_t_scale;
   /* The resident set.  See struct wildcat_tex_entry. */
   struct wildcat_tex_entry tex_cache[WILDCAT_TEX_CACHE_SLOTS];
   uint64_t tex_clock;
   struct wildcat_screen *screen;
   struct wildcat_cs cs;

   /* softpipe's own rasterize stage and backend, kept alive but unused so the
    * software path stays available for a future per-draw fallback. */
   struct draw_stage *fallback_stage;

   /* True when the last emitted draw flipped y; the readback has to undo
    * exactly what the draw did. */
   bool last_flip_y;

   void *(*fallback_texture_map)(struct pipe_context *pipe,
                                 struct pipe_resource *resource,
                                 unsigned level, unsigned usage,
                                 const struct pipe_box *box,
                                 struct pipe_transfer **out_transfer);
   void (*fallback_flush)(struct pipe_context *pipe,
                          struct pipe_fence_handle **fence, unsigned flags);
   void (*fallback_clear)(struct pipe_context *pipe, unsigned buffers,
                          uint32_t color_clear_mask,
                          uint8_t stencil_clear_mask,
                          const struct pipe_scissor_state *scissor_state,
                          const union pipe_color_union *color, double depth,
                          unsigned stencil);

   struct vertex_info vinfo;
   bool have_color;
   /* The constant colour to use when there is no COLOR varying; see
    * wildcat_vbuf_vertex_info().  White until proven otherwise. */
   float flat_color[4];
   bool warned_flat_color;

   enum mesa_prim prim;
   unsigned vertex_size;   /**< bytes, as the draw module emits them */
   unsigned nr_vertices;
   void *vertex_buffer;
   unsigned vertex_buffer_size;

   bool warned_unsupported_prim;
   bool warned_framebuffer;
   bool warned_depth;
   bool warned_fragment;

};

/*
 * Drop accounting.
 *
 * Every "unsupported" warning in this file fires ONCE, so the log reads the
 * same whether one draw was lost or ten thousand were.  That is not a
 * cosmetic nit -- it is the difference between a correct frame and a frame
 * with things missing from it, and it hid exactly that during the ioquake3
 * bring-up.
 *
 * File-static and reported from atexit(), not per-context and reported from
 * destroy: wildcat_vbuf_destroy() is not reached on a normal client exit
 * (ioquake3 quits without tearing its GL context down), so a report there
 * never printed.
 */
static struct {
   unsigned drops_prim;
   unsigned drops_framebuffer;
   unsigned drops_depth;
   unsigned drops_fragment;
   unsigned drops_scissor;
   unsigned untextured_draws;
   /* No COLOR varying and the constant colour could not be identified. */
   unsigned flat_color_unknown;
   unsigned untextured_oversize;
   unsigned draws_submitted;
   unsigned frames;
   unsigned tex_uploads;
   unsigned tex_hits;		/* resident, unchanged: no work at all */
   unsigned tex_evictions;
   unsigned tex_resident_failures;
   uint64_t tex_upload_bytes;
   int64_t tex_upload_ns;	/* the ioctl alone */
   int64_t tex_sync_ns;	/* the whole path: map, POT pad, swizzle, ioctl */
   int64_t draw_ns;
   int64_t swap_ns;
   int64_t finish_ns;
   int64_t pack_ns;
   int64_t outside_ns;
   int64_t last_frame_end;
   int64_t wall_ns_start;
   /* SWAP split into its two ioctls, copied out of the cs at report time. */
   unsigned swap_count;
   int64_t swap_submit_ns;
   int64_t swap_wait_ns;
} wildcat_drops;

static void wildcat_report_drops(void)
{
   if (!wildcat_drops.frames && !wildcat_drops.draws_submitted)
      return;
   {
      int64_t wall = os_time_get_nano() - wildcat_drops.wall_ns_start;

      mesa_logw("wildcat: %u frames, %u texture uploads (%llu KiB) = %.1f "
                "uploads/frame; %.1f s in TEX_UPLOAD of %.1f s wall = %.0f%%\n",
                wildcat_drops.frames, wildcat_drops.tex_uploads,
                (unsigned long long)(wildcat_drops.tex_upload_bytes >> 10),
                wildcat_drops.frames ?
                (double)wildcat_drops.tex_uploads / wildcat_drops.frames : 0.0,
                wildcat_drops.tex_upload_ns / 1e9, wall / 1e9,
                wall ? 100.0 * wildcat_drops.tex_upload_ns / wall : 0.0);
      mesa_logw("wildcat: of %.1f s wall: pack %.1f s (%.0f%%), DRAW %.1f s "
                "(%.0f%%), SWAP %.1f s (%.0f%%), FINISH %.1f s (%.0f%%), "
                "TEX %.1f s (%.0f%%)\n", wall / 1e9,
                wildcat_drops.pack_ns / 1e9,
                wall ? 100.0 * wildcat_drops.pack_ns / wall : 0.0,
                wildcat_drops.draw_ns / 1e9,
                wall ? 100.0 * wildcat_drops.draw_ns / wall : 0.0,
                wildcat_drops.swap_ns / 1e9,
                wall ? 100.0 * wildcat_drops.swap_ns / wall : 0.0,
                wildcat_drops.finish_ns / 1e9,
                wall ? 100.0 * wildcat_drops.finish_ns / wall : 0.0,
                wildcat_drops.tex_upload_ns / 1e9,
                wall ? 100.0 * wildcat_drops.tex_upload_ns / wall : 0.0);
      {
         /* The between-flush gap CONTAINS our own draw path, so the app and
          * state tracker cost is what is left after taking ours out. */
         int64_t ours = wildcat_drops.tex_sync_ns + wildcat_drops.draw_ns +
                        wildcat_drops.pack_ns;
         int64_t app = wildcat_drops.outside_ns - ours;

         mesa_logw("wildcat: between flushes %.1f s (%.0f%%), of which ours "
                   "%.1f s -- app + state tracker %.1f s (%.0f%%)\n",
                   wildcat_drops.outside_ns / 1e9,
                   wall ? 100.0 * wildcat_drops.outside_ns / wall : 0.0,
                   ours / 1e9, app / 1e9,
                   wall ? 100.0 * app / wall : 0.0);
      }
      mesa_logw("wildcat: texture path TOTAL %.1f s (%.0f%%), of which the "
                "ioctl is %.1f s -- the rest is CPU map/POT-pad/swizzle\n",
                wildcat_drops.tex_sync_ns / 1e9,
                wall ? 100.0 * wildcat_drops.tex_sync_ns / wall : 0.0,
                wildcat_drops.tex_upload_ns / 1e9);
      {
         /* A hit is the whole point: it does no map, no swizzle and no ioctl.
          * Evictions being non-zero while the hit rate is high means the pool
          * is the binding constraint, not the slot count. */
         unsigned looks = wildcat_drops.tex_hits + wildcat_drops.tex_uploads;

         mesa_logw("wildcat: texture residency: %u hits, %u uploads (%.0f%% "
                   "hit), %u evictions, %u not-resident\n",
                   wildcat_drops.tex_hits, wildcat_drops.tex_uploads,
                   looks ? 100.0 * wildcat_drops.tex_hits / looks : 0.0,
                   wildcat_drops.tex_evictions,
                   wildcat_drops.tex_resident_failures);
      }
      if (wildcat_drops.swap_count)
         mesa_logw("wildcat: SWAP split over %u swaps: SUBMIT_SWAP %.1f s "
                   "(%.1f ms each), WAIT|RENDER %.1f s (%.1f ms each)\n",
                   wildcat_drops.swap_count,
                   wildcat_drops.swap_submit_ns / 1e9,
                   wildcat_drops.swap_submit_ns / 1e6 /
                   wildcat_drops.swap_count,
                   wildcat_drops.swap_wait_ns / 1e9,
                   wildcat_drops.swap_wait_ns / 1e6 /
                   wildcat_drops.swap_count);
   }
   mesa_logw("wildcat: %u batches submitted; DROPPED prim=%u framebuffer=%u "
             "depth=%u fragment=%u scissor=%u; drawn-untextured: "
             "format=%u OVERSIZE=%u\n",
             wildcat_drops.draws_submitted, wildcat_drops.drops_prim,
             wildcat_drops.drops_framebuffer, wildcat_drops.drops_depth,
             wildcat_drops.drops_fragment, wildcat_drops.drops_scissor,
             wildcat_drops.untextured_draws,
             wildcat_drops.untextured_oversize);
}

static inline struct wildcat_vbuf_render *
wildcat_vbuf_render(struct vbuf_render *vbr)
{
   return (struct wildcat_vbuf_render *)(vbr);
}

static void wildcat_vbuf_destroy(struct vbuf_render *vbr);
static void wildcat_vbuf_sync_texture(struct wildcat_vbuf_render *wvr);

/*
 * Recover the backend from a pipe_context.  The draw module owns it — it is
 * draw->render, which is what draw_set_render() installed — so no separate
 * per-context bookkeeping is needed.  The destroy hook identifies it as ours
 * rather than softpipe's.
 */
static struct wildcat_vbuf_render *
wildcat_vbuf_from_pipe(struct pipe_context *pipe)
{
   struct draw_context *draw = softpipe_context(pipe)->draw;
   struct vbuf_render *render = draw ? draw->render : NULL;

   if (!render || render->destroy != wildcat_vbuf_destroy)
      return NULL;
   return wildcat_vbuf_render(render);
}

enum wildcat_native_mode
wildcat_native_mode(void)
{
   static int cached = -1;

   if (cached < 0) {
      long value = debug_get_num_option("WILDCAT_NATIVE", 0);

      if (value < WILDCAT_NATIVE_OFF || value > WILDCAT_NATIVE_FORCE)
         value = WILDCAT_NATIVE_OFF;
      cached = (int)value;
   }
   return (enum wildcat_native_mode)cached;
}

/* WILDCAT_TRACE logs what the draw module hands the backend, which is the only
 * way to tell "the frame never reached us" from "we refused it". */
static bool
wildcat_trace_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TRACE", false);
   return cached != 0;
}

/*
 * WILDCAT_SHADOW_DEPTH: keep filling softpipe's shadow depth/stencil surface on
 * every clear, the way this driver did before the clear was made conditional.
 * Nothing in the native path writes or reads that surface -- softpipe never
 * rasterises here and readback is colour-only -- so the fill was pure cost,
 * measured at 14.1% of an ioquake3 frame.  The knob exists so the old and new
 * behaviour can be A/B'd on one build, and as an escape hatch if some path
 * turns out to depend on a depth read returning the clear constant.
 */
static bool
wildcat_shadow_depth_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_SHADOW_DEPTH", false);
   return cached != 0;
}

/*
 * WILDCAT_FORCE: bisect a draw's effective state, to find which piece of it is
 * what makes something invisible.  Comma-free single keywords:
 *   nodepth  - force depth_test off
 *   noblend  - force blend off (opaque)
 *   nowrap   - force GL_CLAMP_TO_EDGE on both axes
 * Diagnostic only; it deliberately renders the WRONG image.
 */
static const char *
wildcat_force(void)
{
   static const char *cached = (const char *)1;

   if (cached == (const char *)1)
      cached = debug_get_option("WILDCAT_FORCE", NULL);
   return cached;
}

static bool
wildcat_forced(const char *what)
{
   const char *f = wildcat_force();

   return f && strstr(f, what);
}

/* Which frame to dump per-batch summaries for; -1 (the default) is none.
 * Bounded to one frame on purpose: a menu frame is ~34 batches, a whole run is
 * thousands, and the point is to read them. */
static int
wildcat_trace_frame(void)
{
   static int cached = -2;

   if (cached == -2)
      cached = debug_get_num_option("WILDCAT_TRACE_FRAME", -1);
   return cached;
}

/*
 * How many consecutive frames WILDCAT_TRACE_FRAME dumps.  One frame cannot
 * answer "does this batch appear every frame or every other frame?", which is
 * exactly the question when content lands in only one of two buffers.
 */
static int
wildcat_trace_nframes(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = MAX2(1, (int)debug_get_num_option("WILDCAT_TRACE_NFRAMES", 1));
   return cached;
}

static bool
wildcat_vbuf_need_pipeline(const struct vbuf_render *vbr,
                           const struct pipe_rasterizer_state *rasterizer,
                           unsigned int prim)
{
   (void)vbr;
   (void)rasterizer;
   (void)prim;

   /* Always: see the file comment.  Everything reaches us decomposed. */
   return true;
}

static const struct vertex_info *
wildcat_vbuf_get_vertex_info(struct vbuf_render *vbr)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);
   struct draw_context *draw = wvr->softpipe->draw;
   struct vertex_info *vinfo = &wvr->vinfo;
   int slot;

   /*
    * Decide texturing BEFORE fixing the layout.  The draw module calls this
    * at prim start and translates every vertex from the layout chosen here;
    * draw_elements only runs at flush, so a sync deferred until then is one
    * draw late: the first textured batch would be packed without a texcoord
    * and emitted in the ST layout with s=t=0 -- every fragment sampling
    * texel (0,0), the exact silent trap of the configuration-word bug.
    */
   {
      int64_t t0 = os_time_get_nano();

      wildcat_vbuf_sync_texture(wvr);
      wildcat_drops.tex_sync_ns += os_time_get_nano() - t0;
   }

   /* Position first, then one colour.  That is the whole packed RGB3+XYZ3
    * vertex the primitive packet carries; nothing else is emitted yet. */
   vinfo->num_attribs = 0;

   slot = draw_find_shader_output(draw, TGSI_SEMANTIC_POSITION, 0);
   draw_emit_vertex_attr(vinfo, EMIT_4F, slot);

   slot = draw_find_shader_output(draw, TGSI_SEMANTIC_COLOR, 0);
   if (slot < 0) {
      /* draw copies back to front colour itself when both exist. */
      slot = draw_find_shader_output(draw, TGSI_SEMANTIC_BCOLOR, 0);
   }
   wvr->have_color = slot >= 0;
   draw_emit_vertex_attr(vinfo, EMIT_4F, slot);

   /*
    * Texture coordinate 0, only while a sampler view is bound.  The IVA packer
    * puts the texcoord in the two LEADING floats of the hardware vertex, but
    * the draw module's layout is ours to choose, so it stays last here and
    * wildcat_vbuf_pack_vertex moves it to the front.
    */
   wvr->have_texcoord = false;
   if (wildcat_cs_textured(&wvr->cs)) {
      slot = draw_find_shader_output(draw, TGSI_SEMANTIC_TEXCOORD, 0);
      if (slot < 0)
         slot = draw_find_shader_output(draw, TGSI_SEMANTIC_GENERIC, 0);
      if (slot >= 0) {
         wvr->have_texcoord = true;
         draw_emit_vertex_attr(vinfo, EMIT_4F, slot);
      }
   }

   draw_compute_vertex_size(vinfo);

   /*
    * Where the colour goes when it is NOT a vertex attribute.
    *
    * glColor4f() with no colour array is a CONSTANT attribute, and Mesa folds
    * it into the fragment shader's constant buffer rather than emitting a
    * COLOR varying -- so draw_find_shader_output() above finds nothing.  This
    * path used to substitute opaque white, on the reasoning that white is GL's
    * default current colour.  It is, but only until the application calls
    * glColor4f: after that, white is simply the wrong colour.
    *
    * Quake II's damage flash (R_PolyBlend) is exactly this shape -- untextured,
    * blended, fullscreen, colour from glColor4f -- and it rendered as an opaque
    * WHITE screen instead of a red tint.
    *
    * Only a lone vec4 is claimed as the colour.  A bigger constant buffer means
    * the fixed-function fragment state put something else in there too, and
    * which vec4 is the colour is then not proven -- so keep white and count it
    * rather than pick one and be silently wrong.
    */
   wvr->flat_color[0] = wvr->flat_color[1] = 1.0f;
   wvr->flat_color[2] = wvr->flat_color[3] = 1.0f;
   if (!wvr->have_color) {
      const struct tgsi_exec_consts_info *ci =
         &wvr->softpipe->mapped_constants[MESA_SHADER_FRAGMENT][0];

      if (ci->ptr && ci->size == 4 * sizeof(float)) {
         memcpy(wvr->flat_color, ci->ptr, 4 * sizeof(float));
      } else {
         wildcat_drops.flat_color_unknown++;
         if (!wvr->warned_flat_color) {
            wvr->warned_flat_color = true;
            mesa_logw("wildcat: no colour attribute and no lone vec4 constant "
                      "(ptr %p, %u bytes) -- drawing white (further ones are "
                      "counted, not logged)\n",
                      (const void *)ci->ptr, ci->size);
         }
      }
   }
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: vertex_info %u attribs, %u dwords, colour %s, "
                "texcoord %s\n",
                vinfo->num_attribs, vinfo->size,
                wvr->have_color ? "present" : "absent",
                wvr->have_texcoord ? "present" : "absent");
   return vinfo;
}

static bool
wildcat_vbuf_allocate_vertices(struct vbuf_render *vbr,
                               uint16_t vertex_size, uint16_t nr_vertices)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);
   unsigned size = (unsigned)vertex_size * nr_vertices;

   if (wvr->vertex_buffer_size < size) {
      align_free(wvr->vertex_buffer);
      wvr->vertex_buffer = align_malloc(size, 16);
      wvr->vertex_buffer_size = wvr->vertex_buffer ? size : 0;
   }

   wvr->vertex_size = vertex_size;
   wvr->nr_vertices = nr_vertices;
   return wvr->vertex_buffer != NULL;
}

static void *
wildcat_vbuf_map_vertices(struct vbuf_render *vbr)
{
   return wildcat_vbuf_render(vbr)->vertex_buffer;
}

static void
wildcat_vbuf_unmap_vertices(struct vbuf_render *vbr,
                            uint16_t min_index, uint16_t max_index)
{
   (void)vbr;
   (void)min_index;
   (void)max_index;
}

static void
wildcat_vbuf_release_vertices(struct vbuf_render *vbr)
{
   (void)vbr;   /* keep the allocation for the next batch */
}

static void
wildcat_vbuf_set_primitive(struct vbuf_render *vbr, enum mesa_prim prim)
{
   wildcat_vbuf_render(vbr)->prim = prim;
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: set_primitive %s\n", u_prim_name(prim));
}

/*
 * Decide the render target for this batch, and the framebuffer the draw
 * module's window coordinates refer to.  Returns false when the batch must not
 * be emitted.
 */
/*
 * Is the bound GL framebuffer exactly the scanout?  Cheap and side-effect
 * free, unlike wildcat_vbuf_target(), which warns and counts drops.
 */
static bool
wildcat_vbuf_fb_is_scanout(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   unsigned sw, sh;

   if (!wildcat_screen_scanout(wvr->screen, &sw, &sh))
      return false;
   return fb->width == sw && fb->height == sh;
}

static bool
wildcat_vbuf_target(struct wildcat_vbuf_render *wvr,
                    unsigned *target_width, unsigned *target_height,
                    unsigned *fb_width, unsigned *fb_height)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   unsigned scanout_width, scanout_height;

   if (!wildcat_screen_scanout(wvr->screen, &scanout_width, &scanout_height)) {
      wildcat_drops.drops_framebuffer++;
      if (!wvr->warned_framebuffer) {
         wvr->warned_framebuffer = true;
         mesa_logw("wildcat: no CRTC is scanning out, so there is no render "
                   "target to draw into\n");
      }
      return false;
   }
   if (!fb->width || !fb->height)
      return false;

   /*
    * The kernel binds the live scanout as the render target and validates our
    * viewport's window-extent word against it, so the target is never ours to
    * choose.  In WILDCAT_NATIVE_ON that has to agree with what GL is drawing
    * into; FORCE accepts the mismatch and renders to the screen anyway.
    */
   if (fb->width != scanout_width || fb->height != scanout_height) {
      if (wildcat_native_mode() != WILDCAT_NATIVE_FORCE) {
         if (!wvr->warned_framebuffer) {
            wvr->warned_framebuffer = true;
            mesa_logw("wildcat: refusing native draw into a %ux%u "
                      "framebuffer; the kernel target is the %ux%u scanout "
                      "(set WILDCAT_NATIVE=2 to render to the screen anyway)\n",
                      fb->width, fb->height, scanout_width, scanout_height);
         }
         return false;
      }
   }

   *target_width = scanout_width;
   *target_height = scanout_height;
   *fb_width = fb->width;
   *fb_height = fb->height;
   return true;
}

/* PIPE_TEX_WRAP_x -> __CGTextureWrapTable code.  Anything the hardware path
 * does not expose falls back to REPEAT, which is the GL default. */
static uint32_t
wildcat_vbuf_wrap(unsigned pipe_wrap)
{
   switch (pipe_wrap) {
   case PIPE_TEX_WRAP_CLAMP:
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      return WC3C_TEXWRAP_CLAMP;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      return WC3C_TEXWRAP_CLAMP_TO_EDGE;
   default:
      return WC3C_TEXWRAP_REPEAT;
   }
}

/* Pack one indexed vertex as RGB(A), then x,y,z, for the active IVA layout. */
static void
wildcat_vbuf_pack_vertex(const struct wildcat_vbuf_render *wvr,
                         unsigned index, float inv_fb_width,
                         float inv_fb_height, bool flip_y, bool rgba,
                         float *out)
{
   const float *v = (const float *)(
      (const uint8_t *)(wvr->vertex_buffer) +
      (size_t)index * wvr->vertex_size);
   const bool st = wildcat_cs_textured(&wvr->cs);
   const unsigned colour = st ? 2 : 0;
   const unsigned position = colour + (rgba ? 4 : 3);

   if (st) {
      /* Attribute order in the draw module's vertex is position, colour,
       * texcoord; the hardware wants s,t first.  The scale maps GL's
       * coordinate space onto the power-of-two texture actually uploaded:
       * w/pot_w for a normalized 2D texture, 1/pot_w for a RECT one, whose
       * coordinates arrive in texels (see wildcat_vbuf_sync_texture). */
      out[0] = wvr->have_texcoord ? v[8] * wvr->tex_s_scale : 0.0f;
      out[1] = wvr->have_texcoord ? v[9] * wvr->tex_t_scale : 0.0f;
   }
   out += colour;

   if (wvr->have_color) {
      out[0] = v[4];
      out[1] = v[5];
      out[2] = v[6];
      if (rgba)
         out[3] = v[7];
   } else {
      /* No COLOR varying: the constant colour captured in vertex_info (see
       * there).  Defaults to white when it could not be identified. */
      out[0] = wvr->flat_color[0];
      out[1] = wvr->flat_color[1];
      out[2] = wvr->flat_color[2];
      if (rgba)
         out[3] = wvr->flat_color[3];
   }

   out -= colour;
   out[position] = 2.0f * v[0] * inv_fb_width - 1.0f;
   out[position + 1] =
      flip_y ? 1.0f - 2.0f * v[1] * inv_fb_height
             : 2.0f * v[1] * inv_fb_height - 1.0f;
   out[position + 2] = 2.0f * v[2] - 1.0f;
}

static bool
wildcat_vbuf_blend_factor(unsigned factor, bool alpha, uint32_t *selector)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_ZERO:
      *selector = WC3C_BLEND_ZERO;
      return true;
   case PIPE_BLENDFACTOR_ONE:
      *selector = WC3C_BLEND_ONE;
      return true;
   case PIPE_BLENDFACTOR_SRC_COLOR:
      *selector = WC3C_BLEND_SRC_COLOR;
      return true;
   case PIPE_BLENDFACTOR_INV_SRC_COLOR:
      *selector = WC3C_BLEND_INV_SRC_COLOR;
      return true;
   case PIPE_BLENDFACTOR_DST_COLOR:
      *selector = WC3C_BLEND_DST_COLOR;
      return true;
   case PIPE_BLENDFACTOR_INV_DST_COLOR:
      *selector = WC3C_BLEND_INV_DST_COLOR;
      return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA:
      *selector = WC3C_BLEND_SRC_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
      *selector = WC3C_BLEND_INV_SRC_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_DST_ALPHA:
      *selector = WC3C_BLEND_DST_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:
      *selector = WC3C_BLEND_INV_DST_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      /* RHEL3's alpha-factor special case maps saturation to GL_ONE. */
      *selector = alpha ? WC3C_BLEND_ONE :
                          WC3C_BLEND_SRC_ALPHA_SATURATE;
      return true;
   default:
      /* Constant colour/alpha need 0x63000800; SRC1 needs dual-source
       * colour, neither of which this milestone exposes. */
      return false;
   }
}

static bool
wildcat_vbuf_fragment_unsupported(struct wildcat_vbuf_render *wvr,
                                  const char *reason)
{
   wildcat_drops.drops_fragment++;
   if (!wvr->warned_fragment) {
      wvr->warned_fragment = true;
      mesa_logw("wildcat: dropping a native batch: %s (further drops are "
                "counted, not logged)\n", reason);
   }
   return false;
}

/*
 * GL_SCISSOR_TEST -> the hardware's bank-0x63 scissor register pair.
 *
 * The rectangle has to make the same journey the vertices make.  We keep the
 * hardware viewport in its full-surface form and normalize window coordinates
 * onto the whole target (see the file comment), so a scissor rectangle given in
 * framebuffer coordinates has to be scaled by target/framebuffer and, when the
 * framebuffer is a window, flipped -- device y is bottom-origin, which is what
 * the vendor's positive viewport y scale and raw glimViewportY prove
 * (__CGValidateGeometry@000fc48a; findings scissor_call_chain_2026-08-07.md).
 *
 * pipe_scissor_state arrives already in framebuffer space with maxx/maxy
 * exclusive: st_atom_scissor.c:89-93 does the GL-to-framebuffer flip itself,
 * under exactly the condition that makes viewports[0].scale[1] negative.  So
 * `flip_y` here is the same flag the vertex packer uses, and applying it twice
 * -- or not at all -- is the way to get this subtly wrong.
 *
 * Returns false for an empty rectangle, which must drop the draw rather than
 * arm an inverted region.
 */
static bool
wildcat_vbuf_scissor(struct wildcat_vbuf_render *wvr,
                     struct wc3c_fragment_state *state,
                     unsigned target_width, unsigned target_height,
                     unsigned fb_width, unsigned fb_height, bool flip_y)
{
   const struct pipe_rasterizer_state *rast = wvr->softpipe->rasterizer;
   const struct pipe_scissor_state *sc;
   unsigned minx, miny, maxx, maxy;
   unsigned x0, y0, x1, y1;

   state->scissor = 0;
   if (!rast || !rast->scissor || !fb_width || !fb_height)
      return true;

   sc = &wvr->softpipe->scissors[0];
   minx = MIN2(sc->minx, fb_width);
   maxx = MIN2(sc->maxx, fb_width);
   miny = MIN2(sc->miny, fb_height);
   maxy = MIN2(sc->maxy, fb_height);
   if (minx >= maxx || miny >= maxy) {
      /* GL says an empty scissor discards everything. */
      wildcat_drops.drops_scissor++;
      return false;
   }

   /* Framebuffer rows -> bottom-origin device rows. */
   if (flip_y) {
      unsigned t = fb_height - maxy;

      maxy = fb_height - miny;
      miny = t;
   }

   /* Scale onto the target, then convert to inclusive corners. */
   x0 = minx * target_width / fb_width;
   y0 = miny * target_height / fb_height;
   x1 = maxx * target_width / fb_width;
   y1 = maxy * target_height / fb_height;
   if (x1 > target_width)
      x1 = target_width;
   if (y1 > target_height)
      y1 = target_height;
   if (x0 >= x1 || y0 >= y1) {
      wildcat_drops.drops_scissor++;
      return false;
   }
   x1--;
   y1--;

   if (!wvr->cs.scissor_supported) {
      /* A full-target rectangle needs no hardware help; anything smaller
       * would render outside where GL asked, so drop it instead. */
      if (x0 == 0 && y0 == 0 && x1 == target_width - 1 &&
          y1 == target_height - 1)
         return true;
      return wildcat_vbuf_fragment_unsupported(wvr,
         "the kernel has no ABI 1.12 scissor feature");
   }

   state->scissor = 1;
   state->scissor_min = (y0 << 16) | (x0 & 0xffff);
   state->scissor_max = (y1 << 16) | (x1 & 0xffff);
   return true;
}

static bool
wildcat_vbuf_fragment_state(struct wildcat_vbuf_render *wvr,
                            struct wc3c_fragment_state *state)
{
   const struct pipe_depth_stencil_alpha_state *dsa =
      wvr->softpipe->depth_stencil;
   const struct pipe_blend_state *blend = wvr->softpipe->blend;
   const struct pipe_rt_blend_state *rt;
   bool have_depth = wvr->softpipe->framebuffer.zsbuf.texture != NULL;
   float alpha_ref;

   memset(state, 0, sizeof(*state));
   state->depth_func = PIPE_FUNC_ALWAYS;
   state->alpha_func = PIPE_FUNC_ALWAYS;
   state->blend_func = PIPE_BLEND_ADD;
   state->src_rgb = WC3C_BLEND_ONE;
   state->dst_rgb = WC3C_BLEND_ZERO;
   state->src_alpha = WC3C_BLEND_ONE;
   state->dst_alpha = WC3C_BLEND_ZERO;

   if (dsa) {
      if (have_depth) {
         state->depth_func = dsa->depth_func;
         state->depth_write = dsa->depth_writemask;
         state->depth_test = dsa->depth_enabled;
      }
      state->alpha_func = dsa->alpha_func;
      state->alpha_test = dsa->alpha_enabled;
      alpha_ref = dsa->alpha_ref_value;
      if (!(alpha_ref >= 0.0f))
         alpha_ref = 0.0f;
      else if (alpha_ref > 1.0f)
         alpha_ref = 1.0f;
      state->alpha_ref = (uint32_t)(alpha_ref * 255.0f + 0.5f);
   }

   if (state->depth_test && !wvr->cs.depth_supported) {
      wildcat_drops.drops_depth++;
      if (!wvr->warned_depth) {
         wvr->warned_depth = true;
         mesa_logw("wildcat: kernel has no native depth feature; dropping "
                   "a depth-tested batch\n");
      }
      return false;
   }
   if (state->alpha_test && state->alpha_func != PIPE_FUNC_ALWAYS &&
       !wvr->cs.blend_supported)
      return wildcat_vbuf_fragment_unsupported(wvr,
         "the kernel has no ABI 1.6 alpha-test feature");

   if (!blend)
      return true;
   if (blend->logicop_enable)
      return wildcat_vbuf_fragment_unsupported(wvr,
         "color logic operations are not exposed");
   if (blend->alpha_to_coverage || blend->alpha_to_one ||
       blend->advanced_blend_func)
      return wildcat_vbuf_fragment_unsupported(wvr,
         "multisample or advanced blending is not exposed");
   if (blend->independent_blend_enable && blend->max_rt)
      return wildcat_vbuf_fragment_unsupported(wvr,
         "independent multiple-render-target blending is not exposed");

   rt = &blend->rt[0];
   if (!(rt->colormask & PIPE_MASK_RGBA)) {
      /*
       * Every channel masked off is not a partial mask -- it is GL's
       * depth-only draw, and it is exactly what st's clear_with_quad() binds
       * for a *scissored* glClear(GL_DEPTH_BUFFER_BIT).  ioquake3 leaves
       * GL_SCISSOR_TEST on for the whole frame (tr_init.c:870) and clears
       * depth once per view (tr_backend.c:442), so st takes the quad path
       * (st_cb_clear.c:445-451) and the clear arrives here as a draw.
       * Refusing it meant the depth buffer was never cleared at all -- 2538
       * dropped quads in a 55 s menu run -- which is what made the menu's 3D
       * logo model fail its own LEQUAL test against the 2D background's z.
       *
       * No colour write-mask register is in evidence, so express it on the
       * already-proven blend path instead: ZERO*src + ONE*dst is bit-exact
       * dst for unorm, so the colour buffer is untouched while the depth test
       * and depth write run normally.  The application's own blend state is
       * irrelevant here precisely because no colour is written.
       */
      state->blend = 1;
      state->blend_func = PIPE_BLEND_ADD;
      state->src_rgb = state->src_alpha = WC3C_BLEND_ZERO;
      state->dst_rgb = state->dst_alpha = WC3C_BLEND_ONE;
   } else if ((rt->colormask & PIPE_MASK_RGB) != PIPE_MASK_RGB) {
      char why[80];

      snprintf(why, sizeof(why),
               "partial RGB color mask 0x%x (R=%d G=%d B=%d A=%d)",
               rt->colormask, !!(rt->colormask & PIPE_MASK_R),
               !!(rt->colormask & PIPE_MASK_G), !!(rt->colormask & PIPE_MASK_B),
               !!(rt->colormask & PIPE_MASK_A));
      return wildcat_vbuf_fragment_unsupported(wvr, why);
   } else {
      state->blend = rt->blend_enable;
      if (state->blend) {
         if (rt->rgb_func != rt->alpha_func ||
             rt->rgb_func > PIPE_BLEND_MAX)
            return wildcat_vbuf_fragment_unsupported(wvr,
               "separate RGB/alpha blend equations are not exposed");
         state->blend_func = rt->rgb_func;
         if (state->blend_func <= PIPE_BLEND_REVERSE_SUBTRACT &&
             (!wildcat_vbuf_blend_factor(rt->rgb_src_factor, false,
                                        &state->src_rgb) ||
              !wildcat_vbuf_blend_factor(rt->rgb_dst_factor, false,
                                        &state->dst_rgb) ||
              !wildcat_vbuf_blend_factor(rt->alpha_src_factor, true,
                                        &state->src_alpha) ||
              !wildcat_vbuf_blend_factor(rt->alpha_dst_factor, true,
                                        &state->dst_alpha)))
            return wildcat_vbuf_fragment_unsupported(wvr,
               "constant or dual-source blend factors are not exposed");
      }
   }

   if (state->blend && !wvr->cs.blend_supported)
      return wildcat_vbuf_fragment_unsupported(wvr,
         "the kernel has no ABI 1.6 blend feature");
   /* Diagnostic overrides; see wildcat_force(). */
   if (wildcat_forced("nodepth"))
      state->depth_test = state->depth_write = 0;
   if (wildcat_forced("nodepthwrite"))
      state->depth_write = 0;
   if (wildcat_forced("specdepth") && !state->depth_test)
      state->depth_write = 0;
   {
      /* WILDCAT_DEPTH_FUNC=N replaces every compare, to tell "the depths
       * differ" from "this compare is encoded wrong". */
      static int forced_func = -2;

      if (forced_func == -2)
         forced_func = debug_get_num_option("WILDCAT_DEPTH_FUNC", -1);
      if (forced_func >= 0 && forced_func <= 7 && state->depth_test)
         state->depth_func = forced_func;
   }
   if (wildcat_forced("noblend"))
      state->blend = 0;
   return true;
}

/* ---- the resident texture set -------------------------------------------- */

/*
 * How many slots to actually use, so the residency win can be measured against
 * the code that produces it rather than against a different build.
 * WILDCAT_TEX_SLOTS=1 reproduces the pre-1.15 single-slot behaviour (every bind
 * of a different texture re-uploads), which is the A/B baseline.
 */
static unsigned
wildcat_tex_slots(void)
{
   static int cached = -1;

   if (cached < 0) {
      int n = debug_get_num_option("WILDCAT_TEX_SLOTS",
                                   WILDCAT_TEX_CACHE_SLOTS);

      cached = CLAMP(n, 1, (int)WILDCAT_TEX_CACHE_SLOTS);
   }
   return (unsigned)cached;
}

static struct wildcat_tex_entry *
wildcat_vbuf_tex_find(struct wildcat_vbuf_render *wvr,
                      const struct pipe_resource *res)
{
   for (unsigned i = 0; i < wildcat_tex_slots(); i++)
      if (wvr->tex_cache[i].res == res)
         return &wvr->tex_cache[i];
   return NULL;
}

static void
wildcat_vbuf_tex_drop(struct wildcat_vbuf_render *wvr,
                      struct wildcat_tex_entry *e)
{
   wildcat_cs_tex_free(&wvr->cs, e->address, e->width, e->height);
   pipe_resource_reference(&e->res, NULL);
   memset(e, 0, sizeof(*e));
}

/* Free the least recently used slot.  Returns false when there is nothing to
 * free, which is the caller's signal to stop retrying. */
static bool
wildcat_vbuf_tex_evict(struct wildcat_vbuf_render *wvr)
{
   struct wildcat_tex_entry *victim = NULL;

   for (unsigned i = 0; i < wildcat_tex_slots(); i++) {
      struct wildcat_tex_entry *e = &wvr->tex_cache[i];

      if (e->res && (!victim || e->last_use < victim->last_use))
         victim = e;
   }
   if (!victim)
      return false;
   wildcat_vbuf_tex_drop(wvr, victim);
   wildcat_drops.tex_evictions++;
   return true;
}

static void
wildcat_vbuf_tex_release_all(struct wildcat_vbuf_render *wvr)
{
   for (unsigned i = 0; i < WILDCAT_TEX_CACHE_SLOTS; i++)
      if (wvr->tex_cache[i].res)
         wildcat_vbuf_tex_drop(wvr, &wvr->tex_cache[i]);
}

/*
 * Make `res` resident at `pot_w`x`pot_h` and upload `rgba`.
 *
 * Reuses the allocation when the resource is already resident: a pipe_resource's
 * extents are immutable, so a generation mismatch always means "same geometry,
 * new texels" and the blocks can be written in place.  That is the cinematic
 * case, and it costs no allocator traffic at all.
 *
 * Returns the entry, or NULL when the texture could not be made resident (the
 * caller then draws untextured).
 */
/*
 * WILDCAT_TEX_DUMP=1: write every uploaded texture out as a PPM.
 *
 * "The counters only prove the upload was accepted, not that it was correct" was
 * a standing gap in the missing-menu-background investigation, and there was no
 * way to look at a texture at all.  This is that way: the file is the exact
 * padded RGBA buffer being handed to TEX_UPLOAD, named by upload index, padded
 * extents and texture-memory address, so a dump can be matched against a batch
 * in the WILDCAT_TRACE_FRAME output.
 */
static void
wildcat_vbuf_tex_dump(unsigned index, unsigned w, unsigned h, uint32_t address,
                      const uint8_t *rgba)
{
   static int enabled = -1;
   char path[128];
   FILE *f;

   if (enabled < 0)
      enabled = debug_get_bool_option("WILDCAT_TEX_DUMP", false);
   if (!enabled)
      return;
   snprintf(path, sizeof(path), "/tmp/wctex_%03u_%ux%u_%08x.ppm", index, w, h,
            address);
   f = fopen(path, "wb");
   if (!f)
      return;
   fprintf(f, "P6\n%u %u\n255\n", w, h);
   for (unsigned i = 0; i < w * h; i++)
      fwrite(&rgba[i * 4], 1, 3, f);
   fclose(f);
}

static struct wildcat_tex_entry *
wildcat_vbuf_tex_upload(struct wildcat_vbuf_render *wvr,
                        struct pipe_resource *res, unsigned generation,
                        unsigned pot_w, unsigned pot_h, const void *rgba,
                        float s_scale, float t_scale)
{
   struct wildcat_tex_entry *e = wildcat_vbuf_tex_find(wvr, res);
   uint32_t address;

   if (e) {
      if (wildcat_cs_tex_upload(&wvr->cs, e->address, e->width, e->height,
                                rgba)) {
         wildcat_vbuf_tex_drop(wvr, e);
         return NULL;
      }
      wildcat_vbuf_tex_dump(wildcat_drops.tex_uploads, e->width, e->height,
                            e->address, rgba);
      e->generation = generation;
      e->s_scale = s_scale;
      e->t_scale = t_scale;
      e->last_use = ++wvr->tex_clock;
      return e;
   }

   /* A free slot, or the LRU one.  On a pre-1.15 kernel there is exactly one
    * texture-memory allocation available, so the first ALLOC after the table
    * fills fails and the eviction loop below collapses the cache to one entry --
    * the old behaviour, without a separate code path for it. */
   for (unsigned i = 0; i < wildcat_tex_slots(); i++)
      if (!wvr->tex_cache[i].res) {
         e = &wvr->tex_cache[i];
         break;
      }
   if (!e) {
      if (!wildcat_vbuf_tex_evict(wvr))
         return NULL;
      e = wildcat_vbuf_tex_find(wvr, NULL);
      assert(e);
   }

   /* The pool can be full even with slots free; give the allocator room by
    * evicting until it takes, or until there is nothing left to evict. */
   while (wildcat_cs_tex_alloc(&wvr->cs, pot_w, pot_h, &address)) {
      if (errno != ENOSPC || !wildcat_vbuf_tex_evict(wvr))
         return NULL;
      /* Evicting may have taken the slot this entry pointed at. */
      e = wildcat_vbuf_tex_find(wvr, NULL);
      if (!e)
         return NULL;
   }
   if (wildcat_cs_tex_upload(&wvr->cs, address, pot_w, pot_h, rgba)) {
      wildcat_cs_tex_free(&wvr->cs, address, pot_w, pot_h);
      return NULL;
   }

   wildcat_vbuf_tex_dump(wildcat_drops.tex_uploads, pot_w, pot_h, address,
                         rgba);
   pipe_resource_reference(&e->res, res);
   e->generation = generation;
   e->address = address;
   e->width = pot_w;
   e->height = pot_h;
   e->s_scale = s_scale;
   e->t_scale = t_scale;
   e->last_use = ++wvr->tex_clock;
   return e;
}

/*
 * Publish the bound fragment sampler view to texture unit 0.
 *
 * Gallium hands the driver a pipe_resource, and this hardware path needs the
 * texels in its own memory, so the level-0 image is read back and uploaded via
 * DRM_WILDCAT_TEX_ALLOC/TEX_UPLOAD.  Only what the hardware can actually be
 * told about is accepted:
 *
 *  - 2D, level 0 only.  There is no mipmap upload path, which is also why the
 *    mipmap min-filter codes are not exposed.
 *  - Power-of-two extents.  The sampler's configuration register carries only
 *    log2 of each extent, so a NPOT texture cannot be described to it at all
 *    (findings p3_texcoord_routing_registers_94_113 section 11).  A NPOT image
 *    is uploaded into the next power of two with its edges replicated, and the
 *    texcoords are scaled to match.
 *  - 8-bit RGBA or BGRA, which covers what the GL state tracker produces for
 *    GL_RGBA/GL_UNSIGNED_BYTE.
 *
 * Since ABI 1.15 the uploaded texture stays resident, keyed on the resource
 * pointer AND on softpipe's own write timestamp, so re-binding it costs nothing
 * and respecifying its texels re-uploads it.
 */
static void
wildcat_vbuf_sync_texture(struct wildcat_vbuf_render *wvr)
{
   struct softpipe_context *sp = wvr->softpipe;
   struct pipe_sampler_view *view = NULL;
   const struct pipe_sampler_state *samp = NULL;
   struct pipe_resource *res;
   struct pipe_transfer *xfer = NULL;
   struct wildcat_tex_entry *entry;
   uint32_t wrap_s, wrap_t, min_filter, mag_filter;
   uint8_t *rgba, *src;
   unsigned x, y, pot_w, pot_h, generation;
   float s_scale, t_scale;
   bool bgra;

   /*
    * The SHADER, not the bound views, says whether texturing is on:
    * glDisable(GL_TEXTURE_2D) leaves the sampler view bound (Gallium permits
    * stale bindings the shader never samples), so a view-keyed decision kept
    * the unit sampling on untextured draws -- observed on hardware as
    * yellow*cyan (00/ff/00) on the teardown gate.  The fixed-function
    * fragment program st generates samples unit 0 iff GL texturing is
    * enabled, so its declared-samplers mask is the authority.  The upload
    * cache is deliberately kept: the allocation is still resident and a
    * later re-enable of the same image must not re-upload it.
    */
   if (!sp->fs_variant || !(sp->fs_variant->info.samplers_declared & 1)) {
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }

   if (sp->num_sampler_views[MESA_SHADER_FRAGMENT] > 0)
      view = sp->sampler_views[MESA_SHADER_FRAGMENT][0];
   if (sp->num_samplers[MESA_SHADER_FRAGMENT] > 0)
      samp = sp->samplers[MESA_SHADER_FRAGMENT][0];

   if (wildcat_trace_enabled())
      mesa_logw("wildcat: sync_texture views=%u view=%p tex=%p enabled=%u\n",
                sp->num_sampler_views[MESA_SHADER_FRAGMENT], (void *)view,
                (void *)(view ? view->texture : NULL),
                wvr->cs.texture.enabled);

   if (!view || !view->texture || !wvr->cs.texture_supported) {
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }

   res = view->texture;
   bgra = res->format == PIPE_FORMAT_B8G8R8A8_UNORM ||
          res->format == PIPE_FORMAT_B8G8R8X8_UNORM;
   /*
    * PIPE_TEXTURE_RECT matters because it is what glDrawPixels lands on:
    * st stages the image in a texture of st->internal_target, which is RECT
    * whenever the screen reports npot_textures = false (st_context.c), and
    * its coordinates then arrive in texels rather than normalized.  Both
    * differences are absorbed by the POT padding and texcoord scale below.
    */
   if ((res->target != PIPE_TEXTURE_2D && res->target != PIPE_TEXTURE_RECT) ||
       (res->format != PIPE_FORMAT_R8G8B8A8_UNORM &&
        res->format != PIPE_FORMAT_R8G8B8X8_UNORM && !bgra)) {
      wildcat_drops.untextured_draws++;
      if (!wvr->warned_unsupported_tex) {
         mesa_logw("wildcat: sampler view target %u format %u unsupported, "
                   "drawing untextured (further ones are counted, not "
                   "logged)\n", res->target, res->format);
         wvr->warned_unsupported_tex = true;
      }
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }

   wrap_s = wildcat_vbuf_wrap(samp ? samp->wrap_s : PIPE_TEX_WRAP_REPEAT);
   wrap_t = wildcat_vbuf_wrap(samp ? samp->wrap_t : PIPE_TEX_WRAP_REPEAT);
   if (wildcat_forced("nowrap"))
      wrap_s = wrap_t = WC3C_TEXWRAP_CLAMP_TO_EDGE;
   min_filter = (samp && samp->min_img_filter == PIPE_TEX_FILTER_LINEAR) ?
      WC3C_TEXFILTER_LINEAR : WC3C_TEXFILTER_NEAREST;
   mag_filter = (samp && samp->mag_img_filter == PIPE_TEX_FILTER_LINEAR) ?
      WC3C_TEXFILTER_LINEAR : WC3C_TEXFILTER_NEAREST;

   /*
    * The sampler's configuration register carries only log2 of each extent,
    * so a non-power-of-two image cannot be described to it.  Upload it into
    * the next power of two instead and scale the texcoords to match: the
    * image occupies the top-left corner, and the padding is edge-replicated
    * so a LINEAR tap exactly on the last texel does not blend in gaps.
    */
   pot_w = util_next_power_of_two(res->width0);
   pot_h = util_next_power_of_two(res->height0);
   generation = softpipe_resource(res)->timestamp;

   entry = wildcat_vbuf_tex_find(wvr, res);
   if (entry && entry->generation == generation) {
      /*
       * Resident and unchanged: no map, no swizzle, no ioctl.  The allocation
       * geometry has to be re-published because a disable transition zeroes it,
       * and a configuration word built from zeros declares a 1x1 texture -- the
       * proven silent trap where every fragment samples texel (0,0).
       */
      entry->last_use = ++wvr->tex_clock;
      wildcat_cs_bind_texture(&wvr->cs, entry->address, entry->width,
                              entry->height, min_filter, mag_filter, wrap_s,
                              wrap_t);
      wvr->tex_s_scale = entry->s_scale;
      wvr->tex_t_scale = entry->t_scale;
      wildcat_drops.tex_hits++;
      return;
   }

   /* Refuse before doing the CPU work, not after: an oversize texture cannot
    * become resident whatever we pad and swizzle. */
   if (!wildcat_cs_tex_uploadable(&wvr->cs, pot_w, pot_h)) {
      wildcat_drops.untextured_oversize++;
      if (!wvr->warned_unsupported_tex) {
         mesa_logw("wildcat: cannot upload a %ux%u texture (padded to "
                   "%ux%u; at most %u bytes of texels), drawing untextured "
                   "(further ones are counted, not logged)\n",
                   res->width0, res->height0, pot_w, pot_h,
                   wvr->cs.max_texture_bytes);
         wvr->warned_unsupported_tex = true;
      }
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }

   src = (uint8_t *)pipe_texture_map(&sp->pipe, res, 0, 0, PIPE_MAP_READ,
                                     0, 0, res->width0, res->height0, &xfer);
   if (!src) {
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }

   rgba = malloc((size_t)pot_w * pot_h * 4u);
   if (rgba) {
      for (y = 0; y < pot_h; y++) {
         unsigned src_y = MIN2(y, res->height0 - 1);
         const uint8_t *row = src + (size_t)src_y * xfer->stride;
         uint8_t *dst = rgba + (size_t)y * pot_w * 4u;

         for (x = 0; x < pot_w; x++) {
            unsigned sx = MIN2(x, res->width0 - 1);

            dst[x * 4 + 0] = bgra ? row[sx * 4 + 2] : row[sx * 4 + 0];
            dst[x * 4 + 1] = row[sx * 4 + 1];
            dst[x * 4 + 2] = bgra ? row[sx * 4 + 0] : row[sx * 4 + 2];
            dst[x * 4 + 3] = row[sx * 4 + 3];
         }
      }
   }
   pipe_texture_unmap(&sp->pipe, xfer);

   /* A RECT texture's coordinates are in texels, a 2D texture's are normalized
    * over its own extent; both must end up normalized over the padded image. */
   s_scale = res->target == PIPE_TEXTURE_RECT ?
      1.0f / (float)pot_w : (float)res->width0 / (float)pot_w;
   t_scale = res->target == PIPE_TEXTURE_RECT ?
      1.0f / (float)pot_h : (float)res->height0 / (float)pot_h;

   wildcat_drops.tex_uploads++;
   wildcat_drops.tex_upload_bytes += (uint64_t)pot_w * pot_h * 4u;
   int64_t upload_t0 = os_time_get_nano();
   entry = rgba ? wildcat_vbuf_tex_upload(wvr, res, generation, pot_w, pot_h,
                                          rgba, s_scale, t_scale) : NULL;
   wildcat_drops.tex_upload_ns += os_time_get_nano() - upload_t0;
   free(rgba);

   if (!entry) {
      wildcat_drops.tex_resident_failures++;
      if (!wvr->warned_unsupported_tex) {
         mesa_logw("wildcat: could not make a %ux%u texture resident (padded to "
                   "%ux%u): %s -- drawing untextured (further ones are "
                   "counted, not logged)\n", res->width0, res->height0,
                   pot_w, pot_h, rgba ? strerror(errno) : "out of memory");
         wvr->warned_unsupported_tex = true;
      }
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }
   wildcat_cs_bind_texture(&wvr->cs, entry->address, entry->width, entry->height,
                           min_filter, mag_filter, wrap_s, wrap_t);
   wvr->tex_s_scale = s_scale;
   wvr->tex_t_scale = t_scale;
}

static void
wildcat_vbuf_draw_elements(struct vbuf_render *vbr,
                           const uint16_t *indices, unsigned nr_indices)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);
   unsigned target_width, target_height, fb_width, fb_height;
   float inv_fb_width, inv_fb_height;
   bool flip_y;
   struct wc3c_fragment_state fragment;
   float packed[WC3C_MAX_PRIM_TRI_VERTICES * WC3C_MAX_FLOATS_PER_VERTEX];
   unsigned emitted = 0;

   if (wildcat_trace_enabled()) {
      const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;

      mesa_logw("wildcat: draw_elements %s, %u indices, framebuffer %ux%u, "
                "%u cbuf(s), viewport y scale %f\n",
                u_prim_name(wvr->prim), nr_indices, fb->width, fb->height,
                fb->nr_cbufs,
                wvr->softpipe->draw->viewports[0].scale[1]);
   }

   /* Texture state was synced in get_vertex_info, before the draw module
    * fixed this batch's vertex layout; re-syncing here could flip
    * cs.texture.enabled after the vertices were already packed. */

   if (wvr->prim != MESA_PRIM_TRIANGLES) {
      wildcat_drops.drops_prim++;
      if (!wvr->warned_unsupported_prim) {
         wvr->warned_unsupported_prim = true;
         mesa_logw("wildcat: dropping a %s batch; only triangle lists are "
                      "emitted so far\n", u_prim_name(wvr->prim));
      }
      return;
   }
   if (nr_indices < 3)
      return;
   nr_indices -= nr_indices % 3;

   if (!wildcat_vbuf_target(wvr, &target_width, &target_height,
                            &fb_width, &fb_height))
      return;

   inv_fb_width = 1.0f / (float)fb_width;
   inv_fb_height = 1.0f / (float)fb_height;
   /* A negative viewport y scale is st/mesa saying the framebuffer's row 0 is
    * the top of the display; see the file comment. */
   flip_y = wvr->softpipe->draw->viewports[0].scale[1] < 0.0f;
   wvr->last_flip_y = flip_y;
   if (!wildcat_vbuf_fragment_state(wvr, &fragment))
      return;
   if (!wildcat_vbuf_scissor(wvr, &fragment, target_width, target_height,
                             fb_width, fb_height, flip_y))
      return;

   /* st passes glPolygonOffset through 1:1 (offset_units = OffsetUnits,
    * offset_scale = OffsetFactor, offset_tri = OffsetFill); the emitter owns
    * the hardware conversion.  A kernel without the feature simply renders
    * without offset -- the draw itself must not be dropped for it. */
   {
      const struct pipe_rasterizer_state *rast = wvr->softpipe->rasterizer;

      wildcat_cs_set_polygon_offset(&wvr->cs, rast && rast->offset_tri,
                                    rast ? rast->offset_scale : 0.0f,
                                    rast ? rast->offset_units : 0.0f);
   }

   if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                        &fragment))
      return;

   while (emitted < nr_indices) {
      unsigned chunk = MIN2(nr_indices - emitted,
                            WC3C_MAX_PRIM_TRI_VERTICES);

      if (!wildcat_cs_room_for(&wvr->cs, chunk)) {
         /* Close this submission and start another; state is re-emitted. */
         if (wildcat_cs_submit(&wvr->cs))
            return;
         if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                              &fragment))
            return;
         continue;
      }

      const unsigned stride = wildcat_cs_textured(&wvr->cs) ?
         (wvr->cs.rgba_vertices ? WC3C_ST_RGBA_FLOATS_PER_VERTEX :
                                  WC3C_ST_FLOATS_PER_VERTEX) :
         (wvr->cs.rgba_vertices ? WC3C_RGBA_FLOATS_PER_VERTEX :
                                  WC3C_FLOATS_PER_VERTEX);

      int64_t pack_t0 = os_time_get_nano();
      for (unsigned i = 0; i < chunk; i++) {
         wildcat_vbuf_pack_vertex(wvr, indices[emitted + i], inv_fb_width,
                                  inv_fb_height, flip_y,
                                  wvr->cs.rgba_vertices,
                                  &packed[i * stride]);
      }
      wildcat_drops.pack_ns += os_time_get_nano() - pack_t0;
      /*
       * WILDCAT_TRACE_FRAME=N: one line per emitted batch of frame N, in the
       * packed hardware layout.  A fullscreen background quad is unmistakable
       * here -- NDC -1..1 both ways, s,t spanning 0..1 -- so this answers "is
       * it submitted, and with what" without a working screenshot path.
       */
      if (wildcat_trace_frame() >= 0 &&
          (int)wildcat_drops.frames >= wildcat_trace_frame() &&
          (int)wildcat_drops.frames <
             wildcat_trace_frame() + wildcat_trace_nframes()) {
         float xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f;
         float zmin = 1e30f, zmax = -1e30f;
         float smin = 1e30f, smax = -1e30f, tmin = 1e30f, tmax = -1e30f;
         /* Packed layout: [s,t] then r,g,b[,a] then x,y,z. */
         const unsigned tex = wildcat_cs_textured(&wvr->cs) ? 2 : 0;
         const unsigned pos = stride - 3;

         for (unsigned i = 0; i < chunk; i++) {
            const float *v = &packed[i * stride];

            xmin = MIN2(xmin, v[pos]);     xmax = MAX2(xmax, v[pos]);
            ymin = MIN2(ymin, v[pos + 1]); ymax = MAX2(ymax, v[pos + 1]);
            zmin = MIN2(zmin, v[pos + 2]); zmax = MAX2(zmax, v[pos + 2]);
            if (tex) {
               smin = MIN2(smin, v[0]); smax = MAX2(smax, v[0]);
               tmin = MIN2(tmin, v[1]); tmax = MAX2(tmax, v[1]);
            }
         }
         mesa_logw("wildcat: frame %u batch %u: %u verts x[%.3f %.3f] "
                   "y[%.3f %.3f] z[%.4f %.4f] rgb[%.2f %.2f %.2f] a=%.2f tex=%d %ux%u@%#x "
                   "s[%.3f %.3f] t[%.3f %.3f] blend=%d %d/%d func=%d "
                   "atest=%d/%d depth=%d/%d/%d\n",
                   wildcat_drops.frames, wildcat_drops.draws_submitted, chunk,
                   xmin, xmax, ymin, ymax, zmin, zmax,
                   packed[tex], packed[tex + 1], packed[tex + 2],
                   wvr->cs.rgba_vertices ? packed[tex + 3] : 1.0f,
                   wvr->cs.texture.enabled, wvr->cs.texture.width,
                   wvr->cs.texture.height, wvr->cs.texture.address,
                   smin, smax, tmin, tmax,
                   fragment.blend, fragment.src_rgb, fragment.dst_rgb,
                   fragment.blend_func, fragment.alpha_test,
                   fragment.alpha_func, fragment.depth_test,
                   fragment.depth_write, fragment.depth_func);
      }
      if (wildcat_cs_triangles(&wvr->cs, packed, chunk))
         return;
      wildcat_drops.draws_submitted++;
      emitted += chunk;
   }

   {
      int64_t t0 = os_time_get_nano();

      wildcat_cs_submit(&wvr->cs);
      wildcat_drops.draw_ns += os_time_get_nano() - t0;
   }
}

static void
wildcat_vbuf_draw_arrays(struct vbuf_render *vbr, unsigned start, unsigned nr)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);
   uint16_t indices[WILDCAT_MAX_BATCH_INDICES];
   unsigned emitted = 0;

   /*
    * need_pipeline() forces the pipeline, so the vbuf stage always takes the
    * indexed path and this is unreachable today.  Implemented rather than
    * asserted so a future pass-through path degrades into correctness.
    */
   while (emitted < nr) {
      unsigned chunk = MIN2(nr - emitted,
                            (unsigned)WILDCAT_MAX_BATCH_INDICES);

      for (unsigned i = 0; i < chunk; i++)
         indices[i] = (uint16_t)(start + emitted + i);
      wildcat_vbuf_draw_elements(&wvr->base, indices, chunk);
      emitted += chunk;
   }
}

/*
 * glClear on the native target.
 *
 * ABI 1.5's typed fragment clear covers color, depth, or both across the whole
 * live draw target.  This stands in only for a full-surface, unscissored,
 * unmasked color/depth clear; stencil and additional color attachments stay
 * software-only.
 *
 * Software gets the call either way, so softpipe's view of the framebuffer stays
 * consistent for anything that reads it back later.
 *
 * This is only the frame's background when the kernel is not adding its own
 * per-DRAW clear.  With pbuffer_clear=1 every DRAW re-clears the target, which
 * also means a frame cannot hold more than one draw; pbuffer_clear=0 is what
 * makes both this and multi-draw frames work.
 */
static void
wildcat_clear(struct pipe_context *pipe, unsigned buffers,
              uint32_t color_clear_mask, uint8_t stencil_clear_mask,
              const struct pipe_scissor_state *scissor_state,
              const union pipe_color_union *color, double depth,
              unsigned stencil)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   unsigned target_width, target_height, fb_width, fb_height;
   uint32_t clear_buffers = 0;
   uint32_t depth_unorm = 0;
   uint32_t xrgb = 0;

   if (!wvr)
      return;

   if (wildcat_trace_enabled())
      mesa_logw("wildcat: CLEAR entry buffers %#x depth %.4f scissor %s "
                "[%u %u %u %u]\n", buffers, depth,
                scissor_state ? "yes" : "no",
                scissor_state ? scissor_state->minx : 0,
                scissor_state ? scissor_state->miny : 0,
                scissor_state ? scissor_state->maxx : 0,
                scissor_state ? scissor_state->maxy : 0);

   /*
    * Decide whether the hardware clear will run BEFORE handing anything to
    * softpipe, so the software clear can skip what the hardware is about to
    * own.  The gates below used to run after an unconditional fallback_clear()
    * of every buffer, which meant softpipe filled a shadow depth/stencil
    * surface on every frame that nothing writes and nothing reads:
    *
    *   - our vbuf_render replaces softpipe's, so softpipe never rasterises
    *     and never writes a depth value into that surface;
    *   - the hardware owns and clears the real depth buffer
    *     (DRM_WILDCAT_CLEAR_DEPTH below);
    *   - wildcat_readback_into_map() only ever fills the bound COLOUR buffer
    *     from hardware, so a depth resource is never read back either.
    *
    * Measured at 14.1% of a 1280x720 ioquake3 frame -- the largest single
    * symbol in the profile (util_fill_zs_rect).  See
    * findings/profile/profile_2026-08-09.md.
    *
    * The COLOUR shadow is deliberately still cleared: wildcat_readback_into_map()
    * falls back to software content when the framebuffer is not the scanout
    * surface, and that path is a real consumer.  It also costs nothing
    * measurable.
    */
   bool hw_clear_ok = true;

   /* Falling back to the software clear alone is silent and looks exactly
    * like a permission or hardware failure from outside; say which gate
    * rejected it. */
#define WILDCAT_CLEAR_SKIP(reason)                                            \
   do {                                                                       \
      if (wildcat_trace_enabled())                                            \
         mesa_logw("wildcat: typed CLEAR skipped (%s); buffers 0x%x\n",       \
                   (reason), buffers);                                        \
      hw_clear_ok = false;                                                    \
      goto software_clear;                                                    \
   } while (0)

   if (!(buffers & (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH)) ||
       (buffers & ~(PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH)))
      WILDCAT_CLEAR_SKIP("not a plain colour and/or depth clear");
   if (!softpipe_check_render_cond(wvr->softpipe))
      WILDCAT_CLEAR_SKIP("render condition");
   if ((buffers & PIPE_CLEAR_COLOR0) &&
       (color_clear_mask & PIPE_MASK_RGB) != PIPE_MASK_RGB)
      WILDCAT_CLEAR_SKIP("partial colour mask");
   if ((buffers & PIPE_CLEAR_DEPTH) && !wvr->cs.depth_supported)
      WILDCAT_CLEAR_SKIP("kernel has no depth feature");
   if ((buffers & PIPE_CLEAR_DEPTH) &&
       !wvr->softpipe->framebuffer.zsbuf.texture)
      WILDCAT_CLEAR_SKIP("depth requested but the framebuffer has no zsbuf");
   if (!wildcat_vbuf_target(wvr, &target_width, &target_height, &fb_width,
                            &fb_height))
      WILDCAT_CLEAR_SKIP("no usable render target");
   /*
    * The typed CLEAR always covers the whole target, so a scissor is only
    * harmless when it covers the whole framebuffer -- which under option A is
    * the whole target.  That is the case ioquake3 actually produces: it leaves
    * GL_SCISSOR_TEST on for the entire frame and sets the scissor to the
    * viewport, so a fullscreen view scissors to everything.
    *
    * A genuine sub-rectangle clear stays software-only.  The vendor does it
    * through a different mechanism entirely -- a kernel clear request carrying
    * the rectangle (__TCClearFlush@0013b427 -> ICDClear@00010dd4), not the
    * bank-0x63 register pair that scissors draws -- and that path is not
    * decompiled, so it is deliberately not implemented here.
    */
   if (scissor_state &&
       (scissor_state->minx > 0 || scissor_state->miny > 0 ||
        scissor_state->maxx < fb_width || scissor_state->maxy < fb_height))
      WILDCAT_CLEAR_SKIP("scissored to a sub-rectangle");
#undef WILDCAT_CLEAR_SKIP

software_clear:
   {
      /*
       * Whatever the hardware will not clear, softpipe still must.  Only the
       * depth/stencil fill is dropped, and only when the typed CLEAR below is
       * actually going to issue DRM_WILDCAT_CLEAR_DEPTH.
       *
       * WILDCAT_SHADOW_DEPTH=1 restores the old unconditional behaviour, so
       * the two can be A/B'd on one build.
       */
      unsigned sw_buffers = buffers;

      if (hw_clear_ok && (buffers & PIPE_CLEAR_DEPTH) &&
          !wildcat_shadow_depth_enabled())
         sw_buffers &= ~(unsigned)PIPE_CLEAR_DEPTH;
      if (sw_buffers)
         wvr->fallback_clear(pipe, sw_buffers, color_clear_mask,
                             stencil_clear_mask, scissor_state, color, depth,
                             stencil);
      if (!hw_clear_ok)
         return;
   }

   if (buffers & PIPE_CLEAR_COLOR0) {
      /* Canonical XRGB8888, which is what the CLEAR op takes. */
      xrgb =
         ((uint32_t)(CLAMP(color->f[0], 0.0f, 1.0f) * 255.0f + 0.5f) << 16) |
         ((uint32_t)(CLAMP(color->f[1], 0.0f, 1.0f) * 255.0f + 0.5f) << 8) |
         (uint32_t)(CLAMP(color->f[2], 0.0f, 1.0f) * 255.0f + 0.5f);
      clear_buffers |= DRM_WILDCAT_CLEAR_COLOR;
   }
   if (buffers & PIPE_CLEAR_DEPTH) {
      double clamped = CLAMP(depth, 0.0, 1.0);

      depth_unorm = clamped <= 0.0 ? 0 :
                    clamped >= 1.0 ? UINT32_MAX :
                    (uint32_t)(clamped * 4294967295.0 + 0.5);
      clear_buffers |= DRM_WILDCAT_CLEAR_DEPTH;
   }
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: clear %ux%u buffers %#x color %06x depth %08x\n",
                target_width, target_height, clear_buffers, xrgb,
                depth_unorm);
   wildcat_cs_clear(&wvr->cs, clear_buffers, xrgb, depth_unorm);
}

/*
 * The seven-word trailer that ends every DRAW is host-invisible, so a submitted
 * frame is not observable until the fragment pipeline has drained.  Ordinary
 * flushes use FINISH.  The DRI swap path arrives with
 * PIPE_FLUSH_END_OF_FRAME, which uses the kernel's ordered zero-copy SWAP
 * instead.  Draining per draw call would make every draw a glFinish.
 */
/*
 * glReadPixels.  st takes the direct fallback on this driver (softpipe
 * reports no blit-based transfer mode), so it simply maps the renderbuffer's
 * own resource -- which the hardware never writes, since the backend replaces
 * softpipe's rasterize stage.  Left alone, glReadPixels returns whatever the
 * software path last put there, which for a hardware-rendered frame is the
 * clear colour.
 *
 * Filling that resource from the render target on a read map is the fix, and
 * it is exact only when the GL framebuffer IS the scanout: the kernel binds
 * the whole scanout as the target and the backend renders GL's NDC across all
 * of it, so a smaller framebuffer is drawn scaled and cannot be recovered
 * pixel-for-pixel.  That case is left to the software copy rather than
 * answered approximately.
 */
static void
wildcat_readback_into_map(struct wildcat_vbuf_render *wvr,
                          struct pipe_resource *resource, unsigned level,
                          const struct pipe_box *box,
                          struct pipe_transfer *transfer, void *ptr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   unsigned scanout_width, scanout_height;
   uint8_t *rows = ptr;
   uint32_t *line;
   unsigned i;
   bool bgra;

   if (!wvr->cs.readback_supported || level || !box || !transfer || !ptr)
      return;
   if (!fb->nr_cbufs || fb->cbufs[0].texture != resource)
      return;
   if (!wildcat_screen_scanout(wvr->screen, &scanout_width, &scanout_height))
      return;
   if (fb->width != scanout_width || fb->height != scanout_height) {
      if (!wvr->warned_readback) {
         wvr->warned_readback = true;
         mesa_logw("wildcat: not reading back a %ux%u framebuffer; the "
                   "hardware target is the %ux%u scanout, so the mapping is "
                   "not pixel-exact -- glReadPixels returns software "
                   "content\n", fb->width, fb->height,
                   scanout_width, scanout_height);
      }
      return;
   }
   if (box->x + box->width > scanout_width ||
       box->y + box->height > scanout_height)
      return;

   /* The ioctl speaks canonical XRGB8888 words; the resource wants its own
    * channel bytes.  Anything not covered here keeps the software content
    * rather than being filled with a guess. */
   bgra = resource->format == PIPE_FORMAT_B8G8R8A8_UNORM ||
          resource->format == PIPE_FORMAT_B8G8R8X8_UNORM;
   if (!bgra && resource->format != PIPE_FORMAT_R8G8B8A8_UNORM &&
       resource->format != PIPE_FORMAT_R8G8B8X8_UNORM) {
      if (!wvr->warned_readback) {
         wvr->warned_readback = true;
         mesa_logw("wildcat: no readback for colour-buffer format %u\n",
                   resource->format);
      }
      return;
   }

   line = malloc((size_t)box->width * 4);
   if (!line)
      return;
   for (i = 0; i < box->height; i++) {
      /* The kernel counts rows from the top of the scanout; whether the
       * resource's row 0 is that same row depends on the orientation the
       * draw used, so undo exactly that. */
      unsigned src_y = wvr->last_flip_y ? box->y + i
                                        : scanout_height - 1 - (box->y + i);
      uint8_t *dst = rows + (size_t)i * transfer->stride;
      unsigned x;

      if (wildcat_cs_readback(&wvr->cs, box->x, src_y, box->width, 1,
                              line, box->width * 4)) {
         free(line);
         return;
      }
      for (x = 0; x < box->width; x++) {
         uint32_t p = line[x];
         uint8_t r = (p >> 16) & 0xff, g = (p >> 8) & 0xff, b = p & 0xff;

         dst[x * 4 + 0] = bgra ? b : r;
         dst[x * 4 + 1] = g;
         dst[x * 4 + 2] = bgra ? r : b;
         dst[x * 4 + 3] = 0xff;
      }
   }
   free(line);
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: read back %ux%u at %u,%u (format %u, %s)\n",
                box->width, box->height, box->x, box->y, resource->format,
                wvr->last_flip_y ? "same-row" : "y-mirrored");
}

static void *
wildcat_texture_map(struct pipe_context *pipe, struct pipe_resource *resource,
                    unsigned level, unsigned usage, const struct pipe_box *box,
                    struct pipe_transfer **out_transfer)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   void *ptr;

   if (!wvr)
      return NULL;
   ptr = wvr->fallback_texture_map(pipe, resource, level, usage, box,
                                   out_transfer);
   if (ptr && (usage & PIPE_MAP_READ))
      wildcat_readback_into_map(wvr, resource, level, box, *out_transfer, ptr);
   return ptr;
}

static void
wildcat_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
              unsigned flags)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (!wvr) {
      /* Should not happen: only installed alongside the backend. */
      return;
   }

   if (wildcat_trace_enabled())
      mesa_logw("wildcat: flush%s, render %s\n",
                flags & PIPE_FLUSH_END_OF_FRAME ? " end-of-frame" : "",
                wvr->cs.render_pending ? "pending" : "already drained");

   wvr->fallback_flush(pipe, fence, flags);
   if (flags & PIPE_FLUSH_END_OF_FRAME) {
      if (wildcat_drops.last_frame_end)
         wildcat_drops.outside_ns +=
            os_time_get_nano() - wildcat_drops.last_frame_end;
      wildcat_drops.frames++;
      {
         int64_t t0 = os_time_get_nano();

         wildcat_cs_swap(&wvr->cs);
         wildcat_drops.swap_ns += os_time_get_nano() - t0;
         /* The cs owns the split because it owns the two ioctls; the report
          * lives here, so mirror it rather than reach across at atexit time. */
         wildcat_drops.swap_count = wvr->cs.swap_count;
         wildcat_drops.swap_submit_ns = wvr->cs.swap_submit_ns;
         wildcat_drops.swap_wait_ns = wvr->cs.swap_wait_ns;
      }
      /*
       * Ask for double buffering here, and only here.
       *
       * Only a client that reaches END_OF_FRAME is swapping, and a client
       * that never swaps must NOT be double-buffered -- it would render
       * into the hidden image forever and show nothing.  Requesting it
       * after the swap rather than before also matters: enabling makes the
       * next DRAW target the hidden image, so doing it first would make
       * this frame's swap present an IMAGE1 that was never drawn.
       *
       * Only when the framebuffer IS the scanout: that is the
       * fullscreen-exclusive case the kernel can alternate images for.
       * The call is idempotent, so this costs an ioctl once, not per frame.
       */
      wildcat_cs_set_double_buffer(&wvr->cs,
                                   wildcat_vbuf_fb_is_scanout(wvr));
      wildcat_drops.last_frame_end = os_time_get_nano();
   } else {
      {
         int64_t t0 = os_time_get_nano();

         wildcat_cs_finish(&wvr->cs);
         wildcat_drops.finish_ns += os_time_get_nano() - t0;
      }
   }
}

static void
wildcat_vbuf_destroy(struct vbuf_render *vbr)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);

   /* We took softpipe's place; its stage was never destroyed by draw. */
   if (wvr->fallback_stage)
      wvr->fallback_stage->destroy(wvr->fallback_stage);

   wildcat_vbuf_tex_release_all(wvr);
   wildcat_cs_fini(&wvr->cs);
   align_free(wvr->vertex_buffer);
   FREE(wvr);
}

void
wildcat_vbuf_install(struct pipe_context *context)
{
   struct softpipe_context *softpipe;
   struct wildcat_screen *screen;
   struct wildcat_vbuf_render *wvr;
   struct draw_stage *stage;

   if (wildcat_native_mode() == WILDCAT_NATIVE_OFF)
      return;

   {
      static bool drop_report_registered;

      if (!drop_report_registered) {
         drop_report_registered = true;
         wildcat_drops.wall_ns_start = os_time_get_nano();
         atexit(wildcat_report_drops);
      }
   }

   screen = wildcat_screen_from_pipe(context->screen);
   if (screen->drm_fd < 0) {
      mesa_logw("wildcat: no DRM device, keeping the softpipe path\n");
      return;
   }
   if (!screen->have_drm_info ||
       !(screen->drm_info.features & DRM_WILDCAT_FEATURE_SUBMIT)) {
      mesa_logw("wildcat: kernel does not advertise FEATURE_SUBMIT, "
                   "keeping the softpipe path\n");
      return;
   }

   softpipe = softpipe_context(context);
   if (!softpipe->draw)
      return;

   wvr = CALLOC_STRUCT(wildcat_vbuf_render);
   if (!wvr)
      return;

   wvr->softpipe = softpipe;
   wvr->screen = screen;
   /* Never leave these zero: the packer multiplies every texcoord by them,
    * so a zeroed scale would silently collapse the whole image to texel
    * (0,0) -- the exact failure mode the configuration-word bug had. */
   wvr->tex_s_scale = 1.0f;
   wvr->tex_t_scale = 1.0f;
   wildcat_cs_init(&wvr->cs, screen->drm_fd, &screen->drm_info);

   wvr->base.max_indices = WILDCAT_MAX_BATCH_INDICES;
   wvr->base.max_vertex_buffer_bytes =
      WILDCAT_MAX_BATCH_INDICES * 8 * sizeof(float);
   wvr->base.need_pipeline = wildcat_vbuf_need_pipeline;
   wvr->base.get_vertex_info = wildcat_vbuf_get_vertex_info;
   wvr->base.allocate_vertices = wildcat_vbuf_allocate_vertices;
   wvr->base.map_vertices = wildcat_vbuf_map_vertices;
   wvr->base.unmap_vertices = wildcat_vbuf_unmap_vertices;
   wvr->base.set_primitive = wildcat_vbuf_set_primitive;
   wvr->base.draw_elements = wildcat_vbuf_draw_elements;
   wvr->base.draw_arrays = wildcat_vbuf_draw_arrays;
   wvr->base.release_vertices = wildcat_vbuf_release_vertices;
   wvr->base.destroy = wildcat_vbuf_destroy;

   stage = draw_vbuf_stage(softpipe->draw, &wvr->base);
   if (!stage) {
      wildcat_cs_fini(&wvr->cs);
      FREE(wvr);
      return;
   }

   wvr->fallback_stage = softpipe->vbuf;
   draw_set_rasterize_stage(softpipe->draw, stage);
   draw_set_render(softpipe->draw, &wvr->base);

   wvr->fallback_texture_map = context->texture_map;
   context->texture_map = wildcat_texture_map;
   wvr->fallback_flush = context->flush;
   context->flush = wildcat_flush;
   wvr->fallback_clear = context->clear;
   context->clear = wildcat_clear;

   mesa_logw("wildcat: native draw path installed (mode %d, scanout %ux%u)\n",
             (int)wildcat_native_mode(), screen->scanout_width,
             screen->scanout_height);
}
